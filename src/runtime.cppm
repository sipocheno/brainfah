module;

#include <csetjmp>
#include <csignal>
#include <dlfcn.h>
#include <errno.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

export module bf.runtime;

import std;
import bf.config;
import bf.ir;
import bf.obj_loader;

export namespace bf {

class LoadError : public std::runtime_error {
  std::string path_;
  bool is_object_{false};

public:
  LoadError(std::string path, const bool is_object, const std::string &why)
      : std::runtime_error{why}, path_{std::move(path)}, is_object_{is_object} {
  }

  [[nodiscard]] const std::string &path() const noexcept { return path_; }
  [[nodiscard]] bool is_object() const noexcept { return is_object_; }
};

class StdinBuffer {
  std::string data_;
  off_t initial_offset_{-1};
  bool loaded_{false};

public:
  void preload_if_regular() {
    if (loaded_) {
      return;
    }
    struct stat st{};
    if (::fstat(STDIN_FILENO, &st) != 0 || !S_ISREG(st.st_mode)) {
      return;
    }
    const off_t pos = ::lseek(STDIN_FILENO, 0, SEEK_CUR);
    initial_offset_ = pos;
    std::size_t hint = 0;
    if (pos >= 0 && st.st_size > pos) {
      hint = static_cast<std::size_t>(st.st_size - pos);
    } else if (st.st_size > 0) {
      hint = static_cast<std::size_t>(st.st_size);
    }
    data_ = read_all_fd(STDIN_FILENO, hint);
    loaded_ = true;
  }

  void rewind_for_restart() const noexcept {
    if (loaded_ && initial_offset_ >= 0) {
      (void)::lseek(STDIN_FILENO, initial_offset_, SEEK_SET);
    }
  }

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] const std::string &data() const noexcept { return data_; }
};

class TapeMap {
  MmapRegion region_;
  unsigned char *base_{nullptr};

public:
  TapeMap() {
    const long raw_page = ::sysconf(_SC_PAGESIZE);
    if (raw_page <= 0) {
      throw std::runtime_error{"Failed to query system page size"};
    }
    const auto page = static_cast<std::size_t>(raw_page);
    const std::size_t tape_bytes = (TAPE_SIZE + page - 1) / page * page;
    const std::size_t guard = (GUARD_SIZE + page - 1) / page * page;
    const std::size_t total = guard * 2 + tape_bytes;

    int flags = MAP_PRIVATE | MAP_ANON;
#ifdef MAP_NORESERVE
    flags |= MAP_NORESERVE;
#endif
    void *mem = ::mmap(nullptr, total, PROT_NONE, flags, -1, 0);
    if (mem == MAP_FAILED) {
      throw std::runtime_error{"mmap failed for tape"};
    }
    region_ = MmapRegion{mem, total};

    auto *tape_start = region_.bytes() + guard;
    if (::mprotect(tape_start, tape_bytes, PROT_READ | PROT_WRITE) != 0) {
      throw std::runtime_error{"mprotect failed for tape"};
    }
    base_ = tape_start + TAPE_OFFSET;
  }

  [[nodiscard]] unsigned char *base() const noexcept { return base_; }
};

class LibraryHandle {
  void *dl_handle_{nullptr};
  LoadedObject obj_;
  RunFn fn_{nullptr};
  FlushFn flush_{nullptr};
  DumpFn dump_{nullptr};
  SetInputFn set_input_{nullptr};

public:
  explicit LibraryHandle(const std::string &path) {
#if defined(__APPLE__) && defined(__aarch64__)
    if (path.ends_with(".o")) {
      try {
        obj_ = load_object_file(path);
        fn_ = obj_.run;
        flush_ = obj_.flush;
        set_input_ = obj_.set_input;
        return;
      } catch (const std::exception &ex) {
        throw LoadError{path, true, ex.what()};
      }
    }
#endif
    dl_handle_ = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (dl_handle_ == nullptr) {
      const char *err = ::dlerror();
      throw LoadError{
          path, false,
          std::format("dlopen failed: {}", err != nullptr ? err : "unknown")};
    }
    void *sym = ::dlsym(dl_handle_, "bf_run");
    if (sym == nullptr) {
      ::dlclose(dl_handle_);
      dl_handle_ = nullptr;
      throw LoadError{path, false, "bf_run symbol not found"};
    }
    fn_ = reinterpret_cast<RunFn>(sym);
    flush_ = reinterpret_cast<FlushFn>(::dlsym(dl_handle_, "bf_flush_out"));
    dump_ = reinterpret_cast<DumpFn>(::dlsym(dl_handle_, "bf_pgo_dump"));
    set_input_ =
        reinterpret_cast<SetInputFn>(::dlsym(dl_handle_, "bf_set_input"));
  }

  ~LibraryHandle() {
    // Для dylib с PGO-рантаймом (dump_ != nullptr) намеренно не делаем
    // dlclose: профилировщик LLVM может регистрировать atexit-обработчики
    // внутри образа.
    if (dl_handle_ != nullptr && dump_ == nullptr) {
      ::dlclose(dl_handle_);
    }
  }

  LibraryHandle(const LibraryHandle &) = delete;
  LibraryHandle &operator=(const LibraryHandle &) = delete;

  [[nodiscard]] RunFn fn() const noexcept { return fn_; }
  [[nodiscard]] FlushFn flush() const noexcept { return flush_; }
  [[nodiscard]] DumpFn dump() const noexcept { return dump_; }
  [[nodiscard]] SetInputFn set_input() const noexcept { return set_input_; }
};

using PollFn = bool (*)(void *);
using RunCtxFn = void (*)(unsigned char *, void *);

} // namespace bf

namespace {

using namespace bf;

sigjmp_buf g_fault_env;

extern "C" void on_tape_fault(int) { siglongjmp(g_fault_env, 1); }

struct InterpState {
  const std::vector<Ir> *code{nullptr};
  const std::string *input{nullptr}; // nullptr -> живое чтение из STDIN_FILENO
  std::size_t in_pos{0};

  std::array<unsigned char, 4096> live_buf{};
  std::size_t live_pos{0};
  std::size_t live_len{0};
  bool live_eof{false};

  std::string out;
  bool line_buffered{false};
  bool committed{false};
  bool aborted{false};

  PollFn poll{nullptr};
  void *poll_ctx{nullptr};

  void flush_out() {
    if (!out.empty()) {
      (void)write_all(STDOUT_FILENO, out);
      out.clear();
    }
  }

  [[nodiscard]] unsigned char read_byte() {
    if (input != nullptr) {
      if (in_pos < input->size()) {
        return static_cast<unsigned char>((*input)[in_pos++]);
      }
      return 0;
    }
    // Интерактивный/потоковый ввод: сначала сбрасываем буфер вывода и
    // фиксируемся на интерпретаторе.
    committed = true;
    flush_out();
    if (live_pos < live_len) {
      return live_buf[live_pos++];
    }
    if (live_eof) {
      return 0;
    }
    for (;;) {
      const ssize_t n = ::read(STDIN_FILENO, live_buf.data(), live_buf.size());
      if (n > 0) {
        live_len = static_cast<std::size_t>(n);
        live_pos = 1;
        return live_buf[0];
      }
      if (n == 0) {
        live_eof = true;
        return 0;
      }
      if (errno == EINTR) {
        continue;
      }
      live_eof = true;
      return 0;
    }
  }
};

void interp_entry(unsigned char *base, void *raw_state) {
  InterpState &s = *static_cast<InterpState *>(raw_state);
  const Ir *const code = s.code->data();
  const Ir *ip = code;
  unsigned char *p = base;
  std::uint32_t budget = 1U << 20;

  const auto tick = [&s, &budget]() -> bool {
    if (--budget != 0) {
      return false;
    }
    budget = 1U << 20;
    if (!s.committed && s.poll != nullptr && s.poll(s.poll_ctx)) {
      s.aborted = true;
      return true;
    }
    return false;
  };

#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#ifdef __clang__
#pragma GCC diagnostic ignored "-Wgnu-label-as-value"
#endif

  static const void *const labels[] = {
      &&L_Add,       &&L_Set,       &&L_Move,       &&L_Probe,
      &&L_Out,       &&L_In,        &&L_JumpIfZero, &&L_JumpIfNotZero,
      &&L_IfNonZero, &&L_IfZero,    &&L_IfGe,       &&L_IfOdd,
      &&L_Else,      &&L_EndIf,     &&L_MulAdd,     &&L_MulAddClear,
      &&L_MulCells,  &&L_ShrAdd,    &&L_AndAdd,     &&L_DivMod,
      &&L_Scan,      &&L_ClearScan, &&L_MoveJnz,    &&L_Halt,
  };

  static_assert(std::size(labels) == static_cast<std::size_t>(Op::Halt) + 1);

#define BF_DISPATCH() goto *labels[static_cast<std::size_t>(ip->op)]
#define BF_NEXT()                                                              \
  do {                                                                         \
    ++ip;                                                                      \
    BF_DISPATCH();                                                             \
  } while (0)

  BF_DISPATCH();

L_Add:
  p[ip->off] = static_cast<unsigned char>(static_cast<unsigned>(p[ip->off]) +
                                          static_cast<unsigned>(ip->arg));
  BF_NEXT();
L_Set:
  p[ip->off] = static_cast<unsigned char>(ip->arg);
  BF_NEXT();
L_Move:
  p += ip->arg;
  BF_NEXT();
L_Probe:
  (void)*static_cast<const volatile unsigned char *>(p);
  BF_NEXT();
L_Out:
  {
    const char ch = static_cast<char>(p[ip->off]);
    s.out.push_back(ch);
    if (s.committed) {
      if (s.out.size() >= 65536 || (s.line_buffered && ch == '\n')) {
        s.flush_out();
      }
    } else if (s.out.size() >= (4U << 20)) {
      s.flush_out();
      s.committed = true;
    }
    BF_NEXT();
  }
L_In:
  p[ip->off] = s.read_byte();
  BF_NEXT();
L_JumpIfZero:
L_IfNonZero:
  if (p[ip->off] == 0) {
    ip = code + ip->arg + 1;
    BF_DISPATCH();
  }
  BF_NEXT();
L_IfZero:
  if (p[ip->off] != 0) {
    ip = code + ip->arg + 1;
    BF_DISPATCH();
  }
  BF_NEXT();
L_IfGe:
  if (p[ip->off] < ip->flags) {
    ip = code + ip->arg + 1;
    BF_DISPATCH();
  }
  BF_NEXT();
L_IfOdd:
  if ((p[ip->off] & 1U) == 0U) {
    ip = code + ip->arg + 1;
    BF_DISPATCH();
  }
  BF_NEXT();

L_Else:
  ip = code + ip->arg + 1;
  BF_DISPATCH();
L_EndIf:
  BF_NEXT();
L_JumpIfNotZero:
  if (p[ip->off] != 0) {
    ip = code + ip->arg + 1;
    if (tick()) {
      return;
    }
    BF_DISPATCH();
  }
  BF_NEXT();
L_MoveJnz:
  p += ip->off2;
  if (p[ip->off] != 0) {
    ip = code + ip->arg + 1;
    if (tick()) {
      return;
    }
    BF_DISPATCH();
  }
  BF_NEXT();
L_MulAdd:
  p[ip->off2] = static_cast<unsigned char>(
      static_cast<unsigned>(p[ip->off2]) +
      static_cast<unsigned>(ip->arg) * static_cast<unsigned>(p[ip->off]));
  BF_NEXT();
L_MulAddClear:
  p[ip->off2] = static_cast<unsigned char>(
      static_cast<unsigned>(p[ip->off2]) +
      static_cast<unsigned>(ip->arg) * static_cast<unsigned>(p[ip->off]));
  p[ip->off] = 0;
  BF_NEXT();
L_MulCells:
  p[ip->off2] = static_cast<unsigned char>(
      static_cast<unsigned>(p[ip->off2]) +
      static_cast<unsigned>(ip->arg) * static_cast<unsigned>(p[ip->off]) *
          static_cast<unsigned>(p[ip->off3]));
  BF_NEXT();
L_ShrAdd:
  p[ip->off2] = static_cast<unsigned char>(
      static_cast<unsigned>(p[ip->off2]) +
      static_cast<unsigned>(ip->arg) * (static_cast<unsigned>(p[ip->off]) >>
                                        static_cast<unsigned>(ip->flags)));
  BF_NEXT();
L_AndAdd:
  p[ip->off2] = static_cast<unsigned char>(
      static_cast<unsigned>(p[ip->off2]) +
      static_cast<unsigned>(ip->arg) * (static_cast<unsigned>(p[ip->off]) &
                                        static_cast<unsigned>(ip->flags)));
  BF_NEXT();

L_DivMod:
  {
    if (const std::uint8_t nv = p[ip->off]; nv != 0) {
      const std::uint8_t flags = ip->flags;
      const bool has_r = divmod_has_r(flags);
      const bool has_q = divmod_has_q(flags);
      const std::uint8_t cv = p[ip->off2];
      const std::uint8_t rv = has_r ? p[ip->off3] : 0U;
      const std::uint8_t qv = has_q ? p[ip->off4] : 0U;
      const DivModResult res = eval_divmod_u8(nv, cv, rv, qv, flags, ip->arg);
      p[ip->off] = res.n;
      p[ip->off2] = res.c;
      if (has_r) {
        p[ip->off3] = res.r;
      }
      if (has_q) {
        p[ip->off4] = res.q;
      }
    }
    BF_NEXT();
  }
L_Scan:
  while (*p != 0) {
    p += ip->arg;
    if (tick()) {
      return;
    }
  }
  BF_NEXT();
L_ClearScan:
  while (*p != 0) {
    *p = 0;
    p += ip->arg;
    if (tick()) {
      return;
    }
  }
  BF_NEXT();
L_Halt:
  return;

#undef BF_NEXT
#undef BF_DISPATCH
#pragma GCC diagnostic pop

#else
  for (;;) {
    switch (ip->op) {
    case Op::Add:
      p[ip->off] = static_cast<unsigned char>(
          static_cast<unsigned>(p[ip->off]) + static_cast<unsigned>(ip->arg));
      ++ip;
      break;
    case Op::Set:
      p[ip->off] = static_cast<unsigned char>(ip->arg);
      ++ip;
      break;
    case Op::Move:
      p += ip->arg;
      ++ip;
      break;
    case Op::Probe:
      (void)*static_cast<const volatile unsigned char *>(p);
      ++ip;
      break;
    case Op::Out: {
      const char ch = static_cast<char>(p[ip->off]);
      s.out.push_back(ch);
      if (s.committed) {
        if (s.out.size() >= 65536 || (s.line_buffered && ch == '\n')) {
          s.flush_out();
        }
      } else if (s.out.size() >= (4U << 20)) {
        s.flush_out();
        s.committed = true;
      }
      ++ip;
      break;
    }
    case Op::In:
      p[ip->off] = s.read_byte();
      ++ip;
      break;
    case Op::JumpIfZero:
    case Op::IfNonZero:
      ip = (p[ip->off] == 0) ? (code + ip->arg + 1) : (ip + 1);
      break;
    case Op::IfZero:
      ip = (p[ip->off] != 0) ? (code + ip->arg + 1) : (ip + 1);
      break;
    case Op::IfGe:
      ip = (p[ip->off] < ip->flags) ? (code + ip->arg + 1) : (ip + 1);
      break;
    case Op::IfOdd:
      ip = ((p[ip->off] & 1U) == 0U) ? (code + ip->arg + 1) : (ip + 1);
      break;

    case Op::Else:
      ip = code + ip->arg + 1;
      break;
    case Op::EndIf:
      ++ip;
      break;
    case Op::JumpIfNotZero:
      if (p[ip->off] != 0) {
        ip = code + ip->arg + 1;
        if (tick()) {
          return;
        }
      } else {
        ++ip;
      }
      break;
    case Op::MoveJnz:
      p += ip->off2;
      if (p[ip->off] != 0) {
        ip = code + ip->arg + 1;
        if (tick()) {
          return;
        }
      } else {
        ++ip;
      }
      break;
    case Op::MulAdd:
      p[ip->off2] = static_cast<unsigned char>(
          static_cast<unsigned>(p[ip->off2]) +
          static_cast<unsigned>(ip->arg) * static_cast<unsigned>(p[ip->off]));
      ++ip;
      break;
    case Op::MulAddClear:
      p[ip->off2] = static_cast<unsigned char>(
          static_cast<unsigned>(p[ip->off2]) +
          static_cast<unsigned>(ip->arg) * static_cast<unsigned>(p[ip->off]));
      p[ip->off] = 0;
      ++ip;
      break;
    case Op::MulCells:
      p[ip->off2] = static_cast<unsigned char>(
          static_cast<unsigned>(p[ip->off2]) +
          static_cast<unsigned>(ip->arg) * static_cast<unsigned>(p[ip->off]) *
              static_cast<unsigned>(p[ip->off3]));
      ++ip;
      break;
    case Op::ShrAdd:
      p[ip->off2] = static_cast<unsigned char>(
          static_cast<unsigned>(p[ip->off2]) +
          static_cast<unsigned>(ip->arg) * (static_cast<unsigned>(p[ip->off]) >>
                                            static_cast<unsigned>(ip->flags)));
      ++ip;
      break;
    case Op::AndAdd:
      p[ip->off2] = static_cast<unsigned char>(
          static_cast<unsigned>(p[ip->off2]) +
          static_cast<unsigned>(ip->arg) * (static_cast<unsigned>(p[ip->off]) &
                                            static_cast<unsigned>(ip->flags)));
      ++ip;
      break;

    case Op::DivMod:
      if (const std::uint8_t nv = p[ip->off]; nv != 0) {
        const std::uint8_t flags = ip->flags;
        const bool has_r = divmod_has_r(flags);
        const bool has_q = divmod_has_q(flags);
        const std::uint8_t cv = p[ip->off2];
        const std::uint8_t rv = has_r ? p[ip->off3] : 0U;
        const std::uint8_t qv = has_q ? p[ip->off4] : 0U;
        const DivModResult res = eval_divmod_u8(nv, cv, rv, qv, flags, ip->arg);
        p[ip->off] = res.n;
        p[ip->off2] = res.c;
        if (has_r) {
          p[ip->off3] = res.r;
        }
        if (has_q) {
          p[ip->off4] = res.q;
        }
      }
      ++ip;
      break;
    case Op::Scan:
      while (*p != 0) {
        p += ip->arg;
        if (tick()) {
          return;
        }
      }
      ++ip;
      break;
    case Op::ClearScan:
      while (*p != 0) {
        *p = 0;
        p += ip->arg;
        if (tick()) {
          return;
        }
      }
      ++ip;
      break;
    case Op::Halt:
      return;
    }
  }
#endif
}

} // namespace

export namespace bf {

[[nodiscard]] bool call_guarded(const RunFn fn, unsigned char *base) {
  struct sigaction sa{};
  sa.sa_handler = on_tape_fault;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = SA_NODEFER;

  struct sigaction old_segv{};
  struct sigaction old_bus{};
  ::sigaction(SIGSEGV, &sa, &old_segv);
  ::sigaction(SIGBUS, &sa, &old_bus);

  volatile bool ok = true;
  if (sigsetjmp(g_fault_env, 0) == 0) {
    fn(base);
  } else {
    ok = false;
  }

  ::sigaction(SIGSEGV, &old_segv, nullptr);
  ::sigaction(SIGBUS, &old_bus, nullptr);
  return ok;
}

[[nodiscard]] bool call_guarded(const RunCtxFn fn, unsigned char *base,
                                void *ctx) {
  struct sigaction sa{};
  sa.sa_handler = on_tape_fault;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = SA_NODEFER;

  struct sigaction old_segv{};
  struct sigaction old_bus{};
  ::sigaction(SIGSEGV, &sa, &old_segv);
  ::sigaction(SIGBUS, &sa, &old_bus);

  volatile bool ok = true;
  if (sigsetjmp(g_fault_env, 0) == 0) {
    fn(base, ctx);
  } else {
    ok = false;
  }

  ::sigaction(SIGSEGV, &old_segv, nullptr);
  ::sigaction(SIGBUS, &old_bus, nullptr);
  return ok;
}

void run_native(const LibraryHandle &lib, const StdinBuffer &stdin_buf) {
  if (stdin_buf.loaded() && lib.set_input() != nullptr) {
    lib.set_input()(
        reinterpret_cast<const unsigned char *>(stdin_buf.data().data()),
        stdin_buf.data().size());
  }
  const TapeMap tape;
  if (!call_guarded(lib.fn(), tape.base())) {
    if (lib.flush() != nullptr) {
      lib.flush()();
    }
    throw std::runtime_error{"Pointer out of bounds"};
  }
}

// Возвращает true, если программа завершилась в интерпретаторе (вывод сброшен),
// и false, если выполнение прервано ради перезапуска в нативном коде.
[[nodiscard]] bool run_interp(const ProgramIr &prog, const std::string *input,
                              const PollFn poll, void *poll_ctx) {
  InterpState state;
  state.code = &prog.code;
  state.input = input;
  state.out = prog.pre_output;
  state.line_buffered = (::isatty(STDOUT_FILENO) != 0);
  state.committed = (poll == nullptr);
  state.poll = poll;
  state.poll_ctx = poll_ctx;

  if (state.committed && state.line_buffered &&
      state.out.find('\n') != std::string::npos) {
    state.flush_out();
  }

  const TapeMap tape;
  const bool ok = call_guarded(interp_entry, tape.base(), &state);
  if (!ok) {
    state.flush_out();
    throw std::runtime_error{"Pointer out of bounds"};
  }
  if (state.aborted) {
    return false;
  }
  state.flush_out();
  return true;
}

} // namespace bf
