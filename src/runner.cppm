module;

#include <cstdio>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdlib.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

export module bf.runner;

import std;
import bf.config;
import bf.ir;
import bf.toolchain;
import bf.runtime;
import bf.jit;

export namespace bf {

struct RunnerContext {
  Config cfg{};
  StdinBuffer stdin_buf{};
  char **argv{nullptr};
  bool no_parallel{false};
};

} // namespace bf

namespace {

using namespace bf;
namespace fs = std::filesystem;

class ScopedEnv {
  std::string name_;
  std::optional<std::string> prev_;

public:
  ScopedEnv(std::string name, const std::string &value)
      : name_{std::move(name)}, prev_{env_get(name_.c_str())} {
    ::setenv(name_.c_str(), value.c_str(), 1);
  }

  ~ScopedEnv() {
    if (prev_) {
      ::setenv(name_.c_str(), prev_->c_str(), 1);
    } else {
      ::unsetenv(name_.c_str());
    }
  }

  ScopedEnv(const ScopedEnv &) = delete;
  ScopedEnv &operator=(const ScopedEnv &) = delete;
};

void redirect_stdio_to_devnull() noexcept {
  const int dn = ::open("/dev/null", O_RDWR);
  if (dn >= 0) {
    ::dup2(dn, STDIN_FILENO);
    ::dup2(dn, STDOUT_FILENO);
    ::dup2(dn, STDERR_FILENO);
    if (dn > STDERR_FILENO) {
      ::close(dn);
    }
  }
}

[[nodiscard]] bool waitpid_retry(const pid_t pid, int *status) noexcept {
  for (;;) {
    const pid_t r = ::waitpid(pid, status, 0);
    if (r >= 0) {
      return true;
    }
    if (errno != EINTR) {
      return false;
    }
  }
}

[[nodiscard]] int read_retry_attempt() noexcept {
  const auto v = env_get("BF_RETRY");
  if (!v || v->empty()) {
    return 0;
  }
  int attempt = 0;
  const char *begin = v->data();
  const char *end = begin + v->size();
  const auto [ptr, ec] = std::from_chars(begin, end, attempt);
  if (ec != std::errc{} || ptr != end || attempt < 0) {
    return 0;
  }
  return attempt;
}

[[noreturn]] void recover_by_restart(const LoadError &err,
                                     const RunnerContext &ctx) {
  if (env_has("BF_LOADER_DEBUG")) {
    std::println(stderr, "[loader] {} failed: {}", err.path(), err.what());
  }
  std::error_code ec;
  fs::remove(err.path(), ec);

  const int attempt = read_retry_attempt();
  if (ctx.argv != nullptr && attempt == 0) {
    ::setenv("BF_RETRY", "1", 1);
  } else if (ctx.argv != nullptr && attempt == 1 && err.is_object()) {
    try {
      write_file_exact(get_toolchain().dir / "bf_obj_unsupported",
                       std::string{err.what()} + '\n');
    } catch (...) {
    }
    ::setenv("BF_NO_OBJ", "1", 1);
    ::setenv("BF_RETRY", "2", 1);
  } else {
    throw std::runtime_error{
        std::format("cannot load native code: {}", err.what())};
  }

  ctx.stdin_buf.rewind_for_restart();
  std::fflush(nullptr);
  ::execvp(ctx.argv[0], ctx.argv);
  throw std::runtime_error{std::format("cannot restart: {}", err.what())};
}

[[nodiscard]] std::unique_ptr<LibraryHandle>
load_library_or_recover(const std::string &path, const RunnerContext &ctx) {
  try {
    auto lib = std::make_unique<LibraryHandle>(path);
    ::unsetenv("BF_RETRY");
    return lib;
  } catch (const LoadError &err) {
    recover_by_restart(err, ctx);
  }
}

struct Race {
  pid_t pid{-1};
  bool ready{false};
  bool failed{false};
  std::chrono::steady_clock::time_point start_time{};
  std::chrono::steady_clock::time_point ready_time{};
  double grace_secs{0.0};
};

[[nodiscard]] bool race_poll(void *raw_ctx) {
  auto &r = *static_cast<Race *>(raw_ctx);
  if (r.failed) {
    return false;
  }
  if (r.ready) {
    if (r.grace_secs <= 0.0) {
      return true;
    }
    const double waited = std::chrono::duration<double>(
                              std::chrono::steady_clock::now() - r.ready_time)
                              .count();
    return waited >= r.grace_secs;
  }
  if (r.pid <= 0) {
    return false;
  }
  int st = 0;
  const pid_t w = ::waitpid(r.pid, &st, WNOHANG);
  if (w == r.pid) {
    r.pid = -1;
    if (WIFEXITED(st) && WEXITSTATUS(st) == 0) {
      r.ready = true;
      r.ready_time = std::chrono::steady_clock::now();
      const double compile_secs =
          std::chrono::duration<double>(r.ready_time - r.start_time).count();
      // Если Clang собрался быстро (<120 мс, например factor.b), прерываем JIT
      // сразу; при долгой сборке даём JIT окно доработки, чтобы не выбрасывать
      // почти завершённую работу ради перезапуска -O3 с нуля.
      if (compile_secs < 0.12) {
        r.grace_secs = 0.0;
        return true;
      }
      r.grace_secs = std::min(compile_secs * 0.45, 0.12);
      return false;
    }
    r.failed = true;
  } else if (w < 0 && errno != EINTR) {
    r.pid = -1;
    r.failed = true;
  }
  return false;
}

[[nodiscard]] bool use_jit_tier() noexcept {
  return jit_available() && !env_has("BF_NO_JIT");
}

[[nodiscard]] bool run_tier0(const ProgramIr &prog, const std::string *input,
                             const PollFn poll, void *poll_ctx) {
  if (use_jit_tier()) {
    try {
      return run_jit(prog, input, poll, poll_ctx);
    } catch (const JitError &e) {
      if (env_has("BF_LOADER_DEBUG")) {
        std::println(stderr, "[jit] fallback to interpreter: {}", e.what());
      }
    }
  }
  return run_interp(prog, input, poll, poll_ctx);
}

void upgrade_in_background(const std::string_view program, const Config &cfg,
                           const bool no_parallel,
                           const ProgramIr *prebuilt = nullptr) {
  if (env_has("BF_NO_UPGRADE")) {
    return;
  }
  fs::path marker;
  bool created_marker = false;
  try {
    const BuildPlan up =
        plan_build(program, cfg, false, no_parallel, {}, {}, prebuilt, false);
    if (up.cached) {
      return;
    }
    std::error_code ec;
    marker = up.lib + ".up";
    if (fs::exists(marker, ec)) {
      const auto mtime = fs::last_write_time(marker, ec);
      if (!ec && (fs::file_time_type::clock::now() - mtime) <
                     std::chrono::seconds{60}) {
        return; // Апгрейд уже выполняется другим процессом.
      }
    }
    write_file_exact(marker, "1\n");
    created_marker = true;
    if (spawn_compile_async(program, cfg, false, no_parallel, prebuilt,
                            marker) < 0) {
      fs::remove(marker, ec);
    }
  } catch (const std::exception &) {
    if (created_marker) {
      std::error_code ec;
      fs::remove(marker, ec);
    }
  }
}

void run_tier0_only(const std::string_view program, const std::string_view why,
                    RunnerContext &ctx, const ProgramIr *prebuilt = nullptr) {
  if (!use_jit_tier()) {
    std::println(
        stderr, "warning: native build unavailable; using the interpreter{}",
        env_has("BF_LOADER_DEBUG") ? std::format(" ({})", why) : std::string{});
  } else if (env_has("BF_LOADER_DEBUG")) {
    std::println(stderr, "[runner] native build unavailable ({}); using JIT",
                 why);
  }
  if (program.find(',') != std::string_view::npos) {
    ctx.stdin_buf.preload_if_regular();
  }
  const ProgramIr owned = prebuilt ? ProgramIr{} : compile_ir(program);
  const ProgramIr &prog = prebuilt ? *prebuilt : owned;
  const std::string *input_ptr =
      ctx.stdin_buf.loaded() ? &ctx.stdin_buf.data() : nullptr;
  (void)run_tier0(prog, input_ptr, nullptr, nullptr);
}

void train_pgo(const std::string_view program, const Config &cfg,
               const bool quiet, RunnerContext &ctx,
               const ProgramIr *prebuilt = nullptr) {
  const Toolchain tc = get_toolchain();
  const fs::path prof = pgo_profile_path(program, cfg, tc);
  const auto pid = static_cast<long>(::getpid());
  const fs::path raw =
      tc.dir / std::format("{}.{}.profraw", prof.stem().string(), pid);

  const ScopedEnv prof_env{"LLVM_PROFILE_FILE", raw.string()};

  Config gen_cfg = cfg;
  gen_cfg.pgo = 0;
  const std::string gen =
      build_library(program, gen_cfg, true, ctx.no_parallel,
                    "-fprofile-instr-generate -DBF_PGO", "pgo-gen", prebuilt);

  try {
    if (quiet) {
      const pid_t child = ::fork();
      if (child < 0) {
        throw std::runtime_error{"fork failed for PGO training"};
      }
      if (child == 0) {
        redirect_stdio_to_devnull();
        ::alarm(300);
        try {
          const LibraryHandle lib{gen};
          run_native(lib, ctx.stdin_buf);
          if (lib.dump() != nullptr) {
            lib.dump()();
          }
        } catch (...) {
          ::_exit(1);
        }
        ::_exit(0);
      }
      int st = 0;
      if (!waitpid_retry(child, &st) || !WIFEXITED(st) ||
          WEXITSTATUS(st) != 0) {
        throw std::runtime_error{"PGO training run failed"};
      }
    } else {
      const auto lib = load_library_or_recover(gen, ctx);
      run_native(*lib, ctx.stdin_buf);
      if (lib->dump() != nullptr) {
        lib->dump()();
      }
    }
  } catch (...) {
    std::error_code ec;
    fs::remove(raw, ec);
    throw;
  }

  const fs::path tmp =
      tc.dir / std::format("{}.{}.tmp.profdata", prof.stem().string(), pid);
  const bool merged = merge_profdata(tc, raw, tmp);

  std::error_code ec;
  fs::remove(raw, ec);
  if (!merged) {
    fs::remove(tmp, ec);
    throw std::runtime_error{
        "llvm-profdata merge failed (set BF_PROFDATA to its path)"};
  }
  fs::rename(tmp, prof);
}

[[nodiscard]] double time_variant(const std::string_view program,
                                  const Config &cfg, const int reps,
                                  RunnerContext &ctx,
                                  const ProgramIr *prebuilt) {
  std::string path;
  try {
    path =
        build_library(program, cfg, false, ctx.no_parallel, {}, {}, prebuilt);
  } catch (const std::exception &) {
    return 1e30;
  }

  double best = 1e30;
  for (int r = 0; r < reps; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    const pid_t child = ::fork();
    if (child < 0) {
      return 1e30;
    }
    if (child == 0) {
      redirect_stdio_to_devnull();
      ::alarm(300);
      try {
        const LibraryHandle lib{path};
        run_native(lib, ctx.stdin_buf);
      } catch (...) {
        ::_exit(1);
      }
      ::_exit(0);
    }
    int st = 0;
    if (!waitpid_retry(child, &st)) {
      return 1e30;
    }
    const double dt =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
      return 1e30;
    }
    best = std::min(best, dt);
  }
  return best;
}

} // namespace

export namespace bf {

void load_tuned_config(const std::string_view program, Config &cfg) {
  Toolchain tc;
  try {
    tc = get_toolchain();
  } catch (const std::exception &) {
    return;
  }
  std::ifstream f{tune_file_path(program, tc)};
  Config c;
  if (f >> c.scan >> c.flagset >> c.promote >> c.branchless >> c.unroll >>
          c.strided >> c.pgo &&
      c.is_valid()) {
    cfg = c;
  }
  if (cfg.pgo != 0) {
    std::error_code ec;
    if (!fs::exists(pgo_profile_path(program, cfg, tc), ec)) {
      cfg.pgo = 0;
    }
  }
}

void run_tiered(const std::string_view program, const bool no_cache,
                RunnerContext &ctx) {
  const bool has_input = program.find(',') != std::string_view::npos;
  if (has_input) {
    ctx.stdin_buf.preload_if_regular();
  }

  try {
    (void)get_toolchain();
  } catch (const std::exception &e) {
    run_tier0_only(program, e.what(), ctx);
    return;
  }

  // Быстрый путь (warm): если -O3 кэш уже собран, запускаем его напрямую.
  if (!no_cache) {
    const BuildPlan cached_probe = plan_build(
        program, ctx.cfg, false, ctx.no_parallel, {}, {}, nullptr, false);
    if (cached_probe.cached) {
      const auto lib = load_library_or_recover(cached_probe.lib, ctx);
      run_native(*lib, ctx.stdin_buf);
      return;
    }
  }

  const ProgramIr prog = compile_ir(program);

  // Если pre_evaluate уже полностью вычислил программу, компиляция не нужна.
  if (prog.code.empty() || prog.code[0].op == Op::Halt) {
    if (!prog.pre_output.empty()) {
      (void)write_all(STDOUT_FILENO, prog.pre_output);
    }
    return;
  }

  const auto build_and_run_sync = [&] {
    std::string path;
    try {
      path = build_library(program, ctx.cfg, no_cache, ctx.no_parallel, {}, {},
                           &prog);
    } catch (const std::exception &e) {
      run_tier0_only(program, e.what(), ctx, &prog);
      return;
    }
    const auto lib = load_library_or_recover(path, ctx);
    run_native(*lib, ctx.stdin_buf);
  };

  if (env_has("BF_NO_TIER")) {
    build_and_run_sync();
    return;
  }

  // Живой / pipe stdin (нельзя перемотать после старта): при наличии ARM64 JIT
  // запускаем мгновенно в JIT без ожидания Clang, а для долгих программ
  // прогреваем -O3 кэш в фоне для следующих запусков.
  const bool live_stdin = has_input && !ctx.stdin_buf.loaded();
  if (live_stdin) {
    if (!use_jit_tier()) {
      build_and_run_sync();
      return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    (void)run_tier0(prog, nullptr, nullptr, nullptr);
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    if (!no_cache && ctx.cfg.pgo == 0 && secs > 0.05) {
      upgrade_in_background(program, ctx.cfg, ctx.no_parallel, &prog);
    }
    return;
  }

  // Гонка: Tier 0 (ARM64 JIT или интерпретатор) против фоновой сборки -O3.
  BuildPlan plan;
  try {
    plan = plan_build(program, ctx.cfg, no_cache, ctx.no_parallel, {}, {},
                      &prog, false);
  } catch (const std::exception &e) {
    run_tier0_only(program, e.what(), ctx, &prog);
    return;
  }
  if (plan.cached) {
    const auto lib = load_library_or_recover(plan.lib, ctx);
    run_native(*lib, ctx.stdin_buf);
    return;
  }

  const auto t0 = std::chrono::steady_clock::now();
  Race race;
  race.start_time = t0;
  race.pid =
      spawn_compile_async(program, ctx.cfg, no_cache, ctx.no_parallel, &prog);
  if (race.pid < 0) {
    build_and_run_sync();
    return;
  }

  static const std::string no_input;
  const std::string *input_ptr =
      ctx.stdin_buf.loaded() ? &ctx.stdin_buf.data() : &no_input;
  const bool finished = run_tier0(prog, input_ptr, race_poll, &race);
  if (!finished) {
    const auto lib = load_library_or_recover(plan.lib, ctx);
    run_native(*lib, ctx.stdin_buf);
    return;
  }

  if (race.pid > 0) {
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    if (no_cache || env_has("BF_NO_UPGRADE") || secs < 0.08) {
      ::kill(-race.pid, SIGKILL);
      (void)waitpid_retry(race.pid, nullptr);
      cleanup_child_build_files(plan.lib, race.pid);
    }
  }
}

void run_pgo(const std::string_view program, const bool no_cache,
             RunnerContext &ctx) {
  if (program.find(',') != std::string_view::npos) {
    ctx.stdin_buf.preload_if_regular();
  }
  const Toolchain tc = get_toolchain();
  ctx.cfg.pgo = 1;
  std::error_code ec;
  if (no_cache || !fs::exists(pgo_profile_path(program, ctx.cfg, tc), ec)) {
    const ProgramIr prog = compile_ir(program);
    train_pgo(program, ctx.cfg, false, ctx, &prog);
    // Прогреваем кэш для следующего запуска.
    (void)build_library(program, ctx.cfg, true, ctx.no_parallel, {}, {}, &prog);
    return;
  }
  const std::string path =
      build_library(program, ctx.cfg, no_cache, ctx.no_parallel);
  const auto lib = load_library_or_recover(path, ctx);
  run_native(*lib, ctx.stdin_buf);
}

void run_tune(const std::string_view program, RunnerContext &ctx) {
  if (program.find(',') != std::string_view::npos) {
    throw std::runtime_error{"--tune needs a program without input (',')"};
  }

  const ProgramIr prog = compile_ir(program);

  Config best{};
  double best_t = time_variant(program, best, 3, ctx, &prog);
  if (best_t > 1e29) {
    throw std::runtime_error{"baseline variant failed to build or run"};
  }
  std::println(stderr, "baseline {:<12} {:.3f}s", best.tag(), best_t);

  const auto try_cfg = [&](const Config &cand) {
    const double t = time_variant(program, cand, 3, ctx, &prog);
    std::println(stderr, "         {:<12} {:.3f}s", cand.tag(), t);
    if (t < best_t * 0.98) {
      best_t = t;
      best = cand;
    }
  };

  for (const int v : {1, 0}) {
    Config cand = best;
    cand.scan = v;
    try_cfg(cand);
  }
  {
    Config cand = best;
    cand.strided = 0;
    try_cfg(cand);
  }
  if (best.scan == 3) {
    for (const int v : {2, 6, 8}) {
      Config cand = best;
      cand.unroll = v;
      try_cfg(cand);
    }
  }
  for (int v = 1; v <= 4; ++v) {
    Config cand = best;
    cand.flagset = v;
    try_cfg(cand);
  }
  for (const int v : {1, 2}) {
    Config cand = best;
    cand.branchless = v;
    try_cfg(cand);
  }
  for (const int v : {8, 12, 24, 36, 56}) {
    Config cand = best;
    cand.promote = v;
    try_cfg(cand);
  }

  try {
    train_pgo(program, best, true, ctx, &prog);
    Config cand = best;
    cand.pgo = 1;
    try_cfg(cand);
  } catch (const std::exception &e) {
    std::println(stderr, "         pgo skipped: {}", e.what());
  }

  const Toolchain tc = get_toolchain();
  const fs::path tune_path = tune_file_path(program, tc);
  const fs::path tmp_path =
      tc.dir / std::format("{}.{}.tmp", tune_path.filename().string(),
                           static_cast<long>(::getpid()));
  const std::string text = std::format(
      "{} {} {} {} {} {} {}\n", best.scan, best.flagset, best.promote,
      best.branchless, best.unroll, best.strided, best.pgo);
  write_file_exact(tmp_path, text);
  fs::rename(tmp_path, tune_path);

  ctx.cfg = best;
  std::println(stderr, "selected {} ({:.3f}s)", best.tag(), best_t);
}

} // namespace bf
