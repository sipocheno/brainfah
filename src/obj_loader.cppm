module;

#include <cstdio>
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>

export module bf.obj_loader;

import std;
import bf.config;

export namespace bf {

using RunFn = void (*)(unsigned char *);
using FlushFn = void (*)();
using DumpFn = void (*)();
using SetInputFn = void (*)(const unsigned char *, std::size_t);

class MmapRegion {
  void *ptr_{nullptr};
  std::size_t size_{0};

public:
  constexpr MmapRegion() noexcept = default;
  constexpr MmapRegion(void *ptr, const std::size_t size) noexcept
      : ptr_{ptr}, size_{size} {}

  ~MmapRegion() { reset(); }

  MmapRegion(const MmapRegion &) = delete;
  MmapRegion &operator=(const MmapRegion &) = delete;

  constexpr MmapRegion(MmapRegion &&other) noexcept
      : ptr_{std::exchange(other.ptr_, nullptr)},
        size_{std::exchange(other.size_, 0)} {}

  MmapRegion &operator=(MmapRegion &&other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = std::exchange(other.ptr_, nullptr);
      size_ = std::exchange(other.size_, 0);
    }
    return *this;
  }

  [[nodiscard]] constexpr void *data() const noexcept { return ptr_; }
  [[nodiscard]] unsigned char *bytes() const noexcept {
    return static_cast<unsigned char *>(ptr_);
  }
  [[nodiscard]] constexpr std::size_t size() const noexcept { return size_; }
  [[nodiscard]] explicit constexpr operator bool() const noexcept {
    return ptr_ != nullptr;
  }

  void reset() noexcept {
    if (ptr_ != nullptr && size_ > 0) {
      ::munmap(ptr_, size_);
    }
    ptr_ = nullptr;
    size_ = 0;
  }
};

struct LoadedObject {
  RunFn run{nullptr};
  FlushFn flush{nullptr};
  SetInputFn set_input{nullptr};
  std::vector<MmapRegion> mappings;
};

} // namespace bf

#if defined(__APPLE__) && defined(__aarch64__)

namespace {

using namespace bf;

constexpr std::uint64_t MAX_REGION_BYTES{512ULL << 20};

class ScopedJitWrite {
  bool active_{false};

public:
  explicit ScopedJitWrite(const bool active) noexcept : active_{active} {
    if (active_) {
      pthread_jit_write_protect_np(0);
    }
  }
  ~ScopedJitWrite() { lock(); }

  ScopedJitWrite(const ScopedJitWrite &) = delete;
  ScopedJitWrite &operator=(const ScopedJitWrite &) = delete;

  void lock() noexcept {
    if (active_) {
      pthread_jit_write_protect_np(1);
      active_ = false;
    }
  }
};

struct Section {
  std::uint64_t addr{};
  std::uint64_t size{};
  std::uint32_t off{};
  std::uint32_t reloff{};
  std::uint32_t nreloc{};
  std::uint32_t flags{};
  std::string name;
  std::string seg;
  int kind{0}; // 0 skip, 1 read-only (code/consts), 2 writable data
};

struct Sym {
  std::uint32_t strx{};
  std::uint8_t type{};
  std::uint8_t sect{};
  std::uint64_t value{};
};

struct RawEntry {
  RunFn run{nullptr};
  FlushFn flush{nullptr};
  SetInputFn set_input{nullptr};
  std::uint64_t part{0};
  void **segs{nullptr};
  const std::size_t *nsegs{nullptr};
  std::vector<MmapRegion> mappings;
};

[[noreturn]] void fail(const std::string_view msg) {
  throw std::runtime_error{std::format("object loader: {}", msg)};
}

template <class T> [[nodiscard]] T rd(const unsigned char *p) noexcept {
  T v{};
  std::memcpy(&v, p, sizeof(T));
  return v;
}

template <class T> void wr(unsigned char *p, const T v) noexcept {
  std::memcpy(p, &v, sizeof(T));
}

[[nodiscard]] constexpr bool range_ok(const std::uint64_t off,
                                      const std::uint64_t len,
                                      const std::uint64_t limit) noexcept {
  return off <= limit && len <= limit - off;
}

[[nodiscard]] std::uint64_t checked_add(const std::uint64_t a,
                                        const std::uint64_t b) {
  if (b > std::numeric_limits<std::uint64_t>::max() - a) {
    fail("integer overflow");
  }
  return a + b;
}

[[nodiscard]] std::uint64_t checked_mul(const std::uint64_t a,
                                        const std::uint64_t b) {
  if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
    fail("integer overflow");
  }
  return a * b;
}

[[nodiscard]] std::uint64_t round_up(const std::uint64_t v,
                                     const std::uint64_t a) {
  if (a == 0) {
    fail("invalid alignment");
  }
  const std::uint64_t rem = v % a;
  if (rem == 0) {
    return v;
  }
  return checked_add(v, a - rem);
}

[[nodiscard]] std::string_view cstr_view(const unsigned char *p,
                                         const std::size_t max) noexcept {
  std::size_t n = 0;
  while (n < max && p[n] != 0) {
    ++n;
  }
  return {reinterpret_cast<const char *>(p), n};
}

[[nodiscard]] std::string cstr(const unsigned char *p, const std::size_t max) {
  return std::string{cstr_view(p, max)};
}

[[nodiscard]] std::uint64_t resolve_external_symbol(std::string_view name) {
  if (!name.empty() && name.front() == '_') {
    name.remove_prefix(1);
  }
  if (name == "write") {
    return reinterpret_cast<std::uint64_t>(&::write);
  }
  if (name == "isatty") {
    return reinterpret_cast<std::uint64_t>(&::isatty);
  }
  if (name == "__error") {
    return reinterpret_cast<std::uint64_t>(&::__error);
  }

  static std::unordered_map<std::string, std::uint64_t> cache;
  const std::string key{name};
  if (const auto it = cache.find(key); it != cache.end()) {
    return it->second;
  }
  void *a = ::dlsym(RTLD_DEFAULT, key.c_str());
  if (a == nullptr) {
    fail("unresolved symbol " + key);
  }
  const auto addr = reinterpret_cast<std::uint64_t>(a);
  cache.emplace(key, addr);
  return addr;
}

// jit=true: MAP_JIT для кода (+ RW рядом для данных);
// jit=false: общий RW маппинг, затем mprotect(RX) для секции кода.
[[nodiscard]] RawEntry load_single(const std::span<const unsigned char> f,
                                   const bool jit) {
  const unsigned char *d = f.data();
  const std::uint64_t fsz = f.size();
  if (fsz < 32 || rd<std::uint32_t>(d) != 0xfeedfacfu ||
      rd<std::uint32_t>(d + 4) != 0x0100000cu ||
      rd<std::uint32_t>(d + 12) != 1u) {
    fail("not an arm64 Mach-O object");
  }
  const std::uint32_t ncmds = rd<std::uint32_t>(d + 16);

  std::vector<Section> secs;
  std::vector<Sym> syms;
  std::uint32_t stroff = 0;
  std::uint32_t strsize = 0;
  std::uint64_t cur = 32;

  for (std::uint32_t c = 0; c < ncmds; ++c) {
    if (!range_ok(cur, 8, fsz)) {
      fail("truncated load commands");
    }
    const auto cmd = rd<std::uint32_t>(d + cur);
    const auto csz = rd<std::uint32_t>(d + cur + 4);
    if (csz < 8 || !range_ok(cur, csz, fsz)) {
      fail("bad load command");
    }
    if (cmd == 0x19u) { // LC_SEGMENT_64
      if (csz < 72u) {
        fail("truncated segment command");
      }
      const auto nsects = rd<std::uint32_t>(d + cur + 64);
      const std::uint64_t need = checked_add(72u, checked_mul(nsects, 80u));
      if (need > csz) {
        fail("bad segment section count");
      }
      secs.reserve(secs.size() + nsects);
      for (std::uint32_t s = 0; s < nsects; ++s) {
        const unsigned char *q = d + cur + 72u + std::uint64_t{s} * 80u;
        Section sc;
        sc.name = cstr(q, 16);
        sc.seg = cstr(q + 16, 16);
        sc.addr = rd<std::uint64_t>(q + 32);
        sc.size = rd<std::uint64_t>(q + 40);
        sc.off = rd<std::uint32_t>(q + 48);
        sc.reloff = rd<std::uint32_t>(q + 56);
        sc.nreloc = rd<std::uint32_t>(q + 60);
        sc.flags = rd<std::uint32_t>(q + 64);
        secs.push_back(std::move(sc));
      }
    } else if (cmd == 0x2u) { // LC_SYMTAB
      if (csz < 24u) {
        fail("truncated symtab command");
      }
      const auto symoff = rd<std::uint32_t>(d + cur + 8);
      const auto nsyms = rd<std::uint32_t>(d + cur + 12);
      stroff = rd<std::uint32_t>(d + cur + 16);
      strsize = rd<std::uint32_t>(d + cur + 20);
      if (!range_ok(symoff, checked_mul(nsyms, 16u), fsz) ||
          !range_ok(stroff, strsize, fsz)) {
        fail("bad symtab");
      }
      syms.reserve(nsyms);
      for (std::uint32_t i = 0; i < nsyms; ++i) {
        const unsigned char *q = d + symoff + std::uint64_t{i} * 16u;
        syms.push_back({.strx = rd<std::uint32_t>(q),
                        .type = q[4],
                        .sect = q[5],
                        .value = rd<std::uint64_t>(q + 8)});
      }
    }
    cur += csz;
  }

  // Классификация секций.
  std::uint64_t tmin = ~0ULL;
  std::uint64_t tmax = 0;
  std::uint64_t dmin = ~0ULL;
  std::uint64_t dmax = 0;
  for (auto &s : secs) {
    const std::uint32_t type = s.flags & 0xffu;
    if (s.seg == "__LD" || s.seg == "__DWARF" || s.name == "__eh_frame" ||
        (s.flags & 0x02000000u) != 0) {
      s.kind = 0;
      continue;
    }
    if (type >= 0x11u && type <= 0x14u) {
      fail("thread-local data");
    }
    const bool zerofill = type == 1u || type == 0xcu;
    const bool writable = zerofill || s.name == "__data" || s.name == "__bss" ||
                          s.name == "__common" ||
                          (s.seg == "__DATA" && s.name != "__const");
    s.kind = writable ? 2 : 1;
    if (!zerofill && s.size > 0 && !range_ok(s.off, s.size, fsz)) {
      fail("section out of file");
    }
    if (s.size == 0) {
      continue;
    }
    const std::uint64_t end_addr = checked_add(s.addr, s.size);
    if (writable) {
      dmin = std::min(dmin, s.addr);
      dmax = std::max(dmax, end_addr);
    } else {
      tmin = std::min(tmin, s.addr);
      tmax = std::max(tmax, end_addr);
    }
  }
  if (tmin == ~0ULL) {
    fail("no code");
  }

  // Точный подсчёт слотов под внешние переходы и GOT.
  std::vector<std::uint8_t> needs_slot(syms.size(), 0U);
  std::uint64_t stub_count = 0;
  for (const auto &s : secs) {
    if (s.kind == 0 || s.nreloc == 0) {
      continue;
    }
    if (!range_ok(s.reloff, checked_mul(s.nreloc, 8u), fsz)) {
      fail("relocations out of file");
    }
    for (std::uint32_t r = 0; r < s.nreloc; ++r) {
      const unsigned char *rp = d + s.reloff + std::uint64_t{r} * 8u;
      const auto info = rd<std::uint32_t>(rp + 4);
      const std::uint32_t symnum = info & 0xffffffu;
      const bool ext = ((info >> 27U) & 1u) != 0;
      const std::uint32_t type = info >> 28U;
      if (ext && symnum < syms.size()) {
        const bool is_def = (syms[symnum].type & 0x0eu) == 0x0eu;
        if ((type == 2u && !is_def) || type == 5u || type == 6u) {
          if (needs_slot[symnum] == 0U) {
            needs_slot[symnum] = 1U;
            ++stub_count;
          }
        }
      }
    }
  }

  const long raw_pg = ::sysconf(_SC_PAGESIZE);
  if (raw_pg <= 0) {
    fail("invalid page size");
  }
  const auto pg = static_cast<std::uint64_t>(raw_pg);
  const std::uint64_t tbase = (tmin / pg) * pg;
  const std::uint64_t text_len = round_up(tmax - tbase, 16u);
  const std::uint64_t stub_off = text_len;
  const std::uint64_t stub_bytes = checked_mul(stub_count, 32u);
  const std::uint64_t csize = round_up(checked_add(stub_off, stub_bytes), pg);
  const bool has_data = dmin != ~0ULL;
  const std::uint64_t dbase = has_data ? (dmin / pg) * pg : 0;
  const std::uint64_t dsize = has_data ? round_up(dmax - dbase, pg) : 0;

  if (csize > MAX_REGION_BYTES || dsize > MAX_REGION_BYTES) {
    fail("object mapping exceeds safety limit");
  }

  // Выделение памяти через RAII (гарантированное munmap при исключении).
  RawEntry entry;
  unsigned char *code = nullptr;
  unsigned char *data = nullptr;
  if (jit) {
    void *m = ::mmap(nullptr, static_cast<std::size_t>(csize),
                     PROT_READ | PROT_WRITE | PROT_EXEC,
                     MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
    if (m == MAP_FAILED) {
      fail("mmap(MAP_JIT) failed");
    }
    entry.mappings.emplace_back(m, static_cast<std::size_t>(csize));
    code = entry.mappings.back().bytes();

    if (dsize > 0) {
      void *dm = ::mmap(code + csize, static_cast<std::size_t>(dsize),
                        PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
      if (dm == MAP_FAILED) {
        fail("mmap(data) failed");
      }
      entry.mappings.emplace_back(dm, static_cast<std::size_t>(dsize));
      data = entry.mappings.back().bytes();

      const auto a = reinterpret_cast<std::uintptr_t>(code);
      const auto b = reinterpret_cast<std::uintptr_t>(data);
      const std::uintptr_t lo = std::min(a, b);
      const std::uintptr_t hi = std::max(a, b);
      const std::uint64_t span = checked_add(
          static_cast<std::uint64_t>(hi - lo), checked_add(csize, dsize));
      if (span > 0x70000000ULL) {
        fail("data region too far from code");
      }
    }
  } else {
    const std::uint64_t map_total = checked_add(csize, dsize);
    void *m = ::mmap(nullptr, static_cast<std::size_t>(map_total),
                     PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (m == MAP_FAILED) {
      fail("mmap failed");
    }
    entry.mappings.emplace_back(m, static_cast<std::size_t>(map_total));
    code = entry.mappings.back().bytes();
    data = dsize > 0 ? code + csize : nullptr;
  }

  const auto sec_ptr = [&](const Section &s,
                           const std::uint64_t off_in_sec) -> unsigned char * {
    if (s.kind == 1) {
      return code + (s.addr - tbase) + off_in_sec;
    }
    return data + (s.addr - dbase) + off_in_sec;
  };
  const auto sec_new = [&](const Section &s) -> std::uint64_t {
    if (s.kind == 1) {
      return reinterpret_cast<std::uint64_t>(code) + (s.addr - tbase);
    }
    return reinterpret_cast<std::uint64_t>(data) + (s.addr - dbase);
  };

  // Слоты символов: 32 байта = [ldr x16,#16 ; br x16 ; pad ; 8-байтный адрес].
  std::vector<std::int64_t> slot(syms.size(), -1);
  std::uint64_t nslots = 0;

  const auto strtab_view = [&](const Sym &y) -> std::string_view {
    if (y.strx >= strsize) {
      fail("bad string index");
    }
    return cstr_view(d + stroff + y.strx, strsize - y.strx);
  };

  const auto sym_addr = [&](const std::size_t i) -> std::uint64_t {
    const Sym &y = syms[i];
    if ((y.type & 0xe0u) != 0) {
      fail("stab symbol referenced");
    }
    const unsigned t = y.type & 0x0eu;
    if (t == 0x0eu) {
      if (y.sect == 0 || y.sect > secs.size()) {
        fail("bad symbol section");
      }
      const Section &s = secs[y.sect - 1u];
      if (s.kind == 0) {
        fail("symbol in skipped section");
      }
      if (y.value < s.addr || (y.value - s.addr) > s.size) {
        fail("symbol value outside section");
      }
      return sec_new(s) + (y.value - s.addr);
    }
    if (t == 0 && y.value == 0) {
      return resolve_external_symbol(strtab_view(y));
    }
    fail("unsupported symbol type");
  };

  const auto slot_of = [&](const std::size_t i) -> std::uint64_t {
    if (slot[i] < 0) {
      if (nslots >= stub_count) {
        fail("stub table overflow");
      }
      const std::uint64_t off = stub_off + nslots++ * 32u;
      unsigned char *q = code + off;
      wr<std::uint32_t>(q, 0x58000090u);     // ldr x16, #16
      wr<std::uint32_t>(q + 4, 0xd61f0200u); // br x16
      wr<std::uint64_t>(q + 16, sym_addr(i));
      slot[i] = static_cast<std::int64_t>(off);
    }
    return static_cast<std::uint64_t>(slot[i]);
  };

  const auto code_abs = [&](const std::uint64_t off) noexcept {
    return reinterpret_cast<std::uint64_t>(code) + off;
  };

  const auto patch_adrp = [&](unsigned char *loc, const std::uint64_t P,
                              const std::uint64_t T) {
    const std::int64_t dd = static_cast<std::int64_t>(T >> 12U) -
                            static_cast<std::int64_t>(P >> 12U);
    if (dd < -(1LL << 20) || dd >= (1LL << 20)) {
      fail("adrp out of range");
    }
    auto ins = rd<std::uint32_t>(loc);
    if ((ins & 0x9f000000u) != 0x90000000u) {
      fail("expected adrp");
    }
    const auto imm = static_cast<std::uint32_t>(dd) & 0x1fffffu;
    ins = (ins & 0x9f00001fu) | ((imm & 3u) << 29U) | ((imm >> 2U) << 5U);
    wr(loc, ins);
  };

  const auto patch_pageoff = [&](unsigned char *loc, const std::uint64_t T) {
    auto ins = rd<std::uint32_t>(loc);
    const auto low = static_cast<std::uint32_t>(T & 0xfffu);
    std::uint32_t imm12 = 0;
    if ((ins & 0x3b000000u) == 0x39000000u) {
      std::uint32_t size = ins >> 30U;
      if (((ins >> 26U) & 1u) != 0 && size == 0 && ((ins >> 23U) & 1u) != 0) {
        size = 4;
      }
      if ((low & ((1u << size) - 1u)) != 0) {
        fail("misaligned pageoff");
      }
      imm12 = low >> size;
    } else if ((ins & 0xffc00000u) == 0x91000000u) {
      // 64-bit ADD (immediate), sh == 0 (без LSL #12).
      imm12 = low;
    } else {
      fail("unsupported pageoff instruction");
    }
    ins = (ins & ~(0xfffu << 10U)) | (imm12 << 10U);
    wr(loc, ins);
  };

  {
    ScopedJitWrite jit_write{jit};

    for (const auto &s : secs) {
      if (s.kind == 0 || s.size == 0) {
        continue;
      }
      const std::uint32_t type = s.flags & 0xffu;
      if (type == 1u || type == 0xcu) {
        continue; // MAP_ANON уже обнулён ОС
      }
      std::memcpy(sec_ptr(s, 0), d + s.off, static_cast<std::size_t>(s.size));
    }

    for (const auto &s : secs) {
      if (s.kind == 0 || s.nreloc == 0) {
        continue;
      }
      std::int64_t addend = 0;
      bool have_addend = false;
      bool sub_pending = false;
      std::uint64_t sub_raddr = 0;
      std::uint32_t sub_len = 0;
      std::uint64_t sub_val = 0;

      for (std::uint32_t r = 0; r < s.nreloc; ++r) {
        const unsigned char *rp = d + s.reloff + std::uint64_t{r} * 8u;
        const auto raddr = rd<std::int32_t>(rp);
        const auto info = rd<std::uint32_t>(rp + 4);
        if (raddr < 0) {
          fail("scattered relocation");
        }
        const std::uint32_t symnum = info & 0xffffffu;
        const bool ext = ((info >> 27U) & 1u) != 0;
        const std::uint32_t len = (info >> 25U) & 3u;
        const std::uint32_t type = info >> 28U;

        if (type == 10u) { // ARM64_RELOC_ADDEND
          if (sub_pending) {
            fail("addend inside subtractor pair");
          }
          addend = static_cast<std::int64_t>(
              static_cast<std::int32_t>(symnum << 8U) >> 8);
          have_addend = true;
          continue;
        }

        const auto raddr_u = static_cast<std::uint64_t>(raddr);
        const std::uint64_t width = (len == 3u) ? 8u : 4u;
        if (!range_ok(raddr_u, width, s.size)) {
          fail("reloc outside section");
        }
        if (type != 0u && type != 1u && (raddr_u & 3u) != 0) {
          fail("unaligned instruction relocation");
        }

        unsigned char *loc = sec_ptr(s, raddr_u);
        const std::uint64_t P = sec_new(s) + raddr_u;
        const std::int64_t add = have_addend ? addend : 0;
        const bool had = have_addend;
        have_addend = false;
        addend = 0;

        const Section *tsec = nullptr;
        std::uint64_t S = 0;
        if (ext) {
          if (symnum >= syms.size()) {
            fail("bad symbol index");
          }
        } else {
          if (symnum == 0 || symnum > secs.size()) {
            fail("bad section ordinal");
          }
          tsec = &secs[symnum - 1u];
          if (tsec->kind == 0) {
            fail("reloc targets skipped section");
          }
          S = sec_new(*tsec);
        }

        const auto defined = [&](const std::size_t idx) noexcept {
          return (syms[idx].type & 0x0eu) == 0x0eu;
        };

        if (sub_pending) {
          if (type != 0u || raddr_u != sub_raddr || len != sub_len || !ext ||
              had) {
            fail("malformed subtractor relocation pair");
          }
          const std::uint64_t minuend = sym_addr(symnum);
          const std::uint64_t diff_u = minuend - sub_val;
          if (len == 3u) {
            wr<std::uint64_t>(loc, diff_u + rd<std::uint64_t>(loc));
          } else {
            const std::int64_t v =
                static_cast<std::int64_t>(diff_u) +
                static_cast<std::int64_t>(rd<std::int32_t>(loc));
            if (v < std::numeric_limits<std::int32_t>::min() ||
                v > static_cast<std::int64_t>(
                        std::numeric_limits<std::uint32_t>::max())) {
              fail("32-bit subtractor relocation overflow");
            }
            wr<std::uint32_t>(loc, static_cast<std::uint32_t>(v));
          }
          sub_pending = false;
          continue;
        }

        switch (type) {
        case 0u: { // ARM64_RELOC_UNSIGNED
          if (len != 3u) {
            fail("unsupported pointer width");
          }
          if (had && add != 0) {
            fail("unexpected addend for unsigned relocation");
          }
          const auto cur_v = rd<std::uint64_t>(loc);
          if (ext) {
            wr<std::uint64_t>(loc, sym_addr(symnum) + cur_v);
          } else {
            wr<std::uint64_t>(loc, cur_v + (S - tsec->addr));
          }
          break;
        }
        case 1u: { // ARM64_RELOC_SUBTRACTOR
          if ((len != 2u && len != 3u) || !ext || had || !defined(symnum)) {
            fail("unsupported subtractor relocation");
          }
          sub_pending = true;
          sub_raddr = raddr_u;
          sub_len = len;
          sub_val = sym_addr(symnum);
          break;
        }
        case 2u: { // ARM64_RELOC_BRANCH26
          if (s.kind != 1) {
            fail("branch in data section");
          }
          std::uint64_t T = 0;
          if (ext) {
            if (defined(symnum)) {
              T = sym_addr(symnum) + static_cast<std::uint64_t>(add);
            } else {
              if (had && add != 0) {
                fail("non-zero addend on external branch");
              }
              T = code_abs(slot_of(symnum));
            }
          } else {
            if ((rd<std::uint32_t>(loc) & 0x03ffffffu) != 0) {
              fail("nonzero embedded branch offset");
            }
            T = S + static_cast<std::uint64_t>(add);
          }
          const std::int64_t dd = static_cast<std::int64_t>(T - P);
          if ((dd & 3) != 0 || dd < -(1LL << 27) || dd >= (1LL << 27)) {
            fail("branch out of range");
          }
          auto ins = rd<std::uint32_t>(loc);
          if ((ins & 0x7c000000u) != 0x14000000u) {
            fail("expected b/bl");
          }
          ins = (ins & 0xfc000000u) |
                (static_cast<std::uint32_t>(dd >> 2) & 0x03ffffffu);
          wr(loc, ins);
          break;
        }
        case 3u:   // ARM64_RELOC_PAGE21
        case 4u: { // ARM64_RELOC_PAGEOFF12
          std::uint64_t T = 0;
          if (ext) {
            if (!defined(symnum)) {
              fail("direct reference to undefined data symbol");
            }
            T = sym_addr(symnum) + static_cast<std::uint64_t>(add);
          } else {
            const auto ins0 = rd<std::uint32_t>(loc);
            if (type == 3u ? (ins0 & 0x60ffffe0u) != 0
                           : (ins0 & (0xfffu << 10U)) != 0) {
              fail("nonzero embedded page offset");
            }
            T = S + static_cast<std::uint64_t>(add);
          }
          if (type == 3u) {
            patch_adrp(loc, P, T);
          } else {
            patch_pageoff(loc, T);
          }
          break;
        }
        case 5u:   // ARM64_RELOC_GOT_LOAD_PAGE21
        case 6u: { // ARM64_RELOC_GOT_LOAD_PAGEOFF12
          if (!ext) {
            fail("non-extern GOT relocation");
          }
          if (had && add != 0) {
            fail("non-zero addend on GOT relocation");
          }
          const std::uint64_t G = code_abs(slot_of(symnum) + 16u);
          if (type == 5u) {
            patch_adrp(loc, P, G);
          } else {
            auto ins = rd<std::uint32_t>(loc);
            if ((ins & 0xffc00000u) != 0xf9400000u) {
              fail("expected 64-bit ldr for GOT");
            }
            if ((G & 7u) != 0) {
              fail("misaligned GOT slot");
            }
            ins = (ins & ~(0xfffu << 10U)) |
                  ((static_cast<std::uint32_t>(G & 0xfffu) >> 3U) << 10U);
            wr(loc, ins);
          }
          break;
        }
        default:
          fail(std::format("unsupported relocation type {}", type));
        }
      }

      if (sub_pending) {
        fail("dangling subtractor relocation");
      }
    }

    jit_write.lock();
  }

  if (!jit) {
    if (::mprotect(code, static_cast<std::size_t>(csize),
                   PROT_READ | PROT_EXEC) != 0) {
      fail("mprotect(RX) failed");
    }
  }
  __builtin___clear_cache(reinterpret_cast<char *>(code),
                          reinterpret_cast<char *>(code + csize));

  const auto find_sym = [&](const std::string_view want) -> std::uint64_t {
    for (std::size_t i = 0; i < syms.size(); ++i) {
      if ((syms[i].type & 0xeeu) != 0x0eu) {
        continue; // N_SECT | N_EXT
      }
      if (strtab_view(syms[i]) == want) {
        return sym_addr(i);
      }
    }
    return 0;
  };

  const std::uint64_t a_run = find_sym("_bf_run");
  entry.part = find_sym("_bf_part");
  entry.segs = reinterpret_cast<void **>(find_sym("_bf_segs"));
  entry.nsegs = reinterpret_cast<const std::size_t *>(find_sym("_bf_nsegs"));
  if (a_run == 0 && entry.part == 0) {
    fail("bf_run not found");
  }
  if (a_run != 0) {
    entry.run = reinterpret_cast<RunFn>(a_run);
  }
  entry.flush = reinterpret_cast<FlushFn>(find_sym("_bf_flush_out"));
  entry.set_input = reinterpret_cast<SetInputFn>(find_sym("_bf_set_input"));

  return entry;
}

[[nodiscard]] RawEntry load_buf(const std::span<const unsigned char> buf) {
  try {
    return load_single(buf, true);
  } catch (const std::exception &e) {
    if (env_has("BF_LOADER_DEBUG")) {
      std::println(stderr, "[loader] jit mode: {}", e.what());
    }
  }
  return load_single(buf, false);
}

// Формат контейнера параллельной сборки:
// "BFMO1 <count>\n", далее для каждого объекта "<size>\n<bytes>".
[[nodiscard]] LoadedObject
load_container(const std::span<const unsigned char> buf) {
  std::size_t pos = 6;
  const auto read_num = [&]() -> std::size_t {
    std::size_t v = 0;
    bool any = false;
    while (pos < buf.size() && buf[pos] >= '0' && buf[pos] <= '9') {
      v = v * 10 + static_cast<std::size_t>(buf[pos] - '0');
      ++pos;
      any = true;
      if (v > (std::size_t{1} << 40)) {
        fail("bad container");
      }
    }
    if (!any || pos >= buf.size() || buf[pos] != '\n') {
      fail("bad container header");
    }
    ++pos;
    return v;
  };

  const std::size_t n = read_num();
  if (n < 2 || n > 64) {
    fail("bad container count");
  }

  std::vector<RawEntry> parts;
  parts.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t sz = read_num();
    if (sz > buf.size() - pos) {
      fail("truncated container");
    }
    parts.push_back(load_buf(buf.subspan(pos, sz)));
    pos += sz;
  }
  if (pos != buf.size()) {
    fail("trailing bytes in container");
  }

  RawEntry &main = parts[0];
  if (main.run == nullptr || main.segs == nullptr || main.nsegs == nullptr) {
    fail("main unit of container is incomplete");
  }
  if (*main.nsegs != n - 1) {
    fail("container part count mismatch with bf_nsegs");
  }

  LoadedObject out;
  out.run = main.run;
  out.flush = main.flush;
  out.set_input = main.set_input;

  for (std::size_t i = 1; i < n; ++i) {
    if (parts[i].part == 0) {
      fail("part without entry point");
    }
    main.segs[i - 1] = reinterpret_cast<void *>(parts[i].part);
  }
  for (auto &p : parts) {
    for (auto &m : p.mappings) {
      out.mappings.push_back(std::move(m));
    }
  }
  return out;
}

} // namespace

export namespace bf {

[[nodiscard]] LoadedObject load_object_file(const std::string_view path) {
  const std::string raw = read_source_file(path);
  if (raw.empty()) {
    fail("empty object");
  }
  const std::span<const unsigned char> buf{
      reinterpret_cast<const unsigned char *>(raw.data()), raw.size()};

  if (buf.size() > 6 && std::memcmp(buf.data(), "BFMO1 ", 6) == 0) {
    return load_container(buf);
  }
  RawEntry e = load_buf(buf);
  if (e.run == nullptr) {
    fail("bf_run not found");
  }
  return LoadedObject{.run = e.run,
                      .flush = e.flush,
                      .set_input = e.set_input,
                      .mappings = std::move(e.mappings)};
}

} // namespace bf

#else

export namespace bf {

[[nodiscard]] LoadedObject load_object_file(const std::string_view) {
  throw std::runtime_error{"object loader is only supported on macOS/arm64"};
}

} // namespace bf

#endif
