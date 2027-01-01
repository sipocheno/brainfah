module;

#include <cstddef>
#include <errno.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>

export module bf.jit;

import std;
import bf.config;
import bf.ir;
import bf.obj_loader;
import bf.runtime;

export namespace bf {

class JitError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

[[nodiscard]] constexpr bool jit_available() noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
  return true;
#else
  return false;
#endif
}

// Возвращает true, если программа завершилась в JIT (вывод сброшен),
// и false, если выполнение прервано ради переключения на нативный -O3 код.
[[nodiscard]] bool run_jit(const ProgramIr &prog, const std::string *input,
                           PollFn poll, void *poll_ctx);

} // namespace bf

#if defined(__APPLE__) && defined(__aarch64__)

namespace {

using namespace bf;

// --- NEON-хелперы для JIT-кода (аналогичны codegen.cppm) ---

using v16u8 = std::uint8_t __attribute__((vector_size(16)));

[[nodiscard]] inline __attribute__((always_inline)) std::uint64_t
neon_zero_mask(const v16u8 v) noexcept {
  std::uint64_t mask = 0;
  v16u8 t;
  __asm__("cmeq %1.16b, %2.16b, #0\n\t"
          "shrn %1.8b, %1.8h, #4\n\t"
          "fmov %0, %d1"
          : "=r"(mask), "=&w"(t)
          : "w"(v));
  return mask;
}

[[nodiscard]] inline __attribute__((always_inline)) v16u8
neon_min(const v16u8 a, const v16u8 b) noexcept {
  v16u8 r;
  __asm__("umin %0.16b, %1.16b, %2.16b" : "=w"(r) : "w"(a), "w"(b));
  return r;
}

unsigned char *jit_scan_r1(unsigned char *p) noexcept {
  const std::uintptr_t mis = reinterpret_cast<std::uintptr_t>(p) & 15U;
  unsigned char *q = p - mis;
  v16u8 v;
  std::memcpy(&v, q, 16);
  std::uint64_t mask = neon_zero_mask(v) >> (mis * 4U);
  if (mask != 0) {
    return p + (static_cast<std::size_t>(__builtin_ctzll(mask)) >> 2U);
  }
  q += 16;
  if ((reinterpret_cast<std::uintptr_t>(q) & 16U) != 0) {
    std::memcpy(&v, q, 16);
    mask = neon_zero_mask(v);
    if (mask != 0) {
      return q + (static_cast<std::size_t>(__builtin_ctzll(mask)) >> 2U);
    }
    q += 16;
  }
  for (;;) {
    v16u8 v0;
    v16u8 v1;
    std::memcpy(&v0, q, 16);
    std::memcpy(&v1, q + 16, 16);
    if (neon_zero_mask(neon_min(v0, v1)) != 0) {
      if (const std::uint64_t m0 = neon_zero_mask(v0); m0 != 0) {
        return q + (static_cast<std::size_t>(__builtin_ctzll(m0)) >> 2U);
      }
      const std::uint64_t m1 = neon_zero_mask(v1);
      return q + 16 + (static_cast<std::size_t>(__builtin_ctzll(m1)) >> 2U);
    }
    q += 32;
  }
}

unsigned char *jit_scan_l1(unsigned char *p) noexcept {
  const std::uintptr_t mis = reinterpret_cast<std::uintptr_t>(p) & 15U;
  unsigned char *q = p - mis;
  v16u8 v;
  std::memcpy(&v, q, 16);
  std::uint64_t mask = neon_zero_mask(v) << ((15U - mis) * 4U);
  if (mask != 0) {
    return p - (static_cast<std::size_t>(__builtin_clzll(mask)) >> 2U);
  }
  if ((reinterpret_cast<std::uintptr_t>(q) & 16U) != 0) {
    q -= 16;
    std::memcpy(&v, q, 16);
    mask = neon_zero_mask(v);
    if (mask != 0) {
      return q + 15 - (static_cast<std::size_t>(__builtin_clzll(mask)) >> 2U);
    }
  }
  for (;;) {
    q -= 32;
    v16u8 v0;
    v16u8 v1;
    std::memcpy(&v0, q, 16);
    std::memcpy(&v1, q + 16, 16);
    if (neon_zero_mask(neon_min(v0, v1)) != 0) {
      if (const std::uint64_t m1 = neon_zero_mask(v1); m1 != 0) {
        return q + 31 - (static_cast<std::size_t>(__builtin_clzll(m1)) >> 2U);
      }
      const std::uint64_t m0 = neon_zero_mask(v0);
      return q + 15 - (static_cast<std::size_t>(__builtin_clzll(m0)) >> 2U);
    }
  }
}

unsigned char *jit_clear_r1(unsigned char *p) noexcept {
  const v16u8 zero{};
  while ((reinterpret_cast<std::uintptr_t>(p) & 15U) != 0) {
    if (*p == 0) {
      return p;
    }
    *p++ = 0;
  }
  for (;;) {
    v16u8 v;
    std::memcpy(&v, p, 16);
    const std::uint64_t mask = neon_zero_mask(v);
    if (mask != 0) {
      const std::size_t k =
          static_cast<std::size_t>(__builtin_ctzll(mask)) >> 2U;
      for (std::size_t i = 0; i < k; ++i) {
        p[i] = 0;
      }
      return p + k;
    }
    std::memcpy(p, &zero, 16);
    p += 16;
  }
}

unsigned char *jit_clear_l1(unsigned char *p) noexcept {
  const v16u8 zero{};
  while ((reinterpret_cast<std::uintptr_t>(p) & 15U) != 0) {
    if (*p == 0) {
      return p;
    }
    *p-- = 0;
  }
  if (*p == 0) {
    return p;
  }
  *p = 0;
  for (;;) {
    p -= 16;
    v16u8 v;
    std::memcpy(&v, p, 16);
    const std::uint64_t mask = neon_zero_mask(v);
    if (mask != 0) {
      const std::size_t k =
          15U - (static_cast<std::size_t>(__builtin_clzll(mask)) >> 2U);
      for (std::size_t i = k + 1U; i < 16U; ++i) {
        p[i] = 0;
      }
      return p + k;
    }
    std::memcpy(p, &zero, 16);
  }
}

unsigned char *jit_scan_p2(unsigned char *p) noexcept {
  for (;;) {
    if ((reinterpret_cast<std::uintptr_t>(p) & 4095U) <= 4064U) {
      std::uint64_t mask = 0;
      __asm__("ld2 {v0.16b, v1.16b}, [%1]\n\t"
              "cmeq v0.16b, v0.16b, #0\n\t"
              "shrn v0.8b, v0.8h, #4\n\t"
              "fmov %0, d0"
              : "=r"(mask)
              : "r"(p)
              : "v0", "v1", "memory");
      if (mask != 0) {
        return p +
               ((static_cast<std::size_t>(__builtin_ctzll(mask)) >> 2U) * 2U);
      }
      p += 32;
    } else {
      if (*p == 0) {
        return p;
      }
      p += 2;
    }
  }
}

unsigned char *jit_scan_n2(unsigned char *p) noexcept {
  for (;;) {
    const std::uintptr_t off = reinterpret_cast<std::uintptr_t>(p) & 4095U;
    if (off >= 30U && off <= 4094U) {
      unsigned char *q = p - 30;
      std::uint64_t mask = 0;
      __asm__("ld2 {v0.16b, v1.16b}, [%1]\n\t"
              "cmeq v0.16b, v0.16b, #0\n\t"
              "shrn v0.8b, v0.8h, #4\n\t"
              "fmov %0, d0"
              : "=r"(mask)
              : "r"(q)
              : "v0", "v1", "memory");
      if (mask != 0) {
        return p -
               ((static_cast<std::size_t>(__builtin_clzll(mask)) >> 2U) * 2U);
      }
      p -= 32;
    } else {
      if (*p == 0) {
        return p;
      }
      p -= 2;
    }
  }
}

unsigned char *jit_scan_p3(unsigned char *p) noexcept {
  for (;;) {
    if ((reinterpret_cast<std::uintptr_t>(p) & 4095U) <= 4048U) {
      std::uint64_t mask = 0;
      __asm__("ld3 {v0.16b, v1.16b, v2.16b}, [%1]\n\t"
              "cmeq v0.16b, v0.16b, #0\n\t"
              "shrn v0.8b, v0.8h, #4\n\t"
              "fmov %0, d0"
              : "=r"(mask)
              : "r"(p)
              : "v0", "v1", "v2", "memory");
      if (mask != 0) {
        return p +
               ((static_cast<std::size_t>(__builtin_ctzll(mask)) >> 2U) * 3U);
      }
      p += 48;
    } else {
      if (*p == 0) {
        return p;
      }
      p += 3;
    }
  }
}

unsigned char *jit_scan_n3(unsigned char *p) noexcept {
  for (;;) {
    const std::uintptr_t off = reinterpret_cast<std::uintptr_t>(p) & 4095U;
    if (off >= 45U && off <= 4093U) {
      unsigned char *q = p - 45;
      std::uint64_t mask = 0;
      __asm__("ld3 {v0.16b, v1.16b, v2.16b}, [%1]\n\t"
              "cmeq v0.16b, v0.16b, #0\n\t"
              "shrn v0.8b, v0.8h, #4\n\t"
              "fmov %0, d0"
              : "=r"(mask)
              : "r"(q)
              : "v0", "v1", "v2", "memory");
      if (mask != 0) {
        return p -
               ((static_cast<std::size_t>(__builtin_clzll(mask)) >> 2U) * 3U);
      }
      p -= 48;
    } else {
      if (*p == 0) {
        return p;
      }
      p -= 3;
    }
  }
}

unsigned char *jit_scan_p4(unsigned char *p) noexcept {
  for (;;) {
    if ((reinterpret_cast<std::uintptr_t>(p) & 4095U) <= 4032U) {
      std::uint64_t mask = 0;
      __asm__("ld4 {v0.16b, v1.16b, v2.16b, v3.16b}, [%1]\n\t"
              "cmeq v0.16b, v0.16b, #0\n\t"
              "shrn v0.8b, v0.8h, #4\n\t"
              "fmov %0, d0"
              : "=r"(mask)
              : "r"(p)
              : "v0", "v1", "v2", "v3", "memory");
      if (mask != 0) {
        return p +
               ((static_cast<std::size_t>(__builtin_ctzll(mask)) >> 2U) * 4U);
      }
      p += 64;
    } else {
      if (*p == 0) {
        return p;
      }
      p += 4;
    }
  }
}

unsigned char *jit_scan_n4(unsigned char *p) noexcept {
  for (;;) {
    const std::uintptr_t off = reinterpret_cast<std::uintptr_t>(p) & 4095U;
    if (off >= 60U && off <= 4092U) {
      unsigned char *q = p - 60;
      std::uint64_t mask = 0;
      __asm__("ld4 {v0.16b, v1.16b, v2.16b, v3.16b}, [%1]\n\t"
              "cmeq v0.16b, v0.16b, #0\n\t"
              "shrn v0.8b, v0.8h, #4\n\t"
              "fmov %0, d0"
              : "=r"(mask)
              : "r"(q)
              : "v0", "v1", "v2", "v3", "memory");
      if (mask != 0) {
        return p -
               ((static_cast<std::size_t>(__builtin_clzll(mask)) >> 2U) * 4U);
      }
      p -= 64;
    } else {
      if (*p == 0) {
        return p;
      }
      p -= 4;
    }
  }
}

unsigned char *jit_scan_p8(unsigned char *p) noexcept {
  for (;;) {
    if ((reinterpret_cast<std::uintptr_t>(p) & 4095U) <= 4032U) {
      std::uint64_t mask = 0;
      __asm__("ld4 {v0.8h, v1.8h, v2.8h, v3.8h}, [%1]\n\t"
              "xtn v0.8b, v0.8h\n\t"
              "cmeq v0.8b, v0.8b, #0\n\t"
              "fmov %0, d0"
              : "=r"(mask)
              : "r"(p)
              : "v0", "v1", "v2", "v3", "memory");
      if (mask != 0) {
        return p +
               ((static_cast<std::size_t>(__builtin_ctzll(mask)) >> 3U) * 8U);
      }
      p += 64;
    } else {
      if (*p == 0) {
        return p;
      }
      p += 8;
    }
  }
}

unsigned char *jit_scan_n8(unsigned char *p) noexcept {
  for (;;) {
    const std::uintptr_t off = reinterpret_cast<std::uintptr_t>(p) & 4095U;
    if (off >= 56U && off <= 4088U) {
      unsigned char *q = p - 56;
      std::uint64_t mask = 0;
      __asm__("ld4 {v0.8h, v1.8h, v2.8h, v3.8h}, [%1]\n\t"
              "xtn v0.8b, v0.8h\n\t"
              "cmeq v0.8b, v0.8b, #0\n\t"
              "fmov %0, d0"
              : "=r"(mask)
              : "r"(q)
              : "v0", "v1", "v2", "v3", "memory");
      if (mask != 0) {
        return p -
               ((static_cast<std::size_t>(__builtin_clzll(mask)) >> 3U) * 8U);
      }
      p -= 64;
    } else {
      if (*p == 0) {
        return p;
      }
      p -= 8;
    }
  }
}

// --- Состояние выполнения и ABI-структура (передаётся в x20) ---

using ScanFn = unsigned char *(*)(unsigned char *);

struct JitAbi {
  void *state;
  char *out_cur;
  char *out_end;
  char *(*fn_flush)(JitAbi *, char *);
  std::uint64_t (*fn_in)(JitAbi *, char *);
  std::uint64_t (*fn_poll)(JitAbi *);
  ScanFn fn_clear_r1;
  ScanFn fn_clear_l1;
  ScanFn fn_scan_r1;
  ScanFn fn_scan_l1;
  ScanFn fn_scan_p2;
  ScanFn fn_scan_n2;
  ScanFn fn_scan_p3;
  ScanFn fn_scan_n3;
  ScanFn fn_scan_p4;
  ScanFn fn_scan_n4;
  ScanFn fn_scan_p8;
  ScanFn fn_scan_n8;
};

struct JitState {
  JitAbi abi{};
  std::array<char, 65536> out_buf{};
  std::string staged_out;
  const std::string *input{nullptr};
  std::size_t in_pos{0};

  std::array<unsigned char, 4096> live_buf{};
  std::size_t live_pos{0};
  std::size_t live_len{0};
  bool live_eof{false};

  bool line_buffered{false};
  bool committed{false};
  bool aborted{false};

  PollFn poll{nullptr};
  void *poll_ctx{nullptr};

  void flush_all() {
    if (!staged_out.empty()) {
      (void)write_all(STDOUT_FILENO, staged_out);
      staged_out.clear();
    }
    const auto n = static_cast<std::size_t>(abi.out_cur - out_buf.data());
    if (n > 0) {
      (void)write_all(STDOUT_FILENO, std::string_view{out_buf.data(), n});
      abi.out_cur = out_buf.data();
    }
  }
};

char *jit_helper_flush(JitAbi *abi, char *cur) {
  auto &s = *static_cast<JitState *>(abi->state);
  const auto n = static_cast<std::size_t>(cur - s.out_buf.data());
  if (n > 0) {
    if (s.committed) {
      if (!s.staged_out.empty()) {
        (void)write_all(STDOUT_FILENO, s.staged_out);
        s.staged_out.clear();
      }
      (void)write_all(STDOUT_FILENO, std::string_view{s.out_buf.data(), n});
    } else {
      s.staged_out.append(s.out_buf.data(), n);
      if (s.staged_out.size() >= (4U << 20)) {
        (void)write_all(STDOUT_FILENO, s.staged_out);
        s.staged_out.clear();
        s.committed = true;
      }
    }
  }
  abi->out_cur = s.out_buf.data();
  return abi->out_cur;
}

std::uint64_t jit_helper_in(JitAbi *abi, char *cur) {
  auto &s = *static_cast<JitState *>(abi->state);
  if (s.input != nullptr) {
    abi->out_cur = cur;
    if (s.in_pos < s.input->size()) {
      return static_cast<unsigned char>((*s.input)[s.in_pos++]);
    }
    return 0;
  }
  s.committed = true;
  abi->out_cur = cur;
  s.flush_all();
  if (s.live_pos < s.live_len) {
    return s.live_buf[s.live_pos++];
  }
  if (s.live_eof) {
    return 0;
  }
  for (;;) {
    const ssize_t n =
        ::read(STDIN_FILENO, s.live_buf.data(), s.live_buf.size());
    if (n > 0) {
      s.live_len = static_cast<std::size_t>(n);
      s.live_pos = 1;
      return s.live_buf[0];
    }
    if (n == 0) {
      s.live_eof = true;
      return 0;
    }
    if (errno == EINTR) {
      continue;
    }
    s.live_eof = true;
    return 0;
  }
}

std::uint64_t jit_helper_poll(JitAbi *abi) {
  auto &s = *static_cast<JitState *>(abi->state);
  if (!s.committed && s.poll != nullptr && s.poll(s.poll_ctx)) {
    s.aborted = true;
    return 1;
  }
  return 0;
}

// --- Ассемблер ARM64 ---

constexpr std::uint32_t R_P{19};
constexpr std::uint32_t R_ABI{20};
constexpr std::uint32_t R_OUT{21};
constexpr std::uint32_t R_OUT_END{22};
constexpr std::uint32_t R_BUDGET{23};
constexpr std::uint32_t R_SCRATCH_OFF{15};
constexpr std::uint32_t R_IP0{16};
constexpr std::uint32_t R_FP{29};
constexpr std::uint32_t R_LR{30};
constexpr std::uint32_t R_SP{31};
constexpr std::uint32_t R_ZR{31};

constexpr std::uint32_t COND_EQ{0x0U};
constexpr std::uint32_t COND_NE{0x1U};
constexpr std::uint32_t COND_HS{0x2U};
constexpr std::uint32_t COND_LO{0x3U};

// Первые 12 регистров не пересекаются с w0..w7 (DivMod), все 16 доступны
// в циклах без DivMod; все caller-saved (x4..x14) сохраняются в poll-трамплине.
constexpr std::array<std::uint32_t, 16> kPromoRegs{24, 25, 26, 27, 28, 8, 9, 10,
                                                   11, 12, 13, 14, 4,  5, 6, 7};
constexpr std::size_t kPromoLimitDivMod{12};
constexpr std::size_t kCacheSlots{12};

constexpr std::size_t kMaxJitInsns{30'000'000};
constexpr std::size_t kShortIrSpan{2'000};
constexpr std::uint32_t kPollBudget{1U << 20};

class Arm64Asm {
  std::vector<std::uint32_t> code_;

public:
  explicit Arm64Asm(const std::size_t reserve_insns) {
    code_.reserve(reserve_insns);
  }

  [[nodiscard]] std::size_t pos() const noexcept { return code_.size(); }
  [[nodiscard]] const std::vector<std::uint32_t> &words() const noexcept {
    return code_;
  }

  void emit(const std::uint32_t insn) {
    if (code_.size() >= kMaxJitInsns) {
      throw JitError{"JIT code exceeds maximum size"};
    }
    code_.push_back(insn);
  }

  void movz_w(const std::uint32_t rd, const std::uint16_t imm16,
              const std::uint32_t hw = 0) {
    emit(0x52800000U | (hw << 21U) | (static_cast<std::uint32_t>(imm16) << 5U) |
         rd);
  }

  void movz_x(const std::uint32_t rd, const std::uint16_t imm16,
              const std::uint32_t hw = 0) {
    emit(0xD2800000U | (hw << 21U) | (static_cast<std::uint32_t>(imm16) << 5U) |
         rd);
  }

  void movk_x(const std::uint32_t rd, const std::uint16_t imm16,
              const std::uint32_t hw) {
    emit(0xF2800000U | (hw << 21U) | (static_cast<std::uint32_t>(imm16) << 5U) |
         rd);
  }

  void movn_x(const std::uint32_t rd, const std::uint16_t imm16,
              const std::uint32_t hw = 0) {
    emit(0x92800000U | (hw << 21U) | (static_cast<std::uint32_t>(imm16) << 5U) |
         rd);
  }

  void mov_x(const std::uint32_t rd, const std::uint32_t rm) {
    emit(0xAA0003E0U | (rm << 16U) | rd);
  }

  void mov_w(const std::uint32_t rd, const std::uint32_t rm) {
    emit(0x2A0003E0U | (rm << 16U) | rd);
  }

  void mov_i64(const std::uint32_t rd, const std::int64_t val) {
    const auto u = static_cast<std::uint64_t>(val);
    if (val >= 0) {
      movz_x(rd, static_cast<std::uint16_t>(u & 0xFFFFU), 0);
      for (std::uint32_t hw = 1; hw < 4; ++hw) {
        const auto chunk =
            static_cast<std::uint16_t>((u >> (hw * 16U)) & 0xFFFFU);
        if (chunk != 0) {
          movk_x(rd, chunk, hw);
        }
      }
      return;
    }
    const std::uint64_t inv = ~u;
    std::uint32_t first_hw = 0;
    for (std::uint32_t hw = 0; hw < 4; ++hw) {
      if (((inv >> (hw * 16U)) & 0xFFFFU) != 0) {
        first_hw = hw;
        break;
      }
    }
    movn_x(rd, static_cast<std::uint16_t>((inv >> (first_hw * 16U)) & 0xFFFFU),
           first_hw);
    for (std::uint32_t hw = 0; hw < 4; ++hw) {
      if (hw == first_hw) {
        continue;
      }
      const auto chunk =
          static_cast<std::uint16_t>((u >> (hw * 16U)) & 0xFFFFU);
      if (chunk != 0xFFFFU) {
        movk_x(rd, chunk, hw);
      }
    }
  }

  void uxtb(const std::uint32_t rd, const std::uint32_t rn) {
    emit(0x53001C00U | (rn << 5U) | rd);
  }

  void ubfx_w(const std::uint32_t rd, const std::uint32_t rn,
              const std::uint32_t lsb, const std::uint32_t width) {
    const std::uint32_t immr = lsb & 0x1FU;
    const std::uint32_t imms = (lsb + width - 1U) & 0x1FU;
    emit(0x53000000U | (immr << 16U) | (imms << 10U) | (rn << 5U) | rd);
  }

  void and_w_imm1(const std::uint32_t rd, const std::uint32_t rn) {
    emit(0x12000000U | (rn << 5U) | rd);
  }

  void tst_w_imm1(const std::uint32_t rn) { emit(0x7200001FU | (rn << 5U)); }

  void and_w(const std::uint32_t rd, const std::uint32_t rn,
             const std::uint32_t rm) {
    emit(0x0A000000U | (rm << 16U) | (rn << 5U) | rd);
  }

  void and_x_4095(const std::uint32_t rd, const std::uint32_t rn) {
    emit(0x92402C00U | (rn << 5U) | rd);
  }

  void add_w_imm(const std::uint32_t rd, const std::uint32_t rn,
                 const std::uint32_t imm12) {
    emit(0x11000000U | ((imm12 & 0xFFFU) << 10U) | (rn << 5U) | rd);
  }

  void add_x_imm(const std::uint32_t rd, const std::uint32_t rn,
                 const std::uint32_t imm12, const std::uint32_t sh = 0) {
    emit(0x91000000U | (sh << 22U) | ((imm12 & 0xFFFU) << 10U) | (rn << 5U) |
         rd);
  }

  void sub_x_imm(const std::uint32_t rd, const std::uint32_t rn,
                 const std::uint32_t imm12, const std::uint32_t sh = 0) {
    emit(0xD1000000U | (sh << 22U) | ((imm12 & 0xFFFU) << 10U) | (rn << 5U) |
         rd);
  }

  void subs_x_imm(const std::uint32_t rd, const std::uint32_t rn,
                  const std::uint32_t imm12) {
    emit(0xF1000000U | ((imm12 & 0xFFFU) << 10U) | (rn << 5U) | rd);
  }

  void add_w(const std::uint32_t rd, const std::uint32_t rn,
             const std::uint32_t rm) {
    emit(0x0B000000U | (rm << 16U) | (rn << 5U) | rd);
  }

  void sub_w(const std::uint32_t rd, const std::uint32_t rn,
             const std::uint32_t rm) {
    emit(0x4B000000U | (rm << 16U) | (rn << 5U) | rd);
  }

  void add_x(const std::uint32_t rd, const std::uint32_t rn,
             const std::uint32_t rm) {
    emit(0x8B000000U | (rm << 16U) | (rn << 5U) | rd);
  }

  void cmp_w_imm(const std::uint32_t rn, const std::uint32_t imm12) {
    emit(0x7100001FU | ((imm12 & 0xFFFU) << 10U) | (rn << 5U));
  }

  void cmp_x_imm(const std::uint32_t rn, const std::uint32_t imm12) {
    emit(0xF100001FU | ((imm12 & 0xFFFU) << 10U) | (rn << 5U));
  }

  void cmp_w(const std::uint32_t rn, const std::uint32_t rm) {
    emit(0x6B00001FU | (rm << 16U) | (rn << 5U));
  }

  void cmp_x(const std::uint32_t rn, const std::uint32_t rm) {
    emit(0xEB00001FU | (rm << 16U) | (rn << 5U));
  }

  void ccmp_w_imm(const std::uint32_t rn, const std::uint32_t imm5,
                  const std::uint32_t nzcv, const std::uint32_t cond) {
    emit(0x7A400800U | ((imm5 & 0x1FU) << 16U) | ((cond & 0xFU) << 12U) |
         (rn << 5U) | (nzcv & 0xFU));
  }

  void csel_w(const std::uint32_t rd, const std::uint32_t rn,
              const std::uint32_t rm, const std::uint32_t cond) {
    emit(0x1A800000U | (rm << 16U) | ((cond & 0xFU) << 12U) | (rn << 5U) | rd);
  }

  void mul_w(const std::uint32_t rd, const std::uint32_t rn,
             const std::uint32_t rm) {
    emit(0x1B007C00U | (rm << 16U) | (rn << 5U) | rd);
  }

  void madd_w(const std::uint32_t rd, const std::uint32_t rn,
              const std::uint32_t rm, const std::uint32_t ra) {
    emit(0x1B000000U | (rm << 16U) | (ra << 10U) | (rn << 5U) | rd);
  }

  void msub_w(const std::uint32_t rd, const std::uint32_t rn,
              const std::uint32_t rm, const std::uint32_t ra) {
    emit(0x1B008000U | (rm << 16U) | (ra << 10U) | (rn << 5U) | rd);
  }

  void udiv_w(const std::uint32_t rd, const std::uint32_t rn,
              const std::uint32_t rm) {
    emit(0x1AC00800U | (rm << 16U) | (rn << 5U) | rd);
  }

  void ldrb_off(const std::uint32_t rt, const std::uint32_t rn, const int off) {
    if (off >= 0 && off <= 4095) {
      emit(0x39400000U | (static_cast<std::uint32_t>(off) << 10U) | (rn << 5U) |
           rt);
    } else if (off >= -256 && off <= 255) {
      const auto imm9 = static_cast<std::uint32_t>(off) & 0x1FFU;
      emit(0x38400000U | (imm9 << 12U) | (rn << 5U) | rt);
    } else {
      mov_i64(R_SCRATCH_OFF, off);
      emit(0x38606800U | (R_SCRATCH_OFF << 16U) | (rn << 5U) | rt);
    }
  }

  void strb_off(const std::uint32_t rt, const std::uint32_t rn, const int off) {
    if (off >= 0 && off <= 4095) {
      emit(0x39000000U | (static_cast<std::uint32_t>(off) << 10U) | (rn << 5U) |
           rt);
    } else if (off >= -256 && off <= 255) {
      const auto imm9 = static_cast<std::uint32_t>(off) & 0x1FFU;
      emit(0x38000000U | (imm9 << 12U) | (rn << 5U) | rt);
    } else {
      mov_i64(R_SCRATCH_OFF, off);
      emit(0x38206800U | (R_SCRATCH_OFF << 16U) | (rn << 5U) | rt);
    }
  }

  void strb_post1(const std::uint32_t rt, const std::uint32_t rn) {
    emit(0x38001400U | (rn << 5U) | rt);
  }

  void ldr_x_uoff(const std::uint32_t rt, const std::uint32_t rn,
                  const std::size_t byte_off) {
    const auto imm12 = static_cast<std::uint32_t>(byte_off >> 3U);
    emit(0xF9400000U | (imm12 << 10U) | (rn << 5U) | rt);
  }

  void str_x_uoff(const std::uint32_t rt, const std::uint32_t rn,
                  const std::size_t byte_off) {
    const auto imm12 = static_cast<std::uint32_t>(byte_off >> 3U);
    emit(0xF9000000U | (imm12 << 10U) | (rn << 5U) | rt);
  }

  void stp_pre(const std::uint32_t rt1, const std::uint32_t rt2,
               const std::uint32_t rn, const int byte_off) {
    const auto imm7 = static_cast<std::uint32_t>(byte_off / 8) & 0x7FU;
    emit(0xA9800000U | (imm7 << 15U) | (rt2 << 10U) | (rn << 5U) | rt1);
  }

  void stp_off(const std::uint32_t rt1, const std::uint32_t rt2,
               const std::uint32_t rn, const int byte_off) {
    const auto imm7 = static_cast<std::uint32_t>(byte_off / 8) & 0x7FU;
    emit(0xA9000000U | (imm7 << 15U) | (rt2 << 10U) | (rn << 5U) | rt1);
  }

  void ldp_off(const std::uint32_t rt1, const std::uint32_t rt2,
               const std::uint32_t rn, const int byte_off) {
    const auto imm7 = static_cast<std::uint32_t>(byte_off / 8) & 0x7FU;
    emit(0xA9400000U | (imm7 << 15U) | (rt2 << 10U) | (rn << 5U) | rt1);
  }

  void ldp_post(const std::uint32_t rt1, const std::uint32_t rt2,
                const std::uint32_t rn, const int byte_off) {
    const auto imm7 = static_cast<std::uint32_t>(byte_off / 8) & 0x7FU;
    emit(0xA8C00000U | (imm7 << 15U) | (rt2 << 10U) | (rn << 5U) | rt1);
  }

  void blr(const std::uint32_t rn) { emit(0xD63F0000U | (rn << 5U)); }
  void ret() { emit(0xD65F03C0U); }

  void add_p(const int delta) {
    if (delta == 0) {
      return;
    }
    if (delta > 0 && delta <= 4095) {
      add_x_imm(R_P, R_P, static_cast<std::uint32_t>(delta));
    } else if (delta < 0 && delta >= -4095) {
      sub_x_imm(R_P, R_P, static_cast<std::uint32_t>(-delta));
    } else if (delta > 0 && (delta & 0xFFF) == 0 && (delta >> 12) <= 4095) {
      add_x_imm(R_P, R_P, static_cast<std::uint32_t>(delta >> 12), 1);
    } else if (delta < 0 && ((-delta) & 0xFFF) == 0 &&
               ((-delta) >> 12) <= 4095) {
      sub_x_imm(R_P, R_P, static_cast<std::uint32_t>((-delta) >> 12), 1);
    } else {
      mov_i64(R_SCRATCH_OFF, delta);
      add_x(R_P, R_P, R_SCRATCH_OFF);
    }
  }

  std::size_t emit_b_placeholder() {
    const std::size_t idx = code_.size();
    emit(0x14000000U);
    return idx;
  }

  std::size_t emit_bl_placeholder() {
    const std::size_t idx = code_.size();
    emit(0x94000000U);
    return idx;
  }

  std::size_t emit_cbz_placeholder(const std::uint32_t rt) {
    const std::size_t idx = code_.size();
    emit(0x34000000U | rt);
    return idx;
  }

  std::size_t emit_cbnz_placeholder(const std::uint32_t rt) {
    const std::size_t idx = code_.size();
    emit(0x35000000U | rt);
    return idx;
  }

  std::size_t emit_bcond_placeholder(const std::uint32_t cond) {
    const std::size_t idx = code_.size();
    emit(0x54000000U | cond);
    return idx;
  }

  void emit_b_to(const std::size_t target) {
    const std::size_t idx = emit_b_placeholder();
    patch_b26(idx, target);
  }

  void emit_cbz_rel(const std::uint32_t rt, const int delta) {
    emit(0x34000000U | ((static_cast<std::uint32_t>(delta) & 0x7FFFFU) << 5U) |
         rt);
  }

  void emit_cbnz_rel(const std::uint32_t rt, const int delta) {
    emit(0x35000000U | ((static_cast<std::uint32_t>(delta) & 0x7FFFFU) << 5U) |
         rt);
  }

  void emit_bcond_rel(const std::uint32_t cond, const int delta) {
    emit(0x54000000U | ((static_cast<std::uint32_t>(delta) & 0x7FFFFU) << 5U) |
         cond);
  }

  void emit_bcond_to(const std::uint32_t cond, const std::size_t target) {
    const std::size_t idx = emit_bcond_placeholder(cond);
    patch_imm19(idx, target);
  }

  void emit_cbnz_to(const std::uint32_t rt, const std::size_t target) {
    const auto delta =
        static_cast<std::int64_t>(target) - static_cast<std::int64_t>(pos());
    if (delta >= -(1LL << 18) && delta < (1LL << 18)) {
      const std::size_t idx = emit_cbnz_placeholder(rt);
      patch_imm19(idx, target);
    } else {
      emit_cbz_rel(rt, 2);
      emit_b_to(target);
    }
  }

  void patch_b26(const std::size_t idx, const std::size_t target) {
    const auto delta =
        static_cast<std::int64_t>(target) - static_cast<std::int64_t>(idx);
    if (delta < -(1LL << 25) || delta >= (1LL << 25)) {
      throw JitError{"JIT branch26 out of range"};
    }
    code_[idx] = (code_[idx] & 0xFC000000U) |
                 (static_cast<std::uint32_t>(delta) & 0x03FFFFFFU);
  }

  void patch_imm19(const std::size_t idx, const std::size_t target) {
    const auto delta =
        static_cast<std::int64_t>(target) - static_cast<std::int64_t>(idx);
    if (delta < -(1LL << 18) || delta >= (1LL << 18)) {
      throw JitError{"JIT imm19 branch out of range"};
    }
    code_[idx] = (code_[idx] & 0xFF00001FU) |
                 ((static_cast<std::uint32_t>(delta) & 0x7FFFFU) << 5U);
  }
};

struct BranchFixup {
  std::size_t idx{};
  bool is_b26{false};
};

// Кэш ячеек p[off] в регистрах внутри базового блока (ленивая запись обратно).
class BasicBlockCache {
  struct Slot {
    int off{0};
    std::uint32_t reg{0};
    std::uint32_t last_use{0};
    bool valid{false};
    bool dirty{false};
    bool clean_u8{false};
  };

  Arm64Asm &a_;
  std::array<Slot, kCacheSlots> slots_{};
  std::uint32_t tick_{0};

  [[nodiscard]] Slot *find(const int off) noexcept {
    for (auto &s : slots_) {
      if (s.valid && s.off == off) {
        return &s;
      }
    }
    return nullptr;
  }

  [[nodiscard]] Slot &alloc_slot() {
    Slot *victim = &slots_[0];
    for (auto &s : slots_) {
      if (!s.valid) {
        return s;
      }
      if (s.last_use < victim->last_use) {
        victim = &s;
      }
    }
    if (victim->dirty) {
      a_.strb_off(victim->reg, R_P, victim->off);
    }
    victim->valid = false;
    victim->dirty = false;
    return *victim;
  }

  [[nodiscard]] Slot &load_slot(const int off) {
    if (Slot *s = find(off); s != nullptr) {
      s->last_use = ++tick_;
      return *s;
    }
    Slot &s = alloc_slot();
    a_.ldrb_off(s.reg, R_P, off);
    s.off = off;
    s.valid = true;
    s.dirty = false;
    s.clean_u8 = true;
    s.last_use = ++tick_;
    return s;
  }

public:
  explicit BasicBlockCache(Arm64Asm &a) noexcept : a_{a} {
    for (std::size_t i = 0; i < kCacheSlots; ++i) {
      slots_[i].reg = kPromoRegs[i];
    }
  }

  [[nodiscard]] bool contains(const int off) const noexcept {
    for (const auto &s : slots_) {
      if (s.valid && s.off == off) {
        return true;
      }
    }
    return false;
  }

  void emit_add(const int off, const int delta) {
    const int d = mod256(delta);
    if (d == 0) {
      return;
    }
    Slot &s = load_slot(off);
    a_.add_w_imm(s.reg, s.reg, static_cast<std::uint32_t>(d));
    s.dirty = true;
    s.clean_u8 = false;
  }

  void emit_set(const int off, const int val) {
    const int v = mod256(val);
    Slot *existing = find(off);
    Slot &s = (existing != nullptr) ? *existing : alloc_slot();
    s.off = off;
    s.valid = true;
    s.dirty = true;
    s.clean_u8 = true;
    s.last_use = ++tick_;
    a_.movz_w(s.reg, static_cast<std::uint16_t>(v));
  }

  void emit_mul_add(const int src_off, const int dst_off, const int factor,
                    const bool clear_src) {
    const int f = mod256(factor);
    if (f != 0) {
      const std::uint32_t rs = load_slot(src_off).reg;
      Slot &ds = load_slot(dst_off);
      const std::uint32_t rd = ds.reg;
      if (f == 1) {
        a_.add_w(rd, rd, rs);
      } else if (f == 255) {
        a_.sub_w(rd, rd, rs);
      } else {
        a_.movz_w(0, static_cast<std::uint16_t>(f));
        a_.madd_w(rd, rs, 0, rd);
      }
      ds.dirty = true;
      ds.clean_u8 = false;
    }
    if (clear_src) {
      emit_set(src_off, 0);
    }
  }

  void emit_shr_add(const int src_off, const int dst_off,
                    const std::uint8_t shift, const int factor) {
    const int f = mod256(factor);
    if (f == 0 || shift >= 8U) {
      return;
    }
    const std::uint32_t rs = load_slot(src_off).reg;
    Slot &ds = load_slot(dst_off);
    const std::uint32_t rd = ds.reg;
    a_.ubfx_w(0, rs, static_cast<std::uint32_t>(shift),
              8U - static_cast<std::uint32_t>(shift));
    if (f == 1) {
      a_.add_w(rd, rd, 0);
    } else if (f == 255) {
      a_.sub_w(rd, rd, 0);
    } else {
      a_.movz_w(1, static_cast<std::uint16_t>(f));
      a_.madd_w(rd, 0, 1, rd);
    }
    ds.dirty = true;
    ds.clean_u8 = false;
  }

  void emit_and_add(const int src_off, const int dst_off,
                    const std::uint8_t mask, const int factor) {
    const int f = mod256(factor);
    if (f == 0 || mask == 0U) {
      return;
    }
    const std::uint32_t rs = load_slot(src_off).reg;
    Slot &ds = load_slot(dst_off);
    const std::uint32_t rd = ds.reg;
    if (mask == 1U) {
      a_.and_w_imm1(0, rs);
    } else {
      a_.movz_w(0, static_cast<std::uint16_t>(mask));
      a_.and_w(0, rs, 0);
    }
    if (f == 1) {
      a_.add_w(rd, rd, 0);
    } else if (f == 255) {
      a_.sub_w(rd, rd, 0);
    } else {
      a_.movz_w(1, static_cast<std::uint16_t>(f));
      a_.madd_w(rd, 0, 1, rd);
    }
    ds.dirty = true;
    ds.clean_u8 = false;
  }

  void emit_mul_cells(const int a_off, const int b_off, const int dst_off,
                      const int factor) {
    const int f = mod256(factor);
    if (f == 0) {
      return;
    }
    const std::uint32_t ra = load_slot(a_off).reg;
    const std::uint32_t rb = load_slot(b_off).reg;
    Slot &ds = load_slot(dst_off);
    const std::uint32_t rd = ds.reg;
    a_.mul_w(0, ra, rb);
    if (f == 1) {
      a_.add_w(rd, rd, 0);
    } else if (f == 255) {
      a_.sub_w(rd, rd, 0);
    } else {
      a_.movz_w(1, static_cast<std::uint16_t>(f));
      a_.madd_w(rd, 0, 1, rd);
    }
    ds.dirty = true;
    ds.clean_u8 = false;
  }

  void flush_and_clear() {
    for (auto &s : slots_) {
      if (s.valid && s.dirty) {
        a_.strb_off(s.reg, R_P, s.off);
      }
      s.valid = false;
      s.dirty = false;
    }
  }

  void flush_and_load_w0(const int off) {
    if (const Slot *s = find(off); s != nullptr) {
      if (s->clean_u8) {
        a_.mov_w(0, s->reg);
      } else {
        a_.uxtb(0, s->reg);
      }
      flush_and_clear();
      return;
    }
    flush_and_clear();
    a_.ldrb_off(0, R_P, off);
  }

  [[nodiscard]] std::uint32_t flush_dirty_and_get_clean_reg(const int off) {
    Slot &s = load_slot(off);
    if (!s.clean_u8) {
      a_.uxtb(s.reg, s.reg);
      s.clean_u8 = true;
    }
    for (auto &slot : slots_) {
      if (slot.valid && slot.dirty) {
        a_.strb_off(slot.reg, R_P, slot.off);
        slot.dirty = false;
      }
    }
    return s.reg;
  }
};

class JitCompiler {
  const std::vector<Ir> &ir_;
  bool line_buffered_{false};
  bool has_poll_{false};
  Arm64Asm a_;
  BasicBlockCache cache_;
  std::vector<std::size_t> poll_calls_;
  std::vector<std::size_t> abort_jumps_;

  void patch_fixup(const BranchFixup f, const std::size_t target) {
    if (f.is_b26) {
      a_.patch_b26(f.idx, target);
    } else {
      a_.patch_imm19(f.idx, target);
    }
  }

  [[nodiscard]] BranchFixup emit_skip_if(const std::uint32_t reg,
                                         const bool jump_if_zero,
                                         const std::size_t ir_span) {
    if (ir_span <= kShortIrSpan) {
      const std::size_t idx = jump_if_zero ? a_.emit_cbz_placeholder(reg)
                                           : a_.emit_cbnz_placeholder(reg);
      return {.idx = idx, .is_b26 = false};
    }
    if (jump_if_zero) {
      a_.emit_cbnz_rel(reg, 2);
    } else {
      a_.emit_cbz_rel(reg, 2);
    }
    return {.idx = a_.emit_b_placeholder(), .is_b26 = true};
  }

  [[nodiscard]] BranchFixup emit_skip_if_lt(const std::uint32_t reg,
                                            const std::uint8_t threshold,
                                            const std::size_t ir_span) {
    a_.cmp_w_imm(reg, static_cast<std::uint32_t>(threshold));
    if (ir_span <= kShortIrSpan) {
      return {.idx = a_.emit_bcond_placeholder(COND_LO), .is_b26 = false};
    }
    a_.emit_bcond_rel(COND_HS, 2);
    return {.idx = a_.emit_b_placeholder(), .is_b26 = true};
  }

  [[nodiscard]] BranchFixup emit_skip_if_even(const std::uint32_t reg,
                                              const std::size_t ir_span) {
    a_.tst_w_imm1(reg);
    if (ir_span <= kShortIrSpan) {
      return {.idx = a_.emit_bcond_placeholder(COND_EQ), .is_b26 = false};
    }
    a_.emit_bcond_rel(COND_NE, 2);
    return {.idx = a_.emit_b_placeholder(), .is_b26 = true};
  }

  void ensure_clean(const std::uint32_t reg, std::uint32_t &dirty_mask) {
    if ((dirty_mask & (1U << reg)) != 0U) {
      a_.uxtb(reg, reg);
      dirty_mask &= ~(1U << reg);
    }
  }

  void emit_backedge(const std::uint32_t cond_reg,
                     const std::size_t loop_body_pos, const bool with_poll) {
    if (!has_poll_ || !with_poll) {
      a_.emit_cbnz_to(cond_reg, loop_body_pos);
      return;
    }
    const std::size_t exit_br = a_.emit_cbz_placeholder(cond_reg);
    a_.subs_x_imm(R_BUDGET, R_BUDGET, 1);
    const auto back_delta = static_cast<std::int64_t>(loop_body_pos) -
                            static_cast<std::int64_t>(a_.pos());
    if (back_delta >= -(1LL << 18) && back_delta < (1LL << 18)) {
      a_.emit_bcond_to(COND_NE, loop_body_pos);
    } else {
      const std::size_t to_poll = a_.emit_bcond_placeholder(COND_EQ);
      a_.emit_b_to(loop_body_pos);
      a_.patch_imm19(to_poll, a_.pos());
    }
    poll_calls_.push_back(a_.emit_bl_placeholder());
    a_.emit_cbz_rel(R_IP0, 2);
    abort_jumps_.push_back(a_.emit_b_placeholder());
    a_.emit_b_to(loop_body_pos);
    a_.patch_imm19(exit_br, a_.pos());
  }

  void emit_divmod_core(const Ir &ins, const bool regs,
                        const std::unordered_map<int, std::uint32_t> *rmap,
                        const std::uint32_t *dirty_mask,
                        const std::set<int> *mem_cond = nullptr) {
    const bool has_r = divmod_has_r(ins.flags);
    const bool has_q = divmod_has_q(ins.flags);
    const bool is_const = divmod_is_const(ins.flags);
    const auto k_const = static_cast<std::uint16_t>(divmod_const_k(ins.arg));
    const auto q_step = static_cast<std::uint16_t>(divmod_q_step(ins.arg));

    const auto is_reg = [&](const int off) -> bool {
      return regs && (mem_cond == nullptr || !mem_cond->contains(off));
    };
    const auto load_cell = [&](const std::uint32_t dst, const int off) {
      if (is_reg(off)) {
        const std::uint32_t sr = rmap->at(off);
        if (dirty_mask != nullptr && (*dirty_mask & (1U << sr)) != 0U) {
          a_.uxtb(dst, sr);
        } else {
          a_.mov_w(dst, sr);
        }
      } else {
        a_.ldrb_off(dst, R_P, off);
      }
    };
    const auto store_cell = [&](const std::uint32_t src, const int off) {
      if (is_reg(off)) {
        a_.mov_w(rmap->at(off), src);
      } else {
        a_.strb_off(src, R_P, off);
      }
    };

    load_cell(0, ins.off); // w0 = n
    const std::size_t skip_done = a_.emit_cbz_placeholder(0);

    load_cell(1, ins.off2); // w1 = c
    if (has_r) {
      load_cell(2, ins.off3); // w2 = r
    }
    if (has_q) {
      load_cell(3, ins.off4); // w3 = q
    }

    const std::size_t c_nz = a_.emit_cbnz_placeholder(1);
    a_.movz_w(4, 256);
    const std::size_t c_ready_br = a_.emit_b_placeholder();
    a_.patch_imm19(c_nz, a_.pos());
    a_.mov_w(4, 1);
    a_.patch_b26(c_ready_br, a_.pos());

    if (is_reg(ins.off)) {
      a_.movz_w(rmap->at(ins.off), 0);
    } else {
      a_.strb_off(R_ZR, R_P, ins.off);
    }

    a_.cmp_w(0, 4);
    const std::size_t br_ge = a_.emit_bcond_placeholder(COND_HS);

    a_.sub_w(1, 1, 0);
    a_.uxtb(1, 1);
    store_cell(1, ins.off2);
    if (has_r) {
      a_.add_w(2, 2, 0);
      a_.uxtb(2, 2);
      store_cell(2, ins.off3);
    }
    const std::size_t br_done1 = a_.emit_b_placeholder();

    a_.patch_imm19(br_ge, a_.pos());
    a_.sub_w(4, 0, 1);

    std::size_t br_done_d0 = 0;
    bool has_d0 = false;
    if (is_const) {
      a_.movz_w(5, k_const);
    } else {
      a_.add_w(5, 2, 1);
      a_.uxtb(5, 5);
      const std::size_t br_dnz = a_.emit_cbnz_placeholder(5);
      a_.sub_w(1, R_ZR, 4);
      a_.uxtb(1, 1);
      store_cell(1, ins.off2);
      if (has_r) {
        a_.uxtb(2, 4);
        store_cell(2, ins.off3);
      }
      if (has_q) {
        a_.add_w_imm(3, 3, q_step);
        a_.uxtb(3, 3);
        store_cell(3, ins.off4);
      }
      br_done_d0 = a_.emit_b_placeholder();
      has_d0 = true;
      a_.patch_imm19(br_dnz, a_.pos());
    }

    a_.udiv_w(6, 4, 5);
    a_.msub_w(7, 6, 5, 4);
    a_.add_w_imm(6, 6, 1);
    a_.sub_w(1, 5, 7);
    a_.uxtb(1, 1);
    store_cell(1, ins.off2);
    if (has_r) {
      a_.uxtb(2, 7);
      store_cell(2, ins.off3);
    }
    if (has_q) {
      if (q_step == 1) {
        a_.add_w(3, 3, 6);
      } else {
        a_.movz_w(0, q_step);
        a_.madd_w(3, 6, 0, 3);
      }
      a_.uxtb(3, 3);
      store_cell(3, ins.off4);
    }

    const std::size_t done_pos = a_.pos();
    a_.patch_imm19(skip_done, done_pos);
    a_.patch_b26(br_done1, done_pos);
    if (has_d0) {
      a_.patch_b26(br_done_d0, done_pos);
    }
  }

  [[nodiscard]] std::uint32_t
  written_reg_mask(const std::size_t from, const std::size_t to,
                   const std::unordered_map<int, std::uint32_t> &rmap,
                   const std::map<int, std::uint32_t> *carry_hi_regs) const {
    std::uint32_t mask = 0;
    const auto mark = [&](const int off) {
      if (const auto it = rmap.find(off); it != rmap.end()) {
        mask |= (1U << it->second);
      }
      if (carry_hi_regs != nullptr) {
        if (const auto it = carry_hi_regs->find(off);
            it != carry_hi_regs->end()) {
          mask |= (1U << it->second);
        }
      }
    };
    for (std::size_t k = from; k <= to; ++k) {
      const Ir &b = ir_[k];
      switch (b.op) {
      case Op::Add:
      case Op::Set:
        mark(b.off);
        break;
      case Op::MulAdd:
      case Op::MulCells:
      case Op::ShrAdd:
      case Op::AndAdd:
        mark(b.off2);
        break;
      case Op::MulAddClear:
        mark(b.off);
        mark(b.off2);
        break;
      case Op::DivMod:
        mark(b.off);
        mark(b.off2);
        if (divmod_has_r(b.flags)) {
          mark(b.off3);
        }
        if (divmod_has_q(b.flags)) {
          mark(b.off4);
        }
        break;
      default:
        break;
      }
    }
    return mask;
  }

  // If-conversion (cmp/tst + add/movz + csel) для коротких `if` без Else
  // внутри промоученных циклов (снимает branch misprediction на carry-циклах).
  [[nodiscard]] std::size_t
  try_emit_branchless_if(const std::size_t open_k,
                         const std::unordered_map<int, std::uint32_t> &rmap,
                         std::uint32_t &dirty_mask,
                         const std::set<int> *mem_cond,
                         const std::map<int, std::uint32_t> *carry_hi_regs) {
    const Ir &cond_ins = ir_[open_k];
    const auto end_k = static_cast<std::size_t>(cond_ins.arg);
    if (ir_[end_k].op != Op::EndIf || end_k <= open_k + 1 ||
        end_k - open_k - 1 > 4) {
      return 0;
    }
    if (mem_cond != nullptr && mem_cond->contains(cond_ins.off)) {
      return 0;
    }

    const auto lookup_reg = [&](const int off,
                                const bool is_add) -> std::uint32_t {
      if (is_add && carry_hi_regs != nullptr) {
        if (const auto it = carry_hi_regs->find(off);
            it != carry_hi_regs->end()) {
          return it->second;
        }
      }
      if (mem_cond != nullptr && mem_cond->contains(off)) {
        return 32U;
      }
      if (const auto it = rmap.find(off); it != rmap.end()) {
        return it->second;
      }
      return 32U;
    };

    std::uint32_t seen_regs = 0;
    for (std::size_t k = open_k + 1; k < end_k; ++k) {
      const Ir &b = ir_[k];
      if (b.op != Op::Add && b.op != Op::Set) {
        return 0;
      }
      const std::uint32_t reg = lookup_reg(b.off, b.op == Op::Add);
      if (reg >= 32U || (seen_regs & (1U << reg)) != 0U) {
        return 0;
      }
      seen_regs |= (1U << reg);
    }

    const std::uint32_t cr = rmap.at(cond_ins.off);
    std::uint32_t true_cond = COND_NE;
    if (cond_ins.op == Op::IfNonZero) {
      ensure_clean(cr, dirty_mask);
      a_.cmp_w_imm(cr, 0);
      true_cond = COND_NE;
    } else if (cond_ins.op == Op::IfZero) {
      ensure_clean(cr, dirty_mask);
      a_.cmp_w_imm(cr, 0);
      true_cond = COND_EQ;
    } else if (cond_ins.op == Op::IfGe) {
      ensure_clean(cr, dirty_mask);
      a_.cmp_w_imm(cr, static_cast<std::uint32_t>(cond_ins.flags));
      true_cond = COND_HS;
    } else {
      a_.tst_w_imm1(cr);
      true_cond = COND_NE;
    }

    for (std::size_t k = open_k + 1; k < end_k; ++k) {
      const Ir &b = ir_[k];
      const std::uint32_t reg = lookup_reg(b.off, b.op == Op::Add);
      if (b.op == Op::Add) {
        const int d = mod256(b.arg);
        if (d != 0) {
          a_.add_w_imm(0, reg, static_cast<std::uint32_t>(d));
          a_.csel_w(reg, 0, reg, true_cond);
          dirty_mask |= (1U << reg);
        }
      } else {
        a_.movz_w(0, static_cast<std::uint16_t>(mod256(b.arg)));
        a_.csel_w(reg, 0, reg, true_cond);
      }
    }
    return end_k;
  }

  void emit_promoted_body(
      const std::size_t from, const std::size_t to,
      const std::unordered_map<int, std::uint32_t> &rmap,
      std::uint32_t &dirty_mask, const std::set<int> *mem_cond = nullptr,
      const std::map<int, std::uint32_t> *carry_hi_regs = nullptr) {
    struct InnerFrame {
      BranchFixup skip{};
      std::size_t body_pos{};
      std::uint32_t cond_reg{};
      int cond_off{};
      bool cond_is_mem{false};
      std::uint32_t pre_dirty{};
      std::uint32_t then_dirty{};
      bool has_else{false};
    };
    std::vector<InnerFrame> istack;

    const auto is_mem = [&](const int off) -> bool {
      return mem_cond != nullptr && mem_cond->contains(off);
    };

    for (std::size_t k = from; k < to; ++k) {
      const Ir &b = ir_[k];
      switch (b.op) {
      case Op::Add: {
        const int d = mod256(b.arg);
        if (d == 0) {
          break;
        }
        if (carry_hi_regs != nullptr) {
          if (const auto it = carry_hi_regs->find(b.off);
              it != carry_hi_regs->end()) {
            const std::uint32_t r = it->second;
            a_.add_w_imm(r, r, static_cast<std::uint32_t>(d));
            dirty_mask |= (1U << r);
            break;
          }
        }
        if (is_mem(b.off)) {
          a_.ldrb_off(0, R_P, b.off);
          a_.add_w_imm(0, 0, static_cast<std::uint32_t>(d));
          a_.strb_off(0, R_P, b.off);
        } else {
          const std::uint32_t r = rmap.at(b.off);
          a_.add_w_imm(r, r, static_cast<std::uint32_t>(d));
          dirty_mask |= (1U << r);
        }
        break;
      }
      case Op::Set: {
        const auto v = static_cast<std::uint16_t>(mod256(b.arg));
        if (is_mem(b.off)) {
          if (v == 0U) {
            a_.strb_off(R_ZR, R_P, b.off);
          } else {
            a_.movz_w(0, v);
            a_.strb_off(0, R_P, b.off);
          }
        } else {
          const std::uint32_t r = rmap.at(b.off);
          a_.movz_w(r, v);
          dirty_mask &= ~(1U << r);
        }
        break;
      }
      case Op::MulAdd:
      case Op::MulAddClear: {
        const int factor = mod256(b.arg);
        const bool src_m = is_mem(b.off);
        const bool dst_m = is_mem(b.off2);
        std::uint32_t rs = 0;
        if (src_m) {
          a_.ldrb_off(1, R_P, b.off);
          rs = 1;
        } else {
          rs = rmap.at(b.off);
        }
        std::uint32_t rd = 0;
        if (dst_m) {
          a_.ldrb_off(2, R_P, b.off2);
          rd = 2;
        } else {
          rd = rmap.at(b.off2);
        }
        if (factor == 1) {
          a_.add_w(rd, rd, rs);
        } else if (factor == 255) {
          a_.sub_w(rd, rd, rs);
        } else if (factor != 0) {
          a_.movz_w(0, static_cast<std::uint16_t>(factor));
          a_.madd_w(rd, rs, 0, rd);
        }
        if (dst_m) {
          if (factor != 0) {
            a_.strb_off(rd, R_P, b.off2);
          }
        } else if (factor != 0) {
          dirty_mask |= (1U << rd);
        }
        if (b.op == Op::MulAddClear) {
          if (src_m) {
            a_.strb_off(R_ZR, R_P, b.off);
          } else {
            a_.movz_w(rs, 0);
            dirty_mask &= ~(1U << rs);
          }
        }
        break;
      }
      case Op::ShrAdd:
      case Op::AndAdd: {
        const int factor = mod256(b.arg);
        if (factor == 0 || (b.op == Op::ShrAdd && b.flags >= 8U) ||
            (b.op == Op::AndAdd && b.flags == 0U)) {
          break;
        }
        const bool src_m = is_mem(b.off);
        const bool dst_m = is_mem(b.off2);
        std::uint32_t rs = 0;
        if (src_m) {
          a_.ldrb_off(2, R_P, b.off);
          rs = 2;
        } else {
          rs = rmap.at(b.off);
        }
        if (b.op == Op::ShrAdd) {
          a_.ubfx_w(0, rs, static_cast<std::uint32_t>(b.flags),
                    8U - static_cast<std::uint32_t>(b.flags));
        } else if (b.flags == 1U) {
          a_.and_w_imm1(0, rs);
        } else {
          a_.movz_w(0, static_cast<std::uint16_t>(b.flags));
          a_.and_w(0, rs, 0);
        }
        std::uint32_t rd = 0;
        if (dst_m) {
          a_.ldrb_off(3, R_P, b.off2);
          rd = 3;
        } else {
          rd = rmap.at(b.off2);
        }
        if (factor == 1) {
          a_.add_w(rd, rd, 0);
        } else if (factor == 255) {
          a_.sub_w(rd, rd, 0);
        } else {
          a_.movz_w(1, static_cast<std::uint16_t>(factor));
          a_.madd_w(rd, 0, 1, rd);
        }
        if (dst_m) {
          a_.strb_off(rd, R_P, b.off2);
        } else {
          dirty_mask |= (1U << rd);
        }
        break;
      }
      case Op::MulCells: {
        const int factor = mod256(b.arg);
        if (factor == 0) {
          break;
        }
        std::uint32_t ra = 0;
        if (is_mem(b.off)) {
          a_.ldrb_off(2, R_P, b.off);
          ra = 2;
        } else {
          ra = rmap.at(b.off);
        }
        std::uint32_t rb = 0;
        if (is_mem(b.off3)) {
          a_.ldrb_off(3, R_P, b.off3);
          rb = 3;
        } else {
          rb = rmap.at(b.off3);
        }
        const bool dst_m = is_mem(b.off2);
        std::uint32_t rd = 0;
        if (dst_m) {
          a_.ldrb_off(1, R_P, b.off2);
          rd = 1;
        } else {
          rd = rmap.at(b.off2);
        }
        a_.mul_w(0, ra, rb);
        if (factor == 1) {
          a_.add_w(rd, rd, 0);
        } else if (factor == 255) {
          a_.sub_w(rd, rd, 0);
        } else {
          a_.movz_w(2, static_cast<std::uint16_t>(factor));
          a_.madd_w(rd, 0, 2, rd);
        }
        if (dst_m) {
          a_.strb_off(rd, R_P, b.off2);
        } else {
          dirty_mask |= (1U << rd);
        }
        break;
      }
      case Op::DivMod:
        emit_divmod_core(b, true, &rmap, &dirty_mask, mem_cond);
        break;
      case Op::JumpIfZero: {
        const std::uint32_t cr = rmap.at(b.off);
        ensure_clean(cr, dirty_mask);
        const auto end_k = static_cast<std::size_t>(b.arg);
        const BranchFixup sk = emit_skip_if(cr, true, end_k - k);
        const std::uint32_t pre = dirty_mask;
        const std::uint32_t inner_w =
            written_reg_mask(k + 1, end_k - 1, rmap, carry_hi_regs);
        istack.push_back({.skip = sk,
                          .body_pos = a_.pos(),
                          .cond_reg = cr,
                          .cond_off = b.off,
                          .pre_dirty = pre});
        dirty_mask = (pre | inner_w) & ~(1U << cr);
        break;
      }
      case Op::JumpIfNotZero: {
        const InnerFrame fr = istack.back();
        istack.pop_back();
        ensure_clean(fr.cond_reg, dirty_mask);
        emit_backedge(fr.cond_reg, fr.body_pos, false);
        patch_fixup(fr.skip, a_.pos());
        dirty_mask = (fr.pre_dirty | dirty_mask) & ~(1U << fr.cond_reg);
        break;
      }
      case Op::IfNonZero:
      case Op::IfZero:
      case Op::IfGe:
      case Op::IfOdd: {
        if (const std::size_t e = try_emit_branchless_if(
                k, rmap, dirty_mask, mem_cond, carry_hi_regs);
            e != 0) {
          k = e;
          break;
        }
        const auto target_k = static_cast<std::size_t>(b.arg);
        const bool cm = is_mem(b.off);
        std::uint32_t cr = 0;
        if (cm) {
          a_.ldrb_off(0, R_P, b.off);
          cr = 0;
        } else {
          cr = rmap.at(b.off);
          if (b.op != Op::IfOdd) {
            ensure_clean(cr, dirty_mask);
          }
        }
        BranchFixup sk{};
        if (b.op == Op::IfNonZero) {
          sk = emit_skip_if(cr, true, target_k - k);
        } else if (b.op == Op::IfZero) {
          sk = emit_skip_if(cr, false, target_k - k);
        } else if (b.op == Op::IfGe) {
          sk = emit_skip_if_lt(cr, b.flags, target_k - k);
        } else {
          sk = emit_skip_if_even(cr, target_k - k);
        }
        istack.push_back({.skip = sk,
                          .cond_reg = cr,
                          .cond_off = b.off,
                          .cond_is_mem = cm,
                          .pre_dirty = dirty_mask});
        break;
      }
      case Op::Else: {
        istack.back().then_dirty = dirty_mask;
        istack.back().has_else = true;
        dirty_mask = istack.back().pre_dirty;
        const std::size_t skip_else = a_.emit_b_placeholder();
        patch_fixup(istack.back().skip, a_.pos());
        istack.back().skip = {.idx = skip_else, .is_b26 = true};
        break;
      }
      case Op::EndIf: {
        const InnerFrame fr = istack.back();
        istack.pop_back();
        patch_fixup(fr.skip, a_.pos());
        dirty_mask = fr.has_else ? (fr.then_dirty | dirty_mask)
                                 : (fr.pre_dirty | dirty_mask);
        break;
      }
      default:
        break;
      }
    }
  }

  // Промоция strided-циклов `while (p[t]) { body; p += s; }` с def_written,
  // skip_store, deferred_carry и mem_cond (аналог try_strided из codegen.cppm).
  [[nodiscard]] bool try_emit_strided_loop(const std::size_t open_idx) {
    const auto close_idx = static_cast<std::size_t>(ir_[open_idx].arg);
    if (ir_[close_idx].op != Op::MoveJnz || close_idx - open_idx > 2000) {
      return false;
    }
    const int cond_off = ir_[open_idx].off;
    if (ir_[close_idx].off != cond_off) {
      return false;
    }
    const int s = ir_[close_idx].off2;
    if (s == 0) {
      return false;
    }

    std::set<int> reads;
    std::set<int> writes;
    std::set<int> uncond;
    std::set<int> uncond_writes;
    std::set<int> def_written;
    std::set<int> cond_cells;
    std::unordered_map<int, int> add_count;
    std::set<int> non_add_touched;

    reads.insert(cond_off);
    uncond.insert(cond_off);
    non_add_touched.insert(cond_off);

    bool has_divmod = false;
    int nested = 0;

    const auto note = [&](const int off, const bool is_read,
                          const bool is_write, const bool is_overwrite,
                          const bool is_plain_add) {
      if (is_plain_add) {
        ++add_count[off];
      } else {
        non_add_touched.insert(off);
      }
      if (nested == 0) {
        uncond.insert(off);
      } else {
        cond_cells.insert(off);
      }
      if (is_read && !def_written.contains(off)) {
        reads.insert(off);
      }
      if (is_write) {
        writes.insert(off);
        if (nested == 0) {
          uncond_writes.insert(off);
          if (is_overwrite) {
            def_written.insert(off);
          }
        } else if (!def_written.contains(off)) {
          reads.insert(off);
        }
      }
    };

    for (std::size_t k = open_idx + 1; k < close_idx; ++k) {
      const Ir &b = ir_[k];
      switch (b.op) {
      case Op::Add:
        note(b.off, true, true, false, mod256(b.arg) != 0);
        break;
      case Op::Set:
        note(b.off, false, true, true, false);
        break;
      case Op::MulAdd:
      case Op::MulAddClear:
        note(b.off, true, b.op == Op::MulAddClear, false, false);
        note(b.off2, true, true, false, false);
        break;
      case Op::ShrAdd:
      case Op::AndAdd:
        note(b.off, true, false, false, false);
        note(b.off2, true, true, false, false);
        break;
      case Op::MulCells:
        note(b.off, true, false, false, false);
        note(b.off2, true, true, false, false);
        note(b.off3, true, false, false, false);
        break;
      case Op::DivMod:
        has_divmod = true;
        note(b.off, true, true, false, false);
        note(b.off2, true, true, false, false);
        if (divmod_has_r(b.flags)) {
          note(b.off3, true, true, false, false);
        }
        if (divmod_has_q(b.flags)) {
          note(b.off4, true, true, false, false);
        }
        break;
      case Op::IfNonZero:
      case Op::IfZero:
      case Op::IfGe:
      case Op::IfOdd:
        note(b.off, true, false, false, false);
        ++nested;
        break;
      case Op::Else:
        break;
      case Op::EndIf:
        --nested;
        break;
      default:
        return false;
      }
    }
    if (nested != 0) {
      return false;
    }

    const int min_u = *uncond.begin();
    const int max_u = *uncond.rbegin();

    std::map<int, int> carry_hi_to_base;
    std::set<int> carry_bases;
    std::set<int> mem_cond;

    for (const int o : cond_cells) {
      if ((o >= min_u && o <= max_u) || uncond.contains(o)) {
        continue;
      }
      const std::int64_t base64 = static_cast<std::int64_t>(o) - s;
      if (!non_add_touched.contains(o) && add_count[o] == 1 &&
          base64 >= std::numeric_limits<int>::min() &&
          base64 <= std::numeric_limits<int>::max()) {
        const int base = static_cast<int>(base64);
        const std::int64_t base_prev = static_cast<std::int64_t>(base) - s;
        const bool base_is_carried_in =
            base_prev >= std::numeric_limits<int>::min() &&
            base_prev <= std::numeric_limits<int>::max() &&
            writes.contains(static_cast<int>(base_prev));
        if (base != cond_off && o != cond_off && uncond.contains(base) &&
            !def_written.contains(base) && !base_is_carried_in) {
          carry_hi_to_base[o] = base;
          carry_bases.insert(base);
          continue;
        }
      }
      const std::int64_t om = static_cast<std::int64_t>(o) - s;
      const std::int64_t op = static_cast<std::int64_t>(o) + s;
      const auto touched = [&](const std::int64_t x) -> bool {
        if (x < std::numeric_limits<int>::min() ||
            x > std::numeric_limits<int>::max()) {
          return false;
        }
        const int ix = static_cast<int>(x);
        return reads.contains(ix) || writes.contains(ix);
      };
      if (touched(om) || touched(op)) {
        return false;
      }
      mem_cond.insert(o);
    }

    for (const auto &[hi, base] : carry_hi_to_base) {
      reads.erase(hi);
      writes.erase(hi);
      reads.insert(base);
      writes.insert(base);
    }
    for (const int o : mem_cond) {
      reads.erase(o);
      writes.erase(o);
    }

    std::set<int> all = reads;
    all.insert(writes.begin(), writes.end());
    const std::size_t reg_limit =
        has_divmod ? kPromoLimitDivMod : kPromoRegs.size();
    if (all.size() + carry_bases.size() > reg_limit) {
      return false;
    }

    std::set<int> carried;
    for (const int o : writes) {
      const std::int64_t prev = static_cast<std::int64_t>(o) - s;
      if (prev >= std::numeric_limits<int>::min() &&
          prev <= std::numeric_limits<int>::max()) {
        const int ip = static_cast<int>(prev);
        if (reads.contains(ip) && !carry_bases.contains(ip)) {
          carried.insert(ip);
        }
      }
    }

    std::set<int> skip_store;
    std::map<int, int> exit_store;
    for (const int o : writes) {
      if (carry_bases.contains(o)) {
        continue;
      }
      const std::int64_t dst64 = static_cast<std::int64_t>(o) - s;
      if (dst64 >= std::numeric_limits<int>::min() &&
          dst64 <= std::numeric_limits<int>::max()) {
        const int dst = static_cast<int>(dst64);
        if (dst != o && carried.contains(dst) && uncond_writes.contains(dst) &&
            !skip_store.contains(dst) && !exit_store.contains(o)) {
          skip_store.insert(o);
          exit_store[dst] = dst;
        }
      }
    }

    cache_.flush_and_clear();

    std::unordered_map<int, std::uint32_t> rmap;
    rmap.reserve(all.size());
    std::size_t ridx = 0;
    for (const int o : all) {
      rmap.emplace(o, kPromoRegs[ridx++]);
    }
    std::map<int, std::uint32_t> cmap;
    for (const int b : carry_bases) {
      cmap.emplace(b, kPromoRegs[ridx++]);
    }
    std::map<int, std::uint32_t> carry_hi_regs;
    for (const auto &[hi, base] : carry_hi_to_base) {
      carry_hi_regs.emplace(hi, cmap.at(base));
    }

    const std::uint32_t cond_r = rmap.at(cond_off);
    a_.ldrb_off(cond_r, R_P, cond_off);
    const BranchFixup skip_outer =
        emit_skip_if(cond_r, true, close_idx - open_idx);

    for (const int o : carried) {
      if (o != cond_off) {
        a_.ldrb_off(rmap.at(o), R_P, o);
      }
    }
    for (const int b : carry_bases) {
      a_.movz_w(cmap.at(b), 0);
    }

    const std::size_t body_pos = a_.pos();
    std::uint32_t dirty_mask = 0;
    for (const int o : carried) {
      if (o != cond_off) {
        dirty_mask |= (1U << rmap.at(o));
      }
    }

    for (const int o : reads) {
      if (o != cond_off && !carried.contains(o)) {
        const std::uint32_t r = rmap.at(o);
        if (carry_bases.contains(o)) {
          const std::uint32_t cr = cmap.at(o);
          a_.ldrb_off(r, R_P, o);
          a_.add_w(r, r, cr);
          a_.movz_w(cr, 0);
          dirty_mask |= (1U << r);
          dirty_mask &= ~(1U << cr);
        } else {
          a_.ldrb_off(r, R_P, o);
        }
      }
    }

    emit_promoted_body(open_idx + 1, close_idx, rmap, dirty_mask,
                       mem_cond.empty() ? nullptr : &mem_cond,
                       carry_hi_regs.empty() ? nullptr : &carry_hi_regs);

    for (const int o : writes) {
      if (!skip_store.contains(o)) {
        a_.strb_off(rmap.at(o), R_P, o);
      }
    }

    std::vector<int> order(writes.begin(), writes.end());
    if (s < 0) {
      std::ranges::reverse(order);
    }
    for (const int o : order) {
      const std::int64_t prev = static_cast<std::int64_t>(o) - s;
      if (prev >= std::numeric_limits<int>::min() &&
          prev <= std::numeric_limits<int>::max() &&
          carried.contains(static_cast<int>(prev))) {
        const std::uint32_t src_r = rmap.at(o);
        const std::uint32_t dst_r = rmap.at(static_cast<int>(prev));
        if (dst_r != src_r) {
          a_.mov_w(dst_r, src_r);
        }
        if ((dirty_mask & (1U << src_r)) != 0U) {
          dirty_mask |= (1U << dst_r);
        } else {
          dirty_mask &= ~(1U << dst_r);
        }
      }
    }

    a_.add_p(s);
    if (!carried.contains(cond_off)) {
      a_.ldrb_off(cond_r, R_P, cond_off);
    } else {
      ensure_clean(cond_r, dirty_mask);
    }

    emit_backedge(cond_r, body_pos, true);

    for (const auto &[dst, _] : exit_store) {
      (void)_;
      a_.strb_off(rmap.at(dst), R_P, dst);
    }
    for (const int b : carry_bases) {
      const std::uint32_t cr = cmap.at(b);
      a_.uxtb(cr, cr);
      const std::size_t skip_c = a_.emit_cbz_placeholder(cr);
      a_.ldrb_off(0, R_P, b);
      a_.add_w(0, 0, cr);
      a_.strb_off(0, R_P, b);
      a_.patch_imm19(skip_c, a_.pos());
    }

    patch_fixup(skip_outer, a_.pos());
    return true;
  }

  // Промоция сбалансированного цикла в регистры kPromoRegs (до 16 ячеек, или
  // до 12 при наличии DivMod).
  [[nodiscard]] bool try_emit_promoted_loop(const std::size_t open_idx) {
    const auto close_idx = static_cast<std::size_t>(ir_[open_idx].arg);
    if (ir_[close_idx].op != Op::JumpIfNotZero || close_idx - open_idx > 2000) {
      return false;
    }

    std::set<int> read_before_write;
    std::set<int> written_cells;
    std::set<int> uncond_cells;
    std::set<int> cond_cells;
    std::set<int> def_written;

    read_before_write.insert(ir_[open_idx].off);
    uncond_cells.insert(ir_[open_idx].off);

    bool has_divmod = false;
    bool saw_inner_loop = false;
    int nested = 0;

    const auto touch = [&](const int off, const bool is_read,
                           const bool is_write, const bool is_overwrite) {
      const bool is_uncond = (nested == 0 && !saw_inner_loop);
      if (is_uncond) {
        uncond_cells.insert(off);
      } else {
        cond_cells.insert(off);
      }
      if (is_read && !def_written.contains(off)) {
        read_before_write.insert(off);
      }
      if (is_write) {
        written_cells.insert(off);
        if (is_uncond && is_overwrite) {
          def_written.insert(off);
        } else if (!is_uncond && !def_written.contains(off)) {
          read_before_write.insert(off);
        }
      }
    };

    for (std::size_t k = open_idx + 1; k < close_idx; ++k) {
      const Ir &body = ir_[k];
      switch (body.op) {
      case Op::Add:
        touch(body.off, true, true, false);
        break;
      case Op::Set:
        touch(body.off, false, true, true);
        break;
      case Op::MulAdd:
      case Op::MulAddClear:
        touch(body.off, true, body.op == Op::MulAddClear, false);
        touch(body.off2, true, true, false);
        break;
      case Op::ShrAdd:
      case Op::AndAdd:
        touch(body.off, true, false, false);
        touch(body.off2, true, true, false);
        break;
      case Op::MulCells:
        touch(body.off, true, false, false);
        touch(body.off2, true, true, false);
        touch(body.off3, true, false, false);
        break;
      case Op::DivMod:
        has_divmod = true;
        touch(body.off, true, true, false);
        touch(body.off2, true, true, false);
        if (divmod_has_r(body.flags)) {
          touch(body.off3, true, true, false);
        }
        if (divmod_has_q(body.flags)) {
          touch(body.off4, true, true, false);
        }
        break;
      case Op::JumpIfZero:
        touch(body.off, true, false, false);
        saw_inner_loop = true;
        ++nested;
        break;
      case Op::JumpIfNotZero:
        --nested;
        break;
      case Op::IfNonZero:
      case Op::IfZero:
      case Op::IfGe:
      case Op::IfOdd:
        touch(body.off, true, false, false);
        ++nested;
        break;
      case Op::Else:
        break;
      case Op::EndIf:
        --nested;
        break;
      default:
        return false;
      }
    }
    if (nested != 0) {
      return false;
    }

    const int min_u = *uncond_cells.begin();
    const int max_u = *uncond_cells.rbegin();
    for (const int off : cond_cells) {
      if (off < min_u || off > max_u) {
        return false;
      }
    }

    std::set<int> all_cells = read_before_write;
    all_cells.insert(written_cells.begin(), written_cells.end());
    const std::size_t reg_limit =
        has_divmod ? kPromoLimitDivMod : kPromoRegs.size();
    if (all_cells.size() > reg_limit) {
      return false;
    }

    cache_.flush_and_clear();

    std::unordered_map<int, std::uint32_t> rmap;
    rmap.reserve(all_cells.size());
    std::size_t ridx = 0;
    for (const int off : all_cells) {
      rmap.emplace(off, kPromoRegs[ridx++]);
    }

    const std::uint32_t cond_r = rmap.at(ir_[open_idx].off);
    a_.ldrb_off(cond_r, R_P, ir_[open_idx].off);
    const BranchFixup skip_outer =
        emit_skip_if(cond_r, true, close_idx - open_idx);

    for (const int off : all_cells) {
      if (off == ir_[open_idx].off) {
        continue;
      }
      const std::uint32_t r = rmap.at(off);
      if (read_before_write.contains(off)) {
        a_.ldrb_off(r, R_P, off);
      } else {
        a_.movz_w(r, 0);
      }
    }

    const std::size_t outer_body = a_.pos();
    std::uint32_t dirty_mask = 0;
    for (const int off : written_cells) {
      const std::uint32_t r = rmap.at(off);
      if (r != cond_r) {
        dirty_mask |= (1U << r);
      }
    }

    emit_promoted_body(open_idx + 1, close_idx, rmap, dirty_mask);

    ensure_clean(cond_r, dirty_mask);
    emit_backedge(cond_r, outer_body, true);
    for (const int off : written_cells) {
      a_.strb_off(rmap.at(off), R_P, off);
    }
    patch_fixup(skip_outer, a_.pos());
    return true;
  }

  [[nodiscard]] static constexpr std::size_t
  neon_scan_abi_offset(const int s) noexcept {
    switch (s) {
    case 1:
      return offsetof(JitAbi, fn_scan_r1);
    case -1:
      return offsetof(JitAbi, fn_scan_l1);
    case 2:
      return offsetof(JitAbi, fn_scan_p2);
    case -2:
      return offsetof(JitAbi, fn_scan_n2);
    case 3:
      return offsetof(JitAbi, fn_scan_p3);
    case -3:
      return offsetof(JitAbi, fn_scan_n3);
    case 4:
      return offsetof(JitAbi, fn_scan_p4);
    case -4:
      return offsetof(JitAbi, fn_scan_n4);
    case 8:
      return offsetof(JitAbi, fn_scan_p8);
    case -8:
      return offsetof(JitAbi, fn_scan_n8);
    default:
      return 0;
    }
  }

  void emit_inline_scan(const int s) {
    if (const std::size_t abi_off = neon_scan_abi_offset(s); abi_off != 0) {
      const auto a =
          static_cast<std::uint32_t>(std::llabs(static_cast<std::int64_t>(s)));

      a_.ldrb_off(0, R_P, 0);
      const std::size_t hit0 = a_.emit_cbz_placeholder(0);
      a_.ldrb_off(1, R_P, s);
      const std::size_t hit1 = a_.emit_cbz_placeholder(1);
      a_.ldrb_off(2, R_P, s * 2);
      const std::size_t hit2 = a_.emit_cbz_placeholder(2);

      if (s > 0) {
        a_.add_x_imm(0, R_P, a * 3U);
      } else {
        a_.sub_x_imm(0, R_P, a * 3U);
      }
      a_.ldr_x_uoff(R_IP0, R_ABI, abi_off);
      a_.blr(R_IP0);
      a_.mov_x(R_P, 0);
      const std::size_t done_from_slow = a_.emit_b_placeholder();

      a_.patch_imm19(hit1, a_.pos());
      a_.add_p(s);
      const std::size_t done_from_hit1 = a_.emit_b_placeholder();

      a_.patch_imm19(hit2, a_.pos());
      a_.add_p(s * 2);

      const std::size_t done_pos = a_.pos();
      a_.patch_imm19(hit0, done_pos);
      a_.patch_b26(done_from_slow, done_pos);
      a_.patch_b26(done_from_hit1, done_pos);
      return;
    }

    const bool can_unroll4 =
        (s > 0 && static_cast<std::int64_t>(s) * 3 <= 4095) ||
        (s < 0 && static_cast<std::int64_t>(s) * 3 >= -256);
    if (can_unroll4) {
      const std::size_t loop_pos = a_.pos();
      a_.ldrb_off(0, R_P, 0);
      const std::size_t hit0 = a_.emit_cbz_placeholder(0);
      a_.ldrb_off(1, R_P, s);
      const std::size_t hit1 = a_.emit_cbz_placeholder(1);
      a_.ldrb_off(2, R_P, s * 2);
      const std::size_t hit2 = a_.emit_cbz_placeholder(2);
      a_.ldrb_off(3, R_P, s * 3);
      const std::size_t hit3 = a_.emit_cbz_placeholder(3);
      a_.add_p(s * 4);
      a_.emit_b_to(loop_pos);

      a_.patch_imm19(hit1, a_.pos());
      a_.add_p(s);
      const std::size_t d1 = a_.emit_b_placeholder();

      a_.patch_imm19(hit2, a_.pos());
      a_.add_p(s * 2);
      const std::size_t d2 = a_.emit_b_placeholder();

      a_.patch_imm19(hit3, a_.pos());
      a_.add_p(s * 3);

      const std::size_t done_pos = a_.pos();
      a_.patch_imm19(hit0, done_pos);
      a_.patch_b26(d1, done_pos);
      a_.patch_b26(d2, done_pos);
      return;
    }

    const std::size_t loop_pos = a_.pos();
    a_.ldrb_off(0, R_P, 0);
    const std::size_t done_br = a_.emit_cbz_placeholder(0);
    a_.add_p(s);
    a_.emit_b_to(loop_pos);
    a_.patch_imm19(done_br, a_.pos());
  }

public:
  JitCompiler(const std::vector<Ir> &ir, const bool line_buffered,
              const bool has_poll)
      : ir_{ir}, line_buffered_{line_buffered}, has_poll_{has_poll},
        a_{ir.size() * 6 + 256}, cache_{a_} {}

  [[nodiscard]] const std::vector<std::uint32_t> &compile() {
    // Пролог: сохраняем x19..x28, x29, x30 (96 байт, выровнено по 16).
    a_.stp_pre(R_FP, R_LR, R_SP, -96);
    a_.stp_off(19, 20, R_SP, 16);
    a_.stp_off(21, 22, R_SP, 32);
    a_.stp_off(23, 24, R_SP, 48);
    a_.stp_off(25, 26, R_SP, 64);
    a_.stp_off(27, 28, R_SP, 80);

    a_.mov_x(R_P, 0);
    a_.mov_x(R_ABI, 1);
    a_.ldr_x_uoff(R_OUT, R_ABI, offsetof(JitAbi, out_cur));
    a_.ldr_x_uoff(R_OUT_END, R_ABI, offsetof(JitAbi, out_end));
    if (has_poll_) {
      a_.movz_x(R_BUDGET, static_cast<std::uint16_t>(kPollBudget >> 16U), 1);
    }

    struct BlockFrame {
      BranchFixup skip{};
      std::size_t body_pos{};
      int cond_off{};
    };
    std::vector<BlockFrame> stack;

    for (std::size_t i = 0; i < ir_.size(); ++i) {
      const Ir &in = ir_[i];
      switch (in.op) {
      case Op::Add:
        cache_.emit_add(in.off, in.arg);
        break;
      case Op::Set:
        cache_.emit_set(in.off, in.arg);
        break;
      case Op::Move:
        cache_.flush_and_clear();
        a_.add_p(in.arg);
        break;
      case Op::Probe:
        cache_.flush_and_clear();
        a_.ldrb_off(0, R_P, 0);
        break;
      case Op::Out: {
        cache_.flush_and_load_w0(in.off);
        a_.strb_post1(0, R_OUT);
        a_.str_x_uoff(R_OUT, R_ABI, offsetof(JitAbi, out_cur));
        std::size_t nl_flush = 0;
        if (line_buffered_) {
          a_.cmp_w_imm(0, 10);
          nl_flush = a_.emit_bcond_placeholder(COND_EQ);
        }
        a_.cmp_x(R_OUT, R_OUT_END);
        const std::size_t no_flush = a_.emit_bcond_placeholder(COND_LO);
        if (line_buffered_) {
          a_.patch_imm19(nl_flush, a_.pos());
        }
        a_.mov_x(0, R_ABI);
        a_.mov_x(1, R_OUT);
        a_.ldr_x_uoff(R_IP0, R_ABI, offsetof(JitAbi, fn_flush));
        a_.blr(R_IP0);
        a_.mov_x(R_OUT, 0);
        a_.patch_imm19(no_flush, a_.pos());
        break;
      }
      case Op::In: {
        cache_.flush_and_clear();
        a_.mov_x(0, R_ABI);
        a_.mov_x(1, R_OUT);
        a_.ldr_x_uoff(R_IP0, R_ABI, offsetof(JitAbi, fn_in));
        a_.blr(R_IP0);
        a_.ldr_x_uoff(R_OUT, R_ABI, offsetof(JitAbi, out_cur));
        a_.strb_off(0, R_P, in.off);
        break;
      }
      case Op::JumpIfZero: {
        if (try_emit_strided_loop(i) || try_emit_promoted_loop(i)) {
          i = static_cast<std::size_t>(in.arg);
          break;
        }
        cache_.flush_and_load_w0(in.off);
        const auto end_idx = static_cast<std::size_t>(in.arg);
        const BranchFixup sk = emit_skip_if(0, true, end_idx - i);
        stack.push_back({.skip = sk, .body_pos = a_.pos(), .cond_off = in.off});
        break;
      }
      case Op::JumpIfNotZero: {
        const BlockFrame fr = stack.back();
        stack.pop_back();
        cache_.flush_and_load_w0(in.off);
        emit_backedge(0, fr.body_pos, true);
        patch_fixup(fr.skip, a_.pos());
        break;
      }
      case Op::MoveJnz: {
        const BlockFrame fr = stack.back();
        stack.pop_back();
        const std::int64_t next_off =
            static_cast<std::int64_t>(in.off) + in.off2;
        if (next_off >= std::numeric_limits<int>::min() &&
            next_off <= std::numeric_limits<int>::max() &&
            cache_.contains(static_cast<int>(next_off))) {
          cache_.flush_and_load_w0(static_cast<int>(next_off));
          a_.add_p(in.off2);
        } else {
          cache_.flush_and_clear();
          a_.add_p(in.off2);
          a_.ldrb_off(0, R_P, in.off);
        }
        emit_backedge(0, fr.body_pos, true);
        patch_fixup(fr.skip, a_.pos());
        break;
      }
      case Op::IfNonZero: {
        const std::uint32_t cr = cache_.flush_dirty_and_get_clean_reg(in.off);
        const auto target_idx = static_cast<std::size_t>(in.arg);
        const BranchFixup sk = emit_skip_if(cr, true, target_idx - i);
        stack.push_back({.skip = sk, .body_pos = 0, .cond_off = in.off});
        break;
      }
      case Op::IfZero: {
        const std::uint32_t cr = cache_.flush_dirty_and_get_clean_reg(in.off);
        const auto target_idx = static_cast<std::size_t>(in.arg);
        const BranchFixup sk = emit_skip_if(cr, false, target_idx - i);
        stack.push_back({.skip = sk, .body_pos = 0, .cond_off = in.off});
        break;
      }
      case Op::IfGe: {
        const std::uint32_t cr = cache_.flush_dirty_and_get_clean_reg(in.off);
        const auto target_idx = static_cast<std::size_t>(in.arg);
        const BranchFixup sk = emit_skip_if_lt(cr, in.flags, target_idx - i);
        stack.push_back({.skip = sk, .body_pos = 0, .cond_off = in.off});
        break;
      }
      case Op::IfOdd: {
        const std::uint32_t cr = cache_.flush_dirty_and_get_clean_reg(in.off);
        const auto target_idx = static_cast<std::size_t>(in.arg);
        const BranchFixup sk = emit_skip_if_even(cr, target_idx - i);
        stack.push_back({.skip = sk, .body_pos = 0, .cond_off = in.off});
        break;
      }
      case Op::Else: {
        cache_.flush_and_clear();
        const std::size_t skip_else = a_.emit_b_placeholder();
        patch_fixup(stack.back().skip, a_.pos());
        stack.back().skip = {.idx = skip_else, .is_b26 = true};
        break;
      }
      case Op::EndIf: {
        cache_.flush_and_clear();
        patch_fixup(stack.back().skip, a_.pos());
        stack.pop_back();
        break;
      }
      case Op::MulAdd:
      case Op::MulAddClear:
        cache_.emit_mul_add(in.off, in.off2, in.arg, in.op == Op::MulAddClear);
        break;
      case Op::ShrAdd:
        cache_.emit_shr_add(in.off, in.off2, in.flags, in.arg);
        break;
      case Op::AndAdd:
        cache_.emit_and_add(in.off, in.off2, in.flags, in.arg);
        break;
      case Op::MulCells:
        cache_.emit_mul_cells(in.off, in.off3, in.off2, in.arg);
        break;
      case Op::DivMod:
        cache_.flush_and_clear();
        emit_divmod_core(in, false, nullptr, nullptr);
        break;
      case Op::Scan:
        cache_.flush_and_clear();
        emit_inline_scan(in.arg);
        break;
      case Op::ClearScan: {
        cache_.flush_and_clear();
        if (in.arg == 1 || in.arg == -1) {
          a_.ldrb_off(0, R_P, 0);
          const std::size_t skip = a_.emit_cbz_placeholder(0);
          a_.strb_off(R_ZR, R_P, 0);
          if (in.arg == 1) {
            a_.add_x_imm(0, R_P, 1);
            a_.ldr_x_uoff(R_IP0, R_ABI, offsetof(JitAbi, fn_clear_r1));
          } else {
            a_.sub_x_imm(0, R_P, 1);
            a_.ldr_x_uoff(R_IP0, R_ABI, offsetof(JitAbi, fn_clear_l1));
          }
          a_.blr(R_IP0);
          a_.mov_x(R_P, 0);
          a_.patch_imm19(skip, a_.pos());
        } else {
          const std::size_t loop_pos = a_.pos();
          a_.ldrb_off(0, R_P, 0);
          const std::size_t done_br = a_.emit_cbz_placeholder(0);
          a_.strb_off(R_ZR, R_P, 0);
          a_.add_p(in.arg);
          a_.emit_b_to(loop_pos);
          a_.patch_imm19(done_br, a_.pos());
        }
        break;
      }
      case Op::Halt:
        cache_.flush_and_clear();
        break;
      }
    }

    cache_.flush_and_clear();

    // Эпилог (общий для нормального завершения и прерывания по abort).
    const std::size_t epilogue_pos = a_.pos();
    for (const std::size_t j : abort_jumps_) {
      a_.patch_b26(j, epilogue_pos);
    }
    a_.str_x_uoff(R_OUT, R_ABI, offsetof(JitAbi, out_cur));
    a_.ldp_off(27, 28, R_SP, 80);
    a_.ldp_off(25, 26, R_SP, 64);
    a_.ldp_off(23, 24, R_SP, 48);
    a_.ldp_off(21, 22, R_SP, 32);
    a_.ldp_off(19, 20, R_SP, 16);
    a_.ldp_post(R_FP, R_LR, R_SP, 96);
    a_.ret();

    // Общий холодный трамплин опроса: сохраняет x4..x15 и x29, x30 (112 байт),
    // вызывает fn_poll(x20), сбрасывает счётчик x23 и возвращает флаг в x16.
    if (!poll_calls_.empty()) {
      const std::size_t tramp_pos = a_.pos();
      for (const std::size_t c : poll_calls_) {
        a_.patch_b26(c, tramp_pos);
      }
      a_.stp_pre(R_FP, R_LR, R_SP, -112);
      a_.stp_off(4, 5, R_SP, 16);
      a_.stp_off(6, 7, R_SP, 32);
      a_.stp_off(8, 9, R_SP, 48);
      a_.stp_off(10, 11, R_SP, 64);
      a_.stp_off(12, 13, R_SP, 80);
      a_.stp_off(14, 15, R_SP, 96);
      a_.mov_x(0, R_ABI);
      a_.ldr_x_uoff(R_IP0, R_ABI, offsetof(JitAbi, fn_poll));
      a_.blr(R_IP0);
      a_.mov_x(R_IP0, 0);
      a_.movz_x(R_BUDGET, static_cast<std::uint16_t>(kPollBudget >> 16U), 1);
      a_.ldp_off(14, 15, R_SP, 96);
      a_.ldp_off(12, 13, R_SP, 80);
      a_.ldp_off(10, 11, R_SP, 64);
      a_.ldp_off(8, 9, R_SP, 48);
      a_.ldp_off(6, 7, R_SP, 32);
      a_.ldp_off(4, 5, R_SP, 16);
      a_.ldp_post(R_FP, R_LR, R_SP, 112);
      a_.ret();
    }

    return a_.words();
  }
};

} // namespace

export namespace bf {

[[nodiscard]] bool run_jit(const ProgramIr &prog, const std::string *input,
                           const PollFn poll, void *poll_ctx) {
  if (prog.code.empty() || prog.code[0].op == Op::Halt) {
    if (!prog.pre_output.empty()) {
      (void)write_all(STDOUT_FILENO, prog.pre_output);
    }
    return true;
  }

  const bool line_buffered = (::isatty(STDOUT_FILENO) != 0);
  const bool has_poll = (poll != nullptr);

  JitCompiler compiler{prog.code, line_buffered, has_poll};
  const std::vector<std::uint32_t> &insns = compiler.compile();

  const long raw_pg = ::sysconf(_SC_PAGESIZE);
  if (raw_pg <= 0) {
    throw JitError{"Invalid page size"};
  }
  const auto pg = static_cast<std::size_t>(raw_pg);
  const std::size_t code_bytes = insns.size() * sizeof(std::uint32_t);
  const std::size_t map_size = (code_bytes + pg - 1) / pg * pg;

  void *mem = ::mmap(nullptr, map_size, PROT_READ | PROT_WRITE | PROT_EXEC,
                     MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
  if (mem == MAP_FAILED) {
    throw JitError{"mmap(MAP_JIT) failed"};
  }
  const MmapRegion region{mem, map_size};

  pthread_jit_write_protect_np(0);
  std::memcpy(mem, insns.data(), code_bytes);
  pthread_jit_write_protect_np(1);
  __builtin___clear_cache(static_cast<char *>(mem),
                          static_cast<char *>(mem) + code_bytes);

  JitState state;
  state.input = input;
  state.staged_out = prog.pre_output;
  state.line_buffered = line_buffered;
  state.committed = !has_poll;
  state.poll = poll;
  state.poll_ctx = poll_ctx;

  state.abi = JitAbi{
      .state = &state,
      .out_cur = state.out_buf.data(),
      .out_end = state.out_buf.data() + state.out_buf.size(),
      .fn_flush = jit_helper_flush,
      .fn_in = jit_helper_in,
      .fn_poll = jit_helper_poll,
      .fn_clear_r1 = jit_clear_r1,
      .fn_clear_l1 = jit_clear_l1,
      .fn_scan_r1 = jit_scan_r1,
      .fn_scan_l1 = jit_scan_l1,
      .fn_scan_p2 = jit_scan_p2,
      .fn_scan_n2 = jit_scan_n2,
      .fn_scan_p3 = jit_scan_p3,
      .fn_scan_n3 = jit_scan_n3,
      .fn_scan_p4 = jit_scan_p4,
      .fn_scan_n4 = jit_scan_n4,
      .fn_scan_p8 = jit_scan_p8,
      .fn_scan_n8 = jit_scan_n8,
  };

  if (state.committed && line_buffered &&
      state.staged_out.find('\n') != std::string::npos) {
    state.flush_all();
  }

  const auto entry = reinterpret_cast<RunCtxFn>(mem);
  const TapeMap tape;
  const bool ok = call_guarded(entry, tape.base(), &state.abi);
  if (!ok) {
    state.flush_all();
    throw std::runtime_error{"Pointer out of bounds"};
  }
  if (state.aborted) {
    return false;
  }
  state.flush_all();
  return true;
}

} // namespace bf

#else

export namespace bf {

[[nodiscard]] bool run_jit(const ProgramIr &, const std::string *, PollFn,
                           void *) {
  throw JitError{"ARM64 JIT is only supported on macOS/arm64"};
}

} // namespace bf

#endif
