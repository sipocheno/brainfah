module;

#include <unistd.h>

export module bf.codegen;

import std;
import bf.config;
import bf.ir;

namespace {

using namespace bf;

struct Chunk {
  std::string body;
  bool needs_neon{false};
  bool needs_clear_neon{false};
  std::set<int> neon_strides;
  std::set<int> unrolled_strides;
};

[[nodiscard]] constexpr bool is_neon_stride(const int s) noexcept {
  return s == 2 || s == -2 || s == 3 || s == -3 || s == 4 || s == -4 ||
         s == 8 || s == -8;
}

[[nodiscard]] std::string make_reg(const int off) {
  return off >= 0 ? std::format("r_p{}", off) : std::format("r_m{}", -off);
}

[[nodiscard]] std::string make_carry(const int off) {
  return off >= 0 ? std::format("c_p{}", off) : std::format("c_m{}", -off);
}

[[nodiscard]] std::string make_tmp(const int off) {
  return off >= 0 ? std::format("t_p{}", off) : std::format("t_m{}", -off);
}

void emit_neon_stride_helper(std::string &out, const int s) {
  const int a = s > 0 ? s : -s;

  if (a == 2 || a == 3 || a == 4) {
    const int block = a * 16;
    const int span_back = a * 15;
    const int max_off_right = 4096 - block;
    const int max_off_left = 4096 - a;
    const char *ld_ins = (a == 2) ? "ld2 {v0.16b, v1.16b}, [%1]"
                         : (a == 3)
                             ? "ld3 {v0.16b, v1.16b, v2.16b}, [%1]"
                             : "ld4 {v0.16b, v1.16b, v2.16b, v3.16b}, [%1]";
    const char *clob = (a == 2) ? "\"v0\", \"v1\", \"memory\""
                       : (a == 3)
                           ? "\"v0\", \"v1\", \"v2\", \"memory\""
                           : "\"v0\", \"v1\", \"v2\", \"v3\", \"memory\"";

    if (s > 0) {
      out += std::format(
          "#ifdef __aarch64__\n"
          "__attribute__((noinline, pure)) static u8 *bf_scan_p{}_slow(u8 *p) "
          "{{\n"
          "    for (;;) {{\n"
          "        if (((uintptr_t)p & 4095u) <= {}u) {{\n"
          "            uint64_t mask;\n"
          "            __asm__(\n"
          "                \"{}\\n\\t\"\n"
          "                \"cmeq v0.16b, v0.16b, #0\\n\\t\"\n"
          "                \"shrn v0.8b, v0.8h, #4\\n\\t\"\n"
          "                \"fmov %0, d0\"\n"
          "                : \"=r\"(mask) : \"r\"(p) : {});\n"
          "            if (mask != 0) return p + "
          "((size_t)(__builtin_ctzll(mask) >> 2) * {}u);\n"
          "            p += {};\n"
          "        }} else {{\n"
          "            if (*p == 0) return p;\n"
          "            p += {};\n"
          "        }}\n"
          "    }}\n"
          "}}\n"
          "static inline __attribute__((always_inline)) u8 *bf_scan_p{}(u8 *p) "
          "{{\n"
          "    if (!p[0]) return p;\n"
          "    if (!p[{}]) return p + {};\n"
          "    if (!p[{}]) return p + {};\n"
          "    return bf_scan_p{}_slow(p + {});\n"
          "}}\n"
          "#else\n"
          "static inline u8 *bf_scan_p{}(u8 *p) {{ while (*p) p += {}; return "
          "p; }}\n"
          "#endif\n\n",
          a, max_off_right, ld_ins, clob, a, block, a, a, a, a, a * 2, a * 2, a,
          a * 3, a, a);
    } else {
      out += std::format(
          "#ifdef __aarch64__\n"
          "__attribute__((noinline, pure)) static u8 *bf_scan_n{}_slow(u8 *p) "
          "{{\n"
          "    for (;;) {{\n"
          "        uintptr_t off = (uintptr_t)p & 4095u;\n"
          "        if (off >= {}u && off <= {}u) {{\n"
          "            u8 *q = p - {};\n"
          "            uint64_t mask;\n"
          "            __asm__(\n"
          "                \"{}\\n\\t\"\n"
          "                \"cmeq v0.16b, v0.16b, #0\\n\\t\"\n"
          "                \"shrn v0.8b, v0.8h, #4\\n\\t\"\n"
          "                \"fmov %0, d0\"\n"
          "                : \"=r\"(mask) : \"r\"(q) : {});\n"
          "            if (mask != 0) return p - "
          "((size_t)(__builtin_clzll(mask) >> 2) * {}u);\n"
          "            p -= {};\n"
          "        }} else {{\n"
          "            if (*p == 0) return p;\n"
          "            p -= {};\n"
          "        }}\n"
          "    }}\n"
          "}}\n"
          "static inline __attribute__((always_inline)) u8 *bf_scan_n{}(u8 *p) "
          "{{\n"
          "    if (!p[0]) return p;\n"
          "    if (!p[-{}]) return p - {};\n"
          "    if (!p[-{}]) return p - {};\n"
          "    return bf_scan_n{}_slow(p - {});\n"
          "}}\n"
          "#else\n"
          "static inline u8 *bf_scan_n{}(u8 *p) {{ while (*p) p -= {}; return "
          "p; }}\n"
          "#endif\n\n",
          a, span_back, max_off_left, span_back, ld_ins, clob, a, block, a, a,
          a, a, a * 2, a * 2, a, a * 3, a, a);
    }
    return;
  }

  // Страйд +-8: ld4.8h (64 байта = 8 шагов) + xtn.8b + cmeq.8b.
  if (a == 8) {
    if (s > 0) {
      out +=
          "#ifdef __aarch64__\n"
          "__attribute__((noinline, pure)) static u8 *bf_scan_p8_slow(u8 *p) "
          "{\n"
          "    for (;;) {\n"
          "        if (((uintptr_t)p & 4095u) <= 4032u) {\n"
          "            uint64_t mask;\n"
          "            __asm__(\n"
          "                \"ld4 {v0.8h, v1.8h, v2.8h, v3.8h}, [%1]\\n\\t\"\n"
          "                \"xtn v0.8b, v0.8h\\n\\t\"\n"
          "                \"cmeq v0.8b, v0.8b, #0\\n\\t\"\n"
          "                \"fmov %0, d0\"\n"
          "                : \"=r\"(mask) : \"r\"(p)\n"
          "                : \"v0\", \"v1\", \"v2\", \"v3\", \"memory\");\n"
          "            if (mask != 0) return p + "
          "((size_t)(__builtin_ctzll(mask) >> 3) * 8u);\n"
          "            p += 64;\n"
          "        } else {\n"
          "            if (*p == 0) return p;\n"
          "            p += 8;\n"
          "        }\n"
          "    }\n"
          "}\n"
          "static inline __attribute__((always_inline)) u8 *bf_scan_p8(u8 *p) "
          "{\n"
          "    if (!p[0]) return p;\n"
          "    if (!p[8]) return p + 8;\n"
          "    if (!p[16]) return p + 16;\n"
          "    return bf_scan_p8_slow(p + 24);\n"
          "}\n"
          "#else\n"
          "static inline u8 *bf_scan_p8(u8 *p) { while (*p) p += 8; return p; "
          "}\n"
          "#endif\n\n";
    } else {
      out +=
          "#ifdef __aarch64__\n"
          "__attribute__((noinline, pure)) static u8 *bf_scan_n8_slow(u8 *p) "
          "{\n"
          "    for (;;) {\n"
          "        uintptr_t off = (uintptr_t)p & 4095u;\n"
          "        if (off >= 56u && off <= 4088u) {\n"
          "            u8 *q = p - 56;\n"
          "            uint64_t mask;\n"
          "            __asm__(\n"
          "                \"ld4 {v0.8h, v1.8h, v2.8h, v3.8h}, [%1]\\n\\t\"\n"
          "                \"xtn v0.8b, v0.8h\\n\\t\"\n"
          "                \"cmeq v0.8b, v0.8b, #0\\n\\t\"\n"
          "                \"fmov %0, d0\"\n"
          "                : \"=r\"(mask) : \"r\"(q)\n"
          "                : \"v0\", \"v1\", \"v2\", \"v3\", \"memory\");\n"
          "            if (mask != 0) return p - "
          "((size_t)(__builtin_clzll(mask) >> 3) * 8u);\n"
          "            p -= 64;\n"
          "        } else {\n"
          "            if (*p == 0) return p;\n"
          "            p -= 8;\n"
          "        }\n"
          "    }\n"
          "}\n"
          "static inline __attribute__((always_inline)) u8 *bf_scan_n8(u8 *p) "
          "{\n"
          "    if (!p[0]) return p;\n"
          "    if (!p[-8]) return p - 8;\n"
          "    if (!p[-16]) return p - 16;\n"
          "    return bf_scan_n8_slow(p - 24);\n"
          "}\n"
          "#else\n"
          "static inline u8 *bf_scan_n8(u8 *p) { while (*p) p -= 8; return p; "
          "}\n"
          "#endif\n\n";
    }
  }
}

void emit_unrolled_stride_helper(std::string &out, const int s,
                                 const int unroll) {
  const std::int64_t a = std::llabs(static_cast<std::int64_t>(s));
  const char *dir = s > 0 ? "p" : "n";

  std::string body;
  for (int k = 0; k < unroll; ++k) {
    const std::int64_t d = static_cast<std::int64_t>(k) * s;
    if (d == 0) {
      body += "if (!p[0]) return p; ";
    } else {
      body += std::format("if (!p[{}]) return p + {}; ", d, d);
    }
  }
  const std::int64_t step = static_cast<std::int64_t>(unroll) * s;
  out += std::format("static inline __attribute__((always_inline)) u8* "
                     "bf_scan_{}{}(u8 *p) {{ for (;;) {{ {}p += {}; }} }}\n",
                     dir, a, body, step);
}

void emit_common_header(std::string &out, const bool needs_neon,
                        const bool needs_clear_neon,
                        const std::set<int> &neon_strides,
                        const std::set<int> &unrolled_strides,
                        const int unroll) {
  out += "#ifdef __APPLE__\n"
         "extern int *__error(void);\n"
         "#define BF_ERRNO (*__error())\n"
         "#define BF_EINTR 4\n"
         "#else\n"
         "#include <errno.h>\n"
         "#define BF_ERRNO errno\n"
         "#define BF_EINTR EINTR\n"
         "#endif\n"
         "typedef __UINT8_TYPE__ uint8_t;\n"
         "typedef __UINT64_TYPE__ uint64_t;\n"
         "typedef __UINTPTR_TYPE__ uintptr_t;\n"
         "typedef __SIZE_TYPE__ size_t;\n"
         "long write(int, const void *, size_t);\n"
         "int isatty(int);\n"
         "int getchar_unlocked(void);\n"
         "#define STDOUT_FILENO 1\n"
         "#define EOF (-1)\n"
         "typedef uint8_t u8;\n\n";

  if (needs_neon || needs_clear_neon) {
    out += "#ifdef __aarch64__\n"
           "typedef uint8_t v16u8 __attribute__((vector_size(16)));\n"
           "static inline __attribute__((always_inline)) uint64_t "
           "bf_neon_zero_mask(v16u8 v) {\n"
           "    uint64_t mask;\n"
           "    v16u8 t;\n"
           "    __asm__(\n"
           "        \"cmeq %1.16b, %2.16b, #0\\n\\t\"\n"
           "        \"shrn %1.8b, %1.8h, #4\\n\\t\"\n"
           "        \"fmov %0, %d1\"\n"
           "        : \"=r\"(mask), \"=&w\"(t)\n"
           "        : \"w\"(v));\n"
           "    return mask;\n"
           "}\n"
           "static inline __attribute__((always_inline)) v16u8 "
           "bf_neon_min(v16u8 a, v16u8 b) {\n"
           "    v16u8 r;\n"
           "    __asm__(\"umin %0.16b, %1.16b, %2.16b\" : \"=w\"(r) : "
           "\"w\"(a), \"w\"(b));\n"
           "    return r;\n"
           "}\n\n";
  }

  if (needs_neon) {
    out +=
        "__attribute__((noinline, pure)) static u8 *bf_scan_right_1_slow(u8 "
        "*p) {\n"
        "    uintptr_t mis = (uintptr_t)p & 15u;\n"
        "    u8 *q = p - mis;\n"
        "    v16u8 v;\n"
        "    __builtin_memcpy(&v, q, 16);\n"
        "    uint64_t mask = bf_neon_zero_mask(v) >> (mis * 4u);\n"
        "    if (mask != 0) return p + (__builtin_ctzll(mask) >> 2);\n"
        "    q += 16;\n"
        "    if (((uintptr_t)q & 16u) != 0) {\n"
        "        __builtin_memcpy(&v, q, 16);\n"
        "        mask = bf_neon_zero_mask(v);\n"
        "        if (mask != 0) return q + (__builtin_ctzll(mask) >> 2);\n"
        "        q += 16;\n"
        "    }\n"
        "    for (;;) {\n"
        "        v16u8 v0, v1;\n"
        "        __builtin_memcpy(&v0, q, 16);\n"
        "        __builtin_memcpy(&v1, q + 16, 16);\n"
        "        if (bf_neon_zero_mask(bf_neon_min(v0, v1)) != 0) {\n"
        "            uint64_t m0 = bf_neon_zero_mask(v0);\n"
        "            if (m0 != 0) return q + (__builtin_ctzll(m0) >> 2);\n"
        "            uint64_t m1 = bf_neon_zero_mask(v1);\n"
        "            return q + 16 + (__builtin_ctzll(m1) >> 2);\n"
        "        }\n"
        "        q += 32;\n"
        "    }\n"
        "}\n"
        "static inline __attribute__((always_inline)) u8 *scan_right_1(u8 *p) "
        "{\n"
        "    if (!p[0]) return p;\n"
        "    if (!p[1]) return p + 1;\n"
        "    if (!p[2]) return p + 2;\n"
        "    return bf_scan_right_1_slow(p + 3);\n"
        "}\n\n"
        "__attribute__((noinline, pure)) static u8 *bf_scan_left_1_slow(u8 *p) "
        "{\n"
        "    uintptr_t mis = (uintptr_t)p & 15u;\n"
        "    u8 *q = p - mis;\n"
        "    v16u8 v;\n"
        "    __builtin_memcpy(&v, q, 16);\n"
        "    uint64_t mask = bf_neon_zero_mask(v) << ((15u - mis) * 4u);\n"
        "    if (mask != 0) return p - (__builtin_clzll(mask) >> 2);\n"
        "    if (((uintptr_t)q & 16u) != 0) {\n"
        "        q -= 16;\n"
        "        __builtin_memcpy(&v, q, 16);\n"
        "        mask = bf_neon_zero_mask(v);\n"
        "        if (mask != 0) return q + 15 - (__builtin_clzll(mask) >> 2);\n"
        "    }\n"
        "    for (;;) {\n"
        "        q -= 32;\n"
        "        v16u8 v0, v1;\n"
        "        __builtin_memcpy(&v0, q, 16);\n"
        "        __builtin_memcpy(&v1, q + 16, 16);\n"
        "        if (bf_neon_zero_mask(bf_neon_min(v0, v1)) != 0) {\n"
        "            uint64_t m1 = bf_neon_zero_mask(v1);\n"
        "            if (m1 != 0) return q + 31 - (__builtin_clzll(m1) >> 2);\n"
        "            uint64_t m0 = bf_neon_zero_mask(v0);\n"
        "            return q + 15 - (__builtin_clzll(m0) >> 2);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "static inline __attribute__((always_inline)) u8 *scan_left_1(u8 *p) "
        "{\n"
        "    if (!p[0]) return p;\n"
        "    if (!p[-1]) return p - 1;\n"
        "    if (!p[-2]) return p - 2;\n"
        "    return bf_scan_left_1_slow(p - 3);\n"
        "}\n\n";
  }

  if (needs_clear_neon) {
    out +=
        "__attribute__((noinline)) static u8 *bf_clear_right_1_slow(u8 *p) {\n"
        "    const v16u8 zero = {0};\n"
        "    while (((uintptr_t)p & 15u) != 0) {\n"
        "        if (*p == 0) return p;\n"
        "        *p++ = 0;\n"
        "    }\n"
        "    for (;;) {\n"
        "        v16u8 v;\n"
        "        __builtin_memcpy(&v, p, 16);\n"
        "        uint64_t mask = bf_neon_zero_mask(v);\n"
        "        if (mask != 0) {\n"
        "            size_t k = (size_t)(__builtin_ctzll(mask) >> 2);\n"
        "            for (size_t i = 0; i < k; ++i) p[i] = 0;\n"
        "            return p + k;\n"
        "        }\n"
        "        __builtin_memcpy(p, &zero, 16);\n"
        "        p += 16;\n"
        "    }\n"
        "}\n"
        "static inline __attribute__((always_inline)) u8 *bf_clear_right_1(u8 "
        "*p) {\n"
        "    if (*p == 0) return p;\n"
        "    *p = 0;\n"
        "    return bf_clear_right_1_slow(p + 1);\n"
        "}\n\n"
        "__attribute__((noinline)) static u8 *bf_clear_left_1_slow(u8 *p) {\n"
        "    const v16u8 zero = {0};\n"
        "    while (((uintptr_t)p & 15u) != 0) {\n"
        "        if (*p == 0) return p;\n"
        "        *p-- = 0;\n"
        "    }\n"
        "    if (*p == 0) return p;\n"
        "    *p = 0;\n"
        "    for (;;) {\n"
        "        p -= 16;\n"
        "        v16u8 v;\n"
        "        __builtin_memcpy(&v, p, 16);\n"
        "        uint64_t mask = bf_neon_zero_mask(v);\n"
        "        if (mask != 0) {\n"
        "            size_t k = 15u - (size_t)(__builtin_clzll(mask) >> 2);\n"
        "            for (size_t i = k + 1u; i < 16u; ++i) p[i] = 0;\n"
        "            return p + k;\n"
        "        }\n"
        "        __builtin_memcpy(p, &zero, 16);\n"
        "    }\n"
        "}\n"
        "static inline __attribute__((always_inline)) u8 *bf_clear_left_1(u8 "
        "*p) {\n"
        "    if (*p == 0) return p;\n"
        "    *p = 0;\n"
        "    return bf_clear_left_1_slow(p - 1);\n"
        "}\n\n";
  }

  if (needs_neon || needs_clear_neon) {
    out += "#else\n";
    if (needs_neon) {
      out += "static inline u8 *scan_right_1(u8 *p) { while (*p) ++p; return "
             "p; }\n"
             "static inline u8 *scan_left_1(u8 *p) { while (*p) --p; return p; "
             "}\n";
    }
    if (needs_clear_neon) {
      out += "static inline u8 *bf_clear_right_1(u8 *p) { while (*p) { *p = 0; "
             "++p; } return p; }\n"
             "static inline u8 *bf_clear_left_1(u8 *p) { while (*p) { *p = 0; "
             "--p; } return p; }\n";
    }
    out += "#endif\n\n";
  }

  for (const int s : neon_strides) {
    emit_neon_stride_helper(out, s);
  }

  for (const int s : unrolled_strides) {
    emit_unrolled_stride_helper(out, s, unroll);
  }
  if (!unrolled_strides.empty()) {
    out += '\n';
  }
}

void emit_write_and_flush(std::string &out) {
  out += "__attribute__((noinline)) static void bf_write_all(const u8 *buf, "
         "size_t len) {\n"
         "    size_t off = 0;\n"
         "    while (off < len) {\n"
         "        long n = write(STDOUT_FILENO, buf + off, len - off);\n"
         "        if (n > 0) {\n"
         "            off += (size_t)n;\n"
         "        } else if (n < 0 && BF_ERRNO == BF_EINTR) {\n"
         "            continue;\n"
         "        } else {\n"
         "            break;\n"
         "        }\n"
         "    }\n"
         "}\n\n"
         "__attribute__((noinline)) static void bf_flush("
         "u8 * __restrict buf, size_t * __restrict pos) {\n"
         "    size_t n = *pos;\n"
         "    *pos = 0;\n"
         "    if (n > 0) bf_write_all(buf, n);\n"
         "}\n\n"
         "static inline __attribute__((always_inline)) void bf_out_impl("
         "u8 c, u8 * __restrict buf, size_t * __restrict pos, int lb) {\n"
         "    buf[(*pos)++] = c;\n"
         "    if (__builtin_expect(*pos == 65536 || (lb && c == 10), 0)) {\n"
         "        bf_flush(buf, pos);\n"
         "    }\n"
         "}\n\n";
}

void emit_pre_output_array(std::string &out, const std::string_view pre) {
  if (pre.empty()) {
    return;
  }
  out += std::format("static const u8 bf_pre_out[{}] = {{\n", pre.size());
  for (std::size_t i = 0; i < pre.size(); ++i) {
    if (i % 16 == 0) {
      out += "    ";
    }
    out += std::format("{},", static_cast<unsigned char>(pre[i]));
    if (i % 16 == 15 || i + 1 == pre.size()) {
      out += '\n';
    } else {
      out += ' ';
    }
  }
  out += "};\n\n";
}

[[nodiscard]] std::vector<std::string>
make_parallel_units(const std::vector<Chunk> &chunks,
                    const std::string_view pre_output, const int unroll) {
  static constexpr std::string_view state_struct =
      "struct bf_state {\n"
      "    u8 out_buf[65536];\n"
      "    size_t out_pos;\n"
      "    int lb;\n"
      "    const u8 *in;\n"
      "    size_t in_len, in_pos;\n"
      "    int in_set;\n"
      "};\n\n";

  static constexpr std::string_view part_helpers =
      "static inline __attribute__((always_inline)) void bf_out_s("
      "u8 c, struct bf_state * __restrict S) {\n"
      "    bf_out_impl(c, S->out_buf, &S->out_pos, S->lb);\n"
      "}\n\n"
      "__attribute__((noinline)) static u8 bf_get_s("
      "struct bf_state * __restrict S) {\n"
      "    if (S->in_set) return S->in_pos < S->in_len ? S->in[S->in_pos++] : "
      "0;\n"
      "    bf_flush(S->out_buf, &S->out_pos);\n"
      "    int c = getchar_unlocked();\n"
      "    return (u8)(c == EOF ? 0 : c);\n"
      "}\n\n"
      "#define bf_out(c) bf_out_s((c), S)\n"
      "#define bf_get() bf_get_s(S)\n\n";

  std::size_t total = 0;
  for (const auto &c : chunks) {
    total += c.body.size();
  }
  const long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
  const auto cap = static_cast<std::size_t>(std::clamp<long>(ncpu, 2L, 8L));
  const std::size_t nparts = std::min(cap, chunks.size());
  const std::size_t target = total / nparts + 1;

  std::vector<std::vector<std::size_t>> groups(1);
  std::size_t acc = 0;
  for (std::size_t k = 0; k < chunks.size(); ++k) {
    groups.back().push_back(k);
    acc += chunks[k].body.size();
    if (acc >= target && groups.size() < nparts) {
      groups.emplace_back();
      acc = 0;
    }
  }
  if (groups.back().empty()) {
    groups.pop_back();
  }

  std::vector<std::string> units;
  units.reserve(groups.size() + 1);

  {
    std::string m;
    emit_common_header(m, false, false, {}, {}, unroll);
    emit_write_and_flush(m);
    emit_pre_output_array(m, pre_output);
    m += state_struct;
    m += "static struct bf_state bf_S;\n";
    m += std::format("void *bf_segs[{}];\n", groups.size());
    m += std::format("size_t bf_nsegs = {};\n", groups.size());
    m += "void bf_set_input(const u8 *p, size_t n) { bf_S.in = p; "
         "bf_S.in_len = n; bf_S.in_pos = 0; bf_S.in_set = 1; }\n";
    m += "void bf_flush_out(void) { bf_flush(bf_S.out_buf, &bf_S.out_pos); "
         "}\n\n";
    m += "void bf_run(u8 * __restrict base) {\n"
         "    u8 *p = base;\n"
         "    bf_S.out_pos = 0;\n"
         "    bf_S.lb = isatty(STDOUT_FILENO);\n";
    if (!pre_output.empty()) {
      m +=
          std::format("    bf_write_all(bf_pre_out, {});\n", pre_output.size());
    }
    for (std::size_t i = 0; i < groups.size(); ++i) {
      m += std::format("    p = ((u8 *(*)(u8 *, struct bf_state "
                       "*))bf_segs[{}])(p, &bf_S);\n",
                       i);
    }
    m += "    (void)p;\n"
         "    bf_flush(bf_S.out_buf, &bf_S.out_pos);\n"
         "}\n";
    units.push_back(std::move(m));
  }

  for (const auto &g : groups) {
    bool group_neon = false;
    bool group_clear = false;
    std::set<int> group_nstrides;
    std::set<int> group_ustrides;
    for (const std::size_t k : g) {
      group_neon = group_neon || chunks[k].needs_neon;
      group_clear = group_clear || chunks[k].needs_clear_neon;
      group_nstrides.insert(chunks[k].neon_strides.begin(),
                            chunks[k].neon_strides.end());
      group_ustrides.insert(chunks[k].unrolled_strides.begin(),
                            chunks[k].unrolled_strides.end());
    }
    std::string u;
    emit_common_header(u, group_neon, group_clear, group_nstrides,
                       group_ustrides, unroll);
    emit_write_and_flush(u);
    u += state_struct;
    u += part_helpers;
    std::string calls;
    for (const std::size_t k : g) {
      u += std::format("static __attribute__((noinline)) u8 *bf_seg_{}("
                       "u8 * __restrict p, struct bf_state * __restrict S) {{\n"
                       "{}"
                       "    return p;\n"
                       "}}\n\n",
                       k, chunks[k].body);
      calls += std::format("    p = bf_seg_{}(p, S);\n", k);
    }
    u += "u8 *bf_part(u8 * __restrict p, struct bf_state * __restrict S) {\n" +
         calls + "    return p;\n}\n";
    units.push_back(std::move(u));
  }

  return units;
}

} // namespace

export namespace bf {

[[nodiscard]] std::string
generate_c(const ProgramIr &prog, const Config &cfg,
           std::vector<std::string> *units = nullptr) {
  constexpr std::size_t kSeg{50'000};
  constexpr std::size_t kParallel{200'000};

  const auto &ir = prog.code;
  std::vector<Chunk> chunks(1);
  chunks.back().body.reserve(
      std::min<std::size_t>(ir.size() * 32 + 1024, kSeg * 2));

  int depth = 1;
  std::vector<std::string> wstack;

  const auto cur = [&]() -> Chunk & { return chunks.back(); };
  const auto line = [&](const std::string_view s) {
    auto &out = cur().body;
    out.append(static_cast<std::size_t>(depth) * 2 + 2, ' ');
    out.append(s);
    out += '\n';
  };
  const auto open_loop = [&](const std::string &cond) {
    line("if (" + cond + ") do {");
    wstack.push_back(cond);
    ++depth;
  };
  const auto open_do_loop = [&](const std::string &cond) {
    line("do {");
    wstack.push_back(cond);
    ++depth;
  };
  const auto close_loop = [&] {
    --depth;
    line("} while (" + wstack.back() + ");");
    wstack.pop_back();
  };

  const auto cell_ref = [](const int off, const bool regs) -> std::string {
    return regs ? make_reg(off) : std::format("p[{}]", off);
  };

  const auto emit_bit_add = [&](const std::string &dst, const std::string &src,
                                const Op op, const std::uint8_t flags,
                                const int arg) {
    const int factor = mod256(arg);
    const std::string expr = (op == Op::ShrAdd)
                                 ? std::format("({} >> {}u)", src, flags)
                                 : std::format("({} & {}u)", src, flags);
    if (factor == 1) {
      line(std::format("{} += (u8){};", dst, expr));
    } else if (factor == 255) {
      line(std::format("{} -= (u8){};", dst, expr));
    } else {
      line(std::format("{} += (u8)({}u * {});", dst, factor, expr));
    }
  };

  const auto emit_divmod = [&](const Ir &ins, const bool regs,
                               const std::set<int> *mem_only = nullptr) {
    const auto ref = [&](const int off) -> std::string {
      if (regs && (mem_only == nullptr || !mem_only->contains(off))) {
        return make_reg(off);
      }
      return std::format("p[{}]", off);
    };
    const bool has_r = divmod_has_r(ins.flags);
    const bool has_q = divmod_has_q(ins.flags);
    const bool is_const = divmod_is_const(ins.flags);
    const int k_const = divmod_const_k(ins.arg);
    const int q_step = divmod_q_step(ins.arg);

    const std::string n_ref = ref(ins.off);
    const std::string c_ref = ref(ins.off2);
    const std::string r_ref = has_r ? ref(ins.off3) : std::string{};
    const std::string q_ref = has_q ? ref(ins.off4) : std::string{};

    line("{");
    ++depth;
    line(std::format("unsigned _n = {};", n_ref));
    line("if (_n) {");
    ++depth;
    line(std::format("unsigned _c = {};", c_ref));
    line("unsigned _ce = _c ? _c : 256u;");
    line(std::format("{} = 0;", n_ref));
    line("if (_n < _ce) {");
    ++depth;
    line(std::format("{} = (u8)(_c - _n);", c_ref));
    if (has_r) {
      line(std::format("{} = (u8)({} + _n);", r_ref, r_ref));
    }
    --depth;
    line("} else {");
    ++depth;
    line("unsigned _m = _n - _c;");
    if (is_const) {
      line(std::format("unsigned _tr = 1u + _m / {}u;", k_const));
      line(std::format("unsigned _rm = _m % {}u;", k_const));
      line(std::format("{} = (u8)({}u - _rm);", c_ref, k_const));
      if (has_r) {
        line(std::format("{} = (u8)_rm;", r_ref));
      }
      if (has_q) {
        if (q_step == 1) {
          line(std::format("{} = (u8)({} + _tr);", q_ref, q_ref));
        } else {
          line(std::format("{} = (u8)({} + _tr * {}u);", q_ref, q_ref, q_step));
        }
      }
    } else {
      line(std::format("unsigned _d = (unsigned)(u8)({} + _c);", r_ref));
      line("if (_d) {");
      ++depth;
      line("unsigned _tr = 1u + _m / _d;");
      line("unsigned _rm = _m % _d;");
      line(std::format("{} = (u8)(_d - _rm);", c_ref));
      if (has_r) {
        line(std::format("{} = (u8)_rm;", r_ref));
      }
      if (has_q) {
        if (q_step == 1) {
          line(std::format("{} = (u8)({} + _tr);", q_ref, q_ref));
        } else {
          line(std::format("{} = (u8)({} + _tr * {}u);", q_ref, q_ref, q_step));
        }
      }
      --depth;
      line("} else {");
      ++depth;
      line(std::format("{} = (u8)(0u - _m);", c_ref));
      if (has_r) {
        line(std::format("{} = (u8)_m;", r_ref));
      }
      if (has_q) {
        line(std::format("{} = (u8)({} + {}u);", q_ref, q_ref, q_step));
      }
      --depth;
      line("}");
    }
    --depth;
    line("}");
    --depth;
    line("}");
    --depth;
    line("}");
  };

  // If-conversion для коротких `if (cond) { straight-line body }` без Else.
  const auto try_branchless = [&](const std::size_t open,
                                  const bool regs) -> std::size_t {
    if (cfg.branchless == 0) {
      return 0;
    }
    const auto end_idx = static_cast<std::size_t>(ir[open].arg);
    if (ir[end_idx].op != Op::EndIf) {
      return 0;
    }
    const std::size_t max_ops = cfg.branchless == 1 ? 4 : 12;
    if (end_idx <= open + 1 || end_idx - open - 1 > max_ops) {
      return 0;
    }

    std::set<int> cells;
    std::set<int> written;
    cells.insert(ir[open].off);
    for (std::size_t k = open + 1; k < end_idx; ++k) {
      const Ir &b = ir[k];
      switch (b.op) {
      case Op::Add:
      case Op::Set:
        cells.insert(b.off);
        written.insert(b.off);
        break;
      case Op::MulAdd:
      case Op::MulAddClear:
      case Op::ShrAdd:
      case Op::AndAdd:
        cells.insert(b.off);
        cells.insert(b.off2);
        written.insert(b.off2);
        if (b.op == Op::MulAddClear) {
          written.insert(b.off);
        }
        break;
      default:
        return 0;
      }
    }

    if (!regs && cells.size() > 1) {
      return 0;
    }

    const auto ref = [&](const int off) -> std::string {
      return cell_ref(off, regs);
    };

    std::string cond_expr;
    if (ir[open].op == Op::IfNonZero) {
      cond_expr = std::format("{} != 0", ref(ir[open].off));
    } else if (ir[open].op == Op::IfZero) {
      cond_expr = std::format("{} == 0", ref(ir[open].off));
    } else if (ir[open].op == Op::IfGe) {
      cond_expr = std::format("{} >= {}u", ref(ir[open].off), ir[open].flags);
    } else {
      cond_expr = std::format("({} & 1u) != 0", ref(ir[open].off));
    }

    line("{");
    ++depth;
    line(std::format("const int cnd = {};", cond_expr));
    for (const int off : cells) {
      line(std::format("u8 {} = {};", make_tmp(off), ref(off)));
    }
    for (std::size_t k = open + 1; k < end_idx; ++k) {
      const Ir &b = ir[k];
      switch (b.op) {
      case Op::Add:
        line(std::format("{} += {}u;", make_tmp(b.off), mod256(b.arg)));
        break;
      case Op::Set:
        line(std::format("{} = {}u;", make_tmp(b.off), mod256(b.arg)));
        break;
      case Op::ShrAdd:
      case Op::AndAdd:
        emit_bit_add(make_tmp(b.off2), make_tmp(b.off), b.op, b.flags, b.arg);
        break;
      default: {
        const int factor = mod256(b.arg);
        if (factor == 1) {
          line(std::format("{} += {};", make_tmp(b.off2), make_tmp(b.off)));
        } else if (factor == 255) {
          line(std::format("{} -= {};", make_tmp(b.off2), make_tmp(b.off)));
        } else {
          line(std::format("{} += (u8)({}u * {});", make_tmp(b.off2), factor,
                           make_tmp(b.off)));
        }
        if (b.op == Op::MulAddClear) {
          line(std::format("{} = 0;", make_tmp(b.off)));
        }
        break;
      }
      }
    }
    for (const int off : written) {
      line(std::format("{} = cnd ? {} : {};", ref(off), make_tmp(off),
                       ref(off)));
    }
    --depth;
    line("}");
    return end_idx;
  };

  // Strided record-циклы `while (p[t]) { body; p += s; }` с поддержкой:
  // - def_written (без мёртвых загрузок перед Set);
  // - skip_store (устранение мёртвых записей carried-ячеек);
  // - deferred_carry (перенос `p[base + s] += d` в регистре `c_base`);
  // - mem_cond_cells (безопасное хранение условных ячеек вне [min_u, max_u]).
  const auto try_strided = [&](const std::size_t open) -> std::size_t {
    if (!cfg.strided) {
      return 0;
    }
    const auto end_idx = static_cast<std::size_t>(ir[open].arg);
    if (ir[end_idx].op != Op::MoveJnz) {
      return 0;
    }
    const int cond_off = ir[open].off;
    if (ir[end_idx].off != cond_off) {
      return 0;
    }
    const int s = ir[end_idx].off2;
    if (s == 0) {
      return 0;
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

    for (std::size_t k = open + 1; k < end_idx; ++k) {
      const Ir &b = ir[k];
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
        return 0;
      }
    }
    if (nested != 0) {
      return 0;
    }

    const int min_u = *uncond.begin();
    const int max_u = *uncond.rbegin();

    // Ищем кандидатов на deferred_carry: hi = base + s встречается ровно в
    // одном Add (и ни в каких других операциях), base в uncond, base != cond.
    std::map<int, int> carry_hi_to_base;
    std::set<int> carry_bases;
    std::set<int> mem_cond;

    for (const int o : cond_cells) {
      if (o >= min_u && o <= max_u) {
        continue;
      }
      if (uncond.contains(o)) {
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
      // Обычная условная ячейка вне [min_u, max_u]: оставляем в памяти p[o],
      // если она не перекрывается со сдвигом s ни с какими ячейками цикла.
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
        return 0;
      }
      mem_cond.insert(o);
    }

    // Удаляем carry_hi и mem_cond из промоученных множеств.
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
    if (all.size() + carry_bases.size() >
        static_cast<std::size_t>(cfg.promote)) {
      return 0;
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

    // Устранение мёртвой записи p[o] в теле цикла, если на следующей итерации
    // тот же физический адрес (dst = o - s) безусловно перезаписывается.
    std::set<int> skip_store;
    std::map<int, int> exit_store; // dst -> dst (финальная запись после цикла)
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

    const auto sref = [&](const int off) -> std::string {
      if (mem_cond.contains(off)) {
        return std::format("p[{}]", off);
      }
      return make_reg(off);
    };

    line("{");
    ++depth;
    line(std::format("u8 {} = p[{}];", make_reg(cond_off), cond_off));
    line(std::format("if ({}) {{", make_reg(cond_off)));
    ++depth;
    for (const int o : all) {
      if (o == cond_off) {
        continue;
      }
      if (carried.contains(o)) {
        line(std::format("u8 {} = p[{}];", make_reg(o), o));
      } else {
        line(std::format("u8 {} = 0;", make_reg(o)));
      }
    }
    for (const int b : carry_bases) {
      line(std::format("u8 {} = 0;", make_carry(b)));
    }
    line("do {");
    ++depth;
    for (const int o : reads) {
      if (o != cond_off && !carried.contains(o)) {
        if (carry_bases.contains(o)) {
          line(std::format("{} = (u8)(p[{}] + {});", make_reg(o), o,
                           make_carry(o)));
          line(std::format("{} = 0;", make_carry(o)));
        } else {
          line(std::format("{} = p[{}];", make_reg(o), o));
        }
      }
    }
    for (std::size_t k = open + 1; k < end_idx; ++k) {
      const Ir &b = ir[k];
      switch (b.op) {
      case Op::Add:
        if (const auto it = carry_hi_to_base.find(b.off);
            it != carry_hi_to_base.end()) {
          line(
              std::format("{} += {}u;", make_carry(it->second), mod256(b.arg)));
        } else {
          line(std::format("{} += {}u;", sref(b.off), mod256(b.arg)));
        }
        break;
      case Op::Set:
        line(std::format("{} = {}u;", sref(b.off), mod256(b.arg)));
        break;
      case Op::MulCells:
        line(std::format("{} += (u8)({}u * {} * {});", sref(b.off2),
                         mod256(b.arg), sref(b.off), sref(b.off3)));
        break;
      case Op::MulAdd:
      case Op::MulAddClear: {
        const int factor = mod256(b.arg);
        if (factor == 1) {
          line(std::format("{} += {};", sref(b.off2), sref(b.off)));
        } else if (factor == 255) {
          line(std::format("{} -= {};", sref(b.off2), sref(b.off)));
        } else {
          line(std::format("{} += (u8)({}u * {});", sref(b.off2), factor,
                           sref(b.off)));
        }
        if (b.op == Op::MulAddClear) {
          line(std::format("{} = 0;", sref(b.off)));
        }
        break;
      }
      case Op::ShrAdd:
      case Op::AndAdd:
        emit_bit_add(sref(b.off2), sref(b.off), b.op, b.flags, b.arg);
        break;
      case Op::DivMod:
        emit_divmod(b, true, &mem_cond);
        break;
      case Op::IfNonZero:
        if (mem_cond.empty() && carry_bases.empty()) {
          if (const std::size_t e = try_branchless(k, true); e != 0) {
            k = e;
            break;
          }
        }
        line(std::format("if ({}) {{", sref(b.off)));
        ++depth;
        break;
      case Op::IfZero:
        if (mem_cond.empty() && carry_bases.empty()) {
          if (const std::size_t e = try_branchless(k, true); e != 0) {
            k = e;
            break;
          }
        }
        line(std::format("if (!{}) {{", sref(b.off)));
        ++depth;
        break;
      case Op::IfGe:
        if (mem_cond.empty() && carry_bases.empty()) {
          if (const std::size_t e = try_branchless(k, true); e != 0) {
            k = e;
            break;
          }
        }
        line(std::format("if ({} >= {}u) {{", sref(b.off), b.flags));
        ++depth;
        break;
      case Op::IfOdd:
        if (mem_cond.empty() && carry_bases.empty()) {
          if (const std::size_t e = try_branchless(k, true); e != 0) {
            k = e;
            break;
          }
        }
        line(std::format("if ({} & 1u) {{", sref(b.off)));
        ++depth;
        break;
      case Op::Else:
        --depth;
        line("} else {");
        ++depth;
        break;
      case Op::EndIf:
        --depth;
        line("}");
        break;
      default:
        break;
      }
    }
    for (const int o : writes) {
      if (!skip_store.contains(o)) {
        line(std::format("p[{}] = {};", o, make_reg(o)));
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
        line(std::format("{} = {};", make_reg(static_cast<int>(prev)),
                         make_reg(o)));
      }
    }
    line(std::format("p += {};", s));
    if (!carried.contains(cond_off)) {
      line(std::format("{} = p[{}];", make_reg(cond_off), cond_off));
    }
    --depth;
    line(std::format("}} while ({});", make_reg(cond_off)));
    for (const auto &[dst, _] : exit_store) {
      (void)_;
      line(std::format("p[{}] = {};", dst, make_reg(dst)));
    }
    for (const int b : carry_bases) {
      line(
          std::format("if ({}) p[{}] += {};", make_carry(b), b, make_carry(b)));
    }
    --depth;
    line("}");
    --depth;
    line("}");
    return end_idx;
  };

  for (std::size_t i = 0; i < ir.size(); ++i) {
    const Ir &in = ir[i];
    switch (in.op) {
    case Op::Add:
      line(std::format("p[{}] += {}u;", in.off, mod256(in.arg)));
      break;
    case Op::Set:
      line(std::format("p[{}] = {}u;", in.off, mod256(in.arg)));
      break;
    case Op::Move:
      line(std::format("p += {};", in.arg));
      break;
    case Op::Probe:
      line("(void)*(const volatile u8 *)p;");
      break;
    case Op::Out:
      line(std::format("bf_out(p[{}]);", in.off));
      break;
    case Op::In:
      line(std::format("p[{}] = bf_get();", in.off));
      break;
    case Op::IfNonZero:
      if (const std::size_t e = try_branchless(i, false); e != 0) {
        i = e;
        break;
      }
      line(std::format("if (p[{}]) {{", in.off));
      ++depth;
      break;
    case Op::IfZero:
      if (const std::size_t e = try_branchless(i, false); e != 0) {
        i = e;
        break;
      }
      line(std::format("if (!p[{}]) {{", in.off));
      ++depth;
      break;
    case Op::IfGe:
      if (const std::size_t e = try_branchless(i, false); e != 0) {
        i = e;
        break;
      }
      line(std::format("if (p[{}] >= {}u) {{", in.off, in.flags));
      ++depth;
      break;
    case Op::IfOdd:
      if (const std::size_t e = try_branchless(i, false); e != 0) {
        i = e;
        break;
      }
      line(std::format("if (p[{}] & 1u) {{", in.off));
      ++depth;
      break;
    case Op::Else:
      --depth;
      line("} else {");
      ++depth;
      break;
    case Op::EndIf:
      --depth;
      line("}");
      break;
    case Op::JumpIfZero: {
      if (const std::size_t e = try_strided(i); e != 0) {
        i = e;
        break;
      }
      std::set<int> read_before_write;
      std::set<int> written_cells;
      std::set<int> uncond_cells;
      std::set<int> cond_cells;
      std::set<int> def_written;

      read_before_write.insert(in.off);
      uncond_cells.insert(in.off);

      bool can_promote = true;
      bool has_out = false;
      bool saw_inner_loop = false;
      int nested = 0;
      const auto close_idx = static_cast<std::size_t>(in.arg);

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

      for (std::size_t k = i + 1; k < close_idx; ++k) {
        const Ir &body = ir[k];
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
        case Op::Out:
          has_out = true;
          touch(body.off, true, false, false);
          break;
        default:
          can_promote = false;
          break;
        }
        if (!can_promote) {
          break;
        }
      }
      if (ir[close_idx].op != Op::JumpIfNotZero || nested != 0) {
        can_promote = false;
      }

      if (can_promote) {
        const int min_u = *uncond_cells.begin();
        const int max_u = *uncond_cells.rbegin();
        for (const int off : cond_cells) {
          if (off < min_u || off > max_u) {
            can_promote = false;
            break;
          }
        }
      }

      std::set<int> all_cells = read_before_write;
      all_cells.insert(written_cells.begin(), written_cells.end());

      const std::size_t max_regs = static_cast<std::size_t>(
          has_out ? std::min(cfg.promote, 8) : cfg.promote);

      if (can_promote && all_cells.size() <= max_regs) {
        line("{");
        ++depth;
        line(std::format("u8 {} = p[{}];", make_reg(in.off), in.off));
        line(std::format("if ({}) {{", make_reg(in.off)));
        ++depth;
        for (const int off : all_cells) {
          if (off == in.off) {
            continue;
          }
          if (read_before_write.contains(off)) {
            line(std::format("u8 {} = p[{}];", make_reg(off), off));
          } else {
            line(std::format("u8 {} = 0;", make_reg(off)));
          }
        }
        open_do_loop(make_reg(in.off));

        for (std::size_t k = i + 1; k < close_idx; ++k) {
          const Ir &body = ir[k];
          switch (body.op) {
          case Op::Add:
            line(std::format("{} += {}u;", make_reg(body.off),
                             mod256(body.arg)));
            break;
          case Op::Set:
            line(
                std::format("{} = {}u;", make_reg(body.off), mod256(body.arg)));
            break;
          case Op::MulAdd:
          case Op::MulAddClear: {
            const int factor = mod256(body.arg);
            if (factor == 1) {
              line(std::format("{} += {};", make_reg(body.off2),
                               make_reg(body.off)));
            } else if (factor == 255) {
              line(std::format("{} -= {};", make_reg(body.off2),
                               make_reg(body.off)));
            } else {
              line(std::format("{} += (u8)({}u * {});", make_reg(body.off2),
                               factor, make_reg(body.off)));
            }
            if (body.op == Op::MulAddClear) {
              line(std::format("{} = 0;", make_reg(body.off)));
            }
            break;
          }
          case Op::ShrAdd:
          case Op::AndAdd:
            emit_bit_add(make_reg(body.off2), make_reg(body.off), body.op,
                         body.flags, body.arg);
            break;
          case Op::MulCells:
            line(std::format("{} += (u8)({}u * {} * {});", make_reg(body.off2),
                             mod256(body.arg), make_reg(body.off),
                             make_reg(body.off3)));
            break;
          case Op::DivMod:
            emit_divmod(body, true);
            break;
          case Op::JumpIfZero:
            open_loop(make_reg(body.off));
            break;
          case Op::JumpIfNotZero:
            close_loop();
            break;
          case Op::IfNonZero:
            if (const std::size_t e = try_branchless(k, true); e != 0) {
              k = e;
              break;
            }
            line(std::format("if ({}) {{", make_reg(body.off)));
            ++depth;
            break;
          case Op::IfZero:
            if (const std::size_t e = try_branchless(k, true); e != 0) {
              k = e;
              break;
            }
            line(std::format("if (!{}) {{", make_reg(body.off)));
            ++depth;
            break;
          case Op::IfGe:
            if (const std::size_t e = try_branchless(k, true); e != 0) {
              k = e;
              break;
            }
            line(std::format("if ({} >= {}u) {{", make_reg(body.off),
                             body.flags));
            ++depth;
            break;
          case Op::IfOdd:
            if (const std::size_t e = try_branchless(k, true); e != 0) {
              k = e;
              break;
            }
            line(std::format("if ({} & 1u) {{", make_reg(body.off)));
            ++depth;
            break;
          case Op::Else:
            --depth;
            line("} else {");
            ++depth;
            break;
          case Op::EndIf:
            --depth;
            line("}");
            break;
          case Op::Out:
            line(std::format("bf_out({});", make_reg(body.off)));
            break;
          default:
            break;
          }
        }

        close_loop();
        for (const int off : written_cells) {
          line(std::format("p[{}] = {};", off, make_reg(off)));
        }
        --depth;
        line("}");
        --depth;
        line("}");
        i = close_idx;
      } else {
        open_loop(std::format("p[{}]", in.off));
      }
      break;
    }
    case Op::JumpIfNotZero:
      close_loop();
      break;
    case Op::MoveJnz:
      line(std::format("p += {};", in.off2));
      close_loop();
      break;
    case Op::MulAdd:
    case Op::MulAddClear: {
      const int factor = mod256(in.arg);
      if (factor == 1) {
        line(std::format("p[{}] += p[{}];", in.off2, in.off));
      } else if (factor == 255) {
        line(std::format("p[{}] -= p[{}];", in.off2, in.off));
      } else {
        line(std::format("p[{}] += (u8)({}u * p[{}]);", in.off2, factor,
                         in.off));
      }
      if (in.op == Op::MulAddClear) {
        line(std::format("p[{}] = 0;", in.off));
      }
      break;
    }
    case Op::ShrAdd:
    case Op::AndAdd:
      emit_bit_add(std::format("p[{}]", in.off2), std::format("p[{}]", in.off),
                   in.op, in.flags, in.arg);
      break;
    case Op::MulCells:
      line(std::format("p[{}] += (u8)({}u * p[{}] * p[{}]);", in.off2,
                       mod256(in.arg), in.off, in.off3));
      break;
    case Op::DivMod:
      emit_divmod(in, false);
      break;
    case Op::Scan: {
      const std::int64_t a = std::llabs(static_cast<std::int64_t>(in.arg));
      if (cfg.scan == 3 && is_neon_stride(in.arg)) {
        cur().neon_strides.insert(in.arg);
        line(std::format("p = bf_scan_{}{}(p);", in.arg > 0 ? "p" : "n", a));
      } else if (cfg.scan == 3 && a >= 2) {
        cur().unrolled_strides.insert(in.arg);
        line(std::format("p = bf_scan_{}{}(p);", in.arg > 0 ? "p" : "n", a));
      } else if (cfg.scan != 0 && a == 1) {
        cur().needs_neon = true;
        line(in.arg == 1 ? "p = scan_right_1(p);" : "p = scan_left_1(p);");
      } else {
        line(std::format("while (*p) p += {};", in.arg));
      }
      break;
    }
    case Op::ClearScan: {
      if (cfg.scan != 0 && (in.arg == 1 || in.arg == -1)) {
        cur().needs_clear_neon = true;
        line(in.arg == 1 ? "p = bf_clear_right_1(p);"
                         : "p = bf_clear_left_1(p);");
      } else {
        line(std::format("while (*p) {{ *p = 0; p += {}; }}", in.arg));
      }
      break;
    }
    case Op::Halt:
      break;
    }

    if (depth == 1 && cur().body.size() >= kSeg) {
      chunks.emplace_back();
    }
  }

  if (chunks.size() > 1 && chunks.back().body.empty()) {
    chunks.pop_back();
  }

  std::size_t total_body_size = 0;
  bool any_neon = false;
  bool any_clear = false;
  std::set<int> all_nstrides;
  std::set<int> all_ustrides;
  for (const auto &c : chunks) {
    total_body_size += c.body.size();
    any_neon = any_neon || c.needs_neon;
    any_clear = any_clear || c.needs_clear_neon;
    all_nstrides.insert(c.neon_strides.begin(), c.neon_strides.end());
    all_ustrides.insert(c.unrolled_strides.begin(), c.unrolled_strides.end());
  }

  if (units != nullptr && total_body_size > kParallel && chunks.size() >= 2) {
    *units = make_parallel_units(chunks, prog.pre_output, cfg.unroll);
    return {};
  }

  std::string out;
  out.reserve(total_body_size + prog.pre_output.size() * 4 + 4096);
  emit_common_header(out, any_neon, any_clear, all_nstrides, all_ustrides,
                     cfg.unroll);
  emit_write_and_flush(out);
  emit_pre_output_array(out, prog.pre_output);

  out += "static u8 out_buf[65536];\n"
         "static size_t out_pos;\n"
         "static int bf_lb;\n"
         "static const u8 *bf_in;\n"
         "static size_t bf_in_len, bf_in_pos;\n"
         "static int bf_in_set;\n\n"
         "static inline __attribute__((always_inline)) void bf_out(u8 c) {\n"
         "    bf_out_impl(c, out_buf, &out_pos, bf_lb);\n"
         "}\n\n"
         "void bf_set_input(const u8 *p, size_t n) {\n"
         "    bf_in = p; bf_in_len = n; bf_in_pos = 0; bf_in_set = 1;\n"
         "}\n\n"
         "__attribute__((noinline)) static u8 bf_get(void) {\n"
         "    if (bf_in_set) return bf_in_pos < bf_in_len ? bf_in[bf_in_pos++] "
         ": 0;\n"
         "    bf_flush(out_buf, &out_pos);\n"
         "    int c = getchar_unlocked();\n"
         "    return (u8)(c == EOF ? 0 : c);\n"
         "}\n\n"
         "#ifdef BF_PGO\n"
         "extern int __llvm_profile_write_file(void);\n"
         "void bf_pgo_dump(void) { (void)__llvm_profile_write_file(); }\n"
         "#endif\n\n"
         "void bf_flush_out(void) { bf_flush(out_buf, &out_pos); }\n\n";

  const bool segmented = total_body_size > 2 * kSeg && chunks.size() >= 2;
  std::string calls;
  if (segmented) {
    for (std::size_t k = 0; k < chunks.size(); ++k) {
      out += std::format("static __attribute__((noinline)) u8 *bf_seg_{}(u8 * "
                         "__restrict p) {{\n"
                         "{}"
                         "    return p;\n"
                         "}}\n\n",
                         k, chunks[k].body);
      calls += std::format("    p = bf_seg_{}(p);\n", k);
    }
  }

  out += "void bf_run(u8 * __restrict base) {\n"
         "    u8 * __restrict p = base;\n"
         "    out_pos = 0;\n"
         "    bf_lb = isatty(STDOUT_FILENO);\n";
  if (!prog.pre_output.empty()) {
    out += std::format("    bf_write_all(bf_pre_out, {});\n",
                       prog.pre_output.size());
  }
  if (segmented) {
    out += calls;
  } else {
    for (const auto &c : chunks) {
      out += c.body;
    }
  }
  out += "    (void)p;\n"
         "    bf_flush(out_buf, &out_pos);\n"
         "}\n";

  return out;
}

} // namespace bf
