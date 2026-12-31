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
  std::set<int> unrolled_strides;
};

[[nodiscard]] std::string make_reg(const int off) {
  return off >= 0 ? std::format("r_p{}", off) : std::format("r_m{}", -off);
}

[[nodiscard]] std::string make_tmp(const int off) {
  return off >= 0 ? std::format("t_p{}", off) : std::format("t_m{}", -off);
}

void emit_common_header(std::string &out, const bool needs_neon,
                        const std::set<int> &unrolled_strides,
                        const int unroll) {
  out += "#include <errno.h>\n"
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

  if (needs_neon) {
    out +=
        "#ifdef __ARM_NEON\n"
        "#include <arm_neon.h>\n"
        "static inline __attribute__((always_inline)) uint64_t "
        "neon_zero_mask(uint8x16_t v) {\n"
        "    uint8x16_t cmp = vceqq_u8(v, vdupq_n_u8(0));\n"
        "    return vget_lane_u64("
        "vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(cmp), 4)), 0);\n"
        "}\n\n"
        "static inline __attribute__((always_inline)) u8* "
        "scan_right_1(u8 *p) {\n"
        "    if (*p == 0) return p;\n"
        "    uintptr_t mis = (uintptr_t)p & 15;\n"
        "    if (mis != 0) {\n"
        "        uintptr_t step = 16 - mis;\n"
        "        for (uintptr_t i = 0; i < step; ++i) {\n"
        "            if (p[i] == 0) return p + i;\n"
        "        }\n"
        "        p += step;\n"
        "    }\n"
        "    for (;;) {\n"
        "        uint64_t mask = neon_zero_mask(vld1q_u8(p));\n"
        "        if (mask != 0) return p + (__builtin_ctzll(mask) >> 2);\n"
        "        p += 16;\n"
        "    }\n"
        "}\n\n"
        "static inline __attribute__((always_inline)) u8* "
        "scan_left_1(u8 *p) {\n"
        "    for (;;) {\n"
        "        if (*p == 0) return p;\n"
        "        if (((uintptr_t)p & 15) == 0) break;\n"
        "        --p;\n"
        "    }\n"
        "    for (;;) {\n"
        "        p -= 16;\n"
        "        uint64_t mask = neon_zero_mask(vld1q_u8(p));\n"
        "        if (mask != 0) return p + 15 - (__builtin_clzll(mask) >> 2);\n"
        "    }\n"
        "}\n"
        "#else\n"
        "static inline u8* scan_right_1(u8 *p) { while (*p) ++p; return p; }\n"
        "static inline u8* scan_left_1(u8 *p) { while (*p) --p; return p; }\n"
        "#endif\n\n";
  }

  for (const int s : unrolled_strides) {
    const std::int64_t a = std::llabs(static_cast<std::int64_t>(s));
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
                       s > 0 ? "p" : "n", a, body, step);
  }
  if (!unrolled_strides.empty()) {
    out += '\n';
  }
}

void emit_write_and_flush(std::string &out) {
  out +=
      "__attribute__((noinline)) static void bf_write_all(const u8 *buf, "
      "size_t len) {\n"
      "    size_t off = 0;\n"
      "    while (off < len) {\n"
      "        long n = write(STDOUT_FILENO, buf + off, len - off);\n"
      "        if (n > 0) {\n"
      "            off += (size_t)n;\n"
      "        } else if (n < 0 && errno == EINTR) {\n"
      "            continue;\n"
      "        } else {\n"
      "            break;\n"
      "        }\n"
      "    }\n"
      "}\n\n"
      "__attribute__((noinline)) static void bf_flush(u8 *buf, size_t *pos) {\n"
      "    size_t n = *pos;\n"
      "    *pos = 0;\n"
      "    if (n > 0) bf_write_all(buf, n);\n"
      "}\n\n"
      "static inline __attribute__((always_inline)) void bf_out_impl("
      "u8 c, u8 *buf, size_t *pos, int lb) {\n"
      "    buf[(*pos)++] = c;\n"
      "    if (__builtin_expect(*pos == 65536 || (c == 10 && lb), 0)) {\n"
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
      "u8 c, struct bf_state *S) {\n"
      "    bf_out_impl(c, S->out_buf, &S->out_pos, S->lb);\n"
      "}\n\n"
      "__attribute__((noinline)) static u8 bf_get_s(struct bf_state *S) {\n"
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

  // Главный модуль (unit 0): хранит состояние, таблицу bf_segs, bf_nsegs и
  // bf_run.
  {
    std::string m;
    emit_common_header(m, false, {}, unroll);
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

  // Модули-сегменты (unit 1..N): каждый включает только нужные ему NEON/scan
  // хелперы.
  for (const auto &g : groups) {
    bool group_neon = false;
    std::set<int> group_strides;
    for (const std::size_t k : g) {
      group_neon = group_neon || chunks[k].needs_neon;
      group_strides.insert(chunks[k].unrolled_strides.begin(),
                           chunks[k].unrolled_strides.end());
    }
    std::string u;
    emit_common_header(u, group_neon, group_strides, unroll);
    emit_write_and_flush(u);
    u += state_struct;
    u += part_helpers;
    std::string calls;
    for (const std::size_t k : g) {
      u += std::format("static __attribute__((noinline)) u8 *bf_seg_{}("
                       "u8 * __restrict p, struct bf_state *S) {{\n"
                       "{}"
                       "    return p;\n"
                       "}}\n\n",
                       k, chunks[k].body);
      calls += std::format("    p = bf_seg_{}(p, S);\n", k);
    }
    u += "u8 *bf_part(u8 * __restrict p, struct bf_state *S) {\n" + calls +
         "    return p;\n}\n";
    units.push_back(std::move(u));
  }

  return units;
}

} // namespace

export namespace bf {

[[nodiscard]] std::string
generate_c(const ProgramIr &prog, const Config &cfg,
           std::vector<std::string> *units = nullptr) {
  constexpr std::size_t kSeg{100'000};
  constexpr std::size_t kParallel{1'000'000};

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

  // If-conversion для коротких `if (cell) { straight-line body }`.
  const auto try_branchless = [&](const std::size_t open,
                                  const bool regs) -> std::size_t {
    if (cfg.branchless == 0) {
      return 0;
    }
    const auto end_idx = static_cast<std::size_t>(ir[open].arg);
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

    const auto ref = [&](const int off) -> std::string {
      return regs ? make_reg(off) : std::format("p[{}]", off);
    };

    line("{");
    ++depth;
    line(std::format("const int cnd = {} != 0;", ref(ir[open].off)));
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

  // Strided record-циклы `while (p[t]) { straight-line body; p += s; }`:
  // проверяем условие ДО загрузки остальных ячеек, чтобы не делать
  // спекулятивных чтений на 0-й и завершающей итерациях.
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
    reads.insert(cond_off);
    for (std::size_t k = open + 1; k < end_idx; ++k) {
      const Ir &b = ir[k];
      switch (b.op) {
      case Op::Add:
        reads.insert(b.off);
        writes.insert(b.off);
        break;
      case Op::Set:
        writes.insert(b.off);
        break;
      case Op::MulAdd:
      case Op::MulAddClear:
        reads.insert(b.off);
        reads.insert(b.off2);
        writes.insert(b.off2);
        if (b.op == Op::MulAddClear) {
          writes.insert(b.off);
        }
        break;
      case Op::MulCells:
        reads.insert(b.off);
        reads.insert(b.off2);
        reads.insert(b.off3);
        writes.insert(b.off2);
        break;
      default:
        return 0;
      }
    }

    std::set<int> all = reads;
    all.insert(writes.begin(), writes.end());
    if (all.size() > static_cast<std::size_t>(cfg.promote)) {
      return 0;
    }

    std::set<int> carried;
    for (const int o : writes) {
      const std::int64_t prev = static_cast<std::int64_t>(o) - s;
      if (prev >= std::numeric_limits<int>::min() &&
          prev <= std::numeric_limits<int>::max() &&
          reads.contains(static_cast<int>(prev))) {
        carried.insert(static_cast<int>(prev));
      }
    }

    line(std::format("if (p[{}]) {{", cond_off));
    ++depth;
    for (const int o : all) {
      line(std::format("u8 {} = 0;", make_reg(o)));
    }
    for (const int o : carried) {
      line(std::format("{} = p[{}];", make_reg(o), o));
    }
    line("for (;;) {");
    ++depth;
    if (!carried.contains(cond_off)) {
      line(std::format("{} = p[{}];", make_reg(cond_off), cond_off));
    }
    line(std::format("if (!{}) break;", make_reg(cond_off)));
    for (const int o : reads) {
      if (o != cond_off && !carried.contains(o)) {
        line(std::format("{} = p[{}];", make_reg(o), o));
      }
    }
    for (std::size_t k = open + 1; k < end_idx; ++k) {
      const Ir &b = ir[k];
      switch (b.op) {
      case Op::Add:
        line(std::format("{} += {}u;", make_reg(b.off), mod256(b.arg)));
        break;
      case Op::Set:
        line(std::format("{} = {}u;", make_reg(b.off), mod256(b.arg)));
        break;
      case Op::MulCells:
        line(std::format("{} += (u8)({}u * {} * {});", make_reg(b.off2),
                         mod256(b.arg), make_reg(b.off), make_reg(b.off3)));
        break;
      default: {
        const int factor = mod256(b.arg);
        if (factor == 1) {
          line(std::format("{} += {};", make_reg(b.off2), make_reg(b.off)));
        } else if (factor == 255) {
          line(std::format("{} -= {};", make_reg(b.off2), make_reg(b.off)));
        } else {
          line(std::format("{} += (u8)({}u * {});", make_reg(b.off2), factor,
                           make_reg(b.off)));
        }
        if (b.op == Op::MulAddClear) {
          line(std::format("{} = 0;", make_reg(b.off)));
        }
        break;
      }
      }
    }
    for (const int o : writes) {
      line(std::format("p[{}] = {};", o, make_reg(o)));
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
    case Op::EndIf:
      --depth;
      line("}");
      break;
    case Op::JumpIfZero: {
      if (const std::size_t e = try_strided(i); e != 0) {
        i = e;
        break;
      }
      std::set<int> read_cells;
      std::set<int> written_cells;
      read_cells.insert(in.off);

      bool can_promote = true;
      const auto close_idx = static_cast<std::size_t>(in.arg);

      for (std::size_t k = i + 1; k <= close_idx; ++k) {
        const Ir &body = ir[k];
        switch (body.op) {
        case Op::Add:
          read_cells.insert(body.off);
          written_cells.insert(body.off);
          break;
        case Op::Set:
          written_cells.insert(body.off);
          break;
        case Op::MulAdd:
        case Op::MulAddClear:
          read_cells.insert(body.off);
          read_cells.insert(body.off2);
          written_cells.insert(body.off2);
          if (body.op == Op::MulAddClear) {
            written_cells.insert(body.off);
          }
          break;
        case Op::MulCells:
          read_cells.insert(body.off);
          read_cells.insert(body.off2);
          read_cells.insert(body.off3);
          written_cells.insert(body.off2);
          break;
        case Op::JumpIfZero:
        case Op::JumpIfNotZero:
        case Op::IfNonZero:
        case Op::EndIf:
        case Op::Out:
          read_cells.insert(body.off);
          break;
        default:
          can_promote = false;
          break;
        }
        if (!can_promote) {
          break;
        }
      }

      std::set<int> all_cells = read_cells;
      all_cells.insert(written_cells.begin(), written_cells.end());

      if (can_promote &&
          all_cells.size() <= static_cast<std::size_t>(cfg.promote)) {
        line("{");
        ++depth;
        line(std::format("u8 {} = p[{}];", make_reg(in.off), in.off));
        line(std::format("if ({}) {{", make_reg(in.off)));
        ++depth;
        for (const int off : all_cells) {
          if (off != in.off) {
            line(std::format("u8 {} = p[{}];", make_reg(off), off));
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
          case Op::MulCells:
            line(std::format("{} += (u8)({}u * {} * {});", make_reg(body.off2),
                             mod256(body.arg), make_reg(body.off),
                             make_reg(body.off3)));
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
    case Op::MulCells:
      line(std::format("p[{}] += (u8)({}u * p[{}] * p[{}]);", in.off2,
                       mod256(in.arg), in.off, in.off3));
      break;
    case Op::Scan: {
      const std::int64_t a = std::llabs(static_cast<std::int64_t>(in.arg));
      if (cfg.scan == 3 && a >= 2) {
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
    case Op::Halt:
      break;
    }

    // На границе операторов верхнего уровня разрезаем огромные программы на
    // чанки.
    if (depth == 1 && cur().body.size() >= kSeg) {
      chunks.emplace_back();
    }
  }

  if (chunks.size() > 1 && chunks.back().body.empty()) {
    chunks.pop_back();
  }

  std::size_t total_body_size = 0;
  bool any_neon = false;
  std::set<int> all_strides;
  for (const auto &c : chunks) {
    total_body_size += c.body.size();
    any_neon = any_neon || c.needs_neon;
    all_strides.insert(c.unrolled_strides.begin(), c.unrolled_strides.end());
  }

  if (units != nullptr && total_body_size > kParallel && chunks.size() >= 2) {
    *units = make_parallel_units(chunks, prog.pre_output, cfg.unroll);
    return {};
  }

  std::string out;
  out.reserve(total_body_size + prog.pre_output.size() * 4 + 4096);
  emit_common_header(out, any_neon, all_strides, cfg.unroll);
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
