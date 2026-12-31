export module bf.ir;

import std;
import bf.config;

export namespace bf {

// Порядок значений должен совпадать с таблицей меток в runtime.cppm (direct
// threading).
enum class Op : std::uint8_t {
  Add,        // p[off] += arg
  Set,        // p[off] = arg
  Move,       // p += arg
  Probe,      // (void)*(volatile u8 *)p (защита от перепрыгивания guard-зоны)
  Out,        // out(p[off])
  In,         // p[off] = in()
  JumpIfZero, // while (p[off]) {   (arg = индекс JumpIfNotZero/MoveJnz)
  JumpIfNotZero, // }                  (arg = индекс JumpIfZero)
  IfNonZero,     // if (p[off]) {      (arg = индекс Else или EndIf)
  IfZero,        // if (!p[off]) {     (arg = индекс Else или EndIf)
  Else,          // } else {           (arg = индекс EndIf)
  EndIf,         // }                  (arg = индекс IfNonZero/IfZero)
  MulAdd,        // p[off2] += arg * p[off]
  MulAddClear,   // p[off2] += arg * p[off]; p[off] = 0
  MulCells,      // p[off2] += arg * p[off] * p[off3]
  DivMod,        // целочисленное деление/остаток (см. eval_divmod_u8)
  Scan,          // while (*p) p += arg
  ClearScan,     // while (*p) { *p = 0; p += arg; }
  MoveJnz,       // p += off2; } (условие p[off], arg = индекс JumpIfZero)
  Halt
};

inline constexpr std::uint8_t kEndIfPostZero{1U << 0};

inline constexpr std::uint8_t kDivModHasR{1U << 0};
inline constexpr std::uint8_t kDivModHasQ{1U << 1};
inline constexpr std::uint8_t kDivModConst{1U << 2};

struct Ir {
  Op op{Op::Halt};
  std::uint8_t flags{0};
  int arg{};
  int off{};
  int off2{};
  int off3{};
  int off4{};
};

struct ProgramIr {
  std::vector<Ir> code;
  std::string pre_output;
};

struct DivModResult {
  std::uint8_t n;
  std::uint8_t c;
  std::uint8_t r;
  std::uint8_t q;
};

[[nodiscard]] constexpr int mod256(const int x) noexcept { return x & 0xFF; }

[[nodiscard]] constexpr bool is_branch_op(const Op op) noexcept {
  return op == Op::JumpIfZero || op == Op::JumpIfNotZero ||
         op == Op::IfNonZero || op == Op::IfZero || op == Op::Else ||
         op == Op::EndIf || op == Op::MoveJnz;
}

[[nodiscard]] constexpr bool divmod_has_r(const std::uint8_t flags) noexcept {
  return (flags & kDivModHasR) != 0;
}

[[nodiscard]] constexpr bool divmod_has_q(const std::uint8_t flags) noexcept {
  return (flags & kDivModHasQ) != 0;
}

[[nodiscard]] constexpr bool
divmod_is_const(const std::uint8_t flags) noexcept {
  return (flags & kDivModConst) != 0;
}

[[nodiscard]] constexpr int divmod_const_k(const int arg) noexcept {
  return arg & 0xFF;
}

[[nodiscard]] constexpr int divmod_q_step(const int arg) noexcept {
  return (arg >> 8) & 0xFF;
}

[[nodiscard]] constexpr std::size_t
find_endif(const std::vector<Ir> &code, const std::size_t open_idx) noexcept {
  const auto target = static_cast<std::size_t>(code[open_idx].arg);
  if (code[target].op == Op::Else) {
    return static_cast<std::size_t>(code[target].arg);
  }
  return target;
}

[[nodiscard]] constexpr DivModResult
eval_divmod_u8(const std::uint8_t n, const std::uint8_t c, const std::uint8_t r,
               const std::uint8_t q, const std::uint8_t flags,
               const int arg) noexcept {
  if (n == 0) {
    return {n, c, r, q};
  }
  const bool has_r = divmod_has_r(flags);
  const bool has_q = divmod_has_q(flags);
  const bool is_const = divmod_is_const(flags);
  const unsigned k_const = static_cast<unsigned>(divmod_const_k(arg));
  const unsigned q_step = static_cast<unsigned>(divmod_q_step(arg));

  const unsigned un = n;
  const unsigned uc = c;
  const unsigned ur = r;
  const unsigned uq = q;
  const unsigned c_eff = (uc == 0U) ? 256U : uc;

  if (un < c_eff) {
    return {
        0U,
        static_cast<std::uint8_t>((uc - un) & 0xFFU),
        has_r ? static_cast<std::uint8_t>((ur + un) & 0xFFU) : r,
        q,
    };
  }

  const unsigned m = un - uc;
  const unsigned d = is_const ? k_const : ((ur + uc) & 0xFFU);
  if (d == 0U) {
    return {
        0U,
        static_cast<std::uint8_t>((0U - m) & 0xFFU),
        has_r ? static_cast<std::uint8_t>(m & 0xFFU) : r,
        has_q ? static_cast<std::uint8_t>((uq + q_step) & 0xFFU) : q,
    };
  }

  const unsigned triggers = 1U + (m / d);
  const unsigned rem = m % d;
  return {
      0U,
      static_cast<std::uint8_t>((d - rem) & 0xFFU),
      has_r ? static_cast<std::uint8_t>(rem & 0xFFU) : r,
      has_q ? static_cast<std::uint8_t>((uq + triggers * q_step) & 0xFFU) : q,
  };
}

} // namespace bf

namespace {

using namespace bf;

constexpr int MAX_PENDING_OFFSET{1 << 20}; // 1 MiB макс. накопленное смещение
constexpr std::size_t kNoIdx{std::numeric_limits<std::size_t>::max()};

struct Loop {
  std::size_t open{};
  int base{};
};

struct CellEffect {
  bool is_set{false};
  int val{0};
};

struct Affine {
  std::map<int, int> coef;
  int c{0};
};

[[nodiscard]] int to_i32(const std::size_t v) {
  if (v > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error{"Program IR exceeds maximum supported size"};
  }
  return static_cast<int>(v);
}

[[nodiscard]] constexpr int inverse256(const int a) noexcept {
  const auto ua = static_cast<unsigned>(a);
  unsigned x = ua;
  x *= 2U - ua * x;
  x *= 2U - ua * x;
  x *= 2U - ua * x;
  return static_cast<int>(x & 0xFFU);
}

void shift_branch_targets(std::vector<Ir> &code, const std::size_t from,
                          const int delta) {
  if (delta == 0) {
    return;
  }
  for (std::size_t k = from; k < code.size(); ++k) {
    if (is_branch_op(code[k].op)) {
      const std::int64_t next = static_cast<std::int64_t>(code[k].arg) + delta;
      if (next < 0 || next > std::numeric_limits<int>::max()) {
        throw std::runtime_error{"IR branch target overflow"};
      }
      code[k].arg = static_cast<int>(next);
    }
  }
}

void relink_branches(std::vector<Ir> &code) {
  struct Frame {
    std::size_t open{};
    std::size_t else_idx{kNoIdx};
  };
  std::vector<Frame> st;
  st.reserve(32);

  for (std::size_t i = 0; i < code.size(); ++i) {
    switch (code[i].op) {
    case Op::JumpIfZero:
    case Op::IfNonZero:
    case Op::IfZero:
      st.push_back({.open = i, .else_idx = kNoIdx});
      break;
    case Op::Else:
      if (st.empty()) {
        throw std::runtime_error{"Internal IR error: stray Else"};
      }
      st.back().else_idx = i;
      code[st.back().open].arg = to_i32(i);
      break;
    case Op::EndIf: {
      if (st.empty()) {
        throw std::runtime_error{"Internal IR error: stray EndIf"};
      }
      const Frame fr = st.back();
      st.pop_back();
      if (fr.else_idx != kNoIdx) {
        code[fr.else_idx].arg = to_i32(i);
      } else {
        code[fr.open].arg = to_i32(i);
      }
      code[i].arg = to_i32(fr.open);
      break;
    }
    case Op::JumpIfNotZero:
    case Op::MoveJnz: {
      if (st.empty()) {
        throw std::runtime_error{"Internal IR error: stray JumpIfNotZero"};
      }
      const Frame fr = st.back();
      st.pop_back();
      code[fr.open].arg = to_i32(i);
      code[i].arg = to_i32(fr.open);
      break;
    }
    default:
      break;
    }
  }
  if (!st.empty()) {
    throw std::runtime_error{"Internal IR error: unclosed block"};
  }
}

[[nodiscard]] bool ins_moves_p(const Op op) noexcept {
  return op == Op::Move || op == Op::Scan || op == Op::ClearScan ||
         op == Op::MoveJnz;
}

[[nodiscard]] bool ins_reads_cell(const Ir &ins, const int target) noexcept {
  switch (ins.op) {
  case Op::Add:
  case Op::Out:
  case Op::JumpIfZero:
  case Op::JumpIfNotZero:
  case Op::IfNonZero:
  case Op::IfZero:
  case Op::MoveJnz:
    return ins.off == target;
  case Op::MulAdd:
  case Op::MulAddClear:
    return ins.off == target || ins.off2 == target;
  case Op::MulCells:
    return ins.off == target || ins.off2 == target || ins.off3 == target;
  case Op::DivMod:
    return ins.off == target || ins.off2 == target ||
           (divmod_has_r(ins.flags) && ins.off3 == target) ||
           (divmod_has_q(ins.flags) && ins.off4 == target);
  default:
    return false;
  }
}

[[nodiscard]] bool ins_writes_cell(const Ir &ins, const int target) noexcept {
  switch (ins.op) {
  case Op::Add:
  case Op::Set:
  case Op::In:
    return ins.off == target;
  case Op::MulAdd:
  case Op::MulCells:
    return ins.off2 == target;
  case Op::MulAddClear:
    return ins.off == target || ins.off2 == target;
  case Op::DivMod:
    return ins.off == target || ins.off2 == target ||
           (divmod_has_r(ins.flags) && ins.off3 == target) ||
           (divmod_has_q(ins.flags) && ins.off4 == target);
  default:
    return false;
  }
}

[[nodiscard]] bool ins_touches_cell(const Ir &ins, const int target) noexcept {
  return ins_reads_cell(ins, target) || ins_writes_cell(ins, target);
}

void collect_written(const std::vector<Ir> &code, const std::size_t from,
                     const std::size_t to, std::vector<int> &written,
                     bool &moves_p) {
  for (std::size_t i = from; i <= to; ++i) {
    const Ir &ins = code[i];
    if (ins_moves_p(ins.op)) {
      moves_p = true;
      return;
    }
    switch (ins.op) {
    case Op::Add:
    case Op::Set:
    case Op::In:
      written.push_back(ins.off);
      break;
    case Op::MulAdd:
    case Op::MulCells:
      written.push_back(ins.off2);
      break;
    case Op::MulAddClear:
      written.push_back(ins.off);
      written.push_back(ins.off2);
      break;
    case Op::DivMod:
      written.push_back(ins.off);
      written.push_back(ins.off2);
      if (divmod_has_r(ins.flags)) {
        written.push_back(ins.off3);
      }
      if (divmod_has_q(ins.flags)) {
        written.push_back(ins.off4);
      }
      break;
    default:
      break;
    }
  }
}

// Материализует Move(base) прямо перед loop.open и сдвигает все смещения
// внутри [loop.open .. code.size()) на -base.
// Предусловие: внутри [loop.open .. code.size()) ещё нет
// Move/Scan/ClearScan/MoveJnz.
void rebase_loop_to_zero(std::vector<Ir> &code, Loop &loop) {
  if (loop.base == 0) {
    return;
  }
  const int b = loop.base;
  for (std::size_t k = loop.open; k < code.size(); ++k) {
    auto &[op, flags, arg, off, off2, off3, off4] = code[k];
    if (op == Op::DivMod) {
      off -= b;
      off2 -= b;
      if (divmod_has_r(flags)) {
        off3 -= b;
      }
      if (divmod_has_q(flags)) {
        off4 -= b;
      }
    } else if (op == Op::MulCells) {
      off -= b;
      off2 -= b;
      off3 -= b;
    } else if (op == Op::MulAdd || op == Op::MulAddClear) {
      off -= b;
      off2 -= b;
    } else if (op != Op::Move && op != Op::Scan && op != Op::ClearScan &&
               op != Op::Probe && op != Op::Else && op != Op::Halt) {
      off -= b;
    }
  }

  int index_delta = 0;
  if (loop.open > 0 && code[loop.open - 1].op == Op::Move) {
    const std::int64_t combined =
        static_cast<std::int64_t>(code[loop.open - 1].arg) + b;
    if (combined == 0) {
      code.erase(code.begin() + static_cast<std::ptrdiff_t>(loop.open - 1));
      --loop.open;
      index_delta = -1;
    } else if (combined > -MAX_STEP_CHUNK && combined < MAX_STEP_CHUNK) {
      code[loop.open - 1].arg = static_cast<int>(combined);
      index_delta = 0;
    } else {
      const auto pos = code.begin() + static_cast<std::ptrdiff_t>(loop.open);
      const std::array<Ir, 2> seq{Ir{.op = Op::Probe},
                                  Ir{.op = Op::Move, .arg = b}};
      code.insert(pos, seq.begin(), seq.end());
      loop.open += 2;
      index_delta = 2;
    }
  } else {
    code.insert(code.begin() + static_cast<std::ptrdiff_t>(loop.open),
                Ir{.op = Op::Move, .arg = b});
    ++loop.open;
    index_delta = 1;
  }

  shift_branch_targets(code, loop.open, index_delta);
  loop.base = 0;
}

void affine_add_scaled(Affine &dst, const Affine &src, const int k) {
  for (const auto &[cell, a] : src.coef) {
    const int v = mod256(dst.coef[cell] + k * a);
    if (v == 0) {
      dst.coef.erase(cell);
    } else {
      dst.coef[cell] = v;
    }
  }
  dst.c = mod256(dst.c + k * src.c);
}

// Замкнутая форма для счётных циклов с линейным телом
// Add/Set/MulAdd/MulAddClear (и константными MulCells).
// При отсутствии Set/known цикл сворачивается без дублирования первой итерации.
[[nodiscard]] bool try_optimize_affine(std::vector<Ir> &code,
                                       const std::size_t open, const int base) {
  if (code.size() - open > 128) {
    return false;
  }

  std::map<int, Affine> f;
  const auto get = [&f](const int cell) -> Affine & {
    auto [it, inserted] = f.try_emplace(cell);
    if (inserted) {
      it->second.coef[cell] = 1;
    }
    return it->second;
  };

  for (std::size_t i = open + 1; i < code.size(); ++i) {
    const Ir &ins = code[i];
    switch (ins.op) {
    case Op::Add: {
      Affine &e = get(ins.off);
      e.c = mod256(e.c + ins.arg);
      break;
    }
    case Op::Set:
      f[ins.off] = Affine{.coef = {}, .c = mod256(ins.arg)};
      break;
    case Op::MulAdd:
    case Op::MulAddClear: {
      if (ins.off == ins.off2) {
        return false;
      }
      const Affine &src = get(ins.off);
      Affine &dst = get(ins.off2);
      affine_add_scaled(dst, src, ins.arg);
      if (ins.op == Op::MulAddClear) {
        f[ins.off] = Affine{.coef = {}, .c = 0};
      }
      break;
    }
    case Op::MulCells: {
      if (ins.off2 == ins.off || ins.off2 == ins.off3) {
        return false;
      }
      const Affine &a = get(ins.off);
      const Affine &b = get(ins.off3);
      if (a.coef.empty()) {
        Affine &dst = get(ins.off2);
        affine_add_scaled(dst, b, mod256(ins.arg * a.c));
      } else if (b.coef.empty()) {
        Affine &dst = get(ins.off2);
        affine_add_scaled(dst, a, mod256(ins.arg * b.c));
      } else {
        return false;
      }
      break;
    }
    default:
      return false;
    }
  }

  if (!f.contains(base)) {
    return false;
  }

  std::map<int, int> known;
  for (const auto &[cell, e] : f) {
    if (e.coef.empty()) {
      known[cell] = e.c;
    }
  }
  if (known.contains(base)) {
    return false;
  }

  std::map<int, Affine> g;
  for (const auto &[cell, e] : f) {
    if (known.contains(cell)) {
      continue;
    }
    Affine ne;
    ne.c = e.c;
    for (const auto &[z, a] : e.coef) {
      if (const auto kz = known.find(z); kz != known.end()) {
        ne.c = mod256(ne.c + a * kz->second);
      } else {
        ne.coef[z] = a;
      }
    }
    g[cell] = std::move(ne);
  }

  const Affine &gb = g.at(base);
  if (gb.coef.size() != 1 || gb.coef.begin()->first != base ||
      gb.coef.begin()->second != 1 || (gb.c & 1) == 0) {
    return false;
  }
  const int d = gb.c;

  std::set<int> acc;
  for (const auto &[cell, e] : g) {
    if (cell == base) {
      continue;
    }
    const auto self = e.coef.find(cell);
    if (self == e.coef.end() || self->second != 1) {
      return false;
    }
    if (e.coef.size() == 1 && e.c == 0) {
      continue;
    }
    acc.insert(cell);
  }
  for (const int y : acc) {
    for (const auto &[z, a] : g.at(y).coef) {
      (void)a;
      if (z == y) {
        continue;
      }
      if (z == base || acc.contains(z)) {
        return false;
      }
    }
  }

  const int nf = mod256(-inverse256(d));
  std::vector<Ir> tail;
  for (const int y : acc) {
    const Affine &e = g.at(y);
    if (const int k = mod256(nf * e.c); k != 0) {
      tail.push_back({.op = Op::MulAdd, .arg = k, .off = base, .off2 = y});
    }
    for (const auto &[z, a] : e.coef) {
      if (z == y) {
        continue;
      }
      if (const int k = mod256(nf * a); k != 0) {
        tail.push_back(
            {.op = Op::MulCells, .arg = k, .off = base, .off2 = y, .off3 = z});
      }
    }
  }
  if (!tail.empty() && tail.back().op == Op::MulAdd &&
      tail.back().off == base && tail.back().off2 != base) {
    tail.back().op = Op::MulAddClear;
  } else {
    tail.push_back({.op = Op::Set, .arg = 0, .off = base});
  }

  if (known.empty()) {
    // Нет Set/MulAddClear в теле: первая итерация идентична остальным,
    // замкнутая форма точна без дублирования тела.
    if (tail.size() <= 4) {
      code.erase(code.begin() + static_cast<std::ptrdiff_t>(open), code.end());
      code.insert(code.end(), tail.begin(), tail.end());
    } else {
      code.erase(code.begin() + static_cast<std::ptrdiff_t>(open + 1),
                 code.end());
      code[open].op = Op::IfNonZero;
      code.insert(code.end(), tail.begin(), tail.end());
      code.push_back({.op = Op::EndIf,
                      .flags = kEndIfPostZero,
                      .arg = to_i32(open),
                      .off = base});
      code[open].arg = to_i32(code.size() - 1);
    }
    return true;
  }

  code[open].op = Op::IfNonZero;
  code.insert(code.end(), tail.begin(), tail.end());
  code.push_back({.op = Op::EndIf,
                  .flags = kEndIfPostZero,
                  .arg = to_i32(open),
                  .off = base});
  code[open].arg = to_i32(code.size() - 1);
  return true;
}

[[nodiscard]] bool try_optimize_balanced(std::vector<Ir> &code,
                                         const std::size_t open,
                                         const int base) {
  std::map<int, CellEffect> effects;
  bool pure_linear = true;

  for (std::size_t i = open + 1; i < code.size(); ++i) {
    if (const Ir &ins = code[i]; ins.op == Op::Add) {
      auto &[is_set, val] = effects[ins.off];
      val = mod256(val + ins.arg);
    } else if (ins.op == Op::Set) {
      auto &[is_set, val] = effects[ins.off];
      is_set = true;
      val = mod256(ins.arg);
    } else {
      pure_linear = false;
      break;
    }
  }

  if (pure_linear) {
    const auto it = effects.find(base);
    if (it == effects.end()) {
      return false;
    }

    if (effects.size() == 1) {
      if ((it->second.is_set && it->second.val == 0) ||
          (!it->second.is_set && (it->second.val & 1) != 0)) {
        code.erase(code.begin() + static_cast<std::ptrdiff_t>(open),
                   code.end());
        code.push_back({.op = Op::Set, .arg = 0, .off = base});
        return true;
      }
    }

    if (it->second.is_set && it->second.val == 0) {
      code[open].op = Op::IfNonZero;
      code.push_back({.op = Op::EndIf,
                      .flags = kEndIfPostZero,
                      .arg = to_i32(open),
                      .off = base});
      code[open].arg = to_i32(code.size() - 1);
      return true;
    }

    if (!it->second.is_set && (it->second.val & 1) != 0) {
      bool can_mul = true;
      for (const auto &[k, eff] : effects) {
        if (k != base && eff.is_set) {
          can_mul = false;
          break;
        }
      }
      if (can_mul) {
        const int inv = inverse256(it->second.val);
        code.erase(code.begin() + static_cast<std::ptrdiff_t>(open),
                   code.end());
        for (const auto &[k, eff] : effects) {
          if (k == base) {
            continue;
          }
          const int factor = mod256(-eff.val * inv);
          if (factor == 0) {
            continue;
          }
          code.push_back(
              {.op = Op::MulAdd, .arg = factor, .off = base, .off2 = k});
        }
        if (code.size() > open) {
          code.back().op = Op::MulAddClear;
        } else {
          code.push_back({.op = Op::Set, .arg = 0, .off = base});
        }
        return true;
      }
    }
  }

  // Проверяем, обнуляет ли сбалансированный цикл ячейку `base` безусловно на
  // верхнем уровне тела (тогда цикл выполнится не более одного раза ->
  // IfNonZero).
  bool base_zeroed = false;
  int inner_depth = 0;
  for (std::size_t i = open + 1; i < code.size(); ++i) {
    const Ir &ins = code[i];
    if (ins_moves_p(ins.op)) {
      base_zeroed = false;
      break;
    }
    if (ins.op == Op::Out || ins.op == Op::Probe || ins.op == Op::Else) {
      continue;
    }
    if (ins.op == Op::JumpIfZero || ins.op == Op::IfNonZero ||
        ins.op == Op::IfZero) {
      ++inner_depth;
      continue;
    }
    if (ins.op == Op::JumpIfNotZero || ins.op == Op::EndIf) {
      --inner_depth;
      if (inner_depth == 0 && ins.off == base &&
          (ins.op == Op::JumpIfNotZero || (ins.flags & kEndIfPostZero) != 0)) {
        base_zeroed = true;
      }
      continue;
    }
    const bool touches_base = ins_writes_cell(ins, base);

    if (inner_depth == 0) {
      if ((ins.op == Op::Set && ins.off == base && mod256(ins.arg) == 0) ||
          (ins.op == Op::MulAddClear && ins.off == base && ins.off2 != base) ||
          (ins.op == Op::DivMod && ins.off == base)) {
        base_zeroed = true;
      } else if (touches_base) {
        base_zeroed = false;
      }
    } else if (touches_base) {
      base_zeroed = false;
    }
  }

  if (base_zeroed && inner_depth == 0) {
    code[open].op = Op::IfNonZero;
    code.push_back({.op = Op::EndIf,
                    .flags = kEndIfPostZero,
                    .arg = to_i32(open),
                    .off = base});
    code[open].arg = to_i32(code.size() - 1);
    return true;
  }

  return try_optimize_affine(code, open, base);
}

[[nodiscard]] int get_known_value(const std::vector<Ir> &code, const int off,
                                  const bool at_top_level,
                                  const bool has_moved) noexcept {
  for (std::size_t i = code.size(); i-- > 0;) {
    const Ir &ins = code[i];
    switch (ins.op) {
    case Op::Set:
      if (ins.off == off) {
        return mod256(ins.arg);
      }
      break;
    case Op::MulAddClear:
      if (ins.off == off && ins.off2 != off) {
        return 0;
      }
      if (ins.off2 == off) {
        return -1;
      }
      break;
    case Op::JumpIfNotZero:
    case Op::MoveJnz:
      if (ins.off == off) {
        return 0;
      }
      return -1;
    case Op::EndIf:
      if ((ins.flags & kEndIfPostZero) != 0 && ins.off == off) {
        return 0;
      }
      return -1;
    case Op::Scan:
    case Op::ClearScan:
      if (off == 0) {
        return 0;
      }
      return -1;
    case Op::Add:
      if (ins.off == off) {
        return -1;
      }
      break;
    case Op::MulAdd:
    case Op::MulCells:
      if (ins.off2 == off) {
        return -1;
      }
      break;
    case Op::DivMod:
      if (ins.off == off) {
        return 0;
      }
      if (ins_writes_cell(ins, off)) {
        return -1;
      }
      break;
    case Op::Out:
    case Op::Probe:
      break;
    case Op::JumpIfZero:
    case Op::IfNonZero:
    case Op::IfZero:
    case Op::Else:
    case Op::Move:
    case Op::In:
    case Op::Halt:
      return -1;
    }
  }
  return (at_top_level && !has_moved) ? 0 : -1;
}

// Проход 1: пропагация констант и известных нулей.
[[nodiscard]] bool propagate_constants(std::vector<Ir> &code,
                                       const bool at_program_start) {
  std::unordered_map<int, int> known;
  bool all_others_zero = at_program_start;

  const auto lookup = [&](const int off) -> int {
    if (const auto it = known.find(off); it != known.end()) {
      return it->second;
    }
    return all_others_zero ? 0 : -1;
  };
  const auto set_known = [&](const int off, const int val) {
    known[off] = mod256(val);
  };
  const auto invalidate = [&](const int off) {
    if (all_others_zero) {
      known[off] = -1;
    } else {
      known.erase(off);
    }
  };
  const auto invalidate_all = [&] {
    all_others_zero = false;
    known.clear();
  };

  enum class IfKeep : std::uint8_t { Both, OnlyThen, OnlyElse };
  struct IfFrame {
    IfKeep keep{IfKeep::Both};
    Op orig_op{Op::IfNonZero};
    int cond_off{0};
    bool has_snapshot{false};
    bool saved_all_zero{false};
    std::unordered_map<int, int> saved_known{};
    std::vector<int> written{};
    bool moves_p{false};
  };

  std::vector<IfFrame> if_stack;
  struct LoopFrame {
    bool has_snapshot{false};
    bool saved_all_zero{false};
    std::unordered_map<int, int> saved_known{};
    bool moves_p{false};
  };
  std::vector<LoopFrame> loop_stack;

  std::vector<Ir> out;
  out.reserve(code.size());
  bool changed = false;

  for (std::size_t i = 0; i < code.size(); ++i) {
    const Ir &ins = code[i];
    switch (ins.op) {
    case Op::Add: {
      const int d = mod256(ins.arg);
      if (d == 0) {
        changed = true;
        break;
      }
      if (const int kv = lookup(ins.off); kv >= 0) {
        const int nv = mod256(kv + d);
        out.push_back({.op = Op::Set, .arg = nv, .off = ins.off});
        set_known(ins.off, nv);
        changed = true;
      } else if (!out.empty() && out.back().op == Op::Add &&
                 out.back().off == ins.off) {
        const int nv = mod256(out.back().arg + d);
        if (nv == 0) {
          out.pop_back();
        } else {
          out.back().arg = nv;
        }
        changed = true;
      } else {
        out.push_back(ins);
        invalidate(ins.off);
      }
      break;
    }
    case Op::Set: {
      const int v = mod256(ins.arg);
      if (lookup(ins.off) == v) {
        changed = true;
        break;
      }
      out.push_back({.op = Op::Set, .arg = v, .off = ins.off});
      set_known(ins.off, v);
      break;
    }
    case Op::MulAdd:
    case Op::MulAddClear: {
      const int factor = mod256(ins.arg);
      const int sv = lookup(ins.off);
      if (sv == 0) {
        changed = true;
        break;
      }
      if (sv > 0) {
        const int prod = mod256(sv * factor);
        if (prod != 0) {
          if (const int dv = lookup(ins.off2); dv >= 0) {
            const int nv = mod256(dv + prod);
            out.push_back({.op = Op::Set, .arg = nv, .off = ins.off2});
            set_known(ins.off2, nv);
          } else {
            out.push_back({.op = Op::Add, .arg = prod, .off = ins.off2});
            invalidate(ins.off2);
          }
        }
        if (ins.op == Op::MulAddClear) {
          out.push_back({.op = Op::Set, .arg = 0, .off = ins.off});
          set_known(ins.off, 0);
        }
        changed = true;
        break;
      }
      if (factor == 0) {
        if (ins.op == Op::MulAddClear) {
          out.push_back({.op = Op::Set, .arg = 0, .off = ins.off});
          set_known(ins.off, 0);
        }
        changed = true;
        break;
      }
      out.push_back(ins);
      invalidate(ins.off2);
      if (ins.op == Op::MulAddClear && ins.off != ins.off2) {
        set_known(ins.off, 0);
      }
      break;
    }
    case Op::MulCells: {
      const int factor = mod256(ins.arg);
      const int av = lookup(ins.off);
      const int bv = lookup(ins.off3);
      if (factor == 0 || av == 0 || bv == 0) {
        changed = true;
        break;
      }
      if (av > 0 && bv > 0) {
        const int prod = mod256(factor * av * bv);
        if (prod != 0) {
          if (const int dv = lookup(ins.off2); dv >= 0) {
            const int nv = mod256(dv + prod);
            out.push_back({.op = Op::Set, .arg = nv, .off = ins.off2});
            set_known(ins.off2, nv);
          } else {
            out.push_back({.op = Op::Add, .arg = prod, .off = ins.off2});
            invalidate(ins.off2);
          }
        }
        changed = true;
        break;
      }
      if (av > 0) {
        const int nf = mod256(factor * av);
        if (nf != 0) {
          out.push_back(
              {.op = Op::MulAdd, .arg = nf, .off = ins.off3, .off2 = ins.off2});
          invalidate(ins.off2);
        }
        changed = true;
        break;
      }
      if (bv > 0) {
        const int nf = mod256(factor * bv);
        if (nf != 0) {
          out.push_back(
              {.op = Op::MulAdd, .arg = nf, .off = ins.off, .off2 = ins.off2});
          invalidate(ins.off2);
        }
        changed = true;
        break;
      }
      out.push_back(ins);
      invalidate(ins.off2);
      break;
    }
    case Op::DivMod: {
      if (lookup(ins.off) == 0) {
        changed = true;
        break;
      }
      out.push_back(ins);
      set_known(ins.off, 0);
      invalidate(ins.off2);
      if (divmod_has_r(ins.flags)) {
        invalidate(ins.off3);
      }
      if (divmod_has_q(ins.flags)) {
        invalidate(ins.off4);
      }
      break;
    }
    case Op::Scan:
    case Op::ClearScan: {
      if (lookup(0) == 0) {
        changed = true;
        break;
      }
      out.push_back(ins);
      invalidate_all();
      set_known(0, 0);
      break;
    }
    case Op::Move:
      out.push_back(ins);
      invalidate_all();
      break;
    case Op::In:
      out.push_back(ins);
      invalidate(ins.off);
      break;
    case Op::Out:
    case Op::Probe:
    case Op::Halt:
      out.push_back(ins);
      break;
    case Op::JumpIfZero: {
      const auto end_idx = static_cast<std::size_t>(ins.arg);
      if (lookup(ins.off) == 0) {
        i = end_idx;
        changed = true;
        break;
      }
      std::vector<int> written;
      bool moves = false;
      collect_written(code, i + 1, end_idx, written, moves);
      if (moves) {
        invalidate_all();
      } else {
        for (const int cell : written) {
          invalidate(cell);
        }
      }
      LoopFrame lf;
      lf.moves_p = moves;
      if (!moves && known.size() <= 256) {
        lf.has_snapshot = true;
        lf.saved_all_zero = all_others_zero;
        lf.saved_known = known;
      }
      loop_stack.push_back(std::move(lf));
      out.push_back(ins);
      break;
    }
    case Op::JumpIfNotZero: {
      const LoopFrame lf = std::move(loop_stack.back());
      loop_stack.pop_back();
      out.push_back(ins);
      if (lf.moves_p || !lf.has_snapshot) {
        invalidate_all();
      } else {
        all_others_zero = lf.saved_all_zero;
        known = lf.saved_known;
      }
      set_known(ins.off, 0);
      break;
    }
    case Op::MoveJnz: {
      loop_stack.pop_back();
      out.push_back(ins);
      invalidate_all();
      set_known(ins.off, 0);
      break;
    }

    case Op::IfNonZero:
    case Op::IfZero: {
      const auto mid = static_cast<std::size_t>(ins.arg);
      const bool has_else = code[mid].op == Op::Else;
      const std::size_t end_idx =
          has_else ? static_cast<std::size_t>(code[mid].arg) : mid;
      const int kv = lookup(ins.off);
      if (kv >= 0) {
        const bool take_then =
            (ins.op == Op::IfNonZero) ? (kv != 0) : (kv == 0);
        changed = true;
        if (take_then) {
          if_stack.push_back({.keep = IfKeep::OnlyThen,
                              .orig_op = ins.op,
                              .cond_off = ins.off});
        } else if (has_else) {
          if_stack.push_back({.keep = IfKeep::OnlyElse,
                              .orig_op = ins.op,
                              .cond_off = ins.off});
          i = mid; // следующая итерация начнётся с mid + 1
        } else {
          i = end_idx;
        }
        break;
      }

      IfFrame fr;
      fr.keep = IfKeep::Both;
      fr.orig_op = ins.op;
      fr.cond_off = ins.off;
      collect_written(code, i + 1, end_idx - 1, fr.written, fr.moves_p);
      if (known.size() <= 256) {
        fr.has_snapshot = true;
        fr.saved_all_zero = all_others_zero;
        fr.saved_known = known;
      }
      if_stack.push_back(std::move(fr));
      out.push_back(ins);
      if (ins.op == Op::IfZero) {
        set_known(ins.off, 0);
      }
      break;
    }
    case Op::Else: {
      IfFrame &fr = if_stack.back();
      if (fr.keep == IfKeep::OnlyThen) {
        i = static_cast<std::size_t>(ins.arg); // пропускаем до EndIf
        if_stack.pop_back();
        break;
      }
      out.push_back(ins);
      if (fr.has_snapshot) {
        all_others_zero = fr.saved_all_zero;
        known = fr.saved_known;
      } else {
        invalidate_all();
      }
      if (fr.orig_op == Op::IfNonZero) {
        set_known(fr.cond_off, 0);
      }
      break;
    }
    case Op::EndIf: {
      const IfFrame fr = std::move(if_stack.back());
      if_stack.pop_back();
      if (fr.keep != IfKeep::Both) {
        break;
      }
      out.push_back(ins);
      if (fr.moves_p || !fr.has_snapshot) {
        invalidate_all();
      } else {
        all_others_zero = fr.saved_all_zero;
        known = fr.saved_known;
        for (const int cell : fr.written) {
          invalidate(cell);
        }
      }
      if ((ins.flags & kEndIfPostZero) != 0) {
        set_known(ins.off, 0);
      }
      break;
    }
    }
  }

  if (changed) {
    code = std::move(out);
    relink_branches(code);
  }
  return changed;
}

// Проход 2: свёртка флаговых ветвлений BF в IfNonZero/Else/EndIf или IfZero.
// Паттерн: Set(f, c!=0) ... IfNonZero(x) { A (обнуляет f) } EndIf
//          IfNonZero(f) { B (первым делом обнуляет f) } EndIf
[[nodiscard]] bool fold_flag_branches(std::vector<Ir> &code) {
  bool changed = false;

  for (std::size_t i = 0; i + 2 < code.size(); ++i) {
    if (code[i].op != Op::IfNonZero) {
      continue;
    }
    const auto end1 = static_cast<std::size_t>(code[i].arg);
    if (code[end1].op != Op::EndIf) {
      continue; // уже имеет Else
    }
    const std::size_t if2 = end1 + 1;
    if (if2 >= code.size() || code[if2].op != Op::IfNonZero) {
      continue;
    }
    const auto end2 = static_cast<std::size_t>(code[if2].arg);
    if (code[end2].op != Op::EndIf) {
      continue;
    }

    const int x = code[i].off;
    const int f = code[if2].off;
    if (x == f) {
      continue;
    }

    // Ищем предшествующий Set(f, c != 0) через независимые линейные операции.
    std::size_t set_idx = kNoIdx;
    int c_val = 0;
    const std::size_t min_scan = (i > 16) ? (i - 16) : 0;
    for (std::size_t s = i; s-- > min_scan;) {
      const Ir &prev = code[s];
      if (prev.op == Op::Set && prev.off == f) {
        if (mod256(prev.arg) != 0) {
          set_idx = s;
          c_val = mod256(prev.arg);
        }
        break;
      }
      if (prev.op != Op::Add && prev.op != Op::Set && prev.op != Op::MulAdd &&
          prev.op != Op::MulAddClear && prev.op != Op::MulCells &&
          prev.op != Op::Out) {
        break;
      }
      if (ins_touches_cell(prev, f)) {
        break;
      }
    }
    if (set_idx == kNoIdx) {
      continue;
    }

    const int neg_c = mod256(-c_val);
    const auto is_flag_clear = [f, neg_c](const Ir &ins) noexcept -> bool {
      return (ins.op == Op::Set && ins.off == f && mod256(ins.arg) == 0) ||
             (ins.op == Op::Add && ins.off == f && mod256(ins.arg) == neg_c);
    };

    // Проверяем тело A: без перемещений p, ровно одно обнуление f на верхнем
    // уровне и никаких других обращений к f.
    std::size_t clear_a = kNoIdx;
    bool ok_a = true;
    int d = 0;
    for (std::size_t k = i + 1; k < end1; ++k) {
      const Ir &ins = code[k];
      if (ins_moves_p(ins.op)) {
        ok_a = false;
        break;
      }
      if (ins.op == Op::JumpIfZero || ins.op == Op::IfNonZero ||
          ins.op == Op::IfZero) {
        if (ins.off == f) {
          ok_a = false;
          break;
        }
        ++d;
        continue;
      }
      if (ins.op == Op::JumpIfNotZero || ins.op == Op::EndIf) {
        --d;
        continue;
      }
      if (ins.op == Op::Else) {
        continue;
      }
      if (ins_touches_cell(ins, f)) {
        if (d == 0 && clear_a == kNoIdx && is_flag_clear(ins)) {
          clear_a = k;
        } else {
          ok_a = false;
          break;
        }
      }
    }
    if (!ok_a || clear_a == kNoIdx) {
      continue;
    }

    // Проверяем тело B: без перемещений p, первое обращение к f — на верхнем
    // уровне и оно обнуляет f (далее B может повторно использовать f).
    std::size_t clear_b = kNoIdx;
    bool ok_b = true;
    bool b_writes_x = false;
    d = 0;
    for (std::size_t k = if2 + 1; k < end2; ++k) {
      const Ir &ins = code[k];
      if (ins_moves_p(ins.op)) {
        ok_b = false;
        break;
      }
      if (ins_writes_cell(ins, x)) {
        b_writes_x = true;
      }
      if (ins.op == Op::JumpIfZero || ins.op == Op::IfNonZero ||
          ins.op == Op::IfZero) {
        if (clear_b == kNoIdx && ins.off == f) {
          ok_b = false;
          break;
        }
        ++d;
        continue;
      }
      if (ins.op == Op::JumpIfNotZero || ins.op == Op::EndIf) {
        --d;
        continue;
      }
      if (ins.op == Op::Else) {
        continue;
      }
      if (clear_b == kNoIdx && ins_touches_cell(ins, f)) {
        if (d == 0 && is_flag_clear(ins)) {
          clear_b = k;
        } else {
          ok_b = false;
          break;
        }
      }
    }
    if (!ok_b || clear_b == kNoIdx) {
      continue;
    }

    // Собираем очищенные ветки A' и B'.
    std::vector<Ir> a_body;
    a_body.reserve(end1 - i);
    for (std::size_t k = i + 1; k < end1; ++k) {
      if (k != clear_a) {
        a_body.push_back(code[k]);
      }
    }
    std::vector<Ir> b_body;
    b_body.reserve(end2 - if2);
    for (std::size_t k = if2 + 1; k < end2; ++k) {
      if (k != clear_b) {
        b_body.push_back(code[k]);
      }
    }

    const std::uint8_t orig_post_zero = code[end1].flags & kEndIfPostZero;
    code[set_idx] = Ir{.op = Op::Set, .arg = 0, .off = f};

    std::vector<Ir> repl;
    if (a_body.empty() && b_body.empty()) {
      // Оба тела пусты (только работа с флагом).
    } else if (a_body.empty()) {
      repl.push_back({.op = Op::IfZero, .off = x});
      repl.insert(repl.end(), b_body.begin(), b_body.end());
      repl.push_back({.op = Op::EndIf, .flags = 0, .off = x});
    } else if (b_body.empty()) {
      repl.push_back({.op = Op::IfNonZero, .off = x});
      repl.insert(repl.end(), a_body.begin(), a_body.end());
      repl.push_back({.op = Op::EndIf, .flags = orig_post_zero, .off = x});
    } else {
      const std::uint8_t post_z = (!b_writes_x) ? orig_post_zero : 0U;
      repl.push_back({.op = Op::IfNonZero, .off = x});
      repl.insert(repl.end(), a_body.begin(), a_body.end());
      repl.push_back({.op = Op::Else});
      repl.insert(repl.end(), b_body.begin(), b_body.end());
      repl.push_back({.op = Op::EndIf, .flags = post_z, .off = x});
    }

    code.erase(code.begin() + static_cast<std::ptrdiff_t>(i),
               code.begin() + static_cast<std::ptrdiff_t>(end2 + 1));
    code.insert(code.begin() + static_cast<std::ptrdiff_t>(i), repl.begin(),
                repl.end());
    relink_branches(code);
    changed = true;
    // Перепроверяем с позиции i (на случай каскадных else-if).
    if (i > 0) {
      --i;
    }
  }

  return changed;
}

// Проход 3: распознавание канонических циклов DivMod (константный и переменный
// делитель) после свёртки IfZero.
[[nodiscard]] bool recognize_divmod(std::vector<Ir> &code) {
  bool changed = false;

  for (std::size_t i = 0; i < code.size(); ++i) {
    if (code[i].op != Op::JumpIfZero) {
      continue;
    }
    const auto end_idx = static_cast<std::size_t>(code[i].arg);
    if (code[end_idx].op != Op::JumpIfNotZero) {
      continue;
    }
    const int n_cell = code[i].off;

    // Ищем ровно один блок IfZero(c) { ... } EndIf на верхнем уровне цикла,
    // и только Add-операции на верхнем уровне.
    std::size_t ifz_idx = kNoIdx;
    std::size_t ifz_end = kNoIdx;
    std::map<int, int> pre_adds;
    std::map<int, int> post_adds;
    bool ok = true;

    for (std::size_t k = i + 1; k < end_idx; ++k) {
      const Ir &ins = code[k];
      if (ins.op == Op::IfZero && ifz_idx == kNoIdx) {
        const auto target = static_cast<std::size_t>(ins.arg);
        if (code[target].op != Op::EndIf) {
          ok = false;
          break;
        }
        ifz_idx = k;
        ifz_end = target;
        k = ifz_end;
      } else if (ins.op == Op::Add) {
        auto &m = (ifz_idx == kNoIdx) ? pre_adds : post_adds;
        m[ins.off] = mod256(m[ins.off] + ins.arg);
      } else {
        ok = false;
        break;
      }
    }
    if (!ok || ifz_idx == kNoIdx) {
      continue;
    }

    const int c_cell = code[ifz_idx].off;
    if (c_cell == n_cell) {
      continue;
    }

    // Проверяем, что n уменьшается ровно на 1 за итерацию (до или после
    // IfZero), а c уменьшается ровно на 1 строго ДО IfZero (и не меняется
    // после).
    const int n_delta =
        mod256((pre_adds.contains(n_cell) ? pre_adds[n_cell] : 0) +
               (post_adds.contains(n_cell) ? post_adds[n_cell] : 0));
    const int c_pre = pre_adds.contains(c_cell) ? pre_adds[c_cell] : 0;
    const int c_post = post_adds.contains(c_cell) ? post_adds[c_cell] : 0;
    if (n_delta != 255 || c_pre != 255 || c_post != 0) {
      continue;
    }

    // Собираем остальные ячейки, инкрементируемые на верхнем уровне.
    std::map<int, int> all_outer;
    for (const auto &[cell, d] : pre_adds) {
      if (cell != n_cell && cell != c_cell && d != 0) {
        all_outer[cell] = d;
      }
    }
    for (const auto &[cell, d] : post_adds) {
      if (cell != n_cell && cell != c_cell && d != 0) {
        all_outer[cell] = mod256(all_outer[cell] + d);
      }
    }

    // Разбираем тело IfZero(c): допустимы только Set, Add, MulAddClear.
    bool is_const = false;
    int const_k = 0;
    bool has_r = false;
    int r_cell = 0;
    bool has_q = false;
    int q_cell = 0;
    int q_step = 0;
    bool saw_c_reset = false;
    std::set<int> inner_touched;

    for (std::size_t k = ifz_idx + 1; k < ifz_end; ++k) {
      const Ir &ins = code[k];
      if (ins.op == Op::Set) {
        inner_touched.insert(ins.off);
        const int v = mod256(ins.arg);
        if (ins.off == c_cell) {
          if (saw_c_reset || v == 0) {
            ok = false;
            break;
          }
          saw_c_reset = true;
          is_const = true;
          const_k = v;
        } else if (v == 0 && pre_adds.contains(ins.off) &&
                   pre_adds[ins.off] == 1 && !post_adds.contains(ins.off) &&
                   !has_r) {
          has_r = true;
          r_cell = ins.off;
        } else {
          ok = false;
          break;
        }
      } else if (ins.op == Op::Add) {
        inner_touched.insert(ins.off);
        const int v = mod256(ins.arg);
        if (v == 0) {
          continue;
        }
        if (ins.off == c_cell) {
          // Внутри IfZero(c) ячейка c == 0, поэтому Add(c, K) == Set(c, K).
          if (saw_c_reset) {
            ok = false;
            break;
          }
          saw_c_reset = true;
          is_const = true;
          const_k = v;
        } else if (ins.off != n_cell && !all_outer.contains(ins.off)) {
          if (!has_q) {
            has_q = true;
            q_cell = ins.off;
            q_step = v;
          } else if (q_cell == ins.off) {
            q_step = mod256(q_step + v);
          } else {
            ok = false;
            break;
          }
        } else {
          ok = false;
          break;
        }
      } else if (ins.op == Op::MulAddClear && ins.off2 == c_cell &&
                 mod256(ins.arg) == 1 && ins.off != c_cell &&
                 ins.off != n_cell) {
        inner_touched.insert(ins.off);
        inner_touched.insert(ins.off2);
        if (saw_c_reset || has_r || !pre_adds.contains(ins.off) ||
            pre_adds[ins.off] != 1 || post_adds.contains(ins.off)) {
          ok = false;
          break;
        }
        saw_c_reset = true;
        is_const = false;
        has_r = true;
        r_cell = ins.off;
      } else {
        ok = false;
        break;
      }
    }

    if (!ok || !saw_c_reset) {
      continue;
    }
    if (has_q && q_step == 0) {
      has_q = false;
    }
    if (has_r && has_q && r_cell == q_cell) {
      continue;
    }
    if (inner_touched.contains(n_cell)) {
      continue;
    }

    // Все прочие внешние Add-ячейки (не трогаемые внутри IfZero) выносим в
    // MulAdd перед DivMod.
    std::vector<Ir> repl;
    for (const auto &[cell, d] : all_outer) {
      if (has_r && cell == r_cell) {
        continue;
      }
      if (inner_touched.contains(cell)) {
        ok = false;
        break;
      }
      if (d != 0) {
        repl.push_back(
            {.op = Op::MulAdd, .arg = d, .off = n_cell, .off2 = cell});
      }
    }
    if (!ok) {
      continue;
    }

    std::uint8_t dm_flags = 0;
    if (has_r) {
      dm_flags |= kDivModHasR;
    }
    if (has_q) {
      dm_flags |= kDivModHasQ;
    }
    if (is_const) {
      dm_flags |= kDivModConst;
    }
    const int dm_arg = (is_const ? const_k : 0) | ((has_q ? q_step : 0) << 8);

    repl.push_back({.op = Op::DivMod,
                    .flags = dm_flags,
                    .arg = dm_arg,
                    .off = n_cell,
                    .off2 = c_cell,
                    .off3 = has_r ? r_cell : 0,
                    .off4 = has_q ? q_cell : 0});

    code.erase(code.begin() + static_cast<std::ptrdiff_t>(i),
               code.begin() + static_cast<std::ptrdiff_t>(end_idx + 1));
    code.insert(code.begin() + static_cast<std::ptrdiff_t>(i), repl.begin(),
                repl.end());
    relink_branches(code);
    changed = true;
  }

  return changed;
}

// Проход 4: безопасное удаление мёртвых записей внутри базовых блоков и
// упрощение пустых Else-веток.
[[nodiscard]] bool dead_store_elim(std::vector<Ir> &code) {
  bool changed = false;

  // Упрощение пустых веток If/Else (сохраняет чтение p[off]).
  for (std::size_t i = 0; i + 2 < code.size(); ++i) {
    if (code[i].op != Op::IfNonZero && code[i].op != Op::IfZero) {
      continue;
    }
    const auto mid = static_cast<std::size_t>(code[i].arg);
    if (code[mid].op != Op::Else) {
      continue;
    }
    const auto end_idx = static_cast<std::size_t>(code[mid].arg);
    if (mid == i + 1) {
      // Пустая ветка then: инвертируем условие и убираем Else.
      code[i].op = (code[i].op == Op::IfNonZero) ? Op::IfZero : Op::IfNonZero;
      code[end_idx].flags = 0;
      code.erase(code.begin() + static_cast<std::ptrdiff_t>(mid));
      relink_branches(code);
      changed = true;
    } else if (end_idx == mid + 1) {
      // Пустая ветка else: просто убираем Else.
      code.erase(code.begin() + static_cast<std::ptrdiff_t>(mid));
      relink_branches(code);
      changed = true;
    }
  }

  std::unordered_set<int> dead;
  std::vector<std::uint8_t> keep(code.size(), 1U);

  for (std::size_t i = code.size(); i-- > 0;) {
    Ir &ins = code[i];
    switch (ins.op) {
    case Op::Set:
      if (dead.contains(ins.off)) {
        keep[i] = 0U;
        changed = true;
      } else {
        dead.insert(ins.off);
      }
      break;
    case Op::Add:
      if (dead.contains(ins.off)) {
        keep[i] = 0U;
        changed = true;
      }
      break;
    case Op::In:
      dead.insert(ins.off);
      break;
    case Op::Out:
      dead.erase(ins.off);
      break;
    case Op::MulAdd:
      if (dead.contains(ins.off2)) {
        keep[i] = 0U;
        changed = true;
      } else {
        dead.erase(ins.off);
        dead.erase(ins.off2);
      }
      break;
    case Op::MulAddClear: {
      const bool dst_dead = dead.contains(ins.off2);
      const bool src_dead = dead.contains(ins.off);
      if (dst_dead && src_dead) {
        keep[i] = 0U;
        changed = true;
      } else if (dst_dead) {
        ins = Ir{.op = Op::Set, .arg = 0, .off = ins.off};
        dead.insert(ins.off);
        changed = true;
      } else if (src_dead && ins.off != ins.off2) {
        ins.op = Op::MulAdd;
        dead.erase(ins.off);
        dead.erase(ins.off2);
        changed = true;
      } else {
        dead.erase(ins.off);
        dead.erase(ins.off2);
      }
      break;
    }
    case Op::MulCells:
      if (dead.contains(ins.off2)) {
        keep[i] = 0U;
        changed = true;
      } else {
        dead.erase(ins.off);
        dead.erase(ins.off2);
        dead.erase(ins.off3);
      }
      break;
    default:
      dead.clear();
      break;
    }
  }

  if (changed) {
    std::vector<Ir> out;
    out.reserve(code.size());
    for (std::size_t i = 0; i < code.size(); ++i) {
      if (keep[i] != 0U) {
        out.push_back(code[i]);
      }
    }
    code = std::move(out);
    relink_branches(code);
  }
  return changed;
}

void optimize_ir_passes(std::vector<Ir> &code, const bool at_program_start) {
  for (int iter = 0; iter < 3; ++iter) {
    bool any = false;
    any = propagate_constants(code, at_program_start) || any;
    any = fold_flag_branches(code) || any;
    any = propagate_constants(code, at_program_start) || any;
    any = recognize_divmod(code) || any;
    any = dead_store_elim(code) || any;
    if (!any) {
      break;
    }
  }
}

[[nodiscard]] ProgramIr pre_evaluate(std::vector<Ir> &ir) {
  constexpr std::size_t LOCAL_TAPE_SIZE{256 * 1024};
  constexpr auto origin = static_cast<std::ptrdiff_t>(LOCAL_TAPE_SIZE / 2);
  std::vector<std::uint8_t> tape(LOCAL_TAPE_SIZE, 0);

  struct UndoEntry {
    std::uint32_t idx;
    std::uint8_t old_val;
  };
  std::vector<UndoEntry> undo;
  undo.reserve(4096);

  std::ptrdiff_t ptr = origin;
  std::string output;
  std::size_t total_steps = 0;
  std::size_t committed_pc = 0;
  std::ptrdiff_t min_touched = origin;
  std::ptrdiff_t max_touched = origin;

  const auto in_bounds = [](const std::ptrdiff_t idx) noexcept -> bool {
    return idx >= 0 && static_cast<std::size_t>(idx) < LOCAL_TAPE_SIZE;
  };

  const auto write_cell = [&](const std::ptrdiff_t idx,
                              const std::uint8_t val) {
    const auto uidx = static_cast<std::size_t>(idx);
    const std::uint8_t prev = tape[uidx];
    if (prev != val) {
      undo.push_back({static_cast<std::uint32_t>(uidx), prev});
      tape[uidx] = val;
      min_touched = std::min(min_touched, idx);
      max_touched = std::max(max_touched, idx);
    }
  };

  const auto next_top_level =
      [&](const std::size_t pc_idx) noexcept -> std::size_t {
    const Op op = ir[pc_idx].op;
    if (op == Op::JumpIfZero) {
      return static_cast<std::size_t>(ir[pc_idx].arg) + 1;
    }
    if (op == Op::IfNonZero || op == Op::IfZero) {
      return find_endif(ir, pc_idx) + 1;
    }
    return pc_idx + 1;
  };

  std::size_t pc = 0;

  while (pc < ir.size() && ir[pc].op != Op::Halt) {
    const std::size_t stmt_end = next_top_level(pc);
    const std::ptrdiff_t saved_ptr = ptr;
    const std::size_t saved_out_len = output.size();
    const std::ptrdiff_t saved_min = min_touched;
    const std::ptrdiff_t saved_max = max_touched;
    undo.clear();

    bool ok = true;
    std::size_t cur = pc;
    std::size_t stmt_steps = 0;

    while (cur < stmt_end) {
      if (++stmt_steps > MAX_PRE_STMT_STEPS || ++total_steps > MAX_PRE_STEPS) {
        ok = false;
        break;
      }
      const auto &[op, flags, arg, off, off2, off3, off4] = ir[cur];
      switch (op) {
      case Op::Add: {
        const std::ptrdiff_t idx = ptr + off;
        if (!in_bounds(idx)) {
          ok = false;
          break;
        }
        const auto nv =
            static_cast<std::uint8_t>(tape[static_cast<std::size_t>(idx)] +
                                      static_cast<unsigned int>(mod256(arg)));
        write_cell(idx, nv);
        ++cur;
        break;
      }
      case Op::Set: {
        const std::ptrdiff_t idx = ptr + off;
        if (!in_bounds(idx)) {
          ok = false;
          break;
        }
        write_cell(idx, static_cast<std::uint8_t>(arg));
        ++cur;
        break;
      }
      case Op::Move:
        ptr += arg;
        if (!in_bounds(ptr)) {
          ok = false;
          break;
        }
        ++cur;
        break;
      case Op::Probe:
        if (!in_bounds(ptr)) {
          ok = false;
          break;
        }
        ++cur;
        break;
      case Op::Out: {
        const std::ptrdiff_t idx = ptr + off;
        if (!in_bounds(idx)) {
          ok = false;
          break;
        }
        output.push_back(
            static_cast<char>(tape[static_cast<std::size_t>(idx)]));
        ++cur;
        break;
      }
      case Op::In:
        ok = false;
        break;
      case Op::MulAdd: {
        const std::ptrdiff_t src = ptr + off;
        const std::ptrdiff_t dst = ptr + off2;
        if (!in_bounds(src) || !in_bounds(dst)) {
          ok = false;
          break;
        }
        const std::uint8_t sval = tape[static_cast<std::size_t>(src)];
        if (sval != 0) {
          const auto nv = static_cast<std::uint8_t>(
              tape[static_cast<std::size_t>(dst)] +
              static_cast<unsigned int>(mod256(arg)) * sval);
          write_cell(dst, nv);
        }
        ++cur;
        break;
      }
      case Op::MulAddClear: {
        const std::ptrdiff_t src = ptr + off;
        const std::ptrdiff_t dst = ptr + off2;
        if (!in_bounds(src) || !in_bounds(dst)) {
          ok = false;
          break;
        }
        if (const std::uint8_t sval = tape[static_cast<std::size_t>(src)];
            sval != 0) {
          const auto nv = static_cast<std::uint8_t>(
              tape[static_cast<std::size_t>(dst)] +
              static_cast<unsigned int>(mod256(arg)) * sval);
          write_cell(dst, nv);
          write_cell(src, 0);
        }
        ++cur;
        break;
      }
      case Op::MulCells: {
        const std::ptrdiff_t a = ptr + off;
        const std::ptrdiff_t b = ptr + off3;
        const std::ptrdiff_t dst = ptr + off2;
        if (!in_bounds(a) || !in_bounds(b) || !in_bounds(dst)) {
          ok = false;
          break;
        }
        const std::uint8_t av = tape[static_cast<std::size_t>(a)];
        const std::uint8_t bv = tape[static_cast<std::size_t>(b)];
        if (av != 0 && bv != 0) {
          const auto nv = static_cast<std::uint8_t>(
              tape[static_cast<std::size_t>(dst)] +
              static_cast<unsigned int>(mod256(arg)) * av * bv);
          write_cell(dst, nv);
        }
        ++cur;
        break;
      }
      case Op::DivMod: {
        const std::ptrdiff_t ni = ptr + off;
        const std::ptrdiff_t ci = ptr + off2;
        const bool has_r = divmod_has_r(flags);
        const bool has_q = divmod_has_q(flags);
        const std::ptrdiff_t ri = ptr + off3;
        const std::ptrdiff_t qi = ptr + off4;
        if (!in_bounds(ni) || !in_bounds(ci) || (has_r && !in_bounds(ri)) ||
            (has_q && !in_bounds(qi))) {
          ok = false;
          break;
        }
        const std::uint8_t nv = tape[static_cast<std::size_t>(ni)];
        const std::uint8_t cv = tape[static_cast<std::size_t>(ci)];
        const std::uint8_t rv = has_r ? tape[static_cast<std::size_t>(ri)] : 0U;
        const std::uint8_t qv = has_q ? tape[static_cast<std::size_t>(qi)] : 0U;
        const DivModResult res = eval_divmod_u8(nv, cv, rv, qv, flags, arg);
        write_cell(ni, res.n);
        write_cell(ci, res.c);
        if (has_r) {
          write_cell(ri, res.r);
        }
        if (has_q) {
          write_cell(qi, res.q);
        }
        ++cur;
        break;
      }
      case Op::JumpIfZero:
      case Op::IfNonZero: {
        const std::ptrdiff_t idx = ptr + off;
        if (!in_bounds(idx)) {
          ok = false;
          break;
        }
        if (tape[static_cast<std::size_t>(idx)] == 0) {
          cur = static_cast<std::size_t>(arg) + 1;
        } else {
          ++cur;
        }
        break;
      }
      case Op::IfZero: {
        const std::ptrdiff_t idx = ptr + off;
        if (!in_bounds(idx)) {
          ok = false;
          break;
        }
        if (tape[static_cast<std::size_t>(idx)] != 0) {
          cur = static_cast<std::size_t>(arg) + 1;
        } else {
          ++cur;
        }
        break;
      }
      case Op::Else:
        cur = static_cast<std::size_t>(arg) + 1;
        break;
      case Op::JumpIfNotZero: {
        const std::ptrdiff_t idx = ptr + off;
        if (!in_bounds(idx)) {
          ok = false;
          break;
        }
        if (tape[static_cast<std::size_t>(idx)] != 0) {
          cur = static_cast<std::size_t>(arg) + 1;
        } else {
          ++cur;
        }
        break;
      }
      case Op::EndIf:
        ++cur;
        break;
      case Op::MoveJnz: {
        ptr += off2;
        const std::ptrdiff_t idx = ptr + off;
        if (!in_bounds(ptr) || !in_bounds(idx)) {
          ok = false;
          break;
        }
        if (tape[static_cast<std::size_t>(idx)] != 0) {
          cur = static_cast<std::size_t>(arg) + 1;
        } else {
          ++cur;
        }
        break;
      }
      case Op::Scan: {
        if (!in_bounds(ptr)) {
          ok = false;
          break;
        }
        while (tape[static_cast<std::size_t>(ptr)] != 0) {
          ptr += arg;
          if (!in_bounds(ptr) || ++stmt_steps > MAX_PRE_STMT_STEPS ||
              ++total_steps > MAX_PRE_STEPS) {
            ok = false;
            break;
          }
        }
        if (ok) {
          ++cur;
        }
        break;
      }
      case Op::ClearScan: {
        if (!in_bounds(ptr)) {
          ok = false;
          break;
        }
        while (tape[static_cast<std::size_t>(ptr)] != 0) {
          write_cell(ptr, 0);
          ptr += arg;
          if (!in_bounds(ptr) || ++stmt_steps > MAX_PRE_STMT_STEPS ||
              ++total_steps > MAX_PRE_STEPS) {
            ok = false;
            break;
          }
        }
        if (ok) {
          ++cur;
        }
        break;
      }
      case Op::Halt:
        ok = false;
        break;
      }
      if (!ok) {
        break;
      }
    }

    if (!ok) {
      for (std::size_t u = undo.size(); u-- > 0;) {
        tape[undo[u].idx] = undo[u].old_val;
      }
      undo.clear();
      ptr = saved_ptr;
      output.resize(saved_out_len);
      min_touched = saved_min;
      max_touched = saved_max;
      break;
    }

    committed_pc = stmt_end;
    pc = stmt_end;
  }

  if (committed_pc == 0) {
    return ProgramIr{.code = std::move(ir), .pre_output = {}};
  }

  std::vector<Ir> new_ir;
  new_ir.reserve((ir.size() - committed_pc) +
                 static_cast<std::size_t>(max_touched - min_touched) + 8);

  if (ir[committed_pc].op == Op::Halt) {
    new_ir.push_back({.op = Op::Halt});
    return ProgramIr{.code = std::move(new_ir),
                     .pre_output = std::move(output)};
  }

  for (std::ptrdiff_t idx = min_touched; idx <= max_touched; ++idx) {
    const std::uint8_t v = tape[static_cast<std::size_t>(idx)];
    if (v != 0) {
      new_ir.push_back({.op = Op::Set,
                        .arg = static_cast<int>(v),
                        .off = static_cast<int>(idx - origin)});
    }
  }
  if (ptr != origin) {
    new_ir.push_back({.op = Op::Move, .arg = static_cast<int>(ptr - origin)});
  }

  const std::int64_t shift_pc = static_cast<std::int64_t>(new_ir.size()) -
                                static_cast<std::int64_t>(committed_pc);
  for (std::size_t i = committed_pc; i < ir.size(); ++i) {
    Ir ins = ir[i];
    if (is_branch_op(ins.op)) {
      const std::int64_t target = static_cast<std::int64_t>(ins.arg) + shift_pc;
      if (target < 0 || target > std::numeric_limits<int>::max()) {
        throw std::runtime_error{
            "IR branch target overflow after pre_evaluate"};
      }
      ins.arg = static_cast<int>(target);
    }
    new_ir.push_back(ins);
  }

  return ProgramIr{.code = std::move(new_ir), .pre_output = std::move(output)};
}

} // namespace

export namespace bf {

[[nodiscard]] ProgramIr compile_ir(const std::string_view program) {
  std::vector<Ir> result;
  std::vector<Loop> stack;
  result.reserve(program.size() / 2 + 32);

  int pending = 0;
  bool has_moved = false;

  const auto emit_move = [&](std::int64_t delta) {
    if (delta == 0) {
      return;
    }
    has_moved = true;
    if (!result.empty() && result.back().op == Op::Move) {
      const std::int64_t combined =
          static_cast<std::int64_t>(result.back().arg) + delta;
      if (combined == 0) {
        result.pop_back();
        return;
      }
      if (combined > -MAX_STEP_CHUNK && combined < MAX_STEP_CHUNK) {
        result.back().arg = static_cast<int>(combined);
        return;
      }
      result.push_back({.op = Op::Probe});
    }
    while (delta >= MAX_STEP_CHUNK || delta <= -MAX_STEP_CHUNK) {
      const int step = delta > 0 ? (MAX_STEP_CHUNK - 1) : -(MAX_STEP_CHUNK - 1);
      result.push_back({.op = Op::Move, .arg = step});
      result.push_back({.op = Op::Probe});
      delta -= step;
    }
    if (delta != 0) {
      result.push_back({.op = Op::Move, .arg = static_cast<int>(delta)});
    }
  };

  const auto rebase_stack = [&](Loop *extra_loop = nullptr) {
    for (std::size_t s = 0; s < stack.size(); ++s) {
      if (stack[s].base != 0) {
        const int b = stack[s].base;
        const std::size_t old_len = result.size();
        rebase_loop_to_zero(result, stack[s]);
        const auto len_diff = static_cast<std::ptrdiff_t>(result.size()) -
                              static_cast<std::ptrdiff_t>(old_len);
        for (std::size_t inner = s + 1; inner < stack.size(); ++inner) {
          stack[inner].base -= b;
          stack[inner].open = static_cast<std::size_t>(
              static_cast<std::ptrdiff_t>(stack[inner].open) + len_diff);
        }
        if (extra_loop != nullptr) {
          extra_loop->base -= b;
          extra_loop->open = static_cast<std::size_t>(
              static_cast<std::ptrdiff_t>(extra_loop->open) + len_diff);
        } else {
          pending -= b;
        }
      }
    }
  };

  const auto add = [&](const int delta) {
    for (std::size_t i = result.size(); i-- > 0;) {
      auto &[op, flags, arg, off, off2, off3, off4] = result[i];
      if (op == Op::Add || op == Op::Set) {
        if (off == pending) {
          arg = mod256(arg + delta);
          if (op == Op::Add && arg == 0) {
            result.erase(result.begin() + static_cast<std::ptrdiff_t>(i));
          }
          return;
        }
      } else if (op == Op::Out) {
        if (off == pending) {
          break;
        }
      } else if (op == Op::MulAdd || op == Op::MulAddClear) {
        if (off == pending || off2 == pending) {
          break;
        }
      } else if (op == Op::MulCells) {
        if (off == pending || off2 == pending || off3 == pending) {
          break;
        }
      } else {
        break;
      }
    }
    const int kv = get_known_value(result, pending, stack.empty(), has_moved);
    if (kv != -1) {
      result.push_back(
          {.op = Op::Set, .arg = mod256(kv + delta), .off = pending});
    } else {
      result.push_back({.op = Op::Add, .arg = mod256(delta), .off = pending});
    }
  };

  const std::size_t length = program.size();
  for (std::size_t i = 0; i < length; ++i) {
    const char c = program[i];
    if (c == '+') {
      add(1);
    } else if (c == '-') {
      add(-1);
    } else if (c == '>' || c == '<') {
      pending += (c == '>') ? 1 : -1;
      if (pending >= MAX_PENDING_OFFSET || pending <= -MAX_PENDING_OFFSET) {
        rebase_stack();
        emit_move(pending);
        pending = 0;
      }
    } else if (c == '.') {
      result.push_back({.op = Op::Out, .arg = 0, .off = pending});
    } else if (c == ',') {
      result.push_back({.op = Op::In, .arg = 0, .off = pending});
    } else if (c == '[') {
      if (get_known_value(result, pending, stack.empty(), has_moved) == 0) {
        std::size_t depth = 1;
        std::size_t j = i + 1;
        for (; j < length && depth > 0; ++j) {
          if (program[j] == '[') {
            ++depth;
          } else if (program[j] == ']') {
            --depth;
          }
        }
        if (depth > 0) {
          throw std::runtime_error{"Unclosed ["};
        }
        i = j - 1;
        continue;
      }
      stack.push_back({.open = result.size(), .base = pending});
      result.push_back({.op = Op::JumpIfZero, .arg = 0, .off = pending});
    } else if (c == ']') {
      if (stack.empty()) {
        throw std::runtime_error{"Extra ]"};
      }
      Loop loop = stack.back();
      stack.pop_back();

      bool body_modified_p = false;
      for (std::size_t k = loop.open + 1; k < result.size(); ++k) {
        if (ins_moves_p(result[k].op)) {
          body_modified_p = true;
          break;
        }
      }

      if (!body_modified_p) {
        const int shift = pending - loop.base;
        if (shift == 0) {
          if (try_optimize_balanced(result, loop.open, loop.base)) {
            continue;
          }
          result.push_back({.op = Op::JumpIfNotZero,
                            .arg = to_i32(loop.open),
                            .off = loop.base});
          result[loop.open].arg = to_i32(result.size() - 1);
          pending = loop.base;
        } else if (result.size() == loop.open + 1) {
          // Чистый цикл сканирования: [>], [<] и т.д.
          result.pop_back();
          rebase_stack(&loop);
          emit_move(loop.base);
          result.push_back({.op = Op::Scan, .arg = shift});
          has_moved = true;
          pending = 0;
        } else if (result.size() == loop.open + 2 &&
                   result[loop.open + 1].op == Op::Set &&
                   result[loop.open + 1].off == loop.base &&
                   mod256(result[loop.open + 1].arg) == 0) {
          // Очищающий скан: [[-]>], [[-]<] и т.д.
          result.pop_back();
          result.pop_back();
          rebase_stack(&loop);
          emit_move(loop.base);
          result.push_back({.op = Op::ClearScan, .arg = shift});
          has_moved = true;
          pending = 0;
        } else {
          // Несбалансированный цикл без внутренних перемещений p.
          rebase_stack(&loop);
          rebase_loop_to_zero(result, loop);
          result.push_back({.op = Op::MoveJnz,
                            .arg = to_i32(loop.open),
                            .off = 0,
                            .off2 = shift});
          result[loop.open].arg = to_i32(result.size() - 1);
          has_moved = true;
          pending = 0;
        }
      } else {
        // Любой внутренний Move/Scan/ClearScan/MoveJnz уже привёл loop.base к
        // 0.
        if (pending != 0) {
          result.push_back({.op = Op::MoveJnz,
                            .arg = to_i32(loop.open),
                            .off = 0,
                            .off2 = pending});
          pending = 0;
        } else {
          result.push_back(
              {.op = Op::JumpIfNotZero, .arg = to_i32(loop.open), .off = 0});
        }
        result[loop.open].arg = to_i32(result.size() - 1);
        has_moved = true;
      }
    }
  }

  if (!stack.empty()) {
    throw std::runtime_error{"Unclosed ["};
  }
  result.push_back({.op = Op::Halt});

  optimize_ir_passes(result, true);
  const std::size_t before_pre = result.size();
  ProgramIr prog = pre_evaluate(result);
  if ((!prog.pre_output.empty() || prog.code.size() != before_pre) &&
      prog.code.size() > 1) {
    optimize_ir_passes(prog.code, true);
  }
  return prog;
}

} // namespace bf
