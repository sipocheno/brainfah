export module bf.ir:types;

import std;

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
  JumpIfZero, // while (p[off]) {       (arg = индекс JumpIfNotZero/MoveJnz)
  JumpIfNotZero, // }                  (arg = индекс JumpIfZero)
  IfNonZero,     // if (p[off]) {      (arg = индекс Else или EndIf)
  IfZero,        // if (!p[off]) {     (arg = индекс Else или EndIf)
  IfGe,          // if (p[off] >= flags) { (arg = индекс Else или EndIf)
  IfOdd,         // if (p[off] & 1) {  (arg = индекс Else или EndIf)
  Else,          // } else {           (arg = индекс EndIf)
  EndIf,       // }                  (arg = индекс IfNonZero/IfZero/IfGe/IfOdd)
  MulAdd,      // p[off2] += arg * p[off]
  MulAddClear, // p[off2] += arg * p[off]; p[off] = 0
  MulCells,    // p[off2] += arg * p[off] * p[off3]
  ShrAdd,      // p[off2] += arg * (p[off] >> flags)
  AndAdd,      // p[off2] += arg * (p[off] & flags)
  DivMod,      // целочисленное деление/остаток (см. eval_divmod_u8)
  Scan,        // while (*p) p += arg
  ClearScan,   // while (*p) { *p = 0; p += arg; }
  MoveJnz,     // p += off2; } (условие p[off], arg = индекс JumpIfZero)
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

[[nodiscard]] constexpr bool is_if_op(const Op op) noexcept {
  return op == Op::IfNonZero || op == Op::IfZero || op == Op::IfGe ||
         op == Op::IfOdd;
}

[[nodiscard]] constexpr bool is_branch_op(const Op op) noexcept {
  return op == Op::JumpIfZero || op == Op::JumpIfNotZero || is_if_op(op) ||
         op == Op::Else || op == Op::EndIf || op == Op::MoveJnz;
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

namespace bf::detail {

inline constexpr int MAX_PENDING_OFFSET{1 << 20};
inline constexpr std::size_t kNoIdx{std::numeric_limits<std::size_t>::max()};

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
    case Op::IfGe:
    case Op::IfOdd:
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

[[nodiscard]] constexpr bool ins_moves_p(const Op op) noexcept {
  return op == Op::Move || op == Op::Scan || op == Op::ClearScan ||
         op == Op::MoveJnz;
}

[[nodiscard]] constexpr bool ins_reads_cell(const Ir &ins,
                                            const int target) noexcept {
  switch (ins.op) {
  case Op::Add:
  case Op::Out:
  case Op::JumpIfZero:
  case Op::JumpIfNotZero:
  case Op::IfNonZero:
  case Op::IfZero:
  case Op::IfGe:
  case Op::IfOdd:
  case Op::MoveJnz:
    return ins.off == target;
  case Op::MulAdd:
  case Op::MulAddClear:
  case Op::ShrAdd:
  case Op::AndAdd:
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

[[nodiscard]] constexpr bool ins_writes_cell(const Ir &ins,
                                             const int target) noexcept {
  switch (ins.op) {
  case Op::Add:
  case Op::Set:
  case Op::In:
    return ins.off == target;
  case Op::MulAdd:
  case Op::MulCells:
  case Op::ShrAdd:
  case Op::AndAdd:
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

[[nodiscard]] constexpr bool ins_touches_cell(const Ir &ins,
                                              const int target) noexcept {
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
    case Op::ShrAdd:
    case Op::AndAdd:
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

} // namespace bf::detail
