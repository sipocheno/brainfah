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
  JumpIfZero, // while (p[off]) {
  JumpIfNotZero, // }
  IfNonZero,     // if (p[off]) { (инвариант: при выходе p[off] == 0)
  EndIf,         // }
  MulAdd,        // p[off2] += arg * p[off]
  MulAddClear,   // p[off2] += arg * p[off]; p[off] = 0
  MulCells,      // p[off2] += arg * p[off] * p[off3]
  Scan,          // while (*p) p += arg
  MoveJnz,       // p += off2; }
  Halt
};

struct Ir {
  Op op{Op::Halt};
  int arg{};
  int off{};
  int off2{};
  int off3{};
};

struct ProgramIr {
  std::vector<Ir> code;
  std::string pre_output;
};

[[nodiscard]] constexpr int mod256(const int x) noexcept { return x & 0xFF; }

[[nodiscard]] constexpr bool is_branch_op(const Op op) noexcept {
  return op == Op::JumpIfZero || op == Op::JumpIfNotZero ||
         op == Op::IfNonZero || op == Op::EndIf || op == Op::MoveJnz;
}

} // namespace bf

namespace {

using namespace bf;

constexpr int MAX_PENDING_OFFSET{1 << 20}; // 1 MiB макс. накопленное смещение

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

// Материализует Move(base) прямо перед loop.open и сдвигает все смещения
// внутри [loop.open .. code.size()) на -base.
// Предусловие: внутри [loop.open .. code.size()) ещё нет Move/Scan/MoveJnz.
void rebase_loop_to_zero(std::vector<Ir> &code, Loop &loop) {
  if (loop.base == 0) {
    return;
  }
  const int b = loop.base;
  for (std::size_t k = loop.open; k < code.size(); ++k) {
    auto &[op, arg, off, off2, off3] = code[k];
    if (op == Op::MulCells) {
      off -= b;
      off2 -= b;
      off3 -= b;
    } else if (op == Op::MulAdd || op == Op::MulAddClear) {
      off -= b;
      off2 -= b;
    } else if (op != Op::Move && op != Op::Scan && op != Op::Probe &&
               op != Op::Halt) {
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
// Add/Set/MulAdd/MulAddClear. Первая итерация сохраняется буквально,
// последующие свёртываются в MulAdd/MulCells.
[[nodiscard]] bool try_optimize_affine(std::vector<Ir> &code,
                                       const std::size_t open, const int base) {
  if (code.size() - open > 48) {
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
  tail.push_back({.op = Op::Set, .arg = 0, .off = base});

  code[open].op = Op::IfNonZero;
  code.insert(code.end(), tail.begin(), tail.end());
  code.push_back({.op = Op::EndIf, .arg = to_i32(open), .off = base});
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
      code.push_back({.op = Op::EndIf, .arg = to_i32(open), .off = base});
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
    if (ins.op == Op::Move || ins.op == Op::MoveJnz || ins.op == Op::Scan) {
      base_zeroed = false;
      break;
    }
    if (ins.op == Op::Out || ins.op == Op::Probe) {
      continue;
    }
    if (ins.op == Op::JumpIfZero || ins.op == Op::IfNonZero) {
      ++inner_depth;
      continue;
    }
    if (ins.op == Op::JumpIfNotZero || ins.op == Op::EndIf) {
      --inner_depth;
      // Инвариант: и JumpIfNotZero, и EndIf (полученный из свёртки цикла)
      // покидаются только при p[ins.off] == 0.
      if (inner_depth == 0 && ins.off == base) {
        base_zeroed = true;
      }
      continue;
    }
    const bool touches_base =
        (ins.op == Op::Add || ins.op == Op::Set || ins.op == Op::In)
            ? (ins.off == base)
            : ((ins.op == Op::MulAdd || ins.op == Op::MulAddClear ||
                ins.op == Op::MulCells) &&
               (ins.off2 == base ||
                (ins.op == Op::MulAddClear && ins.off == base)));

    if (inner_depth == 0) {
      if ((ins.op == Op::Set && ins.off == base && mod256(ins.arg) == 0) ||
          (ins.op == Op::MulAddClear && ins.off == base && ins.off2 != base)) {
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
    code.push_back({.op = Op::EndIf, .arg = to_i32(open), .off = base});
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
    case Op::EndIf:
    case Op::MoveJnz:
      if (ins.off == off) {
        return 0;
      }
      return -1;
    case Op::Scan:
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
    case Op::Out:
    case Op::Probe:
      break;
    case Op::JumpIfZero:
    case Op::IfNonZero:
    case Op::Move:
    case Op::In:
    case Op::Halt:
      return -1;
    }
  }
  return (at_top_level && !has_moved) ? 0 : -1;
}

[[nodiscard]] ProgramIr pre_evaluate(std::vector<Ir> &ir) {
  constexpr std::size_t LOCAL_TAPE_SIZE{256 * 1024};
  constexpr auto origin = static_cast<std::ptrdiff_t>(LOCAL_TAPE_SIZE / 2);
  std::vector<std::uint8_t> tape(LOCAL_TAPE_SIZE, 0);
  std::vector<std::uint8_t> saved_tape(LOCAL_TAPE_SIZE, 0);

  std::ptrdiff_t ptr = origin;
  std::string output;
  std::size_t steps = 0;
  std::size_t committed_pc = 0;
  std::ptrdiff_t min_touched = origin;
  std::ptrdiff_t max_touched = origin;

  const auto in_bounds = [](const std::ptrdiff_t idx) noexcept -> bool {
    return idx >= 0 && static_cast<std::size_t>(idx) < LOCAL_TAPE_SIZE;
  };

  const auto next_top_level =
      [&](const std::size_t pc_idx) noexcept -> std::size_t {
    if (ir[pc_idx].op == Op::JumpIfZero || ir[pc_idx].op == Op::IfNonZero) {
      return static_cast<std::size_t>(ir[pc_idx].arg) + 1;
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

    const auto copy_len = static_cast<std::size_t>(saved_max - saved_min + 1);
    std::memcpy(saved_tape.data() + saved_min, tape.data() + saved_min,
                copy_len);

    bool ok = true;
    std::size_t cur = pc;

    while (cur < stmt_end) {
      if (++steps > MAX_PRE_STEPS) {
        ok = false;
        break;
      }
      const auto &[op, arg, off, off2, off3] = ir[cur];
      switch (op) {
      case Op::Add: {
        const std::ptrdiff_t idx = ptr + off;
        if (!in_bounds(idx)) {
          ok = false;
          break;
        }
        auto &cell = tape[static_cast<std::size_t>(idx)];
        cell = static_cast<std::uint8_t>(
            cell + static_cast<unsigned int>(mod256(arg)));
        min_touched = std::min(min_touched, idx);
        max_touched = std::max(max_touched, idx);
        ++cur;
        break;
      }
      case Op::Set: {
        const std::ptrdiff_t idx = ptr + off;
        if (!in_bounds(idx)) {
          ok = false;
          break;
        }
        tape[static_cast<std::size_t>(idx)] = static_cast<std::uint8_t>(arg);
        min_touched = std::min(min_touched, idx);
        max_touched = std::max(max_touched, idx);
        ++cur;
        break;
      }
      case Op::Move:
        ptr += arg;
        if (!in_bounds(ptr)) {
          ok = false;
          break;
        }
        min_touched = std::min(min_touched, ptr);
        max_touched = std::max(max_touched, ptr);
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
          auto &dcell = tape[static_cast<std::size_t>(dst)];
          dcell = static_cast<std::uint8_t>(
              dcell + static_cast<unsigned int>(mod256(arg)) * sval);
          min_touched = std::min({min_touched, src, dst});
          max_touched = std::max({max_touched, src, dst});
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
          auto &dcell = tape[static_cast<std::size_t>(dst)];
          dcell = static_cast<std::uint8_t>(
              dcell + static_cast<unsigned int>(mod256(arg)) * sval);
          tape[static_cast<std::size_t>(src)] = 0;
          min_touched = std::min({min_touched, src, dst});
          max_touched = std::max({max_touched, src, dst});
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
        auto &dcell = tape[static_cast<std::size_t>(dst)];
        dcell = static_cast<std::uint8_t>(
            dcell + static_cast<unsigned int>(mod256(arg)) * av * bv);
        min_touched = std::min({min_touched, a, b, dst});
        max_touched = std::max({max_touched, a, b, dst});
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
        if (!in_bounds(ptr)) {
          ok = false;
          break;
        }
        min_touched = std::min(min_touched, ptr);
        max_touched = std::max(max_touched, ptr);
        if (tape[static_cast<std::size_t>(ptr)] != 0) {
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
          if (!in_bounds(ptr) || ++steps > MAX_PRE_STEPS) {
            ok = false;
            break;
          }
        }
        if (ok) {
          min_touched = std::min(min_touched, ptr);
          max_touched = std::max(max_touched, ptr);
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
      std::memset(tape.data() + min_touched, 0,
                  static_cast<std::size_t>(max_touched - min_touched + 1));
      std::memcpy(tape.data() + saved_min, saved_tape.data() + saved_min,
                  copy_len);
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
      auto &[op, arg, off, off2, off3] = result[i];
      if (op == Op::Add || op == Op::Set) {
        if (off == pending) {
          arg = mod256(arg + delta);
          if (op == Op::Add && arg == 0) {
            result.erase(result.begin() + static_cast<std::ptrdiff_t>(i));
          }
          return;
        }
      } else if (op == Op::MulAdd || op == Op::MulAddClear) {
        if (off == pending || off2 == pending) {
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
        const Op op = result[k].op;
        if (op == Op::Move || op == Op::Scan || op == Op::MoveJnz) {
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
        // Любой внутренний Move/Scan/MoveJnz уже привёл loop.base к 0.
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

  return pre_evaluate(result);
}

} // namespace bf
