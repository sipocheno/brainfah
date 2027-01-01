export module bf.ir;

export import :types;

import std;
import bf.config;
import :passes;
import :preeval;

namespace {

using namespace bf;
using namespace bf::detail;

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
    } else if (op == Op::MulAdd || op == Op::MulAddClear || op == Op::ShrAdd ||
               op == Op::AndAdd) {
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
// Add/Set/MulAdd/MulAddClear (константными MulCells и инволюциями периода 2
// вида t' = c - t при шаге счётчика -1).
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
  std::set<int> invs;
  for (const auto &[cell, e] : g) {
    if (cell == base) {
      continue;
    }
    if (e.coef.size() == 1 && e.coef.begin()->first == cell &&
        e.coef.begin()->second == 255) {
      invs.insert(cell);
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
  if (!invs.empty() && d != 255) {
    return false;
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
      if (invs.contains(z)) {
        if (const int k = mod256(a * g.at(z).c); k != 0) {
          tail.push_back({.op = Op::ShrAdd,
                          .flags = 1U,
                          .arg = k,
                          .off = base,
                          .off2 = y});
        }
      } else {
        if (const int k = mod256(nf * a); k != 0) {
          tail.push_back({.op = Op::MulCells,
                          .arg = k,
                          .off = base,
                          .off2 = y,
                          .off3 = z});
        }
      }
    }
  }

  std::size_t if_odd_rel = kNoIdx;
  std::size_t end_odd_rel = kNoIdx;
  if (!invs.empty()) {
    if_odd_rel = tail.size();
    tail.push_back({.op = Op::IfOdd, .off = base});
    for (const int y : acc) {
      for (const auto &[z, a] : g.at(y).coef) {
        if (z != y && invs.contains(z)) {
          tail.push_back({.op = Op::MulAdd, .arg = a, .off = z, .off2 = y});
        }
      }
    }
    for (const int t : invs) {
      tail.push_back({.op = Op::MulAdd, .arg = 254, .off = t, .off2 = t});
      if (const int ct = g.at(t).c; ct != 0) {
        tail.push_back({.op = Op::Add, .arg = ct, .off = t});
      }
    }
    end_odd_rel = tail.size();
    tail.push_back({.op = Op::EndIf, .flags = 0, .off = base});
    tail.push_back({.op = Op::Set, .arg = 0, .off = base});
  } else if (!tail.empty() && tail.back().op == Op::MulAdd &&
             tail.back().off == base && tail.back().off2 != base) {
    tail.back().op = Op::MulAddClear;
  } else {
    tail.push_back({.op = Op::Set, .arg = 0, .off = base});
  }

  const auto patch_odd = [&](const std::size_t base_idx) {
    if (if_odd_rel != kNoIdx) {
      code[base_idx + if_odd_rel].arg = to_i32(base_idx + end_odd_rel);
      code[base_idx + end_odd_rel].arg = to_i32(base_idx + if_odd_rel);
    }
  };

  if (known.empty()) {
    if (invs.empty() && tail.size() <= 4) {
      code.erase(code.begin() + static_cast<std::ptrdiff_t>(open), code.end());
      code.insert(code.end(), tail.begin(), tail.end());
    } else {
      code.erase(code.begin() + static_cast<std::ptrdiff_t>(open + 1),
                 code.end());
      code[open].op = Op::IfNonZero;
      const std::size_t base_idx = code.size();
      code.insert(code.end(), tail.begin(), tail.end());
      patch_odd(base_idx);
      code.push_back({.op = Op::EndIf,
                      .flags = kEndIfPostZero,
                      .arg = to_i32(open),
                      .off = base});
      code[open].arg = to_i32(code.size() - 1);
    }
    return true;
  }

  code[open].op = Op::IfNonZero;
  const std::size_t base_idx = code.size();
  code.insert(code.end(), tail.begin(), tail.end());
  patch_odd(base_idx);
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
    if (ins.op == Op::JumpIfZero || is_if_op(ins.op)) {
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
    case Op::ShrAdd:
    case Op::AndAdd:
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
    case Op::IfGe:
    case Op::IfOdd:
    case Op::Else:
    case Op::Move:
    case Op::In:
    case Op::Halt:
      return -1;
    }
  }
  return (at_top_level && !has_moved) ? 0 : -1;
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
      } else if (op == Op::MulAdd || op == Op::MulAddClear ||
                 op == Op::ShrAdd || op == Op::AndAdd) {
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
  if (prog.code.size() > 1 && fuse_strided_loops(prog.code)) {
    optimize_ir_passes(prog.code, true);
  }
  return prog;
}

} // namespace bf
