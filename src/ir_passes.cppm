export module bf.ir:passes;

import std;
import :types;

namespace {

using namespace bf;
using namespace bf::detail;

[[nodiscard]] constexpr bool ir_equal(const Ir &a, const Ir &b) noexcept {
  return a.op == b.op && a.flags == b.flags && a.arg == b.arg &&
         a.off == b.off && a.off2 == b.off2 && a.off3 == b.off3 &&
         a.off4 == b.off4;
}

[[nodiscard]] constexpr bool is_pure_arith(const Op op) noexcept {
  return op == Op::Add || op == Op::Set || op == Op::MulAdd ||
         op == Op::MulAddClear || op == Op::MulCells || op == Op::ShrAdd ||
         op == Op::AndAdd;
}

// Символьное упрощение линейного блока (Add / Set / MulAdd / MulAddClear).
// Устраняет промежуточные буферы и тождественные копирования без временных
// ячеек (топологическая сортировка зависимостей).
[[nodiscard]] bool simplify_linear_block(const std::vector<Ir> &body,
                                         std::vector<Ir> &simplified) {
  if (body.size() < 2 || body.size() > 128) {
    return false;
  }

  struct LinExpr {
    std::map<int, int> coef;
    int c{0};
  };

  std::map<int, LinExpr> env;
  const auto get = [&env](const int cell) -> LinExpr & {
    auto [it, inserted] = env.try_emplace(cell);
    if (inserted) {
      it->second.coef[cell] = 1;
    }
    return it->second;
  };

  for (const Ir &ins : body) {
    switch (ins.op) {
    case Op::Add: {
      LinExpr &e = get(ins.off);
      e.c = mod256(e.c + ins.arg);
      break;
    }
    case Op::Set:
      env[ins.off] = LinExpr{.coef = {}, .c = mod256(ins.arg)};
      break;
    case Op::MulAdd:
    case Op::MulAddClear: {
      const LinExpr src = get(ins.off);
      LinExpr &dst = get(ins.off2);
      const int k = mod256(ins.arg);
      if (k != 0) {
        for (const auto &[var, a] : src.coef) {
          const int nv = mod256(dst.coef[var] + k * a);
          if (nv == 0) {
            dst.coef.erase(var);
          } else {
            dst.coef[var] = nv;
          }
        }
        dst.c = mod256(dst.c + k * src.c);
      }
      if (ins.op == Op::MulAddClear) {
        env[ins.off] = LinExpr{.coef = {}, .c = 0};
      }
      break;
    }
    default:
      return false;
    }
  }

  std::vector<int> modified;
  std::unordered_set<int> mod_set;
  for (const auto &[cell, e] : env) {
    if (e.c == 0 && e.coef.size() == 1 && e.coef.begin()->first == cell &&
        e.coef.begin()->second == 1) {
      continue;
    }
    const auto self_it = e.coef.find(cell);
    const int self_c = (self_it == e.coef.end()) ? 0 : self_it->second;
    if (self_c != 0 && self_c != 1) {
      return false;
    }
    modified.push_back(cell);
    mod_set.insert(cell);
  }

  if (modified.empty()) {
    simplified.clear();
    return true;
  }

  // Топологическая сортировка: если x читает y (y != x, y в modified),
  // то x должен быть записан ДО y.
  std::unordered_map<int, std::vector<int>> adj;
  std::unordered_map<int, int> indeg;
  for (const int x : modified) {
    indeg[x] = 0;
  }
  for (const int x : modified) {
    for (const auto &[y, a] : env.at(x).coef) {
      (void)a;
      if (y != x && mod_set.contains(y)) {
        adj[x].push_back(y);
        ++indeg[y];
      }
    }
  }

  std::vector<int> ready;
  for (const int x : modified) {
    if (indeg[x] == 0) {
      ready.push_back(x);
    }
  }
  std::vector<int> order;
  order.reserve(modified.size());
  while (!ready.empty()) {
    const int u = ready.back();
    ready.pop_back();
    order.push_back(u);
    if (const auto it = adj.find(u); it != adj.end()) {
      for (const int v : it->second) {
        if (--indeg[v] == 0) {
          ready.push_back(v);
        }
      }
    }
  }
  if (order.size() != modified.size()) {
    return false;
  }

  std::vector<Ir> out;
  out.reserve(body.size());
  for (const int x : order) {
    const LinExpr &e = env.at(x);
    const bool has_self = e.coef.contains(x);
    if (!has_self) {
      out.push_back({.op = Op::Set, .arg = e.c, .off = x});
    } else if (e.c != 0) {
      out.push_back({.op = Op::Add, .arg = e.c, .off = x});
    }
    for (const auto &[y, k] : e.coef) {
      if (y != x) {
        out.push_back({.op = Op::MulAdd, .arg = k, .off = y, .off2 = x});
      }
    }
  }

  // Свёртка пар `MulAdd(y -> dst)` ... `Set(y, 0)` в `MulAddClear`.
  for (std::size_t idx = 0; idx < out.size(); ++idx) {
    if (out[idx].op != Op::Set || out[idx].arg != 0) {
      continue;
    }
    const int y = out[idx].off;
    for (std::size_t prev = idx; prev-- > 0;) {
      if (out[prev].op == Op::MulAdd && out[prev].off == y &&
          out[prev].off2 != y) {
        out[prev].op = Op::MulAddClear;
        out.erase(out.begin() + static_cast<std::ptrdiff_t>(idx));
        --idx;
        break;
      }
      if (ins_touches_cell(out[prev], y)) {
        break;
      }
    }
  }

  if (out.size() >= body.size()) {
    return false;
  }
  simplified = std::move(out);
  return true;
}

// Проход 1: пропагация констант и известных нулей (O(N)).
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
    std::uint8_t orig_flags{0};
    int cond_off{0};
    bool has_snapshot{false};
    bool saved_all_zero{false};
    std::unordered_map<int, int> saved_known{};
    std::vector<int> written{};
    bool moves_p{false};
  };

  struct LoopFrame {
    bool has_snapshot{false};
    bool saved_all_zero{false};
    std::unordered_map<int, int> saved_known{};
    bool moves_p{false};
  };

  std::vector<IfFrame> if_stack;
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
    case Op::ShrAdd:
    case Op::AndAdd: {
      const int factor = mod256(ins.arg);
      const int sv = lookup(ins.off);
      if (factor == 0 || (ins.op == Op::AndAdd && ins.flags == 0U)) {
        changed = true;
        break;
      }
      if (sv >= 0) {
        const int part = (ins.op == Op::ShrAdd)
                             ? ((sv >> ins.flags) & 0xFF)
                             : (sv & static_cast<int>(ins.flags));
        const int prod = mod256(part * factor);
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
      out.push_back(ins);
      invalidate(ins.off2);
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
      const int nv = lookup(ins.off);
      if (nv == 0) {
        changed = true;
        break;
      }
      const bool has_r = divmod_has_r(ins.flags);
      const bool has_q = divmod_has_q(ins.flags);
      const bool is_const = divmod_is_const(ins.flags);
      const int cv = lookup(ins.off2);
      const int rv = (has_r || !is_const) ? lookup(ins.off3) : 0;
      const int qv = has_q ? lookup(ins.off4) : 0;
      if (nv > 0 && cv >= 0 && rv >= 0 && qv >= 0) {
        const DivModResult res = eval_divmod_u8(
            static_cast<std::uint8_t>(nv), static_cast<std::uint8_t>(cv),
            static_cast<std::uint8_t>(rv), static_cast<std::uint8_t>(qv),
            ins.flags, ins.arg);
        const auto emit_set = [&](const int off, const std::uint8_t val) {
          const int iv = static_cast<int>(val);
          if (lookup(off) != iv) {
            out.push_back({.op = Op::Set, .arg = iv, .off = off});
            set_known(off, iv);
          }
        };
        emit_set(ins.off, res.n);
        emit_set(ins.off2, res.c);
        if (has_r) {
          emit_set(ins.off3, res.r);
        }
        if (has_q) {
          emit_set(ins.off4, res.q);
        }
        changed = true;
        break;
      }
      out.push_back(ins);
      set_known(ins.off, 0);
      invalidate(ins.off2);
      if (has_r) {
        invalidate(ins.off3);
      }
      if (has_q) {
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
    case Op::IfZero:
    case Op::IfGe:
    case Op::IfOdd: {
      const auto mid = static_cast<std::size_t>(ins.arg);
      const bool has_else = code[mid].op == Op::Else;
      const std::size_t end_idx =
          has_else ? static_cast<std::size_t>(code[mid].arg) : mid;
      const int kv = lookup(ins.off);

      const bool always_true = (ins.op == Op::IfGe && ins.flags == 0U);
      if (always_true || kv >= 0) {
        bool take_then = true;
        if (!always_true) {
          if (ins.op == Op::IfNonZero) {
            take_then = (kv != 0);
          } else if (ins.op == Op::IfZero) {
            take_then = (kv == 0);
          } else if (ins.op == Op::IfGe) {
            take_then = (kv >= static_cast<int>(ins.flags));
          } else {
            take_then = ((kv & 1) != 0);
          }
        }
        changed = true;
        if (take_then) {
          if_stack.push_back({.keep = IfKeep::OnlyThen,
                              .orig_op = ins.op,
                              .orig_flags = ins.flags,
                              .cond_off = ins.off});
        } else if (has_else) {
          if_stack.push_back({.keep = IfKeep::OnlyElse,
                              .orig_op = ins.op,
                              .orig_flags = ins.flags,
                              .cond_off = ins.off});
          i = mid;
        } else {
          i = end_idx;
        }
        break;
      }

      IfFrame fr;
      fr.keep = IfKeep::Both;
      fr.orig_op = ins.op;
      fr.orig_flags = ins.flags;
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
      } else if (ins.op == Op::IfGe && ins.flags == 255U) {
        set_known(ins.off, 255);
      }
      break;
    }
    case Op::Else: {
      IfFrame &fr = if_stack.back();
      if (fr.keep == IfKeep::OnlyThen) {
        i = static_cast<std::size_t>(ins.arg);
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
      if (fr.orig_op == Op::IfNonZero ||
          (fr.orig_op == Op::IfGe && fr.orig_flags == 1U)) {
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

// Проход 2: свёртка флаговых ветвлений BF в IfNonZero/Else/EndIf или IfZero
// за один линейный проход O(N).
[[nodiscard]] bool fold_flag_branches(std::vector<Ir> &code) {
  std::vector<Ir> out;
  out.reserve(code.size());
  bool changed = false;

  for (std::size_t i = 0; i < code.size(); ++i) {
    if (code[i].op != Op::IfNonZero || i + 2 >= code.size()) {
      out.push_back(code[i]);
      continue;
    }
    const auto end1 = static_cast<std::size_t>(code[i].arg);
    if (code[end1].op != Op::EndIf) {
      out.push_back(code[i]);
      continue;
    }
    const std::size_t if2 = end1 + 1;
    if (if2 >= code.size() || code[if2].op != Op::IfNonZero) {
      out.push_back(code[i]);
      continue;
    }
    const auto end2 = static_cast<std::size_t>(code[if2].arg);
    if (code[end2].op != Op::EndIf) {
      out.push_back(code[i]);
      continue;
    }

    const int x = code[i].off;
    const int f = code[if2].off;
    if (x == f) {
      out.push_back(code[i]);
      continue;
    }

    std::size_t set_out_idx = kNoIdx;
    int c_val = 0;
    const std::size_t min_scan = (out.size() > 16) ? (out.size() - 16) : 0;
    for (std::size_t s = out.size(); s-- > min_scan;) {
      const Ir &prev = out[s];
      if (prev.op == Op::Set && prev.off == f) {
        if (mod256(prev.arg) != 0) {
          set_out_idx = s;
          c_val = mod256(prev.arg);
        }
        break;
      }
      if (!is_pure_arith(prev.op) && prev.op != Op::Out) {
        break;
      }
      if (ins_touches_cell(prev, f)) {
        break;
      }
    }
    if (set_out_idx == kNoIdx) {
      out.push_back(code[i]);
      continue;
    }

    const int neg_c = mod256(-c_val);
    const auto is_flag_clear = [f, neg_c](const Ir &ins) noexcept -> bool {
      return (ins.op == Op::Set && ins.off == f && mod256(ins.arg) == 0) ||
             (ins.op == Op::Add && ins.off == f && mod256(ins.arg) == neg_c);
    };

    std::size_t clear_a = kNoIdx;
    bool ok_a = true;
    int d = 0;
    for (std::size_t k = i + 1; k < end1; ++k) {
      const Ir &ins = code[k];
      if (ins_moves_p(ins.op)) {
        ok_a = false;
        break;
      }
      if (ins.op == Op::JumpIfZero || is_if_op(ins.op)) {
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
      out.push_back(code[i]);
      continue;
    }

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
      if (ins.op == Op::JumpIfZero || is_if_op(ins.op)) {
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
      out.push_back(code[i]);
      continue;
    }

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
    out[set_out_idx] = Ir{.op = Op::Set, .arg = 0, .off = f};

    if (a_body.empty() && b_body.empty()) {
      // Оба тела пусты.
    } else if (a_body.empty()) {
      out.push_back({.op = Op::IfZero, .off = x});
      out.insert(out.end(), b_body.begin(), b_body.end());
      out.push_back({.op = Op::EndIf, .flags = 0, .off = x});
    } else if (b_body.empty()) {
      out.push_back({.op = Op::IfNonZero, .off = x});
      out.insert(out.end(), a_body.begin(), a_body.end());
      out.push_back({.op = Op::EndIf, .flags = orig_post_zero, .off = x});
    } else {
      const std::uint8_t post_z = (!b_writes_x) ? orig_post_zero : 0U;
      out.push_back({.op = Op::IfNonZero, .off = x});
      out.insert(out.end(), a_body.begin(), a_body.end());
      out.push_back({.op = Op::Else});
      out.insert(out.end(), b_body.begin(), b_body.end());
      out.push_back({.op = Op::EndIf, .flags = post_z, .off = x});
    }

    i = end2;
    changed = true;
  }

  if (changed) {
    code = std::move(out);
    relink_branches(code);
  }
  return changed;
}

// Проход 3: свёртка вложенных лестниц декрементов/инкрементов:
//  - период 1 со сдвигом -1 (IfGe(x, K)) с выносом общего хвоста (включая
//    перестановку мимо непересекающихся чистых операций);
//  - период 1 со сдвигом +1 (переполнение до 0, IfGe(x, 256 - levels));
//  - период 2 со сдвигом -1 (чередующиеся step_a / step_b -> ShrAdd + AndAdd).
[[nodiscard]] bool fold_decrement_ladders(std::vector<Ir> &code) {
  std::vector<Ir> out;
  out.reserve(code.size());
  bool changed = false;

  for (std::size_t i = 0; i < code.size(); ++i) {
    if (code[i].op != Op::IfNonZero) {
      out.push_back(code[i]);
      continue;
    }
    const auto end_i = static_cast<std::size_t>(code[i].arg);
    if (code[end_i].op != Op::EndIf) {
      out.push_back(code[i]);
      continue;
    }

    const int x = code[i].off;
    std::size_t cur_open = i;
    std::size_t cur_end = end_i;
    std::vector<std::map<int, int>> all_steps;
    int x_step = 0; // 255 (-1) или 1 (+1)

    while (all_steps.size() < 254) {
      std::size_t p = cur_open + 1;
      std::map<int, int> cur_deltas;
      while (p < cur_end && code[p].op == Op::Add) {
        cur_deltas[code[p].off] = mod256(cur_deltas[code[p].off] + code[p].arg);
        ++p;
      }
      for (auto it = cur_deltas.begin(); it != cur_deltas.end();) {
        if (it->second == 0) {
          it = cur_deltas.erase(it);
        } else {
          ++it;
        }
      }
      if (p >= cur_end || code[p].op != Op::IfNonZero || code[p].off != x) {
        break;
      }
      const auto inner_end = static_cast<std::size_t>(code[p].arg);
      if (code[inner_end].op != Op::EndIf || inner_end + 1 != cur_end) {
        break;
      }
      const auto it_x = cur_deltas.find(x);
      if (it_x == cur_deltas.end() ||
          (it_x->second != 255 && it_x->second != 1)) {
        break;
      }
      if (all_steps.empty()) {
        x_step = it_x->second;
      } else if (it_x->second != x_step) {
        break;
      }

      // Проверяем период 1 или период 2 (период 2 поддерживаем при
      // x_step==255).
      const std::size_t idx = all_steps.size();
      if (idx >= 2) {
        if (x_step == 1) {
          if (cur_deltas != all_steps[0]) {
            break;
          }
        } else {
          if (cur_deltas != all_steps[idx % 2]) {
            break;
          }
        }
      } else if (idx == 1 && x_step == 1 && cur_deltas != all_steps[0]) {
        break;
      }

      all_steps.push_back(std::move(cur_deltas));
      cur_open = p;
      cur_end = inner_end;
    }

    const int levels = static_cast<int>(all_steps.size());
    if (levels < 2) {
      out.push_back(code[i]);
      continue;
    }

    const bool is_period2 = (x_step == 255 && all_steps[0] != all_steps[1]);
    if (is_period2 && levels < 3) {
      out.push_back(code[i]);
      continue;
    }

    // Проверка безопасности guard-страниц для периода 2: все ячейки step_b
    // должны лежать в [min(step_a), max(step_a)], уже разыменованном при x==1.
    if (is_period2) {
      const int min_a = all_steps[0].begin()->first;
      const int max_a = all_steps[0].rbegin()->first;
      bool guard_ok = true;
      for (const auto &[cell, d] : all_steps[1]) {
        (void)d;
        if (cell < min_a || cell > max_a) {
          guard_ok = false;
          break;
        }
      }
      if (!guard_ok) {
        out.push_back(code[i]);
        continue;
      }
    }

    // Суммарные дельты перед входом в лист + ведущие Add-операции листа.
    std::map<int, int> lead_deltas;
    if (!is_period2) {
      for (const auto &[cell, delta] : all_steps[0]) {
        lead_deltas[cell] = mod256(levels * delta);
      }
    } else {
      const int n_a = (levels + 1) / 2;
      const int n_b = levels / 2;
      for (const auto &[cell, delta] : all_steps[0]) {
        lead_deltas[cell] = mod256(lead_deltas[cell] + n_a * delta);
      }
      for (const auto &[cell, delta] : all_steps[1]) {
        lead_deltas[cell] = mod256(lead_deltas[cell] + n_b * delta);
      }
    }

    std::size_t leaf_rest = cur_open + 1;
    while (leaf_rest < cur_end && code[leaf_rest].op == Op::Add) {
      lead_deltas[code[leaf_rest].off] =
          mod256(lead_deltas[code[leaf_rest].off] + code[leaf_rest].arg);
      ++leaf_rest;
    }

    std::vector<Ir> leaf_body;
    leaf_body.reserve(lead_deltas.size() + (cur_end - leaf_rest));
    for (const auto &[cell, delta] : lead_deltas) {
      if (delta != 0) {
        leaf_body.push_back({.op = Op::Add, .arg = delta, .off = cell});
      }
    }
    bool leaf_moves = false;
    for (std::size_t k = leaf_rest; k < cur_end; ++k) {
      if (ins_moves_p(code[k].op)) {
        leaf_moves = true;
      }
      leaf_body.push_back(code[k]);
    }

    // Случай инкрементной лестницы (x_step == +1):
    // При x >= 256 - levels выполняется (256 - x) шагов -> MulAdd(-delta) +
    // Set(x, 0); при 1 <= x < 256 - levels выполняется leaf_body.
    if (x_step == 1) {
      const int k_thresh = 256 - levels; // 2..254
      std::vector<Ir> stop_body;
      for (const auto &[cell, delta] : all_steps[0]) {
        if (cell != x && delta != 0) {
          stop_body.push_back({.op = Op::MulAdd,
                               .arg = mod256(-delta),
                               .off = x,
                               .off2 = cell});
        }
      }
      if (!stop_body.empty()) {
        stop_body.back().op = Op::MulAddClear;
      } else {
        stop_body.push_back({.op = Op::Set, .arg = 0, .off = x});
      }

      const std::uint8_t outer_post_zero =
          (!leaf_moves && (code[cur_end].flags & kEndIfPostZero) != 0)
              ? kEndIfPostZero
              : 0U;
      out.push_back({.op = Op::IfNonZero, .off = x});
      out.push_back({.op = Op::IfGe,
                     .flags = static_cast<std::uint8_t>(k_thresh),
                     .off = x});
      out.insert(out.end(), stop_body.begin(), stop_body.end());
      out.push_back({.op = Op::Else});
      out.insert(out.end(), leaf_body.begin(), leaf_body.end());
      out.push_back({.op = Op::EndIf, .flags = 0, .off = x});
      out.push_back({.op = Op::EndIf, .flags = outer_post_zero, .off = x});

      i = end_i;
      changed = true;
      continue;
    }

    // Декрементная лестница (x_step == 255), период 1 или период 2.
    const int k_thresh = levels + 1; // 3..255
    std::vector<Ir> short_body;
    if (!is_period2) {
      for (const auto &[cell, delta] : all_steps[0]) {
        if (cell != x && delta != 0) {
          short_body.push_back(
              {.op = Op::MulAdd, .arg = delta, .off = x, .off2 = cell});
        }
      }
      if (!short_body.empty()) {
        short_body.back().op = Op::MulAddClear;
      } else {
        short_body.push_back({.op = Op::Set, .arg = 0, .off = x});
      }
    } else {
      std::map<int, int> pair_deltas;
      for (const auto &[cell, delta] : all_steps[0]) {
        if (cell != x) {
          pair_deltas[cell] = mod256(pair_deltas[cell] + delta);
        }
      }
      for (const auto &[cell, delta] : all_steps[1]) {
        if (cell != x) {
          pair_deltas[cell] = mod256(pair_deltas[cell] + delta);
        }
      }
      for (const auto &[cell, delta] : pair_deltas) {
        if (delta != 0) {
          short_body.push_back({.op = Op::ShrAdd,
                                .flags = 1U,
                                .arg = delta,
                                .off = x,
                                .off2 = cell});
        }
      }
      for (const auto &[cell, delta] : all_steps[0]) {
        if (cell != x && delta != 0) {
          short_body.push_back({.op = Op::AndAdd,
                                .flags = 1U,
                                .arg = delta,
                                .off = x,
                                .off2 = cell});
        }
      }
      short_body.push_back({.op = Op::Set, .arg = 0, .off = x});
    }

    // Проверяем вынос общего хвоста short_body из leaf_body (допускается
    // наличие независимых чистых операций после short_body, например
    // `p[17] += 255u` после `p[8] += p[7]; p[7] = 0`).
    std::size_t match_pos = kNoIdx;
    if (!is_period2 && leaf_body.size() >= short_body.size()) {
      std::unordered_set<int> short_cells;
      for (const Ir &si : short_body) {
        short_cells.insert(si.off);
        if (si.op == Op::MulAdd || si.op == Op::MulAddClear) {
          short_cells.insert(si.off2);
        }
      }
      for (std::size_t pos = leaf_body.size() - short_body.size() + 1;
           pos-- > 0;) {
        bool eq = true;
        for (std::size_t k = 0; k < short_body.size(); ++k) {
          if (!ir_equal(leaf_body[pos + k], short_body[k])) {
            eq = false;
            break;
          }
        }
        if (!eq) {
          continue;
        }
        bool tail_disjoint = true;
        for (std::size_t k = pos + short_body.size(); k < leaf_body.size();
             ++k) {
          if (!is_pure_arith(leaf_body[k].op)) {
            tail_disjoint = false;
            break;
          }
          for (const int sc : short_cells) {
            if (ins_touches_cell(leaf_body[k], sc)) {
              tail_disjoint = false;
              break;
            }
          }
          if (!tail_disjoint) {
            break;
          }
        }
        if (tail_disjoint) {
          match_pos = pos;
          break;
        }
      }
    }

    out.push_back({.op = Op::IfNonZero, .off = x});
    if (match_pos != kNoIdx) {
      std::vector<Ir> ge_only;
      ge_only.reserve(leaf_body.size() - short_body.size());
      for (std::size_t k = 0; k < match_pos; ++k) {
        ge_only.push_back(leaf_body[k]);
      }
      for (std::size_t k = match_pos + short_body.size(); k < leaf_body.size();
           ++k) {
        ge_only.push_back(leaf_body[k]);
      }
      if (!ge_only.empty()) {
        out.push_back({.op = Op::IfGe,
                       .flags = static_cast<std::uint8_t>(k_thresh),
                       .off = x});
        out.insert(out.end(), ge_only.begin(), ge_only.end());
        out.push_back({.op = Op::EndIf, .flags = 0, .off = x});
      }
      out.insert(out.end(), short_body.begin(), short_body.end());
      out.push_back({.op = Op::EndIf, .flags = kEndIfPostZero, .off = x});
    } else {
      const std::uint8_t outer_post_zero =
          (!leaf_moves && (code[cur_end].flags & kEndIfPostZero) != 0)
              ? kEndIfPostZero
              : 0U;
      out.push_back({.op = Op::IfGe,
                     .flags = static_cast<std::uint8_t>(k_thresh),
                     .off = x});
      out.insert(out.end(), leaf_body.begin(), leaf_body.end());
      out.push_back({.op = Op::Else});
      out.insert(out.end(), short_body.begin(), short_body.end());
      out.push_back({.op = Op::EndIf, .flags = 0, .off = x});
      out.push_back({.op = Op::EndIf, .flags = outer_post_zero, .off = x});
    }

    i = end_i;
    changed = true;
  }

  if (changed) {
    code = std::move(out);
    relink_branches(code);
  }
  return changed;
}

// Проход 4: распознавание канонических циклов DivMod (константный и переменный
// делитель) за один линейный проход O(N).
[[nodiscard]] bool recognize_divmod(std::vector<Ir> &code) {
  std::vector<Ir> out;
  out.reserve(code.size());
  bool changed = false;

  for (std::size_t i = 0; i < code.size(); ++i) {
    if (code[i].op != Op::JumpIfZero) {
      out.push_back(code[i]);
      continue;
    }
    const auto end_idx = static_cast<std::size_t>(code[i].arg);
    if (code[end_idx].op != Op::JumpIfNotZero) {
      out.push_back(code[i]);
      continue;
    }
    const int n_cell = code[i].off;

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
      out.push_back(code[i]);
      continue;
    }

    const int c_cell = code[ifz_idx].off;
    if (c_cell == n_cell) {
      out.push_back(code[i]);
      continue;
    }

    const int n_delta =
        mod256((pre_adds.contains(n_cell) ? pre_adds[n_cell] : 0) +
               (post_adds.contains(n_cell) ? post_adds[n_cell] : 0));
    const int c_pre = pre_adds.contains(c_cell) ? pre_adds[c_cell] : 0;
    const int c_post = post_adds.contains(c_cell) ? post_adds[c_cell] : 0;
    if (n_delta != 255 || c_pre != 255 || c_post != 0) {
      out.push_back(code[i]);
      continue;
    }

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
      out.push_back(code[i]);
      continue;
    }
    if (has_q && q_step == 0) {
      has_q = false;
    }
    if (has_r && has_q && r_cell == q_cell) {
      out.push_back(code[i]);
      continue;
    }
    if (inner_touched.contains(n_cell)) {
      out.push_back(code[i]);
      continue;
    }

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
      out.push_back(code[i]);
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

    out.insert(out.end(), repl.begin(), repl.end());
    i = end_idx;
    changed = true;
  }

  if (changed) {
    code = std::move(out);
    relink_branches(code);
  }
  return changed;
}

// Проход 5: удаление мёртвых записей внутри базовых блоков и упрощение пустых
// Else-веток за O(N).
[[nodiscard]] bool dead_store_elim(std::vector<Ir> &code) {
  bool changed = false;

  {
    std::vector<std::uint8_t> keep_else(code.size(), 1U);
    bool branch_changed = false;
    for (std::size_t i = 0; i + 2 < code.size(); ++i) {
      if (!is_if_op(code[i].op)) {
        continue;
      }
      const auto mid = static_cast<std::size_t>(code[i].arg);
      if (code[mid].op != Op::Else) {
        continue;
      }
      const auto end_idx = static_cast<std::size_t>(code[mid].arg);
      if (mid == i + 1 &&
          (code[i].op == Op::IfNonZero || code[i].op == Op::IfZero)) {
        code[i].op = (code[i].op == Op::IfNonZero) ? Op::IfZero : Op::IfNonZero;
        code[end_idx].flags = 0;
        keep_else[mid] = 0U;
        branch_changed = true;
      } else if (end_idx == mid + 1) {
        keep_else[mid] = 0U;
        branch_changed = true;
      }
    }
    if (branch_changed) {
      std::vector<Ir> compact;
      compact.reserve(code.size());
      for (std::size_t i = 0; i < code.size(); ++i) {
        if (keep_else[i] != 0U) {
          compact.push_back(code[i]);
        }
      }
      code = std::move(compact);
      relink_branches(code);
      changed = true;
    }
  }

  std::unordered_set<int> dead;
  std::vector<std::uint8_t> keep(code.size(), 1U);
  bool store_changed = false;

  for (std::size_t i = code.size(); i-- > 0;) {
    Ir &ins = code[i];
    switch (ins.op) {
    case Op::Set:
      if (dead.contains(ins.off)) {
        keep[i] = 0U;
        store_changed = true;
      } else {
        dead.insert(ins.off);
      }
      break;
    case Op::Add:
      if (dead.contains(ins.off)) {
        keep[i] = 0U;
        store_changed = true;
      }
      break;
    case Op::In:
      dead.insert(ins.off);
      break;
    case Op::Out:
      dead.erase(ins.off);
      break;
    case Op::MulAdd:
    case Op::ShrAdd:
    case Op::AndAdd:
      if (dead.contains(ins.off2)) {
        keep[i] = 0U;
        store_changed = true;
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
        store_changed = true;
      } else if (dst_dead) {
        ins = Ir{.op = Op::Set, .arg = 0, .off = ins.off};
        dead.insert(ins.off);
        store_changed = true;
      } else if (src_dead && ins.off != ins.off2) {
        ins.op = Op::MulAdd;
        dead.erase(ins.off);
        dead.erase(ins.off2);
        store_changed = true;
      } else {
        dead.erase(ins.off);
        dead.erase(ins.off2);
      }
      break;
    }
    case Op::MulCells:
      if (dead.contains(ins.off2)) {
        keep[i] = 0U;
        store_changed = true;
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

  if (store_changed) {
    std::vector<Ir> out;
    out.reserve(code.size());
    for (std::size_t i = 0; i < code.size(); ++i) {
      if (keep[i] != 0U) {
        out.push_back(code[i]);
      }
    }
    code = std::move(out);
    relink_branches(code);
    changed = true;
  }
  return changed;
}

// Проверяет, что цикл code[open..close] — чистый элементно-локальный
// strided-цикл `while (p[0]) { body; p += s; }` без записи в p[0], I/O и
// внутренних циклов. Записывает диапазон обращений [min_off, max_off].
[[nodiscard]] bool inspect_local_strided(const std::vector<Ir> &code,
                                         const std::size_t open, int &stride,
                                         int &min_off, int &max_off) noexcept {
  if (open >= code.size() || code[open].op != Op::JumpIfZero ||
      code[open].off != 0) {
    return false;
  }
  const auto close = static_cast<std::size_t>(code[open].arg);
  if (close >= code.size() || code[close].op != Op::MoveJnz ||
      code[close].off != 0 || code[close].off2 == 0) {
    return false;
  }
  const int s = code[close].off2;
  const std::int64_t abs_s = std::llabs(static_cast<std::int64_t>(s));
  if (abs_s < 2 || abs_s > 4096) {
    return false;
  }

  int lo = 0;
  int hi = 0;
  const auto note = [&](const int off) noexcept {
    lo = std::min(lo, off);
    hi = std::max(hi, off);
  };

  for (std::size_t k = open + 1; k < close; ++k) {
    const Ir &ins = code[k];
    if (ins_writes_cell(ins, 0)) {
      return false;
    }
    switch (ins.op) {
    case Op::Add:
    case Op::Set:
      note(ins.off);
      break;
    case Op::MulAdd:
    case Op::MulAddClear:
    case Op::ShrAdd:
    case Op::AndAdd:
      note(ins.off);
      note(ins.off2);
      break;
    case Op::MulCells:
      note(ins.off);
      note(ins.off2);
      note(ins.off3);
      break;
    case Op::DivMod:
      note(ins.off);
      note(ins.off2);
      if (divmod_has_r(ins.flags)) {
        note(ins.off3);
      }
      if (divmod_has_q(ins.flags)) {
        note(ins.off4);
      }
      break;
    case Op::IfNonZero:
    case Op::IfZero:
    case Op::IfGe:
    case Op::IfOdd:
      note(ins.off);
      break;
    case Op::Else:
    case Op::EndIf:
      break;
    default:
      return false;
    }
  }

  if (static_cast<std::int64_t>(hi) - static_cast<std::int64_t>(lo) >= abs_s) {
    return false;
  }
  stride = s;
  min_off = lo;
  max_off = hi;
  return true;
}

} // namespace

namespace bf::detail {

void optimize_ir_passes(std::vector<Ir> &code, const bool at_program_start) {
  for (int iter = 0; iter < 6; ++iter) {
    bool any = false;
    any = propagate_constants(code, at_program_start) || any;
    any = fold_flag_branches(code) || any;
    any = fold_decrement_ladders(code) || any;
    any = propagate_constants(code, at_program_start) || any;
    any = recognize_divmod(code) || any;
    any = dead_store_elim(code) || any;
    if (!any) {
      break;
    }
  }
}

// Слияние пинг-понг цепочек элементно-локальных strided-циклов:
//   L0(+s); Move(-s); L1(-s); [Move(+s); L2(+s); ...]
// Запускается однократно после pre_evaluate, чтобы не дублировать холодные
// Else-ветки повторно.
[[nodiscard]] bool fuse_strided_loops(std::vector<Ir> &code) {
  std::vector<Ir> out;
  out.reserve(code.size());
  bool changed = false;

  for (std::size_t i = 0; i < code.size(); ++i) {
    int s0 = 0;
    int lo = 0;
    int hi = 0;
    if (!inspect_local_strided(code, i, s0, lo, hi)) {
      out.push_back(code[i]);
      continue;
    }

    const std::int64_t abs_s = std::llabs(static_cast<std::int64_t>(s0));

    struct Link {
      std::size_t open{};
      std::size_t close{};
    };
    std::vector<Link> chain;
    chain.push_back(
        {.open = i, .close = static_cast<std::size_t>(code[i].arg)});

    int cur_s = s0;
    int chain_lo = lo;
    int chain_hi = hi;

    for (;;) {
      const std::size_t after = chain.back().close + 1;
      if (after + 1 >= code.size() || code[after].op != Op::Move ||
          code[after].arg != -cur_s) {
        break;
      }
      int next_s = 0;
      int nlo = 0;
      int nhi = 0;
      if (!inspect_local_strided(code, after + 1, next_s, nlo, nhi) ||
          next_s != -cur_s) {
        break;
      }
      const int cand_lo = std::min(chain_lo, nlo);
      const int cand_hi = std::max(chain_hi, nhi);
      if (static_cast<std::int64_t>(cand_hi) -
              static_cast<std::int64_t>(cand_lo) >=
          abs_s) {
        break;
      }
      chain_lo = cand_lo;
      chain_hi = cand_hi;
      cur_s = next_s;
      chain.push_back({.open = after + 1,
                       .close = static_cast<std::size_t>(code[after + 1].arg)});
    }

    if (chain.size() < 2) {
      out.push_back(code[i]);
      continue;
    }

    const std::size_t chain_end = chain.back().close;
    const bool even_count = (chain.size() % 2 == 0);

    std::vector<Ir> merged_body;
    for (const Link &lk : chain) {
      merged_body.insert(merged_body.end(),
                         code.begin() +
                             static_cast<std::ptrdiff_t>(lk.open + 1),
                         code.begin() + static_cast<std::ptrdiff_t>(lk.close));
    }

    std::vector<Ir> simplified;
    if (simplify_linear_block(merged_body, simplified)) {
      merged_body = std::move(simplified);
    }

    // Быстрый путь (p[0] != 0 && p[-s0] == 0): один слитый проход +s0
    // (для чётной цепочки — с возвратом Scan(-s0) в p0 - s0).
    out.push_back({.op = Op::IfNonZero, .off = 0});
    out.push_back({.op = Op::IfZero, .off = -s0});
    if (!merged_body.empty()) {
      out.push_back({.op = Op::JumpIfZero, .off = 0});
      out.insert(out.end(), merged_body.begin(), merged_body.end());
      out.push_back({.op = Op::MoveJnz, .off = 0, .off2 = s0});
    } else {
      out.push_back({.op = Op::Scan, .arg = s0});
    }
    if (even_count) {
      out.push_back({.op = Op::Move, .arg = -s0});
      out.push_back({.op = Op::Scan, .arg = -s0});
    }
    out.push_back({.op = Op::Else});
    // Медленный путь при p[0] != 0 && p[-s0] != 0: исходная цепочка.
    out.insert(out.end(), code.begin() + static_cast<std::ptrdiff_t>(i),
               code.begin() + static_cast<std::ptrdiff_t>(chain_end + 1));
    out.push_back({.op = Op::EndIf, .flags = 0, .off = -s0});
    out.push_back({.op = Op::Else});
    // Медленный путь при p[0] == 0: L0 пропускается, выполняется хвост с
    // Move(-s0).
    out.insert(out.end(),
               code.begin() + static_cast<std::ptrdiff_t>(chain[0].close + 1),
               code.begin() + static_cast<std::ptrdiff_t>(chain_end + 1));
    out.push_back({.op = Op::EndIf, .flags = 0, .off = 0});

    i = chain_end;
    changed = true;
  }

  if (changed) {
    code = std::move(out);
    relink_branches(code);
  }
  return changed;
}

} // namespace bf::detail
