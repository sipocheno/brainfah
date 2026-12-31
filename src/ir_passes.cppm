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
    case Op::IfGe: {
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
          } else {
            take_then = (kv >= static_cast<int>(ins.flags));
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

    // Ищем предшествующий Set(f, c != 0) в хвосте out.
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
      if (prev.op != Op::Add && prev.op != Op::Set && prev.op != Op::MulAdd &&
          prev.op != Op::MulAddClear && prev.op != Op::MulCells &&
          prev.op != Op::Out) {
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
      // Оба тела пусты (только работа с флагом).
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

// Проход 3: свёртка вложенных лестниц декрементов вида
// if (x) { x--; y += d; if (x) { x--; y += d; ... if (x) { leaf } } }
// в одно сравнение IfGe(x, K) с выносом общего хвоста (O(N)).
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
    std::map<int, int> step_deltas;
    int levels = 0;

    while (levels < 254) {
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
      if (it_x == cur_deltas.end() || it_x->second != 255) {
        break;
      }
      if (levels == 0) {
        step_deltas = std::move(cur_deltas);
      } else if (cur_deltas != step_deltas) {
        break;
      }
      ++levels;
      cur_open = p;
      cur_end = inner_end;
    }

    if (levels < 2) {
      out.push_back(code[i]);
      continue;
    }

    const int k_thresh = levels + 1; // 3..255

    // Ветка 1 <= x < K: ровно x раз применить step_deltas и обнулить x.
    std::vector<Ir> else_body;
    for (const auto &[cell, delta] : step_deltas) {
      if (cell != x && delta != 0) {
        else_body.push_back(
            {.op = Op::MulAdd, .arg = delta, .off = x, .off2 = cell});
      }
    }
    if (!else_body.empty()) {
      else_body.back().op = Op::MulAddClear;
    } else {
      else_body.push_back({.op = Op::Set, .arg = 0, .off = x});
    }

    // Ветка x >= K: (levels) раз применить step_deltas, объединив с начальными
    // Add-операциями листа, затем выполнить хвост листа.
    std::map<int, int> lead_deltas;
    for (const auto &[cell, delta] : step_deltas) {
      lead_deltas[cell] = mod256(levels * delta);
    }
    std::size_t leaf_rest = cur_open + 1;
    while (leaf_rest < cur_end && code[leaf_rest].op == Op::Add) {
      lead_deltas[code[leaf_rest].off] =
          mod256(lead_deltas[code[leaf_rest].off] + code[leaf_rest].arg);
      ++leaf_rest;
    }

    std::vector<Ir> then_body;
    then_body.reserve(lead_deltas.size() + (cur_end - leaf_rest));
    for (const auto &[cell, delta] : lead_deltas) {
      if (delta != 0) {
        then_body.push_back({.op = Op::Add, .arg = delta, .off = cell});
      }
    }
    bool leaf_moves = false;
    for (std::size_t k = leaf_rest; k < cur_end; ++k) {
      if (ins_moves_p(code[k].op)) {
        leaf_moves = true;
      }
      then_body.push_back(code[k]);
    }

    // Проверяем, является ли else_body точным суффиксом then_body (вынос
    // общего хвоста убирает Else и оставляет одно ветвление IfGe).
    bool can_hoist = then_body.size() >= else_body.size();
    if (can_hoist) {
      const std::size_t base_off = then_body.size() - else_body.size();
      for (std::size_t k = 0; k < else_body.size(); ++k) {
        if (!ir_equal(then_body[base_off + k], else_body[k])) {
          can_hoist = false;
          break;
        }
      }
    }

    out.push_back({.op = Op::IfNonZero, .off = x});
    if (can_hoist) {
      const std::size_t prefix_len = then_body.size() - else_body.size();
      if (prefix_len > 0) {
        out.push_back({.op = Op::IfGe,
                       .flags = static_cast<std::uint8_t>(k_thresh),
                       .off = x});
        out.insert(out.end(), then_body.begin(),
                   then_body.begin() + static_cast<std::ptrdiff_t>(prefix_len));
        out.push_back({.op = Op::EndIf, .flags = 0, .off = x});
      }
      out.insert(out.end(), else_body.begin(), else_body.end());
      out.push_back({.op = Op::EndIf, .flags = kEndIfPostZero, .off = x});
    } else {
      const std::uint8_t outer_post_zero =
          (!leaf_moves && (code[cur_end].flags & kEndIfPostZero) != 0)
              ? kEndIfPostZero
              : 0U;
      out.push_back({.op = Op::IfGe,
                     .flags = static_cast<std::uint8_t>(k_thresh),
                     .off = x});
      out.insert(out.end(), then_body.begin(), then_body.end());
      out.push_back({.op = Op::Else});
      out.insert(out.end(), else_body.begin(), else_body.end());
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

  // Упрощение пустых веток If/Else одним проходом.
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
      if (mid == i + 1 && code[i].op != Op::IfGe) {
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

} // namespace bf::detail
