export module bf.ir:preeval;

import std;
import bf.config;
import :types;

namespace bf::detail {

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
    if (is_if_op(op)) {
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
        write_cell(idx, static_cast<std::uint8_t>(mod256(arg)));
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
      case Op::ShrAdd: {
        const std::ptrdiff_t src = ptr + off;
        const std::ptrdiff_t dst = ptr + off2;
        if (!in_bounds(src) || !in_bounds(dst)) {
          ok = false;
          break;
        }
        const std::uint8_t sval = tape[static_cast<std::size_t>(src)];
        const unsigned part = static_cast<unsigned>(sval) >> flags;
        if (part != 0) {
          const auto nv = static_cast<std::uint8_t>(
              tape[static_cast<std::size_t>(dst)] +
              static_cast<unsigned int>(mod256(arg)) * part);
          write_cell(dst, nv);
        }
        ++cur;
        break;
      }
      case Op::AndAdd: {
        const std::ptrdiff_t src = ptr + off;
        const std::ptrdiff_t dst = ptr + off2;
        if (!in_bounds(src) || !in_bounds(dst)) {
          ok = false;
          break;
        }
        const std::uint8_t sval = tape[static_cast<std::size_t>(src)];
        const unsigned part = static_cast<unsigned>(sval) & flags;
        if (part != 0) {
          const auto nv = static_cast<std::uint8_t>(
              tape[static_cast<std::size_t>(dst)] +
              static_cast<unsigned int>(mod256(arg)) * part);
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
      case Op::IfGe: {
        const std::ptrdiff_t idx = ptr + off;
        if (!in_bounds(idx)) {
          ok = false;
          break;
        }
        if (tape[static_cast<std::size_t>(idx)] < flags) {
          cur = static_cast<std::size_t>(arg) + 1;
        } else {
          ++cur;
        }
        break;
      }
      case Op::IfOdd: {
        const std::ptrdiff_t idx = ptr + off;
        if (!in_bounds(idx)) {
          ok = false;
          break;
        }
        if ((tape[static_cast<std::size_t>(idx)] & 1U) == 0U) {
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

  if (committed_pc >= ir.size() || ir[committed_pc].op == Op::Halt) {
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

} // namespace bf::detail
