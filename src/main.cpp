#include <cstdio>
#include <unistd.h>

import std;

import std;
import bf.config;
import bf.ir;
import bf.codegen;
import bf.runner;

namespace {

struct CliOptions {
  bool emit_c{false};
  bool no_cache{false};
  bool pgo{false};
  bool tune{false};
  bool help{false};
  std::string path;
};

void print_usage(const std::string_view prog) {
  std::println(
      stderr,
      "Usage: {} [--emit-c] [--no-cache] [--pgo] [--tune] [--] <program.bf|->",
      prog);
}

[[nodiscard]] CliOptions parse_args(const int argc, char **argv) {
  CliOptions opts;
  bool positional_only = false;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg{argv[i]};
    if (!positional_only) {
      if (arg == "--") {
        positional_only = true;
        continue;
      }
      if (arg == "-h" || arg == "--help") {
        opts.help = true;
        return opts;
      }
      if (arg == "--emit-c") {
        opts.emit_c = true;
        continue;
      }
      if (arg == "--no-cache") {
        opts.no_cache = true;
        continue;
      }
      if (arg == "--pgo") {
        opts.pgo = true;
        continue;
      }
      if (arg == "--tune") {
        opts.tune = true;
        continue;
      }
      if (arg.size() > 1 && arg.front() == '-') {
        throw std::runtime_error{std::format("Unknown option: {}", arg)};
      }
    }

    if (!opts.path.empty()) {
      throw std::runtime_error{
          std::format("Unexpected extra argument: {}", arg)};
    }
    opts.path = std::string{arg};
  }

  const int mode_count = static_cast<int>(opts.emit_c) +
                         static_cast<int>(opts.pgo) +
                         static_cast<int>(opts.tune);
  if (mode_count > 1) {
    throw std::runtime_error{
        "Options --emit-c, --pgo, and --tune are mutually exclusive"};
  }

  return opts;
}

} // namespace

int main(const int argc, char **argv) {
  const std::string_view prog_name =
      (argc > 0 && argv[0] != nullptr) ? std::string_view{argv[0]} : "bf";

  try {
    const CliOptions opts = parse_args(argc, argv);
    if (opts.help) {
      print_usage(prog_name);
      return 0;
    }
    if (opts.path.empty()) {
      print_usage(prog_name);
      return 2;
    }

    const std::string program = bf::read_source_file(opts.path);

    bf::RunnerContext ctx;
    ctx.argv = argv;

    if (opts.tune) {
      bf::run_tune(program, ctx);
      return 0;
    }

    bf::load_tuned_config(program, ctx.cfg);

    if (opts.emit_c) {
      std::vector<std::string> units;
      const auto units_dir = bf::env_get("BF_EMIT_UNITS");
      const bool dump_units = units_dir && !units_dir->empty();

      const bf::ProgramIr ir = bf::compile_ir(program);
      const std::string c_source =
          bf::generate_c(ir, ctx.cfg, dump_units ? &units : nullptr);

      if (dump_units && !units.empty()) {
        const std::filesystem::path dir{*units_dir};
        std::filesystem::create_directories(dir);
        for (std::size_t i = 0; i < units.size(); ++i) {
          bf::write_file_exact(dir / std::format("unit{}.c", i), units[i]);
        }
        std::println("{} units", units.size());
        return 0;
      }

      if (!bf::write_all(STDOUT_FILENO, c_source)) {
        throw std::runtime_error{"Failed to write generated C to stdout"};
      }
      return 0;
    }

    if (opts.pgo) {
      bf::run_pgo(program, opts.no_cache, ctx);
      std::fflush(nullptr);
      return 0;
    }

    bf::run_tiered(program, opts.no_cache, ctx);
    std::fflush(nullptr);
    return 0;
  } catch (const std::exception &e) {
    std::println(stderr, "Error: {}", e.what());
    return 1;
  }
}
