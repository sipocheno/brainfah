module;

#ifdef __APPLE__
#include <crt_externs.h>
#endif
#include <errno.h>
#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef __APPLE__
extern char **environ;
#endif

export module bf.toolchain;

import std;
import bf.config;
import bf.ir;
import bf.codegen;

namespace {

using namespace bf;
namespace fs = std::filesystem;

[[nodiscard]] char **get_environ() noexcept {
#ifdef __APPLE__
  return *_NSGetEnviron();
#else
  return environ;
#endif
}

[[nodiscard]] bool is_executable_file(const std::string &path) noexcept {
  if (::access(path.c_str(), X_OK) != 0) {
    return false;
  }
  struct stat st{};
  return ::stat(path.c_str(), &st) == 0 && !S_ISDIR(st.st_mode);
}

[[nodiscard]] std::string file_fingerprint(const fs::path &p) {
  std::error_code ec;
  const auto sz = fs::file_size(p, ec);
  if (ec) {
    return {};
  }
  const auto mtime = fs::last_write_time(p, ec);
  if (ec) {
    return std::format("sz={}", sz);
  }
  return std::format("sz={}:mt={}", sz, mtime.time_since_epoch().count());
}

[[nodiscard]] fs::path find_in_path(const std::string_view exe) {
  if (exe.empty()) {
    return {};
  }
  if (exe.find('/') != std::string_view::npos) {
    const std::string exe_str{exe};
    if (is_executable_file(exe_str)) {
      return fs::path{exe_str};
    }
    return {};
  }
  const auto path_env = env_get("PATH");
  if (!path_env) {
    return {};
  }
  const std::string_view paths{*path_env};
  for (std::size_t start = 0; start <= paths.size();) {
    std::size_t end = paths.find(':', start);
    if (end == std::string_view::npos) {
      end = paths.size();
    }
    const std::string_view dir = paths.substr(start, end - start);
    const fs::path cand =
        (dir.empty() ? fs::path{"."} : fs::path{std::string{dir}}) /
        std::string{exe};
    if (is_executable_file(cand.string())) {
      return cand;
    }
    if (end == paths.size()) {
      break;
    }
    start = end + 1;
  }
  return {};
}

[[nodiscard]] std::vector<std::string> split_args(const std::string_view s) {
  std::vector<std::string> out;
  std::string cur;
  bool in_token = false;
  bool in_single = false;
  bool in_double = false;

  for (std::size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    if (in_single) {
      if (c == '\'') {
        in_single = false;
      } else {
        cur.push_back(c);
      }
      continue;
    }
    if (in_double) {
      if (c == '"') {
        in_double = false;
      } else if (c == '\\' && i + 1 < s.size()) {
        const char next = s[i + 1];
        if (next == '"' || next == '\\' || next == '$' || next == '`') {
          cur.push_back(next);
          ++i;
        } else {
          cur.push_back(c);
        }
      } else {
        cur.push_back(c);
      }
      continue;
    }
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
      if (in_token) {
        out.push_back(std::move(cur));
        cur.clear();
        in_token = false;
      }
      continue;
    }
    in_token = true;
    if (c == '\'') {
      in_single = true;
    } else if (c == '"') {
      in_double = true;
    } else if (c == '\\' && i + 1 < s.size()) {
      cur.push_back(s[++i]);
    } else {
      cur.push_back(c);
    }
  }
  if (in_token) {
    out.push_back(std::move(cur));
  }
  return out;
}

[[nodiscard]] bool wait_child_ok(const pid_t pid) noexcept {
  int st = 0;
  for (;;) {
    const pid_t r = ::waitpid(pid, &st, 0);
    if (r == pid) {
      return WIFEXITED(st) && WEXITSTATUS(st) == 0;
    }
    if (r < 0 && errno == EINTR) {
      continue;
    }
    return false;
  }
}

[[nodiscard]] pid_t spawn_argv(const std::vector<std::string> &args) noexcept {
  if (args.empty()) {
    return -1;
  }
  std::vector<char *> argv;
  argv.reserve(args.size() + 1);
  for (const auto &a : args) {
    argv.push_back(const_cast<char *>(a.c_str()));
  }
  argv.push_back(nullptr);

  pid_t pid = -1;
  const int rc = ::posix_spawnp(&pid, argv[0], nullptr, nullptr, argv.data(),
                                get_environ());
  if (rc != 0) {
    return -1;
  }
  return pid;
}

[[nodiscard]] bool pack_bfmo1(const std::vector<fs::path> &obj_paths,
                              const fs::path &out_path) {
  std::ofstream out{out_path, std::ios::binary | std::ios::trunc};
  if (!out) {
    return false;
  }
  const std::string header = std::format("BFMO1 {}\n", obj_paths.size());
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  for (const auto &p : obj_paths) {
    const std::string bytes = read_source_file(p.string());
    const std::string sz_line = std::format("{}\n", bytes.size());
    out.write(sz_line.data(), static_cast<std::streamsize>(sz_line.size()));
    if (!bytes.empty()) {
      out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }
    if (!out) {
      return false;
    }
  }
  out.flush();
  return static_cast<bool>(out);
}

[[nodiscard]] std::string format_argv(const std::vector<std::string> &args) {
  std::string res;
  for (std::size_t i = 0; i < args.size(); ++i) {
    if (i != 0) {
      res += ' ';
    }
    res += args[i];
  }
  return res;
}

} // namespace

export namespace bf {

struct Toolchain {
  std::vector<std::string> cc_argv; // Команда компилятора (аргументы argv)
  std::string cc_raw;               // Исходная строка (BF_CC или "clang")
  std::string flags;
  std::filesystem::path dir;
  const char *ext{".so"};
  std::string cc_id; // Канонический путь компилятора для ключа кэша
};

struct CompileJob {
  std::vector<std::string> argv;
  std::filesystem::path obj_out;
};

struct BuildPlan {
  std::string lib; // Итоговый путь в кэше
  bool cached{false};
  bool parallel{false};
  std::vector<CompileJob> jobs;
  std::filesystem::path src;
  std::filesystem::path tmp;
  std::vector<std::filesystem::path>
      junk; // Временные файлы параллельной сборки
};

[[nodiscard]] std::filesystem::path resolve_cc(const std::string_view cc) {
  namespace fs = std::filesystem;
  fs::path found;
  const std::string whole{cc};
  if (is_executable_file(whole)) {
    found = fs::path{whole};
  }
  if (found.empty()) {
    const std::vector<std::string> parts = split_args(cc);
    if (!parts.empty()) {
      found = find_in_path(parts[0]);
    }
  }
  if (found.empty()) {
    return {};
  }
  std::error_code ec;
  const fs::path real = fs::canonical(found, ec);
  return ec ? found : real;
}

[[nodiscard]] Toolchain get_toolchain() {
  namespace fs = std::filesystem;
#ifdef __APPLE__
  constexpr const char *ext = ".dylib";
  constexpr const char *default_flags =
      "-O3 -mcpu=native -fomit-frame-pointer -fno-stack-protector "
      "-fstrict-aliasing -fvectorize -fslp-vectorize "
      "-fno-unwind-tables -fno-asynchronous-unwind-tables";
#else
  constexpr const char *ext = ".so";
  constexpr const char *default_flags =
      "-O3 -march=native -fomit-frame-pointer "
      "-fno-stack-protector -fstrict-aliasing";
#endif

  const std::string cc_raw = env_get("BF_CC").value_or("clang");
  const std::string flags_base = env_get("BF_CFLAGS").value_or(default_flags);
  const fs::path cache_dir =
      env_get("BF_CACHE_DIR")
          .transform([](const std::string &s) { return fs::path{s}; })
          .value_or(fs::temp_directory_path() / "bf_native_cache");

  std::vector<std::string> cc_argv;
  if (is_executable_file(cc_raw)) {
    cc_argv.push_back(cc_raw);
  } else {
    cc_argv = split_args(cc_raw);
  }
  if (cc_argv.empty()) {
    throw std::runtime_error{"Empty BF_CC compiler command"};
  }

  const fs::path cc_real = resolve_cc(cc_raw);
  Toolchain tc{
      .cc_argv = std::move(cc_argv),
      .cc_raw = cc_raw,
      .flags = flags_base + " -fno-finite-loops",
      .dir = cache_dir,
      .ext = ext,
      .cc_id = cc_real.empty() ? cc_raw : cc_real.string(),
  };
  fs::create_directories(tc.dir);
  return tc;
}

[[nodiscard]] bool obj_mode_enabled(const Toolchain &tc, const Config &cfg,
                                    const std::string_view extra) {
#if defined(__APPLE__) && defined(__aarch64__)
  if (cfg.pgo != 0 || extra.find("-fprofile") != std::string_view::npos) {
    return false;
  }
  if (env_has("BF_NO_OBJ")) {
    return false;
  }
  std::error_code ec;
  return !std::filesystem::exists(tc.dir / "bf_obj_unsupported", ec);
#else
  (void)tc;
  (void)cfg;
  (void)extra;
  return false;
#endif
}

[[nodiscard]] std::vector<std::string>
find_profdata_argv(const std::string_view cc_raw) {
  namespace fs = std::filesystem;
  if (const auto custom = env_get("BF_PROFDATA"); custom && !custom->empty()) {
    if (is_executable_file(*custom)) {
      return {*custom};
    }
    return split_args(*custom);
  }
  if (const fs::path real = resolve_cc(cc_raw); !real.empty()) {
    if (const fs::path sib = real.parent_path() / "llvm-profdata";
        is_executable_file(sib.string())) {
      return {sib.string()};
    }
  }
#ifdef __APPLE__
  return {"xcrun", "llvm-profdata"};
#else
  return {"llvm-profdata"};
#endif
}

[[nodiscard]] bool merge_profdata(const Toolchain &tc,
                                  const std::filesystem::path &raw,
                                  const std::filesystem::path &out) noexcept {
  std::vector<std::string> argv = find_profdata_argv(tc.cc_raw);
  if (argv.empty()) {
    return false;
  }
  argv.emplace_back("merge");
  argv.emplace_back("-output=" + out.string());
  argv.emplace_back(raw.string());
  const pid_t pid = spawn_argv(argv);
  if (pid < 0) {
    return false;
  }
  return wait_child_ok(pid);
}

[[nodiscard]] std::filesystem::path
pgo_profile_path(const std::string_view prog, const Config &cfg,
                 const Toolchain &tc) {
  Config base_cfg = cfg;
  base_cfg.pgo = 0;

  Hasher h;
  h.update_field(prog);
  h.update_field(tc.cc_id);
  h.update_field(tc.flags);
  h.update_field(base_cfg.tag());
  h.update_field("pgo-v5");
  return tc.dir / ("bf_" + h.hex() + ".profdata");
}

[[nodiscard]] std::filesystem::path tune_file_path(const std::string_view prog,
                                                   const Toolchain &tc) {
  Hasher h;
  h.update_field(prog);
  h.update_field(tc.cc_id);
  h.update_field(tc.flags);
  h.update_field("tune-v3");
  return tc.dir / ("bf_" + h.hex() + ".tune");
}

void remove_plan_files(const BuildPlan &plan) noexcept {
  std::error_code ec;
  if (!plan.src.empty()) {
    std::filesystem::remove(plan.src, ec);
  }
  if (!plan.tmp.empty()) {
    std::filesystem::remove(plan.tmp, ec);
  }
  for (const auto &f : plan.junk) {
    std::filesystem::remove(f, ec);
  }
}

[[nodiscard]] BuildPlan
plan_build(const std::string_view program, const Config &cfg,
           const bool no_cache, const bool no_parallel,
           const std::string_view extra = {}, const std::string_view tag = {},
           const ProgramIr *prebuilt = nullptr, const bool generate = true) {
  namespace fs = std::filesystem;
  const Toolchain tc = get_toolchain();

  std::vector<std::string> base_argv = tc.cc_argv;
  {
    const auto f_args = split_args(tc.flags);
    base_argv.insert(base_argv.end(), f_args.begin(), f_args.end());
  }
  {
    const auto e_args = split_args(extra);
    base_argv.insert(base_argv.end(), e_args.begin(), e_args.end());
  }
  {
    const auto c_args = split_args(cfg.flags());
    base_argv.insert(base_argv.end(), c_args.begin(), c_args.end());
  }

  std::string pgo_fp;
  if (cfg.pgo != 0) {
    const fs::path prof = pgo_profile_path(program, cfg, tc);
    if (!fs::exists(prof)) {
      throw std::runtime_error{
          std::format("PGO profile missing: {}", prof.string())};
    }
    base_argv.push_back("-fprofile-use=" + prof.string());
    pgo_fp = file_fingerprint(prof);
  }

  const std::string all_extra = std::format("{} {}", extra, cfg.flags());

  Hasher h;
  h.update_field(program);
  h.update_field(tc.cc_id);
  h.update_field(tc.flags);
  h.update_field(all_extra);
  h.update_field(pgo_fp);
  h.update_field(tag);
  h.update_field(cfg.tag());
  h.update_field("codegen-v27");
  const std::string key = h.hex();

  const bool obj = obj_mode_enabled(tc, cfg, extra);
  const char *ext = obj ? ".o" : tc.ext;
  const fs::path lib = tc.dir / ("bf_" + key + ext);

  BuildPlan plan;
  plan.lib = lib.string();
  std::error_code ec;
  if (!no_cache && fs::exists(lib, ec)) {
    plan.cached = true;
    return plan;
  }
  if (!generate) {
    return plan;
  }

  const auto pid = static_cast<long>(::getpid());
  plan.tmp = tc.dir / std::format("bf_{}_{}.tmp{}", key, pid, ext);
  plan.src = tc.dir / std::format("bf_{}_{}.c", key, pid);

  std::vector<std::string> units;
  const bool parallel_ok = obj && !no_parallel && !env_has("BF_NO_PARALLEL");
  const ProgramIr owned_ir = prebuilt ? ProgramIr{} : compile_ir(program);
  const ProgramIr &ir_ref = prebuilt ? *prebuilt : owned_ir;

  const std::string c_source =
      generate_c(ir_ref, cfg, parallel_ok ? &units : nullptr);

  if (units.empty()) {
    write_file_exact(plan.src, c_source);
    std::vector<std::string> argv = base_argv;
    if (obj) {
      argv.emplace_back("-c");
      argv.emplace_back("-fPIC");
    } else {
      argv.emplace_back("-fPIC");
      argv.emplace_back("-shared");
    }
    argv.emplace_back("-w");
    argv.emplace_back("-x");
    argv.emplace_back("c");
    argv.push_back(plan.src.string());
    argv.emplace_back("-o");
    argv.push_back(plan.tmp.string());
    plan.jobs.push_back({.argv = std::move(argv), .obj_out = plan.tmp});
    return plan;
  }

  plan.parallel = true;
  plan.jobs.reserve(units.size());
  for (std::size_t i = 0; i < units.size(); ++i) {
    const fs::path src =
        i == 0 ? plan.src : tc.dir / std::format("bf_{}_{}.u{}.c", key, pid, i);
    const fs::path obj_path =
        tc.dir / std::format("bf_{}_{}.u{}.tmp.o", key, pid, i);
    write_file_exact(src, units[i]);

    std::vector<std::string> argv = base_argv;
    argv.emplace_back("-c");
    argv.emplace_back("-fPIC");
    argv.emplace_back("-fno-common");
    argv.emplace_back("-w");
    argv.emplace_back("-x");
    argv.emplace_back("c");
    argv.push_back(src.string());
    argv.emplace_back("-o");
    argv.push_back(obj_path.string());

    plan.jobs.push_back({.argv = std::move(argv), .obj_out = obj_path});
    if (i != 0) {
      plan.junk.push_back(src);
    }
    plan.junk.push_back(obj_path);
  }
  return plan;
}

[[nodiscard]] bool execute_plan(const BuildPlan &plan) noexcept {
  bool ok = true;
  if (!plan.parallel) {
    if (plan.jobs.size() != 1) {
      ok = false;
    } else {
      const pid_t pid = spawn_argv(plan.jobs[0].argv);
      ok = (pid >= 0) && wait_child_ok(pid);
    }
  } else {
    std::vector<pid_t> pids;
    pids.reserve(plan.jobs.size());
    std::vector<fs::path> objs;
    objs.reserve(plan.jobs.size());

    for (const auto &job : plan.jobs) {
      const pid_t pid = spawn_argv(job.argv);
      if (pid < 0) {
        ok = false;
      } else {
        pids.push_back(pid);
        objs.push_back(job.obj_out);
      }
    }
    for (const pid_t pid : pids) {
      if (!wait_child_ok(pid)) {
        ok = false;
      }
    }
    if (ok) {
      try {
        ok = pack_bfmo1(objs, plan.tmp);
      } catch (...) {
        ok = false;
      }
    }
  }

  std::error_code ec;
  if (!plan.src.empty()) {
    fs::remove(plan.src, ec);
  }
  for (const auto &f : plan.junk) {
    fs::remove(f, ec);
  }

  if (!ok) {
    if (!plan.tmp.empty()) {
      fs::remove(plan.tmp, ec);
    }
    return false;
  }

  fs::rename(plan.tmp, plan.lib, ec);
  if (ec) {
    fs::remove(plan.tmp, ec);
    return false;
  }
  return true;
}

[[nodiscard]] std::string build_library(const std::string_view program,
                                        const Config &cfg, const bool no_cache,
                                        bool &no_parallel,
                                        const std::string_view extra = {},
                                        const std::string_view tag = {},
                                        const ProgramIr *prebuilt = nullptr) {
  const BuildPlan plan = plan_build(program, cfg, no_cache, no_parallel, extra,
                                    tag, prebuilt, true);
  if (plan.cached) {
    return plan.lib;
  }

  if (!execute_plan(plan)) {
    if (plan.parallel && !no_parallel) {
      no_parallel = true;
      return build_library(program, cfg, no_cache, no_parallel, extra, tag,
                           prebuilt);
    }
    const std::string cmd_desc = plan.jobs.empty()
                                     ? std::string{"<empty>"}
                                     : format_argv(plan.jobs[0].argv);
    throw std::runtime_error{
        std::format("Compilation failed (command: {})", cmd_desc)};
  }

  return plan.lib;
}

[[nodiscard]] pid_t
spawn_compile(const BuildPlan &plan,
              const std::filesystem::path &marker_to_remove = {}) {
  const pid_t pid = ::fork();
  if (pid < 0) {
    return -1;
  }
  if (pid == 0) {
    ::setpgid(0, 0);
    const int dn = ::open("/dev/null", O_RDWR);
    if (dn >= 0) {
      ::dup2(dn, STDIN_FILENO);
      ::dup2(dn, STDOUT_FILENO);
      ::dup2(dn, STDERR_FILENO);
      if (dn > STDERR_FILENO) {
        ::close(dn);
      }
    }
    bool ok = false;
    try {
      ok = execute_plan(plan);
    } catch (...) {
      remove_plan_files(plan);
      ok = false;
    }
    if (!marker_to_remove.empty()) {
      std::error_code ec;
      fs::remove(marker_to_remove, ec);
    }
    ::_exit(ok ? 0 : 1);
  }
  ::setpgid(pid, pid);
  return pid;
}
void cleanup_child_build_files(const std::string_view lib_path,
                               const pid_t child_pid) noexcept {
  std::error_code ec;
  const std::filesystem::path p{lib_path};
  const std::filesystem::path dir = p.parent_path();
  const std::string prefix =
      std::format("{}_{}.", p.stem().string(), static_cast<long>(child_pid));
  for (const auto &entry : std::filesystem::directory_iterator(dir, ec)) {
    if (ec) {
      break;
    }
    const std::string name = entry.path().filename().string();
    if (name.starts_with(prefix)) {
      std::error_code rm_ec;
      std::filesystem::remove(entry.path(), rm_ec);
    }
  }
}

[[nodiscard]] pid_t
spawn_compile_async(const std::string_view program, const Config &cfg,
                    const bool no_cache, const bool no_parallel,
                    const ProgramIr *prebuilt,
                    const std::filesystem::path &marker_to_remove = {}) {
  const pid_t pid = ::fork();
  if (pid < 0) {
    return -1;
  }
  if (pid == 0) {
    ::setpgid(0, 0);
    const int dn = ::open("/dev/null", O_RDWR);
    if (dn >= 0) {
      ::dup2(dn, STDIN_FILENO);
      ::dup2(dn, STDOUT_FILENO);
      ::dup2(dn, STDERR_FILENO);
      if (dn > STDERR_FILENO) {
        ::close(dn);
      }
    }
    bool ok = false;
    BuildPlan child_plan;
    try {
      child_plan = plan_build(program, cfg, no_cache, no_parallel, {}, {},
                              prebuilt, true);
      ok = child_plan.cached || execute_plan(child_plan);
    } catch (...) {
      remove_plan_files(child_plan);
      ok = false;
    }
    if (!marker_to_remove.empty()) {
      std::error_code ec;
      std::filesystem::remove(marker_to_remove, ec);
    }
    ::_exit(ok ? 0 : 1);
  }
  ::setpgid(pid, pid);
  return pid;
}

} // namespace bf
