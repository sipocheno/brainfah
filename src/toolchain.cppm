module;

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

export module bf.toolchain;

import std;
import bf.config;
import bf.ir;
import bf.codegen;

namespace {

using namespace bf;
namespace fs = std::filesystem;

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
    if (::access(exe_str.c_str(), X_OK) == 0) {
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
    if (::access(cand.c_str(), X_OK) == 0) {
      return cand;
    }
    if (end == paths.size()) {
      break;
    }
    start = end + 1;
  }
  return {};
}

} // namespace

export namespace bf {

struct Toolchain {
  std::string cc;     // Команда вызова компилятора (готовая для shell)
  std::string cc_raw; // Исходная строка (BF_CC или "clang")
  std::string flags;
  std::filesystem::path dir;
  const char *ext{".so"};
  std::string cc_id; // Канонический путь компилятора для ключа кэша
};

struct BuildPlan {
  std::string lib; // Итоговый путь в кэше
  bool cached{false};
  std::string cmd; // Команда сборки (пишет в tmp)
  std::filesystem::path src;
  std::filesystem::path tmp;
  std::vector<std::filesystem::path>
      junk; // Временные файлы параллельной сборки
};

[[nodiscard]] std::filesystem::path resolve_cc(const std::string_view cc) {
  namespace fs = std::filesystem;
  fs::path found;
  // Сначала проверяем целиком (на случай пути к компилятору с пробелами).
  const std::string whole{cc};
  if (::access(whole.c_str(), X_OK) == 0) {
    struct stat st{};
    if (::stat(whole.c_str(), &st) == 0 && !S_ISDIR(st.st_mode)) {
      found = fs::path{whole};
    }
  }
  if (found.empty()) {
    const std::size_t sp = cc.find(' ');
    found = find_in_path(cc.substr(0, sp));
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

  // Если BF_CC — прямой путь с пробелами, экранируем его для shell.
  std::string cc_cmd = cc_raw;
  if (cc_raw.find(' ') != std::string::npos &&
      ::access(cc_raw.c_str(), X_OK) == 0) {
    struct stat st{};
    if (::stat(cc_raw.c_str(), &st) == 0 && !S_ISDIR(st.st_mode)) {
      cc_cmd = shell_quote(cc_raw);
    }
  }

  const fs::path cc_real = resolve_cc(cc_raw);
  Toolchain tc{
      .cc = std::move(cc_cmd),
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

[[nodiscard]] std::string find_profdata(const std::string_view cc_raw) {
  namespace fs = std::filesystem;
  if (const auto custom = env_get("BF_PROFDATA"); custom && !custom->empty()) {
    return shell_quote(*custom);
  }
  if (const fs::path real = resolve_cc(cc_raw); !real.empty()) {
    if (const fs::path sib = real.parent_path() / "llvm-profdata";
        ::access(sib.c_str(), X_OK) == 0) {
      return shell_quote(sib.string());
    }
  }
#ifdef __APPLE__
  return "xcrun llvm-profdata";
#else
  return "llvm-profdata";
#endif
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
  h.update_field("pgo-v4");
  return tc.dir / ("bf_" + h.hex() + ".profdata");
}

[[nodiscard]] std::filesystem::path tune_file_path(const std::string_view prog,
                                                   const Toolchain &tc) {
  Hasher h;
  h.update_field(prog);
  h.update_field(tc.cc_id);
  h.update_field(tc.flags);
  h.update_field("tune-v2");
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

  std::string pgo_flags;
  std::string pgo_fp;
  if (cfg.pgo != 0) {
    const fs::path prof = pgo_profile_path(program, cfg, tc);
    if (!fs::exists(prof)) {
      throw std::runtime_error{
          std::format("PGO profile missing: {}", prof.string())};
    }
    pgo_flags = " -fprofile-use=" + shell_quote(prof.string());
    pgo_fp = file_fingerprint(prof);
  }

  const std::string all_extra =
      std::format("{} {}{}", extra, cfg.flags(), pgo_flags);

  Hasher h;
  h.update_field(program);
  h.update_field(tc.cc_id);
  h.update_field(tc.flags);
  h.update_field(all_extra);
  h.update_field(pgo_fp);
  h.update_field(tag);
  h.update_field(cfg.tag());
  h.update_field("codegen-v22");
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
    plan.cmd = std::format("{} {} {}{} {} -o {}", tc.cc, tc.flags, all_extra,
                           obj ? " -c -fPIC -w -x c" : " -fPIC -shared -w -x c",
                           shell_quote(plan.src.string()),
                           shell_quote(plan.tmp.string()));
    return plan;
  }

  // Параллельная сборка: каждый модуль компилируется своим clang-процессом,
  // затем объекты упаковываются в контейнер "BFMO1 <count>\n".
  const std::string cc = std::format("{} {} {} -c -fPIC -fno-common -w -x c ",
                                     tc.cc, tc.flags, all_extra);
  std::string cmd = "(";
  std::string waits;
  std::string objs;
  std::string rm_list;

  for (std::size_t i = 0; i < units.size(); ++i) {
    const fs::path src =
        i == 0 ? plan.src : tc.dir / std::format("bf_{}_{}.u{}.c", key, pid, i);
    const fs::path obj_path =
        tc.dir / std::format("bf_{}_{}.u{}.tmp.o", key, pid, i);
    write_file_exact(src, units[i]);

    cmd += std::format("{}{} -o {} & p{}=$!; ", cc, shell_quote(src.string()),
                       shell_quote(obj_path.string()), i);
    waits += std::format("wait $p{} || r=1; ", i);
    objs += " " + shell_quote(obj_path.string());
    rm_list +=
        " " + shell_quote(src.string()) + " " + shell_quote(obj_path.string());
    if (i != 0) {
      plan.junk.push_back(src);
    }
    plan.junk.push_back(obj_path);
  }

  cmd += std::format(
      "r=0; {}if [ $r = 0 ]; then {{ printf 'BFMO1 {}\\n'; "
      "for f in{}; do printf '%s\\n' \"$(wc -c < \"$f\" | tr -d ' ')\"; "
      "cat \"$f\"; done; }} > {} || r=1; fi; rm -f{}; exit $r )",
      waits, units.size(), objs, shell_quote(plan.tmp.string()), rm_list);
  plan.cmd = std::move(cmd);
  return plan;
}

[[nodiscard]] std::string build_library(const std::string_view program,
                                        const Config &cfg, const bool no_cache,
                                        bool &no_parallel,
                                        const std::string_view extra = {},
                                        const std::string_view tag = {}) {
  const BuildPlan plan =
      plan_build(program, cfg, no_cache, no_parallel, extra, tag);
  if (plan.cached) {
    return plan.lib;
  }

  const int rc = std::system(plan.cmd.c_str());
  std::error_code ec;
  std::filesystem::remove(plan.src, ec);
  for (const auto &f : plan.junk) {
    std::filesystem::remove(f, ec);
  }

  if (rc != 0) {
    std::filesystem::remove(plan.tmp, ec);
    if (!plan.junk.empty() && !no_parallel) {
      no_parallel = true;
      return build_library(program, cfg, no_cache, no_parallel, extra, tag);
    }
    throw std::runtime_error{
        std::format("Compilation failed (command: {})", plan.cmd)};
  }

  std::filesystem::rename(plan.tmp, plan.lib);
  return plan.lib;
}

[[nodiscard]] pid_t
spawn_compile(const BuildPlan &plan,
              const std::filesystem::path &marker_to_remove = {}) {
  const std::string tmp = shell_quote(plan.tmp.string());
  std::string cleanup = " " + shell_quote(plan.src.string()) + " " + tmp;
  for (const auto &f : plan.junk) {
    cleanup += " " + shell_quote(f.string());
  }
  if (!marker_to_remove.empty()) {
    cleanup += " " + shell_quote(marker_to_remove.string());
  }

  const std::string cmd = std::format(
      "if {}; then mv -f {} {}; s=$?; else s=1; fi; rm -f{}; exit $s", plan.cmd,
      tmp, shell_quote(plan.lib), cleanup);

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
    ::execl("/bin/sh", "sh", "-c", cmd.c_str(), static_cast<char *>(nullptr));
    ::_exit(127);
  }
  ::setpgid(pid, pid);
  return pid;
}

} // namespace bf
