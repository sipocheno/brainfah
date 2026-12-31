module;

#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

export module bf.config;

import std;

export namespace bf {

inline constexpr std::size_t TAPE_SIZE{16ULL << 20};  // 16 MiB (8 MiB - / +)
inline constexpr std::size_t TAPE_OFFSET{8ULL << 20}; // Начало в центре ленты
inline constexpr std::size_t GUARD_SIZE{64ULL << 20}; // 64 MiB PROT_NONE зоны
inline constexpr std::size_t MAX_PRE_STEPS{
    500'000}; // Общий бюджет pre_evaluate
inline constexpr std::size_t MAX_PRE_STMT_STEPS{100'000}; // Лимит на один цикл

// Максимальная величина одного шага/смещения (4x меньше GUARD_SIZE):
// гарантирует, что выход за пределы ленты всегда попадёт в PROT_NONE guard-зону
// и не перепрыгнет её в произвольную память процесса.
inline constexpr int MAX_STEP_CHUNK{16 << 20};

struct Config {
  int scan{3}; // 0 = scalar, 1 = NEON +-1, 3 = NEON +-1 + NEON/unrolled |s|>=2
  int unroll{4};  // Фактор развёртки скалярных сканов при scan == 3
  int flagset{0}; // Дополнительные флаги компилятора (см. flags())
  int promote{
      18}; // Максимум ячеек для регистровой промоции цикла (бюджет ARM64)
  int strided{1};    // Перенос ячеек в регистрах для strided-циклов
  int pgo{0};        // Сборка с PGO-профилем
  int branchless{0}; // 0 = выкл, 1 = if-conversion <= 4 ops, 2 = <= 12 ops

  [[nodiscard]] bool operator==(const Config &) const noexcept = default;

  [[nodiscard]] constexpr bool is_valid() const noexcept {
    return (scan == 0 || scan == 1 || scan == 3) &&
           (unroll >= 2 && unroll <= 16) && (flagset >= 0 && flagset <= 4) &&
           (promote >= 4 && promote <= 128) && (strided == 0 || strided == 1) &&
           (pgo == 0 || pgo == 1) && (branchless >= 0 && branchless <= 2);
  }

  [[nodiscard]] std::string tag() const {
    return std::format("s{}f{}p{}b{}u{}r{}g{}", scan, flagset, promote,
                       branchless, unroll, strided, pgo);
  }

  [[nodiscard]] constexpr std::string_view flags() const noexcept {
    switch (flagset) {
    case 1:
      return "-fno-slp-vectorize -fno-vectorize";
    case 2:
      return "-fno-unroll-loops";
    case 3:
      return "-fno-slp-vectorize -fno-vectorize -fno-unroll-loops";
    case 4:
      return "-O2";
    default:
      return "";
    }
  }
};

class UniqueFd {
  int fd_{-1};

public:
  constexpr UniqueFd() noexcept = default;
  explicit constexpr UniqueFd(const int fd) noexcept : fd_{fd} {}
  ~UniqueFd() { reset(); }

  UniqueFd(const UniqueFd &) = delete;
  UniqueFd &operator=(const UniqueFd &) = delete;

  constexpr UniqueFd(UniqueFd &&other) noexcept
      : fd_{std::exchange(other.fd_, -1)} {}

  UniqueFd &operator=(UniqueFd &&other) noexcept {
    if (this != &other) {
      reset(std::exchange(other.fd_, -1));
    }
    return *this;
  }

  [[nodiscard]] constexpr int get() const noexcept { return fd_; }
  [[nodiscard]] explicit constexpr operator bool() const noexcept {
    return fd_ >= 0;
  }

  [[nodiscard]] int release() noexcept { return std::exchange(fd_, -1); }

  void reset(const int new_fd = -1) noexcept {
    if (fd_ >= 0) {
      ::close(fd_);
    }
    fd_ = new_fd;
  }
};

class Hasher {
  std::uint64_t h1_{0xcbf29ce484222325ULL};
  std::uint64_t h2_{0x84222325cbf29ce4ULL};

  static constexpr std::uint64_t mix64(std::uint64_t z) noexcept {
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
  }

  constexpr void update_u64(const std::uint64_t v) noexcept {
    for (unsigned shift = 0; shift < 64U; shift += 8U) {
      const auto b = static_cast<std::uint8_t>((v >> shift) & 0xFFU);
      h1_ = (h1_ ^ b) * 0x00000100000001B3ULL;
      h2_ =
          (h2_ ^ static_cast<std::uint64_t>(b ^ 0xA5U)) * 0x9e3779b185ebca87ULL;
    }
  }

public:
  constexpr void update_raw(const std::string_view data) noexcept {
    for (const char ch : data) {
      const auto b = static_cast<std::uint8_t>(ch);
      h1_ = (h1_ ^ b) * 0x00000100000001B3ULL;
      h2_ =
          (h2_ ^ static_cast<std::uint64_t>(b ^ 0xA5U)) * 0x9e3779b185ebca87ULL;
    }
  }

  constexpr void update_field(const std::string_view field) noexcept {
    update_u64(static_cast<std::uint64_t>(field.size()));
    update_raw(field);
  }

  [[nodiscard]] std::string hex() const {
    const std::uint64_t lo = mix64(h1_ ^ (h2_ >> 17U));
    const std::uint64_t hi = mix64(h2_ ^ (h1_ << 13U) ^ 0x9e3779b97f4a7c15ULL);
    return std::format("{:016x}{:016x}", hi, lo);
  }
};

[[nodiscard]] std::optional<std::string> env_get(const char *name) {
  if (const char *v = std::getenv(name); v != nullptr) {
    return std::string{v};
  }
  return std::nullopt;
}

[[nodiscard]] bool env_has(const char *name) noexcept {
  return std::getenv(name) != nullptr;
}

[[nodiscard]] std::string shell_quote(const std::string_view s) {
  std::string res;
  res.reserve(s.size() + 2);
  res += '\'';
  for (const char c : s) {
    if (c == '\'') {
      res += "'\\''";
    } else {
      res += c;
    }
  }
  res += '\'';
  return res;
}

[[nodiscard]] bool write_all(const int fd,
                             const std::string_view data) noexcept {
  std::size_t written = 0;
  while (written < data.size()) {
    const ssize_t n = ::write(fd, data.data() + written, data.size() - written);
    if (n > 0) {
      written += static_cast<std::size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    return false;
  }
  return true;
}

[[nodiscard]] std::string read_all_fd(const int fd,
                                      const std::size_t reserve_hint = 0) {
  std::string out;
  if (reserve_hint > 0) {
    out.reserve(reserve_hint);
  }
  std::array<char, 65536> buf{};
  for (;;) {
    const ssize_t n = ::read(fd, buf.data(), buf.size());
    if (n > 0) {
      out.append(buf.data(), static_cast<std::size_t>(n));
      continue;
    }
    if (n == 0) {
      break;
    }
    if (errno == EINTR) {
      continue;
    }
    throw std::runtime_error{
        std::format("Read failed: {}", std::strerror(errno))};
  }
  return out;
}

[[nodiscard]] std::string read_source_file(const std::string_view path) {
  if (path == "-") {
    return read_all_fd(STDIN_FILENO);
  }
  const std::string path_str{path};
  const UniqueFd fd{::open(path_str.c_str(), O_RDONLY)};
  if (!fd) {
    throw std::runtime_error{
        std::format("Cannot open file '{}': {}", path, std::strerror(errno))};
  }
  struct stat st{};
  std::size_t hint = 0;
  if (::fstat(fd.get(), &st) == 0) {
    if (S_ISDIR(st.st_mode)) {
      throw std::runtime_error{std::format("Path is a directory: '{}'", path)};
    }
    if (S_ISREG(st.st_mode) && st.st_size > 0) {
      hint = static_cast<std::size_t>(st.st_size);
    }
  }
  return read_all_fd(fd.get(), hint);
}

void write_file_exact(const std::filesystem::path &path,
                      const std::string_view content) {
  std::ofstream f{path, std::ios::binary | std::ios::trunc};
  if (!f) {
    throw std::runtime_error{
        std::format("Failed to open '{}' for writing", path.string())};
  }
  if (!content.empty()) {
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
  }
  f.flush();
  if (!f) {
    throw std::runtime_error{
        std::format("Failed to write '{}'", path.string())};
  }
}

} // namespace bf
