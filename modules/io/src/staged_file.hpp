#pragma once
#include <cerrno>
#include <cstdio>
#include <memory>
#include <string>
#include <system_error>
#include <utility>

namespace openmx::io::detail {
struct FileCloser {
  void operator()(std::FILE* stream) const noexcept { std::fclose(stream); }
};
using File = std::unique_ptr<std::FILE, FileCloser>;

[[noreturn]] inline void io_error(const char* operation, const std::string& path)
{
  const int code = errno;
  throw std::system_error(code ? code : EIO, std::generic_category(), std::string(operation) + " " + path);
}

inline File open_file(const std::string& path, const char* mode)
{
  File file(std::fopen(path.c_str(), mode));
  if (!file) io_error("cannot open", path);
  return file;
}

inline void close_file(File& file, const std::string& path)
{
  const bool failed = std::ferror(file.get());
  if (std::fclose(file.release()) || failed) io_error("cannot finish writing", path);
}

// Files are removed only by the writer which successfully created them.
// A failed open must never remove the file or directory that blocked it.
class StagedFile {
 public:
  explicit StagedFile(std::string path)
      : path_(std::move(path)), file_(open_file(path_, "wbx")) {}
  ~StagedFile() {
    file_.reset();
    if (!path_.empty()) std::remove(path_.c_str());
  }
  std::FILE* stream() const { return file_.get(); }
  void close() { close_file(file_, path_); }
  void install(const std::string& target) {
    if (std::rename(path_.c_str(), target.c_str())) io_error("cannot install", target);
    path_.clear();
  }
 private:
  std::string path_;
  File file_;
};
} // namespace openmx::io::detail
