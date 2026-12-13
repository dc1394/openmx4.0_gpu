#pragma once
#include <charconv>
#include <cmath>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>

namespace openmx::io::detail {

// Independent of LC_NUMERIC. Leave the destination unchanged on failure.
// Some libc++ releases supply from_chars only for integers.
template<class T>
bool decimal(std::string_view text, T& result)
{
  if (text.starts_with('+')) {
    text.remove_prefix(1);
    if (text.starts_with('-') || text.starts_with('+')) return false;
  }
  if (text.empty()) return false;
  T value{};
  if constexpr (requires {std::from_chars(text.data(), text.data()+text.size(), value);}) {
    const auto end=text.data()+text.size();
    const auto parsed=std::from_chars(text.data(), end, value);
    if (parsed.ec!=std::errc{} || parsed.ptr!=end) return false;
  } else {
    std::istringstream stream{std::string(text)};
    stream.imbue(std::locale::classic());
    if (!(stream>>std::noskipws>>value) || !stream.eof()) return false;
    if (value==0 && text.substr(0,text.find_first_of("Ee")).find_first_of("123456789")!=std::string_view::npos)
      return false;
  }
  if (!std::isfinite(value)) return false;
  result=value;
  return true;
}
}
