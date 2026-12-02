// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "model.hpp"
#include <string_view>

namespace openmx::desktop {
enum class BasisQuality { Quick, Standard, Precise };
class Document {
public:
  explicit Document(std::string text = {});
  const std::string &text() const { return text_; }
  std::string value(std::string_view key, std::string fallback = {}) const;
  std::vector<std::string> block(std::string_view key) const;
  void set(std::string_view key, std::string_view value);
  void apply_mo_defaults();
  void set_functional(std::string_view functional);
  void apply_standard_bases();
  void apply_bases(BasisQuality quality);
  void set_band_path(const std::vector<std::string> &rows);
  void set_block(std::string_view key, const std::vector<std::string> &rows);
  void erase(std::string_view key);
  Structure structure() const;
  void set_structure(const Structure &structure);
  std::vector<std::string> problems() const;

private:
  std::string text_;
};
Document make_cif_input(Structure crystal, const std::string &name, bool fractional);
std::string trim(std::string_view s);
std::string lower(std::string_view s);
std::vector<std::string> tokens(std::string_view s);
double number(std::string s);
int positive_count(const std::string &s);
std::string decimal(double d);
} // namespace openmx::desktop
