#pragma once
#include <cstdio>
#include <functional>
#include <string>

namespace openmx::io {
// The writer borrows the stream and may throw. Flush/close before replacing
// the target. Never overwrite another writer's adjacent .tmp file.
void write_staged(const std::string& target, const std::function<void(std::FILE*)>& writer);
}
