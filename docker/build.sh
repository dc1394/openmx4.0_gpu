#!/usr/bin/env bash
# Use working-tree contents, limited to files known to Git. This excludes
# untracked PAO/VPS inputs, credentials, local builds and calculation output.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  nvidia|amd) backend=$1 ;;
  *) echo 'usage: docker/build.sh nvidia|amd [docker build options]' >&2; exit 2 ;;
esac
shift
revision=$(git rev-parse HEAD)
if ! git diff --quiet HEAD --ignore-submodules=untracked; then revision=$revision-dirty; fi
git ls-files -z --recurse-submodules |
  while IFS= read -r -d '' name; do
    if [[ -f "$name" || -L "$name" ]]; then printf '%s\0' "$name"; fi
  done |
  tar -cf - --null --no-recursion -T - |
  docker build -f "docker/$backend/Dockerfile" --build-arg "OPENMX_COMMIT=$revision" "$@" -
