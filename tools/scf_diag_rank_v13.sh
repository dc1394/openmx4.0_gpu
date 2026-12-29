#!/usr/bin/env bash
# Diagnostic jobs only. The launcher can interleave stdout at sub-line
# boundaries. Keep each secondary owner's device records in a separate file.
set -eu
rank=${OMPI_COMM_WORLD_RANK:?}
[[ $rank =~ ^[0-9]+$ ]]
case "$PWD" in */diag-*|*/probe-*) ;; *) exit 2 ;; esac
if ((rank)); then
  set -C
  exec "$@" >"device-owner.$rank.log" 2>&1
fi
exec "$@"
