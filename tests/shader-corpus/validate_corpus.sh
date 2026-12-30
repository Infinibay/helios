#!/usr/bin/env bash
set -euo pipefail

CORPUS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPIRV_VAL="${SPIRV_VAL:-/usr/bin/spirv-val}"

if [ ! -x "$SPIRV_VAL" ]; then
  echo "ERROR: spirv-val not found at $SPIRV_VAL" >&2
  exit 1
fi

count=0
shopt -s nullglob
for spv in "$CORPUS_ROOT"/*/*.spv; do
  "$SPIRV_VAL" --target-env vulkan1.3 --scalar-block-layout "$spv"
  count=$((count + 1))
done

if [ "$count" -eq 0 ]; then
  echo "ERROR: no .spv files found under $CORPUS_ROOT" >&2
  exit 1
fi

echo "PASS: validated $count SPIR-V golden shaders with $SPIRV_VAL --target-env vulkan1.3 --scalar-block-layout"
