#!/usr/bin/env bash
# Build and stage a self-contained Helios Windows 10/11 guest bundle (pure Demantoid ICDs, ZERO Cargo) containing:
#   - bin/helios_vk_icd.dll        (Demantoid freestanding x86_64-pc-windows-gnu PE32+ DLL)
#   - bin/helios_vk_icd_x86.dll    (Demantoid freestanding i686-pc-windows-gnu PE32 DLL, optional unless --strict)
#   - bin/helios_cuda_icd.dll      (optional --with-cuda; Demantoid freestanding x86_64-pc-windows-gnu PE32+ DLL)
#   - bin/helios-guest-agent.exe   (when staged in --runtimes-dir/bin or linked with DM_WIN64_RT_LIB)
#   - bin/helios-ctl.exe           (when staged in --runtimes-dir/bin or linked with DM_WIN64_RT_LIB)
#   - install-helios-guest.ps1, helios_icd_windows*.json, README.md
#   - Custom Windows kernel drivers helios_shm.sys + helios_vga.sys (mingw64)
#   - Optional pre-staged dxvk/, vkd3d/, zink/, drivers/, VulkanRT-Installer.exe
#
# Usage:
#   ./helios/packaging/guest/build-windows-bundle.sh \
#     --out /tmp/helios-windows-bundle \
#     [--dm /path/to/dm] \
#     [--runtimes-dir /path/to/staged-runtimes] \
#     [--zip /tmp/helios-windows-bundle.zip] \
#     [--with-cuda] [--skip-x86] [--strict]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HELIOS_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_ROOT="$(cd "${HELIOS_ROOT}/.." && pwd)"
OUT_DIR="${HELIOS_ROOT}/target/windows-guest-bundle"
RUNTIMES_DIR="${SCRIPT_DIR}/windows-runtimes"
ZIP_OUT=""
DM_BIN="${DM_BIN:-}"
WITH_CUDA=0
SKIP_X86=0
SKIP_SHM_DRIVER=0
SKIP_VGA_DRIVER=0
STRICT=0

usage() {
  cat <<'EOF'
Usage: build-windows-bundle.sh [OPTIONS]

Options:
  --out <dir>           Output staging directory (default: helios/target/windows-guest-bundle)
  --dm <path>           Path to Demantoid compiler binary (default: auto-detected)
  --runtimes-dir <dir>  Optional directory containing pre-staged dxvk/, vkd3d/, zink/,
                        drivers/, bin/*.exe, and/or VulkanRT-Installer.exe to include in the bundle
  --zip <path>          Optionally package the staged directory into a .zip archive
  --with-cuda           Also cross-compile helios_cuda_icd.dll (x64)
  --skip-x86            Skip building 32-bit WOW64 helios_vk_icd_x86.dll
  --skip-shm-driver     Skip cross-compiling custom Windows helios_shm.sys kernel driver
  --skip-vga-driver     Skip cross-compiling custom Windows helios_vga.sys WDDM 1.2 display driver
  --strict              Fail if i686-w64-mingw32-gcc, mingw64 DDK, or Win64 runtime is unavailable
  -h, --help            Show this help message
EOF
}

require_arg() {
  if [[ "$1" -lt 2 ]]; then
    echo "ERROR: option '$2' requires a value" >&2
    usage >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out)
      require_arg $# "$1"
      OUT_DIR="$2"
      shift 2
      ;;
    --dm)
      require_arg $# "$1"
      DM_BIN="$2"
      shift 2
      ;;
    --runtimes-dir)
      require_arg $# "$1"
      RUNTIMES_DIR="$2"
      shift 2
      ;;
    --zip)
      require_arg $# "$1"
      ZIP_OUT="$2"
      shift 2
      ;;
    --with-cuda)
      WITH_CUDA=1
      shift
      ;;
    --skip-x86)
      SKIP_X86=1
      shift
      ;;
    --skip-shm-driver)
      SKIP_SHM_DRIVER=1
      shift
      ;;
    --skip-vga-driver)
      SKIP_VGA_DRIVER=1
      shift
      ;;
    --strict)
      STRICT=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

resolve_dm_bin() {
  if [[ -n "${DM_BIN}" && -x "${DM_BIN}" ]]; then
    return 0
  fi
  for candidate in \
    "$(command -v dm 2>/dev/null || true)" \
    "${REPO_ROOT}/../Demantoid/target/release/dm" \
    "${REPO_ROOT}/.build-tools/demantoid/target/release/dm" \
    "/usr/local/bin/dm"; do
    if [[ -n "${candidate}" && -x "${candidate}" ]]; then
      DM_BIN="${candidate}"
      return 0
    fi
  done
  echo "ERROR: Demantoid compiler 'dm' not found. Pass --dm <path> or set DM_BIN." >&2
  exit 1
}

write_def_from_dm_exports() {
  local dm_src="$1"
  local def_out="$2"
  python3 - "${dm_src}" "${def_out}" <<'PY'
import re, sys
src, dst = sys.argv[1], sys.argv[2]
syms = sorted(set(re.findall(r'#\[export\("([^"]+)"\)\]', open(src).read())))
if not syms:
    raise SystemExit(f"ERROR: no #[export(...)] symbols found in {src}")
with open(dst, "w") as f:
    f.write("EXPORTS\n")
    for s in syms:
        f.write(f"  {s}\n")
PY
}

resolve_dm_bin
MINGW64_CC="${MINGW64_CC:-x86_64-w64-mingw32-gcc}"
MINGW32_CC="${MINGW32_CC:-i686-w64-mingw32-gcc}"

if ! command -v "${MINGW64_CC}" >/dev/null 2>&1; then
  echo "ERROR: ${MINGW64_CC} is required to link Demantoid Windows PE32+ DLLs" >&2
  exit 1
fi

rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}/bin"
TMP_BUILD="$(mktemp -d)"
trap 'rm -rf "${TMP_BUILD}"' EXIT

echo "[helios-win-bundle] Using Demantoid compiler: ${DM_BIN}"
echo "[helios-win-bundle] Verifying & cross-compiling Demantoid helios_vk_icd.dll (x86_64-pc-windows-gnu)..."
(
  cd "${HELIOS_ROOT}/dm/helios-vk-icd"
  "${DM_BIN}" verify --check-lock specs.lock src/main.dm
  "${DM_BIN}" build --verified --no-runtime-contracts -O3 --lto full --target x86_64-pc-windows-gnu -o "${TMP_BUILD}/helios_vk_icd_x64.o" src/icd_abi.dm
)
write_def_from_dm_exports "${HELIOS_ROOT}/dm/helios-vk-icd/src/icd_abi.dm" "${TMP_BUILD}/vk.def"
"${MINGW64_CC}" -shared -o "${OUT_DIR}/bin/helios_vk_icd.dll" "${TMP_BUILD}/helios_vk_icd_x64.o" "${TMP_BUILD}/vk.def"

if [[ "${SKIP_X86}" -eq 0 ]]; then
  if command -v "${MINGW32_CC}" >/dev/null 2>&1; then
    echo "[helios-win-bundle] Cross-compiling 32-bit WOW64 Demantoid helios_vk_icd_x86.dll (i686-pc-windows-gnu)..."
    (
      cd "${HELIOS_ROOT}/dm/helios-vk-icd"
      "${DM_BIN}" build --verified --no-runtime-contracts -O3 --lto full --target i686-pc-windows-gnu -o "${TMP_BUILD}/helios_vk_icd_x86.o" src/icd_abi.dm
    )
    "${MINGW32_CC}" -shared -o "${OUT_DIR}/bin/helios_vk_icd_x86.dll" "${TMP_BUILD}/helios_vk_icd_x86.o" "${TMP_BUILD}/vk.def" -Wl,--kill-at
  elif [[ "${STRICT}" -eq 1 ]]; then
    echo "ERROR: ${MINGW32_CC} is not installed for 32-bit WOW64 helios_vk_icd_x86.dll" >&2
    exit 1
  else
    echo "[helios-win-bundle] WARN: ${MINGW32_CC} not found; skipping 32-bit WOW64 ICD."
  fi
fi

if [[ "${WITH_CUDA}" -eq 1 ]]; then
  echo "[helios-win-bundle] Verifying & cross-compiling Demantoid helios_cuda_icd.dll (x86_64-pc-windows-gnu)..."
  (
    cd "${HELIOS_ROOT}/dm/helios-cuda-icd"
    "${DM_BIN}" verify --check-lock specs.lock src/main.dm
    "${DM_BIN}" build --verified --no-runtime-contracts -O3 --lto full --target x86_64-pc-windows-gnu -o "${TMP_BUILD}/helios_cuda_icd_x64.o" src/cuda_abi.dm
  )
  write_def_from_dm_exports "${HELIOS_ROOT}/dm/helios-cuda-icd/src/cuda_abi.dm" "${TMP_BUILD}/cuda.def"
  "${MINGW64_CC}" -shared -o "${OUT_DIR}/bin/helios_cuda_icd.dll" "${TMP_BUILD}/helios_cuda_icd_x64.o" "${TMP_BUILD}/cuda.def"
fi

# Stage Demantoid-built Windows executables (helios-guest-agent.exe / helios-ctl.exe) when pre-staged
# in --runtimes-dir/bin or when DM_WIN64_RT_LIB is configured for mingw64 linking.
for dm_pkg in helios-guest-agent helios-ctl; do
  if [[ -f "${RUNTIMES_DIR}/bin/${dm_pkg}.exe" ]]; then
    cp -f "${RUNTIMES_DIR}/bin/${dm_pkg}.exe" "${OUT_DIR}/bin/${dm_pkg}.exe"
  elif [[ -n "${DM_WIN64_RT_LIB:-}" && -f "${DM_WIN64_RT_LIB}" ]]; then
    echo "[helios-win-bundle] Cross-compiling Demantoid ${dm_pkg}.exe (x86_64-pc-windows-gnu)..."
    (
      cd "${HELIOS_ROOT}/dm/${dm_pkg}"
      "${DM_BIN}" verify --check-lock specs.lock src/main.dm
      "${DM_BIN}" build --verified --no-runtime-contracts -O3 --lto full --target x86_64-pc-windows-gnu -o "${TMP_BUILD}/${dm_pkg}.o" src/main.dm
    )
    "${MINGW64_CC}" -O2 "${TMP_BUILD}/${dm_pkg}.o" "${DM_WIN64_RT_LIB}" -lws2_32 -ladvapi32 -lbcrypt -luserenv -o "${OUT_DIR}/bin/${dm_pkg}.exe"
  elif [[ "${STRICT}" -eq 1 ]]; then
    echo "ERROR: missing ${dm_pkg}.exe (provide ${RUNTIMES_DIR}/bin/${dm_pkg}.exe or set DM_WIN64_RT_LIB)" >&2
    exit 1
  else
    echo "[helios-win-bundle] WARN: skipping ${dm_pkg}.exe (provide via --runtimes-dir/bin or DM_WIN64_RT_LIB)."
  fi
done

cp -f "${SCRIPT_DIR}/install-helios-guest.ps1" "${OUT_DIR}/install-helios-guest.ps1"
cp -f "${SCRIPT_DIR}/helios_icd_windows.json" "${OUT_DIR}/bin/helios_vk_icd.json"
if [[ -f "${SCRIPT_DIR}/helios_icd_windows_x86.json" ]]; then
  cp -f "${SCRIPT_DIR}/helios_icd_windows_x86.json" "${OUT_DIR}/bin/helios_vk_icd_x86.json"
fi
cp -f "${SCRIPT_DIR}/README.md" "${OUT_DIR}/README.md"

if [[ "${SKIP_SHM_DRIVER}" -eq 0 && -x "${SCRIPT_DIR}/helios-shm-win/build.sh" ]]; then
  if command -v "${MINGW64_CC}" >/dev/null 2>&1; then
    "${SCRIPT_DIR}/helios-shm-win/build.sh" --out "${OUT_DIR}/drivers/helios_shm"
  elif [[ "${STRICT}" -eq 1 ]]; then
    echo "ERROR: ${MINGW64_CC} not found for helios_shm.sys build" >&2
    exit 1
  else
    echo "[helios-win-bundle] WARN: ${MINGW64_CC} not found; skipping custom helios_shm.sys driver."
  fi
fi

if [[ "${SKIP_VGA_DRIVER}" -eq 0 && -x "${SCRIPT_DIR}/helios-vga-win/build.sh" ]]; then
  if command -v "${MINGW64_CC}" >/dev/null 2>&1; then
    "${SCRIPT_DIR}/helios-vga-win/build.sh" --out "${OUT_DIR}/drivers/helios_vga"
  elif [[ "${STRICT}" -eq 1 ]]; then
    echo "ERROR: ${MINGW64_CC} not found for helios_vga.sys build" >&2
    exit 1
  else
    echo "[helios-win-bundle] WARN: ${MINGW64_CC} not found; skipping custom helios_vga.sys driver."
  fi
fi

if [[ -d "${RUNTIMES_DIR}" ]]; then
  echo "[helios-win-bundle] Staging optional runtimes from ${RUNTIMES_DIR}..."
  for sub in dxvk vkd3d zink drivers; do
    if [[ -d "${RUNTIMES_DIR}/${sub}" ]]; then
      mkdir -p "${OUT_DIR}/${sub}"
      cp -rn "${RUNTIMES_DIR}/${sub}/." "${OUT_DIR}/${sub}/" 2>/dev/null || cp -r "${RUNTIMES_DIR}/${sub}/." "${OUT_DIR}/${sub}/"
    fi
  done
  if [[ -f "${RUNTIMES_DIR}/VulkanRT-Installer.exe" ]]; then
    cp -f "${RUNTIMES_DIR}/VulkanRT-Installer.exe" "${OUT_DIR}/VulkanRT-Installer.exe"
  fi
fi

(
  cd "${OUT_DIR}"
  find . -type f ! -name 'SHA256SUMS.txt' | sort | sed 's|^\./||' | xargs sha256sum > SHA256SUMS.txt
)

if [[ -n "${ZIP_OUT}" ]]; then
  mkdir -p "$(dirname "${ZIP_OUT}")"
  rm -f "${ZIP_OUT}"
  if command -v zip >/dev/null 2>&1; then
    (cd "${OUT_DIR}" && zip -qr "${ZIP_OUT}" .)
  elif command -v python3 >/dev/null 2>&1; then
    python3 - "${OUT_DIR}" "${ZIP_OUT}" <<'PY'
import os, sys, zipfile
src, dst = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, _, files in os.walk(src):
        for fn in sorted(files):
            full = os.path.join(root, fn)
            zf.write(full, os.path.relpath(full, src))
PY
  else
    echo "ERROR: neither zip nor python3 available to create ${ZIP_OUT}" >&2
    exit 1
  fi
  echo "[helios-win-bundle] Created archive: ${ZIP_OUT}"
fi

echo "[helios-win-bundle] Staged Windows guest bundle at: ${OUT_DIR}"
cat "${OUT_DIR}/SHA256SUMS.txt"
