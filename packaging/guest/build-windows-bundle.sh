#!/usr/bin/env bash
# Build and stage a self-contained Helios Windows 10/11 guest bundle containing:
#   - bin/helios_vk_icd.dll        (x86_64-pc-windows-gnu)
#   - bin/helios_vk_icd_x86.dll    (i686-pc-windows-gnu, optional unless --strict)
#   - bin/helios-guest-agent.exe   (x86_64-pc-windows-gnu)
#   - bin/helios-ctl.exe           (x86_64-pc-windows-gnu)
#   - install-helios-guest.ps1, helios_icd_windows*.json, README.md
#   - Optional pre-staged dxvk/, vkd3d/, zink/, drivers/, VulkanRT-Installer.exe
#
# Usage:
#   ./helios/packaging/guest/build-windows-bundle.sh \
#     --out /tmp/helios-windows-bundle \
#     [--runtimes-dir /path/to/staged-runtimes] \
#     [--zip /tmp/helios-windows-bundle.zip] \
#     [--with-cuda] [--skip-x86] [--strict]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HELIOS_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_DIR="${HELIOS_ROOT}/target/windows-guest-bundle"
RUNTIMES_DIR="${SCRIPT_DIR}/windows-runtimes"
ZIP_OUT=""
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
  --runtimes-dir <dir>  Optional directory containing pre-staged dxvk/, vkd3d/, zink/,
                        drivers/, and/or VulkanRT-Installer.exe to include in the bundle
  --zip <path>          Optionally package the staged directory into a .zip archive
  --with-cuda           Also cross-compile helios_cuda_icd.dll (x64)
  --skip-x86            Skip building 32-bit WOW64 helios_vk_icd_x86.dll
  --skip-shm-driver     Skip cross-compiling custom Windows helios_shm.sys kernel driver
  --skip-vga-driver     Skip cross-compiling custom Windows helios_vga.sys WDDM 1.2 display driver
  --strict              Fail if i686-pc-windows-gnu or mingw64 DDK is unavailable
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

echo "[helios-win-bundle] Cross-compiling 64-bit Windows ICD binaries (x86_64-pc-windows-gnu)..."
CARGO_PKGS=(-p helios-vk-icd)
if [[ "${WITH_CUDA}" -eq 1 ]]; then
  CARGO_PKGS+=(-p helios-cuda-icd)
fi

cargo build --release --manifest-path "${HELIOS_ROOT}/Cargo.toml" \
  --target x86_64-pc-windows-gnu \
  "${CARGO_PKGS[@]}"

BUILD_X86=0
if [[ "${SKIP_X86}" -eq 0 ]]; then
  if rustup target list --installed 2>/dev/null | grep -qx 'i686-pc-windows-gnu'; then
    echo "[helios-win-bundle] Cross-compiling 32-bit WOW64 Vulkan ICD (i686-pc-windows-gnu)..."
    cargo build --release --manifest-path "${HELIOS_ROOT}/Cargo.toml" \
      --target i686-pc-windows-gnu \
      -p helios-vk-icd
    BUILD_X86=1
  elif [[ "${STRICT}" -eq 1 ]]; then
    echo "ERROR: rustup target i686-pc-windows-gnu is not installed (run: rustup target add i686-pc-windows-gnu)" >&2
    exit 1
  else
    echo "[helios-win-bundle] WARN: i686-pc-windows-gnu target not installed; skipping 32-bit WOW64 ICD."
  fi
fi

rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}/bin"

X64_DIR="${HELIOS_ROOT}/target/x86_64-pc-windows-gnu/release"
X86_DIR="${HELIOS_ROOT}/target/i686-pc-windows-gnu/release"

cp -f "${X64_DIR}/helios_vk_icd.dll" "${OUT_DIR}/bin/helios_vk_icd.dll"

# Stage Demantoid-built Windows binaries (helios-guest-agent.exe / helios-ctl.exe) when present
# or cross-compiled via Demantoid Win64 toolchain (`DM_WIN64_RT_LIB` + `DM_BIN`).
DM_BIN_RESOLVED="${DM_BIN:-$(command -v dm 2>/dev/null || true)}"
if [[ -z "${DM_BIN_RESOLVED}" && -x "${HELIOS_ROOT}/../../Demantoid/target/release/dm" ]]; then
  DM_BIN_RESOLVED="${HELIOS_ROOT}/../../Demantoid/target/release/dm"
fi
for dm_pkg in helios-guest-agent helios-ctl; do
  if [[ -f "${RUNTIMES_DIR}/bin/${dm_pkg}.exe" ]]; then
    cp -f "${RUNTIMES_DIR}/bin/${dm_pkg}.exe" "${OUT_DIR}/bin/${dm_pkg}.exe"
  elif [[ -n "${DM_BIN_RESOLVED}" && -n "${DM_WIN64_RT_LIB:-}" && -f "${DM_WIN64_RT_LIB}" && -x "$(command -v "${MINGW64_CC:-x86_64-w64-mingw32-gcc}" 2>/dev/null || true)" ]]; then
    echo "[helios-win-bundle] Cross-compiling Demantoid ${dm_pkg}.exe (x86_64-pc-windows-gnu)..."
    TMP_OBJ="${OUT_DIR}/bin/${dm_pkg}.obj"
    (cd "${HELIOS_ROOT}/dm/${dm_pkg}" && "${DM_BIN_RESOLVED}" build --verified -O3 --target x86_64-pc-windows-gnu -o "${TMP_OBJ}" src/main.dm)
    "${MINGW64_CC:-x86_64-w64-mingw32-gcc}" -O2 "${TMP_OBJ}" "${DM_WIN64_RT_LIB}" -lws2_32 -ladvapi32 -lbcrypt -luserenv -o "${OUT_DIR}/bin/${dm_pkg}.exe"
    rm -f "${TMP_OBJ}"
  elif [[ "${STRICT}" -eq 1 ]]; then
    echo "ERROR: missing ${dm_pkg}.exe (provide ${RUNTIMES_DIR}/bin/${dm_pkg}.exe or set DM_WIN64_RT_LIB for Demantoid Win64 linking)" >&2
    exit 1
  else
    echo "[helios-win-bundle] WARN: skipping ${dm_pkg}.exe (Demantoid Win64 runtime not configured; stage via --runtimes-dir or DM_WIN64_RT_LIB)."
  fi
done

if [[ "${WITH_CUDA}" -eq 1 && -f "${X64_DIR}/helios_cuda_icd.dll" ]]; then
  cp -f "${X64_DIR}/helios_cuda_icd.dll" "${OUT_DIR}/bin/helios_cuda_icd.dll"
fi

if [[ "${BUILD_X86}" -eq 1 && -f "${X86_DIR}/helios_vk_icd.dll" ]]; then
  cp -f "${X86_DIR}/helios_vk_icd.dll" "${OUT_DIR}/bin/helios_vk_icd_x86.dll"
fi

cp -f "${SCRIPT_DIR}/install-helios-guest.ps1" "${OUT_DIR}/install-helios-guest.ps1"
cp -f "${SCRIPT_DIR}/helios_icd_windows.json" "${OUT_DIR}/bin/helios_vk_icd.json"
if [[ -f "${SCRIPT_DIR}/helios_icd_windows_x86.json" ]]; then
  cp -f "${SCRIPT_DIR}/helios_icd_windows_x86.json" "${OUT_DIR}/bin/helios_vk_icd_x86.json"
fi
cp -f "${SCRIPT_DIR}/README.md" "${OUT_DIR}/README.md"

if [[ "${SKIP_SHM_DRIVER}" -eq 0 && -x "${SCRIPT_DIR}/helios-shm-win/build.sh" ]]; then
  if command -v "${MINGW64_CC:-x86_64-w64-mingw32-gcc}" >/dev/null 2>&1; then
    "${SCRIPT_DIR}/helios-shm-win/build.sh" --out "${OUT_DIR}/drivers/helios_shm"
  elif [[ "${STRICT}" -eq 1 ]]; then
    echo "ERROR: x86_64-w64-mingw32-gcc not found for helios_shm.sys build" >&2
    exit 1
  else
    echo "[helios-win-bundle] WARN: x86_64-w64-mingw32-gcc not found; skipping custom helios_shm.sys driver."
  fi
fi

if [[ "${SKIP_VGA_DRIVER}" -eq 0 && -x "${SCRIPT_DIR}/helios-vga-win/build.sh" ]]; then
  if command -v "${MINGW64_CC:-x86_64-w64-mingw32-gcc}" >/dev/null 2>&1; then
    "${SCRIPT_DIR}/helios-vga-win/build.sh" --out "${OUT_DIR}/drivers/helios_vga"
  elif [[ "${STRICT}" -eq 1 ]]; then
    echo "ERROR: x86_64-w64-mingw32-gcc not found for helios_vga.sys build" >&2
    exit 1
  else
    echo "[helios-win-bundle] WARN: x86_64-w64-mingw32-gcc not found; skipping custom helios_vga.sys driver."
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
