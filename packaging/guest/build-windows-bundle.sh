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
WITH_WDDM="auto"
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
  --with-wddm           Require & cross-compile WDDM 2.x helios_kmd.sys + 6 UMD DLLs + PE gate
  --skip-wddm           Skip WDDM 2.x helios_kmd.sys / UMD DLL builds even when present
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
    --with-wddm)
      WITH_WDDM="1"
      shift
      ;;
    --skip-wddm)
      WITH_WDDM="0"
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

# Preserve any pre-staged Linux guest bundle under ${OUT_DIR}/linux while cleaning Windows staging dirs.
mkdir -p "${OUT_DIR}"
rm -rf "${OUT_DIR}/bin" "${OUT_DIR}/drivers" "${OUT_DIR}/dxvk" "${OUT_DIR}/vkd3d" "${OUT_DIR}/zink" \
       "${OUT_DIR}/install-helios-guest.ps1" "${OUT_DIR}/README.md" "${OUT_DIR}/VulkanRT-Installer.exe" \
       "${OUT_DIR}/SHA256SUMS.txt"
mkdir -p "${OUT_DIR}/bin"
TMP_BUILD="$(mktemp -d)"
trap 'rm -rf "${TMP_BUILD}"' EXIT

echo "[helios-win-bundle] Using Demantoid compiler: ${DM_BIN}"
echo "[helios-win-bundle] Verifying & cross-compiling Demantoid helios_vk_icd.dll (x86_64-pc-windows-gnu)..."
(
  cd "${HELIOS_ROOT}/dm/helios-vk-icd"
  "${DM_BIN}" verify --all-modules --check-lock specs.lock src/main.dm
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
    "${DM_BIN}" verify --all-modules --check-lock specs.lock src/main.dm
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
      "${DM_BIN}" verify --all-modules --check-lock specs.lock src/main.dm
      "${DM_BIN}" build --verified --no-runtime-contracts -O3 --lto full --target x86_64-pc-windows-gnu -o "${TMP_BUILD}/${dm_pkg}.o" src/main.dm
    )
    "${MINGW64_CC}" -O2 "${TMP_BUILD}/${dm_pkg}.o" "${DM_WIN64_RT_LIB}" -lws2_32 -ladvapi32 -lbcrypt -luserenv -o "${OUT_DIR}/bin/${dm_pkg}.exe"
  elif [[ -f "${HELIOS_ROOT}/target/x86_64-pc-windows-gnu/release/${dm_pkg}.exe" ]]; then
    echo "[helios-win-bundle] Staging prebuilt ${dm_pkg}.exe from target/x86_64-pc-windows-gnu/release/..."
    cp -f "${HELIOS_ROOT}/target/x86_64-pc-windows-gnu/release/${dm_pkg}.exe" "${OUT_DIR}/bin/${dm_pkg}.exe"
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

# RFC-0003 INT-03: Unified WDDM 2.x KMD (`helios_kmd.sys`) + 6 UMD DLLs + Layer B PE gate
WDDM_KMD_DIR="${HELIOS_ROOT}/dm/helios-kmd"
PE_VERIFY_PY="${HELIOS_ROOT}/scripts/verify-windows-pe.py"
SHOULD_BUILD_WDDM=0
if [[ "${WITH_WDDM}" == "1" ]]; then
  SHOULD_BUILD_WDDM=1
elif [[ "${WITH_WDDM}" == "auto" && -x "${WDDM_KMD_DIR}/build.sh" ]]; then
  SHOULD_BUILD_WDDM=1
fi

verify_wddm_pe() {
  local kind="$1"
  local arch="$2"
  local bin_path="$3"
  local stdcall_exports="${4:-}"
  if [[ ! -f "${PE_VERIFY_PY}" ]]; then
    echo "ERROR: Layer B PE gate missing at ${PE_VERIFY_PY}" >&2
    exit 1
  fi
  local args=(--kind "${kind}")
  if [[ "${kind}" != "kmd" ]]; then
    args+=(--arch "${arch}")
  fi
  if [[ -n "${stdcall_exports}" ]]; then
    args+=(--require-stdcall-exports "${stdcall_exports}")
  fi
  python3 "${PE_VERIFY_PY}" "${args[@]}" "${bin_path}"
}

if [[ "${SHOULD_BUILD_WDDM}" -eq 1 ]]; then
  if [[ ! -x "${WDDM_KMD_DIR}/build.sh" ]]; then
    echo "ERROR: --with-wddm requested but ${WDDM_KMD_DIR}/build.sh not found" >&2
    exit 1
  fi
  WDDM_STAGE="${OUT_DIR}/drivers/helios_kmd"
  mkdir -p "${WDDM_STAGE}"

  echo "[helios-win-bundle] Verifying & building RFC-0003 WDDM 2.x helios_kmd.sys..."
  if [[ -f "${WDDM_KMD_DIR}/specs.lock" && -f "${WDDM_KMD_DIR}/src/main.dm" ]]; then
    (cd "${WDDM_KMD_DIR}" && "${DM_BIN}" verify --all-modules --check-lock specs.lock src/main.dm)
  fi
  KMD_TMP_OUT="${TMP_BUILD}/wddm_kmd"
  mkdir -p "${KMD_TMP_OUT}"
  DM_BIN="${DM_BIN}" OUT_DIR="${KMD_TMP_OUT}" "${WDDM_KMD_DIR}/build.sh"
  for kmd_art in helios_kmd.sys helios_kmd.inf; do
    if [[ -f "${KMD_TMP_OUT}/${kmd_art}" ]]; then
      cp -f "${KMD_TMP_OUT}/${kmd_art}" "${WDDM_STAGE}/${kmd_art}"
    elif [[ -f "${WDDM_KMD_DIR}/build/${kmd_art}" ]]; then
      cp -f "${WDDM_KMD_DIR}/build/${kmd_art}" "${WDDM_STAGE}/${kmd_art}"
    elif [[ -f "${WDDM_KMD_DIR}/${kmd_art}" ]]; then
      cp -f "${WDDM_KMD_DIR}/${kmd_art}" "${WDDM_STAGE}/${kmd_art}"
    fi
  done
  if [[ ! -f "${WDDM_STAGE}/helios_kmd.sys" || ! -f "${WDDM_STAGE}/helios_kmd.inf" ]]; then
    echo "ERROR: helios-kmd build did not produce helios_kmd.sys + helios_kmd.inf in ${WDDM_STAGE}" >&2
    exit 1
  fi
  verify_wddm_pe "kmd" "x64" "${WDDM_STAGE}/helios_kmd.sys"

  # Cross-compile & PE-gate all 6 WDDM UMD DLLs (x64 + x86 WoW64) when each crate exists
  for umd_spec in \
    "helios-umd11|umd-d3d|helios_umd11.dll|helios_umd11_32.dll|OpenAdapter10_2" \
    "helios-ogl|umd-ogl|helios_ogl.dll|helios_ogl_32.dll|DrvValidateVersion,DrvSetContext" \
    "helios-umd12|umd-d3d|helios_umd12.dll|helios_umd12_32.dll|OpenAdapter12"; do
    IFS='|' read -r umd_pkg umd_kind dll64 dll32 x86_exports <<< "${umd_spec}"
    umd_dir="${HELIOS_ROOT}/dm/${umd_pkg}"
    if [[ -x "${umd_dir}/build.sh" ]]; then
      echo "[helios-win-bundle] Verifying & building WDDM UMD ${umd_pkg} (${dll64} + ${dll32})..."
      if [[ -f "${umd_dir}/specs.lock" && -f "${umd_dir}/src/main.dm" ]]; then
        (cd "${umd_dir}" && "${DM_BIN}" verify --all-modules --check-lock specs.lock src/main.dm)
      fi
      UMD_TMP_OUT="${TMP_BUILD}/wddm_${umd_pkg}"
      mkdir -p "${UMD_TMP_OUT}"
      DM_BIN="${DM_BIN}" OUT_DIR="${UMD_TMP_OUT}" "${umd_dir}/build.sh"
      for dll_name in "${dll64}" "${dll32}"; do
        if [[ -f "${UMD_TMP_OUT}/${dll_name}" ]]; then
          cp -f "${UMD_TMP_OUT}/${dll_name}" "${WDDM_STAGE}/${dll_name}"
        elif [[ -f "${umd_dir}/build/${dll_name}" ]]; then
          cp -f "${umd_dir}/build/${dll_name}" "${WDDM_STAGE}/${dll_name}"
        fi
      done
      if [[ -f "${WDDM_STAGE}/${dll64}" ]]; then
        verify_wddm_pe "${umd_kind}" "x64" "${WDDM_STAGE}/${dll64}"
      elif [[ "${STRICT}" -eq 1 ]]; then
        echo "ERROR: missing ${dll64} after ${umd_pkg}/build.sh" >&2
        exit 1
      fi
      if [[ "${SKIP_X86}" -eq 0 && -f "${WDDM_STAGE}/${dll32}" ]]; then
        verify_wddm_pe "${umd_kind}" "x86" "${WDDM_STAGE}/${dll32}" "${x86_exports}"
      elif [[ "${SKIP_X86}" -eq 0 && "${STRICT}" -eq 1 ]]; then
        echo "ERROR: missing ${dll32} after ${umd_pkg}/build.sh" >&2
        exit 1
      fi
    elif [[ "${WITH_WDDM}" == "1" && "${STRICT}" -eq 1 ]]; then
      echo "ERROR: --with-wddm --strict requires ${umd_dir}/build.sh" >&2
      exit 1
    fi
  done

  # Stage optional HeliosGop.rom if built
  for rom_cand in "${REPO_ROOT}/hyperion/build/HeliosGop.rom" "${WDDM_KMD_DIR}/build/HeliosGop.rom"; do
    if [[ -f "${rom_cand}" ]]; then
      cp -f "${rom_cand}" "${WDDM_STAGE}/HeliosGop.rom"
      break
    fi
  done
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
