#!/usr/bin/env bash
# Build & verify pure-Demantoid Windows x64 WDDM 2.0/2.1 Kernel-Mode Driver (`helios_kmd.sys`).
#
# Usage:
#   ./helios/dm/helios-kmd/build.sh [--out <dir>] [--skip-verify]
#   DM_BIN=/path/to/dm OUT_DIR=/path/to/stage ./helios/dm/helios-kmd/build.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HELIOS_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/build}"
SKIP_VERIFY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out)
      OUT_DIR="$2"
      shift 2
      ;;
    --skip-verify)
      SKIP_VERIFY=1
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--out <dir>] [--skip-verify]"
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

DM_BIN="${DM_BIN:-/home/andres/Proyects/Demantoid/target/release/dm}"
if [[ ! -x "${DM_BIN}" ]]; then
  DM_BIN="$(command -v dm || true)"
fi
if [[ -z "${DM_BIN}" || ! -x "${DM_BIN}" ]]; then
  echo "ERROR: Demantoid compiler (dm) not found. Set DM_BIN=/path/to/dm." >&2
  exit 1
fi

CC="${MINGW64_CC:-x86_64-w64-mingw32-gcc}"
if ! command -v "${CC}" >/dev/null 2>&1; then
  echo "ERROR: ${CC} not found. Install mingw-w64." >&2
  exit 1
fi

VERIFY_PE="${HELIOS_ROOT}/scripts/verify-windows-pe.py"
EXTRACT_ABI="${HELIOS_ROOT}/tests/abi_verify/extract_c_abi.py"

mkdir -p "${OUT_DIR}"
OBJ_PATH="${OUT_DIR}/helios_kmd.o"
SYS_PATH="${OUT_DIR}/helios_kmd.sys"
INF_PATH="${OUT_DIR}/helios_kmd.inf"

# 1. Verify zero C/H files in package
BAD_C="$(find "${SCRIPT_DIR}" -maxdepth 3 \( -name '*.c' -o -name '*.h' -o -name '*.cpp' -o -name '*.S' \) || true)"
if [[ -n "${BAD_C}" ]]; then
  echo "ERROR: helios-kmd must be 100% pure Demantoid (found C/ASM files): ${BAD_C}" >&2
  exit 1
fi

# 2. Layer A: Formal verification & spec-lock check
if [[ "${SKIP_VERIFY}" -eq 0 ]]; then
  echo "[helios-kmd] [1/4] Layer A: dm verify --all-modules --audit-specs + specs.lock..."
  if [[ -f "${SCRIPT_DIR}/specs.lock" ]]; then
    (cd "${SCRIPT_DIR}" && "${DM_BIN}" verify --all-modules --audit-specs --check-lock specs.lock src/main.dm)
  else
    (cd "${SCRIPT_DIR}" && "${DM_BIN}" verify --all-modules --audit-specs src/main.dm)
  fi
fi

# 3. Compile pure freestanding Windows x64 COFF object (0 XMM, 0 ___chkstk_ms, noimplicitfloat)
echo "[helios-kmd] [2/4] Compiling freestanding Windows x64 object (${OBJ_PATH})..."
(cd "${SCRIPT_DIR}" && "${DM_BIN}" build \
  --freestanding \
  --target x86_64-pc-windows-gnu \
  -O2 --lto none \
  src/main.dm \
  -o "${OBJ_PATH}")

# 4. Link WDM PE32+ kernel driver strictly against ntoskrnl.exe + hal.dll
echo "[helios-kmd] [3/4] Linking helios_kmd.sys (ntoskrnl.exe + hal.dll ONLY)..."
"${CC}" \
  -shared -nostdlib \
  -Wl,--subsystem,native:10.0 \
  -Wl,--entry,DriverEntry \
  -Wl,--image-base,0x140000000 \
  -Wl,--file-alignment,0x200 \
  -Wl,--section-alignment,0x1000 \
  -Wl,--dynamicbase,--nxcompat,--high-entropy-va \
  -Wl,--exclude-all-symbols \
  -o "${SYS_PATH}" \
  "${OBJ_PATH}" \
  -lntoskrnl -lhal

# Finalize WDM PE32+ header: clear IMAGE_FILE_DLL, set WDM_DRIVER|NX_COMPAT|DYNAMIC_BASE|HIGH_ENTROPY_VA, patch CheckSum
python3 - "${SYS_PATH}" <<'PY'
import struct, sys

path = sys.argv[1]
data = bytearray(open(path, "rb").read())
pe_off = struct.unpack_from("<I", data, 0x3C)[0]
assert data[pe_off:pe_off + 4] == b"PE\x00\x00", "invalid PE signature"

# COFF FileHeader.Characteristics: clear IMAGE_FILE_DLL (0x2000)
chars_off = pe_off + 4 + 18
chars = struct.unpack_from("<H", data, chars_off)[0] & ~0x2000
struct.pack_into("<H", data, chars_off, chars)

# PE32+ OptionalHeader.DllCharacteristics: WDM_DRIVER | NX_COMPAT | DYNAMIC_BASE | HIGH_ENTROPY_VA
opt_off = pe_off + 24
assert struct.unpack_from("<H", data, opt_off)[0] == 0x020B, "expected PE32+"
dll_chars_off = opt_off + 70
dll_chars = struct.unpack_from("<H", data, dll_chars_off)[0] | 0x2000 | 0x0100 | 0x0040 | 0x0020
struct.pack_into("<H", data, dll_chars_off, dll_chars)

# Standard Windows MapFileAndCheckSum
csum_off = opt_off + 64
struct.pack_into("<I", data, csum_off, 0)
padded = bytes(data) + (b"\x00" if len(data) % 2 else b"")
acc = 0
for i in range(0, len(padded), 2):
    acc += padded[i] | (padded[i + 1] << 8)
    acc = (acc & 0xFFFF) + (acc >> 16)
acc = (acc & 0xFFFF) + (acc >> 16)
checksum = (acc + len(data)) & 0xFFFFFFFF
struct.pack_into("<I", data, csum_off, checksum)

open(path, "wb").write(data)
print(f"[helios-kmd] Finalized WDM PE32+: Chars=0x{chars:04X} DllChars=0x{dll_chars:04X} CheckSum=0x{checksum:08X} ({len(data)} bytes)")
PY

cp -f "${SCRIPT_DIR}/helios_kmd.inf" "${INF_PATH}"

# 5. Layer B2 PE Security & Disassembly Gate + Layer B1 Cross-ABI C Oracle Diff
echo "[helios-kmd] [4/4] Layer B1 + B2 Gates..."
if [[ -f "${VERIFY_PE}" ]]; then
  python3 "${VERIFY_PE}" --kind kmd "${SYS_PATH}"
fi

if [[ "${SKIP_VERIFY}" -eq 0 && -f "${EXTRACT_ABI}" && -f "${SCRIPT_DIR}/tests/abi_probe.dm" ]]; then
  TMP_LL="${OUT_DIR}/abi_probe_x64.ll"
  TMP_OBJ="${OUT_DIR}/abi_probe_x64.o"
  TMP_JSON="${OUT_DIR}/dm_kmd_abi_x64.json"
  (cd "${SCRIPT_DIR}" && "${DM_BIN}" build --target x86_64-pc-windows-gnu -O2 --lto none \
    --emit-llvm "${TMP_LL}" tests/abi_probe.dm -o "${TMP_OBJ}")
  python3 - "${TMP_LL}" "${TMP_JSON}" <<'PY'
import json, re, sys
ll = open(sys.argv[1], encoding="utf-8").read()
structs = {}
for m in re.finditer(r"define\b[^\n]*@(dm_(sz|al|off)__([A-Za-z0-9_]+))\(\)[^{]*\{([^}]*)\}", ll, re.S):
    kind, rest, body = m.group(2), m.group(3), m.group(4)
    rm = re.search(r"ret\s+i64\s+(\d+)", body)
    if not rm:
        raise SystemExit(f"Could not extract folded constant from {m.group(1)}:\n{body}")
    val = int(rm.group(1))
    if kind == "sz":
        structs.setdefault(rest, {"fields": {}})["size"] = val
    elif kind == "al":
        structs.setdefault(rest, {"fields": {}})["align"] = val
    else:
        sname, fname = rest.split("__", 1)
        structs.setdefault(sname, {"fields": {}})["fields"][fname] = val
doc = {"arch": "x64", "structs": structs}
open(sys.argv[2], "w", encoding="utf-8").write(json.dumps(doc, indent=2, sort_keys=True) + "\n")
print(f"[helios-kmd] Extracted {len(structs)} Windows x64 Demantoid struct layouts -> {sys.argv[2]}")
PY
  python3 "${EXTRACT_ABI}" --arch x64 --quiet --diff-dm-json "${TMP_JSON}"
  rm -f "${TMP_LL}" "${TMP_OBJ}" "${TMP_JSON}"
fi

rm -f "${OBJ_PATH}"
echo "[helios-kmd] Built & verified: ${SYS_PATH} + ${INF_PATH}"
