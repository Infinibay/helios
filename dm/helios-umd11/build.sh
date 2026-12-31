#!/usr/bin/env bash
# Pure-Demantoid D3D11.1 + DXGI 1.5 WDDM 2.x UMD Cross-Build & Layer B Gate
# Builds BOTH x64 `helios_umd11.dll` AND x86 WoW64 `helios_umd11_32.dll`,
# validates PE imports/sections/exports/stdcall ret $N via verify-windows-pe.py,
# and verifies 0-byte cross-ABI struct layout parity against wddm_ddi_ref.h via extract_c_abi.py!
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HELIOS_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DM="${DM:-/home/andres/Proyects/Demantoid/target/release/dm}"
CC64="${MINGW64_CC:-x86_64-w64-mingw32-gcc}"
CC32="${MINGW32_CC:-i686-w64-mingw32-gcc}"
VERIFY_PE="${HELIOS_ROOT}/scripts/verify-windows-pe.py"
EXTRACT_ABI="${HELIOS_ROOT}/tests/abi_verify/extract_c_abi.py"
OUT_DIR="${SCRIPT_DIR}/build"

mkdir -p "${OUT_DIR}"

echo "=== [1/4] Compile freestanding Windows x64 helios_umd11.dll ==="
"${DM}" build --freestanding --target x86_64-pc-windows-gnu --features +sse,+sse2 -O2 --lto none \
  "${SCRIPT_DIR}/src/win32_dll.dm" -o "${OUT_DIR}/helios_umd11_x64.o"

"${CC64}" -O2 -shared -nostdlib \
  -Wl,--entry,DllMain \
  -Wl,--defsym,dm_rt_array_new=helios_dm_rt_array_new \
  -Wl,--defsym,dm_rt_array_with_capacity=helios_dm_rt_array_with_capacity \
  -Wl,--defsym,dm_rt_array_grow_one=helios_dm_rt_array_grow_one \
  -Wl,--defsym,dm_array_push=helios_dm_array_push \
  -Wl,--defsym,dm_array_get_ptr=helios_dm_array_get_ptr \
  -Wl,--defsym,dm_array_free=helios_dm_array_free \
  -Wl,--defsym,dm_rt_string_with_capacity=helios_dm_rt_string_with_capacity \
  -Wl,--defsym,dm_rt_string_push_byte=helios_dm_rt_string_push_byte \
  -Wl,--defsym,dm_rt_string_push_str=helios_dm_rt_string_push_str \
  -Wl,--defsym,dm_rt_string_clone=helios_dm_rt_string_clone \
  -Wl,--defsym,dm_rt_string_drop=helios_dm_rt_string_drop \
  -Wl,--defsym,dm_rt_str_to_string=helios_dm_rt_str_to_string \
  -Wl,--defsym,dm_rt_str_eq=helios_dm_rt_str_eq \
  -Wl,--defsym,dm_rt_str_slice=helios_dm_rt_str_slice \
  -Wl,--defsym,dm_rt_puts_str=helios_dm_rt_puts_str \
  -Wl,--defsym,__chkstk=___chkstk_ms \
  -Wl,--dynamicbase,--nxcompat,--high-entropy-va \
  -o "${OUT_DIR}/helios_umd11.dll" \
  "${OUT_DIR}/helios_umd11_x64.o" \
  "${SCRIPT_DIR}/helios_umd11.def" \
  -lgcc -lkernel32 -lntdll

python3 "${VERIFY_PE}" --kind umd-d3d --arch x64 \
  --require-exports OpenAdapter10_2,OpenAdapter \
  "${OUT_DIR}/helios_umd11.dll"

echo "=== [2/4] Compile freestanding Windows x86 WoW64 helios_umd11_32.dll ==="
"${DM}" build --freestanding --target i686-pc-windows-gnu -O2 --lto none \
  "${SCRIPT_DIR}/src/win32_dll.dm" -o "${OUT_DIR}/helios_umd11_x86.o"

"${CC32}" -O2 -shared -nostdlib \
  -Wl,--entry,_DllMain@12 \
  -Wl,--defsym,_dm_rt_array_new=_helios_dm_rt_array_new \
  -Wl,--defsym,_dm_rt_array_with_capacity=_helios_dm_rt_array_with_capacity \
  -Wl,--defsym,_dm_rt_array_grow_one=_helios_dm_rt_array_grow_one \
  -Wl,--defsym,_dm_array_push=_helios_dm_array_push \
  -Wl,--defsym,_dm_array_get_ptr=_helios_dm_array_get_ptr \
  -Wl,--defsym,_dm_array_free=_helios_dm_array_free \
  -Wl,--defsym,_dm_rt_string_with_capacity=_helios_dm_rt_string_with_capacity \
  -Wl,--defsym,_dm_rt_string_push_byte=_helios_dm_rt_string_push_byte \
  -Wl,--defsym,_dm_rt_string_push_str=_helios_dm_rt_string_push_str \
  -Wl,--defsym,_dm_rt_string_clone=_helios_dm_rt_string_clone \
  -Wl,--defsym,_dm_rt_string_drop=_helios_dm_rt_string_drop \
  -Wl,--defsym,_dm_rt_str_to_string=_helios_dm_rt_str_to_string \
  -Wl,--defsym,_dm_rt_str_eq=_helios_dm_rt_str_eq \
  -Wl,--defsym,_dm_rt_str_slice=_helios_dm_rt_str_slice \
  -Wl,--defsym,_dm_rt_puts_str=_helios_dm_rt_puts_str \
  -Wl,--defsym,___udivdi3=_helios_udivdi3 \
  -Wl,--defsym,___umoddi3=_helios_umoddi3 \
  -Wl,--defsym,___divdi3=_helios_divdi3 \
  -Wl,--defsym,___moddi3=_helios_moddi3 \
  -Wl,--enable-stdcall-fixup \
  -Wl,--kill-at \
  -Wl,--dynamicbase,--nxcompat \
  -o "${OUT_DIR}/helios_umd11_32.dll" \
  "${OUT_DIR}/helios_umd11_x86.o" \
  "${SCRIPT_DIR}/helios_umd11.def" \
  -lgcc -lkernel32 -lntdll

python3 "${VERIFY_PE}" --kind umd-d3d --arch x86 \
  --require-stdcall-exports OpenAdapter10_2,OpenAdapter \
  "${OUT_DIR}/helios_umd11_32.dll"

echo "=== [3/4] Extract Demantoid x64 + x86 ABI layouts & diff against wddm_ddi_ref.h ==="
"${DM}" build --freestanding --target x86_64-pc-windows-gnu --features +sse,+sse2 -O2 --lto none \
  --emit-llvm "${OUT_DIR}/abi_probe_x64.ll" \
  "${SCRIPT_DIR}/src/abi_probe.dm" -o "${OUT_DIR}/abi_probe_x64.o"

"${DM}" build --freestanding --target i686-pc-windows-gnu -O2 --lto none \
  --emit-llvm "${OUT_DIR}/abi_probe_x86.ll" \
  "${SCRIPT_DIR}/src/abi_probe.dm" -o "${OUT_DIR}/abi_probe_x86.o"

python3 - "${OUT_DIR}/abi_probe_x64.ll" "${OUT_DIR}/abi_probe_x86.ll" "${OUT_DIR}/umd11_dm_abi.json" <<'PY'
import json, re, sys
from pathlib import Path

def parse_ll(ll_path: Path):
    text = ll_path.read_text(encoding="utf-8")
    structs = {}
    fn_re = re.compile(r'define\b[^@]*@"?(abi_(?:sizeof|alignof|offsetof)__[A-Za-z0-9_]+)"?\([^)]*\)[^{]*\{(.*?)\n\}', re.S)
    ret_re = re.compile(r'\bret\s+i64\s+(-?\d+)\b')
    for m in fn_re.finditer(text):
        sym, body = m.group(1), m.group(2)
        rm = ret_re.search(body)
        if not rm:
            raise RuntimeError(f"Could not find folded ret i64 in @{sym}")
        val = int(rm.group(1))
        if sym.startswith("abi_sizeof__"):
            sname = sym[len("abi_sizeof__"):]
            structs.setdefault(sname, {"fields": {}})["size"] = val
        elif sym.startswith("abi_alignof__"):
            sname = sym[len("abi_alignof__"):]
            structs.setdefault(sname, {"fields": {}})["align"] = val
        elif sym.startswith("abi_offsetof__"):
            rest = sym[len("abi_offsetof__"):]
            sname, fname = rest.split("__", 1)
            structs.setdefault(sname, {"fields": {}})["fields"][fname] = val
    return structs

doc = {
    "schema_version": 1,
    "targets": {
        "x64": {"structs": parse_ll(Path(sys.argv[1]))},
        "x86": {"structs": parse_ll(Path(sys.argv[2]))},
    },
}
Path(sys.argv[3]).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(f"Extracted {len(doc['targets']['x64']['structs'])} structs for x64 + x86 -> {sys.argv[3]}")
PY

python3 "${EXTRACT_ABI}" --quiet --check-invariants --diff-dm-json "${OUT_DIR}/umd11_dm_abi.json"

echo "=== [4/4] ALL HELIOS UMD11 BUILD & LAYER B GATES PASSED ==="
ls -lh "${OUT_DIR}/helios_umd11.dll" "${OUT_DIR}/helios_umd11_32.dll"
