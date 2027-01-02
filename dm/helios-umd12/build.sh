#!/usr/bin/env bash
# Build & Verify Pure-Demantoid Windows D3D12 UMD (`helios_umd12.dll` x64 + `helios_umd12_32.dll` x86).
# Enforces:
#   1. Layer A: dm check, dm verify --all-modules --audit-specs --check-lock specs.lock, DM_ALLOC_DEBUG=1 dm test
#   2. Layer B1: Exact 0-byte ABI parity against helios/tests/abi_verify/wddm_ddi_ref.h on BOTH x64 & x86
#   3. Layer B2: PE32+ / PE32 security & stdcall ret $4 gate via helios/scripts/verify-windows-pe.py
#                (strictly kernel32.dll + ntdll.dll ONLY, 0 RWX, proper sret lowering on x64 & x86)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HELIOS_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DM="${DM_BIN:-${DM:-/home/andres/Proyects/Demantoid/target/release/dm}}"
CC64="${MINGW64_CC:-x86_64-w64-mingw32-gcc}"
CC32="${MINGW32_CC:-i686-w64-mingw32-gcc}"
VERIFY_PE="${HELIOS_ROOT}/scripts/verify-windows-pe.py"
EXTRACT_ABI="${HELIOS_ROOT}/tests/abi_verify/extract_c_abi.py"

BUILD_DIR="${OUT_DIR:-${SCRIPT_DIR}/build}"
mkdir -p "${BUILD_DIR}"

cd "${SCRIPT_DIR}"

echo "=== [1/5] Static Type/MVS/no_alloc Check (Linux + Win64 + Win32) ==="
"${DM}" check src/main.dm
"${DM}" check --target x86_64-pc-windows-gnu src/dll_entry.dm
"${DM}" check --target i686-pc-windows-gnu src/dll_entry.dm

echo "=== [2/5] Formal Verification Gate (--all-modules --audit-specs --check-lock) ==="
if [[ -f "${SCRIPT_DIR}/specs.lock" ]]; then
  "${DM}" verify --all-modules --audit-specs --check-lock "${SCRIPT_DIR}/specs.lock" src/main.dm
else
  "${DM}" verify --all-modules --audit-specs --lock-specs "${SCRIPT_DIR}/specs.lock" src/main.dm
fi

echo "=== [3/5] Host Unit & Deterministic PRNG Fuzzer Suite (DM_ALLOC_DEBUG=1) ==="
DM_ALLOC_DEBUG=1 "${DM}" test

FS_DEFSYM_X64=(
  -Wl,--defsym=dm_rt_str_slice=helios_fs_str_slice
  -Wl,--defsym=dm_rt_str_eq=helios_fs_str_eq
  -Wl,--defsym=dm_rt_string_new=helios_fs_string_new
  -Wl,--defsym=dm_rt_string_with_capacity=helios_fs_string_with_capacity
  -Wl,--defsym=dm_rt_string_clone=helios_fs_string_clone
  -Wl,--defsym=dm_rt_string_drop=helios_fs_string_drop
  -Wl,--defsym=dm_rt_string_push_byte=helios_fs_string_push_byte
  -Wl,--defsym=dm_rt_string_push_str=helios_fs_string_push_str
  -Wl,--defsym=dm_rt_str_to_string=helios_fs_str_to_string
  -Wl,--defsym=dm_rt_array_new=helios_fs_array_new
  -Wl,--defsym=dm_rt_array_with_capacity=helios_fs_array_with_capacity
  -Wl,--defsym=dm_rt_array_filled_zero=helios_fs_array_filled_zero
  -Wl,--defsym=dm_rt_array_grow_one=helios_fs_array_grow_one
  -Wl,--defsym=dm_rt_array_push=helios_fs_array_push
  -Wl,--defsym=dm_array_push=helios_fs_array_push
  -Wl,--defsym=dm_rt_array_get_ptr=helios_fs_array_get_ptr
  -Wl,--defsym=dm_array_get_ptr=helios_fs_array_get_ptr
  -Wl,--defsym=dm_rt_array_free=helios_fs_array_free
  -Wl,--defsym=dm_array_free=helios_fs_array_free
  -Wl,--defsym=dm_rt_array_oob_abort=helios_fs_array_oob_abort
  -Wl,--defsym=dm_array_oob_abort=helios_fs_array_oob_abort
  -Wl,--defsym=dm_rt_contract_fail=helios_fs_contract_fail
  -Wl,--defsym=__chkstk=___chkstk_ms
)
FS_DEFSYM_X86=(
  -Wl,--defsym=_dm_rt_str_slice=_helios_fs_str_slice
  -Wl,--defsym=_dm_rt_str_eq=_helios_fs_str_eq
  -Wl,--defsym=_dm_rt_string_new=_helios_fs_string_new
  -Wl,--defsym=_dm_rt_string_with_capacity=_helios_fs_string_with_capacity
  -Wl,--defsym=_dm_rt_string_clone=_helios_fs_string_clone
  -Wl,--defsym=_dm_rt_string_drop=_helios_fs_string_drop
  -Wl,--defsym=_dm_rt_string_push_byte=_helios_fs_string_push_byte
  -Wl,--defsym=_dm_rt_string_push_str=_helios_fs_string_push_str
  -Wl,--defsym=_dm_rt_str_to_string=_helios_fs_str_to_string
  -Wl,--defsym=_dm_rt_array_new=_helios_fs_array_new
  -Wl,--defsym=_dm_rt_array_with_capacity=_helios_fs_array_with_capacity
  -Wl,--defsym=_dm_rt_array_filled_zero=_helios_fs_array_filled_zero
  -Wl,--defsym=_dm_rt_array_grow_one=_helios_fs_array_grow_one
  -Wl,--defsym=_dm_rt_array_push=_helios_fs_array_push
  -Wl,--defsym=_dm_array_push=_helios_fs_array_push
  -Wl,--defsym=_dm_rt_array_get_ptr=_helios_fs_array_get_ptr
  -Wl,--defsym=_dm_array_get_ptr=_helios_fs_array_get_ptr
  -Wl,--defsym=_dm_rt_array_free=_helios_fs_array_free
  -Wl,--defsym=_dm_array_free=_helios_fs_array_free
  -Wl,--defsym=_dm_rt_array_oob_abort=_helios_fs_array_oob_abort
  -Wl,--defsym=_dm_array_oob_abort=_helios_fs_array_oob_abort
  -Wl,--defsym=_dm_rt_contract_fail=_helios_fs_contract_fail
)

echo "=== [4/5] Cross-Compile & Link helios_umd12.dll (x64) + helios_umd12_32.dll (x86) ==="
"${DM}" build --freestanding --no-runtime-contracts --target x86_64-pc-windows-gnu --features +sse,+sse2 -O2 --lto none \
  --emit-llvm "${BUILD_DIR}/helios_umd12_x64.ll" \
  src/dll_entry.dm -o "${BUILD_DIR}/helios_umd12_x64.o"
"${DM}" build --freestanding --no-runtime-contracts --target x86_64-pc-windows-gnu --features +sse,+sse2 -O2 --lto none \
  src/fs_rt_shim.dm -o "${BUILD_DIR}/fs_rt_shim_x64.o"

"${DM}" build --freestanding --no-runtime-contracts --target i686-pc-windows-gnu -O2 --lto none \
  --emit-llvm "${BUILD_DIR}/helios_umd12_x86.ll" \
  src/dll_entry.dm -o "${BUILD_DIR}/helios_umd12_x86.o"
"${DM}" build --freestanding --no-runtime-contracts --target i686-pc-windows-gnu -O2 --lto none \
  src/fs_rt_shim.dm -o "${BUILD_DIR}/fs_rt_shim_x86.o"

# Verify 16B & 20B sret lowering on BOTH x64 & x86 LLVM IR
for arch in x64 x86; do
  ll_file="${BUILD_DIR}/helios_umd12_${arch}.ll"
  grep -q 'sret(%struct.D3D12DDI_RESOURCE_ALLOCATION_INFO)' "${ll_file}" || {
    echo "ERROR: [${arch}] missing ptr sret(D3D12DDI_RESOURCE_ALLOCATION_INFO) lowering!" >&2
    exit 1
  }
  grep -q 'sret(%struct.D3D12DDI_HEAP_PROPERTIES)' "${ll_file}" || {
    echo "ERROR: [${arch}] missing ptr sret(D3D12DDI_HEAP_PROPERTIES) lowering!" >&2
    exit 1
  }
done
echo "  [PASS] Verified ptr sret(...) lowering for 16B D3D12DDI_RESOURCE_ALLOCATION_INFO & 20B D3D12DDI_HEAP_PROPERTIES (x64 + x86)"

# Regression gate: verify exact x86 __stdcall parameter arity for all 8 D3D12DDI_ADAPTERFUNCS
# (specifically PFND3D12DDI_DESTROYDEVICE(D3D12DDI_HDEVICE) = 1 ptr arg / ret $4, NOT 2 args / ret $8).
python3 - "${BUILD_DIR}/helios_umd12_x86.ll" <<'PY'
import re, sys
from pathlib import Path

ll = Path(sys.argv[1]).read_text(encoding="utf-8")
expected_arities = {
    "dm_fn_umd12_calc_private_device_size": 2,
    "dm_fn_umd12_create_device": 2,
    "dm_fn_umd12_close_adapter": 1,
    "dm_fn_umd12_get_supported_versions": 3,
    "dm_fn_umd12_get_caps": 2,
    "dm_fn_umd12_get_optional_ddi_tables": 3,
    "dm_fn_umd12_fill_ddi_table": 6,
    "dm_fn_umd12_destroy_device": 1,
}
for fn, exp in expected_arities.items():
    m = re.search(rf"define\s+x86_stdcallcc\b[^\n]*@{fn}\((.*)\)\s*(?:#\d+\s*)?\{{", ll)
    if not m:
        raise SystemExit(f"ERROR: [x86] missing x86_stdcallcc definition for @{fn}")
    actual = len(re.findall(r"%arg_[A-Za-z0-9_]+", m.group(1)))
    if actual != exp:
        raise SystemExit(f"ERROR: [x86] @{fn} has {actual} stdcall args, expected {exp}!")
print("  [PASS] Verified exact x86 __stdcall arity for all 8 D3D12DDI_ADAPTERFUNCS (DestroyDevice = 1 arg / ret $4)")
PY

"${CC64}" -shared -nostdlib -Wl,--entry,DllMain \
  -Wl,--dynamicbase,--nxcompat,--high-entropy-va \
  "${FS_DEFSYM_X64[@]}" \
  -o "${BUILD_DIR}/helios_umd12.dll" \
  "${BUILD_DIR}/helios_umd12_x64.o" "${BUILD_DIR}/fs_rt_shim_x64.o" "${SCRIPT_DIR}/helios_umd12.def" \
  -lgcc -lkernel32 -lntdll

"${CC32}" -shared -nostdlib -Wl,--entry,_DllMain@12 \
  -Wl,--enable-stdcall-fixup -Wl,--kill-at \
  -Wl,--dynamicbase,--nxcompat \
  "${FS_DEFSYM_X86[@]}" \
  -o "${BUILD_DIR}/helios_umd12_32.dll" \
  "${BUILD_DIR}/helios_umd12_x86.o" "${BUILD_DIR}/fs_rt_shim_x86.o" "${SCRIPT_DIR}/helios_umd12.def" \
  -lgcc -lkernel32 -lntdll

echo "=== [5/5] Layer B2 PE Gate & Layer B1 Cross-ABI 0-Byte Parity Gate ==="
python3 "${VERIFY_PE}" --kind umd-d3d --arch x64 \
  --require-exports OpenAdapter12 \
  "${BUILD_DIR}/helios_umd12.dll"

python3 "${VERIFY_PE}" --kind umd-d3d --arch x86 \
  --require-stdcall-exports OpenAdapter12 \
  "${BUILD_DIR}/helios_umd12_32.dll"

# Extract actual Demantoid LLVM IR constant-folded Mem.size_of/align_of/offset_of for x64 & x86
"${DM}" build --target x86_64-pc-windows-gnu --features +sse,+sse2 -O2 --lto none \
  --emit-llvm "${BUILD_DIR}/abi_probe_x64.ll" \
  src/abi_probe.dm -o "${BUILD_DIR}/abi_probe_x64.o"

"${DM}" build --target i686-pc-windows-gnu -O2 --lto none \
  --emit-llvm "${BUILD_DIR}/abi_probe_x86.ll" \
  src/abi_probe.dm -o "${BUILD_DIR}/abi_probe_x86.o"

python3 - "${BUILD_DIR}/abi_probe_x64.ll" "${BUILD_DIR}/abi_probe_x86.ll" "${BUILD_DIR}/dm_umd12_abi.json" <<'PY'
import json, re, sys
from pathlib import Path

def parse_ll(path: Path):
    text = path.read_text(encoding="utf-8")
    fn_re = re.compile(r"define\b[^\n]*@(abi_(?:sizeof|alignof|offsetof)__[A-Za-z0-9_]+)\(\)[^{]*\{(.*?)\}", re.S)
    ret_re = re.compile(r"\bret\s+i64\s+(-?\d+)\b")
    structs = {}
    for m in fn_re.finditer(text):
        sym = m.group(1)
        rm = ret_re.search(m.group(2))
        if not rm:
            raise RuntimeError(f"Could not find folded `ret i64 N` for {sym} in {path}")
        val = int(rm.group(1))
        parts = sym.split("__")
        kind = parts[0]
        sname = parts[1]
        entry = structs.setdefault(sname, {"fields": {}})
        if kind == "abi_sizeof":
            entry["size"] = val
        elif kind == "abi_alignof":
            entry["align"] = val
        elif kind == "abi_offsetof":
            entry["fields"][parts[2]] = val
    return structs

doc = {
    "schema_version": 1,
    "targets": {
        "x64": {"structs": parse_ll(Path(sys.argv[1]))},
        "x86": {"structs": parse_ll(Path(sys.argv[2]))},
    },
}
Path(sys.argv[3]).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(f"  [PASS] Extracted Demantoid ABI JSON for {len(doc['targets']['x64']['structs'])} structs across x64 + x86")
PY

python3 "${EXTRACT_ABI}" --quiet --diff-dm-json "${BUILD_DIR}/dm_umd12_abi.json"

echo ""
echo "ALL HELIOS UMD12 GATES PASSED!"
ls -lh "${BUILD_DIR}/helios_umd12.dll" "${BUILD_DIR}/helios_umd12_32.dll"
