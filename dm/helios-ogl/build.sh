#!/usr/bin/env bash
# Build & Verify Pure-Demantoid Windows OpenGL 4.6 WGL ICD (helios_ogl.dll x64 + helios_ogl_32.dll x86 WoW64).
# Enforces Layer A (dm check, dm verify --all-modules --audit-specs --check-lock specs.lock, dm test)
# and Layer B (extract_c_abi.py --diff-dm-json 0-byte drift + verify-windows-pe.py --kind umd-ogl).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HELIOS_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DM_BIN="${DM_BIN:-/home/andres/Proyects/Demantoid/target/release/dm}"
VERIFY_PE="${HELIOS_ROOT}/scripts/verify-windows-pe.py"
EXTRACT_ABI="${HELIOS_ROOT}/tests/abi_verify/extract_c_abi.py"
MINGW64_CC="${MINGW64_CC:-x86_64-w64-mingw32-gcc}"
MINGW32_CC="${MINGW32_CC:-i686-w64-mingw32-gcc}"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/build}"
mkdir -p "${OUT_DIR}"

DRV_EXPORTS="DrvValidateVersion,DrvSetCallbackProcs,DrvDescribePixelFormat,DrvSetPixelFormat,DrvCreateContext,DrvCreateLayerContext,DrvDeleteContext,DrvSetContext,DrvReleaseContext,DrvCopyContext,DrvShareLists,DrvGetProcAddress,DrvSwapBuffers,DrvSwapLayerBuffers,DrvPresentBuffers,DrvDescribeLayerPlane,DrvSetLayerPaletteEntries,DrvGetLayerPaletteEntries,DrvRealizeLayerPalette,DrvNotify"

cd "${SCRIPT_DIR}"

echo "=== [1/5] Layer A: dm check (Linux + Win64 + Win32) + formal verification (--all-modules --audit-specs) ==="
"${DM_BIN}" check src/main.dm
"${DM_BIN}" check --target x86_64-pc-windows-gnu src/dll_entry.dm
"${DM_BIN}" check --target i686-pc-windows-gnu src/dll_entry.dm
if [[ -f specs.lock ]]; then
  "${DM_BIN}" verify --all-modules --audit-specs --check-lock specs.lock src/main.dm
else
  "${DM_BIN}" verify --all-modules --audit-specs --lock-specs specs.lock src/main.dm
fi

echo "=== [2/5] Layer A: Unit & Fuzz Tests (DM_ALLOC_DEBUG=1 dm test) ==="
DM_ALLOC_DEBUG=1 "${DM_BIN}" test tests/helios_ogl_test.dm

echo "=== [3/5] Layer B1: Cross-ABI Parity (x64 + x86 vs wddm_ddi_ref.h) ==="
"${DM_BIN}" build --freestanding --no-runtime-contracts -O2 --lto none \
  --target x86_64-pc-windows-gnu --emit-llvm "${OUT_DIR}/abi_probe_x64.ll" \
  -o "${OUT_DIR}/abi_probe_x64.o" src/abi_probe.dm
"${DM_BIN}" build --freestanding --no-runtime-contracts -O2 --lto none \
  --target i686-pc-windows-gnu --emit-llvm "${OUT_DIR}/abi_probe_x86.ll" \
  -o "${OUT_DIR}/abi_probe_x86.o" src/abi_probe.dm

python3 - "${OUT_DIR}/abi_probe_x64.ll" "${OUT_DIR}/abi_probe_x86.ll" "${OUT_DIR}/dm_ogl_abi.json" <<'PY'
import json, re, sys
from pathlib import Path

def parse_ll(path: str):
    txt = Path(path).read_text(encoding="utf-8")
    vals = {}
    for blk in txt.split("define "):
        m_fn = re.search(r"@(abi_[A-Za-z0-9_]+)\(\)", blk)
        if not m_fn:
            continue
        m_ret = re.search(r"ret i64 (\d+)", blk)
        if m_ret:
            vals[m_fn.group(1)] = int(m_ret.group(1))
    return vals

def build_target(vals):
    structs = {}
    for k, v in vals.items():
        if k.startswith("abi_sz_"):
            name = k[len("abi_sz_"):]
            structs.setdefault(name, {"fields": {}})["size"] = v
        elif k.startswith("abi_al_"):
            name = k[len("abi_al_"):]
            structs.setdefault(name, {"fields": {}})["align"] = v
        elif k.startswith("abi_off_"):
            rest = k[len("abi_off_"):]
            sname, fname = rest.split("_", 1)
            structs.setdefault(sname, {"fields": {}})["fields"][fname] = v
    return {
        "pointer_size": vals["abi_ptr_size"],
        "u64_align": vals["abi_u64_align"],
        "structs": structs,
    }

doc = {
    "targets": {
        "x64": build_target(parse_ll(sys.argv[1])),
        "x86": build_target(parse_ll(sys.argv[2])),
    }
}
Path(sys.argv[3]).write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")
PY

python3 "${EXTRACT_ABI}" --check-invariants --diff-dm-json "${OUT_DIR}/dm_ogl_abi.json"

echo "=== [4/5] Layer B2: Build & Gate helios_ogl.dll (x64 PE32+) ==="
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

"${DM_BIN}" build --freestanding --no-runtime-contracts -O2 --lto none \
  --target x86_64-pc-windows-gnu --features +sse,+sse2 -o "${OUT_DIR}/helios_ogl_x64.o" src/dll_entry.dm
"${DM_BIN}" build --freestanding --no-runtime-contracts -O2 --lto none \
  --target x86_64-pc-windows-gnu --features +sse,+sse2 -o "${OUT_DIR}/fs_rt_shim_x64.o" src/fs_rt_shim.dm
"${MINGW64_CC}" -shared -nostdlib \
  -Wl,--entry,DllMain -Wl,--dynamicbase,--nxcompat,--high-entropy-va "${FS_DEFSYM_X64[@]}" \
  -o "${OUT_DIR}/helios_ogl.dll" "${OUT_DIR}/helios_ogl_x64.o" "${OUT_DIR}/fs_rt_shim_x64.o" "${SCRIPT_DIR}/helios_ogl.def" \
  -lgcc -lkernel32 -lntdll -lgdi32 -luser32

python3 "${VERIFY_PE}" --kind umd-ogl --arch x64 \
  --require-exports "${DRV_EXPORTS}" "${OUT_DIR}/helios_ogl.dll"

echo "=== [5/5] Layer B2: Build & Gate helios_ogl_32.dll (x86 WoW64 PE32, __stdcall ret \$N) ==="
"${DM_BIN}" build --freestanding --no-runtime-contracts -O2 --lto none \
  --target i686-pc-windows-gnu -o "${OUT_DIR}/helios_ogl_x86.o" src/dll_entry.dm
"${DM_BIN}" build --freestanding --no-runtime-contracts -O2 --lto none \
  --target i686-pc-windows-gnu -o "${OUT_DIR}/fs_rt_shim_x86.o" src/fs_rt_shim.dm
"${MINGW32_CC}" -shared -nostdlib \
  -Wl,--entry,_DllMain@12 -Wl,--enable-stdcall-fixup -Wl,--kill-at -Wl,--dynamicbase,--nxcompat "${FS_DEFSYM_X86[@]}" \
  -o "${OUT_DIR}/helios_ogl_32.dll" "${OUT_DIR}/helios_ogl_x86.o" "${OUT_DIR}/fs_rt_shim_x86.o" "${SCRIPT_DIR}/helios_ogl.def" \
  -lgcc -lkernel32 -lntdll -lgdi32 -luser32

python3 "${VERIFY_PE}" --kind umd-ogl --arch x86 \
  --require-stdcall-exports "${DRV_EXPORTS}" "${OUT_DIR}/helios_ogl_32.dll"

echo "ALL helios-ogl GATES PASSED (Layer A + Layer B1 ABI + Layer B2 x64 & x86 PE)!"
