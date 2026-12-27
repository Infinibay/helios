#!/usr/bin/env python3
"""
helios-shm-inspect.py — Raw host-side inspector for /dev/shm/helios/<vm_id>.shm.
Reads ShmSuperblock (0x0000), HostStatusBlock (0x1000), QueuePairControl[] (queue_table_offset),
BulkArenaHeader (bulk_arena_offset), and peeks at the next unread packet in any non-empty ring.
Works even if helios-host is deadlocked or stopped.
"""

import argparse
import json
import mmap
import os
import struct
import sys
import time


STATE_NAMES = {
    0: "UNINIT",
    1: "INIT",
    2: "READY",
    3: "ACTIVE",
    4: "SHUTDOWN",
    5: "ERROR",
}


def resolve_shm_path(target: str) -> str:
    if os.path.exists(target):
        return target
    candidates = [
        f"/dev/shm/helios/{target}.shm",
        f"/dev/shm/helios/{target}",
        f"/var/lib/docker/volumes/infinibay_helios_shm/_data/{target}.shm",
        f"/var/lib/docker/volumes/infinibay_helios_shm/_data/{target}",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(
        f"SHM file not found for '{target}' (checked: {', '.join(candidates)})"
    )


def peek_ring_packet(mm: mmap.mmap, ring_off: int, ring_cap: int, tail: int, head: int):
    pending = (head - tail) & 0xFFFFFFFFFFFFFFFF
    if pending < 32 or ring_cap == 0 or (ring_cap & (ring_cap - 1)) != 0:
        return None
    pos = tail & (ring_cap - 1)
    # Read 32-byte HeliosPacketHeader (wrapping if near end of ring)
    if pos + 32 <= ring_cap:
        raw = mm[ring_off + pos : ring_off + pos + 32]
    else:
        first = ring_cap - pos
        raw = mm[ring_off + pos : ring_off + ring_cap] + mm[ring_off : ring_off + (32 - first)]
    # HeliosPacketHeader: u32 total_len, u16 opcode, u16 flags, u64 seq_id, u64 context_id, u32 payload_len, u32 crc32c
    total_len, opcode, flags, seq_id, context_id, payload_len, crc32c = struct.unpack("<IHHQQII", raw)
    return {
        "total_len": total_len,
        "opcode": opcode,
        "opcode_hex": f"0x{opcode:04x}",
        "flags": flags,
        "seq_id": seq_id,
        "context_id": context_id,
        "payload_len": payload_len,
        "crc32c": f"0x{crc32c:08x}",
    }


def inspect_shm(path: str) -> dict:
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            if size < 0x2000:
                raise ValueError(f"SHM file too small ({size} bytes)")

            # 1. ShmSuperblock (0x0000..0x0100)
            magic = mm[0:4]
            version, total_shm_size, host_features, queue_count, queue_ctrl_stride = struct.unpack_from(
                "<IQQII", mm, 0x0004
            )
            status_off, status_sz, qtable_off, qtable_sz = struct.unpack_from("<QQQQ", mm, 0x0020)
            rings_off, rings_sz, bulk_off, bulk_sz, coh_off, coh_sz, coh_align, max_inline, epoch = (
                struct.unpack_from("<QQQQQQIIQ", mm, 0x0040)
            )
            host_state, host_db_mode, active_features, host_spin_ns = struct.unpack_from(
                "<IIQQ", mm, 0x0080
            )
            guest_state, guest_req_q, guest_features, guest_pid_hash, guest_os_kind = (
                struct.unpack_from("<IIQQI", mm, 0x00C0)
            )

            superblock = {
                "magic": magic.decode("ascii", errors="replace"),
                "version": f"0x{version:08x}",
                "total_shm_size": total_shm_size,
                "file_size": size,
                "queue_count": queue_count,
                "queue_ctrl_stride": queue_ctrl_stride,
                "session_epoch": epoch,
                "host_state": host_state,
                "host_state_name": STATE_NAMES.get(host_state, str(host_state)),
                "guest_state": guest_state,
                "guest_state_name": STATE_NAMES.get(guest_state, str(guest_state)),
                "host_features": f"0x{host_features:016x}",
                "guest_features": f"0x{guest_features:016x}",
                "active_features": f"0x{active_features:016x}",
                "guest_os_kind": guest_os_kind,
                "bulk_arena_offset": bulk_off,
                "bulk_arena_size": bulk_sz,
                "coherent_heap_offset": coh_off,
                "coherent_heap_size": coh_sz,
            }

            # 2. HostStatusBlock (status_off, default 0x1000)
            hb_ns, sticky_lost, err_vk, err_seq, err_qop, err_cnt = struct.unpack_from(
                "<QIiQII", mm, status_off
            )
            vram_used, vram_soft, vram_hard, vram_press, _, vram_pseq = struct.unpack_from(
                "<QQQIIQ", mm, status_off + 0x40
            )
            last_pres_id, last_pres_ts, enc_depth, tgt_mhz, last_enc_us, pace_flags, pace_off = (
                struct.unpack_from("<QQIIIIq", mm, status_off + 0x80)
            )

            status_block = {
                "host_heartbeat_ns": hb_ns,
                "sticky_device_lost": sticky_lost,
                "first_async_error_vk_result": err_vk,
                "first_async_error_seq": err_seq,
                "first_async_error_queue_op": f"0x{err_qop:08x}",
                "async_error_count": err_cnt,
                "vram_used_mib": round(vram_used / (1024 * 1024), 1),
                "vram_pressure_level": vram_press,
                "last_present_complete_id": last_pres_id,
                "last_present_timestamp_ns": last_pres_ts,
                "encoder_queue_depth": enc_depth,
                "last_encode_us": last_enc_us,
            }

            # 3. BulkArenaHeader magic check
            has_bulk = bulk_sz >= 0x5000 and bulk_off + 0x5000 <= size and mm[bulk_off : bulk_off + 4] == b"HLBA"

            # 4. QueuePairControl[]
            queues = []
            for q in range(min(queue_count, 64)):
                base = qtable_off + q * queue_ctrl_stride
                if base + 0x1C0 > size:
                    break
                qid, qrole, cmd_off, cmd_cap, comp_off, comp_cap = struct.unpack_from(
                    "<IIQQQQ", mm, base
                )
                cmd_head, prod_cmd_seq, cmd_prod_st = struct.unpack_from("<QQI", mm, base + 0x040)
                cmd_tail, cons_cmd_seq, cmd_cons_st = struct.unpack_from("<QQI", mm, base + 0x080)
                (cmd_kicks,) = struct.unpack_from("<Q", mm, base + 0x0C0)
                comp_head, prod_comp_seq, comp_prod_st = struct.unpack_from("<QQI", mm, base + 0x100)
                comp_tail, cons_comp_seq, comp_cons_st = struct.unpack_from("<QQI", mm, base + 0x140)
                (comp_kicks,) = struct.unpack_from("<Q", mm, base + 0x180)

                bg_head = bg_tail = bh_head = bh_tail = 0
                if has_bulk:
                    bq = bulk_off + 0x40 + q * 256
                    (bg_head,) = struct.unpack_from("<Q", mm, bq + 0x10)
                    (bg_tail,) = struct.unpack_from("<Q", mm, bq + 0x40)
                    (bh_head,) = struct.unpack_from("<Q", mm, bq + 0x80 + 0x10)
                    (bh_tail,) = struct.unpack_from("<Q", mm, bq + 0x80 + 0x40)

                q_entry = {
                    "q": qid,
                    "cmd_head": cmd_head,
                    "cmd_tail": cmd_tail,
                    "cmd_pend": (cmd_head - cmd_tail) & 0xFFFFFFFFFFFFFFFF,
                    "prod_cmd_seq": prod_cmd_seq,
                    "cons_cmd_seq": cons_cmd_seq,
                    "cmd_states": f"p={cmd_prod_st}/c={cmd_cons_st}",
                    "comp_head": comp_head,
                    "comp_tail": comp_tail,
                    "comp_pend": (comp_head - comp_tail) & 0xFFFFFFFFFFFFFFFF,
                    "prod_comp_seq": prod_comp_seq,
                    "cons_comp_seq": cons_comp_seq,
                    "comp_states": f"p={comp_prod_st}/c={comp_cons_st}",
                    "bulk_g2h_pend": (bg_head - bg_tail) & 0xFFFFFFFFFFFFFFFF,
                    "bulk_h2g_pend": (bh_head - bh_tail) & 0xFFFFFFFFFFFFFFFF,
                    "cmd_kicks": cmd_kicks,
                    "comp_kicks": comp_kicks,
                }
                if q_entry["cmd_pend"] > 0 and cmd_off + cmd_cap <= size:
                    q_entry["next_cmd_pkt"] = peek_ring_packet(mm, cmd_off, cmd_cap, cmd_tail, cmd_head)
                if q_entry["comp_pend"] > 0 and comp_off + comp_cap <= size:
                    q_entry["next_comp_pkt"] = peek_ring_packet(mm, comp_off, comp_cap, comp_tail, comp_head)
                queues.append(q_entry)

            return {
                "path": path,
                "superblock": superblock,
                "status_block": status_block,
                "queues": queues,
            }
        finally:
            mm.close()


def print_human(data: dict):
    sb = data["superblock"]
    st = data["status_block"]
    print(f"=== Helios SHM: {data['path']} ===")
    print(
        f"Superblock: magic={sb['magic']} ver={sb['version']} epoch={sb['session_epoch']} "
        f"host={sb['host_state_name']}({sb['host_state']}) guest={sb['guest_state_name']}({sb['guest_state']}) "
        f"queues={sb['queue_count']} features={sb['active_features']}"
    )
    print(
        f"StatusBlock: hb_ns={st['host_heartbeat_ns']} lost={st['sticky_device_lost']} "
        f"async_err={st['async_error_count']}(vk={st['first_async_error_vk_result']} seq={st['first_async_error_seq']} qop={st['first_async_error_queue_op']}) "
        f"vram={st['vram_used_mib']}MiB(p={st['vram_pressure_level']}) "
        f"present_id={st['last_present_complete_id']} enc_q={st['encoder_queue_depth']} enc_us={st['last_encode_us']}"
    )
    print(
        "  Q |    cmd_h /    cmd_t (pend) | cmd_seq prod/cons |   comp_h /   comp_t (pend) | comp_seq prod/cons | bulk g2h/h2g | states"
    )
    for q in data["queues"]:
        active = (
            q["cmd_head"] != 0
            or q["comp_head"] != 0
            or q["prod_cmd_seq"] != 0
            or q["cmd_pend"] != 0
            or q["comp_pend"] != 0
        )
        if not active and q["q"] > 0:
            continue
        print(
            f" {q['q']:2d} | {q['cmd_head']:8d} / {q['cmd_tail']:8d} ({q['cmd_pend']:4d}) | "
            f"{q['prod_cmd_seq']:7d} / {q['cons_cmd_seq']:7d} | "
            f"{q['comp_head']:8d} / {q['comp_tail']:8d} ({q['comp_pend']:4d}) | "
            f"{q['prod_comp_seq']:7d} / {q['cons_comp_seq']:7d} | "
            f"{q['bulk_g2h_pend']:6d}/{q['bulk_h2g_pend']:6d} | cmd:{q['cmd_states']} comp:{q['comp_states']}"
        )
        if "next_cmd_pkt" in q and q["next_cmd_pkt"]:
            p = q["next_cmd_pkt"]
            print(f"      -> unread CMD pkt: op={p['opcode_hex']} seq={p['seq_id']} len={p['payload_len']} flags=0x{p['flags']:04x}")
        if "next_comp_pkt" in q and q["next_comp_pkt"]:
            p = q["next_comp_pkt"]
            print(f"      -> unread COMP pkt: op={p['opcode_hex']} seq={p['seq_id']} len={p['payload_len']} flags=0x{p['flags']:04x}")


def main():
    ap = argparse.ArgumentParser(description="Inspect a Helios /dev/shm/helios/<vm_id>.shm file directly")
    ap.add_argument("target", help="VM ID or full path to .shm file")
    ap.add_argument("--json", action="store_true", help="Output raw JSON")
    ap.add_argument("--watch", type=float, default=0.0, help="Poll every N seconds")
    args = ap.parse_args()

    path = resolve_shm_path(args.target)
    while True:
        data = inspect_shm(path)
        if args.json:
            print(json.dumps(data, indent=2))
        else:
            print_human(data)
        if args.watch <= 0:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
