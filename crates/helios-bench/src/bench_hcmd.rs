//! Bench 3: `HCMD` binary command stream encoding & zero-copy replay parsing (10,000 cmds/batch).

use crate::stats::LatencyStats;
use helios_proto::cmd_stream::{
    cmd_op, CmdBindDescriptorSetsHeader, CmdBindPipelineArgs, CmdDispatchArgs, CmdDrawArgs,
    CmdDrawIndexedArgs, CmdPushConstantsHeader, CmdStreamReader, CmdStreamWriter, CmdViewportPod,
    CmdWriteTimestamp2Args,
};
use helios_proto::handle::{HandleType, HeliosHandle};
use serde::Serialize;
use std::hint::black_box;
use std::time::Instant;

#[derive(Debug, Clone, Serialize)]
pub struct HcmdBenchReport {
    pub cmds_per_batch: usize,
    pub batches: usize,
    pub stream_bytes: usize,
    pub bytes_per_cmd: f64,
    pub encode_cmds_per_sec: f64,
    pub encode_mb_per_sec: f64,
    pub encode_batch_latency: LatencyStats,
    pub parse_cmds_per_sec: f64,
    pub parse_mb_per_sec: f64,
    pub parse_batch_latency: LatencyStats,
}

pub fn run(quick: bool) -> Result<HcmdBenchReport, String> {
    let cmds_per_batch = 10_000usize;
    let batches = if quick { 40usize } else { 400usize };

    let pipeline = HeliosHandle::pack(HandleType::Pipeline, 0, 1, 7);
    let layout = HeliosHandle::pack(HandleType::PipelineLayout, 0, 1, 3);
    let desc_set = HeliosHandle::pack(HandleType::DescriptorSet, 0, 1, 11);
    let query_pool = HeliosHandle::pack(HandleType::QueryPool, 0, 1, 2);
    let push_data = [0x42u8; 32];
    let viewports = [CmdViewportPod {
        x: 0.0,
        y: 0.0,
        width: 1920.0,
        height: 1080.0,
        min_depth: 0.0,
        max_depth: 1.0,
    }];
    let sets = [desc_set];
    let dyn_offsets = [0u32, 256u32];

    let mut writer = CmdStreamWriter::new(0);
    let mut encode_samples = Vec::with_capacity(batches);
    let mut parse_samples = Vec::with_capacity(batches);
    let mut stream_bytes = 0usize;
    let mut acc: u64 = 0;

    // Warmup 5 iterations
    for _ in 0..5 {
        encode_batch(
            &mut writer,
            cmds_per_batch,
            pipeline,
            layout,
            query_pool,
            &sets,
            &dyn_offsets,
            &push_data,
            &viewports,
        );
        let bytes = writer.finish();
        acc = acc.wrapping_add(parse_batch(bytes, cmds_per_batch)?);
    }

    let t_encode_total = Instant::now();
    for _ in 0..batches {
        let t0 = Instant::now();
        encode_batch(
            &mut writer,
            cmds_per_batch,
            pipeline,
            layout,
            query_pool,
            &sets,
            &dyn_offsets,
            &push_data,
            &viewports,
        );
        let bytes = writer.finish();
        stream_bytes = bytes.len();
        black_box(bytes.as_ptr());
        encode_samples.push(t0.elapsed().as_nanos() as u64);
    }
    let encode_total_s = t_encode_total.elapsed().as_secs_f64().max(1e-9);

    // Freeze one canonical 10,000-command stream (8-byte aligned) and measure zero-copy replay parsing.
    let bytes = writer.finish();
    let t_parse_total = Instant::now();
    for _ in 0..batches {
        let t0 = Instant::now();
        let sum = parse_batch(bytes, cmds_per_batch)?;
        acc = acc.wrapping_add(black_box(sum));
        parse_samples.push(t0.elapsed().as_nanos() as u64);
    }
    let parse_total_s = t_parse_total.elapsed().as_secs_f64().max(1e-9);
    black_box(acc);

    let total_cmds = (cmds_per_batch * batches) as f64;
    let total_mb = (stream_bytes as f64 * batches as f64) / (1024.0 * 1024.0);

    Ok(HcmdBenchReport {
        cmds_per_batch,
        batches,
        stream_bytes,
        bytes_per_cmd: stream_bytes as f64 / cmds_per_batch as f64,
        encode_cmds_per_sec: total_cmds / encode_total_s,
        encode_mb_per_sec: total_mb / encode_total_s,
        encode_batch_latency: LatencyStats::from_samples_ns(encode_samples),
        parse_cmds_per_sec: total_cmds / parse_total_s,
        parse_mb_per_sec: total_mb / parse_total_s,
        parse_batch_latency: LatencyStats::from_samples_ns(parse_samples),
    })
}

#[allow(clippy::too_many_arguments)]
fn encode_batch(
    writer: &mut CmdStreamWriter,
    cmds_per_batch: usize,
    pipeline: HeliosHandle,
    layout: HeliosHandle,
    query_pool: HeliosHandle,
    sets: &[HeliosHandle],
    dyn_offsets: &[u32],
    push_data: &[u8],
    viewports: &[CmdViewportPod],
) {
    writer.reset(0);
    for i in 0..cmds_per_batch {
        match i & 7 {
            0 => writer.push_pod(
                cmd_op::BIND_PIPELINE,
                0,
                &CmdBindPipelineArgs {
                    pipeline,
                    bind_point: 0,
                    _pad: 0,
                },
            ),
            1 => writer.push_record_with(cmd_op::BIND_DESCRIPTOR_SETS, 0, |rb| {
                rb.write_pod(&CmdBindDescriptorSetsHeader {
                    layout,
                    bind_point: 0,
                    first_set: 0,
                });
                rb.write_pod_slice(sets);
                rb.write_pod_slice(dyn_offsets);
            }),
            2 => writer.push_record_with(cmd_op::PUSH_CONSTANTS, 0, |rb| {
                rb.write_pod(&CmdPushConstantsHeader {
                    layout,
                    stage_flags: 0x11,
                    offset: 0,
                    size: push_data.len() as u32,
                    _pad: 0,
                });
                rb.write_bytes(push_data);
            }),
            3 => writer.push_record_with(cmd_op::SET_VIEWPORT_WITH_COUNT, 0, |rb| {
                rb.write_pod_slice(viewports);
            }),
            4 | 5 => writer.push_pod(
                cmd_op::DRAW,
                0,
                &CmdDrawArgs {
                    vertex_count: 36,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: i as u32,
                },
            ),
            6 => writer.push_pod(
                cmd_op::DRAW_INDEXED,
                0,
                &CmdDrawIndexedArgs {
                    index_count: 1024,
                    instance_count: 4,
                    first_index: 0,
                    vertex_offset: 0,
                    first_instance: 0,
                    _pad: 0,
                },
            ),
            _ => {
                if (i & 15) == 7 {
                    writer.push_pod(
                        cmd_op::DISPATCH,
                        0,
                        &CmdDispatchArgs {
                            group_count_x: 64,
                            group_count_y: 1,
                            group_count_z: 1,
                            _pad: 0,
                        },
                    );
                } else {
                    writer.push_pod(
                        cmd_op::WRITE_TIMESTAMP2,
                        0,
                        &CmdWriteTimestamp2Args {
                            stage_mask: 0x0000_0001,
                            query_pool,
                            query: (i & 255) as u32,
                            _pad: 0,
                        },
                    );
                }
            }
        }
    }
}

fn parse_batch(bytes: &[u8], expected_cmds: usize) -> Result<u64, String> {
    let mut reader =
        CmdStreamReader::new(bytes).map_err(|e| format!("CmdStreamReader::new: {e}"))?;
    let mut parsed = 0usize;
    let mut acc = 0u64;

    while let Some((rec_hdr, mut rec)) = reader
        .next_record()
        .map_err(|e| format!("next_record failed at {parsed}: {e}"))?
    {
        match rec_hdr.opcode {
            cmd_op::BIND_PIPELINE => {
                let a = rec
                    .read_pod::<CmdBindPipelineArgs>()
                    .map_err(|e| format!("read BIND_PIPELINE: {e}"))?;
                acc = acc.wrapping_add(a.pipeline.raw());
            }
            cmd_op::BIND_DESCRIPTOR_SETS => {
                let h = rec
                    .read_pod::<CmdBindDescriptorSetsHeader>()
                    .map_err(|e| format!("read BIND_DESCRIPTOR_SETS hdr: {e}"))?;
                let s = rec
                    .read_pod_slice::<HeliosHandle>(16)
                    .map_err(|e| format!("read sets: {e}"))?;
                let d = rec
                    .read_pod_slice::<u32>(64)
                    .map_err(|e| format!("read dyn_offsets: {e}"))?;
                acc = acc
                    .wrapping_add(h.layout.raw())
                    .wrapping_add(s.len() as u64)
                    .wrapping_add(d.len() as u64);
            }
            cmd_op::PUSH_CONSTANTS => {
                let h = rec
                    .read_pod::<CmdPushConstantsHeader>()
                    .map_err(|e| format!("read PUSH_CONSTANTS hdr: {e}"))?;
                let data = rec
                    .read_bytes(256)
                    .map_err(|e| format!("read push bytes: {e}"))?;
                acc = acc
                    .wrapping_add(h.size as u64)
                    .wrapping_add(data.first().copied().unwrap_or(0) as u64);
            }
            cmd_op::SET_VIEWPORT_WITH_COUNT => {
                let vps = rec
                    .read_pod_slice::<CmdViewportPod>(16)
                    .map_err(|e| format!("read viewports: {e}"))?;
                acc = acc.wrapping_add(vps.len() as u64);
            }
            cmd_op::DRAW => {
                let a = rec
                    .read_pod::<CmdDrawArgs>()
                    .map_err(|e| format!("read DRAW: {e}"))?;
                acc = acc.wrapping_add(a.vertex_count as u64);
            }
            cmd_op::DRAW_INDEXED => {
                let a = rec
                    .read_pod::<CmdDrawIndexedArgs>()
                    .map_err(|e| format!("read DRAW_INDEXED: {e}"))?;
                acc = acc.wrapping_add(a.index_count as u64);
            }
            cmd_op::DISPATCH => {
                let a = rec
                    .read_pod::<CmdDispatchArgs>()
                    .map_err(|e| format!("read DISPATCH: {e}"))?;
                acc = acc.wrapping_add(a.group_count_x as u64);
            }
            cmd_op::WRITE_TIMESTAMP2 => {
                let a = rec
                    .read_pod::<CmdWriteTimestamp2Args>()
                    .map_err(|e| format!("read WRITE_TIMESTAMP2: {e}"))?;
                acc = acc.wrapping_add(a.query as u64);
            }
            other => return Err(format!("unexpected HCMD opcode {other:#06x}")),
        }
        parsed += 1;
    }

    if parsed != expected_cmds {
        return Err(format!("expected {expected_cmds} cmds, parsed {parsed}"));
    }
    Ok(acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hcmd_bench_quick_passes() {
        let rep = run(true).expect("hcmd bench quick should succeed");
        assert_eq!(rep.cmds_per_batch, 10_000);
        assert!(rep.encode_cmds_per_sec > 1_000_000.0);
        assert!(rep.parse_cmds_per_sec > 1_000_000.0);
    }
}
