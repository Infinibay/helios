//! Query pool creation, reset, and host-side result retrieval.

use super::*;
use helios_proto::vulkan::GetQueryPoolResultsResp;

impl VmVkDevice {
    // -----------------------------------------------------------------------
    // Query Pools, Events & Timeline Semaphore Operations
    // -----------------------------------------------------------------------

    pub(crate) fn handle_create_query_pool(
        &mut self,
        req: CreateQueryPoolReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let query_count = req.query_count.max(1);
        let query_type = vk::QueryType::from_raw(req.query_type);
        let values_per_query = match query_type {
            vk::QueryType::PIPELINE_STATISTICS => req.pipeline_statistics.count_ones().max(1),
            vk::QueryType::TRANSFORM_FEEDBACK_STREAM_EXT => 2,
            _ => 1,
        };
        let qci = vk::QueryPoolCreateInfo::default()
            .flags(vk::QueryPoolCreateFlags::from_raw(req.flags))
            .query_type(query_type)
            .query_count(query_count)
            .pipeline_statistics(vk::QueryPipelineStatisticFlags::from_raw(
                req.pipeline_statistics,
            ));
        // SAFETY: `qci` is valid.
        match unsafe { self.device.create_query_pool(&qci, None) } {
            Ok(vk_qp) => {
                let entry = QueryPoolEntry {
                    vk_pool: vk_qp,
                    query_count,
                    values_per_query,
                };
                if let Err(e) = self.query_pools.insert(req.query_pool_handle, entry) {
                    // SAFETY: Clean up query pool on slab insert failure.
                    unsafe {
                        self.device.destroy_query_pool(vk_qp, None);
                    }
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_QUERY_POOL,
                        req.query_pool_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("CreateQueryPool slab insert failed: {e:?}"),
                        status_block,
                    );
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .query_pools
                    .insert_poisoned(req.query_pool_handle, e.as_raw());
                self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_QUERY_POOL,
                    req.query_pool_handle,
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkCreateQueryPool failed: {e:?}"),
                    status_block,
                )
            }
        }
    }

    pub(crate) fn handle_reset_query_pool(
        &self,
        req: ResetQueryPoolReq,
        wants_reply: bool,
    ) -> DispatchOutcome {
        if self.caps.supported_features12.host_query_reset {
            if let Ok(qp) = self.query_pools.get(req.query_pool_handle) {
                let valid = req
                    .first_query
                    .checked_add(req.query_count)
                    .is_some_and(|end| end <= qp.query_count);
                if !valid {
                    return self.malformed(wants_reply);
                }
                if req.query_count > 0 {
                    // SAFETY: `qp.vk_pool` belongs to `self.device`, bounds checked, `host_query_reset` enabled.
                    unsafe {
                        self.device
                            .reset_query_pool(qp.vk_pool, req.first_query, req.query_count);
                    }
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    pub(crate) fn handle_get_query_pool_results(
        &self,
        req: GetQueryPoolResultsReq,
    ) -> DispatchOutcome {
        let Ok(qp) = self.query_pools.get(req.query_pool_handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "unknown query pool handle",
            );
        };
        if req.data_size > 15 * 1024 * 1024 {
            return self.malformed(true);
        }
        let valid_range = req
            .first_query
            .checked_add(req.query_count)
            .is_some_and(|end| end <= qp.query_count);
        if !valid_range {
            return self.malformed(true);
        }
        let qflags = vk::QueryResultFlags::from_raw(req.flags);
        if req.query_count > 0 {
            let elem_bytes: u64 = if qflags.contains(vk::QueryResultFlags::TYPE_64) {
                8
            } else {
                4
            };
            let vals = qp.values_per_query as u64
                + u64::from(qflags.contains(vk::QueryResultFlags::WITH_AVAILABILITY));
            let Some(single_bytes) = vals.checked_mul(elem_bytes) else {
                return self.malformed(true);
            };
            if req.query_count > 1 && req.stride < single_bytes {
                return self.malformed(true);
            }
            let Some(required) = ((req.query_count - 1) as u64)
                .checked_mul(req.stride)
                .and_then(|off| off.checked_add(single_bytes))
            else {
                return self.malformed(true);
            };
            if req.data_size < required {
                return self.malformed(true);
            }
        }
        let mut data = vec![0u8; req.data_size as usize];
        let raw_res = if req.query_count == 0 {
            vk::Result::SUCCESS
        } else {
            // SAFETY: `qp.vk_pool` belongs to `self.device`, range and `data` capacity validated above.
            unsafe {
                (self.device.fp_v1_0().get_query_pool_results)(
                    self.device.handle(),
                    qp.vk_pool,
                    req.first_query,
                    req.query_count,
                    data.len(),
                    data.as_mut_ptr().cast(),
                    req.stride,
                    qflags,
                )
            }
        };
        let mut w = BinWriter::new();
        let _ = GetQueryPoolResultsResp {
            vk_result: raw_res.as_raw(),
            data,
        }
        .encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    pub(crate) fn handle_get_calibrated_timestamps(
        &self,
        req: GetCalibratedTimestampsReq,
    ) -> DispatchOutcome {
        let Some(ref ext) = self.calibrated_timestamps_ext else {
            let mut w = BinWriter::new();
            let _ = GetCalibratedTimestampsResp {
                vk_result: vk::Result::ERROR_FEATURE_NOT_PRESENT.as_raw(),
                timestamps: vec![0; req.time_domains.len()],
                max_deviation: 0,
            }
            .encode(&mut w);
            return DispatchOutcome::ok_reply(w.into_vec());
        };
        if req.time_domains.is_empty() {
            let mut w = BinWriter::new();
            let _ = GetCalibratedTimestampsResp {
                vk_result: 0,
                timestamps: Vec::new(),
                max_deviation: 0,
            }
            .encode(&mut w);
            return DispatchOutcome::ok_reply(w.into_vec());
        }
        // SAFETY: `calibrated_timestamps_ext` is enabled on `self.device`.
        let resp = match unsafe { ext.get_calibrated_timestamps(&req.time_domains) } {
            Ok((timestamps, max_deviation)) => GetCalibratedTimestampsResp {
                vk_result: 0,
                timestamps,
                max_deviation,
            },
            Err(e) => GetCalibratedTimestampsResp {
                vk_result: e.as_raw(),
                timestamps: vec![0; req.time_domains.len()],
                max_deviation: 0,
            },
        };
        let mut w = BinWriter::new();
        let _ = resp.encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }
}
