// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Metal 3 Indirect Command Buffer (`MTLIndirectCommandBuffer`) layout contract, validation,
//! pre-pass GPU translation hoisting, and `ExecuteIndirectIb2` batch planning.

use native_metal_schema::command_batch::{
    NM_EXEC_IB2_FLAG_COMPUTE, NM_EXEC_IB2_FLAG_DISABLE_SDS,
};
use native_metal_schema::{EmitStatus, NmResourceToken};

use crate::batch_builder::{push_range, CommandPlan, PlanError, PlannedOp};
use crate::sync::{ACCESS_READ, ACCESS_WRITE};

/// Magic tag stored at offset 0 of every `NmIcbHeader` (`"NMIC"`).
pub const NM_ICB_MAGIC: u32 = 0x4E4D_4943;
/// Byte size of the GPU-resident ICB header preceding slot 0.
pub const NM_ICB_HEADER_BYTES: u64 = 64;
/// Fixed power-of-2 byte stride of each Render/Compute ICB command slot (1 KiB).
pub const NM_ICB_SLOT_STRIDE: u64 = 1024;
/// Maximum `CP_INDIRECT_BUFFER` dword count supported by Adreno A7xx/A8xx (20-bit field).
pub const NM_ICB_MAX_IB2_WORDS: u32 = 0x000F_FFFF;

/// `MTLIndirectCommandType` bitmask values matching `<Metal/MTLIndirectCommandBuffer.h>`.
pub const NM_ICB_TYPE_DRAW: u32 = 1 << 0;
pub const NM_ICB_TYPE_DRAW_INDEXED: u32 = 1 << 1;
pub const NM_ICB_TYPE_DRAW_PATCHES: u32 = 1 << 2;
pub const NM_ICB_TYPE_DRAW_INDEXED_PATCHES: u32 = 1 << 3;
pub const NM_ICB_TYPE_CONCURRENT_DISPATCH: u32 = 1 << 5;
pub const NM_ICB_TYPE_CONCURRENT_DISPATCH_THREADS: u32 = 1 << 6;
pub const NM_ICB_TYPE_DRAW_MESH_THREADGROUPS: u32 = 1 << 7;
pub const NM_ICB_TYPE_DRAW_MESH_THREADS: u32 = 1 << 8;

/// Supported Render and Compute indirect command type masks.
pub const NM_ICB_SUPPORTED_RENDER_TYPES: u32 = NM_ICB_TYPE_DRAW | NM_ICB_TYPE_DRAW_INDEXED;
pub const NM_ICB_SUPPORTED_COMPUTE_TYPES: u32 =
    NM_ICB_TYPE_CONCURRENT_DISPATCH | NM_ICB_TYPE_CONCURRENT_DISPATCH_THREADS;

/// Per-slot command kind written at slot byte offset 0.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IcbSlotCmdKind {
    Empty = 0,
    Draw = 1,
    DrawIndexed = 2,
    DispatchThreadgroups = 3,
    DispatchThreads = 4,
}

/// Validated ICB domain classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IcbDomain {
    Render,
    Compute,
}

/// Validate `MTLIndirectCommandBufferDescriptor` parameters and classify Render vs Compute.
pub fn validate_icb_descriptor(
    command_types: u32,
    max_vertex_bufs: u32,
    max_fragment_bufs: u32,
    max_kernel_bufs: u32,
    max_kernel_tg_mem: u32,
) -> Result<IcbDomain, PlanError> {
    if command_types == 0 {
        return Err(EmitStatus::InvalidArgument.into());
    }
    let has_render = (command_types & NM_ICB_SUPPORTED_RENDER_TYPES) != 0;
    let has_compute = (command_types & NM_ICB_SUPPORTED_COMPUTE_TYPES) != 0;
    let unsupported = command_types & !(NM_ICB_SUPPORTED_RENDER_TYPES | NM_ICB_SUPPORTED_COMPUTE_TYPES);
    if unsupported != 0 || (has_render && has_compute) || (!has_render && !has_compute) {
        return Err(EmitStatus::UnsupportedFeature.into());
    }
    if max_vertex_bufs > 31 || max_fragment_bufs > 31 || max_kernel_bufs > 31 || max_kernel_tg_mem > 31 {
        return Err(EmitStatus::InvalidArgument.into());
    }
    Ok(if has_compute { IcbDomain::Compute } else { IcbDomain::Render })
}

/// Compute total backing GPU buffer size (in bytes, 64B-aligned) for an ICB of `max_commands` slots.
pub fn icb_backing_size_bytes(max_commands: u64) -> Result<u64, PlanError> {
    let slot_bytes = max_commands
        .checked_mul(NM_ICB_SLOT_STRIDE)
        .ok_or(EmitStatus::BoundsOverflow)?;
    let total = NM_ICB_HEADER_BYTES
        .checked_add(slot_bytes)
        .ok_or(EmitStatus::BoundsOverflow)?;
    // Ensure minimum 256-byte allocation even when max_commands == 0 (valid on Apple Metal).
    Ok(total.max(256))
}

/// Validate an explicit execution/reset/copy range against `max_commands`.
pub fn validate_icb_range(max_commands: u64, location: u64, length: u64) -> Result<(), PlanError> {
    let end = location
        .checked_add(length)
        .ok_or(EmitStatus::BoundsOverflow)?;
    if end > max_commands {
        return Err(EmitStatus::BoundsOverflow.into());
    }
    Ok(())
}

/// Pack `NM_CMD_EXECUTE_INDIRECT_IB2` `inline_args[1]`.
#[inline]
pub fn pack_execute_ib2_arg1(word_count: u32, is_compute: bool, disable_sds: bool) -> u64 {
    let mut flags = 0u32;
    if is_compute {
        flags |= NM_EXEC_IB2_FLAG_COMPUTE;
    }
    if disable_sds {
        flags |= NM_EXEC_IB2_FLAG_DISABLE_SDS;
    }
    u64::from(word_count) | (u64::from(flags) << 32)
}

impl CommandPlan {
    /// Temporarily pause the active render pass so subsequent outside-pass compute/barrier
    /// commands (specifically GPU ICB-to-IB2 PM4 translation dispatches) can be recorded via
    /// the standard compute path and spliced immediately before the open `BeginPass` on
    /// [`Self::end_pre_pass_hoist`].
    pub fn begin_pre_pass_hoist(&mut self) -> Result<(), PlanError> {
        if self.committed {
            return Err(PlanError::BatchAlreadyCommitted);
        }
        if self.pre_pass_hoist.is_some() || self.active_pass_id == 0 {
            return Err(EmitStatus::InvalidArgument.into());
        }
        let saved_pass_id = self.active_pass_id;
        let saved_pass_desc = self.active_pass_desc;
        let hoist_start = self.ops.len();
        self.pre_pass_hoist = Some((saved_pass_id, saved_pass_desc, hoist_start));
        self.active_pass_id = 0;
        self.active_pass_desc = None;
        Ok(())
    }

    /// Finish a pre-pass hoist scope, restoring the active render pass and splicing all
    /// commands recorded since [`Self::begin_pre_pass_hoist`] immediately before the matching
    /// `PlannedOp::BeginPass`.
    pub fn end_pre_pass_hoist(&mut self) -> Result<(), PlanError> {
        if self.committed {
            return Err(PlanError::BatchAlreadyCommitted);
        }
        let Some((saved_pass_id, saved_pass_desc, hoist_start)) = self.pre_pass_hoist.take() else {
            return Err(EmitStatus::InvalidArgument.into());
        };
        if self.active_pass_id != 0 {
            // Caller left a nested pass open inside hoist scope.
            self.pre_pass_hoist = Some((saved_pass_id, saved_pass_desc, hoist_start));
            return Err(PlanError::PassAlreadyOpen(self.active_pass_id));
        }
        self.active_pass_id = saved_pass_id;
        self.active_pass_desc = saved_pass_desc;

        let total = self.ops.len();
        if hoist_start < total {
            let hoisted_len = total - hoist_start;
            if let Some(pos) = self.ops[..hoist_start].iter().rposition(|o| {
                matches!(o, PlannedOp::BeginPass { pass_id, .. } if *pass_id == saved_pass_id)
            }) {
                self.ops[pos..].rotate_right(hoisted_len);
                let pass_span = hoist_start - pos;
                for &mut (_, ref mut op_idx) in &mut self.ubo_patch_entries {
                    if *op_idx >= pos && *op_idx < hoist_start {
                        *op_idx += hoisted_len;
                    } else if *op_idx >= hoist_start {
                        *op_idx -= pass_span;
                    }
                }
            }
        }
        Ok(())
    }

    /// Record execution of a GPU-generated or pre-built external PM4 IB2 command buffer
    /// (`CP_INDIRECT_BUFFER`) inside either an active render pass (`is_compute == false`)
    /// or top-level compute execution (`is_compute == true`).
    pub fn execute_indirect_ib2(
        &mut self,
        ib2_buffer: NmResourceToken,
        ib2_offset: u64,
        ib2_word_count: u32,
        is_compute: bool,
        disable_sds: bool,
        extra_resources: &[(NmResourceToken, u32)],
    ) -> Result<(), PlanError> {
        if self.committed {
            return Err(PlanError::BatchAlreadyCommitted);
        }
        if ib2_buffer.id == 0
            || (ib2_offset & 3) != 0
            || ib2_word_count == 0
            || ib2_word_count > NM_ICB_MAX_IB2_WORDS
        {
            return Err(EmitStatus::InvalidArgument.into());
        }
        if is_compute && self.active_pass_id != 0 {
            return Err(PlanError::PassAlreadyOpen(self.active_pass_id));
        }
        if !is_compute && self.active_pass_id == 0 {
            return Err(PlanError::PassNotOpen);
        }
        self.explicit_leases.add(ib2_buffer, ACCESS_READ);
        let extra_range = push_range(&mut self.arenas.resource_refs, extra_resources);
        for &(tok, acc) in extra_resources {
            if tok.id != 0 {
                let lease_acc = if (acc & ACCESS_WRITE) != 0 {
                    ACCESS_READ | ACCESS_WRITE
                } else {
                    ACCESS_READ
                };
                self.explicit_leases.add(tok, lease_acc);
            }
        }
        self.ops.push(PlannedOp::ExecuteIndirectIb2 {
            ib2_buffer,
            ib2_offset,
            ib2_word_count,
            is_compute,
            disable_sds,
            extra_resources: extra_range,
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render_pass::RenderPassDescriptor;
    use crate::resource::{MemoryLimits, ResourceRegistry};
    use crate::sync::{CacheOwnershipTracker, ACCESS_EXEC};
    use native_metal_schema::command_batch::{
        CommandOpcode, LoadAction, NmCommandBatchHeader, NmCommandRecord,
    };
    use native_metal_schema::resource::{
        BackendKind, CoherencyMode, ImageLayout, NmGpuAddress, NmResourceDescriptor, ResourceKind,
    };
    use native_metal_schema::{PixelFormat, ADRENO740_VA_START};

    fn reg_buf(reg: &mut ResourceRegistry, id: u64, va_off: u64, size: u64) -> NmResourceToken {
        let mut vis_rw = ResourceRegistry::default_visibility_for(CoherencyMode::OwnedCoherent, false);
        vis_rw.gpu_access_mask = ACCESS_READ | ACCESS_WRITE | ACCESS_EXEC;
        let tok = NmResourceToken {
            id,
            generation: 1,
            kind: ResourceKind::Buffer as u16,
            flags: 0,
        };
        reg.register_resource(
            NmResourceDescriptor {
                token: tok,
                gpu_addr: NmGpuAddress {
                    va: ADRENO740_VA_START + va_off,
                    address_space_generation: 1,
                    size_bytes: size,
                    align_bytes: 4096,
                    flags: 0,
                },
                visibility: vis_rw,
                layout: ImageLayout::Linear as u16,
                pixel_format: PixelFormat::None as u16,
                width: size as u32,
                height: 1,
                stride_bytes: size as u32,
            },
            None,
            None,
        )
        .unwrap();
        tok
    }

    #[test]
    fn icb_descriptor_and_range_validation() {
        assert_eq!(
            validate_icb_descriptor(NM_ICB_TYPE_DRAW | NM_ICB_TYPE_DRAW_INDEXED, 4, 4, 0, 0).unwrap(),
            IcbDomain::Render
        );
        assert_eq!(
            validate_icb_descriptor(
                NM_ICB_TYPE_CONCURRENT_DISPATCH | NM_ICB_TYPE_CONCURRENT_DISPATCH_THREADS,
                0,
                0,
                8,
                31
            )
            .unwrap(),
            IcbDomain::Compute
        );
        assert!(validate_icb_descriptor(0, 0, 0, 0, 0).is_err());
        assert!(validate_icb_descriptor(NM_ICB_TYPE_DRAW | NM_ICB_TYPE_CONCURRENT_DISPATCH, 0, 0, 0, 0).is_err());
        assert!(validate_icb_descriptor(NM_ICB_TYPE_DRAW, 32, 0, 0, 0).is_err());
        assert_eq!(icb_backing_size_bytes(0).unwrap(), 256);
        assert_eq!(icb_backing_size_bytes(8).unwrap(), 64 + 8 * 1024);
        assert!(validate_icb_range(8, 2, 6).is_ok());
        assert!(validate_icb_range(8, 3, 6).is_err());
    }

    #[test]
    fn pre_pass_hoist_splices_compute_before_begin_pass_and_emits_indirect_read_barrier() {
        let mut reg = ResourceRegistry::new(1, MemoryLimits::default());
        let mut vis_rw = ResourceRegistry::default_visibility_for(CoherencyMode::OwnedCoherent, false);
        vis_rw.gpu_access_mask = ACCESS_READ | ACCESS_WRITE | ACCESS_EXEC;
        let rt = NmResourceToken {
            id: 1,
            generation: 1,
            kind: ResourceKind::Texture2D as u16,
            flags: 0,
        };
        reg.register_resource(
            NmResourceDescriptor {
                token: rt,
                gpu_addr: NmGpuAddress {
                    va: ADRENO740_VA_START + 0x1000_0000,
                    address_space_generation: 1,
                    size_bytes: 64 * 64 * 4,
                    align_bytes: 4096,
                    flags: 0,
                },
                visibility: vis_rw,
                layout: ImageLayout::Linear as u16,
                pixel_format: PixelFormat::Bgra8Unorm as u16,
                width: 64,
                height: 64,
                stride_bytes: 64 * 4,
            },
            None,
            None,
        )
        .unwrap();
        let shader = reg_buf(&mut reg, 2, 0x2000_0000, 4096);
        let ib2 = reg_buf(&mut reg, 3, 0x3000_0000, 16384);
        let icb_buf = reg_buf(&mut reg, 4, 0x4000_0000, 16384);

        let mut plan = CommandPlan::new(1, BackendKind::XnuAdreno, 0, 0);
        let rp = RenderPassDescriptor::sysmem_single_color(
            rt,
            64,
            64,
            LoadAction::Clear,
            [0, 0, 0, 0x3F80_0000],
        );
        let pid = plan.begin_render_pass_with_desc(rp, false).unwrap();
        assert_eq!(pid, 1);

        // Hoist a GPU compute pass that writes `ib2` from `icb_buf` right before `BeginPass`.
        plan.begin_pre_pass_hoist().unwrap();
        assert_eq!(plan.active_pass_id(), 0);
        plan.bind_compute_pipeline(shader, 0, 4, 4, 0, 0);
        plan.dispatch_compute(
            [1, 1, 1],
            [1, 1, 1],
            None,
            vec![(icb_buf, ACCESS_READ), (ib2, ACCESS_WRITE)],
            Vec::new(),
        );
        plan.end_pre_pass_hoist().unwrap();
        assert_eq!(plan.active_pass_id(), 1);

        plan.execute_indirect_ib2(ib2, 0, 256, false, true, &[(icb_buf, ACCESS_READ)])
            .unwrap();
        plan.end_render_pass().unwrap();

        let mut cache = CacheOwnershipTracker::default();
        let frozen = plan.freeze_to_batch_inprocess(&reg, &mut cache, 1).unwrap();
        let bytes = &frozen.batch_bytes;
        let hdr = unsafe { &*(bytes.as_ptr().cast::<NmCommandBatchHeader>()) };
        let cmds = unsafe {
            core::slice::from_raw_parts(
                bytes
                    .as_ptr()
                    .add(hdr.commands_offset as usize)
                    .cast::<NmCommandRecord>(),
                hdr.command_count as usize,
            )
        };
        let disp_pos = cmds
            .iter()
            .position(|c| c.opcode == CommandOpcode::DispatchCompute as u16)
            .expect("hoisted DispatchCompute present");
        let begin_pos = cmds
            .iter()
            .position(|c| c.opcode == CommandOpcode::BeginPass as u16)
            .expect("BeginPass present");
        let exec_pos = cmds
            .iter()
            .position(|c| c.opcode == CommandOpcode::ExecuteIndirectIb2 as u16)
            .expect("ExecuteIndirectIb2 present");
        assert!(disp_pos < begin_pos, "hoisted compute must precede BeginPass");
        assert!(begin_pos < exec_pos, "ExecuteIndirectIb2 must run inside pass");
        assert_eq!(cmds[exec_pos].inline_args[0], ADRENO740_VA_START + 0x3000_0000);
        assert_eq!(
            cmds[exec_pos].inline_args[1],
            pack_execute_ib2_arg1(256, false, true)
        );
        // Must have a cache-flush barrier between DispatchCompute (UCHE write to ib2) and BeginPass!
        let has_bar = cmds[disp_pos + 1..begin_pos]
            .iter()
            .any(|c| c.opcode == CommandOpcode::Barrier as u16);
        assert!(has_bar, "expected UCHE->DDR barrier between hoisted compute and BeginPass");
    }
}
