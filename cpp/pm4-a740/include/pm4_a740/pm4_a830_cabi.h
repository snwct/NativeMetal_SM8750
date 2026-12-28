/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* Pure C11/C++20 C ABI for the independent Adreno 830 (Gen8 / 0x44050001)
 * Compute + 2D Blit + Sysmem 3D PM4 emitter (Phases 2-3). */
#ifndef NATIVE_METAL_PM4_A830_CABI_H
#define NATIVE_METAL_PM4_A830_CABI_H

#include <stddef.h>
#include <stdint.h>

#include "native_metal/command_batch.h"
#include "native_metal/fence_contract.h"
#include "native_metal/resource_contract.h"
#include "pm4_a740/pm4_a740_cabi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Consume a validated CommandBatch and emit Adreno 830 (Gen8) Compute + 2D Blit + Sysmem 3D PM4 IBs.
 * Contract 7: rejects GMEM, UBWC 5.0, and scanout present opcodes until Phases 4-5.
 * Free result with nm_pm4_a740_result_free(). */
NmEmitStatus nm_pm4_a830_emit_batch(const uint8_t *batch_bytes, size_t batch_len,
                                    uint64_t expected_as_generation,
                                    const NmPm4EmitConfig *config,
                                    NmPm4SegmentedResult *out_result);

/* Trusted in-process variant skipping CRC32 re-verification while enforcing all structural,
 * ABI, bounds, alignment, generation, QCTDD10982019 pvtmem, and Contract 7 checks. */
NmEmitStatus nm_pm4_a830_emit_batch_inprocess(const uint8_t *batch_bytes, size_t batch_len,
                                              uint64_t expected_as_generation,
                                              const NmPm4EmitConfig *config,
                                              NmPm4SegmentedResult *out_result);

/* Occlusion-query-enabled A830 emit entrypoints supplying per-pass ZPASS_DONE scratch BO. */
NmEmitStatus nm_pm4_a830_emit_batch_with_oq(const uint8_t *batch_bytes, size_t batch_len,
                                            uint64_t expected_as_generation,
                                            const NmPm4EmitConfig *config,
                                            const NmPm4OqConfig *oq_config,
                                            NmPm4SegmentedResult *out_result);

NmEmitStatus nm_pm4_a830_emit_batch_inprocess_with_oq(
    const uint8_t *batch_bytes, size_t batch_len, uint64_t expected_as_generation,
    const NmPm4EmitConfig *config, const NmPm4OqConfig *oq_config,
    NmPm4SegmentedResult *out_result);

/* Pre-compile the immutable Adreno 830 graphics pipeline state into an IB2 dword buffer for
 * CP_SET_DRAW_STATE group 0 binding at draw time (matching nm_pm4_a740_compile_pso_draw_state). */
NmEmitStatus nm_pm4_a830_compile_pso_draw_state(
    const NmRenderPipelinePayload *pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2,
    uint32_t *out_words,
    uint32_t out_capacity_words,
    uint32_t *out_word_count);

/* Pre-compile the immutable VS-only Adreno 830 graphics pipeline state for HW-VSC BINNING_PASS
 * (CP_SET_DRAW_STATE group 0, paired inline with emit_render_pipeline_state_binning_dynamic). */
NmEmitStatus nm_pm4_a830_compile_pso_draw_state_binning(
    const NmRenderPipelinePayload *pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2,
    uint32_t *out_words,
    uint32_t out_capacity_words,
    uint32_t *out_word_count);

/* Metal 3 ICB: pre-compile full self-contained Adreno 830 render pipeline PM4 state for IB2
 * playback (immutable + dynamic state + optional VS/FS embedded const UBOs and imm consts). */
NmEmitStatus nm_pm4_a830_compile_render_pso_full_ib2(
    const NmRenderPipelinePayload *pl,
    const NmRenderPipelineMrtExtPayload *mrt_ext,
    const NmRenderPipelineLinkageExtPayload *link_ext,
    const NmRenderPipelineExt2Payload *ext2,
    int32_t vs_consts_ubo_idx, uint64_t vs_consts_va, uint64_t vs_consts_bytes,
    const uint8_t *vs_imm_bytes, uint32_t vs_imm_len, uint32_t vs_imm_dst_vec4,
    int32_t fs_consts_ubo_idx, uint64_t fs_consts_va, uint64_t fs_consts_bytes,
    const uint8_t *fs_imm_bytes, uint32_t fs_imm_len, uint32_t fs_imm_dst_vec4,
    uint32_t *out_words,
    uint32_t out_capacity_words,
    uint32_t *out_word_count);

/* Metal 3 ICB: pre-compile full self-contained Adreno 830 compute pipeline PM4 state for IB2
 * playback (SP_CS_* + optional embedded const UBO + optional immediate constants). */
typedef struct NmA830ComputePsoIb2Desc {
    uint64_t shader_va;
    uint32_t constlen_vec4s;
    uint32_t full_regs;
    uint32_t half_regs;
    uint32_t branchstack;
    uint32_t instrlen;
    uint32_t shared_size_bytes;
    uint32_t threadsize_mode;
    uint32_t reflect_flags;
    uint32_t local_id_regid;
    uint32_t linear_local_id_regid;
    uint32_t wgid_constid;
    uint32_t wgsize_constid;
    uint32_t wgoffset_constid;
    uint32_t wg_tile_width;
    uint32_t wg_tile_height;
    uint32_t ntex_nsamp_nuav;
    uint64_t pvtmem_va;
    uint32_t pvtmem_size_per_item;
    uint32_t pvtmem_hw_stack_size;
    uint32_t pvtmem_total_size;
    uint32_t pvtmem_stack_offset;
    int32_t  consts_ubo_idx;
    uint32_t reserved0;
    uint64_t consts_ubo_va;
    uint64_t consts_ubo_bytes;
    const uint8_t *imm_bytes;
    uint32_t imm_len;
    uint32_t imm_dst_vec4;
} NmA830ComputePsoIb2Desc;

NmEmitStatus nm_pm4_a830_compile_compute_pso_ib2(
    const NmA830ComputePsoIb2Desc *desc,
    uint32_t *out_words,
    uint32_t out_capacity_words,
    uint32_t *out_word_count);

/* Metal 3 ICB: exact A830 PM4 packet headers & bitmasks derived from Mesa Gen8 XML headers so
 * GPU-side ICB-to-IB2 compiler kernels emit zero hardcoded hardware register numbers. */
typedef struct NmA830IcbPm4Template {
    uint32_t pkt7_nop_prefix;          /* pm4_pkt7_hdr(CP_NOP, 0) & 0xFFFF0000u */
    uint32_t pkt7_wfi_hdr;             /* pm4_pkt7_hdr(CP_WAIT_FOR_IDLE, 0) */
    uint32_t pkt7_set_marker_hdr;      /* pm4_pkt7_hdr(CP_SET_MARKER, 1) */
    uint32_t marker_compute_val;       /* pack_a830_set_marker(RM6_COMPUTE) */
    uint32_t pkt7_exec_cs_hdr;         /* pm4_pkt7_hdr(CP_EXEC_CS, 4) */
    uint32_t pkt7_ls6_cs_const_hdr[4]; /* pm4_pkt7_hdr(CP_LOAD_STATE6_FRAG, 7/11/15/19) for 1..4 vec4s */
    uint32_t pkt7_load_state6_geom_7;  /* pm4_pkt7_hdr(CP_LOAD_STATE6_GEOM, 7) */
    uint32_t ls6_cs_const_w0_base[4];  /* CP_LOAD_STATE6_0(ST6_CONSTANTS, SS6_DIRECT, SB6_CS_SHADER, num_unit=1..4) */
    uint32_t ls6_vs_const_w0_base;     /* CP_LOAD_STATE6_0(ST6_CONSTANTS, SS6_DIRECT, SB6_VS_SHADER, num_unit=1) */
    uint32_t pkt4_cs_bl0_hdr;          /* pm4_pkt4_hdr(SP_CS_BINDLESS_BASE_DESCRIPTOR(0), 2) */
    uint32_t cs_bl_desc_size_lo;       /* BINDLESS_DESCRIPTOR_64B bits in low dword */
    uint32_t pkt4_cs_bl_inv_hdr;       /* pm4_pkt4_hdr(REG_A6XX_SP_CS_BINDLESS_INVALIDATE, 1) */
    uint32_t pkt4_gfx_bl0_hdr;         /* pm4_pkt4_hdr(SP_GFX_BINDLESS_BASE_DESCRIPTOR(0), 2) */
    uint32_t pkt4_gfx_bl1_hdr;         /* pm4_pkt4_hdr(SP_GFX_BINDLESS_BASE_DESCRIPTOR(1), 2) */
    uint32_t gfx_bl_desc_size_lo;      /* BINDLESS_DESCRIPTOR_64B bits in low dword */
    uint32_t pkt4_gfx_bl_inv_hdr;      /* pm4_pkt4_hdr(REG_A6XX_SP_GFX_BINDLESS_INVALIDATE, 1) */
    uint32_t pkt4_cs_ndrange0_hdr;     /* pm4_pkt4_hdr(SP_CS_NDRANGE_0, 7) */
    uint32_t cs_ndrange0_kdim3;        /* SP_CS_NDRANGE_0(A8XX, .kerneldim=3) */
    uint32_t pkt4_cs_ndrange7_hdr;     /* pm4_pkt4_hdr(SP_CS_NDRANGE_7, 1) */
    uint32_t pkt4_vfd_idx_off_hdr;     /* pm4_pkt4_hdr(REG_A6XX_VFD_INDEX_OFFSET, 1) */
    uint32_t pkt4_vfd_inst_off_hdr;    /* pm4_pkt4_hdr(REG_A6XX_VFD_INSTANCE_START_OFFSET, 1) */
    uint32_t pkt4_pc_cntl_hdr;         /* pm4_pkt4_hdr(PC_CNTL(A8XX), 1) */
    uint32_t pkt4_vpc_pc_cntl_hdr;     /* pm4_pkt4_hdr(VPC_PC_CNTL(A8XX), 1) */
    uint32_t pkt4_pc_restart_idx_hdr;  /* pm4_pkt4_hdr(PC_RESTART_INDEX(A8XX), 1) */
    uint32_t pc_cntl_pr_en;            /* PC_CNTL(A8XX, .primitive_restart=true) */
    uint32_t pc_cntl_pr_dis;           /* PC_CNTL(A8XX, .primitive_restart=false) */
    uint32_t vpc_pc_cntl_pr_en;        /* VPC_PC_CNTL(A8XX, .primitive_restart=true) */
    uint32_t vpc_pc_cntl_pr_dis;       /* VPC_PC_CNTL(A8XX, .primitive_restart=false) */
    uint32_t pkt7_draw_auto_hdr;       /* pm4_pkt7_hdr(CP_DRAW_INDX_OFFSET, 3) */
    uint32_t pkt7_draw_idx_hdr;        /* pm4_pkt7_hdr(CP_DRAW_INDX_OFFSET, 7) */
    uint32_t draw_w0_auto[5];          /* CP_DRAW_INDX_OFFSET_0 auto-index for MTLPrimitiveType 0..4 */
    uint32_t draw_w0_idx16[5];         /* CP_DRAW_INDX_OFFSET_0 UInt16 indexed for MTLPrimitiveType 0..4 */
    uint32_t draw_w0_idx32[5];         /* CP_DRAW_INDX_OFFSET_0 UInt32 indexed for MTLPrimitiveType 0..4 */
    uint32_t ubo1_size_384;            /* A6XX_UBO_1_SIZE(24u) for 384B vaTable */
    uint32_t pkt4_vfd_vb_hdr[16];      /* pm4_pkt4_hdr(REG_A6XX_VFD_VERTEX_BUFFER_BASE(i), 4) for i=0..15 */
    uint32_t cs_barrier_word_count;    /* number of valid dwords in cs_barrier_words[] */
    uint32_t cs_barrier_words[16];     /* exact A830 compute memory barrier sequence */
} NmA830IcbPm4Template;

NmEmitStatus nm_pm4_a830_fill_icb_pm4_template(NmA830IcbPm4Template *out_tpl);

/* Build the Adreno 830 L1-preemption GMEM bin-restore preamble stream (`BIN_PREAMBLE_AMBLE_TYPE`)
 * for either the BR (`is_bv == 0`) or BV (`is_bv != 0`) thread, matching Mesa `tu_emit_bin_preamble<A8XX>`.
 * Required whenever the kernel programs `CP_CONTEXT_SWITCH_CNTL` with `LEVEL(1) | SKIP_SAVE_RESTORE`. */
NmEmitStatus nm_pm4_a830_build_bin_preamble(int is_bv,
                                            uint64_t border_color_va,
                                            uint32_t *out_words,
                                            uint32_t out_capacity_words,
                                            uint32_t *out_word_count);

/* Arm the calling thread's next Adreno 830 batch emit with persistent GPU-resident BR/BV
 * `BIN_PREAMBLE_AMBLE_TYPE` streams (consumed and auto-cleared by `emit_command_batch`).
 * Passing 0/0 disarms any pending thread-local bin preamble. */
void nm_pm4_a830_bin_preamble_arm(uint64_t br_va, uint32_t br_dwords,
                                  uint64_t bv_va, uint32_t bv_dwords);

/* Export a SegmentedResult to a Mesa .rd file tagged with RD_CHIP_ID = 0x44050001 (A830)
 * for offline Mesa cffdump verification in authentic Gen8/A8XX decode mode. */
NmEmitStatus nm_pm4_a830_write_rd(const NmPm4SegmentedResult *result, uint64_t base_ib_va,
                                  const char *out_path);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_PM4_A830_CABI_H */
