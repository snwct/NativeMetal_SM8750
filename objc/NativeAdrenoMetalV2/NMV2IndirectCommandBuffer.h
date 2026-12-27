// SPDX-License-Identifier: BSD-2-Clause-Patent
// Metal 3 Indirect Command Buffers (`MTLIndirectCommandBuffer` Phase A + B + C):
//   - Phase A: CPU-encoded Render & Compute ICBs + Blit reset/copy/optimize + inheritPipelineState/inheritBuffers
//   - Phase B: GPU IB2 execution (`CP_INDIRECT_BUFFER`) + GPU-computed indirect execution range
//   - Phase C: Compute-shader GPU-encoded ICBs (`air.*_render_command` / `air.*_compute_command`) + ArgBuf handles
#ifndef NM_V2_INDIRECT_COMMAND_BUFFER_H
#define NM_V2_INDIRECT_COMMAND_BUFFER_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>

#include "NativeMetalV2FFI.h"
#include "pm4_a740/pm4_a830_cabi.h"

NS_ASSUME_NONNULL_BEGIN

// Canonical binary ABI shared with rust/metal-plan/src/icb.rs and cpp/air-to-nir/src/air_icb.inc.
static constexpr uint32_t kNMV2IcbMagic           = 0x4E4D4943u; // "NMIC"
static constexpr uint32_t kNMV2IcbComputePsoMagic = 0x4E4D4350u; // "NMCP"
static constexpr uint32_t kNMV2IcbRenderPsoMagic  = 0x4E4D5250u; // "NMRP"
static constexpr uint32_t kNMV2IcbHeaderBytes     = 64u;
static constexpr uint32_t kNMV2IcbSlotStride      = 1024u;
static constexpr uint32_t kNMV2IcbPsoSlotBytes    = 4096u;
static constexpr uint32_t kNMV2IcbPsoSlotDwords   = kNMV2IcbPsoSlotBytes / 4u;
static constexpr uint32_t kNMV2IcbPsoMaxSlots     = 1024u; // 4 MiB device PSO record arena

enum NMV2IcbCmdKind : uint32_t {
    kNMV2IcbCmdEmpty                = 0u,
    kNMV2IcbCmdDraw                 = 1u,
    kNMV2IcbCmdDrawIndexed          = 2u,
    kNMV2IcbCmdDispatchThreadgroups = 3u,
    kNMV2IcbCmdDispatchThreads      = 4u,
};

enum NMV2IcbHeaderFlags : uint32_t {
    kNMV2IcbHdrInheritPso    = 1u << 0u,
    kNMV2IcbHdrInheritBufs   = 1u << 1u,
    kNMV2IcbHdrIsCompute     = 1u << 2u,
    kNMV2IcbHdrDynAttrStride = 1u << 3u,
};

struct NMV2IcbHeader {
    uint32_t magic;
    uint32_t max_commands;
    uint32_t command_types;
    uint32_t flags;
    uint32_t max_vbufs;
    uint32_t max_fbufs;
    uint32_t max_kbufs;
    uint32_t max_ktg;
    uint32_t slot_stride;
    uint32_t cpu_dirty_gen;
    uint32_t gpu_written_flag;
    uint32_t reserved[5];
};
static_assert(sizeof(NMV2IcbHeader) == kNMV2IcbHeaderBytes, "NMV2IcbHeader must be 64B");

struct NMV2IcbRenderSlot {
    uint32_t cmd_kind;         // +0
    uint32_t prim_type;        // +4
    uint32_t index_type;       // +8 (0=UInt16, 1=UInt32)
    uint32_t flags;            // +12 (bit0=pso,1=cull,2=winding,3=fill,4=dbias,5=dclip,6=dss)
    uint64_t pso_handle;       // +16
    uint32_t vstart_or_bvtx;   // +24
    uint32_t v_or_idx_count;   // +28
    uint32_t instance_count;   // +32
    uint32_t base_instance;    // +36
    uint64_t index_buffer_va;  // +40
    uint32_t vbuf_mask;        // +48
    uint32_t fbuf_mask;        // +52
    uint32_t state_packed;     // +56 (byte0=cull, byte1=winding, byte2=fill, byte3=depth_clip)
    uint32_t reserved0;        // +60
    float    depth_bias;       // +64
    float    depth_slope;      // +68
    float    depth_clamp;      // +72
    uint32_t reserved1;        // +76
    uint64_t dss_handle;       // +80
    uint32_t vbuf_stride_mask; // +88
    uint32_t reserved2;        // +92
    uint64_t vbuf_va[32];      // +96  (256B)
    uint64_t fbuf_va[32];      // +352 (256B)
    uint32_t vbuf_stride[32];  // +608 (128B)
    uint32_t pad[72];          // +736 (288B)
};
static_assert(sizeof(NMV2IcbRenderSlot) == kNMV2IcbSlotStride, "NMV2IcbRenderSlot must be 1024B");

struct NMV2IcbComputeSlot {
    uint32_t cmd_kind;         // +0 (0=Empty, 3=Threadgroups, 4=Threads)
    uint32_t flags;            // +4 (bit0=pso, bit1=barrier, bit2=stage_in_region)
    uint64_t pso_handle;       // +8
    uint32_t grid[3];          // +16
    uint32_t reserved0;        // +28
    uint32_t tg[3];            // +32
    uint32_t kbuf_mask;        // +44
    uint32_t ktg_mask;         // +48
    uint32_t kbuf_stride_mask; // +52
    uint32_t stage_in_orig[3]; // +56
    uint32_t stage_in_size[3]; // +68
    uint32_t reserved1[4];     // +80
    uint64_t kbuf_va[32];      // +96  (256B)
    uint32_t ktg_len[32];      // +352 (128B)
    uint32_t kbuf_stride[32];  // +480 (128B)
    uint32_t pad[104];         // +608 (416B)
};
static_assert(sizeof(NMV2IcbComputeSlot) == kNMV2IcbSlotStride, "NMV2IcbComputeSlot must be 1024B");

// GPU-resident PSO records stored in the device-wide 4 MiB ICB PSO arena.
struct NMV2IcbComputePsoRecord {
    uint32_t magic;               // +0  'NMCP'
    uint32_t pm4_word_count;      // +4
    uint32_t dp_vec4;             // +8  (0xFFFFFFFFu if unused)
    uint32_t subgroup_size;       // +12
    uint32_t static_shared_bytes; // +16
    uint32_t constlen_vec4s;      // +20
    uint32_t dyn_tg_slot_count;   // +24
    uint32_t reserved0;           // +28
    uint32_t dyn_tg_slots[32];    // +32 (128B -> ends at 160 = dword 40)
    uint32_t pm4_words[kNMV2IcbPsoSlotDwords - 40u];
};
static_assert(sizeof(NMV2IcbComputePsoRecord) == kNMV2IcbPsoSlotBytes, "ComputePsoRecord must be 4096B");

struct NMV2IcbRenderPsoRecord {
    uint32_t magic;                  // +0  'NMRP'
    uint32_t pm4_word_count;         // +4
    uint32_t vs_dp_offset_vec4;      // +8
    uint32_t vs_dp_dwords;           // +12
    uint32_t flags;                  // +16 (bit0=vs_va_tbl, bit1=fs_va_tbl, bit2=fs_desc_set1)
    uint32_t vfd_binding_count;      // +20 (0..16)
    uint32_t vfd_dynamic_stride_mask;// +24
    uint32_t reserved0;              // +28
    uint32_t vfd_metal_slot[16];     // +32 (64B)
    uint32_t vfd_default_stride[16]; // +96 (64B -> ends at 160 = dword 40)
    uint32_t pm4_words[kNMV2IcbPsoSlotDwords - 40u];
};
static_assert(sizeof(NMV2IcbRenderPsoRecord) == kNMV2IcbPsoSlotBytes, "RenderPsoRecord must be 4096B");

// Metadata passed from NativeAdrenoMetalV2.mm when compiling PSO records.
struct NMV2IcbComputePsoMeta {
    NmA830ComputePsoIb2Desc pm4_desc;
    uint32_t dp_vec4;
    uint32_t subgroup_size;
    uint32_t dyn_tg_slot_count;
    uint32_t dyn_tg_slots[32];
    NmV2ResourceInfo shader_res;
    NmV2ResourceInfo pvtmem_res;
};

struct NMV2IcbRenderPsoMeta {
    NmV2RenderPipelineDesc desc;
    NmV2RenderPipelineMrtExt mrt_ext;
    BOOL has_mrt_ext;
    NmV2RenderPipelineLinkageExt link_ext;
    BOOL has_link_ext;
    NmV2RenderPipelineExt2 ext2;
    BOOL has_ext2;
    int32_t vs_consts_ubo_idx;
    uint64_t vs_consts_va;
    uint64_t vs_consts_bytes;
    const uint8_t * _Nullable vs_imm_bytes;
    uint32_t vs_imm_len;
    uint32_t vs_imm_dst_vec4;
    int32_t fs_consts_ubo_idx;
    uint64_t fs_consts_va;
    uint64_t fs_consts_bytes;
    const uint8_t * _Nullable fs_imm_bytes;
    uint32_t fs_imm_len;
    uint32_t fs_imm_dst_vec4;
    uint32_t vs_dp_offset_vec4;
    uint32_t vs_dp_dwords;
    uint32_t flags; // bit0=vs_va_tbl, bit1=fs_va_tbl, bit2=fs_desc_set1
    uint32_t vfd_binding_count;
    uint32_t vfd_dynamic_stride_mask;
    uint32_t vfd_metal_slot[16];
    uint32_t vfd_default_stride[16];
    NmV2ResourceInfo vs_res;
    NmV2ResourceInfo fs_res;
    NmV2ResourceInfo vs_pvt_res;
    NmV2ResourceInfo fs_pvt_res;
};

// Snapshots of active encoder state for GPU ICB->IB2 translation.
struct NMV2IcbComputeEncoderSnapshot {
    id<MTLCommandBuffer> _Nullable cmdBuf;
    id<MTLDevice> _Nullable device;
    id<MTLComputePipelineState> _Nullable pipeline;
    uint64_t parentVaTable[32];
    uint32_t parentTgLens[32];
    uint32_t defaultDpVec4;
    uint32_t defaultSubgroupSize;
    uint32_t defaultStaticSharedBytes;
    uint32_t defaultConstlenVec4s;
    uint32_t defaultDynTgSlotCount;
    uint32_t defaultDynTgSlots[32];
    id<MTLBuffer> _Nullable parentDescBuf; // 64B-aligned packed parent tex/samp/buf descriptors (optional)
    uint32_t parentDescSlots;              // number of 64B descriptor slots (>= 32)
    uint32_t extraResCount;
    NmV2ResourceInfo extraRes[256];
    uint8_t extraIsWrite[256];
};

struct NMV2IcbRenderEncoderSnapshot {
    id<MTLCommandBuffer> _Nullable cmdBuf;
    id<MTLDevice> _Nullable device;
    id<MTLRenderPipelineState> _Nullable pipeline;
    uint64_t parentVsVaTable[32];
    uint64_t parentFsVaTable[32];
    uint32_t defaultVsDpOffset;
    uint32_t defaultVsDpDwords;
    uint32_t defaultFlags;
    uint32_t defaultVfdBindingCount;
    uint32_t defaultVfdMetalSlot[16];
    uint32_t defaultVfdDefaultStride[16];
    id<MTLBuffer> _Nullable parentVsDescBuf;
    uint32_t parentVsDescSlots;
    id<MTLBuffer> _Nullable parentFsDescBuf;
    uint32_t parentFsDescSlots;
    uint32_t extraResCount;
    NmV2ResourceInfo extraRes[256];
    uint8_t extraIsWrite[256];
};

// Bridge callbacks implemented once in NativeAdrenoMetalV2.mm (keeps NativeAdrenoMetalV2.mm lean).
uint32_t nmv2_icb_device_chip_id(id<MTLDevice> device);
id<MTLBuffer> _Nullable nmv2_icb_alloc_shared_buffer(id<MTLDevice> device, NSUInteger byteSize);
BOOL nmv2_icb_get_buffer_res_info(id<MTLBuffer> _Nullable buf, NmV2ResourceInfo *outInfo);
BOOL nmv2_icb_compile_render_pso_ib2(id<MTLDevice> device,
                                     const NMV2IcbRenderPsoMeta *meta,
                                     uint32_t *outWords,
                                     uint32_t maxWords,
                                     uint32_t *outWrittenWords);
void nmv2_icb_cb_retain_object(id<MTLCommandBuffer> cb, id _Nullable obj);
BOOL nmv2_icb_cb_begin_pre_pass_hoist(id<MTLCommandBuffer> cb);
BOOL nmv2_icb_cb_end_pre_pass_hoist(id<MTLCommandBuffer> cb);
BOOL nmv2_icb_cb_execute_indirect_ib2(id<MTLCommandBuffer> cb,
                                      id<MTLBuffer> ib2Buf,
                                      uint64_t ib2Offset,
                                      uint32_t ib2WordCount,
                                      BOOL isCompute,
                                      BOOL disableSds,
                                      const NmV2ResourceInfo * _Nullable extraRes,
                                      const uint8_t * _Nullable extraIsWrite,
                                      uint32_t extraCount);
BOOL nmv2_icb_prepare_compute_encoder_for_ib2(id<MTLComputeCommandEncoder> enc,
                                              BOOL inheritPipelineState,
                                              BOOL inheritBuffers,
                                              NMV2IcbComputeEncoderSnapshot *outSnap);
BOOL nmv2_icb_rebind_inherited_compute_pso_for_ib2(id<MTLComputeCommandEncoder> enc,
                                                   BOOL forceMaxDynamicShared);
void nmv2_icb_finish_compute_encoder_after_ib2(id<MTLComputeCommandEncoder> enc);
BOOL nmv2_icb_prepare_render_encoder_for_ib2(id<MTLRenderCommandEncoder> enc,
                                             BOOL inheritPipelineState,
                                             BOOL inheritBuffers,
                                             NMV2IcbRenderEncoderSnapshot *outSnap);
void nmv2_icb_finish_render_encoder_after_ib2(id<MTLRenderCommandEncoder> enc);

// Public ObjC class declaration.
@interface NMV2IndirectCommandBuffer : NSObject <MTLIndirectCommandBuffer>
@property(readonly) id<MTLDevice> device;
@property(readonly) NSUInteger size;
@property(readonly) MTLResourceID gpuResourceID;
@property(readonly) BOOL isCompute;
@property(readonly) BOOL inheritPipelineState;
@property(readonly) BOOL inheritBuffers;
@property(readonly, nullable) id<MTLBuffer> backingBuffer;
- (void)nmv2MarkGpuDirty;
@end

// Device / PSO / ArgBuf / Encoder entrypoints called by thin hooks in NativeAdrenoMetalV2.mm.
id<MTLIndirectCommandBuffer> _Nullable nmv2_new_indirect_command_buffer(
    id<MTLDevice> device,
    MTLIndirectCommandBufferDescriptor * _Nullable descriptor,
    NSUInteger maxCommandCount,
    MTLResourceOptions options);

uint64_t nmv2_icb_register_compute_pso(id<MTLDevice> device,
                                       const NMV2IcbComputePsoMeta *meta);
uint64_t nmv2_icb_register_render_pso(id<MTLDevice> device,
                                      const NMV2IcbRenderPsoMeta *meta);
void nmv2_icb_unregister_pso(id<MTLDevice> _Nullable device, uint64_t handle);
void nmv2_icb_device_cleanup(id<MTLDevice> device);

void nmv2_icb_note_argbuf_icb(id<MTLIndirectCommandBuffer> _Nullable icb);

void nmv2_render_execute_icb_range(id<MTLRenderCommandEncoder> encoder,
                                   id<MTLIndirectCommandBuffer> _Nullable icb,
                                   NSRange executionRange);
void nmv2_render_execute_icb_indirect(id<MTLRenderCommandEncoder> encoder,
                                      id<MTLIndirectCommandBuffer> _Nullable icb,
                                      id<MTLBuffer> _Nullable indirectRangeBuffer,
                                      NSUInteger indirectBufferOffset);

void nmv2_compute_execute_icb_range(id<MTLComputeCommandEncoder> encoder,
                                    id<MTLIndirectCommandBuffer> _Nullable icb,
                                    NSRange executionRange);
void nmv2_compute_execute_icb_indirect(id<MTLComputeCommandEncoder> encoder,
                                       id<MTLIndirectCommandBuffer> _Nullable icb,
                                       id<MTLBuffer> _Nullable indirectRangeBuffer,
                                       NSUInteger indirectBufferOffset);

void nmv2_blit_reset_icb(id<MTLBlitCommandEncoder> encoder,
                         id<MTLIndirectCommandBuffer> _Nullable icb,
                         NSRange range);
void nmv2_blit_copy_icb(id<MTLBlitCommandEncoder> encoder,
                        id<MTLIndirectCommandBuffer> _Nullable source,
                        NSRange sourceRange,
                        id<MTLIndirectCommandBuffer> _Nullable destination,
                        NSUInteger destinationIndex);
void nmv2_blit_optimize_icb(id<MTLBlitCommandEncoder> encoder,
                            id<MTLIndirectCommandBuffer> _Nullable icb,
                            NSRange range);

NS_ASSUME_NONNULL_END

#endif // NM_V2_INDIRECT_COMMAND_BUFFER_H
