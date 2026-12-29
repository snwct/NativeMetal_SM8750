// SPDX-License-Identifier: BSD-2-Clause-Patent
#ifndef NATIVEMETAL_NMV2_METAL4_BRIDGE_H
#define NATIVEMETAL_NMV2_METAL4_BRIDGE_H

#include <TargetConditionals.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stddef.h>
#include <stdint.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

NS_ASSUME_NONNULL_BEGIN

// ============================================================================
// Narrow C Bridge Between Modular Metal 4 Subsystems and NativeAdrenoMetalV2.mm
// (#107 modularity: keeps NMV2DeviceState / NMV2CommandBuffer internals private)
// ============================================================================

// Shared render-target barrier scope bit for NMV2RenderCommandEncoder and
// NMV2Metal4RenderCommandEncoder. MTLBarrierScopeRenderTargets is API_UNAVAILABLE(ios),
// so iOS preserves the same internal bit (1UL << 2) to keep full render-target
// write-after-read synchronization (`nm_v2_batch_barrier(batch, 1u, 1u)`).
#if TARGET_OS_OSX || TARGET_OS_MACCATALYST
#ifdef __cplusplus
static constexpr MTLBarrierScope kNMV2BarrierScopeRenderTargets = MTLBarrierScopeRenderTargets;
static_assert(kNMV2BarrierScopeRenderTargets == (MTLBarrierScope)(1UL << 2),
              "kNMV2BarrierScopeRenderTargets must equal MTLBarrierScopeRenderTargets (1UL << 2)");
#else
static const MTLBarrierScope kNMV2BarrierScopeRenderTargets = MTLBarrierScopeRenderTargets;
_Static_assert(MTLBarrierScopeRenderTargets == (1UL << 2),
               "kNMV2BarrierScopeRenderTargets must equal MTLBarrierScopeRenderTargets (1UL << 2)");
#endif
#else
#ifdef __cplusplus
static constexpr MTLBarrierScope kNMV2BarrierScopeRenderTargets = (MTLBarrierScope)(1UL << 2);
#else
static const MTLBarrierScope kNMV2BarrierScopeRenderTargets = (MTLBarrierScope)(1UL << 2);
#endif
#endif

// Resolves a live GPU virtual address to its owning MTLBuffer and byte offset.
id<MTLBuffer> _Nullable nm_v2_m4_lookup_buffer_for_gpu_va(
    id<MTLDevice> device,
    uint64_t gpuVa,
    uint64_t * _Nullable outOffset);

// Weak-reference registry mapping Tier-2 texture/sampler slots and Metal 4
// MTLResourceID handles (MTLTensor, MTLAccelerationStructure, VFT, IFT,
// ICB, MTLTextureViewPool views) back to their owning Metal objects.
void nm_v2_m4_register_tier2_tex_owner(id<MTLDevice> device, uint32_t slot, id<MTLTexture> tex);
void nm_v2_m4_unregister_tier2_tex_owner(id<MTLDevice> device, uint32_t slot);
id<MTLTexture> _Nullable nm_v2_m4_lookup_texture_for_resource_id(id<MTLDevice> device, uint64_t resourceID);

void nm_v2_m4_register_tier2_smp_owner(id<MTLDevice> device, uint32_t slot, id<MTLSamplerState> smp);
void nm_v2_m4_unregister_tier2_smp_owner(id<MTLDevice> device, uint32_t slot);
id<MTLSamplerState> _Nullable nm_v2_m4_lookup_sampler_for_resource_id(id<MTLDevice> device, uint64_t resourceID);

void nm_v2_m4_register_resource_id(uint64_t resourceID, id resource);
void nm_v2_m4_unregister_resource_id(uint64_t resourceID);
id _Nullable nm_v2_m4_lookup_resource_for_id(uint64_t resourceID);

// Tier-2 texture descriptor heap contiguous allocation & slot update for MTLTextureViewPool.
BOOL nm_v2_m4_pack_texture_descriptor(id<MTLTexture> tex, uint32_t *outDwords);
uint32_t nm_v2_m4_alloc_tier2_tex_slot_block(id<MTLDevice> device, uint32_t count);
void nm_v2_m4_write_tier2_tex_slot(id<MTLDevice> device, uint32_t slot, const uint32_t *dwords);
void nm_v2_m4_free_tier2_tex_slot_block(id<MTLDevice> device, uint32_t baseSlot, uint32_t count);

// Adreno GPU timestamp clock frequency in ticks per second (19.2 MHz CP_ALWAYS_ON_COUNTER).
uint64_t nm_v2_m4_timestamp_frequency(id<MTLDevice> device);

// Emits a raw GPU timestamp write into `buffer` at `offset` (8-byte aligned) on `cb`.
BOOL nm_v2_m4_cb_emit_raw_timestamp(id<MTLCommandBuffer> cb,
                                    id<MTLBuffer> buffer,
                                    uint64_t offset,
                                    BOOL withBarrier);

// Emits a full GPU cache/execution barrier on `cb` (reusing NMV2 counter/barrier bridge).
BOOL nm_v2_m4_cb_emit_barrier(id<MTLCommandBuffer> cb);

// Marks a command buffer as failed with an explicit error message.
void nm_v2_m4_cb_record_error(id<MTLCommandBuffer> cb, NSString *message);

// Queries the GPU-resident descriptor buffer backing an NMV2Tensor (implemented by M4-4;
// weak-linked / nullable when called on non-tensor objects).
id<MTLBuffer> _Nullable nm_v2_m4_tensor_descriptor_buffer(id _Nullable obj);

// Returns the backing data buffer of an NMV2Tensor (for residency tracking in encoders).
id<MTLBuffer> _Nullable nm_v2_m4_tensor_data_buffer(id _Nullable obj);

// Performs a GPU/CPU strided tensor copy on `cb` (implemented by M4-4).
BOOL nm_v2_m4_encode_copy_tensor(id<MTLCommandBuffer> cb,
                                 id<MTLTensor> sourceTensor,
                                 MTLTensorExtents *sourceOrigin,
                                 MTLTensorExtents *sourceDimensions,
                                 id<MTLTensor> destinationTensor,
                                 MTLTensorExtents *destinationOrigin,
                                 MTLTensorExtents *destinationDimensions,
                                 NSError * _Nullable * _Nullable error);

BOOL nm_v2_m4_encode_copy_tensor_plane(id<MTLCommandBuffer> cb,
                                       id<MTLTensor> sourceTensor,
                                       MTLTensorExtents *sourceOrigin,
                                       MTLTensorExtents *sourceDimensions,
                                       NSInteger sourcePlane,
                                       id<MTLTensor> destinationTensor,
                                       MTLTensorExtents *destinationOrigin,
                                       MTLTensorExtents *destinationDimensions,
                                       NSInteger destinationPlane,
                                       NSError * _Nullable * _Nullable error);

// Writes a GPU timestamp into an MTL4CounterHeap on `cb` (implemented by M4-3).
BOOL nm_v2_m4_counter_heap_write_timestamp(id<MTLCommandBuffer> cb,
                                           id<MTL4CounterHeap> counterHeap,
                                           NSUInteger index,
                                           BOOL precise);

// Resolves a range of entries from an MTL4CounterHeap into a GPU buffer range on `cb` (implemented by M4-3).
BOOL nm_v2_m4_counter_heap_resolve_gpu(id<MTLCommandBuffer> cb,
                                       id<MTL4CounterHeap> counterHeap,
                                       NSRange range,
                                       MTL4BufferRange bufferRange,
                                       id<MTLFence> _Nullable waitFence,
                                       id<MTLFence> _Nullable updateFence);

// Creates a Metal 4 command encoder attached to an MTL4CommandBuffer (implemented by M4-2).
id<MTL4ComputeCommandEncoder> _Nullable nm_v2_m4_new_compute_encoder(id<MTL4CommandBuffer> cb4);
id<MTL4RenderCommandEncoder> _Nullable nm_v2_m4_new_render_encoder(
    id<MTL4CommandBuffer> cb4,
    MTL4RenderPassDescriptor *descriptor,
    MTL4RenderEncoderOptions options);
id<MTL4MachineLearningCommandEncoder> _Nullable nm_v2_m4_new_ml_encoder(id<MTL4CommandBuffer> cb4);

// Replays a recorded Metal 4 command buffer's encoder ops onto an underlying NMV2CommandBuffer.
BOOL nm_v2_m4_replay_command_buffers(
    id<MTLDevice> device,
    id<MTLCommandBuffer> dstCb,
    NSArray<id<MTL4CommandBuffer>> *commandBuffers,
    NSError * _Nullable * _Nullable outError);

NS_ASSUME_NONNULL_END

#pragma clang diagnostic pop

#endif // NATIVEMETAL_NMV2_METAL4_BRIDGE_H
