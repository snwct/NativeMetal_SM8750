// SPDX-License-Identifier: BSD-2-Clause-Patent
#ifndef NATIVEMETAL_NMV2_MESH_PIPELINE_H
#define NATIVEMETAL_NMV2_MESH_PIPELINE_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>

#include "air_to_nir/air_to_nir_cabi.h"

NS_ASSUME_NONNULL_BEGIN

// Forward-declared opaque mesh pipeline state attached to NMV2RenderPipelineState.
@interface NMV2MeshPipelineState : NSObject
@property(readonly) NSUInteger maxTotalThreadsPerObjectThreadgroup;
@property(readonly) NSUInteger maxTotalThreadsPerMeshThreadgroup;
@property(readonly) NSUInteger objectThreadExecutionWidth;
@property(readonly) NSUInteger meshThreadExecutionWidth;
@property(readonly) NSUInteger maxTotalThreadgroupsPerMeshGrid;
@property(readonly) uint32_t topology; // 1=point, 2=line, 3=triangle
@property(readonly) BOOL hasObjectStage;
- (id<MTLFunctionHandle> _Nullable)functionHandleWithFunction:(id<MTLFunction>)function
                                                        stage:(MTLRenderStages)stage;
@end

// Lazy per-NMV2RenderCommandEncoder object/mesh stage binding container.
@interface NMV2MeshEncoderState : NSObject
@end

// ============================================================================
// Bridge callbacks implemented in NativeAdrenoMetalV2.mm
// ============================================================================

BOOL nm_v2_mesh_inspect_function_metadata(id<MTLFunction> fnObj,
                                          NmAirMeshMetadata *outMeta);

id<MTLComputePipelineState> _Nullable nm_v2_mesh_compile_compute_stage(
    id<MTLDevice> device,
    id<MTLFunction> fnObj,
    MTLLinkedFunctions * _Nullable linkedFunctions,
    BOOL meshHasObject,
    NSString * _Nullable label,
    NSError * _Nullable * _Nullable error);

id<MTLFunction> _Nullable nm_v2_mesh_make_passthrough_vs(
    id<MTLDevice> device,
    id<MTLFunction> _Nullable objFn,
    id<MTLFunction> meshFn,
    const NmAirMeshMetadata *meshMeta,
    NSError * _Nullable * _Nullable error);

BOOL nm_v2_mesh_lookup_binary_archive(
    id<MTLDevice> device,
    MTLMeshRenderPipelineDescriptor *descriptor,
    BOOL failOnMiss,
    id<MTLFunction> _Nullable * _Nonnull ioObjFn,
    id<MTLFunction> _Nullable * _Nonnull ioMeshFn,
    id<MTLFunction> _Nullable * _Nonnull ioFragFn,
    NSError * _Nullable * _Nullable error);

void nm_v2_render_pso_set_mesh_state(id<MTLRenderPipelineState> pso,
                                     NMV2MeshPipelineState *meshState);

NMV2MeshPipelineState * _Nullable nm_v2_render_pso_get_mesh_state(
    id<MTLRenderPipelineState> _Nullable pso);

id<MTLCommandBuffer> _Nullable nm_v2_render_enc_get_cb(id<MTLRenderCommandEncoder> enc);

id<MTLRenderPipelineState> _Nullable nm_v2_render_enc_get_pso(id<MTLRenderCommandEncoder> enc);

void nm_v2_render_enc_draw_mesh_indirect(id<MTLRenderCommandEncoder> enc,
                                         MTLPrimitiveType primitiveType,
                                         id<MTLBuffer> outVertsAndArgsBuf);

void nm_v2_cb_emit_indirect_read_barrier(id<MTLCommandBuffer> cb);

// ============================================================================
// Public Entry Points Called From NativeAdrenoMetalV2.mm
// ============================================================================

id<MTLRenderPipelineState> _Nullable nmv2_mesh_new_render_pipeline_state(
    id<MTLDevice> device,
    MTLMeshRenderPipelineDescriptor *descriptor,
    MTLPipelineOption options,
    MTLAutoreleasedRenderPipelineReflection * _Nullable reflection,
    NSError * _Nullable * _Nullable error);

NMV2MeshEncoderState *nmv2_mesh_encoder_state_create(void);

void nmv2_mesh_enc_set_buffer(NMV2MeshEncoderState *state,
                              BOOL isMeshStage,
                              id<MTLBuffer> _Nullable buffer,
                              NSUInteger offset,
                              NSUInteger index);

void nmv2_mesh_enc_set_buffer_offset(NMV2MeshEncoderState *state,
                                     BOOL isMeshStage,
                                     NSUInteger offset,
                                     NSUInteger index);

void nmv2_mesh_enc_set_bytes(NMV2MeshEncoderState *state,
                             id<MTLDevice> device,
                             BOOL isMeshStage,
                             const void *bytes,
                             NSUInteger length,
                             NSUInteger index);

void nmv2_mesh_enc_set_texture(NMV2MeshEncoderState *state,
                               BOOL isMeshStage,
                               id<MTLTexture> _Nullable texture,
                               NSUInteger index);

void nmv2_mesh_enc_set_sampler(NMV2MeshEncoderState *state,
                               BOOL isMeshStage,
                               id<MTLSamplerState> _Nullable sampler,
                               BOOL hasLodClamp,
                               float lodMinClamp,
                               float lodMaxClamp,
                               NSUInteger index);

void nmv2_mesh_enc_set_object_tg_mem(NMV2MeshEncoderState *state,
                                     NSUInteger length,
                                     NSUInteger index);

void nmv2_mesh_enc_draw_threadgroups(id<MTLRenderCommandEncoder> enc,
                                     NMV2MeshEncoderState * _Nullable state,
                                     MTLSize threadgroupsPerGrid,
                                     MTLSize threadsPerObjectThreadgroup,
                                     MTLSize threadsPerMeshThreadgroup);

void nmv2_mesh_enc_draw_threads(id<MTLRenderCommandEncoder> enc,
                                NMV2MeshEncoderState * _Nullable state,
                                MTLSize threadsPerGrid,
                                MTLSize threadsPerObjectThreadgroup,
                                MTLSize threadsPerMeshThreadgroup);

void nmv2_mesh_enc_draw_indirect(id<MTLRenderCommandEncoder> enc,
                                 NMV2MeshEncoderState * _Nullable state,
                                 id<MTLBuffer> indirectBuffer,
                                 NSUInteger indirectBufferOffset,
                                 MTLSize threadsPerObjectThreadgroup,
                                 MTLSize threadsPerMeshThreadgroup);

NS_ASSUME_NONNULL_END

#endif // NATIVEMETAL_NMV2_MESH_PIPELINE_H
