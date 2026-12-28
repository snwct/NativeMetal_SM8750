// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "NMV2MeshPipeline.h"
#import "NMV2IndirectCommandBuffer.h"

#include <algorithm>
#include <cstring>

static constexpr uint32_t kNmV2MeshMaxBuffers = 30u; // Slot 30 reserved for NmAirMeshStageMetaUbo
static constexpr uint32_t kNmV2MeshMaxTextures = 128u;
static constexpr uint32_t kNmV2MeshMaxSamplers = 16u;
static constexpr uint32_t kNmV2MeshMaxTgMemSlots = 31u;
static constexpr uint64_t kNmV2MeshMaxTransientBytes = 32ULL * 1024ULL * 1024ULL;
static constexpr uint32_t kNmV2MeshMaxWorkItems = 65536u;

static inline uint32_t nmv2_mesh_align16(uint32_t v) {
    return (v + 15u) & ~15u;
}

static inline NSUInteger nmv2_mesh_ceil_div(NSUInteger a, NSUInteger b) {
    if (b == 0u) return a;
    return (a + b - 1u) / b;
}

static NSError *nmv2_mesh_make_error(NSString *msg) {
    return [NSError errorWithDomain:@"NativeAdrenoMetalV2.Mesh"
                               code:-1
                           userInfo:@{NSLocalizedDescriptionKey: msg ?: @"mesh pipeline error"}];
}

// ============================================================================
// NMV2MeshPipelineState
// ============================================================================

@implementation NMV2MeshPipelineState {
@public
    id<MTLComputePipelineState> _objectPso;
    id<MTLComputePipelineState> _meshPso;
    NmAirMeshMetadata _meshMeta;
    uint32_t _payloadStride;
    NSUInteger _maxTotalThreadsPerObjectThreadgroup;
    NSUInteger _maxTotalThreadsPerMeshThreadgroup;
    NSUInteger _maxTotalThreadgroupsPerMeshGrid;
}

- (NSUInteger)maxTotalThreadsPerObjectThreadgroup { return _maxTotalThreadsPerObjectThreadgroup; }
- (NSUInteger)maxTotalThreadsPerMeshThreadgroup { return _maxTotalThreadsPerMeshThreadgroup; }
- (NSUInteger)objectThreadExecutionWidth {
    return _objectPso ? _objectPso.threadExecutionWidth : 64u;
}
- (NSUInteger)meshThreadExecutionWidth {
    return _meshPso ? _meshPso.threadExecutionWidth : 64u;
}
- (NSUInteger)maxTotalThreadgroupsPerMeshGrid { return _maxTotalThreadgroupsPerMeshGrid; }
- (uint32_t)topology { return _meshMeta.topology ? _meshMeta.topology : 3u; }
- (BOOL)hasObjectStage { return _objectPso != nil; }

- (id<MTLFunctionHandle> _Nullable)functionHandleWithFunction:(id<MTLFunction>)function
                                                        stage:(MTLRenderStages)stage {
    if (!function) return nil;
    if (stage == MTLRenderStageObject && _objectPso) {
        return [_objectPso functionHandleWithFunction:function];
    }
    if (stage == MTLRenderStageMesh && _meshPso) {
        return [_meshPso functionHandleWithFunction:function];
    }
    return nil;
}

@end

// ============================================================================
// NMV2MeshEncoderState
// ============================================================================

struct NMV2MeshStageBindings {
    id<MTLBuffer> buffers[kNmV2MeshMaxBuffers] = {};
    NSUInteger offsets[kNmV2MeshMaxBuffers] = {};
    uint32_t bufMask = 0u;

    id<MTLTexture> textures[kNmV2MeshMaxTextures] = {};
    uint64_t texMaskLo = 0ULL;
    uint64_t texMaskHi = 0ULL;

    id<MTLSamplerState> samplers[kNmV2MeshMaxSamplers] = {};
    float lodMin[kNmV2MeshMaxSamplers] = {};
    float lodMax[kNmV2MeshMaxSamplers] = {};
    uint16_t samplerMask = 0u;
    uint16_t samplerLodMask = 0u;

    NSUInteger tgMemLen[kNmV2MeshMaxTgMemSlots] = {};
    uint32_t tgMemMask = 0u;
};

@implementation NMV2MeshEncoderState {
@public
    NMV2MeshStageBindings _obj;
    NMV2MeshStageBindings _mesh;
}
@end

NMV2MeshEncoderState *nmv2_mesh_encoder_state_create(void) {
    return [[NMV2MeshEncoderState alloc] init];
}

void nmv2_mesh_enc_set_buffer(NMV2MeshEncoderState *state,
                              BOOL isMeshStage,
                              id<MTLBuffer> buffer,
                              NSUInteger offset,
                              NSUInteger index) {
    if (!state || index >= kNmV2MeshMaxBuffers) return;
    NMV2MeshStageBindings &b = isMeshStage ? state->_mesh : state->_obj;
    b.buffers[index] = buffer;
    b.offsets[index] = offset;
    if (buffer) b.bufMask |= (1u << index);
    else b.bufMask &= ~(1u << index);
}

void nmv2_mesh_enc_set_buffer_offset(NMV2MeshEncoderState *state,
                                     BOOL isMeshStage,
                                     NSUInteger offset,
                                     NSUInteger index) {
    if (!state || index >= kNmV2MeshMaxBuffers) return;
    NMV2MeshStageBindings &b = isMeshStage ? state->_mesh : state->_obj;
    b.offsets[index] = offset;
}

void nmv2_mesh_enc_set_bytes(NMV2MeshEncoderState *state,
                             id<MTLDevice> device,
                             BOOL isMeshStage,
                             const void *bytes,
                             NSUInteger length,
                             NSUInteger index) {
    if (!state || !device || !bytes || length == 0u || index >= kNmV2MeshMaxBuffers) return;
    id<MTLBuffer> tmp = [device newBufferWithBytes:bytes
                                            length:length
                                           options:MTLResourceStorageModeShared];
    nmv2_mesh_enc_set_buffer(state, isMeshStage, tmp, 0u, index);
}

void nmv2_mesh_enc_set_texture(NMV2MeshEncoderState *state,
                               BOOL isMeshStage,
                               id<MTLTexture> texture,
                               NSUInteger index) {
    if (!state || index >= kNmV2MeshMaxTextures) return;
    NMV2MeshStageBindings &b = isMeshStage ? state->_mesh : state->_obj;
    b.textures[index] = texture;
    if (index < 64u) {
        if (texture) b.texMaskLo |= (1ULL << index);
        else b.texMaskLo &= ~(1ULL << index);
    } else {
        const uint32_t hi = (uint32_t)(index - 64u);
        if (texture) b.texMaskHi |= (1ULL << hi);
        else b.texMaskHi &= ~(1ULL << hi);
    }
}

void nmv2_mesh_enc_set_sampler(NMV2MeshEncoderState *state,
                               BOOL isMeshStage,
                               id<MTLSamplerState> sampler,
                               BOOL hasLodClamp,
                               float lodMinClamp,
                               float lodMaxClamp,
                               NSUInteger index) {
    if (!state || index >= kNmV2MeshMaxSamplers) return;
    NMV2MeshStageBindings &b = isMeshStage ? state->_mesh : state->_obj;
    b.samplers[index] = sampler;
    b.lodMin[index] = lodMinClamp;
    b.lodMax[index] = lodMaxClamp;
    if (sampler) {
        b.samplerMask |= (uint16_t)(1u << index);
        if (hasLodClamp) b.samplerLodMask |= (uint16_t)(1u << index);
        else b.samplerLodMask &= (uint16_t)~(1u << index);
    } else {
        b.samplerMask &= (uint16_t)~(1u << index);
        b.samplerLodMask &= (uint16_t)~(1u << index);
    }
}

void nmv2_mesh_enc_set_object_tg_mem(NMV2MeshEncoderState *state,
                                     NSUInteger length,
                                     NSUInteger index) {
    if (!state || index >= kNmV2MeshMaxTgMemSlots) return;
    state->_obj.tgMemLen[index] = length;
    if (length > 0u) state->_obj.tgMemMask |= (1u << index);
    else state->_obj.tgMemMask &= ~(1u << index);
}

static void nmv2_mesh_apply_stage_bindings(id<MTLComputeCommandEncoder> ce,
                                           const NMV2MeshStageBindings &b) {
    uint32_t bm = b.bufMask;
    while (bm) {
        const uint32_t i = (uint32_t)__builtin_ctz(bm);
        bm &= bm - 1u;
        if (b.buffers[i]) {
            [ce setBuffer:b.buffers[i] offset:b.offsets[i] atIndex:i];
        }
    }
    uint64_t tlo = b.texMaskLo;
    while (tlo) {
        const uint32_t i = (uint32_t)__builtin_ctzll(tlo);
        tlo &= tlo - 1ULL;
        if (b.textures[i]) {
            [ce setTexture:b.textures[i] atIndex:i];
        }
    }
    uint64_t thi = b.texMaskHi;
    while (thi) {
        const uint32_t i = (uint32_t)__builtin_ctzll(thi);
        thi &= thi - 1ULL;
        const uint32_t idx = 64u + i;
        if (b.textures[idx]) {
            [ce setTexture:b.textures[idx] atIndex:idx];
        }
    }
    uint16_t sm = b.samplerMask;
    while (sm) {
        const uint32_t i = (uint32_t)__builtin_ctz((uint32_t)sm);
        sm &= (uint16_t)(sm - 1u);
        if (b.samplers[i]) {
            if ((b.samplerLodMask & (1u << i)) != 0u) {
                [ce setSamplerState:b.samplers[i]
                        lodMinClamp:b.lodMin[i]
                        lodMaxClamp:b.lodMax[i]
                            atIndex:i];
            } else {
                [ce setSamplerState:b.samplers[i] atIndex:i];
            }
        }
    }
    uint32_t tm = b.tgMemMask;
    while (tm) {
        const uint32_t i = (uint32_t)__builtin_ctz(tm);
        tm &= tm - 1u;
        if (b.tgMemLen[i] > 0u) {
            [ce setThreadgroupMemoryLength:b.tgMemLen[i] atIndex:i];
        }
    }
}

// ============================================================================
// Pipeline Creation (MTLMeshRenderPipelineDescriptor -> NMV2RenderPipelineState)
// ============================================================================

id<MTLRenderPipelineState> nmv2_mesh_new_render_pipeline_state(
    id<MTLDevice> device,
    MTLMeshRenderPipelineDescriptor *descriptor,
    MTLPipelineOption options,
    MTLAutoreleasedRenderPipelineReflection *reflection,
    NSError **error) {
    id<MTLFunction> meshFn = descriptor.meshFunction;
    if (!meshFn) {
        if (error) *error = nmv2_mesh_make_error(@"MTLMeshRenderPipelineDescriptor.meshFunction is required");
        return nil;
    }
    id<MTLFunction> objFn = descriptor.objectFunction;
    id<MTLFunction> fragFn = descriptor.fragmentFunction;
    const BOOL failOnMiss = ((options & MTLPipelineOptionFailOnBinaryArchiveMiss) != 0);
    if (!nm_v2_mesh_lookup_binary_archive(device, descriptor, failOnMiss, &objFn, &meshFn, &fragFn, error)) {
        return nil;
    }
    const BOOL hasObject = (objFn != nil);

    NmAirMeshMetadata meshMeta{};
    if (!nm_v2_mesh_inspect_function_metadata(meshFn, &meshMeta) ||
        meshMeta.stage != NM_AIR_STAGE_MESH ||
        meshMeta.max_vertices == 0u || meshMeta.max_primitives == 0u) {
        if (error) *error = nmv2_mesh_make_error(@"failed to inspect [[mesh]] AIR metadata");
        return nil;
    }

    NmAirMeshMetadata objMeta{};
    if (hasObject) {
        if (!nm_v2_mesh_inspect_function_metadata(objFn, &objMeta) ||
            objMeta.stage != NM_AIR_STAGE_OBJECT) {
            if (error) *error = nmv2_mesh_make_error(@"failed to inspect [[object]] AIR metadata");
            return nil;
        }
    }

    MTLLinkedFunctions *objLinked = nil;
    MTLLinkedFunctions *meshLinked = nil;
    MTLLinkedFunctions *fragLinked = nil;
    if ([descriptor respondsToSelector:@selector(objectLinkedFunctions)]) {
        objLinked = [descriptor valueForKey:@"objectLinkedFunctions"];
    }
    if ([descriptor respondsToSelector:@selector(meshLinkedFunctions)]) {
        meshLinked = [descriptor valueForKey:@"meshLinkedFunctions"];
    }
    if ([descriptor respondsToSelector:@selector(fragmentLinkedFunctions)]) {
        fragLinked = [descriptor valueForKey:@"fragmentLinkedFunctions"];
    }

    id<MTLComputePipelineState> objPso = nil;
    if (hasObject) {
        objPso = nm_v2_mesh_compile_compute_stage(
            device, objFn, objLinked, NO,
            descriptor.label ? [descriptor.label stringByAppendingString:@".object"] : @"mesh.object",
            error);
        if (!objPso) return nil;
    }

    id<MTLComputePipelineState> meshPso = nm_v2_mesh_compile_compute_stage(
        device, meshFn, meshLinked, hasObject,
        descriptor.label ? [descriptor.label stringByAppendingString:@".mesh"] : @"mesh.mesh",
        error);
    if (!meshPso) return nil;

    id<MTLFunction> synthVs = nm_v2_mesh_make_passthrough_vs(device, objFn, meshFn, &meshMeta, error);
    if (!synthVs) return nil;

    // Build a standard MTLRenderPipelineDescriptor driven by synthVs + resolved fragmentFunction!
    MTLRenderPipelineDescriptor *rpd = [[MTLRenderPipelineDescriptor alloc] init];
    if (descriptor.label) rpd.label = descriptor.label;
    rpd.vertexFunction = synthVs;
    if (fragFn) rpd.fragmentFunction = fragFn;
    rpd.rasterSampleCount = descriptor.rasterSampleCount ? descriptor.rasterSampleCount : 1u;
    rpd.alphaToCoverageEnabled = descriptor.isAlphaToCoverageEnabled;
    rpd.alphaToOneEnabled = descriptor.isAlphaToOneEnabled;
    rpd.rasterizationEnabled = descriptor.isRasterizationEnabled;
    rpd.depthAttachmentPixelFormat = descriptor.depthAttachmentPixelFormat;
    rpd.stencilAttachmentPixelFormat = descriptor.stencilAttachmentPixelFormat;
    if (descriptor.maxVertexAmplificationCount > 0u) {
        rpd.maxVertexAmplificationCount = descriptor.maxVertexAmplificationCount;
    }
    if (fragLinked) {
        rpd.fragmentLinkedFunctions = fragLinked;
    }
    for (NSUInteger i = 0u; i < 8u; ++i) {
        MTLRenderPipelineColorAttachmentDescriptor *src = descriptor.colorAttachments[i];
        if (!src || src.pixelFormat == MTLPixelFormatInvalid) continue;
        MTLRenderPipelineColorAttachmentDescriptor *dst = rpd.colorAttachments[i];
        dst.pixelFormat = src.pixelFormat;
        dst.writeMask = src.writeMask;
        dst.blendingEnabled = src.isBlendingEnabled;
        dst.rgbBlendOperation = src.rgbBlendOperation;
        dst.alphaBlendOperation = src.alphaBlendOperation;
        dst.sourceRGBBlendFactor = src.sourceRGBBlendFactor;
        dst.destinationRGBBlendFactor = src.destinationRGBBlendFactor;
        dst.sourceAlphaBlendFactor = src.sourceAlphaBlendFactor;
        dst.destinationAlphaBlendFactor = src.destinationAlphaBlendFactor;
    }

    const MTLPipelineOption rpdOpts = (options & ~MTLPipelineOptionFailOnBinaryArchiveMiss);
    id<MTLRenderPipelineState> renderPso = nil;
    if (reflection) {
        renderPso = [device newRenderPipelineStateWithDescriptor:rpd
                                                         options:rpdOpts
                                                      reflection:reflection
                                                           error:error];
    } else {
        renderPso = [device newRenderPipelineStateWithDescriptor:rpd error:error];
    }
    if (!renderPso) return nil;

    NMV2MeshPipelineState *ms = [[NMV2MeshPipelineState alloc] init];
    ms->_objectPso = objPso;
    ms->_meshPso = meshPso;
    ms->_meshMeta = meshMeta;
    const uint32_t rawPayload = std::max<uint32_t>(
        (uint32_t)descriptor.payloadMemoryLength,
        std::max<uint32_t>(objMeta.payload_size, meshMeta.payload_size));
    ms->_payloadStride = std::max<uint32_t>(16u, nmv2_mesh_align16(rawPayload));
    ms->_maxTotalThreadsPerObjectThreadgroup =
        descriptor.maxTotalThreadsPerObjectThreadgroup
            ? descriptor.maxTotalThreadsPerObjectThreadgroup
            : (objPso ? objPso.maxTotalThreadsPerThreadgroup : 1024u);
    ms->_maxTotalThreadsPerMeshThreadgroup =
        descriptor.maxTotalThreadsPerMeshThreadgroup
            ? descriptor.maxTotalThreadsPerMeshThreadgroup
            : (meshPso ? meshPso.maxTotalThreadsPerThreadgroup : 1024u);
    ms->_maxTotalThreadgroupsPerMeshGrid =
        descriptor.maxTotalThreadgroupsPerMeshGrid
            ? descriptor.maxTotalThreadgroupsPerMeshGrid
            : 1024u;

    nm_v2_render_pso_set_mesh_state(renderPso, ms);
    return renderPso;
}

// ============================================================================
// Mesh Draw Dispatch (Pre-Pass Hoisted Compute -> Indirect Hardware Draw)
// ============================================================================

static void nmv2_mesh_execute_draw_common(id<MTLRenderCommandEncoder> enc,
                                          NMV2MeshEncoderState *state,
                                          BOOL isIndirect,
                                          MTLSize gridTgs,
                                          id<MTLBuffer> indirectBuf,
                                          NSUInteger indirectOff,
                                          MTLSize objTpg,
                                          MTLSize meshTpg,
                                          MTLSize totalThreadsHint) {
    if (!enc) return;
    id<MTLCommandBuffer> cb = nm_v2_render_enc_get_cb(enc);
    id<MTLRenderPipelineState> pso = nm_v2_render_enc_get_pso(enc);
    NMV2MeshPipelineState *ms = nm_v2_render_pso_get_mesh_state(pso);
    if (!cb || !ms || !ms->_meshPso) return;
    id<MTLDevice> dev = cb.device;
    if (!dev) return;

    const BOOL hasObject = (ms->_objectPso != nil);
    if (!isIndirect && (gridTgs.width == 0u || gridTgs.height == 0u || gridTgs.depth == 0u)) {
        return;
    }
    if (isIndirect && !indirectBuf) return;

    const NmAirMeshMetadata &mm = ms->_meshMeta;
    const uint32_t vpp = (mm.topology == 1u) ? 1u : (mm.topology == 2u ? 2u : 3u);
    const uint32_t scratchStride = std::max<uint32_t>(64u, mm.scratch_tg_stride);
    const uint32_t outVStride = std::max<uint32_t>(32u, mm.out_vertex_stride);
    const uint32_t payloadStride = std::max<uint32_t>(16u, ms->_payloadStride);

    const uint32_t maxScratchTgsByMem = (uint32_t)std::max<uint64_t>(1ULL, kNmV2MeshMaxTransientBytes / scratchStride);
    const uint32_t maxPayloadTgsByMem = (uint32_t)std::max<uint64_t>(1ULL, (16ULL * 1024ULL * 1024ULL) / payloadStride);
    const uint32_t maxOutVertsByMem = (uint32_t)std::max<uint64_t>(16ULL, (kNmV2MeshMaxTransientBytes - 16ULL) / outVStride);

    uint32_t maxObjTgs = 0u;
    uint32_t maxMeshTgs = 1u;
    if (hasObject) {
        if (isIndirect) {
            maxObjTgs = std::min<uint32_t>(1024u, maxPayloadTgsByMem);
            maxMeshTgs = std::min<uint32_t>(4096u, std::min<uint32_t>(kNmV2MeshMaxWorkItems, maxScratchTgsByMem));
        } else {
            const uint64_t rawObj = (uint64_t)gridTgs.width * (uint64_t)gridTgs.height * (uint64_t)gridTgs.depth;
            maxObjTgs = (uint32_t)std::min<uint64_t>(rawObj, maxPayloadTgsByMem);
            const uint64_t estPerObj = std::min<uint64_t>(
                std::max<uint64_t>(16ULL, (uint64_t)ms->_maxTotalThreadgroupsPerMeshGrid), 256ULL);
            const uint64_t rawMesh = std::max<uint64_t>(64ULL, rawObj * estPerObj);
            maxMeshTgs = (uint32_t)std::min<uint64_t>(
                rawMesh, std::min<uint64_t>(kNmV2MeshMaxWorkItems, maxScratchTgsByMem));
        }
    } else {
        if (isIndirect) {
            maxMeshTgs = std::min<uint32_t>(4096u, std::min<uint32_t>(kNmV2MeshMaxWorkItems, maxScratchTgsByMem));
        } else {
            const uint64_t rawMesh = (uint64_t)gridTgs.width * (uint64_t)gridTgs.height * (uint64_t)gridTgs.depth;
            maxMeshTgs = (uint32_t)std::min<uint64_t>(
                rawMesh, std::min<uint64_t>(kNmV2MeshMaxWorkItems, maxScratchTgsByMem));
        }
    }
    if (maxMeshTgs == 0u) return;

    const uint64_t wantOutVerts = (uint64_t)maxMeshTgs * (uint64_t)std::max<uint32_t>(1u, mm.max_primitives) * (uint64_t)vpp;
    const uint32_t maxOutVerts = (uint32_t)std::min<uint64_t>(wantOutVerts, maxOutVertsByMem);

    // Allocate transient UMA Shared buffers (zero-copy + IO-coherent on SM8750P; instant header init).
    id<MTLBuffer> payloadBuf = nil;
    id<MTLBuffer> objToMeshBuf = nil;
    if (hasObject) {
        const uint64_t pBytes = std::max<uint64_t>(64ULL, (uint64_t)maxObjTgs * (uint64_t)payloadStride);
        payloadBuf = [dev newBufferWithLength:(NSUInteger)pBytes options:MTLResourceStorageModeShared];
        const uint64_t otmBytes = 16ULL + (uint64_t)maxMeshTgs * 32ULL;
        objToMeshBuf = [dev newBufferWithLength:(NSUInteger)otmBytes options:MTLResourceStorageModeShared];
        if (!payloadBuf || !objToMeshBuf) return;
        // Initialize MTLDispatchThreadgroupsIndirectArguments header: {0, 1, 1, 0}.
        uint32_t hdr[4] = { 0u, 1u, 1u, 0u };
        memcpy(objToMeshBuf.contents, hdr, sizeof(hdr));
    }

    const uint64_t scratchBytes = std::max<uint64_t>(64ULL, (uint64_t)maxMeshTgs * (uint64_t)scratchStride);
    const uint64_t outVertsBytes = 16ULL + (uint64_t)maxOutVerts * (uint64_t)outVStride;
    id<MTLBuffer> scratchBuf = [dev newBufferWithLength:(NSUInteger)scratchBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> outVertsBuf = [dev newBufferWithLength:(NSUInteger)outVertsBytes options:MTLResourceStorageModeShared];
    if (!scratchBuf || !outVertsBuf) return;
    // Initialize MTLDrawPrimitivesIndirectArguments header: {vertexCount=0, instanceCount=1, vertexStart=0, baseInstance=0}.
    uint32_t drawHdr[4] = { 0u, 1u, 0u, 0u };
    memcpy(outVertsBuf.contents, drawHdr, sizeof(drawHdr));

    NmAirMeshStageMetaUbo ubo{};
    ubo.payload_va = payloadBuf ? payloadBuf.gpuAddress : 0ULL;
    ubo.obj_to_mesh_va = objToMeshBuf ? objToMeshBuf.gpuAddress : 0ULL;
    ubo.scratch_va = scratchBuf.gpuAddress;
    ubo.out_verts_va = outVertsBuf.gpuAddress;
    ubo.payload_stride = payloadStride;
    ubo.scratch_stride = scratchStride;
    ubo.max_mesh_tgs = maxMeshTgs;
    ubo.max_out_vertices = maxOutVerts;
    ubo.out_vertex_stride = outVStride;
    ubo.max_verts_per_tg = mm.max_vertices;
    ubo.max_prims_per_tg = mm.max_primitives;
    ubo.verts_per_prim = vpp;
    ubo.has_object_stage = hasObject ? 1u : 0u;
    ubo.scratch_v_off = mm.scratch_v_off;
    ubo.scratch_p_off = mm.scratch_p_off;
    ubo.scratch_i_off = mm.scratch_i_off;
    ubo.scratch_v_stride = mm.scratch_v_stride;
    ubo.scratch_p_stride = mm.scratch_p_stride;
    ubo.total_threads_x = (uint32_t)totalThreadsHint.width;
    ubo.total_threads_y = (uint32_t)totalThreadsHint.height;
    ubo.total_threads_z = (uint32_t)totalThreadsHint.depth;
    ubo.max_obj_tgs = std::max<uint32_t>(1u, maxObjTgs);

    // Sanitize threadgroup dimensions (must be >= 1 in each axis).
    MTLSize effObjTpg = MTLSizeMake(
        objTpg.width ? objTpg.width : 1u,
        objTpg.height ? objTpg.height : 1u,
        objTpg.depth ? objTpg.depth : 1u);
    MTLSize effMeshTpg = MTLSizeMake(
        meshTpg.width ? meshTpg.width : 1u,
        meshTpg.height ? meshTpg.height : 1u,
        meshTpg.depth ? meshTpg.depth : 1u);

    // 1. Hoist Object + Mesh compute dispatches immediately BEFORE the active BeginPass!
    if (!nmv2_icb_cb_begin_pre_pass_hoist(cb)) return;

    if (hasObject) {
        id<MTLComputeCommandEncoder> oce = [cb computeCommandEncoder];
        if (oce) {
            [oce setComputePipelineState:ms->_objectPso];
            if (state) nmv2_mesh_apply_stage_bindings(oce, state->_obj);
            [oce setBytes:&ubo length:sizeof(ubo) atIndex:NM_AIR_MESH_META_BUFFER_INDEX];
            [oce useResource:payloadBuf usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [oce useResource:objToMeshBuf usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            if (isIndirect) {
                [oce dispatchThreadgroupsWithIndirectBuffer:indirectBuf
                                       indirectBufferOffset:indirectOff
                                      threadsPerThreadgroup:effObjTpg];
            } else if (totalThreadsHint.width > 0u && totalThreadsHint.height > 0u && totalThreadsHint.depth > 0u) {
                [oce dispatchThreads:totalThreadsHint threadsPerThreadgroup:effObjTpg];
            } else {
                [oce dispatchThreadgroups:gridTgs threadsPerThreadgroup:effObjTpg];
            }
            [oce endEncoding];
            // Full UCHE CACHE_CLEAN + WFI (INDIRECT_READ|EXPLICIT_UNTRACKED) so CP_EXEC_CS_INDIRECT
            // reads fresh objToMeshBuf from DDR and Mesh stage reads fresh payloadBuf.
            nm_v2_cb_emit_indirect_read_barrier(cb);
        }
    }

    {
        id<MTLComputeCommandEncoder> mce = [cb computeCommandEncoder];
        if (mce) {
            [mce setComputePipelineState:ms->_meshPso];
            if (state) nmv2_mesh_apply_stage_bindings(mce, state->_mesh);
            [mce setBytes:&ubo length:sizeof(ubo) atIndex:NM_AIR_MESH_META_BUFFER_INDEX];
            if (hasObject) {
                [mce useResource:payloadBuf usage:MTLResourceUsageRead];
                [mce useResource:objToMeshBuf usage:MTLResourceUsageRead];
            }
            [mce useResource:scratchBuf usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [mce useResource:outVertsBuf usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            if (hasObject) {
                [mce dispatchThreadgroupsWithIndirectBuffer:objToMeshBuf
                                       indirectBufferOffset:0u
                                      threadsPerThreadgroup:effMeshTpg];
            } else if (isIndirect) {
                [mce dispatchThreadgroupsWithIndirectBuffer:indirectBuf
                                       indirectBufferOffset:indirectOff
                                      threadsPerThreadgroup:effMeshTpg];
            } else if (totalThreadsHint.width > 0u && totalThreadsHint.height > 0u && totalThreadsHint.depth > 0u) {
                [mce dispatchThreads:totalThreadsHint threadsPerThreadgroup:effMeshTpg];
            } else {
                [mce dispatchThreadgroups:gridTgs threadsPerThreadgroup:effMeshTpg];
            }
            [mce endEncoding];
            // Full UCHE CACHE_CLEAN + WFI (INDIRECT_READ|EXPLICIT_UNTRACKED) so CP_DRAW_INDIRECT
            // and passthrough VS read fresh outVertsBuf from DDR before BeginPass.
            nm_v2_cb_emit_indirect_read_barrier(cb);
        }
    }

    if (!nmv2_icb_cb_end_pre_pass_hoist(cb)) return;

    // 2. Pin transient buffers on CB and issue hardware CP_DRAW_INDIRECT inside the active render pass!
    if (payloadBuf) nmv2_icb_cb_retain_object(cb, payloadBuf);
    if (objToMeshBuf) nmv2_icb_cb_retain_object(cb, objToMeshBuf);
    nmv2_icb_cb_retain_object(cb, scratchBuf);
    nmv2_icb_cb_retain_object(cb, outVertsBuf);

    const MTLPrimitiveType primType =
        (mm.topology == 1u) ? MTLPrimitiveTypePoint
                            : ((mm.topology == 2u) ? MTLPrimitiveTypeLine : MTLPrimitiveTypeTriangle);
    nm_v2_render_enc_draw_mesh_indirect(enc, primType, outVertsBuf);
}

void nmv2_mesh_enc_draw_threadgroups(id<MTLRenderCommandEncoder> enc,
                                     NMV2MeshEncoderState *state,
                                     MTLSize threadgroupsPerGrid,
                                     MTLSize threadsPerObjectThreadgroup,
                                     MTLSize threadsPerMeshThreadgroup) {
    nmv2_mesh_execute_draw_common(enc, state, NO, threadgroupsPerGrid, nil, 0u,
                                  threadsPerObjectThreadgroup, threadsPerMeshThreadgroup,
                                  MTLSizeMake(0, 0, 0));
}

void nmv2_mesh_enc_draw_threads(id<MTLRenderCommandEncoder> enc,
                                NMV2MeshEncoderState *state,
                                MTLSize threadsPerGrid,
                                MTLSize threadsPerObjectThreadgroup,
                                MTLSize threadsPerMeshThreadgroup) {
    if (!enc) return;
    NMV2MeshPipelineState *ms = nm_v2_render_pso_get_mesh_state(nm_v2_render_enc_get_pso(enc));
    if (!ms) return;
    if (ms.hasObjectStage) {
        // Metal 3 spec: object stage supports non-uniform threadsPerGrid.
        const MTLSize tpg = threadsPerObjectThreadgroup;
        const MTLSize tgGrid = MTLSizeMake(
            nmv2_mesh_ceil_div(threadsPerGrid.width, tpg.width ? tpg.width : 1u),
            nmv2_mesh_ceil_div(threadsPerGrid.height, tpg.height ? tpg.height : 1u),
            nmv2_mesh_ceil_div(threadsPerGrid.depth, tpg.depth ? tpg.depth : 1u));
        nmv2_mesh_execute_draw_common(enc, state, NO, tgGrid, nil, 0u,
                                      threadsPerObjectThreadgroup, threadsPerMeshThreadgroup,
                                      threadsPerGrid);
    } else {
        // Metal 3 spec: without an object stage, threadsPerGrid is rounded DOWN to a multiple of
        // threadsPerMeshThreadgroup in each dimension.
        const NSUInteger tw = threadsPerMeshThreadgroup.width ? threadsPerMeshThreadgroup.width : 1u;
        const NSUInteger th = threadsPerMeshThreadgroup.height ? threadsPerMeshThreadgroup.height : 1u;
        const NSUInteger td = threadsPerMeshThreadgroup.depth ? threadsPerMeshThreadgroup.depth : 1u;
        const MTLSize tgGrid = MTLSizeMake(
            threadsPerGrid.width / tw,
            threadsPerGrid.height / th,
            threadsPerGrid.depth / td);
        if (tgGrid.width == 0u || tgGrid.height == 0u || tgGrid.depth == 0u) return;
        nmv2_mesh_execute_draw_common(enc, state, NO, tgGrid, nil, 0u,
                                      threadsPerObjectThreadgroup, threadsPerMeshThreadgroup,
                                      MTLSizeMake(0, 0, 0));
    }
}

void nmv2_mesh_enc_draw_indirect(id<MTLRenderCommandEncoder> enc,
                                 NMV2MeshEncoderState *state,
                                 id<MTLBuffer> indirectBuffer,
                                 NSUInteger indirectBufferOffset,
                                 MTLSize threadsPerObjectThreadgroup,
                                 MTLSize threadsPerMeshThreadgroup) {
    nmv2_mesh_execute_draw_common(enc, state, YES, MTLSizeMake(0, 0, 0),
                                  indirectBuffer, indirectBufferOffset,
                                  threadsPerObjectThreadgroup, threadsPerMeshThreadgroup,
                                  MTLSizeMake(0, 0, 0));
}
