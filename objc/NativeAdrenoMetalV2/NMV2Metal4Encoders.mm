// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "NMV2Metal4Encoders.h"
#import "NMV2Metal4ArgumentTable.h"
#import "NMV2Metal4CommandBuffer.h"
#import "NMV2Metal4Bridge.h"

#include <mutex>
#include <vector>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

namespace {

static NSError *nmv2_m4_enc_error(NSString *msg) {
    return [NSError errorWithDomain:@"org.unixnu.nativemetal.metal4"
                               code:3
                           userInfo:@{NSLocalizedDescriptionKey: msg ?: @"Metal 4 encoder error"}];
}

} // namespace

// Replay context for a unified MTL4ComputeCommandEncoder pass that seamlessly switches
// between underlying NMV2 compute, blit, and acceleration-structure encoders in exact
// recorded command order.
@interface NMV2M4UnifiedReplayState : NSObject {
@public
    id<MTLDevice> _device;
    id<MTLCommandBuffer> _cb;
    id<MTLComputeCommandEncoder> _computeEnc;
    id<MTLBlitCommandEncoder> _blitEnc;
    id<MTLAccelerationStructureCommandEncoder> _accelEnc;
    id<MTLComputePipelineState> _currentPso;
    NSUInteger _tgMemLengths[31];
    BOOL _tgMemSet[31];
    NSUInteger _imgBlockW;
    NSUInteger _imgBlockH;
    BOOL _imgBlockSet;
    NSString *_label;
}
- (void)closeAll;
- (id<MTLComputeCommandEncoder>)ensureCompute;
- (id<MTLBlitCommandEncoder>)ensureBlit;
- (id<MTLAccelerationStructureCommandEncoder>)ensureAccel;
@end

@implementation NMV2M4UnifiedReplayState
- (void)closeAll {
    if (_computeEnc) { [_computeEnc endEncoding]; _computeEnc = nil; }
    if (_blitEnc)    { [_blitEnc endEncoding];    _blitEnc = nil; }
    if (_accelEnc)   { [_accelEnc endEncoding];   _accelEnc = nil; }
}
- (id<MTLComputeCommandEncoder>)ensureCompute {
    if (!_computeEnc) {
        if (_blitEnc)  { [_blitEnc endEncoding];  _blitEnc = nil; }
        if (_accelEnc) { [_accelEnc endEncoding]; _accelEnc = nil; }
        _computeEnc = [_cb computeCommandEncoder];
        if (_computeEnc && _label) _computeEnc.label = _label;
        if (_computeEnc && _currentPso) {
            [_computeEnc setComputePipelineState:_currentPso];
        }
        if (_computeEnc) {
            for (NSUInteger i = 0; i < 31u; ++i) {
                if (_tgMemSet[i]) {
                    [_computeEnc setThreadgroupMemoryLength:_tgMemLengths[i] atIndex:i];
                }
            }
            if (_imgBlockSet) {
                [_computeEnc setImageblockWidth:_imgBlockW height:_imgBlockH];
            }
        }
    }
    return _computeEnc;
}
- (id<MTLBlitCommandEncoder>)ensureBlit {
    if (!_blitEnc) {
        if (_computeEnc) { [_computeEnc endEncoding]; _computeEnc = nil; }
        if (_accelEnc)   { [_accelEnc endEncoding];   _accelEnc = nil; }
        _blitEnc = [_cb blitCommandEncoder];
        if (_blitEnc && _label) _blitEnc.label = _label;
    }
    return _blitEnc;
}
- (id<MTLAccelerationStructureCommandEncoder>)ensureAccel {
    if (!_accelEnc) {
        if (_computeEnc) { [_computeEnc endEncoding]; _computeEnc = nil; }
        if (_blitEnc)    { [_blitEnc endEncoding];    _blitEnc = nil; }
        _accelEnc = [_cb accelerationStructureCommandEncoder];
        if (_accelEnc && _label) _accelEnc.label = _label;
    }
    return _accelEnc;
}
@end

static MTLRenderPassDescriptor *nmv2_m4_translate_render_pass(
    MTL4RenderPassDescriptor *rpd4,
    MTL4RenderEncoderOptions options) {
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    if (!rpd4) return rp;
    const BOOL isSuspending = (options & MTL4RenderEncoderOptionSuspending) != 0;
    const BOOL isResuming   = (options & MTL4RenderEncoderOptionResuming) != 0;

    for (NSUInteger i = 0; i < 8u; ++i) {
        MTLRenderPassColorAttachmentDescriptor *src = rpd4.colorAttachments[i];
        if (!src || !src.texture) continue;
        MTLRenderPassColorAttachmentDescriptor *dst = rp.colorAttachments[i];
        dst.texture = src.texture;
        dst.level = src.level;
        dst.slice = src.slice;
        dst.depthPlane = src.depthPlane;
        dst.resolveTexture = src.resolveTexture;
        dst.resolveLevel = src.resolveLevel;
        dst.resolveSlice = src.resolveSlice;
        dst.resolveDepthPlane = src.resolveDepthPlane;
        dst.clearColor = src.clearColor;
        dst.loadAction = isResuming ? MTLLoadActionLoad : src.loadAction;
        dst.storeAction = isSuspending ? MTLStoreActionStore : src.storeAction;
        dst.storeActionOptions = src.storeActionOptions;
    }
    if (rpd4.depthAttachment && rpd4.depthAttachment.texture) {
        MTLRenderPassDepthAttachmentDescriptor *src = rpd4.depthAttachment;
        MTLRenderPassDepthAttachmentDescriptor *dst = rp.depthAttachment;
        dst.texture = src.texture;
        dst.level = src.level;
        dst.slice = src.slice;
        dst.depthPlane = src.depthPlane;
        dst.resolveTexture = src.resolveTexture;
        dst.resolveLevel = src.resolveLevel;
        dst.resolveSlice = src.resolveSlice;
        dst.resolveDepthPlane = src.resolveDepthPlane;
        dst.clearDepth = src.clearDepth;
        dst.depthResolveFilter = src.depthResolveFilter;
        dst.loadAction = isResuming ? MTLLoadActionLoad : src.loadAction;
        dst.storeAction = isSuspending ? MTLStoreActionStore : src.storeAction;
        dst.storeActionOptions = src.storeActionOptions;
    }
    if (rpd4.stencilAttachment && rpd4.stencilAttachment.texture) {
        MTLRenderPassStencilAttachmentDescriptor *src = rpd4.stencilAttachment;
        MTLRenderPassStencilAttachmentDescriptor *dst = rp.stencilAttachment;
        dst.texture = src.texture;
        dst.level = src.level;
        dst.slice = src.slice;
        dst.depthPlane = src.depthPlane;
        dst.resolveTexture = src.resolveTexture;
        dst.resolveLevel = src.resolveLevel;
        dst.resolveSlice = src.resolveSlice;
        dst.resolveDepthPlane = src.resolveDepthPlane;
        dst.clearStencil = src.clearStencil;
        dst.stencilResolveFilter = src.stencilResolveFilter;
        dst.loadAction = isResuming ? MTLLoadActionLoad : src.loadAction;
        dst.storeAction = isSuspending ? MTLStoreActionStore : src.storeAction;
        dst.storeActionOptions = src.storeActionOptions;
    }
    rp.renderTargetArrayLength = rpd4.renderTargetArrayLength;
    rp.imageblockSampleLength = rpd4.imageblockSampleLength;
    rp.threadgroupMemoryLength = rpd4.threadgroupMemoryLength;
    rp.tileWidth = rpd4.tileWidth;
    rp.tileHeight = rpd4.tileHeight;
    rp.defaultRasterSampleCount = rpd4.defaultRasterSampleCount;
    rp.renderTargetWidth = rpd4.renderTargetWidth;
    rp.renderTargetHeight = rpd4.renderTargetHeight;
    rp.rasterizationRateMap = rpd4.rasterizationRateMap;
    rp.visibilityResultBuffer = rpd4.visibilityResultBuffer;

    const NSUInteger posCount = [rpd4 getSamplePositions:nullptr count:0];
    if (posCount > 0u && posCount <= 16u) {
        MTLSamplePosition pos[16];
        [rpd4 getSamplePositions:pos count:posCount];
        [rp setSamplePositions:pos count:posCount];
    }
    return rp;
}

// ============================================================================
// MTL4AccelerationStructureDescriptor -> MTLAccelerationStructureDescriptor
// ============================================================================

MTLAccelerationStructureDescriptor * _Nullable nmv2_m4_translate_accel_descriptor(
    id<MTLDevice> device,
    MTL4AccelerationStructureDescriptor * _Nullable desc4) {
    if (!device || !desc4) return nil;

    if ([desc4 isKindOfClass:[MTL4PrimitiveAccelerationStructureDescriptor class]]) {
        MTL4PrimitiveAccelerationStructureDescriptor *p4 =
            (MTL4PrimitiveAccelerationStructureDescriptor *)desc4;
        MTLPrimitiveAccelerationStructureDescriptor *out =
            [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        out.usage = p4.usage;
        NSMutableArray<MTLAccelerationStructureGeometryDescriptor *> *geoms =
            [[NSMutableArray alloc] initWithCapacity:p4.geometryDescriptors.count];
        for (MTL4AccelerationStructureGeometryDescriptor *g4 in p4.geometryDescriptors) {
            if ([g4 isKindOfClass:[MTL4AccelerationStructureTriangleGeometryDescriptor class]]) {
                MTL4AccelerationStructureTriangleGeometryDescriptor *t4 =
                    (MTL4AccelerationStructureTriangleGeometryDescriptor *)g4;
                MTLAccelerationStructureTriangleGeometryDescriptor *t =
                    [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
                t.intersectionFunctionTableOffset = t4.intersectionFunctionTableOffset;
                t.opaque = t4.opaque;
                t.allowDuplicateIntersectionFunctionInvocation =
                    t4.allowDuplicateIntersectionFunctionInvocation;
                if (t4.label) t.label = t4.label;
                t.vertexFormat = t4.vertexFormat;
                t.vertexStride = t4.vertexStride;
                t.indexType = t4.indexType;
                t.triangleCount = t4.triangleCount;
                t.transformationMatrixLayout = t4.transformationMatrixLayout;
                if (t4.vertexBuffer.bufferAddress != 0ULL) {
                    uint64_t off = 0ULL;
                    t.vertexBuffer = nm_v2_m4_lookup_buffer_for_gpu_va(
                        device, t4.vertexBuffer.bufferAddress, &off);
                    t.vertexBufferOffset = (NSUInteger)off;
                }
                if (t4.indexBuffer.bufferAddress != 0ULL) {
                    uint64_t off = 0ULL;
                    t.indexBuffer = nm_v2_m4_lookup_buffer_for_gpu_va(
                        device, t4.indexBuffer.bufferAddress, &off);
                    t.indexBufferOffset = (NSUInteger)off;
                }
                if (t4.transformationMatrixBuffer.bufferAddress != 0ULL) {
                    uint64_t off = 0ULL;
                    t.transformationMatrixBuffer = nm_v2_m4_lookup_buffer_for_gpu_va(
                        device, t4.transformationMatrixBuffer.bufferAddress, &off);
                    t.transformationMatrixBufferOffset = (NSUInteger)off;
                }
                [geoms addObject:t];
            } else if ([g4 isKindOfClass:[MTL4AccelerationStructureBoundingBoxGeometryDescriptor class]]) {
                MTL4AccelerationStructureBoundingBoxGeometryDescriptor *b4 =
                    (MTL4AccelerationStructureBoundingBoxGeometryDescriptor *)g4;
                MTLAccelerationStructureBoundingBoxGeometryDescriptor *b =
                    [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
                b.intersectionFunctionTableOffset = b4.intersectionFunctionTableOffset;
                b.opaque = b4.opaque;
                b.allowDuplicateIntersectionFunctionInvocation =
                    b4.allowDuplicateIntersectionFunctionInvocation;
                if (b4.label) b.label = b4.label;
                b.boundingBoxStride = b4.boundingBoxStride;
                b.boundingBoxCount = b4.boundingBoxCount;
                if (b4.boundingBoxBuffer.bufferAddress != 0ULL) {
                    uint64_t off = 0ULL;
                    b.boundingBoxBuffer = nm_v2_m4_lookup_buffer_for_gpu_va(
                        device, b4.boundingBoxBuffer.bufferAddress, &off);
                    b.boundingBoxBufferOffset = (NSUInteger)off;
                }
                [geoms addObject:b];
            }
        }
        out.geometryDescriptors = geoms;
        return out;
    }

    if ([desc4 isKindOfClass:[MTL4InstanceAccelerationStructureDescriptor class]]) {
        MTL4InstanceAccelerationStructureDescriptor *i4 =
            (MTL4InstanceAccelerationStructureDescriptor *)desc4;
        MTLInstanceAccelerationStructureDescriptor *out =
            [MTLInstanceAccelerationStructureDescriptor descriptor];
        out.usage = i4.usage;
        out.instanceCount = i4.instanceCount;
        out.instanceDescriptorType = i4.instanceDescriptorType;
        out.instanceDescriptorStride = i4.instanceDescriptorStride;
        out.instanceTransformationMatrixLayout = i4.instanceTransformationMatrixLayout;
        if (i4.instanceDescriptorBuffer.bufferAddress != 0ULL) {
            uint64_t off = 0ULL;
            out.instanceDescriptorBuffer = nm_v2_m4_lookup_buffer_for_gpu_va(
                device, i4.instanceDescriptorBuffer.bufferAddress, &off);
            out.instanceDescriptorBufferOffset = (NSUInteger)off;
        }
        return out;
    }

    return nil;
}

// ============================================================================
// NMV2Metal4ComputeCommandEncoder (Unified Compute + Blit + Accel + TensorCopy)
// ============================================================================

@implementation NMV2Metal4ComputeCommandEncoder {
@private
    __weak NMV2Metal4CommandBuffer *_cb4;
    __weak id<MTLDevice> _device;
    NSString *_label;
    NSMutableArray<NMV2Metal4PassReplayBlock> *_subOps;
    NMV2Metal4ArgumentTable *_boundArgTable;
    MTLStages _usedStages;
    BOOL _ended;
}

- (instancetype)initWithCommandBuffer:(NMV2Metal4CommandBuffer *)cb4 {
    self = [super init];
    if (!self) return nil;
    _cb4 = cb4;
    _device = cb4.device;
    _subOps = [[NSMutableArray alloc] initWithCapacity:16];
    _usedStages = (MTLStages)0;
    _ended = NO;
    [cb4 nmv2SetActiveEncoder:self];
    return self;
}

- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = label ? [label copy] : nil; }
- (nullable id<MTL4CommandBuffer>)commandBuffer { return _ended ? nil : _cb4; }
- (MTLStages)stages { return _usedStages; }

- (void)_addOp:(NMV2Metal4PassReplayBlock)block {
    if (_ended || !block) return;
    [_subOps addObject:[block copy]];
}

- (void)_captureAndApplyArgTable:(NMV2Metal4ArgTableSnapshot *)outSnap {
    if (_boundArgTable) {
        [_boundArgTable nmv2CaptureSnapshot:outSnap];
    }
}

// --- MTL4CommandEncoder base ---

- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages
                   beforeStages:(MTLStages)beforeStages
              visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    (void)afterQueueStages; (void)beforeStages; (void)visibilityOptions;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)outErr;
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        [st closeAll];
        nm_v2_m4_cb_emit_barrier(cb);
        return YES;
    }];
}

- (void)barrierAfterStages:(MTLStages)afterStages
         beforeQueueStages:(MTLStages)beforeQueueStages
         visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    (void)afterStages; (void)beforeQueueStages; (void)visibilityOptions;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)outErr;
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        [st closeAll];
        nm_v2_m4_cb_emit_barrier(cb);
        return YES;
    }];
}

- (void)barrierAfterEncoderStages:(MTLStages)afterEncoderStages
              beforeEncoderStages:(MTLStages)beforeEncoderStages
                visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    (void)afterEncoderStages; (void)beforeEncoderStages; (void)visibilityOptions;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)outErr;
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        if (st->_computeEnc) {
            [st->_computeEnc memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
        } else {
            [st closeAll];
            nm_v2_m4_cb_emit_barrier(cb);
        }
        return YES;
    }];
}

- (void)updateFence:(id<MTLFence>)fence afterEncoderStages:(MTLStages)afterEncoderStages {
    if (!fence) return;
    (void)afterEncoderStages;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        if (st->_computeEnc) {
            [st->_computeEnc updateFence:fence];
        } else if (st->_blitEnc) {
            [st->_blitEnc updateFence:fence];
        } else if (st->_accelEnc) {
            [st->_accelEnc updateFence:fence];
        } else {
            id<MTLComputeCommandEncoder> ce = [st ensureCompute];
            [ce updateFence:fence];
        }
        return YES;
    }];
}

- (void)waitForFence:(id<MTLFence>)fence beforeEncoderStages:(MTLStages)beforeEncoderStages {
    if (!fence) return;
    (void)beforeEncoderStages;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        if (st->_computeEnc) {
            [st->_computeEnc waitForFence:fence];
        } else if (st->_blitEnc) {
            [st->_blitEnc waitForFence:fence];
        } else if (st->_accelEnc) {
            [st->_accelEnc waitForFence:fence];
        } else {
            id<MTLComputeCommandEncoder> ce = [st ensureCompute];
            [ce waitForFence:fence];
        }
        return YES;
    }];
}

- (void)insertDebugSignpost:(NSString *)string {
    NSString *s = string ? [string copy] : @"";
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        if (st->_computeEnc) [st->_computeEnc insertDebugSignpost:s];
        else if (st->_blitEnc) [st->_blitEnc insertDebugSignpost:s];
        return YES;
    }];
}

- (void)pushDebugGroup:(NSString *)string {
    NSString *s = string ? [string copy] : @"";
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)outErr;
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        if (st->_computeEnc) [st->_computeEnc pushDebugGroup:s];
        else if (st->_blitEnc) [st->_blitEnc pushDebugGroup:s];
        else [cb pushDebugGroup:s];
        return YES;
    }];
}

- (void)popDebugGroup {
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)outErr;
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        if (st->_computeEnc) [st->_computeEnc popDebugGroup];
        else if (st->_blitEnc) [st->_blitEnc popDebugGroup];
        else [cb popDebugGroup];
        return YES;
    }];
}

- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    NMV2Metal4CommandBuffer *cb4 = _cb4;
    if (cb4) {
        NMV2Metal4RecordedOp *passOp = [[NMV2Metal4RecordedOp alloc] init];
        passOp->_kind = kNMV2M4OpComputePass;
        passOp->_label = _label ? [_label copy] : nil;
        passOp->_subOps = _subOps;
        const uint64_t estBytes = 128ULL + (uint64_t)_subOps.count * 128ULL;
        [cb4 nmv2AppendRecordedOp:passOp estimatedBytes:estBytes];
        [cb4 nmv2SetActiveEncoder:nil];
    }
}

// --- Compute State & Dispatches ---

- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    _usedStages |= MTLStageDispatch;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        st->_currentPso = state;
        if (state) {
            id<MTLComputeCommandEncoder> ce = [st ensureCompute];
            [ce setComputePipelineState:state];
        }
        return YES;
    }];
}

- (void)setArgumentTable:(nullable id<MTL4ArgumentTable>)argumentTable {
    if ([argumentTable isKindOfClass:[NMV2Metal4ArgumentTable class]]) {
        _boundArgTable = (NMV2Metal4ArgumentTable *)argumentTable;
    } else {
        _boundArgTable = nil;
    }
}

- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index >= 31u) return;
    _usedStages |= MTLStageDispatch;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        st->_tgMemLengths[index] = length;
        st->_tgMemSet[index] = YES;
        id<MTLComputeCommandEncoder> ce = [st ensureCompute];
        [ce setThreadgroupMemoryLength:length atIndex:index];
        return YES;
    }];
}

- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height {
    _usedStages |= MTLStageDispatch;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        st->_imgBlockW = width;
        st->_imgBlockH = height;
        st->_imgBlockSet = YES;
        id<MTLComputeCommandEncoder> ce = [st ensureCompute];
        [ce setImageblockWidth:width height:height];
        return YES;
    }];
}

- (void)dispatchThreads:(MTLSize)threadsPerGrid
  threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    _usedStages |= MTLStageDispatch;
    NMV2Metal4ArgTableSnapshot snap;
    [self _captureAndApplyArgTable:&snap];
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        id<MTLComputeCommandEncoder> ce = [st ensureCompute];
        nmv2_m4_apply_argtable_to_compute(st->_device, ce, snap);
        [ce dispatchThreads:threadsPerGrid threadsPerThreadgroup:threadsPerThreadgroup];
        return YES;
    }];
}

- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid
       threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    _usedStages |= MTLStageDispatch;
    NMV2Metal4ArgTableSnapshot snap;
    [self _captureAndApplyArgTable:&snap];
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        id<MTLComputeCommandEncoder> ce = [st ensureCompute];
        nmv2_m4_apply_argtable_to_compute(st->_device, ce, snap);
        [ce dispatchThreadgroups:threadgroupsPerGrid threadsPerThreadgroup:threadsPerThreadgroup];
        return YES;
    }];
}

- (void)dispatchThreadgroupsWithIndirectBuffer:(MTLGPUAddress)indirectBuffer
                         threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    _usedStages |= MTLStageDispatch;
    NMV2Metal4ArgTableSnapshot snap;
    [self _captureAndApplyArgTable:&snap];
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb;
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        uint64_t off = 0ULL;
        id<MTLBuffer> buf = nm_v2_m4_lookup_buffer_for_gpu_va(st->_device, indirectBuffer, &off);
        if (!buf) {
            if (outErr) *outErr = nmv2_m4_enc_error(@"dispatchThreadgroupsWithIndirectBuffer: unknown GPU VA");
            return NO;
        }
        id<MTLComputeCommandEncoder> ce = [st ensureCompute];
        nmv2_m4_apply_argtable_to_compute(st->_device, ce, snap);
        [ce dispatchThreadgroupsWithIndirectBuffer:buf
                              indirectBufferOffset:(NSUInteger)off
                             threadsPerThreadgroup:threadsPerThreadgroup];
        return YES;
    }];
}

- (void)dispatchThreadsWithIndirectBuffer:(MTLGPUAddress)indirectBuffer {
    _usedStages |= MTLStageDispatch;
    NMV2Metal4ArgTableSnapshot snap;
    [self _captureAndApplyArgTable:&snap];
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb;
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        uint64_t off = 0ULL;
        id<MTLBuffer> buf = nm_v2_m4_lookup_buffer_for_gpu_va(st->_device, indirectBuffer, &off);
        if (!buf) {
            if (outErr) *outErr = nmv2_m4_enc_error(@"dispatchThreadsWithIndirectBuffer: unknown GPU VA");
            return NO;
        }
        id<MTLComputeCommandEncoder> ce = [st ensureCompute];
        nmv2_m4_apply_argtable_to_compute(st->_device, ce, snap);
        // MTLDispatchThreadsIndirectArguments layout: { uint32_t threadsPerGrid[3]; uint32_t threadsPerThreadgroup[3]; }
        if (buf.contents && off + 24ULL <= buf.length) {
            const uint32_t *args = (const uint32_t *)((const uint8_t *)buf.contents + off);
            [ce dispatchThreads:MTLSizeMake(args[0], args[1], args[2])
          threadsPerThreadgroup:MTLSizeMake(args[3], args[4], args[5])];
        } else {
            [ce dispatchThreadgroupsWithIndirectBuffer:buf
                                  indirectBufferOffset:(NSUInteger)off
                                 threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }
        return YES;
    }];
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                      withRange:(NSRange)executionRange {
    if (!indirectCommandBuffer) return;
    _usedStages |= MTLStageDispatch;
    NMV2Metal4ArgTableSnapshot snap;
    [self _captureAndApplyArgTable:&snap];
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        id<MTLComputeCommandEncoder> ce = [st ensureCompute];
        nmv2_m4_apply_argtable_to_compute(st->_device, ce, snap);
        [ce executeCommandsInBuffer:indirectCommandBuffer withRange:executionRange];
        return YES;
    }];
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                 indirectBuffer:(MTLGPUAddress)indirectRangeBuffer {
    if (!indirectCommandBuffer) return;
    _usedStages |= MTLStageDispatch;
    NMV2Metal4ArgTableSnapshot snap;
    [self _captureAndApplyArgTable:&snap];
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb;
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        uint64_t off = 0ULL;
        id<MTLBuffer> buf = nm_v2_m4_lookup_buffer_for_gpu_va(st->_device, indirectRangeBuffer, &off);
        if (!buf) {
            if (outErr) *outErr = nmv2_m4_enc_error(@"executeCommandsInBuffer: unknown indirect range buffer VA");
            return NO;
        }
        id<MTLComputeCommandEncoder> ce = [st ensureCompute];
        nmv2_m4_apply_argtable_to_compute(st->_device, ce, snap);
        [ce executeCommandsInBuffer:indirectCommandBuffer
                     indirectBuffer:buf
               indirectBufferOffset:(NSUInteger)off];
        return YES;
    }];
}

// --- Blit Operations ---

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
              toTexture:(id<MTLTexture>)destinationTexture {
    if (!sourceTexture || !destinationTexture) return;
    _usedStages |= MTLStageBlit;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLBlitCommandEncoder> be = [(NMV2M4UnifiedReplayState *)stateObj ensureBlit];
        [be copyFromTexture:sourceTexture toTexture:destinationTexture];
        return YES;
    }];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
             sliceCount:(NSUInteger)sliceCount
             levelCount:(NSUInteger)levelCount {
    if (!sourceTexture || !destinationTexture) return;
    _usedStages |= MTLStageBlit;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLBlitCommandEncoder> be = [(NMV2M4UnifiedReplayState *)stateObj ensureBlit];
        [be copyFromTexture:sourceTexture sourceSlice:sourceSlice sourceLevel:sourceLevel
                  toTexture:destinationTexture destinationSlice:destinationSlice
           destinationLevel:destinationLevel sliceCount:sliceCount levelCount:levelCount];
        return YES;
    }];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
      destinationOrigin:(MTLOrigin)destinationOrigin {
    if (!sourceTexture || !destinationTexture) return;
    _usedStages |= MTLStageBlit;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLBlitCommandEncoder> be = [(NMV2M4UnifiedReplayState *)stateObj ensureBlit];
        [be copyFromTexture:sourceTexture sourceSlice:sourceSlice sourceLevel:sourceLevel
               sourceOrigin:sourceOrigin sourceSize:sourceSize
                  toTexture:destinationTexture destinationSlice:destinationSlice
           destinationLevel:destinationLevel destinationOrigin:destinationOrigin];
        return YES;
    }];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
               toBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset
 destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
destinationBytesPerImage:(NSUInteger)destinationBytesPerImage {
    [self copyFromTexture:sourceTexture sourceSlice:sourceSlice sourceLevel:sourceLevel
             sourceOrigin:sourceOrigin sourceSize:sourceSize
                 toBuffer:destinationBuffer destinationOffset:destinationOffset
   destinationBytesPerRow:destinationBytesPerRow destinationBytesPerImage:destinationBytesPerImage
                  options:MTLBlitOptionNone];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
               toBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset
 destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
destinationBytesPerImage:(NSUInteger)destinationBytesPerImage
                options:(MTLBlitOption)options {
    if (!sourceTexture || !destinationBuffer) return;
    _usedStages |= MTLStageBlit;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLBlitCommandEncoder> be = [(NMV2M4UnifiedReplayState *)stateObj ensureBlit];
        [be copyFromTexture:sourceTexture sourceSlice:sourceSlice sourceLevel:sourceLevel
               sourceOrigin:sourceOrigin sourceSize:sourceSize
                   toBuffer:destinationBuffer destinationOffset:destinationOffset
     destinationBytesPerRow:destinationBytesPerRow destinationBytesPerImage:destinationBytesPerImage
                    options:options];
        return YES;
    }];
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
              toBuffer:(id<MTLBuffer>)destinationBuffer
     destinationOffset:(NSUInteger)destinationOffset
                  size:(NSUInteger)size {
    if (!sourceBuffer || !destinationBuffer) return;
    _usedStages |= MTLStageBlit;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLBlitCommandEncoder> be = [(NMV2M4UnifiedReplayState *)stateObj ensureBlit];
        [be copyFromBuffer:sourceBuffer sourceOffset:sourceOffset
                  toBuffer:destinationBuffer destinationOffset:destinationOffset size:size];
        return YES;
    }];
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
   sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)sourceSize
             toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)destinationSlice
      destinationLevel:(NSUInteger)destinationLevel
     destinationOrigin:(MTLOrigin)destinationOrigin {
    [self copyFromBuffer:sourceBuffer sourceOffset:sourceOffset
       sourceBytesPerRow:sourceBytesPerRow sourceBytesPerImage:sourceBytesPerImage
              sourceSize:sourceSize toTexture:destinationTexture
        destinationSlice:destinationSlice destinationLevel:destinationLevel
       destinationOrigin:destinationOrigin options:MTLBlitOptionNone];
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
   sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)sourceSize
             toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)destinationSlice
      destinationLevel:(NSUInteger)destinationLevel
     destinationOrigin:(MTLOrigin)destinationOrigin
               options:(MTLBlitOption)options {
    if (!sourceBuffer || !destinationTexture) return;
    _usedStages |= MTLStageBlit;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLBlitCommandEncoder> be = [(NMV2M4UnifiedReplayState *)stateObj ensureBlit];
        [be copyFromBuffer:sourceBuffer sourceOffset:sourceOffset
         sourceBytesPerRow:sourceBytesPerRow sourceBytesPerImage:sourceBytesPerImage
                sourceSize:sourceSize toTexture:destinationTexture
          destinationSlice:destinationSlice destinationLevel:destinationLevel
         destinationOrigin:destinationOrigin options:options];
        return YES;
    }];
}

- (void)copyFromTensor:(id<MTLTensor>)sourceTensor
          sourceOrigin:(MTLTensorExtents *)sourceOrigin
      sourceDimensions:(MTLTensorExtents *)sourceDimensions
              toTensor:(id<MTLTensor>)destinationTensor
     destinationOrigin:(MTLTensorExtents *)destinationOrigin
 destinationDimensions:(MTLTensorExtents *)destinationDimensions {
    if (!sourceTensor || !destinationTensor) return;
    _usedStages |= MTLStageBlit;
    MTLTensorExtents *sOrig = [sourceOrigin copy];
    MTLTensorExtents *sDims = [sourceDimensions copy];
    MTLTensorExtents *dOrig = [destinationOrigin copy];
    MTLTensorExtents *dDims = [destinationDimensions copy];
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        [st closeAll];
        return nm_v2_m4_encode_copy_tensor(cb, sourceTensor, sOrig, sDims,
                                           destinationTensor, dOrig, dDims, outErr);
    }];
}

#if defined(__MAC_27_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_27_0
- (void)copyFromTensor:(id<MTLTensor>)sourceTensor
          sourceOrigin:(MTLTensorExtents *)sourceOrigin
      sourceDimensions:(MTLTensorExtents *)sourceDimensions
           sourcePlane:(MTLTensorPlaneType)sourcePlane
              toTensor:(id<MTLTensor>)destinationTensor
     destinationOrigin:(MTLTensorExtents *)destinationOrigin
 destinationDimensions:(MTLTensorExtents *)destinationDimensions
      destinationPlane:(MTLTensorPlaneType)destinationPlane {
#else
- (void)copyFromTensor:(id<MTLTensor>)sourceTensor
          sourceOrigin:(MTLTensorExtents *)sourceOrigin
      sourceDimensions:(MTLTensorExtents *)sourceDimensions
           sourcePlane:(NSInteger)sourcePlane
              toTensor:(id<MTLTensor>)destinationTensor
     destinationOrigin:(MTLTensorExtents *)destinationOrigin
 destinationDimensions:(MTLTensorExtents *)destinationDimensions
      destinationPlane:(NSInteger)destinationPlane {
#endif
    if (!sourceTensor || !destinationTensor) return;
    _usedStages |= MTLStageBlit;
    MTLTensorExtents *sOrig = [sourceOrigin copy];
    MTLTensorExtents *sDims = [sourceDimensions copy];
    MTLTensorExtents *dOrig = [destinationOrigin copy];
    MTLTensorExtents *dDims = [destinationDimensions copy];
    const NSInteger sPlane = (NSInteger)sourcePlane;
    const NSInteger dPlane = (NSInteger)destinationPlane;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        [st closeAll];
        return nm_v2_m4_encode_copy_tensor_plane(cb, sourceTensor, sOrig, sDims, sPlane,
                                                 destinationTensor, dOrig, dDims, dPlane, outErr);
    }];
}

- (void)generateMipmapsForTexture:(id<MTLTexture>)texture {
    if (!texture) return;
    _usedStages |= MTLStageBlit;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLBlitCommandEncoder> be = [(NMV2M4UnifiedReplayState *)stateObj ensureBlit];
        [be generateMipmapsForTexture:texture];
        return YES;
    }];
}

- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value {
    if (!buffer) return;
    _usedStages |= MTLStageBlit;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLBlitCommandEncoder> be = [(NMV2M4UnifiedReplayState *)stateObj ensureBlit];
        [be fillBuffer:buffer range:range value:value];
        return YES;
    }];
}

- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture {
    if (!texture) return;
    _usedStages |= MTLStageBlit;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLBlitCommandEncoder> be = [(NMV2M4UnifiedReplayState *)stateObj ensureBlit];
        [be optimizeContentsForGPUAccess:texture];
        return YES;
    }];
}

- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture
                               slice:(NSUInteger)slice
                               level:(NSUInteger)level {
    if (!texture) return;
    _usedStages |= MTLStageBlit;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLBlitCommandEncoder> be = [(NMV2M4UnifiedReplayState *)stateObj ensureBlit];
        [be optimizeContentsForGPUAccess:texture slice:slice level:level];
        return YES;
    }];
}

- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture {
    if (!texture) return;
    _usedStages |= MTLStageBlit;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLBlitCommandEncoder> be = [(NMV2M4UnifiedReplayState *)stateObj ensureBlit];
        [be optimizeContentsForCPUAccess:texture];
        return YES;
    }];
}

- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture
                               slice:(NSUInteger)slice
                               level:(NSUInteger)level {
    if (!texture) return;
    _usedStages |= MTLStageBlit;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLBlitCommandEncoder> be = [(NMV2M4UnifiedReplayState *)stateObj ensureBlit];
        [be optimizeContentsForCPUAccess:texture slice:slice level:level];
        return YES;
    }];
}

- (void)resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    if (!buffer) return;
    _usedStages |= MTLStageBlit;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLBlitCommandEncoder> be = [(NMV2M4UnifiedReplayState *)stateObj ensureBlit];
        [be resetCommandsInBuffer:buffer withRange:range];
        return YES;
    }];
}

- (void)copyIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)source
                      sourceRange:(NSRange)sourceRange
                      destination:(id<MTLIndirectCommandBuffer>)destination
                 destinationIndex:(NSUInteger)destinationIndex {
    if (!source || !destination) return;
    _usedStages |= MTLStageBlit;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLBlitCommandEncoder> be = [(NMV2M4UnifiedReplayState *)stateObj ensureBlit];
        [be copyIndirectCommandBuffer:source sourceRange:sourceRange
                          destination:destination destinationIndex:destinationIndex];
        return YES;
    }];
}

- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                            withRange:(NSRange)range {
    if (!indirectCommandBuffer) return;
    _usedStages |= MTLStageBlit;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLBlitCommandEncoder> be = [(NMV2M4UnifiedReplayState *)stateObj ensureBlit];
        [be optimizeIndirectCommandBuffer:indirectCommandBuffer withRange:range];
        return YES;
    }];
}

// --- Acceleration Structure Operations (Reuse NMV2RayTracing) ---

- (void)buildAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure
                        descriptor:(MTL4AccelerationStructureDescriptor *)descriptor
                     scratchBuffer:(MTL4BufferRange)scratchBuffer {
    if (!accelerationStructure || !descriptor) return;
    _usedStages |= MTLStageAccelerationStructure;
    MTL4AccelerationStructureDescriptor *dCopy = [descriptor copy];
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb;
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        MTLAccelerationStructureDescriptor *stdDesc =
            nmv2_m4_translate_accel_descriptor(st->_device, dCopy);
        if (!stdDesc) {
            if (outErr) *outErr = nmv2_m4_enc_error(@"unsupported MTL4AccelerationStructureDescriptor");
            return NO;
        }
        uint64_t sOff = 0ULL;
        id<MTLBuffer> sBuf = nm_v2_m4_lookup_buffer_for_gpu_va(
            st->_device, scratchBuffer.bufferAddress, &sOff);
        id<MTLAccelerationStructureCommandEncoder> ae = [st ensureAccel];
        [ae buildAccelerationStructure:accelerationStructure
                            descriptor:stdDesc
                         scratchBuffer:sBuf
                   scratchBufferOffset:(NSUInteger)sOff];
        return YES;
    }];
}

- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                        descriptor:(MTL4AccelerationStructureDescriptor *)descriptor
                       destination:(nullable id<MTLAccelerationStructure>)destinationAccelerationStructure
                     scratchBuffer:(MTL4BufferRange)scratchBuffer {
    [self refitAccelerationStructure:sourceAccelerationStructure
                          descriptor:descriptor
                         destination:destinationAccelerationStructure
                       scratchBuffer:scratchBuffer
                             options:MTLAccelerationStructureRefitOptionVertexData | MTLAccelerationStructureRefitOptionPerPrimitiveData];
}

- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                        descriptor:(MTL4AccelerationStructureDescriptor *)descriptor
                       destination:(nullable id<MTLAccelerationStructure>)destinationAccelerationStructure
                     scratchBuffer:(MTL4BufferRange)scratchBuffer
                           options:(MTLAccelerationStructureRefitOptions)options {
    if (!sourceAccelerationStructure || !descriptor) return;
    _usedStages |= MTLStageAccelerationStructure;
    MTL4AccelerationStructureDescriptor *dCopy = [descriptor copy];
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb;
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        MTLAccelerationStructureDescriptor *stdDesc =
            nmv2_m4_translate_accel_descriptor(st->_device, dCopy);
        if (!stdDesc) {
            if (outErr) *outErr = nmv2_m4_enc_error(@"unsupported MTL4AccelerationStructureDescriptor for refit");
            return NO;
        }
        uint64_t sOff = 0ULL;
        id<MTLBuffer> sBuf = nm_v2_m4_lookup_buffer_for_gpu_va(
            st->_device, scratchBuffer.bufferAddress, &sOff);
        id<MTLAccelerationStructureCommandEncoder> ae = [st ensureAccel];
        [ae refitAccelerationStructure:sourceAccelerationStructure
                            descriptor:stdDesc
                           destination:destinationAccelerationStructure
                         scratchBuffer:sBuf
                   scratchBufferOffset:(NSUInteger)sOff
                               options:options];
        return YES;
    }];
}

- (void)copyAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
          toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    if (!sourceAccelerationStructure || !destinationAccelerationStructure) return;
    _usedStages |= MTLStageAccelerationStructure;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLAccelerationStructureCommandEncoder> ae = [(NMV2M4UnifiedReplayState *)stateObj ensureAccel];
        [ae copyAccelerationStructure:sourceAccelerationStructure
              toAccelerationStructure:destinationAccelerationStructure];
        return YES;
    }];
}

- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)accelerationStructure
                                       toBuffer:(MTL4BufferRange)buffer {
    if (!accelerationStructure) return;
    _usedStages |= MTLStageAccelerationStructure;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb;
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        uint64_t off = 0ULL;
        id<MTLBuffer> dstBuf = nm_v2_m4_lookup_buffer_for_gpu_va(st->_device, buffer.bufferAddress, &off);
        if (!dstBuf) {
            if (outErr) *outErr = nmv2_m4_enc_error(@"writeCompactedAccelerationStructureSize: unknown GPU VA");
            return NO;
        }
        id<MTLAccelerationStructureCommandEncoder> ae = [st ensureAccel];
        [ae writeCompactedAccelerationStructureSize:accelerationStructure
                                           toBuffer:dstBuf
                                             offset:(NSUInteger)off];
        return YES;
    }];
}

- (void)copyAndCompactAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                    toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    if (!sourceAccelerationStructure || !destinationAccelerationStructure) return;
    _usedStages |= MTLStageAccelerationStructure;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLAccelerationStructureCommandEncoder> ae = [(NMV2M4UnifiedReplayState *)stateObj ensureAccel];
        [ae copyAndCompactAccelerationStructure:sourceAccelerationStructure
                        toAccelerationStructure:destinationAccelerationStructure];
        return YES;
    }];
}

// --- Timestamp Sampling ---

- (void)writeTimestampWithGranularity:(MTL4TimestampGranularity)granularity
                             intoHeap:(id<MTL4CounterHeap>)counterHeap
                              atIndex:(NSUInteger)index {
    if (!counterHeap) return;
    const BOOL precise = (granularity == MTL4TimestampGranularityPrecise);
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id stateObj, NSError **outErr) {
        (void)outErr;
        NMV2M4UnifiedReplayState *st = (NMV2M4UnifiedReplayState *)stateObj;
        [st closeAll];
        return nm_v2_m4_counter_heap_write_timestamp(cb, counterHeap, index, precise);
    }];
}

@end

// ============================================================================
// NMV2Metal4RenderCommandEncoder (<MTL4RenderCommandEncoder>)
// ============================================================================

@implementation NMV2Metal4RenderCommandEncoder {
@private
    __weak NMV2Metal4CommandBuffer *_cb4;
    __weak id<MTLDevice> _device;
    MTL4RenderPassDescriptor *_passDesc;
    MTL4RenderEncoderOptions _options;
    NSString *_label;
    NSMutableArray<NMV2Metal4PassReplayBlock> *_subOps;
    // Per-stage bound argument tables (Vertex=0, Fragment=1, Tile=2, Object=3, Mesh=4)
    NMV2Metal4ArgumentTable *_stageTables[5];
    BOOL _ended;
}

- (instancetype)initWithCommandBuffer:(NMV2Metal4CommandBuffer *)cb4
                           descriptor:(MTL4RenderPassDescriptor *)descriptor
                              options:(MTL4RenderEncoderOptions)options {
    self = [super init];
    if (!self) return nil;
    _cb4 = cb4;
    _device = cb4.device;
    _passDesc = [descriptor copy];
    _options = options;
    _subOps = [[NSMutableArray alloc] initWithCapacity:16];
    _ended = NO;
    [cb4 nmv2SetActiveEncoder:self];
    return self;
}

- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = label ? [label copy] : nil; }
- (nullable id<MTL4CommandBuffer>)commandBuffer { return _ended ? nil : _cb4; }
- (NSUInteger)tileWidth  { return _passDesc.tileWidth  ?: 32u; }
- (NSUInteger)tileHeight { return _passDesc.tileHeight ?: 32u; }

- (void)_addOp:(NMV2Metal4PassReplayBlock)block {
    if (_ended || !block) return;
    [_subOps addObject:[block copy]];
}

struct NMV2M4RenderArgSnapshots {
    NMV2Metal4ArgTableSnapshot stage[5];
};

- (NMV2M4RenderArgSnapshots)_captureAllStageSnapshots {
    NMV2M4RenderArgSnapshots snaps;
    for (int i = 0; i < 5; ++i) {
        if (_stageTables[i]) {
            [_stageTables[i] nmv2CaptureSnapshot:&snaps.stage[i]];
        }
    }
    return snaps;
}

static void nmv2_m4_apply_render_snaps(id<MTLDevice> device,
                                       id<MTLRenderCommandEncoder> re,
                                       const NMV2M4RenderArgSnapshots &snaps) {
    static const MTLRenderStages kStages[5] = {
        MTLRenderStageVertex,
        MTLRenderStageFragment,
        MTLRenderStageTile,
        MTLRenderStageObject,
        MTLRenderStageMesh,
    };
    for (int i = 0; i < 5; ++i) {
        if (snaps.stage[i].valid) {
            nmv2_m4_apply_argtable_to_render(device, re, kStages[i], snaps.stage[i]);
        }
    }
}

// --- MTL4CommandEncoder base ---

- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages
                   beforeStages:(MTLStages)beforeStages
              visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    (void)afterQueueStages; (void)beforeStages; (void)visibilityOptions;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLRenderCommandEncoder> re = (id<MTLRenderCommandEncoder>)reObj;
        [re memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures
                       afterStages:MTLRenderStageFragment
                      beforeStages:MTLRenderStageVertex | MTLRenderStageFragment];
        return YES;
    }];
}

- (void)barrierAfterStages:(MTLStages)afterStages
         beforeQueueStages:(MTLStages)beforeQueueStages
         visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    (void)afterStages; (void)beforeQueueStages; (void)visibilityOptions;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLRenderCommandEncoder> re = (id<MTLRenderCommandEncoder>)reObj;
        [re memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures
                       afterStages:MTLRenderStageFragment
                      beforeStages:MTLRenderStageVertex | MTLRenderStageFragment];
        return YES;
    }];
}

- (void)barrierAfterEncoderStages:(MTLStages)afterEncoderStages
              beforeEncoderStages:(MTLStages)beforeEncoderStages
                visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    (void)afterEncoderStages; (void)beforeEncoderStages; (void)visibilityOptions;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLRenderCommandEncoder> re = (id<MTLRenderCommandEncoder>)reObj;
        [re memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures | kNMV2BarrierScopeRenderTargets
                       afterStages:MTLRenderStageVertex | MTLRenderStageFragment
                      beforeStages:MTLRenderStageVertex | MTLRenderStageFragment];
        return YES;
    }];
}

- (void)updateFence:(id<MTLFence>)fence afterEncoderStages:(MTLStages)afterEncoderStages {
    if (!fence) return;
    const MTLRenderStages rs = (afterEncoderStages & MTLStageVertex)
        ? MTLRenderStageVertex
        : MTLRenderStageFragment;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj updateFence:fence afterStages:rs];
        return YES;
    }];
}

- (void)waitForFence:(id<MTLFence>)fence beforeEncoderStages:(MTLStages)beforeEncoderStages {
    if (!fence) return;
    const MTLRenderStages rs = (beforeEncoderStages & MTLStageFragment)
        ? MTLRenderStageFragment
        : MTLRenderStageVertex;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj waitForFence:fence beforeStages:rs];
        return YES;
    }];
}

- (void)insertDebugSignpost:(NSString *)string {
    NSString *s = string ? [string copy] : @"";
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj insertDebugSignpost:s];
        return YES;
    }];
}

- (void)pushDebugGroup:(NSString *)string {
    NSString *s = string ? [string copy] : @"";
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj pushDebugGroup:s];
        return YES;
    }];
}

- (void)popDebugGroup {
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj popDebugGroup];
        return YES;
    }];
}

- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    NMV2Metal4CommandBuffer *cb4 = _cb4;
    if (cb4) {
        NMV2Metal4RecordedOp *passOp = [[NMV2Metal4RecordedOp alloc] init];
        passOp->_kind = kNMV2M4OpRenderPass;
        passOp->_label = _label ? [_label copy] : nil;
        passOp->_renderPassDescriptor = _passDesc;
        passOp->_renderEncoderOptions = _options;
        passOp->_subOps = _subOps;
        const uint64_t estBytes = 256ULL + (uint64_t)_subOps.count * 128ULL;
        [cb4 nmv2AppendRecordedOp:passOp estimatedBytes:estBytes];
        [cb4 nmv2SetActiveEncoder:nil];
    }
}

// --- Render State ---

- (void)setColorAttachmentMap:(nullable MTLLogicalToPhysicalColorAttachmentMap *)mapping {
    (void)mapping;
}

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    if (!pipelineState) return;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj setRenderPipelineState:pipelineState];
        return YES;
    }];
}

- (void)setArgumentTable:(id<MTL4ArgumentTable>)argumentTable
                atStages:(MTLRenderStages)stages {
    NMV2Metal4ArgumentTable *tbl = [argumentTable isKindOfClass:[NMV2Metal4ArgumentTable class]]
        ? (NMV2Metal4ArgumentTable *)argumentTable
        : nil;
    if (stages & MTLRenderStageVertex)   _stageTables[0] = tbl;
    if (stages & MTLRenderStageFragment) _stageTables[1] = tbl;
    if (stages & MTLRenderStageTile)     _stageTables[2] = tbl;
    if (stages & MTLRenderStageObject)   _stageTables[3] = tbl;
    if (stages & MTLRenderStageMesh)     _stageTables[4] = tbl;
}

- (void)setViewport:(MTLViewport)viewport {
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj setViewport:viewport];
        return YES;
    }];
}

- (void)setViewports:(const MTLViewport [__nonnull])viewports count:(NSUInteger)count {
    if (!viewports || count == 0u) return;
    std::vector<MTLViewport> copy(viewports, viewports + count);
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj setViewports:copy.data() count:copy.size()];
        return YES;
    }];
}

- (void)setVertexAmplificationCount:(NSUInteger)count
                       viewMappings:(nullable const MTLVertexAmplificationViewMapping *)viewMappings {
    std::vector<MTLVertexAmplificationViewMapping> copy;
    if (viewMappings && count > 0u) {
        copy.assign(viewMappings, viewMappings + count);
    }
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj setVertexAmplificationCount:count
                                                           viewMappings:copy.empty() ? nullptr : copy.data()];
        return YES;
    }];
}

- (void)setCullMode:(MTLCullMode)cullMode {
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj setCullMode:cullMode];
        return YES;
    }];
}

- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding {
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj setFrontFacingWinding:frontFacingWinding];
        return YES;
    }];
}

- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode {
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj setDepthClipMode:depthClipMode];
        return YES;
    }];
}

- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp {
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj setDepthBias:depthBias slopeScale:slopeScale clamp:clamp];
        return YES;
    }];
}

- (void)setDepthTestMinBound:(float)minBound maxBound:(float)maxBound {
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLRenderCommandEncoder> re = (id<MTLRenderCommandEncoder>)reObj;
        if ([re respondsToSelector:@selector(setDepthTestMinBound:maxBound:)]) {
            [re setDepthTestMinBound:minBound maxBound:maxBound];
        }
        return YES;
    }];
}

- (void)setScissorRect:(MTLScissorRect)rect {
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj setScissorRect:rect];
        return YES;
    }];
}

- (void)setScissorRects:(const MTLScissorRect [__nonnull])scissorRects count:(NSUInteger)count {
    if (!scissorRects || count == 0u) return;
    std::vector<MTLScissorRect> copy(scissorRects, scissorRects + count);
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj setScissorRects:copy.data() count:copy.size()];
        return YES;
    }];
}

- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode {
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj setTriangleFillMode:fillMode];
        return YES;
    }];
}

- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha {
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj setBlendColorRed:red green:green blue:blue alpha:alpha];
        return YES;
    }];
}

- (void)setDepthStencilState:(nullable id<MTLDepthStencilState>)depthStencilState {
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj setDepthStencilState:depthStencilState];
        return YES;
    }];
}

- (void)setStencilReferenceValue:(uint32_t)referenceValue {
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj setStencilReferenceValue:referenceValue];
        return YES;
    }];
}

- (void)setStencilFrontReferenceValue:(uint32_t)frontReferenceValue
                   backReferenceValue:(uint32_t)backReferenceValue {
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj setStencilFrontReferenceValue:frontReferenceValue
                                                        backReferenceValue:backReferenceValue];
        return YES;
    }];
}

- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset {
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj setVisibilityResultMode:mode offset:offset];
        return YES;
    }];
}

- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex {
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj setColorStoreAction:storeAction atIndex:colorAttachmentIndex];
        return YES;
    }];
}

- (void)setDepthStoreAction:(MTLStoreAction)storeAction {
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj setDepthStoreAction:storeAction];
        return YES;
    }];
}

- (void)setStencilStoreAction:(MTLStoreAction)storeAction {
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj setStencilStoreAction:storeAction];
        return YES;
    }];
}

// --- Draws & Mesh & Tile & ICB ---

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount {
    [self drawPrimitives:primitiveType vertexStart:vertexStart vertexCount:vertexCount
           instanceCount:1 baseInstance:0];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount {
    [self drawPrimitives:primitiveType vertexStart:vertexStart vertexCount:vertexCount
           instanceCount:instanceCount baseInstance:0];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance {
    NMV2M4RenderArgSnapshots snaps = [self _captureAllStageSnapshots];
    id<MTLDevice> dev = _device;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLRenderCommandEncoder> re = (id<MTLRenderCommandEncoder>)reObj;
        nmv2_m4_apply_render_snaps(dev, re, snaps);
        [re drawPrimitives:primitiveType vertexStart:vertexStart vertexCount:vertexCount
             instanceCount:instanceCount baseInstance:baseInstance];
        return YES;
    }];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(MTLGPUAddress)indexBuffer
            indexBufferLength:(NSUInteger)indexBufferLength {
    [self drawIndexedPrimitives:primitiveType indexCount:indexCount indexType:indexType
                    indexBuffer:indexBuffer indexBufferLength:indexBufferLength
                  instanceCount:1 baseVertex:0 baseInstance:0];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(MTLGPUAddress)indexBuffer
            indexBufferLength:(NSUInteger)indexBufferLength
                instanceCount:(NSUInteger)instanceCount {
    [self drawIndexedPrimitives:primitiveType indexCount:indexCount indexType:indexType
                    indexBuffer:indexBuffer indexBufferLength:indexBufferLength
                  instanceCount:instanceCount baseVertex:0 baseInstance:0];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(MTLGPUAddress)indexBuffer
            indexBufferLength:(NSUInteger)indexBufferLength
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance {
    (void)indexBufferLength;
    NMV2M4RenderArgSnapshots snaps = [self _captureAllStageSnapshots];
    id<MTLDevice> dev = _device;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb;
        uint64_t off = 0ULL;
        id<MTLBuffer> ibuf = nm_v2_m4_lookup_buffer_for_gpu_va(dev, indexBuffer, &off);
        if (!ibuf) {
            if (outErr) *outErr = nmv2_m4_enc_error(@"drawIndexedPrimitives: unknown indexBuffer GPU VA");
            return NO;
        }
        id<MTLRenderCommandEncoder> re = (id<MTLRenderCommandEncoder>)reObj;
        nmv2_m4_apply_render_snaps(dev, re, snaps);
        [re drawIndexedPrimitives:primitiveType indexCount:indexCount indexType:indexType
                      indexBuffer:ibuf indexBufferOffset:(NSUInteger)off
                    instanceCount:instanceCount baseVertex:baseVertex baseInstance:baseInstance];
        return YES;
    }];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
        indirectBuffer:(MTLGPUAddress)indirectBuffer {
    NMV2M4RenderArgSnapshots snaps = [self _captureAllStageSnapshots];
    id<MTLDevice> dev = _device;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb;
        uint64_t off = 0ULL;
        id<MTLBuffer> buf = nm_v2_m4_lookup_buffer_for_gpu_va(dev, indirectBuffer, &off);
        if (!buf) {
            if (outErr) *outErr = nmv2_m4_enc_error(@"drawPrimitives indirect: unknown GPU VA");
            return NO;
        }
        id<MTLRenderCommandEncoder> re = (id<MTLRenderCommandEncoder>)reObj;
        nmv2_m4_apply_render_snaps(dev, re, snaps);
        [re drawPrimitives:primitiveType indirectBuffer:buf indirectBufferOffset:(NSUInteger)off];
        return YES;
    }];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(MTLGPUAddress)indexBuffer
            indexBufferLength:(NSUInteger)indexBufferLength
               indirectBuffer:(MTLGPUAddress)indirectBuffer {
    (void)indexBufferLength;
    NMV2M4RenderArgSnapshots snaps = [self _captureAllStageSnapshots];
    id<MTLDevice> dev = _device;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb;
        uint64_t ioff = 0ULL, indOff = 0ULL;
        id<MTLBuffer> ibuf = nm_v2_m4_lookup_buffer_for_gpu_va(dev, indexBuffer, &ioff);
        id<MTLBuffer> indBuf = nm_v2_m4_lookup_buffer_for_gpu_va(dev, indirectBuffer, &indOff);
        if (!ibuf || !indBuf) {
            if (outErr) *outErr = nmv2_m4_enc_error(@"drawIndexedPrimitives indirect: unknown GPU VA");
            return NO;
        }
        id<MTLRenderCommandEncoder> re = (id<MTLRenderCommandEncoder>)reObj;
        nmv2_m4_apply_render_snaps(dev, re, snaps);
        [re drawIndexedPrimitives:primitiveType indexType:indexType
                      indexBuffer:ibuf indexBufferOffset:(NSUInteger)ioff
                   indirectBuffer:indBuf indirectBufferOffset:(NSUInteger)indOff];
        return YES;
    }];
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                      withRange:(NSRange)executionRange {
    if (!indirectCommandBuffer) return;
    NMV2M4RenderArgSnapshots snaps = [self _captureAllStageSnapshots];
    id<MTLDevice> dev = _device;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLRenderCommandEncoder> re = (id<MTLRenderCommandEncoder>)reObj;
        nmv2_m4_apply_render_snaps(dev, re, snaps);
        [re executeCommandsInBuffer:indirectCommandBuffer withRange:executionRange];
        return YES;
    }];
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                 indirectBuffer:(MTLGPUAddress)indirectRangeBuffer {
    if (!indirectCommandBuffer) return;
    NMV2M4RenderArgSnapshots snaps = [self _captureAllStageSnapshots];
    id<MTLDevice> dev = _device;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb;
        uint64_t off = 0ULL;
        id<MTLBuffer> buf = nm_v2_m4_lookup_buffer_for_gpu_va(dev, indirectRangeBuffer, &off);
        if (!buf) {
            if (outErr) *outErr = nmv2_m4_enc_error(@"render executeCommandsInBuffer: unknown range GPU VA");
            return NO;
        }
        id<MTLRenderCommandEncoder> re = (id<MTLRenderCommandEncoder>)reObj;
        nmv2_m4_apply_render_snaps(dev, re, snaps);
        [re executeCommandsInBuffer:indirectCommandBuffer indirectBuffer:buf indirectBufferOffset:(NSUInteger)off];
        return YES;
    }];
}

- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj setObjectThreadgroupMemoryLength:length atIndex:index];
        return YES;
    }];
}

- (void)drawMeshThreadgroups:(MTLSize)threadgroupsPerGrid
 threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
   threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    NMV2M4RenderArgSnapshots snaps = [self _captureAllStageSnapshots];
    id<MTLDevice> dev = _device;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLRenderCommandEncoder> re = (id<MTLRenderCommandEncoder>)reObj;
        nmv2_m4_apply_render_snaps(dev, re, snaps);
        [re drawMeshThreadgroups:threadgroupsPerGrid
     threadsPerObjectThreadgroup:threadsPerObjectThreadgroup
       threadsPerMeshThreadgroup:threadsPerMeshThreadgroup];
        return YES;
    }];
}

- (void)drawMeshThreads:(MTLSize)threadsPerGrid
 threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
   threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    NMV2M4RenderArgSnapshots snaps = [self _captureAllStageSnapshots];
    id<MTLDevice> dev = _device;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLRenderCommandEncoder> re = (id<MTLRenderCommandEncoder>)reObj;
        nmv2_m4_apply_render_snaps(dev, re, snaps);
        [re drawMeshThreads:threadsPerGrid
threadsPerObjectThreadgroup:threadsPerObjectThreadgroup
  threadsPerMeshThreadgroup:threadsPerMeshThreadgroup];
        return YES;
    }];
}

- (void)drawMeshThreadgroupsWithIndirectBuffer:(MTLGPUAddress)indirectBuffer
                   threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
                     threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    NMV2M4RenderArgSnapshots snaps = [self _captureAllStageSnapshots];
    id<MTLDevice> dev = _device;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb;
        uint64_t off = 0ULL;
        id<MTLBuffer> buf = nm_v2_m4_lookup_buffer_for_gpu_va(dev, indirectBuffer, &off);
        if (!buf) {
            if (outErr) *outErr = nmv2_m4_enc_error(@"drawMeshThreadgroups indirect: unknown GPU VA");
            return NO;
        }
        id<MTLRenderCommandEncoder> re = (id<MTLRenderCommandEncoder>)reObj;
        nmv2_m4_apply_render_snaps(dev, re, snaps);
        [re drawMeshThreadgroupsWithIndirectBuffer:buf
                              indirectBufferOffset:(NSUInteger)off
                       threadsPerObjectThreadgroup:threadsPerObjectThreadgroup
                         threadsPerMeshThreadgroup:threadsPerMeshThreadgroup];
        return YES;
    }];
}

- (void)dispatchThreadsPerTile:(MTLSize)threadsPerTile {
    NMV2M4RenderArgSnapshots snaps = [self _captureAllStageSnapshots];
    id<MTLDevice> dev = _device;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        id<MTLRenderCommandEncoder> re = (id<MTLRenderCommandEncoder>)reObj;
        nmv2_m4_apply_render_snaps(dev, re, snaps);
        [re dispatchThreadsPerTile:threadsPerTile];
        return YES;
    }];
}

- (void)setThreadgroupMemoryLength:(NSUInteger)length
                            offset:(NSUInteger)offset
                           atIndex:(NSUInteger)index {
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)cb; (void)outErr;
        [(id<MTLRenderCommandEncoder>)reObj setThreadgroupMemoryLength:length offset:offset atIndex:index];
        return YES;
    }];
}

- (void)writeTimestampWithGranularity:(MTL4TimestampGranularity)granularity
                           afterStage:(MTLRenderStages)stage
                             intoHeap:(id<MTL4CounterHeap>)counterHeap
                              atIndex:(NSUInteger)index {
    (void)stage;
    if (!counterHeap) return;
    const BOOL precise = (granularity == MTL4TimestampGranularityPrecise);
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id reObj, NSError **outErr) {
        (void)reObj; (void)outErr;
        return nm_v2_m4_counter_heap_write_timestamp(cb, counterHeap, index, precise);
    }];
}

@end

// ============================================================================
// NMV2Metal4MachineLearningCommandEncoder (<MTL4MachineLearningCommandEncoder>)
// Honest boundary: Apple's ML pipeline states require private CoreML/MIL
// _MTLMachineLearningLibrary executables; encoder supports synchronization &
// debug groups cleanly and rejects invalid/nil ML pipeline dispatches honestly.
// ============================================================================

@implementation NMV2Metal4MachineLearningCommandEncoder {
@private
    __weak NMV2Metal4CommandBuffer *_cb4;
    NSString *_label;
    id<MTL4MachineLearningPipelineState> _mlPipeline;
    id<MTL4ArgumentTable> _argTable;
    NSMutableArray<NMV2Metal4PassReplayBlock> *_subOps;
    BOOL _ended;
}

- (instancetype)initWithCommandBuffer:(NMV2Metal4CommandBuffer *)cb4 {
    self = [super init];
    if (!self) return nil;
    _cb4 = cb4;
    _subOps = [[NSMutableArray alloc] init];
    _ended = NO;
    [cb4 nmv2SetActiveEncoder:self];
    return self;
}

- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = label ? [label copy] : nil; }
- (nullable id<MTL4CommandBuffer>)commandBuffer { return _ended ? nil : _cb4; }

- (void)_addOp:(NMV2Metal4PassReplayBlock)block {
    if (_ended || !block) return;
    [_subOps addObject:[block copy]];
}

- (void)setPipelineState:(id<MTL4MachineLearningPipelineState>)pipelineState {
    _mlPipeline = pipelineState;
}

- (void)setArgumentTable:(id<MTL4ArgumentTable>)argumentTable {
    _argTable = argumentTable;
}

- (void)dispatchNetworkWithIntermediatesHeap:(id<MTLHeap>)heap {
    (void)heap;
    id<MTL4MachineLearningPipelineState> pso = _mlPipeline;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id activeEnc, NSError **outErr) {
        (void)cb; (void)activeEnc;
        if (!pso) {
            if (outErr) {
                *outErr = nmv2_m4_enc_error(
                    @"MTL4MachineLearningCommandEncoder: no valid ML pipeline state bound "
                    @"(Apple CoreML MIL ML libraries require private runtime)");
            }
            return NO;
        }
        if (outErr) {
            *outErr = nmv2_m4_enc_error(
                @"MTL4MachineLearningCommandEncoder: CoreML MIL execution is unsupported on Adreno");
        }
        return NO;
    }];
}

- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages
                   beforeStages:(MTLStages)beforeStages
              visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    (void)afterQueueStages; (void)beforeStages; (void)visibilityOptions;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id activeEnc, NSError **outErr) {
        (void)activeEnc; (void)outErr;
        nm_v2_m4_cb_emit_barrier(cb);
        return YES;
    }];
}

- (void)barrierAfterStages:(MTLStages)afterStages
         beforeQueueStages:(MTLStages)beforeQueueStages
         visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    (void)afterStages; (void)beforeQueueStages; (void)visibilityOptions;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id activeEnc, NSError **outErr) {
        (void)activeEnc; (void)outErr;
        nm_v2_m4_cb_emit_barrier(cb);
        return YES;
    }];
}

- (void)barrierAfterEncoderStages:(MTLStages)afterEncoderStages
              beforeEncoderStages:(MTLStages)beforeEncoderStages
                visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    (void)afterEncoderStages; (void)beforeEncoderStages; (void)visibilityOptions;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id activeEnc, NSError **outErr) {
        (void)activeEnc; (void)outErr;
        nm_v2_m4_cb_emit_barrier(cb);
        return YES;
    }];
}

- (void)updateFence:(id<MTLFence>)fence afterEncoderStages:(MTLStages)afterEncoderStages {
    (void)afterEncoderStages;
    if (!fence) return;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id activeEnc, NSError **outErr) {
        (void)activeEnc; (void)outErr;
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        [be updateFence:fence];
        [be endEncoding];
        return YES;
    }];
}

- (void)waitForFence:(id<MTLFence>)fence beforeEncoderStages:(MTLStages)beforeEncoderStages {
    (void)beforeEncoderStages;
    if (!fence) return;
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id activeEnc, NSError **outErr) {
        (void)activeEnc; (void)outErr;
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        [be waitForFence:fence];
        [be endEncoding];
        return YES;
    }];
}

- (void)insertDebugSignpost:(NSString *)string { (void)string; }
- (void)pushDebugGroup:(NSString *)string {
    NSString *s = string ? [string copy] : @"";
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id activeEnc, NSError **outErr) {
        (void)activeEnc; (void)outErr;
        [cb pushDebugGroup:s];
        return YES;
    }];
}
- (void)popDebugGroup {
    [self _addOp:^BOOL(id<MTLCommandBuffer> cb, id activeEnc, NSError **outErr) {
        (void)activeEnc; (void)outErr;
        [cb popDebugGroup];
        return YES;
    }];
}

- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    NMV2Metal4CommandBuffer *cb4 = _cb4;
    if (cb4) {
        NMV2Metal4RecordedOp *passOp = [[NMV2Metal4RecordedOp alloc] init];
        passOp->_kind = kNMV2M4OpMachineLearningPass;
        passOp->_label = _label ? [_label copy] : nil;
        passOp->_subOps = _subOps;
        [cb4 nmv2AppendRecordedOp:passOp estimatedBytes:64ULL + (uint64_t)_subOps.count * 64ULL];
        [cb4 nmv2SetActiveEncoder:nil];
    }
}

@end

// ============================================================================
// Bridge Factory & Full Command Buffer Replay Engine
// ============================================================================

id<MTL4ComputeCommandEncoder> _Nullable nm_v2_m4_new_compute_encoder(id<MTL4CommandBuffer> cb4) {
    if (![cb4 isKindOfClass:[NMV2Metal4CommandBuffer class]]) return nil;
    return [[NMV2Metal4ComputeCommandEncoder alloc] initWithCommandBuffer:(NMV2Metal4CommandBuffer *)cb4];
}

id<MTL4RenderCommandEncoder> _Nullable nm_v2_m4_new_render_encoder(
    id<MTL4CommandBuffer> cb4,
    MTL4RenderPassDescriptor *descriptor,
    MTL4RenderEncoderOptions options) {
    if (![cb4 isKindOfClass:[NMV2Metal4CommandBuffer class]] || !descriptor) return nil;
    return [[NMV2Metal4RenderCommandEncoder alloc] initWithCommandBuffer:(NMV2Metal4CommandBuffer *)cb4
                                                              descriptor:descriptor
                                                                 options:options];
}

id<MTL4MachineLearningCommandEncoder> _Nullable nm_v2_m4_new_ml_encoder(id<MTL4CommandBuffer> cb4) {
    if (![cb4 isKindOfClass:[NMV2Metal4CommandBuffer class]]) return nil;
    return [[NMV2Metal4MachineLearningCommandEncoder alloc] initWithCommandBuffer:(NMV2Metal4CommandBuffer *)cb4];
}

BOOL nm_v2_m4_replay_command_buffers(
    id<MTLDevice> device,
    id<MTLCommandBuffer> dstCb,
    NSArray<id<MTL4CommandBuffer>> *commandBuffers,
    NSError * _Nullable * _Nullable outError) {
    if (!device || !dstCb) return NO;

    // Flatten ops across all submitted CBs in exact submission order (preserving
    // suspending/resuming render passes across CB boundaries!).
    NSMutableArray<NMV2Metal4RecordedOp *> *allOps = [[NSMutableArray alloc] init];
    for (id<MTL4CommandBuffer> cb4 in commandBuffers) {
        if (![cb4 isKindOfClass:[NMV2Metal4CommandBuffer class]]) {
            if (outError) *outError = nmv2_m4_enc_error(@"foreign MTL4CommandBuffer instance");
            return NO;
        }
        NSError *err = nil;
        NSArray<NMV2Metal4RecordedOp *> *ops = [(NMV2Metal4CommandBuffer *)cb4 nmv2RecordedOpsForCommit:&err];
        if (!ops) {
            if (outError) *outError = err;
            return NO;
        }
        [allOps addObjectsFromArray:ops];
    }

    // First pass: apply all CB-level residency sets up front so snapshots are active
    // across every pass in the committed batch.
    for (NMV2Metal4RecordedOp *op in allOps) {
        if (op->_kind == kNMV2M4OpResidencySet && op->_residencySet) {
            if ([dstCb respondsToSelector:@selector(useResidencySet:)]) {
                [dstCb useResidencySet:op->_residencySet];
            }
        }
    }

    // Second pass: replay all operations in exact recorded order.
    for (NMV2Metal4RecordedOp *op in allOps) {
        switch (op->_kind) {
            case kNMV2M4OpResidencySet:
                break;

            case kNMV2M4OpPushDebugGroup:
                [dstCb pushDebugGroup:(op->_label ?: @"")];
                break;

            case kNMV2M4OpPopDebugGroup:
                [dstCb popDebugGroup];
                break;

            case kNMV2M4OpWriteTimestamp:
                if (op->_counterHeap) {
                    if (!nm_v2_m4_counter_heap_write_timestamp(dstCb, op->_counterHeap, op->_counterIndex, YES)) {
                        if (outError) *outError = nmv2_m4_enc_error(@"writeTimestampIntoHeap failed");
                        return NO;
                    }
                }
                break;

            case kNMV2M4OpResolveCounterHeap:
                if (op->_counterHeap) {
                    if (!nm_v2_m4_counter_heap_resolve_gpu(dstCb, op->_counterHeap, op->_counterRange,
                                                           op->_counterDstRange, op->_waitFence,
                                                           op->_updateFence)) {
                        if (outError) *outError = nmv2_m4_enc_error(@"resolveCounterHeap failed");
                        return NO;
                    }
                }
                break;

            case kNMV2M4OpComputePass: {
                NMV2M4UnifiedReplayState *st = [[NMV2M4UnifiedReplayState alloc] init];
                st->_device = device;
                st->_cb = dstCb;
                st->_label = op->_label;
                for (NMV2Metal4PassReplayBlock blk in op->_subOps) {
                    NSError *subErr = nil;
                    if (!blk(dstCb, st, &subErr)) {
                        [st closeAll];
                        if (outError) *outError = subErr ?: nmv2_m4_enc_error(@"compute pass op failed");
                        return NO;
                    }
                }
                [st closeAll];
                break;
            }

            case kNMV2M4OpRenderPass: {
                MTLRenderPassDescriptor *stdRp =
                    nmv2_m4_translate_render_pass(op->_renderPassDescriptor, op->_renderEncoderOptions);
                id<MTLRenderCommandEncoder> re = [dstCb renderCommandEncoderWithDescriptor:stdRp];
                if (!re) {
                    if (outError) *outError = nmv2_m4_enc_error(@"failed to create underlying render encoder");
                    return NO;
                }
                if (op->_label) re.label = op->_label;
                for (NMV2Metal4PassReplayBlock blk in op->_subOps) {
                    NSError *subErr = nil;
                    if (!blk(dstCb, re, &subErr)) {
                        [re endEncoding];
                        if (outError) *outError = subErr ?: nmv2_m4_enc_error(@"render pass op failed");
                        return NO;
                    }
                }
                [re endEncoding];
                break;
            }

            case kNMV2M4OpMachineLearningPass: {
                for (NMV2Metal4PassReplayBlock blk in op->_subOps) {
                    NSError *subErr = nil;
                    if (!blk(dstCb, nil, &subErr)) {
                        if (outError) *outError = subErr ?: nmv2_m4_enc_error(@"ML pass op failed");
                        return NO;
                    }
                }
                break;
            }
        }
    }

    return YES;
}

// Weak fallbacks overridden by M4-3 (NMV2Metal4CounterHeap.mm) and M4-4 (NMV2Metal4Tensor.mm).
__attribute__((weak))
id<MTLBuffer> _Nullable nm_v2_m4_tensor_descriptor_buffer(id _Nullable obj) {
    (void)obj;
    return nil;
}

__attribute__((weak))
id<MTLBuffer> _Nullable nm_v2_m4_tensor_data_buffer(id _Nullable obj) {
    (void)obj;
    return nil;
}

__attribute__((weak))
BOOL nm_v2_m4_encode_copy_tensor(id<MTLCommandBuffer> cb,
                                 id<MTLTensor> sourceTensor,
                                 MTLTensorExtents *sourceOrigin,
                                 MTLTensorExtents *sourceDimensions,
                                 id<MTLTensor> destinationTensor,
                                 MTLTensorExtents *destinationOrigin,
                                 MTLTensorExtents *destinationDimensions,
                                 NSError * _Nullable * _Nullable error) {
    (void)cb; (void)sourceTensor; (void)sourceOrigin; (void)sourceDimensions;
    (void)destinationTensor; (void)destinationOrigin; (void)destinationDimensions;
    if (error) *error = nmv2_m4_enc_error(@"MTLTensor copy requires M4-4 module");
    return NO;
}

__attribute__((weak))
BOOL nm_v2_m4_encode_copy_tensor_plane(id<MTLCommandBuffer> cb,
                                       id<MTLTensor> sourceTensor,
                                       MTLTensorExtents *sourceOrigin,
                                       MTLTensorExtents *sourceDimensions,
                                       NSInteger sourcePlane,
                                       id<MTLTensor> destinationTensor,
                                       MTLTensorExtents *destinationOrigin,
                                       MTLTensorExtents *destinationDimensions,
                                       NSInteger destinationPlane,
                                       NSError * _Nullable * _Nullable error) {
    (void)cb; (void)sourceTensor; (void)sourceOrigin; (void)sourceDimensions; (void)sourcePlane;
    (void)destinationTensor; (void)destinationOrigin; (void)destinationDimensions; (void)destinationPlane;
    if (error) *error = nmv2_m4_enc_error(@"MTLTensor copy requires M4-4 module");
    return NO;
}

__attribute__((weak))
BOOL nm_v2_m4_counter_heap_write_timestamp(id<MTLCommandBuffer> cb,
                                           id<MTL4CounterHeap> counterHeap,
                                           NSUInteger index,
                                           BOOL precise) {
    (void)cb; (void)counterHeap; (void)index; (void)precise;
    return NO;
}

__attribute__((weak))
BOOL nm_v2_m4_counter_heap_resolve_gpu(id<MTLCommandBuffer> cb,
                                       id<MTL4CounterHeap> counterHeap,
                                       NSRange range,
                                       MTL4BufferRange bufferRange,
                                       id<MTLFence> _Nullable waitFence,
                                       id<MTLFence> _Nullable updateFence) {
    (void)cb; (void)counterHeap; (void)range; (void)bufferRange;
    (void)waitFence; (void)updateFence;
    return NO;
}

#pragma clang diagnostic pop
