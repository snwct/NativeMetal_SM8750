// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "NMV2Metal4CommandQueue.h"
#import "NMV2Metal4CommandBuffer.h"
#import "NMV2Metal4Bridge.h"

#import <objc/message.h>
#import <QuartzCore/CAMetalLayer.h>
#include <mutex>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

namespace {

static constexpr NSUInteger kNMV2M4MaxQueueResidencySets = 32u;

static NSError *nmv2_m4_queue_error(MTL4CommandQueueError code, NSString *msg) {
    return [NSError errorWithDomain:@"MTL4CommandQueueErrorDomain"
                               code:(NSInteger)code
                           userInfo:@{NSLocalizedDescriptionKey: msg ?: @"MTL4CommandQueue error"}];
}

// Extracts Apple's internal _MTL4CommitFeedbackDispatch from MTL4CommitOptions
// so registered MTL4CommitFeedbackHandler blocks fire cleanly upon completion.
static id nmv2_m4_extract_feedback_dispatch(MTL4CommitOptions *options) {
    if (!options) return nil;
    SEL sel = sel_registerName("commitFeedbackDispatch");
    if ([options respondsToSelector:sel]) {
        return ((id (*)(id, SEL))objc_msgSend)(options, sel);
    }
    return nil;
}

static void nmv2_m4_dispatch_feedback(dispatch_queue_t feedbackQueue,
                                      id feedbackDispatch,
                                      id<MTL4CommitFeedback> feedback) {
    if (!feedbackDispatch || !feedback) return;
    SEL execSel = sel_registerName("executeBlocksWithCommitFeedback:");
    if (![feedbackDispatch respondsToSelector:execSel]) return;
    dispatch_block_t run = ^{
        ((void (*)(id, SEL, id))objc_msgSend)(feedbackDispatch, execSel, feedback);
    };
    if (feedbackQueue) {
        dispatch_async(feedbackQueue, run);
    } else {
        run();
    }
}

} // namespace

// ============================================================================
// NMV2Metal4CommitFeedback
// ============================================================================

@implementation NMV2Metal4CommitFeedback {
@private
    NSError *_error;
    CFTimeInterval _gpuStartTime;
    CFTimeInterval _gpuEndTime;
}

- (instancetype)initWithError:(nullable NSError *)error
                 gpuStartTime:(CFTimeInterval)startTime
                   gpuEndTime:(CFTimeInterval)endTime {
    self = [super init];
    if (!self) return nil;
    _error = error;
    _gpuStartTime = startTime;
    _gpuEndTime = endTime;
    return self;
}

- (NSError *)error {
    return _error;
}

- (CFTimeInterval)GPUStartTime {
    return _gpuStartTime;
}

- (CFTimeInterval)GPUEndTime {
    return _gpuEndTime;
}

@end

// ============================================================================
// NMV2Metal4CommandQueue
// ============================================================================

@implementation NMV2Metal4CommandQueue {
@private
    std::mutex _mu;
    __weak id<MTLDevice> _device;
    id<MTLCommandQueue> _underlyingQueue;
    NSString *_label;
    dispatch_queue_t _feedbackQueue;
    NSMutableOrderedSet<id<MTLResidencySet>> *_residencySets;
}

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             descriptor:(nullable MTL4CommandQueueDescriptor *)descriptor
                                  error:(NSError * _Nullable * _Nullable)error {
    if (!device) {
        if (error) *error = nmv2_m4_queue_error(MTL4CommandQueueErrorInternal, @"device is nil");
        return nil;
    }
    id<MTLCommandQueue> inner = [device newCommandQueue];
    if (!inner) {
        if (error) {
            *error = nmv2_m4_queue_error(MTL4CommandQueueErrorInternal,
                                         @"failed to create underlying MTLCommandQueue");
        }
        return nil;
    }
    self = [super init];
    if (!self) return nil;
    _device = device;
    _underlyingQueue = inner;
    _label = descriptor.label ? [descriptor.label copy] : nil;
    if (_label) {
        inner.label = _label;
    }
    if (descriptor && descriptor.feedbackQueue) {
        _feedbackQueue = descriptor.feedbackQueue;
    } else {
        _feedbackQueue = dispatch_queue_create("org.unixnu.nativemetal.mtl4.feedback",
                                               DISPATCH_QUEUE_SERIAL);
    }
    _residencySets = [[NSMutableOrderedSet alloc] init];
    return self;
}

- (id<MTLDevice>)device {
    return _device;
}

- (NSString *)label {
    return _label;
}

- (id<MTLCommandQueue>)nmv2UnderlyingQueue {
    return _underlyingQueue;
}

- (void)commit:(const id<MTL4CommandBuffer> _Nonnull[_Nonnull])commandBuffers
         count:(NSUInteger)count {
    [self _commitInternal:commandBuffers count:count options:nil];
}

- (void)commit:(const id<MTL4CommandBuffer> _Nonnull[_Nonnull])commandBuffers
         count:(NSUInteger)count
       options:(MTL4CommitOptions *)options {
    [self _commitInternal:commandBuffers count:count options:options];
}

- (void)_commitInternal:(const id<MTL4CommandBuffer> _Nonnull[_Nonnull])commandBuffers
                  count:(NSUInteger)count
                options:(nullable MTL4CommitOptions *)options {
    id feedbackDispatch = nmv2_m4_extract_feedback_dispatch(options);
    dispatch_queue_t fbQueue = _feedbackQueue;
    id<MTLDevice> dev = _device;
    if (!dev || !_underlyingQueue) {
        NMV2Metal4CommitFeedback *fb = [[NMV2Metal4CommitFeedback alloc]
            initWithError:nmv2_m4_queue_error(MTL4CommandQueueErrorInternal, @"queue has no device")
             gpuStartTime:0.0
               gpuEndTime:0.0];
        nmv2_m4_dispatch_feedback(fbQueue, feedbackDispatch, fb);
        return;
    }

    if (!commandBuffers || count == 0u) {
        // Still fire feedback cleanly on empty commit.
        if (feedbackDispatch) {
            const CFTimeInterval now = CFAbsoluteTimeGetCurrent();
            NMV2Metal4CommitFeedback *fb = [[NMV2Metal4CommitFeedback alloc]
                initWithError:nil gpuStartTime:now gpuEndTime:now];
            nmv2_m4_dispatch_feedback(fbQueue, feedbackDispatch, fb);
        }
        return;
    }

    NSMutableArray<id<MTL4CommandBuffer>> *cbArray = [[NSMutableArray alloc] initWithCapacity:count];
    id<MTLLogState> effectiveLogState = nil;
    for (NSUInteger i = 0; i < count; ++i) {
        id<MTL4CommandBuffer> cb4 = commandBuffers[i];
        if (!cb4) continue;
        [cbArray addObject:cb4];
        if (!effectiveLogState && [cb4 isKindOfClass:[NMV2Metal4CommandBuffer class]]) {
            effectiveLogState = [(NMV2Metal4CommandBuffer *)cb4 nmv2LogState];
        }
    }

    // Create underlying NMV2CommandBuffer inheriting queue residency sets and CB logState.
    MTLCommandBufferDescriptor *cbDesc = [[MTLCommandBufferDescriptor alloc] init];
    cbDesc.retainedReferences = YES;
    if (effectiveLogState && [cbDesc respondsToSelector:@selector(setLogState:)]) {
        cbDesc.logState = effectiveLogState;
    }
    id<MTLCommandBuffer> dstCb = [_underlyingQueue commandBufferWithDescriptor:cbDesc];
    if (!dstCb) {
        dstCb = [_underlyingQueue commandBuffer];
    }
    if (!dstCb) {
        NMV2Metal4CommitFeedback *fb = [[NMV2Metal4CommitFeedback alloc]
            initWithError:nmv2_m4_queue_error(MTL4CommandQueueErrorInternal,
                                              @"failed to allocate underlying MTLCommandBuffer")
             gpuStartTime:0.0
               gpuEndTime:0.0];
        nmv2_m4_dispatch_feedback(fbQueue, feedbackDispatch, fb);
        return;
    }

    // Apply queue-level residency sets (underlying queue already tracks them, and applying
    // explicitly here guarantees immediate snapshot visibility even before batch seal).
    NSArray<id<MTLResidencySet>> *queueRsets = nil;
    {
        std::lock_guard<std::mutex> lock(_mu);
        queueRsets = _residencySets.array ? [_residencySets.array copy] : nil;
    }
    for (id<MTLResidencySet> rs in queueRsets) {
        if ([dstCb respondsToSelector:@selector(useResidencySet:)]) {
            [dstCb useResidencySet:rs];
        }
    }

    NSError *replayErr = nil;
    const BOOL ok = nm_v2_m4_replay_command_buffers(dev, dstCb, cbArray, &replayErr);
    if (!ok) {
        NSString *msg = replayErr.localizedDescription ?: @"Metal 4 command buffer replay failed";
        nm_v2_m4_cb_record_error(dstCb, msg);
    }

    if (feedbackDispatch) {
        __strong id capturedDispatch = feedbackDispatch;
        [dstCb addCompletedHandler:^(id<MTLCommandBuffer> completedCb) {
            NSError *cbErr = completedCb.error;
            if (!cbErr && !ok) {
                cbErr = replayErr ?: nmv2_m4_queue_error(MTL4CommandQueueErrorInternal,
                                                         @"Metal 4 command buffer replay failed");
            }
            CFTimeInterval startT = completedCb.GPUStartTime;
            CFTimeInterval endT = completedCb.GPUEndTime;
            if (endT < startT) endT = startT;
            NMV2Metal4CommitFeedback *fb = [[NMV2Metal4CommitFeedback alloc]
                initWithError:cbErr gpuStartTime:startT gpuEndTime:endT];
            nmv2_m4_dispatch_feedback(fbQueue, capturedDispatch, fb);
        }];
    }

    [dstCb commit];
}

- (void)signalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    if (!event || !_underlyingQueue) return;
    id<MTLCommandBuffer> cb = [_underlyingQueue commandBuffer];
    if (!cb) return;
    [cb encodeSignalEvent:event value:value];
    [cb commit];
}

- (void)waitForEvent:(id<MTLEvent>)event value:(uint64_t)value {
    if (!event || !_underlyingQueue) return;
    id<MTLCommandBuffer> cb = [_underlyingQueue commandBuffer];
    if (!cb) return;
    [cb encodeWaitForEvent:event value:value];
    [cb commit];
}

- (void)signalDrawable:(id<MTLDrawable>)drawable {
    if (!drawable || !_underlyingQueue) return;
    // Schedule presentation sync at the current FIFO point on the underlying queue.
    id<MTLCommandBuffer> cb = [_underlyingQueue commandBuffer];
    if (!cb) return;
    [cb presentDrawable:drawable];
    [cb commit];
}

- (void)waitForDrawable:(id<MTLDrawable>)drawable {
    // On Adreno / CAMetalLayer unified acquisition, nextDrawable already awaits compositor release.
    (void)drawable;
}

- (void)addResidencySet:(id<MTLResidencySet>)residencySet {
    if (!residencySet) return;
    {
        std::lock_guard<std::mutex> lock(_mu);
        if (![_residencySets containsObject:residencySet] &&
            _residencySets.count >= kNMV2M4MaxQueueResidencySets) {
            return;
        }
        [_residencySets addObject:residencySet];
    }
    if ([_underlyingQueue respondsToSelector:@selector(addResidencySet:)]) {
        [_underlyingQueue addResidencySet:residencySet];
    }
}

- (void)addResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                   count:(NSUInteger)count {
    if (!residencySets || count == 0u) return;
    for (NSUInteger i = 0; i < count; ++i) {
        [self addResidencySet:residencySets[i]];
    }
}

- (void)removeResidencySet:(id<MTLResidencySet>)residencySet {
    if (!residencySet) return;
    {
        std::lock_guard<std::mutex> lock(_mu);
        [_residencySets removeObject:residencySet];
    }
    if ([_underlyingQueue respondsToSelector:@selector(removeResidencySet:)]) {
        [_underlyingQueue removeResidencySet:residencySet];
    }
}

- (void)removeResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                      count:(NSUInteger)count {
    if (!residencySets || count == 0u) return;
    for (NSUInteger i = 0; i < count; ++i) {
        [self removeResidencySet:residencySets[i]];
    }
}

// ============================================================================
// Sparse Mapping Operations (Reuse NMV2ResourceStateCommandEncoder)
// ============================================================================

- (void)updateTextureMappings:(id<MTLTexture>)texture
                         heap:(nullable id<MTLHeap>)heap
                   operations:(const MTL4UpdateSparseTextureMappingOperation [_Nonnull])operations
                        count:(NSUInteger)count {
    (void)heap;
    if (!texture || !operations || count == 0u || !_underlyingQueue) return;
    id<MTLCommandBuffer> cb = [_underlyingQueue commandBuffer];
    id<MTLResourceStateCommandEncoder> rse = [cb resourceStateCommandEncoder];
    if (!rse) return;
    for (NSUInteger i = 0; i < count; ++i) {
        const MTL4UpdateSparseTextureMappingOperation &op = operations[i];
        [rse updateTextureMapping:texture
                             mode:op.mode
                           region:op.textureRegion
                         mipLevel:op.textureLevel
                            slice:op.textureSlice];
    }
    [rse endEncoding];
    [cb commit];
}

- (void)copyTextureMappingsFromTexture:(id<MTLTexture>)sourceTexture
                             toTexture:(id<MTLTexture>)destinationTexture
                            operations:(const MTL4CopySparseTextureMappingOperation [_Nonnull])operations
                                 count:(NSUInteger)count {
    if (!sourceTexture || !destinationTexture || !operations || count == 0u || !_underlyingQueue) return;
    // Map destination tiles matching source region dimensions via NMV2ResourceStateCommandEncoder.
    id<MTLCommandBuffer> cb = [_underlyingQueue commandBuffer];
    id<MTLResourceStateCommandEncoder> rse = [cb resourceStateCommandEncoder];
    if (!rse) return;
    for (NSUInteger i = 0; i < count; ++i) {
        const MTL4CopySparseTextureMappingOperation &op = operations[i];
        MTLRegion dstRegion = MTLRegionMake3D(
            op.destinationOrigin.x, op.destinationOrigin.y, op.destinationOrigin.z,
            op.sourceRegion.size.width, op.sourceRegion.size.height, op.sourceRegion.size.depth);
        [rse updateTextureMapping:destinationTexture
                             mode:MTLSparseTextureMappingModeMap
                           region:dstRegion
                         mipLevel:op.destinationLevel
                            slice:op.destinationSlice];
    }
    [rse endEncoding];
    [cb commit];
}

- (void)updateBufferMappings:(id<MTLBuffer>)buffer
                        heap:(nullable id<MTLHeap>)heap
                  operations:(const MTL4UpdateSparseBufferMappingOperation [_Nonnull])operations
                       count:(NSUInteger)count {
    (void)buffer;
    (void)heap;
    (void)operations;
    (void)count;
    // Placement sparse buffers are gated behind supportsPlacementSparse == NO.
}

- (void)copyBufferMappingsFromBuffer:(id<MTLBuffer>)sourceBuffer
                            toBuffer:(id<MTLBuffer>)destinationBuffer
                          operations:(const MTL4CopySparseBufferMappingOperation [_Nonnull])operations
                               count:(NSUInteger)count {
    (void)sourceBuffer;
    (void)destinationBuffer;
    (void)operations;
    (void)count;
}

@end

// ============================================================================
// Device Factory Entrypoints
// ============================================================================

id<MTL4CommandQueue> _Nullable nmv2_m4_new_command_queue(
    id<MTLDevice> device,
    MTL4CommandQueueDescriptor * _Nullable descriptor,
    NSError * _Nullable * _Nullable error) {
    return [[NMV2Metal4CommandQueue alloc] initWithDevice:device descriptor:descriptor error:error];
}

#pragma clang diagnostic pop
