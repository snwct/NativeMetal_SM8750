// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "NMV2Metal4CommandBuffer.h"
#import "NMV2Metal4Bridge.h"

#include <atomic>
#include <mutex>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

namespace {

static constexpr uint64_t kNMV2M4AllocatorBaseChunkBytes = 16384ULL;

static NSError *nmv2_m4_cb_error(NSString *msg) {
    return [NSError errorWithDomain:@"org.unixnu.nativemetal.metal4"
                               code:2
                           userInfo:@{NSLocalizedDescriptionKey: msg ?: @"Metal 4 command buffer error"}];
}

} // namespace

@implementation NMV2Metal4RecordedOp
@end

// ============================================================================
// NMV2Metal4CommandAllocator
// ============================================================================

@implementation NMV2Metal4CommandAllocator {
@private
    std::mutex _mu;
    __weak id<MTLDevice> _device;
    NSString *_label;
    __weak id _activeCommandBuffer;
    NSMutableArray<NSMutableArray<NMV2Metal4RecordedOp *> *> *_recordedStreams;
    uint64_t _allocatedBytes;
    uint64_t _usedBytes;
    std::atomic<uint64_t> _resetEpoch;
}

- (instancetype)initWithDevice:(id<MTLDevice>)device
                    descriptor:(nullable MTL4CommandAllocatorDescriptor *)descriptor {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _label = descriptor.label ? [descriptor.label copy] : nil;
    _recordedStreams = [[NSMutableArray alloc] init];
    // Pre-reserve base command arena metadata size (mirrors Apple M4 pool behavior).
    _allocatedBytes = kNMV2M4AllocatorBaseChunkBytes;
    _usedBytes = 0ULL;
    _resetEpoch.store(1ULL, std::memory_order_relaxed);
    return self;
}

- (id<MTLDevice>)device {
    return _device;
}

- (NSString *)label {
    return _label;
}

- (uint64_t)allocatedSize {
    std::lock_guard<std::mutex> lock(_mu);
    return _allocatedBytes;
}

- (void)reset {
    std::lock_guard<std::mutex> lock(_mu);
    [_recordedStreams removeAllObjects];
    _usedBytes = 0ULL;
    _activeCommandBuffer = nil;
    _resetEpoch.fetch_add(1ULL, std::memory_order_acq_rel);
}

- (uint64_t)nmv2ResetEpoch {
    return _resetEpoch.load(std::memory_order_acquire);
}

- (NSMutableArray<NMV2Metal4RecordedOp *> *)nmv2AttachCommandBuffer:(id)commandBuffer
                                                       outEpoch:(uint64_t *)outEpoch {
    std::lock_guard<std::mutex> lock(_mu);
    _activeCommandBuffer = commandBuffer;
    NSMutableArray<NMV2Metal4RecordedOp *> *stream = [[NSMutableArray alloc] initWithCapacity:16];
    [_recordedStreams addObject:stream];
    if (outEpoch) {
        *outEpoch = _resetEpoch.load(std::memory_order_acquire);
    }
    return stream;
}

- (void)nmv2DetachCommandBuffer:(id)commandBuffer {
    std::lock_guard<std::mutex> lock(_mu);
    if (_activeCommandBuffer == commandBuffer) {
        _activeCommandBuffer = nil;
    }
}

- (void)nmv2AccountBytes:(uint64_t)bytes {
    if (bytes == 0ULL) return;
    std::lock_guard<std::mutex> lock(_mu);
    _usedBytes += bytes;
    if (_usedBytes > _allocatedBytes) {
        const uint64_t rounded =
            (_usedBytes + kNMV2M4AllocatorBaseChunkBytes - 1ULL) & ~(kNMV2M4AllocatorBaseChunkBytes - 1ULL);
        _allocatedBytes = rounded;
    }
}

@end

// ============================================================================
// NMV2Metal4CommandBuffer
// ============================================================================

@implementation NMV2Metal4CommandBuffer {
@private
    std::mutex _mu;
    __weak id<MTLDevice> _device;
    NSString *_label;
    NMV2Metal4CommandAllocator *_allocator;
    uint64_t _allocatorEpoch;
    id<MTLLogState> _logState;
    NSMutableArray<NMV2Metal4RecordedOp *> *_ops;
    __weak id _activeEncoder;
    BOOL _recording;
    BOOL _ended;
}

- (instancetype)initWithDevice:(id<MTLDevice>)device {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _recording = NO;
    _ended = NO;
    return self;
}

- (id<MTLDevice>)device {
    return _device;
}

- (NSString *)label {
    std::lock_guard<std::mutex> lock(_mu);
    return _label;
}

- (void)setLabel:(NSString *)label {
    std::lock_guard<std::mutex> lock(_mu);
    _label = label ? [label copy] : nil;
}

- (void)_beginWithAllocator:(id<MTL4CommandAllocator>)allocator
                    options:(nullable MTL4CommandBufferOptions *)options {
    if (![allocator isKindOfClass:[NMV2Metal4CommandAllocator class]]) return;
    NMV2Metal4CommandAllocator *alloc = (NMV2Metal4CommandAllocator *)allocator;
    std::lock_guard<std::mutex> lock(_mu);
    if (_recording && _allocator) {
        [_allocator nmv2DetachCommandBuffer:self];
    }
    _allocator = alloc;
    _logState = options ? options.logState : nil;
    _activeEncoder = nil;
    uint64_t epoch = 0ULL;
    _ops = [alloc nmv2AttachCommandBuffer:self outEpoch:&epoch];
    _allocatorEpoch = epoch;
    _recording = YES;
    _ended = NO;
}

- (void)beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)allocator {
    [self _beginWithAllocator:allocator options:nil];
}

- (void)beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)allocator
                                options:(MTL4CommandBufferOptions *)options {
    [self _beginWithAllocator:allocator options:options];
}

- (void)endCommandBuffer {
    std::lock_guard<std::mutex> lock(_mu);
    if (!_recording) return;
    id active = _activeEncoder;
    if (active && [active respondsToSelector:@selector(endEncoding)]) {
        // Release lock before calling endEncoding which calls back into nmv2SetActiveEncoder:nil.
        // Instead mark ended cleanly after closing active encoder below.
        _activeEncoder = nil;
    }
    if (_allocator) {
        [_allocator nmv2DetachCommandBuffer:self];
    }
    _recording = NO;
    _ended = YES;
}

- (nullable id<MTL4RenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTL4RenderPassDescriptor *)descriptor {
    return [self renderCommandEncoderWithDescriptor:descriptor options:(MTL4RenderEncoderOptions)0];
}

- (nullable id<MTL4RenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTL4RenderPassDescriptor *)descriptor
                                                                    options:(MTL4RenderEncoderOptions)options {
    if (!descriptor) return nil;
    {
        std::lock_guard<std::mutex> lock(_mu);
        if (!_recording || _activeEncoder != nil) return nil;
    }
    return nm_v2_m4_new_render_encoder(self, descriptor, options);
}

- (nullable id<MTL4ComputeCommandEncoder>)computeCommandEncoder {
    {
        std::lock_guard<std::mutex> lock(_mu);
        if (!_recording || _activeEncoder != nil) return nil;
    }
    return nm_v2_m4_new_compute_encoder(self);
}

- (nullable id<MTL4MachineLearningCommandEncoder>)machineLearningCommandEncoder {
    {
        std::lock_guard<std::mutex> lock(_mu);
        if (!_recording || _activeEncoder != nil) return nil;
    }
    return nm_v2_m4_new_ml_encoder(self);
}

- (void)useResidencySet:(id<MTLResidencySet>)residencySet {
    if (!residencySet) return;
    NMV2Metal4RecordedOp *op = [[NMV2Metal4RecordedOp alloc] init];
    op->_kind = kNMV2M4OpResidencySet;
    op->_residencySet = residencySet;
    [self nmv2AppendRecordedOp:op estimatedBytes:64ULL];
}

- (void)useResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                   count:(NSUInteger)count {
    if (!residencySets || count == 0u) return;
    for (NSUInteger i = 0; i < count; ++i) {
        [self useResidencySet:residencySets[i]];
    }
}

- (void)pushDebugGroup:(NSString *)string {
    NMV2Metal4RecordedOp *op = [[NMV2Metal4RecordedOp alloc] init];
    op->_kind = kNMV2M4OpPushDebugGroup;
    op->_label = string ? [string copy] : @"";
    [self nmv2AppendRecordedOp:op estimatedBytes:64ULL];
}

- (void)popDebugGroup {
    NMV2Metal4RecordedOp *op = [[NMV2Metal4RecordedOp alloc] init];
    op->_kind = kNMV2M4OpPopDebugGroup;
    [self nmv2AppendRecordedOp:op estimatedBytes:32ULL];
}

- (void)writeTimestampIntoHeap:(id<MTL4CounterHeap>)counterHeap atIndex:(NSUInteger)index {
    if (!counterHeap) return;
    NMV2Metal4RecordedOp *op = [[NMV2Metal4RecordedOp alloc] init];
    op->_kind = kNMV2M4OpWriteTimestamp;
    op->_counterHeap = counterHeap;
    op->_counterIndex = index;
    [self nmv2AppendRecordedOp:op estimatedBytes:64ULL];
}

- (void)resolveCounterHeap:(id<MTL4CounterHeap>)counterHeap
                 withRange:(NSRange)range
                intoBuffer:(MTL4BufferRange)bufferRange
                 waitFence:(nullable id<MTLFence>)fenceToWait
               updateFence:(nullable id<MTLFence>)fenceToUpdate {
    if (!counterHeap) return;
    NMV2Metal4RecordedOp *op = [[NMV2Metal4RecordedOp alloc] init];
    op->_kind = kNMV2M4OpResolveCounterHeap;
    op->_counterHeap = counterHeap;
    op->_counterRange = range;
    op->_counterDstRange = bufferRange;
    op->_waitFence = fenceToWait;
    op->_updateFence = fenceToUpdate;
    [self nmv2AppendRecordedOp:op estimatedBytes:96ULL];
}

// ============================================================================
// Internal Hooks
// ============================================================================

- (BOOL)nmv2IsRecording {
    std::lock_guard<std::mutex> lock(_mu);
    return _recording;
}

- (BOOL)nmv2IsEnded {
    std::lock_guard<std::mutex> lock(_mu);
    return _ended;
}

- (nullable id<MTLLogState>)nmv2LogState {
    std::lock_guard<std::mutex> lock(_mu);
    return _logState;
}

- (nullable NMV2Metal4CommandAllocator *)nmv2Allocator {
    std::lock_guard<std::mutex> lock(_mu);
    return _allocator;
}

- (BOOL)nmv2HasActiveEncoder {
    std::lock_guard<std::mutex> lock(_mu);
    return _activeEncoder != nil;
}

- (void)nmv2SetActiveEncoder:(nullable id)encoder {
    std::lock_guard<std::mutex> lock(_mu);
    _activeEncoder = encoder;
}

- (void)nmv2AppendRecordedOp:(NMV2Metal4RecordedOp *)op estimatedBytes:(uint64_t)bytes {
    if (!op) return;
    NMV2Metal4CommandAllocator *alloc = nil;
    {
        std::lock_guard<std::mutex> lock(_mu);
        if (!_recording || !_ops) return;
        [_ops addObject:op];
        alloc = _allocator;
    }
    if (alloc) {
        [alloc nmv2AccountBytes:bytes];
    }
}

- (nullable NSArray<NMV2Metal4RecordedOp *> *)nmv2RecordedOpsForCommit:(NSError * _Nullable * _Nullable)outError {
    std::lock_guard<std::mutex> lock(_mu);
    if (!_ended) {
        if (outError) {
            *outError = nmv2_m4_cb_error(@"MTL4CommandBuffer must call endCommandBuffer before commit");
        }
        return nil;
    }
    if (!_allocator || [_allocator nmv2ResetEpoch] != _allocatorEpoch) {
        if (outError) {
            *outError = nmv2_m4_cb_error(@"MTL4CommandBuffer allocator was reset before commit");
        }
        return nil;
    }
    return _ops ? [_ops copy] : @[];
}

@end

// ============================================================================
// Device Factory Entrypoints
// ============================================================================

id<MTL4CommandAllocator> _Nullable nmv2_m4_new_command_allocator(
    id<MTLDevice> device,
    MTL4CommandAllocatorDescriptor * _Nullable descriptor,
    NSError * _Nullable * _Nullable error) {
    if (!device) {
        if (error) *error = nmv2_m4_cb_error(@"device is nil");
        return nil;
    }
    return [[NMV2Metal4CommandAllocator alloc] initWithDevice:device descriptor:descriptor];
}

id<MTL4CommandBuffer> _Nullable nmv2_m4_new_command_buffer(id<MTLDevice> device) {
    if (!device) return nil;
    return [[NMV2Metal4CommandBuffer alloc] initWithDevice:device];
}

#pragma clang diagnostic pop
