// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "NMV2Metal4CounterHeap.h"
#import "NMV2Metal4Bridge.h"
#import "NMV2CounterSampleBuffer.h"

#include <cstring>
#include <mutex>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

namespace {

static constexpr NSUInteger kNMV2M4MaxCounterHeapEntries = 1048576u; // 8 MiB

static NSError *nmv2_m4_counter_error(NSString *msg) {
    return [NSError errorWithDomain:@"org.unixnu.nativemetal.metal4"
                               code:4
                           userInfo:@{NSLocalizedDescriptionKey: msg ?: @"MTL4CounterHeap error"}];
}

} // namespace

@implementation NMV2Metal4CounterHeap {
@private
    std::mutex _mu;
    __weak id<MTLDevice> _device;
    NSString *_label;
    MTL4CounterHeapType _type;
    NSUInteger _count;
    NMV2CounterSampleBuffer *_sampleBuffer;
}

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             descriptor:(MTL4CounterHeapDescriptor *)descriptor
                                  error:(NSError * _Nullable * _Nullable)error {
    if (!device || !descriptor) {
        if (error) *error = nmv2_m4_counter_error(@"MTL4CounterHeapDescriptor is nil");
        return nil;
    }
    if (descriptor.type != MTL4CounterHeapTypeTimestamp) {
        if (error) {
            *error = nmv2_m4_counter_error([NSString stringWithFormat:
                @"unsupported MTL4CounterHeapType (%ld); only MTL4CounterHeapTypeTimestamp is supported",
                (long)descriptor.type]);
        }
        return nil;
    }
    if (descriptor.count == 0u || descriptor.count > kNMV2M4MaxCounterHeapEntries) {
        if (error) {
            *error = nmv2_m4_counter_error([NSString stringWithFormat:
                @"MTL4CounterHeapDescriptor count (%lu) out of range (1..%lu)",
                (unsigned long)descriptor.count,
                (unsigned long)kNMV2M4MaxCounterHeapEntries]);
        }
        return nil;
    }

    id<MTLCounterSet> tsSet = nil;
    for (id<MTLCounterSet> cs in nmv2_counter_sets_for_device(device)) {
        if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
            tsSet = cs;
            break;
        }
    }
    if (!tsSet) {
        if (error) *error = nmv2_m4_counter_error(@"timestamp MTLCounterSet unavailable");
        return nil;
    }

    MTLCounterSampleBufferDescriptor *csbd = [[MTLCounterSampleBufferDescriptor alloc] init];
    csbd.counterSet = tsSet;
    csbd.sampleCount = descriptor.count;
    csbd.storageMode = MTLStorageModeShared;
    csbd.label = @"MTL4CounterHeap";
    id<MTLCounterSampleBuffer> csb = nmv2_new_counter_sample_buffer(device, csbd, error);
    if (!csb || ![(id)csb isKindOfClass:[NMV2CounterSampleBuffer class]]) {
        return nil;
    }

    NMV2CounterSampleBuffer *nmCsb = (NMV2CounterSampleBuffer *)csb;
    if (nmCsb.backingBuffer.contents) {
        std::memset(nmCsb.backingBuffer.contents, 0, descriptor.count * sizeof(uint64_t));
    }

    self = [super init];
    if (!self) return nil;
    _device = device;
    _type = descriptor.type;
    _count = descriptor.count;
    _sampleBuffer = nmCsb;
    return self;
}

- (NSString *)label {
    std::lock_guard<std::mutex> lock(_mu);
    return _label;
}

- (void)setLabel:(NSString *)label {
    std::lock_guard<std::mutex> lock(_mu);
    _label = label ? [label copy] : nil;
    if (_label) _sampleBuffer.backingBuffer.label = _label;
}

- (NSUInteger)count {
    return _count;
}

- (MTL4CounterHeapType)type {
    return _type;
}

- (id<MTLCounterSampleBuffer>)nmv2CounterSampleBuffer {
    return _sampleBuffer;
}

- (id<MTLBuffer>)nmv2BackingBuffer {
    return _sampleBuffer.backingBuffer;
}

- (nullable NSData *)resolveCounterRange:(NSRange)range {
    return [_sampleBuffer resolveCounterRange:range];
}

- (void)invalidateCounterRange:(NSRange)range {
    if (range.location > _count || range.length > _count - range.location || range.length == 0u) {
        return;
    }
    uint8_t *ptr = (uint8_t *)_sampleBuffer.backingBuffer.contents;
    if (!ptr) return;
    const NSUInteger byteOffset = range.location * sizeof(MTL4TimestampHeapEntry);
    const NSUInteger byteLength = range.length * sizeof(MTL4TimestampHeapEntry);
    std::memset(ptr + byteOffset, 0, byteLength);
}

@end

// ============================================================================
// Bridge & Device Factory Entrypoints (Strong Overrides of NMV2Metal4Bridge.h)
// ============================================================================

BOOL nm_v2_m4_counter_heap_write_timestamp(id<MTLCommandBuffer> cb,
                                           id<MTL4CounterHeap> counterHeap,
                                           NSUInteger index,
                                           BOOL precise) {
    if (!cb || ![(id)counterHeap isKindOfClass:[NMV2Metal4CounterHeap class]]) {
        return NO;
    }
    NMV2Metal4CounterHeap *heap = (NMV2Metal4CounterHeap *)counterHeap;
    if (index >= heap.count) return NO;
    id<MTLBuffer> buf = [heap nmv2BackingBuffer];
    if (!buf) return NO;
    return nm_v2_m4_cb_emit_raw_timestamp(
        cb, buf, (uint64_t)index * (uint64_t)sizeof(MTL4TimestampHeapEntry), precise);
}

BOOL nm_v2_m4_counter_heap_resolve_gpu(id<MTLCommandBuffer> cb,
                                       id<MTL4CounterHeap> counterHeap,
                                       NSRange range,
                                       MTL4BufferRange bufferRange,
                                       id<MTLFence> _Nullable waitFence,
                                       id<MTLFence> _Nullable updateFence) {
    if (!cb || ![(id)counterHeap isKindOfClass:[NMV2Metal4CounterHeap class]]) {
        return NO;
    }
    NMV2Metal4CounterHeap *heap = (NMV2Metal4CounterHeap *)counterHeap;
    if (range.location > heap.count || range.length > heap.count - range.location) {
        return NO;
    }
    if (range.length == 0u) {
        if (waitFence || updateFence) {
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            if (!be) return NO;
            if (waitFence) [be waitForFence:waitFence];
            if (updateFence) [be updateFence:updateFence];
            [be endEncoding];
        }
        return YES;
    }
    const uint64_t byteSize = (uint64_t)range.length * (uint64_t)sizeof(MTL4TimestampHeapEntry);
    if (bufferRange.bufferAddress == 0ULL || bufferRange.length < byteSize) {
        return NO;
    }
    id<MTLDevice> dev = cb.device;
    uint64_t dstOff = 0ULL;
    id<MTLBuffer> dstBuf = nm_v2_m4_lookup_buffer_for_gpu_va(dev, bufferRange.bufferAddress, &dstOff);
    if (!dstBuf || dstOff > dstBuf.length || byteSize > dstBuf.length - dstOff) {
        return NO;
    }
    id<MTLCounterSampleBuffer> csb = [heap nmv2CounterSampleBuffer];
    if (!csb) return NO;
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    if (!be) return NO;
    if (waitFence) [be waitForFence:waitFence];
    [be resolveCounters:csb
                inRange:range
      destinationBuffer:dstBuf
      destinationOffset:(NSUInteger)dstOff];
    if (updateFence) [be updateFence:updateFence];
    [be endEncoding];
    return YES;
}

id<MTL4CounterHeap> _Nullable nmv2_m4_new_counter_heap(
    id<MTLDevice> device,
    MTL4CounterHeapDescriptor * _Nullable descriptor,
    NSError * _Nullable * _Nullable error) {
    return [[NMV2Metal4CounterHeap alloc] initWithDevice:device descriptor:descriptor error:error];
}

NSUInteger nmv2_m4_size_of_counter_heap_entry(MTL4CounterHeapType type) {
    if (type == MTL4CounterHeapTypeTimestamp) {
        return sizeof(MTL4TimestampHeapEntry);
    }
    return 0u;
}

#pragma clang diagnostic pop
