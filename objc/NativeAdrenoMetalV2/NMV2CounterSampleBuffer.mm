// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "NMV2CounterSampleBuffer.h"

#import <objc/runtime.h>
#import <os/lock.h>
#include <algorithm>
#include <cstring>
#include <time.h>

namespace {

static constexpr NSUInteger kNMV2MaxCounterSamples = 64u * 1024u * 1024u;
static constexpr NSUInteger kNMV2MaxSampleAttachments = 4u;

static NSError *nmv2_make_counter_error(MTLCounterSampleBufferError code, NSString *desc) {
    return [NSError errorWithDomain:MTLCounterErrorDomain
                               code:(NSInteger)code
                           userInfo:@{NSLocalizedDescriptionKey: desc ?: @"counter sample buffer error"}];
}

struct NMV2ResolveTsParams {
    uint64_t clock_zero_ns;
    uint32_t count;
    uint32_t reserved;
};
static_assert(sizeof(NMV2ResolveTsParams) == 16, "NMV2ResolveTsParams ABI mismatch");

#if !defined(NM_V2_NO_AIR_COMPILER)
static const char kNMV2ResolveTsMsl[] = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct ResolveTsParams {
    ulong clock_zero_ns;
    uint count;
    uint reserved;
};
kernel void nm_resolve_ts(device const ulong *src [[buffer(0)]],
                          device ulong *dst [[buffer(1)]],
                          constant ResolveTsParams &p [[buffer(2)]],
                          uint tid [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    ulong t = src[tid];
    if (t == 0UL || t == ~0UL) {
        dst[tid] = t;
    } else {
        ulong q = t / 12UL;
        ulong r = t % 12UL;
        dst[tid] = p.clock_zero_ns + q * 625UL + (r * 625UL) / 12UL;
    }
}
)MSL";
#endif

} // namespace

@interface NMV2PendingCounterSample : NSObject {
@public
    id<MTLCounterSampleBuffer> _sampleBuffer;
    NSUInteger _sampleIndex;
}
@end

@implementation NMV2PendingCounterSample
@end

@interface NMV2CounterDeviceCache : NSObject {
@public
    os_unfair_lock _lock;
    NSArray<id<MTLCounterSet>> *_counterSets;
    id<MTLComputePipelineState> _resolvePso;
    BOOL _resolvePsoAttempted;
}
@end

@implementation NMV2CounterDeviceCache
- (instancetype)init {
    self = [super init];
    if (self) {
        _lock = OS_UNFAIR_LOCK_INIT;
        NMV2Counter *tsCounter = [[NMV2Counter alloc] initWithName:MTLCommonCounterTimestamp];
        NMV2CounterSet *tsSet = [[NMV2CounterSet alloc] initWithName:MTLCommonCounterSetTimestamp
                                                            counters:@[tsCounter]];
        _counterSets = @[tsSet];
    }
    return self;
}
@end

static const void *kNMV2CounterDeviceCacheKey = &kNMV2CounterDeviceCacheKey;
static os_unfair_lock gNMV2CounterAssocLock = OS_UNFAIR_LOCK_INIT;

static NMV2CounterDeviceCache *nmv2_counter_cache_for_device(id<MTLDevice> device) {
    if (!device) return nil;
    os_unfair_lock_lock(&gNMV2CounterAssocLock);
    NMV2CounterDeviceCache *cache =
        (NMV2CounterDeviceCache *)objc_getAssociatedObject(device, kNMV2CounterDeviceCacheKey);
    if (!cache) {
        cache = [[NMV2CounterDeviceCache alloc] init];
        objc_setAssociatedObject(device, kNMV2CounterDeviceCacheKey, cache,
                                 OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    os_unfair_lock_unlock(&gNMV2CounterAssocLock);
    return cache;
}

#if !defined(NM_V2_NO_AIR_COMPILER)
static id<MTLComputePipelineState> nmv2_counter_resolve_pso(id<MTLDevice> device) {
    NMV2CounterDeviceCache *cache = nmv2_counter_cache_for_device(device);
    if (!cache) return nil;
    os_unfair_lock_lock(&cache->_lock);
    id<MTLComputePipelineState> pso = cache->_resolvePso;
    const BOOL attempted = cache->_resolvePsoAttempted;
    os_unfair_lock_unlock(&cache->_lock);
    if (pso || attempted) return pso;

    NSError *err = nil;
    NSString *src = [NSString stringWithUTF8String:kNMV2ResolveTsMsl];
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
    id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"nm_resolve_ts"] : nil;
    id<MTLComputePipelineState> built = fn ? [device newComputePipelineStateWithFunction:fn error:&err] : nil;

    os_unfair_lock_lock(&cache->_lock);
    if (!cache->_resolvePso && built) {
        cache->_resolvePso = built;
    }
    cache->_resolvePsoAttempted = YES;
    pso = cache->_resolvePso;
    os_unfair_lock_unlock(&cache->_lock);
    return pso;
}
#endif

static uint64_t nmv2_query_clock_zero_ns(id<MTLDevice> device) {
    NmV2Device *ffiDev = device ? nm_v2_get_ffi_device(device) : nullptr;
    if (!ffiDev) return 0ULL;
    uint64_t cpuNs = 0ULL, gpuTicks = 0ULL, clockZeroNs = 0ULL;
    if (nm_v2_device_query_clock(ffiDev, &cpuNs, &gpuTicks, &clockZeroNs) != NM_V2_OK) {
        return 0ULL;
    }
    return clockZeroNs;
}

@implementation NMV2Counter
- (instancetype)initWithName:(NSString *)name {
    self = [super init];
    if (self) {
        _name = [name copy] ?: @"";
    }
    return self;
}
@end

@implementation NMV2CounterSet
- (instancetype)initWithName:(NSString *)name counters:(NSArray<id<MTLCounter>> *)counters {
    self = [super init];
    if (self) {
        _name = [name copy] ?: @"";
        _counters = [counters copy] ?: @[];
    }
    return self;
}
@end

@implementation NMV2CounterSampleBuffer
- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label ?: @""; }
- (NSUInteger)sampleCount { return _sampleCount; }
- (MTLStorageMode)storageMode { return _storageMode; }
- (id<MTLBuffer>)backingBuffer { return _backingBuffer; }

- (nullable NSData *)resolveCounterRange:(NSRange)range {
    if (_storageMode != MTLStorageModeShared || !_backingBuffer) {
        return nil;
    }
    if (range.location > _sampleCount || range.length > _sampleCount - range.location) {
        return nil;
    }
    if (range.length == 0u) {
        return [NSData data];
    }
    const uint64_t *raw = (const uint64_t *)[_backingBuffer contents];
    if (!raw) {
        return nil;
    }
    id<MTLDevice> dev = _device;
    const uint64_t clockZeroNs = nmv2_query_clock_zero_ns(dev);
    const NSUInteger outBytes = range.length * sizeof(MTLCounterResultTimestamp);
    NSMutableData *out = [NSMutableData dataWithLength:outBytes];
    if (!out) return nil;
    MTLCounterResultTimestamp *dst = (MTLCounterResultTimestamp *)out.mutableBytes;
    for (NSUInteger i = 0; i < range.length; ++i) {
        dst[i].timestamp = nmv2_counter_ticks_to_ns(raw[range.location + i], clockZeroNs);
    }
    return out;
}
@end

NSArray<id<MTLCounterSet>> *nmv2_counter_sets_for_device(id<MTLDevice> device) {
    NMV2CounterDeviceCache *cache = nmv2_counter_cache_for_device(device);
    return cache ? cache->_counterSets : @[];
}

BOOL nmv2_supports_counter_sampling(MTLCounterSamplingPoint samplingPoint) {
    switch (samplingPoint) {
        case MTLCounterSamplingPointAtStageBoundary:
        case MTLCounterSamplingPointAtDrawBoundary:
        case MTLCounterSamplingPointAtDispatchBoundary:
        case MTLCounterSamplingPointAtBlitBoundary:
            return YES;
        case MTLCounterSamplingPointAtTileDispatchBoundary:
        default:
            return NO;
    }
}

id<MTLCounterSampleBuffer> nmv2_new_counter_sample_buffer(
    id<MTLDevice> device,
    MTLCounterSampleBufferDescriptor *descriptor,
    NSError **error) {
    if (!device) {
        if (error) *error = nmv2_make_counter_error(MTLCounterSampleBufferErrorInternal, @"device unavailable");
        return nil;
    }
    if (!descriptor) {
        if (error) *error = nmv2_make_counter_error(MTLCounterSampleBufferErrorInvalid, @"descriptor is nil");
        return nil;
    }
    id<MTLCounterSet> cs = descriptor.counterSet;
    if (!cs || ![cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
        if (error) {
            *error = nmv2_make_counter_error(MTLCounterSampleBufferErrorInvalid,
                                             @"unsupported or nil MTLCounterSet (only timestamp is supported)");
        }
        return nil;
    }
    const NSUInteger count = descriptor.sampleCount;
    if (count == 0u || count > kNMV2MaxCounterSamples) {
        if (error) {
            *error = nmv2_make_counter_error(MTLCounterSampleBufferErrorInvalid,
                                             @"sampleCount must be in [1, 67108864]");
        }
        return nil;
    }
    const MTLStorageMode sm = descriptor.storageMode;
    if (sm != MTLStorageModeShared && sm != MTLStorageModePrivate) {
        if (error) {
            *error = nmv2_make_counter_error(MTLCounterSampleBufferErrorInvalid,
                                             @"counter sample buffer storageMode must be Shared or Private");
        }
        return nil;
    }
    const NSUInteger byteLength = count * sizeof(uint64_t);
    const MTLResourceOptions opts = (sm == MTLStorageModePrivate)
        ? MTLResourceStorageModePrivate
        : MTLResourceStorageModeShared;
    id<MTLBuffer> buf = [device newBufferWithLength:byteLength options:opts];
    if (!buf) {
        if (error) {
            *error = nmv2_make_counter_error(MTLCounterSampleBufferErrorOutOfMemory,
                                             @"failed to allocate counter sample backing buffer");
        }
        return nil;
    }
    if (sm == MTLStorageModeShared && buf.contents != nullptr) {
        std::memset(buf.contents, 0, byteLength);
    }

    NMV2CounterSampleBuffer *csb = [[NMV2CounterSampleBuffer alloc] init];
    csb->_device = device;
    csb->_label = descriptor.label ? [descriptor.label copy] : @"";
    csb->_sampleCount = count;
    csb->_storageMode = sm;
    csb->_backingBuffer = buf;
    return csb;
}

void nmv2_sample_timestamps(NmV2Device *ffiDev,
                            MTLTimestamp *cpuTimestamp,
                            MTLTimestamp *gpuTimestamp) {
    uint64_t cpuNs = 0ULL;
    uint64_t gpuTicks = 0ULL;
    uint64_t clockZeroNs = 0ULL;
    if (ffiDev && nm_v2_device_query_clock(ffiDev, &cpuNs, &gpuTicks, &clockZeroNs) == NM_V2_OK) {
        const uint64_t gpuNs = (gpuTicks != 0ULL)
            ? nmv2_counter_ticks_to_ns(gpuTicks, clockZeroNs)
            : cpuNs;
        if (cpuTimestamp) *cpuTimestamp = (MTLTimestamp)cpuNs;
        if (gpuTimestamp) *gpuTimestamp = (MTLTimestamp)gpuNs;
        return;
    }
    const uint64_t fallbackNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if (cpuTimestamp) *cpuTimestamp = (MTLTimestamp)fallbackNs;
    if (gpuTimestamp) *gpuTimestamp = (MTLTimestamp)fallbackNs;
}

void nmv2_counter_emit_sample(id<MTLCommandBuffer> cb,
                              id<MTLCounterSampleBuffer> sampleBuffer,
                              NSUInteger sampleIndex,
                              BOOL withBarrier) {
    if (!cb || !sampleBuffer || sampleIndex == MTLCounterDontSample) return;
    if (![sampleBuffer isKindOfClass:[NMV2CounterSampleBuffer class]]) return;
    NMV2CounterSampleBuffer *csb = (NMV2CounterSampleBuffer *)sampleBuffer;
    if (sampleIndex >= csb->_sampleCount || !csb->_backingBuffer) return;
    const uint64_t byteOffset = (uint64_t)sampleIndex * sizeof(uint64_t);
    (void)nm_v2_cb_write_timestamp_buffer(cb, csb->_backingBuffer, byteOffset, withBarrier);
}

static void nmv2_append_pending_sample(NSMutableArray * __strong *arrPtr,
                                       id<MTLCounterSampleBuffer> sb,
                                       NSUInteger idx) {
    if (!sb || idx == MTLCounterDontSample) return;
    if (![sb isKindOfClass:[NMV2CounterSampleBuffer class]]) return;
    NMV2CounterSampleBuffer *csb = (NMV2CounterSampleBuffer *)sb;
    if (idx >= csb->_sampleCount) return;
    if (!*arrPtr) {
        *arrPtr = [[NSMutableArray alloc] initWithCapacity:4];
    }
    NMV2PendingCounterSample *item = [[NMV2PendingCounterSample alloc] init];
    item->_sampleBuffer = sb;
    item->_sampleIndex = idx;
    [*arrPtr addObject:item];
}

NSMutableArray *nmv2_counter_collect_blit_pass_samples(MTLBlitPassDescriptor *descriptor,
                                                       id<MTLCommandBuffer> cb) {
    if (!descriptor || !cb) return nil;
    MTLBlitPassSampleBufferAttachmentDescriptorArray *arr = descriptor.sampleBufferAttachments;
    if (!arr) return nil;
    NSMutableArray *endSamples = nil;
    for (NSUInteger i = 0; i < kNMV2MaxSampleAttachments; ++i) {
        MTLBlitPassSampleBufferAttachmentDescriptor *att = arr[i];
        if (!att || !att.sampleBuffer) continue;
        if (att.startOfEncoderSampleIndex != MTLCounterDontSample) {
            nmv2_counter_emit_sample(cb, att.sampleBuffer, att.startOfEncoderSampleIndex, NO);
        }
        if (att.endOfEncoderSampleIndex != MTLCounterDontSample) {
            nmv2_append_pending_sample(&endSamples, att.sampleBuffer, att.endOfEncoderSampleIndex);
        }
    }
    return endSamples;
}

NSMutableArray *nmv2_counter_collect_compute_pass_samples(MTLComputePassDescriptor *descriptor,
                                                          id<MTLCommandBuffer> cb) {
    if (!descriptor || !cb) return nil;
    MTLComputePassSampleBufferAttachmentDescriptorArray *arr = descriptor.sampleBufferAttachments;
    if (!arr) return nil;
    NSMutableArray *endSamples = nil;
    for (NSUInteger i = 0; i < kNMV2MaxSampleAttachments; ++i) {
        MTLComputePassSampleBufferAttachmentDescriptor *att = arr[i];
        if (!att || !att.sampleBuffer) continue;
        if (att.startOfEncoderSampleIndex != MTLCounterDontSample) {
            nmv2_counter_emit_sample(cb, att.sampleBuffer, att.startOfEncoderSampleIndex, NO);
        }
        if (att.endOfEncoderSampleIndex != MTLCounterDontSample) {
            nmv2_append_pending_sample(&endSamples, att.sampleBuffer, att.endOfEncoderSampleIndex);
        }
    }
    return endSamples;
}

NSMutableArray *nmv2_counter_collect_render_pass_samples(MTLRenderPassDescriptor *descriptor,
                                                         id<MTLCommandBuffer> cb) {
    if (!descriptor || !cb) return nil;
    MTLRenderPassSampleBufferAttachmentDescriptorArray *arr = descriptor.sampleBufferAttachments;
    if (!arr) return nil;
    NSMutableArray *endSamples = nil;
    for (NSUInteger i = 0; i < kNMV2MaxSampleAttachments; ++i) {
        MTLRenderPassSampleBufferAttachmentDescriptor *att = arr[i];
        if (!att || !att.sampleBuffer) continue;
        if (att.startOfVertexSampleIndex != MTLCounterDontSample) {
            nmv2_counter_emit_sample(cb, att.sampleBuffer, att.startOfVertexSampleIndex, NO);
        }
        if (att.startOfFragmentSampleIndex != MTLCounterDontSample &&
            att.startOfFragmentSampleIndex != att.startOfVertexSampleIndex) {
            nmv2_counter_emit_sample(cb, att.sampleBuffer, att.startOfFragmentSampleIndex, NO);
        }
        if (att.endOfVertexSampleIndex != MTLCounterDontSample) {
            nmv2_append_pending_sample(&endSamples, att.sampleBuffer, att.endOfVertexSampleIndex);
        }
        if (att.endOfFragmentSampleIndex != MTLCounterDontSample) {
            nmv2_append_pending_sample(&endSamples, att.sampleBuffer, att.endOfFragmentSampleIndex);
        }
    }
    return endSamples;
}

void nmv2_counter_emit_end_samples(id<MTLCommandBuffer> cb, NSArray *endSamples) {
    if (!cb || !endSamples || endSamples.count == 0u) return;
    BOOL needBarrier = YES;
    for (NMV2PendingCounterSample *item in endSamples) {
        if (!item || !item->_sampleBuffer) continue;
        nmv2_counter_emit_sample(cb, item->_sampleBuffer, item->_sampleIndex, needBarrier);
        needBarrier = NO;
    }
}

void nmv2_counter_emit_resolve(id<MTLBlitCommandEncoder> blitEncoder,
                               id<MTLCommandBuffer> cb,
                               id<MTLCounterSampleBuffer> sampleBuffer,
                               NSRange range,
                               id<MTLBuffer> destinationBuffer,
                               NSUInteger destinationOffset) {
    if (!blitEncoder || !cb || !sampleBuffer || !destinationBuffer || range.length == 0u) return;
    if (![sampleBuffer isKindOfClass:[NMV2CounterSampleBuffer class]]) return;
    NMV2CounterSampleBuffer *csb = (NMV2CounterSampleBuffer *)sampleBuffer;
    if (!csb->_backingBuffer) return;
    if (range.location > csb->_sampleCount || range.length > csb->_sampleCount - range.location) return;
    const NSUInteger byteSize = range.length * sizeof(uint64_t);
    if ((destinationOffset & 7u) != 0u ||
        destinationOffset > destinationBuffer.length ||
        byteSize > destinationBuffer.length - destinationOffset) {
        return;
    }

    (void)nm_v2_cb_emit_full_barrier(cb);

#if !defined(NM_V2_NO_AIR_COMPILER)
    id<MTLDevice> dev = csb->_device;
    id<MTLComputePipelineState> pso = nmv2_counter_resolve_pso(dev);
    if (pso && range.length <= UINT32_MAX) {
        NMV2ResolveTsParams params{};
        params.clock_zero_ns = nmv2_query_clock_zero_ns(dev);
        params.count = (uint32_t)range.length;
        params.reserved = 0u;
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        if (ce) {
            [ce setComputePipelineState:pso];
            [ce setBuffer:csb->_backingBuffer offset:range.location * sizeof(uint64_t) atIndex:0];
            [ce setBuffer:destinationBuffer offset:destinationOffset atIndex:1];
            [ce setBytes:&params length:sizeof(params) atIndex:2];
            const NSUInteger tg = std::min<NSUInteger>(range.length, 64u);
            [ce dispatchThreads:MTLSizeMake(range.length, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            [ce endEncoding];
            (void)nm_v2_cb_emit_full_barrier(cb);
            return;
        }
    }
#endif
    [blitEncoder copyFromBuffer:csb->_backingBuffer
                   sourceOffset:range.location * sizeof(uint64_t)
                       toBuffer:destinationBuffer
              destinationOffset:destinationOffset
                           size:byteSize];
}
