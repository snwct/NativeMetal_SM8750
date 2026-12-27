// SPDX-License-Identifier: BSD-2-Clause-Patent
#ifndef NM_V2_COUNTER_SAMPLE_BUFFER_H
#define NM_V2_COUNTER_SAMPLE_BUFFER_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>

#include "NativeMetalV2FFI.h"

NS_ASSUME_NONNULL_BEGIN

// Overflow-proof conversion from Adreno 19.2 MHz CP_ALWAYS_ON_COUNTER ticks to
// host-aligned nanoseconds (`clock_zero_ns + ticks * 625 / 12`), preserving 0 (unsampled)
// and MTLCounterErrorValue (~0ULL).
static inline uint64_t nmv2_counter_ticks_to_ns(uint64_t rawTicks, uint64_t clockZeroNs) {
    if (rawTicks == 0ULL || rawTicks == MTLCounterErrorValue) {
        return rawTicks;
    }
    const uint64_t q = rawTicks / 12ULL;
    const uint64_t r = rawTicks % 12ULL;
    const uint64_t deltaNs = q * 625ULL + (r * 625ULL) / 12ULL;
    return clockZeroNs + deltaNs;
}

@interface NMV2Counter : NSObject <MTLCounter>
@property(readonly, copy) NSString *name;
- (instancetype)initWithName:(NSString *)name;
@end

@interface NMV2CounterSet : NSObject <MTLCounterSet>
@property(readonly, copy) NSString *name;
@property(readonly, copy) NSArray<id<MTLCounter>> *counters;
- (instancetype)initWithName:(NSString *)name counters:(NSArray<id<MTLCounter>> *)counters;
@end

@interface NMV2CounterSampleBuffer : NSObject <MTLCounterSampleBuffer> {
@public
    __weak id<MTLDevice> _device;
    NSString *_label;
    NSUInteger _sampleCount;
    MTLStorageMode _storageMode;
    id<MTLBuffer> _backingBuffer;
}
@property(readonly) id<MTLDevice> device;
@property(readonly) NSString *label;
@property(readonly) NSUInteger sampleCount;
@property(readonly) MTLStorageMode storageMode;
@property(readonly, nullable) id<MTLBuffer> backingBuffer;
@end

// Bridge callbacks implemented once in NativeAdrenoMetalV2.mm to avoid exposing
// internal NMV2DeviceState / NMV2CommandBuffer layouts outside the core file.
NmV2Device * _Nullable nm_v2_get_ffi_device(id<MTLDevice> device);
BOOL nm_v2_cb_write_timestamp_buffer(id<MTLCommandBuffer> cb, id<MTLBuffer> buffer,
                                     uint64_t offset, BOOL withBarrier);
BOOL nm_v2_cb_emit_full_barrier(id<MTLCommandBuffer> cb);

// Device-level Metal 3 counter sampling entrypoints.
NSArray<id<MTLCounterSet>> *nmv2_counter_sets_for_device(id<MTLDevice> device);
BOOL nmv2_supports_counter_sampling(MTLCounterSamplingPoint samplingPoint);
id<MTLCounterSampleBuffer> _Nullable nmv2_new_counter_sample_buffer(
    id<MTLDevice> device,
    MTLCounterSampleBufferDescriptor * _Nullable descriptor,
    NSError * _Nullable * _Nullable error);
void nmv2_sample_timestamps(NmV2Device * _Nullable ffiDev,
                            MTLTimestamp * _Nullable cpuTimestamp,
                            MTLTimestamp * _Nullable gpuTimestamp);

// Encoder & pass-descriptor helpers.
void nmv2_counter_emit_sample(id<MTLCommandBuffer> _Nullable cb,
                              id<MTLCounterSampleBuffer> _Nullable sampleBuffer,
                              NSUInteger sampleIndex,
                              BOOL withBarrier);
NSMutableArray * _Nullable nmv2_counter_collect_blit_pass_samples(
    MTLBlitPassDescriptor * _Nullable descriptor,
    id<MTLCommandBuffer> _Nullable cb);
NSMutableArray * _Nullable nmv2_counter_collect_compute_pass_samples(
    MTLComputePassDescriptor * _Nullable descriptor,
    id<MTLCommandBuffer> _Nullable cb);
NSMutableArray * _Nullable nmv2_counter_collect_render_pass_samples(
    MTLRenderPassDescriptor * _Nullable descriptor,
    id<MTLCommandBuffer> _Nullable cb);
void nmv2_counter_emit_end_samples(id<MTLCommandBuffer> _Nullable cb,
                                   NSArray * _Nullable endSamples);
void nmv2_counter_emit_resolve(id<MTLBlitCommandEncoder> _Nullable blitEncoder,
                               id<MTLCommandBuffer> _Nullable cb,
                               id<MTLCounterSampleBuffer> _Nullable sampleBuffer,
                               NSRange range,
                               id<MTLBuffer> _Nullable destinationBuffer,
                               NSUInteger destinationOffset);

NS_ASSUME_NONNULL_END

#endif // NM_V2_COUNTER_SAMPLE_BUFFER_H
