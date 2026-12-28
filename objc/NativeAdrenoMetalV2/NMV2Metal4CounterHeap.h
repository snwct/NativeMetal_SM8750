// SPDX-License-Identifier: BSD-2-Clause-Patent
#ifndef NATIVEMETAL_NMV2_METAL4_COUNTER_HEAP_H
#define NATIVEMETAL_NMV2_METAL4_COUNTER_HEAP_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

NS_ASSUME_NONNULL_BEGIN

// ============================================================================
// NMV2Metal4CounterHeap (<MTL4CounterHeap>)
// Reuses NMV2CounterSampleBuffer (raw 19.2 MHz CP_ALWAYS_ON_COUNTER ticks
// converted to calibrated nanoseconds matching queryTimestampFrequency == 1e9).
// ============================================================================

@interface NMV2Metal4CounterHeap : NSObject <MTL4CounterHeap>
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             descriptor:(MTL4CounterHeapDescriptor *)descriptor
                                  error:(NSError * _Nullable * _Nullable)error;
- (id<MTLCounterSampleBuffer>)nmv2CounterSampleBuffer;
- (id<MTLBuffer>)nmv2BackingBuffer;
@end

// Device factory entrypoints
id<MTL4CounterHeap> _Nullable nmv2_m4_new_counter_heap(
    id<MTLDevice> device,
    MTL4CounterHeapDescriptor * _Nullable descriptor,
    NSError * _Nullable * _Nullable error);

NSUInteger nmv2_m4_size_of_counter_heap_entry(MTL4CounterHeapType type);

NS_ASSUME_NONNULL_END

#pragma clang diagnostic pop

#endif // NATIVEMETAL_NMV2_METAL4_COUNTER_HEAP_H
