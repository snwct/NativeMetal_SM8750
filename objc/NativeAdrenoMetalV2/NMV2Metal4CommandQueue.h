// SPDX-License-Identifier: BSD-2-Clause-Patent
#ifndef NATIVEMETAL_NMV2_METAL4_COMMAND_QUEUE_H
#define NATIVEMETAL_NMV2_METAL4_COMMAND_QUEUE_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

NS_ASSUME_NONNULL_BEGIN

API_AVAILABLE(macos(26.0))
@interface NMV2Metal4CommitFeedback : NSObject <MTL4CommitFeedback>

- (instancetype)initWithError:(nullable NSError *)error
                 gpuStartTime:(CFTimeInterval)startTime
                   gpuEndTime:(CFTimeInterval)endTime;

@end

API_AVAILABLE(macos(26.0))
@interface NMV2Metal4CommandQueue : NSObject <MTL4CommandQueue>

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             descriptor:(nullable MTL4CommandQueueDescriptor *)descriptor
                                  error:(NSError * _Nullable * _Nullable)error;

// Exposes the underlying NMV2CommandQueue for diagnostics / testing.
- (id<MTLCommandQueue>)nmv2UnderlyingQueue;

@end

// Device factory helpers invoked by NMV2DeviceMethods.
id<MTL4CommandQueue> _Nullable nmv2_m4_new_command_queue(
    id<MTLDevice> device,
    MTL4CommandQueueDescriptor * _Nullable descriptor,
    NSError * _Nullable * _Nullable error);

NS_ASSUME_NONNULL_END

#pragma clang diagnostic pop

#endif // NATIVEMETAL_NMV2_METAL4_COMMAND_QUEUE_H
