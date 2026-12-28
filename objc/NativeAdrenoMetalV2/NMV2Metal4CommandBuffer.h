// SPDX-License-Identifier: BSD-2-Clause-Patent
#ifndef NATIVEMETAL_NMV2_METAL4_COMMAND_BUFFER_H
#define NATIVEMETAL_NMV2_METAL4_COMMAND_BUFFER_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

NS_ASSUME_NONNULL_BEGIN

// ============================================================================
// Recorded Command Stream Primitives (Shared Between M4-1 CB/Queue & M4-2 Encoders)
// ============================================================================

typedef NS_ENUM(uint8_t, NMV2Metal4OpKind) {
    kNMV2M4OpResidencySet = 0,
    kNMV2M4OpPushDebugGroup = 1,
    kNMV2M4OpPopDebugGroup = 2,
    kNMV2M4OpWriteTimestamp = 3,
    kNMV2M4OpResolveCounterHeap = 4,
    kNMV2M4OpComputePass = 5,
    kNMV2M4OpRenderPass = 6,
    kNMV2M4OpMachineLearningPass = 7,
};

// Generic replay closure stored inside an encoder pass.
typedef BOOL (^NMV2Metal4PassReplayBlock)(id<MTLCommandBuffer> cb,
                                          id _Nullable activeEncoder,
                                          NSError * _Nullable * _Nullable outErr);

@interface NMV2Metal4RecordedOp : NSObject {
@public
    NMV2Metal4OpKind _kind;
    NSString * _Nullable _label;
    id<MTLResidencySet> _Nullable _residencySet;
    id<MTL4CounterHeap> _Nullable _counterHeap;
    NSUInteger _counterIndex;
    NSRange _counterRange;
    MTL4BufferRange _counterDstRange;
    id<MTLFence> _Nullable _waitFence;
    id<MTLFence> _Nullable _updateFence;
    MTL4RenderPassDescriptor * _Nullable _renderPassDescriptor;
    MTL4RenderEncoderOptions _renderEncoderOptions;
    NSMutableArray<NMV2Metal4PassReplayBlock> * _Nullable _subOps;
}
@end

// ============================================================================
// NMV2Metal4CommandAllocator (<MTL4CommandAllocator>)
// ============================================================================

API_AVAILABLE(macos(26.0))
@interface NMV2Metal4CommandAllocator : NSObject <MTL4CommandAllocator>

- (instancetype)initWithDevice:(id<MTLDevice>)device
                    descriptor:(nullable MTL4CommandAllocatorDescriptor *)descriptor;

// Internal lifecycle hooks invoked by NMV2Metal4CommandBuffer.
- (NSMutableArray<NMV2Metal4RecordedOp *> *)nmv2AttachCommandBuffer:(id)commandBuffer
                                                       outEpoch:(uint64_t *)outEpoch;
- (void)nmv2DetachCommandBuffer:(id)commandBuffer;
- (void)nmv2AccountBytes:(uint64_t)bytes;
- (uint64_t)nmv2ResetEpoch;

@end

// ============================================================================
// NMV2Metal4CommandBuffer (<MTL4CommandBuffer>)
// ============================================================================

API_AVAILABLE(macos(26.0))
@interface NMV2Metal4CommandBuffer : NSObject <MTL4CommandBuffer>

- (instancetype)initWithDevice:(id<MTLDevice>)device;

// Internal hooks for M4-2 encoders and M4-1 queue replay.
- (BOOL)nmv2IsRecording;
- (BOOL)nmv2IsEnded;
- (nullable id<MTLLogState>)nmv2LogState;
- (nullable NMV2Metal4CommandAllocator *)nmv2Allocator;
- (BOOL)nmv2HasActiveEncoder;
- (void)nmv2SetActiveEncoder:(nullable id)encoder;
- (void)nmv2AppendRecordedOp:(NMV2Metal4RecordedOp *)op estimatedBytes:(uint64_t)bytes;
- (nullable NSArray<NMV2Metal4RecordedOp *> *)nmv2RecordedOpsForCommit:(NSError * _Nullable * _Nullable)outError;

@end

// Device factory helpers invoked by NMV2DeviceMethods.
id<MTL4CommandAllocator> _Nullable nmv2_m4_new_command_allocator(
    id<MTLDevice> device,
    MTL4CommandAllocatorDescriptor * _Nullable descriptor,
    NSError * _Nullable * _Nullable error);

id<MTL4CommandBuffer> _Nullable nmv2_m4_new_command_buffer(id<MTLDevice> device);

NS_ASSUME_NONNULL_END

#pragma clang diagnostic pop

#endif // NATIVEMETAL_NMV2_METAL4_COMMAND_BUFFER_H
