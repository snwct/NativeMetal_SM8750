// SPDX-License-Identifier: BSD-2-Clause-Patent
#ifndef NATIVEMETAL_NMV2_RAYTRACING_H
#define NATIVEMETAL_NMV2_RAYTRACING_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>

NS_ASSUME_NONNULL_BEGIN

// ============================================================================
// Metal 3 Ray Tracing Objects (M3-P2-3: Software Threaded LBVH2 Backend)
// ============================================================================

static constexpr uint32_t kNMV2IftHeaderMagic = 0x4E4D4946u; // "NMIF"
static constexpr uint32_t kNMV2IftHeaderBytes = 32u;
static constexpr uint32_t kNMV2IftMaxBufferSlots = 31u;
static constexpr uint32_t kNMV2IftSlotBytes = 16u;
static constexpr uint32_t kNMV2IftFnSlotsOffset =
    kNMV2IftHeaderBytes + kNMV2IftMaxBufferSlots * kNMV2IftSlotBytes; // 528B
static constexpr NSUInteger kNMV2IftMaxFunctionCount = 65536u;

enum NMV2IftEntryKind : uint32_t {
    kNMV2IftEntryEmpty = 0u,
    kNMV2IftEntryFunctionHandle = 1u,
    kNMV2IftEntryBuffer = 2u,
    kNMV2IftEntryOpaqueTriangle = 3u,
    kNMV2IftEntryOpaqueCurve = 4u,
    kNMV2IftEntryVisibleFunctionTable = 5u,
};

@interface NMV2AccelerationStructure : NSObject <MTLAccelerationStructure>
@property(readonly, nullable) id<MTLBuffer> nmv2BackingBuffer;
@property(readonly, copy, nullable) NSArray<id<MTLAccelerationStructure>> *nmv2ReferencedBLASes;
@end

@interface NMV2IntersectionFunctionTable : NSObject <MTLIntersectionFunctionTable>
- (nullable id<MTLBuffer>)nmv2BackingBuffer;
- (NSArray<id<MTLResource>> *)nmv2ReferencedResources;
- (NSUInteger)nmv2FunctionCount;
- (uint32_t)nmv2FunctionKindAtIndex:(NSUInteger)index;
- (uint64_t)nmv2FunctionSignatureAtIndex:(NSUInteger)index;
- (uint32_t)nmv2BufferSlotKindAtIndex:(NSUInteger)index;
- (uint64_t)nmv2BufferSlotOffsetAtIndex:(NSUInteger)index;
- (BOOL)nmv2HasCustomFunction;
@end

@interface NMV2AccelerationStructureCommandEncoder : NSObject <MTLAccelerationStructureCommandEncoder>
@end

// ============================================================================
// Bridge Callback Implemented in NativeAdrenoMetalV2.mm
// ============================================================================

void nm_v2_cb_record_error(id<MTLCommandBuffer> cb, NSString *message);

// ============================================================================
// Public Entry Points Called From NativeAdrenoMetalV2.mm
// ============================================================================

MTLAccelerationStructureSizes nmv2_rt_acceleration_structure_sizes(
    id<MTLDevice> device,
    MTLAccelerationStructureDescriptor * _Nullable descriptor);

id<MTLAccelerationStructure> _Nullable nmv2_rt_new_acceleration_structure_with_size(
    id<MTLDevice> device,
    NSUInteger size);

id<MTLAccelerationStructure> _Nullable nmv2_rt_new_acceleration_structure_with_descriptor(
    id<MTLDevice> device,
    MTLAccelerationStructureDescriptor * _Nullable descriptor);

id<MTLIntersectionFunctionTable> _Nullable nmv2_rt_new_intersection_function_table(
    id<MTLDevice> device,
    MTLIntersectionFunctionTableDescriptor * _Nullable descriptor);

id<MTLAccelerationStructureCommandEncoder> _Nullable nmv2_rt_new_command_encoder(
    id<MTLCommandBuffer> commandBuffer,
    MTLAccelerationStructurePassDescriptor * _Nullable descriptor);

id<MTLBuffer> _Nullable nmv2_rt_accel_backing_buffer(id _Nullable accel);

NSArray<id<MTLAccelerationStructure>> * _Nullable nmv2_rt_accel_referenced_blases(id _Nullable accel);

id<MTLBuffer> _Nullable nmv2_rt_ift_backing_buffer(id _Nullable ift);

NSArray<id<MTLResource>> * _Nullable nmv2_rt_ift_referenced_resources(id _Nullable ift);

NS_ASSUME_NONNULL_END

#endif // NATIVEMETAL_NMV2_RAYTRACING_H
