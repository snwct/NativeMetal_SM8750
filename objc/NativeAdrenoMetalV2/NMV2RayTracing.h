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

@interface NMV2AccelerationStructure : NSObject <MTLAccelerationStructure>
@property(readonly, nullable) id<MTLBuffer> nmv2BackingBuffer;
@property(readonly, copy, nullable) NSArray<id<MTLAccelerationStructure>> *nmv2ReferencedBLASes;
@end

@interface NMV2IntersectionFunctionTable : NSObject <MTLIntersectionFunctionTable>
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

NS_ASSUME_NONNULL_END

#endif // NATIVEMETAL_NMV2_RAYTRACING_H
