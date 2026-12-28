// SPDX-License-Identifier: BSD-2-Clause-Patent
#ifndef NATIVEMETAL_NMV2_METAL4_ENCODERS_H
#define NATIVEMETAL_NMV2_METAL4_ENCODERS_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

NS_ASSUME_NONNULL_BEGIN

API_AVAILABLE(macos(26.0))
@interface NMV2Metal4ComputeCommandEncoder : NSObject <MTL4ComputeCommandEncoder>
@end

API_AVAILABLE(macos(26.0))
@interface NMV2Metal4RenderCommandEncoder : NSObject <MTL4RenderCommandEncoder>
@end

API_AVAILABLE(macos(26.0))
@interface NMV2Metal4MachineLearningCommandEncoder : NSObject <MTL4MachineLearningCommandEncoder>
@end

// Translates an MTL4AccelerationStructureDescriptor (bufferAddress-based) into a
// standard MTLAccelerationStructureDescriptor for reuse by NMV2RayTracing.
MTLAccelerationStructureDescriptor * _Nullable nmv2_m4_translate_accel_descriptor(
    id<MTLDevice> device,
    MTL4AccelerationStructureDescriptor * _Nullable desc4);

NS_ASSUME_NONNULL_END

#pragma clang diagnostic pop

#endif // NATIVEMETAL_NMV2_METAL4_ENCODERS_H
