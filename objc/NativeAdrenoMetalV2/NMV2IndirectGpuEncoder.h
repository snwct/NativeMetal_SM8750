// SPDX-License-Identifier: BSD-2-Clause-Patent
#ifndef NATIVEMETAL_NMV2_INDIRECT_GPU_ENCODER_H
#define NATIVEMETAL_NMV2_INDIRECT_GPU_ENCODER_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>

NS_ASSUME_NONNULL_BEGIN

// ============================================================================
// G04: Indirect Command Encoder wrappers returned by
// `-[MTLDeviceSPI newIndirectRenderCommandEncoderWithBuffer:]` and
// `-[MTLDeviceSPI newIndirectComputeCommandEncoderWithBuffer:]`.
//
// Empirical macOS 27.3 Apple Metal behavior:
//   - Both SPI factories expect an `id<MTLIndirectCommandBuffer>` matching the
//     render or compute kind (passing `nil`, a plain `MTLBuffer`, or a
//     mismatched ICB kind returns `nil`).
//   - The returned encoder exposes subscript access (`objectAtIndexedSubscript:`
//     and `objectAtIndexSubscript:`) returning real `id<MTLIndirectRenderCommand>`
//     or `id<MTLIndirectComputeCommand>` handles backed by the ICB's canonical
//     `NMV2IcbRenderSlot` / `NMV2IcbComputeSlot` storage.
//   - GPU compute-shader encoding of ICBs (`metal::command_buffer`,
//     `air.*_render_command`, `air.*_compute_command`) is handled directly by
//     `cpp/air-to-nir/src/air_icb.inc` and `NMV2IndirectCommandBuffer.mm`.
// ============================================================================

@interface NMV2IndirectRenderGpuEncoder : NSObject
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device buffer:(nullable id)buffer;
@property (readonly, nullable) id<MTLDevice> device;
@property (copy, nullable) NSString *label;
@property (readonly, nullable) id<MTLIndirectCommandBuffer> indirectCommandBuffer;
@property (readonly) NSUInteger commandCount;
- (nullable id<MTLIndirectRenderCommand>)objectAtIndexedSubscript:(NSUInteger)index;
- (nullable id<MTLIndirectRenderCommand>)objectAtIndexSubscript:(NSUInteger)index;
- (void)endEncoding;
@end

@interface NMV2IndirectComputeGpuEncoder : NSObject
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device buffer:(nullable id)buffer;
@property (readonly, nullable) id<MTLDevice> device;
@property (copy, nullable) NSString *label;
@property (readonly, nullable) id<MTLIndirectCommandBuffer> indirectCommandBuffer;
@property (readonly) NSUInteger commandCount;
- (nullable id<MTLIndirectComputeCommand>)objectAtIndexedSubscript:(NSUInteger)index;
- (nullable id<MTLIndirectComputeCommand>)objectAtIndexSubscript:(NSUInteger)index;
- (void)endEncoding;
@end

// Device factory entry points (thin hooks from NativeAdrenoMetalV2.mm).
id _Nullable nmv2_new_indirect_render_gpu_encoder(id<MTLDevice> device, id _Nullable buffer);
id _Nullable nmv2_new_indirect_compute_gpu_encoder(id<MTLDevice> device, id _Nullable buffer);

NS_ASSUME_NONNULL_END

#endif // NATIVEMETAL_NMV2_INDIRECT_GPU_ENCODER_H
