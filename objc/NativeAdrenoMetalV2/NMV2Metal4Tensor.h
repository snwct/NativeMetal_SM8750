// SPDX-License-Identifier: BSD-2-Clause-Patent
#ifndef NATIVEMETAL_NMV2_METAL4_TENSOR_H
#define NATIVEMETAL_NMV2_METAL4_TENSOR_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

NS_ASSUME_NONNULL_BEGIN

#if defined(__MAC_27_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_27_0
typedef MTLTensorPlaneType NMV2TensorPlaneType;
#else
typedef NSInteger NMV2TensorPlaneType;
#endif

// ============================================================================
// GPU-Resident Tensor Descriptor ABI (288 bytes, little-endian, 64B aligned BO)
// Shared contract between NMV2Metal4Tensor.mm and cpp/air-to-nir/src/air_metal4_tensor.inc:
//   - tensor.gpuResourceID._impl == descBuf.gpuAddress
//   - Binding via MTL4ArgumentTable or Tier-2 ArgumentBuffer passes descBuf VA directly
//   - air.get_tensor_extents / air.get_tensor_strides / air.read_tensor / air.write_tensor
//     and mpp::tensor_ops::matmul2d read data_va, extents[d], and element strides[d].
//   - Serialized explicitly via nm::le (air_to_nir/le_codec.hpp).
// ============================================================================

struct NMV2TensorGpuDesc {
    uint64_t data_va;        // +0:   backing buffer gpuAddress + bufferOffset
    uint32_t rank;           // +8:   0..16
    uint32_t data_type;      // +12:  MTLTensorDataType raw enum value
    uint32_t elem_bytes;     // +16:  1, 2, or 4 bytes per storage unit
    uint32_t reserved0;      // +20:  bit0 = scales auxiliary plane present
    uint64_t byte_length;    // +24:  usable Data-plane byte span from data_va
    uint64_t extents[16];    // +32:  16 x u64 dimension sizes (extents[0] = innermost, unused = 1)
    uint64_t strides[16];    // +160: 16 x u64 ELEMENT strides (strides[0] = 1 for packed)
};
static_assert(sizeof(NMV2TensorGpuDesc) == 288u, "NMV2TensorGpuDesc ABI must stay 288 bytes");

// ============================================================================
// NMV2Metal4Tensor (<MTLTensor>)
// ============================================================================

@interface NMV2Metal4Tensor : NSObject <MTLTensor>
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             descriptor:(MTLTensorDescriptor *)descriptor
                                 buffer:(nullable id<MTLBuffer>)buffer
                           bufferOffset:(NSUInteger)bufferOffset
                           scalesBuffer:(nullable id<MTLBuffer>)scalesBuffer
                     scalesBufferOffset:(NSUInteger)scalesBufferOffset
                         hasAttachments:(BOOL)hasAttachments
                                  error:(NSError * _Nullable * _Nullable)error;
- (id<MTLBuffer>)nmv2DescriptorBuffer;
- (id<MTLBuffer>)nmv2DataBuffer;
- (NSUInteger)nmv2DataByteOffset;
- (nullable id<MTLBuffer>)nmv2ScalesBuffer;
- (NSUInteger)nmv2ScalesByteOffset;
- (uint32_t)nmv2ElementBytes;
- (uint32_t)nmv2ElementBits;
- (BOOL)nmv2HasScales;
- (void)nmv2GetEffectiveExtents:(uint64_t * _Nonnull)outExtents
                        strides:(uint64_t * _Nonnull)outStrides
                           rank:(NSUInteger * _Nonnull)outRank;
- (void)nmv2GetScalesExtents:(uint64_t * _Nonnull)outExtents
                     strides:(uint64_t * _Nonnull)outStrides
                        rank:(NSUInteger * _Nonnull)outRank;
@end

// Device & Buffer factory entrypoints
MTLSizeAndAlign nmv2_m4_tensor_size_and_align(MTLTensorDescriptor * _Nullable descriptor);

id<MTLTensor> _Nullable nmv2_m4_new_tensor(
    id<MTLDevice> device,
    MTLTensorDescriptor * _Nullable descriptor,
    NSError * _Nullable * _Nullable error);

id<MTLTensor> _Nullable nmv2_m4_new_tensor_from_buffer(
    id<MTLDevice> device,
    id<MTLBuffer> buffer,
    MTLTensorDescriptor * _Nullable descriptor,
    NSUInteger offset,
    NSError * _Nullable * _Nullable error);

id<MTLTensor> _Nullable nmv2_m4_new_tensor_with_attachments(
    id<MTLDevice> device,
    MTLTensorDescriptor * _Nullable descriptor,
    id _Nullable attachments,
    NSError * _Nullable * _Nullable error);

// Blit encoder helpers (called by NMV2BlitCommandEncoder & MTL4ComputeCommandEncoder)
BOOL nmv2_m4_blit_copy_tensor(
    id<MTLBlitCommandEncoder> blitEnc,
    id<MTLTensor> sourceTensor,
    MTLTensorExtents *sourceOrigin,
    MTLTensorExtents *sourceDimensions,
    id<MTLTensor> destinationTensor,
    MTLTensorExtents *destinationOrigin,
    MTLTensorExtents *destinationDimensions,
    NSError * _Nullable * _Nullable error);

BOOL nmv2_m4_blit_copy_tensor_plane(
    id<MTLBlitCommandEncoder> blitEnc,
    id<MTLTensor> sourceTensor,
    MTLTensorExtents *sourceOrigin,
    MTLTensorExtents *sourceDimensions,
    NSInteger sourcePlane,
    id<MTLTensor> destinationTensor,
    MTLTensorExtents *destinationOrigin,
    MTLTensorExtents *destinationDimensions,
    NSInteger destinationPlane,
    NSError * _Nullable * _Nullable error);

NS_ASSUME_NONNULL_END

#pragma clang diagnostic pop

#endif // NATIVEMETAL_NMV2_METAL4_TENSOR_H
