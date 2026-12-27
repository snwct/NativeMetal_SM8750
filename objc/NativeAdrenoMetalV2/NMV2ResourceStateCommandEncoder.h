// SPDX-License-Identifier: BSD-2-Clause-Patent
#ifndef NM_V2_RESOURCE_STATE_COMMAND_ENCODER_H
#define NM_V2_RESOURCE_STATE_COMMAND_ENCODER_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>

#include "NativeMetalV2FFI.h"

#ifdef __cplusplus
#include <vector>
#endif

NS_ASSUME_NONNULL_BEGIN

// ============================================================================
// Sparse Heap Page Pool & Per-Resource Sparse Mapping State (M3-P2-1)
// ============================================================================

@interface NMV2SparseHeapPool : NSObject
@property(readonly) uint64_t pageSizeBytes;
@property(readonly) uint32_t totalPages;
@property(readonly) uint64_t usedBytes;
@property(readonly) uint64_t freeBytes;
@property(readonly) NmV2ResourceInfo heapResInfo;

- (nullable instancetype)initWithResourceInfo:(NmV2ResourceInfo)resInfo
                                pageSizeBytes:(uint64_t)pageSizeBytes;
- (BOOL)allocatePage:(uint32_t *)outPageIndex;
- (void)freePage:(uint32_t)pageIndex;
- (uint64_t)byteOffsetForPage:(uint32_t)pageIndex;
@end

@interface NMV2SparseTextureState : NSObject
@property(readonly, strong) NMV2SparseHeapPool *pool;
@property(readonly) MTLSparsePageSize sparsePageSize;
@property(readonly) uint64_t pageSizeBytes;
@property(readonly) MTLSize tileSize;
@property(readonly) NSUInteger firstMipmapInTail;
@property(readonly) NSUInteger tailSizeInBytes;
@property(readonly) uint32_t mipLevels;
@property(readonly) uint32_t slices;
@property(readonly) uint32_t width0;
@property(readonly) uint32_t height0;
@property(readonly) uint32_t depth0;
@property(readonly) uint32_t sampleCount;
@property(readonly) uint16_t nmPixelFormat;
@property(readonly) BOOL is3D;
@property(readonly) MTLTextureType textureType;
@property(readonly) MTLPixelFormat pixelFormat;
@property(readonly) NmV2LinearMipLayout mipLayout;

- (nullable instancetype)initWithPool:(NMV2SparseHeapPool *)pool
                       sparsePageSize:(MTLSparsePageSize)sparsePageSize
                           descriptor:(MTLTextureDescriptor *)desc
                        nmPixelFormat:(uint16_t)nmPixelFormat
                          sampleCount:(uint32_t)sampleCount
                            mipLayout:(const NmV2LinearMipLayout *)mipLayout
                            mipLevels:(uint32_t)mipLevels
                               slices:(uint32_t)slices
                             tileSize:(MTLSize)tileSize
                    firstMipmapInTail:(uint32_t)firstMipmapInTail
                      tailSizeInBytes:(uint64_t)tailSizeInBytes
                       highestBankBit:(uint32_t)highestBankBit
                          ubwcSwizzle:(uint32_t)ubwcSwizzle;

// Releases all currently mapped heap pages back to the sparse heap pool (called from NMV2Texture -dealloc).
- (void)releaseAllHeapPages;
@end

@interface NMV2SparseBufferState : NSObject
@property(readonly) MTLSparsePageSize sparsePageSize;
@property(readonly) uint64_t pageSizeBytes;
@property(readonly) uint64_t lengthBytes;

- (nullable instancetype)initWithSparsePageSize:(MTLSparsePageSize)sparsePageSize
                                    lengthBytes:(uint64_t)lengthBytes;
@end

// ============================================================================
// Bridge Callbacks Implemented Once in NativeAdrenoMetalV2.mm
// ============================================================================

NmV2Device * _Nullable nm_v2_get_ffi_device(id<MTLDevice> device);
BOOL nm_v2_cb_append_sparse_action(
    id<MTLCommandBuffer> cb,
    BOOL (^action)(NmV2Device * _Nullable ffiDev, NSError * _Nullable * _Nullable outErr));
BOOL nm_v2_cb_emit_sparse_cache_invalidate(id<MTLCommandBuffer> cb);
BOOL nm_v2_cb_copy_buffer_to_staging(id<MTLCommandBuffer> cb,
                                     id<MTLBuffer> srcBuf,
                                     uint64_t srcOff,
                                     uint64_t bytes,
                                     id<MTLBuffer> _Nullable * _Nonnull outStaging);
BOOL nm_v2_cb_sparse_fence_sync(id<MTLCommandBuffer> cb, id<MTLFence> fence, BOOL isUpdate);
BOOL nm_v2_texture_get_res_info(id<MTLTexture> tex, NmV2ResourceInfo *outRes);
NMV2SparseTextureState * _Nullable nm_v2_texture_get_sparse_state(id<MTLTexture> tex);
BOOL nm_v2_buffer_get_res_info(id<MTLBuffer> buf,
                               NmV2ResourceInfo * _Nullable outRes,
                               void * _Nullable * _Nullable outCpuPtr,
                               uint64_t * _Nullable outLength);
uint16_t nm_v2_map_pixel_format_for_sparse(MTLPixelFormat pf);
BOOL nm_v2_compute_sparse_3d_tiled63_layout(MTLTextureDescriptor *desc,
                                            uint16_t nmFmt,
                                            NSUInteger mips,
                                            NmV2LinearMipLayout *outLayout);

// ============================================================================
// Device-Level Sparse Queries & Layout Helpers
// ============================================================================

BOOL nmv2_device_supports_sparse(NmV2Device * _Nullable ffiDev);
BOOL nmv2_device_sparse_prr_active(NmV2Device * _Nullable ffiDev);
NSUInteger nmv2_sparse_page_size_bytes(MTLSparsePageSize sparsePageSize);
NSUInteger nmv2_sparse_page_size_bytes_or_default(MTLSparsePageSize sparsePageSize);
MTLSparsePageSize nmv2_sparse_effective_page_size(MTLSparsePageSize requested);

MTLSize nmv2_sparse_tile_size(MTLTextureType textureType,
                              MTLPixelFormat pixelFormat,
                              NSUInteger sampleCount,
                              MTLSparsePageSize sparsePageSize);

void nmv2_convert_sparse_pixel_regions(const MTLRegion *pixelRegions,
                                       MTLRegion *tileRegions,
                                       MTLSize tileSize,
                                       MTLSparseTextureRegionAlignmentMode mode,
                                       NSUInteger numRegions);

void nmv2_convert_sparse_tile_regions(const MTLRegion *tileRegions,
                                      MTLRegion *pixelRegions,
                                      MTLSize tileSize,
                                      NSUInteger numRegions);

// Computes Adreno TILE6_3 layout + Metal sparse mip-tail geometry for a sparse texture descriptor.
BOOL nmv2_sparse_plan_texture_layout(MTLTextureDescriptor *desc,
                                     MTLSparsePageSize sparsePageSize,
                                     uint16_t *outNmFmt,
                                     uint32_t *outEffSampleCount,
                                     NmV2LinearMipLayout *outMipLayout,
                                     MTLSize *outTileSize,
                                     uint32_t *outFirstMipmapInTail,
                                     uint64_t *outTailSizeInBytes,
                                     uint32_t *outLayerSizeBytes,
                                     uint32_t *outPitch0,
                                     uint64_t *outTotalBoBytes);

// Creates a sparse resource state command encoder attached to `cb`.
id<MTLResourceStateCommandEncoder> _Nullable nmv2_new_resource_state_encoder(
    id<MTLCommandBuffer> cb,
    MTLResourceStatePassDescriptor * _Nullable descriptor);

// Direct sparse buffer page bind/unbind helper (dstOffset & bytes must be 4 KiB-aligned;
// pass srcBuf == nil to unmap back to PRR zero/discard).
extern "C" __attribute__((visibility("default")))
BOOL nmv2_sparse_bind_buffer(id<MTLDevice> device,
                             id<MTLBuffer> sparseBuf,
                             uint64_t dstOffset,
                             uint64_t bytes,
                             id<MTLBuffer> _Nullable backingBuf,
                             uint64_t backingOffset);

#ifdef __cplusplus
// Pure deterministic Adreno TILE6_3 bank-swizzled 4 KiB macrotile offset calculator
// (matching Mesa fd6_tiled_memcpy.cc & tu_image.cc::tu_bind_sparse_image).
// Exposed for direct C++/ObjC unit testing.
struct NmV2SparseMacrotileRef {
    uint64_t dstOffset;      // 4 KiB-aligned byte offset inside the sparse texture BO
    uint32_t subPageIndex;   // 0..(pageSize/4096 - 1) canonical page index within the tile/tail
};

void nmv2_sparse_collect_tile_macrotiles(uint16_t nmPixelFormat,
                                         uint32_t width0,
                                         uint32_t height0,
                                         uint32_t depth0,
                                         uint32_t sampleCount,
                                         BOOL is3D,
                                         const NmV2LinearMipLayout &mipLayout,
                                         uint32_t mipLevel,
                                         uint32_t slice,
                                         MTLSize tileSize,
                                         uint32_t tx,
                                         uint32_t ty,
                                         uint32_t tz,
                                         uint32_t highestBankBit,
                                         uint32_t ubwcSwizzle,
                                         std::vector<NmV2SparseMacrotileRef> &outRefs);

void nmv2_sparse_collect_tail_macrotiles(uint16_t nmPixelFormat,
                                         uint32_t width0,
                                         uint32_t height0,
                                         uint32_t depth0,
                                         uint32_t sampleCount,
                                         BOOL is3D,
                                         const NmV2LinearMipLayout &mipLayout,
                                         uint32_t firstMipmapInTail,
                                         uint32_t mipLevels,
                                         uint32_t slice,
                                         uint32_t highestBankBit,
                                         uint32_t ubwcSwizzle,
                                         std::vector<NmV2SparseMacrotileRef> &outRefs);
#endif

NS_ASSUME_NONNULL_END

#endif // NM_V2_RESOURCE_STATE_COMMAND_ENCODER_H
