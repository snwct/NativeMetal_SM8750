// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "NMV2Metal4Tensor.h"
#import "NMV2Metal4Bridge.h"

#include <algorithm>
#include <cstring>
#include <mutex>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

namespace {

static constexpr NSUInteger kNMV2TensorDescBoBytes = 320u; // 288B rounded up to 64B cacheline
static constexpr NSUInteger kNMV2TensorAlignBytes  = 64u;

static NSError *nmv2_m4_tensor_error(MTLTensorError code, NSString *msg) {
    return [NSError errorWithDomain:@"MTLTensorDomain"
                               code:(NSInteger)code
                           userInfo:@{NSLocalizedDescriptionKey: msg ?: @"MTLTensor error"}];
}

// Returns element size in bytes for supported byte-addressable MTLTensorDataTypes,
// or 0 for unsupported / sub-byte data types.
static uint32_t nmv2_m4_tensor_elem_bytes(MTLTensorDataType dt) {
    switch (dt) {
        case MTLTensorDataTypeFloat32:
        case MTLTensorDataTypeInt32:
        case MTLTensorDataTypeUInt32:
            return 4u;
        case MTLTensorDataTypeFloat16:
        case MTLTensorDataTypeBFloat16:
        case MTLTensorDataTypeInt16:
        case MTLTensorDataTypeUInt16:
            return 2u;
        case MTLTensorDataTypeInt8:
        case MTLTensorDataTypeUInt8:
            return 1u;
#if defined(__MAC_27_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_27_0
        case MTLTensorDataTypeMetalFloat8E5M2:
        case MTLTensorDataTypeMetalFloat8E4M3:
            return 1u;
#endif
        default:
            return 0u;
    }
}

struct NMV2TensorLayout {
    NSUInteger rank = 0u;
    uint32_t elemBytes = 0u;
    uint64_t extents[MTL_TENSOR_MAX_RANK] = {};
    uint64_t strides[MTL_TENSOR_MAX_RANK] = {}; // in elements
    uint64_t requiredBytes = 0ULL;
    BOOL explicitStrides = NO;
};

static BOOL nmv2_m4_compute_tensor_layout(MTLTensorDescriptor * _Nullable desc,
                                          BOOL allowExplicitStrides,
                                          NMV2TensorLayout &out,
                                          NSError * _Nullable * _Nullable error) {
    out = NMV2TensorLayout{};
    if (!desc) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"MTLTensorDescriptor is nil");
        return NO;
    }
    const uint32_t eb = nmv2_m4_tensor_elem_bytes(desc.dataType);
    if (eb == 0u) {
        if (error) {
            *error = nmv2_m4_tensor_error(
                MTLTensorErrorInvalidDescriptor,
                [NSString stringWithFormat:@"unsupported MTLTensorDataType (%ld)", (long)desc.dataType]);
        }
        return NO;
    }
#if defined(__MAC_27_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_27_0
    if ([desc respondsToSelector:@selector(auxiliaryPlanes)] && desc.auxiliaryPlanes != nil) {
        if ([desc.auxiliaryPlanes descriptorForPlane:MTLTensorPlaneTypeScales] != nil) {
            if (error) {
                *error = nmv2_m4_tensor_error(
                    MTLTensorErrorInvalidDescriptor,
                    @"multi-plane auxiliary scale tensors (macOS 27.0) are not supported");
            }
            return NO;
        }
    }
#endif
    MTLTensorExtents *dims = desc.dimensions;
    if (!dims || dims.rank > MTL_TENSOR_MAX_RANK) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"invalid tensor dimensions");
        return NO;
    }
    out.rank = dims.rank;
    out.elemBytes = eb;

    for (NSUInteger i = 0; i < MTL_TENSOR_MAX_RANK; ++i) {
        out.extents[i] = 1ULL;
        out.strides[i] = 1ULL;
    }

    if (out.rank == 0u) {
        // Rank-0 scalar tensor: 1 element.
        if (desc.strides && desc.strides.rank != 0u) {
            if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"rank-0 tensor cannot have non-empty strides");
            return NO;
        }
        out.requiredBytes = eb;
        return YES;
    }

    for (NSUInteger d = 0; d < out.rank; ++d) {
        const NSInteger ext = [dims extentAtDimensionIndex:d];
        if (ext <= 0) {
            if (error) {
                *error = nmv2_m4_tensor_error(
                    MTLTensorErrorInvalidDescriptor,
                    [NSString stringWithFormat:@"tensor extent[%lu] (%ld) must be > 0",
                                               (unsigned long)d, (long)ext]);
            }
            return NO;
        }
        out.extents[d] = (uint64_t)ext;
    }

    MTLTensorExtents *userStrides = desc.strides;
    if (userStrides && !allowExplicitStrides) {
        // Per MTLTensor.h, standalone device-allocated tensors ignore/reject explicit strides if mismatched;
        // accept nil or packed-compatible strides, otherwise reject with InvalidDescriptor.
        if (userStrides.rank != out.rank) {
            if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"strides rank must match dimensions rank");
            return NO;
        }
    }

    if (userStrides) {
        if (userStrides.rank != out.rank) {
            if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"strides rank must match dimensions rank");
            return NO;
        }
        out.explicitStrides = YES;
        uint64_t minNext = 1ULL;
        for (NSUInteger d = 0; d < out.rank; ++d) {
            const NSInteger st = [userStrides extentAtDimensionIndex:d];
            if (d == 0u && st != 1) {
                if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"tensor strides[0] must be 1");
                return NO;
            }
            if (st < (NSInteger)minNext) {
                if (error) {
                    *error = nmv2_m4_tensor_error(
                        MTLTensorErrorInvalidDescriptor,
                        [NSString stringWithFormat:@"tensor strides[%lu] (%ld) violates monotonicity (need >= %llu)",
                                                   (unsigned long)d, (long)st, (unsigned long long)minNext]);
                }
                return NO;
            }
            out.strides[d] = (uint64_t)st;
            if (out.extents[d] > UINT64_MAX / out.strides[d]) {
                if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"tensor stride overflow");
                return NO;
            }
            minNext = out.strides[d] * out.extents[d];
        }
    } else {
        uint64_t cur = 1ULL;
        for (NSUInteger d = 0; d < out.rank; ++d) {
            out.strides[d] = cur;
            if (out.extents[d] > UINT64_MAX / cur) {
                if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"tensor size overflow");
                return NO;
            }
            cur *= out.extents[d];
        }
    }

    // Last element index = sum_{d=0..rank-1} (extents[d] - 1) * strides[d]; total elements = last + 1.
    uint64_t lastElem = 0ULL;
    for (NSUInteger d = 0; d < out.rank; ++d) {
        const uint64_t span = (out.extents[d] - 1ULL) * out.strides[d];
        if (span > UINT64_MAX - lastElem) {
            if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"tensor byte extent overflow");
            return NO;
        }
        lastElem += span;
    }
    const uint64_t totalElems = lastElem + 1ULL;
    if (totalElems > UINT64_MAX / (uint64_t)eb) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"tensor byte length overflow");
        return NO;
    }
    out.requiredBytes = totalElems * (uint64_t)eb;
    return YES;
}

static uint64_t nmv2_align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

// Generic N-D strided CPU copy helper (rank 0..16).
static void nmv2_m4_copy_nd_cpu(
    uint8_t *dstBase,
    const uint8_t *srcBase,
    NSUInteger rank,
    uint32_t elemBytes,
    const uint64_t *dims,
    const uint64_t *dstOrigin,
    const uint64_t *dstStrides,
    const uint64_t *srcOrigin,
    const uint64_t *srcStrides) {
    if (rank == 0u) {
        std::memcpy(dstBase, srcBase, elemBytes);
        return;
    }
    for (NSUInteger d = 0; d < rank; ++d) {
        if (dims[d] == 0ULL) return;
    }
    const size_t rowBytes = (size_t)(dims[0] * (uint64_t)elemBytes);
    const BOOL innermostContig = (dstStrides[0] == 1ULL && srcStrides[0] == 1ULL);

    uint64_t coord[MTL_TENSOR_MAX_RANK] = {};
    for (;;) {
        uint64_t dstElem = dstOrigin[0];
        uint64_t srcElem = srcOrigin[0];
        for (NSUInteger d = 1u; d < rank; ++d) {
            dstElem += (dstOrigin[d] + coord[d]) * dstStrides[d];
            srcElem += (srcOrigin[d] + coord[d]) * srcStrides[d];
        }
        if (innermostContig) {
            std::memcpy(dstBase + dstElem * elemBytes,
                        srcBase + srcElem * elemBytes,
                        rowBytes);
        } else {
            for (uint64_t x = 0; x < dims[0]; ++x) {
                std::memcpy(dstBase + (dstElem + x * dstStrides[0]) * elemBytes,
                            srcBase + (srcElem + x * srcStrides[0]) * elemBytes,
                            elemBytes);
            }
        }
        // Increment multi-index across dims 1..rank-1
        NSUInteger d = 1u;
        while (d < rank) {
            coord[d] += 1ULL;
            if (coord[d] < dims[d]) break;
            coord[d] = 0ULL;
            ++d;
        }
        if (d >= rank) break;
    }
}

} // namespace

// ============================================================================
// NMV2Metal4Tensor (<MTLTensor>)
// ============================================================================

@implementation NMV2Metal4Tensor {
@private
    std::mutex _mu;
    __weak id<MTLDevice> _device;
    NSString *_label;
    id<MTLBuffer> _dataBuffer;
    id<MTLBuffer> _descBuffer;
    NSUInteger _dataByteOffset;
    BOOL _isBufferBacked;
    MTLTensorExtents *_dimensions;
    MTLTensorExtents *_exposedStrides;
    MTLTensorDataType _dataType;
    MTLTensorUsage _usage;
    MTLStorageMode _storageMode;
    MTLCPUCacheMode _cpuCacheMode;
    MTLHazardTrackingMode _hazardTrackingMode;
    MTLResourceOptions _resourceOptions;
    uint32_t _elemBytes;
    NSUInteger _rank;
    uint64_t _extents[MTL_TENSOR_MAX_RANK];
    uint64_t _strides[MTL_TENSOR_MAX_RANK];
    uint64_t _descGpuVa;
}

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             descriptor:(MTLTensorDescriptor *)descriptor
                                 buffer:(nullable id<MTLBuffer>)buffer
                           bufferOffset:(NSUInteger)bufferOffset
                                  error:(NSError * _Nullable * _Nullable)error {
    if (!device) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInternalError, @"device is nil");
        return nil;
    }
    NMV2TensorLayout layout{};
    if (!nmv2_m4_compute_tensor_layout(descriptor, buffer != nil, layout, error)) {
        return nil;
    }

    id<MTLBuffer> dataBuf = nil;
    NSUInteger dataOff = 0u;
    BOOL isBufBacked = (buffer != nil);

    if (buffer) {
        if ((bufferOffset % layout.elemBytes) != 0u) {
            if (error) {
                *error = nmv2_m4_tensor_error(
                    MTLTensorErrorInvalidDescriptor,
                    [NSString stringWithFormat:@"tensor buffer offset (%lu) not aligned to element size (%u)",
                                               (unsigned long)bufferOffset, layout.elemBytes]);
            }
            return nil;
        }
        if (bufferOffset > buffer.length || layout.requiredBytes > (uint64_t)(buffer.length - bufferOffset)) {
            if (error) {
                *error = nmv2_m4_tensor_error(
                    MTLTensorErrorInvalidDescriptor,
                    [NSString stringWithFormat:@"buffer too small (%luB) for tensor at offset %lu requiring %lluB",
                                               (unsigned long)buffer.length,
                                               (unsigned long)bufferOffset,
                                               (unsigned long long)layout.requiredBytes]);
            }
            return nil;
        }
        dataBuf = buffer;
        dataOff = bufferOffset;
    } else {
        const uint64_t allocBytes = std::max<uint64_t>(
            nmv2_align_up_u64(layout.requiredBytes, kNMV2TensorAlignBytes),
            kNMV2TensorAlignBytes);
        MTLResourceOptions bufOpts = descriptor.resourceOptions;
        if (descriptor.storageMode == MTLStorageModePrivate) {
            bufOpts = (bufOpts & ~MTLResourceStorageModeMask) | MTLResourceStorageModePrivate;
        } else {
            bufOpts = (bufOpts & ~MTLResourceStorageModeMask) | MTLResourceStorageModeShared;
        }
        dataBuf = [device newBufferWithLength:(NSUInteger)allocBytes options:bufOpts];
        if (!dataBuf) {
            if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInternalError, @"failed to allocate tensor data buffer");
            return nil;
        }
        dataOff = 0u;
    }

    // Allocate 320-byte shared GPU descriptor BO so gpuResourceID._impl == descBuf.gpuAddress.
    id<MTLBuffer> descBuf = [device newBufferWithLength:kNMV2TensorDescBoBytes
                                                options:MTLResourceStorageModeShared];
    if (!descBuf || !descBuf.contents || descBuf.gpuAddress == 0ULL) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInternalError, @"failed to allocate tensor GPU descriptor buffer");
        return nil;
    }

    NMV2TensorGpuDesc gpuDesc{};
    gpuDesc.data_va = dataBuf.gpuAddress + (uint64_t)dataOff;
    gpuDesc.rank = (uint32_t)layout.rank;
    gpuDesc.data_type = (uint32_t)descriptor.dataType;
    gpuDesc.elem_bytes = layout.elemBytes;
    gpuDesc.reserved0 = 0u;
    gpuDesc.byte_length = (uint64_t)(dataBuf.length - dataOff);
    for (NSUInteger i = 0; i < MTL_TENSOR_MAX_RANK; ++i) {
        gpuDesc.extents[i] = layout.extents[i];
        gpuDesc.strides[i] = layout.strides[i];
    }
    std::memset(descBuf.contents, 0, kNMV2TensorDescBoBytes);
    std::memcpy(descBuf.contents, &gpuDesc, sizeof(gpuDesc));

    self = [super init];
    if (!self) return nil;
    _device = device;
    _dataBuffer = dataBuf;
    _descBuffer = descBuf;
    _dataByteOffset = dataOff;
    _isBufferBacked = isBufBacked;
    _dimensions = [descriptor.dimensions copy];
    if (isBufBacked) {
        if (descriptor.strides) {
            _exposedStrides = [descriptor.strides copy];
        } else {
            NSInteger sVals[MTL_TENSOR_MAX_RANK]{};
            for (NSUInteger i = 0; i < layout.rank; ++i) sVals[i] = (NSInteger)layout.strides[i];
            _exposedStrides = [[MTLTensorExtents alloc] initWithRank:layout.rank
                                                              values:(layout.rank > 0u ? sVals : nullptr)];
        }
    } else {
        _exposedStrides = nil;
    }
    _dataType = descriptor.dataType;
    _usage = descriptor.usage;
    _storageMode = dataBuf.storageMode;
    _cpuCacheMode = dataBuf.cpuCacheMode;
    _hazardTrackingMode = dataBuf.hazardTrackingMode;
    _resourceOptions = dataBuf.resourceOptions;
    _elemBytes = layout.elemBytes;
    _rank = layout.rank;
    std::memcpy(_extents, layout.extents, sizeof(_extents));
    std::memcpy(_strides, layout.strides, sizeof(_strides));
    _descGpuVa = descBuf.gpuAddress;
    nm_v2_m4_register_resource_id(_descGpuVa, self);
    return self;
}

- (void)dealloc {
    if (_descGpuVa != 0ULL) {
        nm_v2_m4_unregister_resource_id(_descGpuVa);
        _descGpuVa = 0ULL;
    }
}

// --- Internal Accessors ---

- (id<MTLBuffer>)nmv2DescriptorBuffer { return _descBuffer; }
- (id<MTLBuffer>)nmv2DataBuffer { return _dataBuffer; }
- (NSUInteger)nmv2DataByteOffset { return _dataByteOffset; }
- (uint32_t)nmv2ElementBytes { return _elemBytes; }

- (void)nmv2GetEffectiveExtents:(uint64_t * _Nonnull)outExtents
                        strides:(uint64_t * _Nonnull)outStrides
                           rank:(NSUInteger * _Nonnull)outRank {
    if (outRank) *outRank = _rank;
    if (outExtents) std::memcpy(outExtents, _extents, sizeof(_extents));
    if (outStrides) std::memcpy(outStrides, _strides, sizeof(_strides));
}

// --- MTLResource ---

- (NSString *)label {
    std::lock_guard<std::mutex> lock(_mu);
    return _label;
}

- (void)setLabel:(NSString *)label {
    std::lock_guard<std::mutex> lock(_mu);
    _label = label ? [label copy] : nil;
    if (!_isBufferBacked) _dataBuffer.label = _label;
}

- (id<MTLDevice>)device { return _device; }
- (MTLCPUCacheMode)cpuCacheMode { return _cpuCacheMode; }
- (MTLStorageMode)storageMode { return _storageMode; }
- (MTLHazardTrackingMode)hazardTrackingMode { return _hazardTrackingMode; }
- (MTLResourceOptions)resourceOptions { return _resourceOptions; }
- (id<MTLHeap>)heap { return _dataBuffer.heap; }
- (NSUInteger)heapOffset { return _isBufferBacked ? (_dataBuffer.heapOffset + _dataByteOffset) : _dataBuffer.heapOffset; }
- (NSUInteger)allocatedSize { return _dataBuffer.allocatedSize; }

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    return [_dataBuffer setPurgeableState:state];
}

- (void)makeAliasable { [_dataBuffer makeAliasable]; }
- (BOOL)isAliasable { return [_dataBuffer isAliasable]; }

- (kern_return_t)setOwnerWithIdentity:(task_id_token_t)task_id_token {
    return [_dataBuffer setOwnerWithIdentity:task_id_token];
}

// --- MTLTensor ---

- (MTLResourceID)gpuResourceID {
    return MTLResourceID{_descGpuVa};
}

- (id<MTLBuffer>)buffer {
    return _isBufferBacked ? _dataBuffer : nil;
}

- (NSUInteger)bufferOffset {
    return _isBufferBacked ? _dataByteOffset : 0u;
}

- (MTLTensorExtents *)strides {
    return _exposedStrides;
}

- (MTLTensorExtents *)dimensions {
    return _dimensions;
}

- (MTLTensorDataType)dataType {
    return _dataType;
}

- (MTLTensorUsage)usage {
    return _usage;
}

#if defined(__MAC_27_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_27_0
- (NSArray<id<MTLTensorAuxiliaryPlane>> *)auxiliaryPlanes {
    return @[];
}
#endif

- (BOOL)_validateSliceOrigin:(MTLTensorExtents *)origin
             sliceDimensions:(MTLTensorExtents *)dims
                 userStrides:(MTLTensorExtents *)strides
                   outOrigin:(uint64_t *)outOrigin
                     outDims:(uint64_t *)outDims
                  outStrides:(uint64_t *)outStrides {
    if (!origin || !dims || !strides) return NO;
    if (origin.rank != _rank || dims.rank != _rank || strides.rank != _rank) return NO;
    for (NSUInteger d = 0; d < _rank; ++d) {
        const NSInteger o = [origin extentAtDimensionIndex:d];
        const NSInteger s = [dims extentAtDimensionIndex:d];
        const NSInteger st = [strides extentAtDimensionIndex:d];
        if (o < 0 || s < 0 || st < 0) return NO;
        if ((uint64_t)o > _extents[d] || (uint64_t)s > _extents[d] - (uint64_t)o) return NO;
        outOrigin[d] = (uint64_t)o;
        outDims[d] = (uint64_t)s;
        outStrides[d] = (uint64_t)st;
    }
    return YES;
}

- (void)replaceSliceOrigin:(MTLTensorExtents *)sliceOrigin
           sliceDimensions:(MTLTensorExtents *)sliceDimensions
                 withBytes:(const void *)bytes
                   strides:(MTLTensorExtents *)strides {
    if (!bytes || _storageMode == MTLStorageModePrivate) return;
    uint8_t *dstPtr = (uint8_t *)_dataBuffer.contents;
    if (!dstPtr) return;
    uint64_t orig[MTL_TENSOR_MAX_RANK] = {};
    uint64_t dims[MTL_TENSOR_MAX_RANK] = {};
    uint64_t srcStr[MTL_TENSOR_MAX_RANK] = {};
    uint64_t zeroOrig[MTL_TENSOR_MAX_RANK] = {};
    if (![self _validateSliceOrigin:sliceOrigin
                    sliceDimensions:sliceDimensions
                        userStrides:strides
                          outOrigin:orig
                            outDims:dims
                         outStrides:srcStr]) {
        return;
    }
    nmv2_m4_copy_nd_cpu(dstPtr + _dataByteOffset,
                        (const uint8_t *)bytes,
                        _rank, _elemBytes, dims,
                        orig, _strides,
                        zeroOrig, srcStr);
}

- (void)getBytes:(void *)bytes
         strides:(MTLTensorExtents *)strides
 fromSliceOrigin:(MTLTensorExtents *)sliceOrigin
 sliceDimensions:(MTLTensorExtents *)sliceDimensions {
    if (!bytes || _storageMode == MTLStorageModePrivate) return;
    const uint8_t *srcPtr = (const uint8_t *)_dataBuffer.contents;
    if (!srcPtr) return;
    uint64_t orig[MTL_TENSOR_MAX_RANK] = {};
    uint64_t dims[MTL_TENSOR_MAX_RANK] = {};
    uint64_t dstStr[MTL_TENSOR_MAX_RANK] = {};
    uint64_t zeroOrig[MTL_TENSOR_MAX_RANK] = {};
    if (![self _validateSliceOrigin:sliceOrigin
                    sliceDimensions:sliceDimensions
                        userStrides:strides
                          outOrigin:orig
                            outDims:dims
                         outStrides:dstStr]) {
        return;
    }
    nmv2_m4_copy_nd_cpu((uint8_t *)bytes,
                        srcPtr + _dataByteOffset,
                        _rank, _elemBytes, dims,
                        zeroOrig, dstStr,
                        orig, _strides);
}

#if defined(__MAC_27_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_27_0
- (void)getBytes:(void *)bytes
         strides:(MTLTensorExtents *)strides
 fromSliceOrigin:(MTLTensorExtents *)sliceOrigin
 sliceDimensions:(MTLTensorExtents *)sliceDimensions
           plane:(MTLTensorPlaneType)plane {
    if (plane != MTLTensorPlaneTypeData) return;
    [self getBytes:bytes strides:strides fromSliceOrigin:sliceOrigin sliceDimensions:sliceDimensions];
}

- (void)replaceSliceOrigin:(MTLTensorExtents *)sliceOrigin
           sliceDimensions:(MTLTensorExtents *)sliceDimensions
                     plane:(MTLTensorPlaneType)plane
                 withBytes:(const void *)bytes
                   strides:(MTLTensorExtents *)strides {
    if (plane != MTLTensorPlaneTypeData) return;
    [self replaceSliceOrigin:sliceOrigin sliceDimensions:sliceDimensions withBytes:bytes strides:strides];
}
#endif

@end

// ============================================================================
// GPU Blit Tensor Copy (100% GPU-Side, Works on Shared & Private Tensors)
// ============================================================================

BOOL nmv2_m4_blit_copy_tensor(
    id<MTLBlitCommandEncoder> blitEnc,
    id<MTLTensor> sourceTensor,
    MTLTensorExtents *sourceOrigin,
    MTLTensorExtents *sourceDimensions,
    id<MTLTensor> destinationTensor,
    MTLTensorExtents *destinationOrigin,
    MTLTensorExtents *destinationDimensions,
    NSError * _Nullable * _Nullable error) {
    if (!blitEnc ||
        ![(id)sourceTensor isKindOfClass:[NMV2Metal4Tensor class]] ||
        ![(id)destinationTensor isKindOfClass:[NMV2Metal4Tensor class]]) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"invalid tensor for copy");
        return NO;
    }
    NMV2Metal4Tensor *src = (NMV2Metal4Tensor *)sourceTensor;
    NMV2Metal4Tensor *dst = (NMV2Metal4Tensor *)destinationTensor;
    if (src.dataType != dst.dataType) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"copyFromTensor dataType mismatch");
        return NO;
    }

    NSUInteger srcRank = 0u, dstRank = 0u;
    uint64_t srcExt[MTL_TENSOR_MAX_RANK]{}, srcStr[MTL_TENSOR_MAX_RANK]{};
    uint64_t dstExt[MTL_TENSOR_MAX_RANK]{}, dstStr[MTL_TENSOR_MAX_RANK]{};
    [src nmv2GetEffectiveExtents:srcExt strides:srcStr rank:&srcRank];
    [dst nmv2GetEffectiveExtents:dstExt strides:dstStr rank:&dstRank];
    if (!sourceOrigin || !sourceDimensions || !destinationOrigin || !destinationDimensions ||
        sourceOrigin.rank != srcRank || sourceDimensions.rank != srcRank ||
        destinationOrigin.rank != dstRank || destinationDimensions.rank != dstRank) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"copyFromTensor rank mismatch");
        return NO;
    }

    const uint32_t eb = [src nmv2ElementBytes];
    uint64_t sOrig[MTL_TENSOR_MAX_RANK]{}, sDims[MTL_TENSOR_MAX_RANK]{};
    uint64_t dOrig[MTL_TENSOR_MAX_RANK]{}, dDims[MTL_TENSOR_MAX_RANK]{};
    uint64_t sElems = 1ULL, dElems = 1ULL;
    for (NSUInteger d = 0; d < srcRank; ++d) {
        const NSInteger o = [sourceOrigin extentAtDimensionIndex:d];
        const NSInteger s = [sourceDimensions extentAtDimensionIndex:d];
        if (o < 0 || s < 0 || (uint64_t)o > srcExt[d] || (uint64_t)s > srcExt[d] - (uint64_t)o) {
            if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"source tensor slice out of bounds");
            return NO;
        }
        sOrig[d] = (uint64_t)o;
        sDims[d] = (uint64_t)s;
        sElems *= sDims[d];
    }
    for (NSUInteger d = 0; d < dstRank; ++d) {
        const NSInteger o = [destinationOrigin extentAtDimensionIndex:d];
        const NSInteger s = [destinationDimensions extentAtDimensionIndex:d];
        if (o < 0 || s < 0 || (uint64_t)o > dstExt[d] || (uint64_t)s > dstExt[d] - (uint64_t)o) {
            if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"destination tensor slice out of bounds");
            return NO;
        }
        dOrig[d] = (uint64_t)o;
        dDims[d] = (uint64_t)s;
        dElems *= dDims[d];
    }
    if (sElems != dElems) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"copyFromTensor element count mismatch");
        return NO;
    }
    if (sElems == 0ULL) return YES;

    id<MTLBuffer> srcBuf = [src nmv2DataBuffer];
    id<MTLBuffer> dstBuf = [dst nmv2DataBuffer];
    const uint64_t srcBase = [src nmv2DataByteOffset];
    const uint64_t dstBase = [dst nmv2DataByteOffset];

    // Check if both source and destination slices are completely contiguous in memory (single GPU blit!).
    auto isContigSlice = [](NSUInteger rank, const uint64_t *dims, const uint64_t *strides) -> BOOL {
        uint64_t expected = 1ULL;
        for (NSUInteger d = 0; d < rank; ++d) {
            if (dims[d] > 1ULL && strides[d] != expected) return NO;
            expected *= dims[d];
        }
        return YES;
    };
    auto linearOffset = [](NSUInteger rank, const uint64_t *orig, const uint64_t *strides) -> uint64_t {
        uint64_t off = 0ULL;
        for (NSUInteger d = 0; d < rank; ++d) off += orig[d] * strides[d];
        return off;
    };

    if (isContigSlice(srcRank, sDims, srcStr) && isContigSlice(dstRank, dDims, dstStr)) {
        const uint64_t sOff = srcBase + linearOffset(srcRank, sOrig, srcStr) * (uint64_t)eb;
        const uint64_t dOff = dstBase + linearOffset(dstRank, dOrig, dstStr) * (uint64_t)eb;
        [blitEnc copyFromBuffer:srcBuf
                   sourceOffset:(NSUInteger)sOff
                       toBuffer:dstBuf
              destinationOffset:(NSUInteger)dOff
                           size:(NSUInteger)(sElems * (uint64_t)eb)];
        return YES;
    }

    // General N-D strided GPU copy: same-shape fast path decomposes into contiguous innermost rows
    // (strides[0] == 1 is guaranteed by Metal, so each row is 1 contiguous GPU copyFromBuffer!).
    if (srcRank == dstRank && srcRank >= 1u) {
        BOOL sameDims = YES;
        for (NSUInteger d = 0; d < srcRank; ++d) {
            if (sDims[d] != dDims[d]) { sameDims = NO; break; }
        }
        if (sameDims && srcStr[0] == 1ULL && dstStr[0] == 1ULL) {
            const NSUInteger rowBytes = (NSUInteger)(sDims[0] * (uint64_t)eb);
            uint64_t coord[MTL_TENSOR_MAX_RANK] = {};
            for (;;) {
                uint64_t se = sOrig[0], de = dOrig[0];
                for (NSUInteger d = 1u; d < srcRank; ++d) {
                    se += (sOrig[d] + coord[d]) * srcStr[d];
                    de += (dOrig[d] + coord[d]) * dstStr[d];
                }
                [blitEnc copyFromBuffer:srcBuf
                           sourceOffset:(NSUInteger)(srcBase + se * (uint64_t)eb)
                               toBuffer:dstBuf
                      destinationOffset:(NSUInteger)(dstBase + de * (uint64_t)eb)
                                   size:rowBytes];
                NSUInteger d = 1u;
                while (d < srcRank) {
                    coord[d] += 1ULL;
                    if (coord[d] < sDims[d]) break;
                    coord[d] = 0ULL;
                    ++d;
                }
                if (d >= srcRank) break;
            }
            return YES;
        }
    }

    // Reshape between different ranks/shapes when non-contiguous: walk linear element index in chunks.
    uint64_t sCoord[MTL_TENSOR_MAX_RANK] = {};
    uint64_t dCoord[MTL_TENSOR_MAX_RANK] = {};
    uint64_t remaining = sElems;
    while (remaining > 0ULL) {
        const uint64_t sRun = (srcRank > 0u && srcStr[0] == 1ULL) ? (sDims[0] - sCoord[0]) : 1ULL;
        const uint64_t dRun = (dstRank > 0u && dstStr[0] == 1ULL) ? (dDims[0] - dCoord[0]) : 1ULL;
        const uint64_t step = std::min(remaining, std::min(sRun, dRun));
        uint64_t se = 0ULL, de = 0ULL;
        for (NSUInteger d = 0; d < srcRank; ++d) se += (sOrig[d] + sCoord[d]) * srcStr[d];
        for (NSUInteger d = 0; d < dstRank; ++d) de += (dOrig[d] + dCoord[d]) * dstStr[d];
        [blitEnc copyFromBuffer:srcBuf
                   sourceOffset:(NSUInteger)(srcBase + se * (uint64_t)eb)
                       toBuffer:dstBuf
              destinationOffset:(NSUInteger)(dstBase + de * (uint64_t)eb)
                           size:(NSUInteger)(step * (uint64_t)eb)];
        auto advance = [](NSUInteger rank, uint64_t *c, const uint64_t *dims, uint64_t n) {
            uint64_t carry = n;
            for (NSUInteger d = 0; d < rank && carry > 0ULL; ++d) {
                uint64_t v = c[d] + carry;
                c[d] = v % dims[d];
                carry = v / dims[d];
            }
        };
        advance(srcRank, sCoord, sDims, step);
        advance(dstRank, dCoord, dDims, step);
        remaining -= step;
    }
    return YES;
}

// ============================================================================
// Strong Bridge & Device/Buffer Factory Entrypoints (NMV2Metal4Bridge.h)
// ============================================================================

id<MTLBuffer> _Nullable nm_v2_m4_tensor_descriptor_buffer(id _Nullable obj) {
    if ([obj isKindOfClass:[NMV2Metal4Tensor class]]) {
        return [(NMV2Metal4Tensor *)obj nmv2DescriptorBuffer];
    }
    return nil;
}

id<MTLBuffer> _Nullable nm_v2_m4_tensor_data_buffer(id _Nullable obj) {
    if ([obj isKindOfClass:[NMV2Metal4Tensor class]]) {
        return [(NMV2Metal4Tensor *)obj nmv2DataBuffer];
    }
    return nil;
}

BOOL nm_v2_m4_encode_copy_tensor(id<MTLCommandBuffer> cb,
                                 id<MTLTensor> sourceTensor,
                                 MTLTensorExtents *sourceOrigin,
                                 MTLTensorExtents *sourceDimensions,
                                 id<MTLTensor> destinationTensor,
                                 MTLTensorExtents *destinationOrigin,
                                 MTLTensorExtents *destinationDimensions,
                                 NSError * _Nullable * _Nullable error) {
    if (!cb) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInternalError, @"command buffer is nil");
        return NO;
    }
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    if (!be) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInternalError, @"failed to create blit encoder");
        return NO;
    }
    const BOOL ok = nmv2_m4_blit_copy_tensor(be, sourceTensor, sourceOrigin, sourceDimensions,
                                             destinationTensor, destinationOrigin, destinationDimensions, error);
    [be endEncoding];
    return ok;
}

MTLSizeAndAlign nmv2_m4_tensor_size_and_align(MTLTensorDescriptor * _Nullable descriptor) {
    NMV2TensorLayout layout{};
    if (!nmv2_m4_compute_tensor_layout(descriptor, YES, layout, nil)) {
        return MTLSizeAndAlign{0u, 0u};
    }
    const uint64_t sz = std::max<uint64_t>(
        nmv2_align_up_u64(layout.requiredBytes, kNMV2TensorAlignBytes),
        kNMV2TensorAlignBytes);
    return MTLSizeAndAlign{(NSUInteger)sz, kNMV2TensorAlignBytes};
}

id<MTLTensor> _Nullable nmv2_m4_new_tensor(
    id<MTLDevice> device,
    MTLTensorDescriptor * _Nullable descriptor,
    NSError * _Nullable * _Nullable error) {
    if (!descriptor) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"MTLTensorDescriptor is nil");
        return nil;
    }
    return [[NMV2Metal4Tensor alloc] initWithDevice:device
                                         descriptor:descriptor
                                             buffer:nil
                                       bufferOffset:0u
                                              error:error];
}

id<MTLTensor> _Nullable nmv2_m4_new_tensor_from_buffer(
    id<MTLDevice> device,
    id<MTLBuffer> buffer,
    MTLTensorDescriptor * _Nullable descriptor,
    NSUInteger offset,
    NSError * _Nullable * _Nullable error) {
    if (!descriptor || !buffer) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"descriptor or buffer is nil");
        return nil;
    }
    return [[NMV2Metal4Tensor alloc] initWithDevice:device
                                         descriptor:descriptor
                                             buffer:buffer
                                       bufferOffset:offset
                                              error:error];
}

#pragma clang diagnostic pop
