// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "NMV2Metal4Tensor.h"
#import "NMV2Metal4Bridge.h"
#import <objc/message.h>
#import <objc/runtime.h>

#if __has_include("air_to_nir/le_codec.hpp")
#include "air_to_nir/le_codec.hpp"
#else
#include "../../cpp/air-to-nir/include/air_to_nir/le_codec.hpp"
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

namespace {

static constexpr NSUInteger kNMV2TensorDescBoBytes     = 320u; // 288B rounded up to 64B cacheline
static constexpr NSUInteger kNMV2TensorAlignBytes      = 64u;
static constexpr NSUInteger kNMV2TensorFormatAlign     = 128u; // Apple MTLTensor format/plane alignment

// Cross-SDK raw enum values from Apple macOS 26.4 / 27.0 MTLTensor.h so both
// MacOSX26.1.sdk and MacOSX27.3.sdk behave identically.
static constexpr NSInteger kNMV2TensorDTFloat8E5M2     = 141; // MTLTensorDataTypeMetalFloat8E5M2
static constexpr NSInteger kNMV2TensorDTFloat8E4M3     = 142; // MTLTensorDataTypeMetalFloat8E4M3
static constexpr NSInteger kNMV2TensorDTInt4           = 143; // MTLTensorDataTypeInt4
static constexpr NSInteger kNMV2TensorDTUInt4          = 144; // MTLTensorDataTypeUInt4
static constexpr NSInteger kNMV2TensorDTFloat8UE8M0    = 145; // MTLTensorDataTypeMetalFloat8UE8M0 (scales-only)
static constexpr NSInteger kNMV2TensorDTFloat4E2M1     = 148; // MTLTensorDataTypeMetalFloat4E2M1
static constexpr NSInteger kNMV2TensorDTUInt2          = 149; // MTLTensorDataTypeUInt2
static constexpr NSInteger kNMV2TensorDTInt2           = 150; // MTLTensorDataTypeInt2

static constexpr NSInteger kNMV2TensorPlaneData        = 0;
static constexpr NSInteger kNMV2TensorPlaneScales      = 1;

static NSError *nmv2_m4_tensor_error(MTLTensorError code, NSString *msg) {
    return [NSError errorWithDomain:@"MTLTensorDomain"
                               code:(NSInteger)code
                           userInfo:@{NSLocalizedDescriptionKey: msg ?: @"MTLTensor error"}];
}

// Bits per element for valid Data-plane MTLTensorDataTypes, or 0 if invalid.
// Matches Apple M4 macOS 27.3 empirical behavior:
//   - Standard: Float32/16/BF16, Int8/UInt8/Int16/UInt16/Int32/UInt32
//   - Format FP8: MetalFloat8E5M2 (141), MetalFloat8E4M3 (142) -> 8 bits
//   - Format sub-byte: Int4 (143), UInt4 (144), MetalFloat4E2M1 (148) -> 4 bits;
//                      UInt2 (149), Int2 (150) -> 2 bits
//   - MetalFloat8UE8M0 (145) is valid ONLY on MTLTensorPlaneTypeScales, NOT Data plane
//   - MTLDataTypeBool (53) is NOT a valid MTLTensorDataType and is rejected.
static uint32_t nmv2_m4_tensor_data_elem_bits(MTLTensorDataType dt) {
    switch ((NSInteger)dt) {
        case (NSInteger)MTLTensorDataTypeFloat32:
        case (NSInteger)MTLTensorDataTypeInt32:
        case (NSInteger)MTLTensorDataTypeUInt32:
            return 32u;
        case (NSInteger)MTLTensorDataTypeFloat16:
        case (NSInteger)MTLTensorDataTypeBFloat16:
        case (NSInteger)MTLTensorDataTypeInt16:
        case (NSInteger)MTLTensorDataTypeUInt16:
            return 16u;
        case (NSInteger)MTLTensorDataTypeInt8:
        case (NSInteger)MTLTensorDataTypeUInt8:
        case kNMV2TensorDTFloat8E5M2:
        case kNMV2TensorDTFloat8E4M3:
            return 8u;
        case kNMV2TensorDTInt4:
        case kNMV2TensorDTUInt4:
        case kNMV2TensorDTFloat4E2M1:
            return 4u;
        case kNMV2TensorDTUInt2:
        case kNMV2TensorDTInt2:
            return 2u;
        default:
            return 0u;
    }
}

// Format MTLTensorDataTypes (macOS 26.4/27.0 quantized/FP8 types) require
// rank >= 1, dimensions[0] % 32 == 0, 128B buffer-offset alignment, and
// 128B byte-stride alignment on dimensions[1..rank-1] when buffer-backed.
static BOOL nmv2_m4_tensor_is_format_dtype(MTLTensorDataType dt) {
    switch ((NSInteger)dt) {
        case kNMV2TensorDTFloat8E5M2:
        case kNMV2TensorDTFloat8E4M3:
        case kNMV2TensorDTInt4:
        case kNMV2TensorDTUInt4:
        case kNMV2TensorDTFloat8UE8M0:
        case kNMV2TensorDTFloat4E2M1:
        case kNMV2TensorDTUInt2:
        case kNMV2TensorDTInt2:
            return YES;
        default:
            return NO;
    }
}

static uint32_t nmv2_m4_tensor_pack_per_byte(MTLTensorDataType dt) {
    const uint32_t bits = nmv2_m4_tensor_data_elem_bits(dt);
    if (bits == 0u || bits >= 8u) return 1u;
    return 8u / bits;
}

static uint64_t nmv2_align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

// Explicit little-endian wire encoder for NMV2TensorGpuDesc (288B ABI, #107 H2).
static void nmv2_m4_encode_tensor_gpu_desc(const NMV2TensorGpuDesc &d, std::vector<uint8_t> &out) {
    out.clear();
    out.reserve(sizeof(NMV2TensorGpuDesc));
    nm::le::put_u64(out, d.data_va);
    nm::le::put_u32(out, d.rank);
    nm::le::put_u32(out, d.data_type);
    nm::le::put_u32(out, d.elem_bytes);
    nm::le::put_u32(out, d.reserved0);
    nm::le::put_u64(out, d.byte_length);
    for (NSUInteger i = 0; i < MTL_TENSOR_MAX_RANK; ++i) nm::le::put_u64(out, d.extents[i]);
    for (NSUInteger i = 0; i < MTL_TENSOR_MAX_RANK; ++i) nm::le::put_u64(out, d.strides[i]);
}

struct NMV2TensorLayout {
    NSUInteger rank = 0u;
    uint32_t elemBytes = 0u; // bytes/element for >=8b types; 1 for sub-byte packed byte unit
    uint32_t elemBits = 0u;  // true bits per element (2, 4, 8, 16, 32)
    BOOL isFormatType = NO;
    BOOL hasScales = NO;
    MTLTensorDataType scalesDataType = MTLTensorDataTypeNone;
    uint64_t extents[MTL_TENSOR_MAX_RANK] = {};
    uint64_t strides[MTL_TENSOR_MAX_RANK] = {}; // in elements
    uint64_t requiredBytes = 0ULL;
    uint64_t scalesBlockFactors[MTL_TENSOR_MAX_RANK] = {};
    uint64_t scalesExtents[MTL_TENSOR_MAX_RANK] = {};
    uint64_t scalesStrides[MTL_TENSOR_MAX_RANK] = {}; // in UE8M0 elements (1B each)
    uint64_t scalesRequiredBytes = 0ULL;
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
    if ((NSInteger)desc.dataType == kNMV2TensorDTFloat8UE8M0) {
        if (error) {
            *error = nmv2_m4_tensor_error(
                MTLTensorErrorInvalidDescriptor,
                @"MTLTensorDataTypeMetalFloat8UE8M0 is not a valid data plane data type");
        }
        return NO;
    }
    const uint32_t ebits = nmv2_m4_tensor_data_elem_bits(desc.dataType);
    if (ebits == 0u) {
        if (error) {
            *error = nmv2_m4_tensor_error(
                MTLTensorErrorInvalidDescriptor,
                [NSString stringWithFormat:@"unsupported MTLTensorDataType (%ld)", (long)desc.dataType]);
        }
        return NO;
    }
    const uint32_t eb = (ebits < 8u) ? 1u : (ebits / 8u);
    out.elemBits = ebits;
    out.elemBytes = eb;
    out.isFormatType = nmv2_m4_tensor_is_format_dtype(desc.dataType);

    MTLTensorExtents *dims = desc.dimensions;
    if (!dims || dims.rank > MTL_TENSOR_MAX_RANK) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"invalid tensor dimensions");
        return NO;
    }
    out.rank = dims.rank;

    for (NSUInteger i = 0; i < MTL_TENSOR_MAX_RANK; ++i) {
        out.extents[i] = 1ULL;
        out.strides[i] = 1ULL;
        out.scalesBlockFactors[i] = 1ULL;
        out.scalesExtents[i] = 1ULL;
        out.scalesStrides[i] = 1ULL;
    }

    id scalesDesc = nil;
    const SEL auxPlanesSel = sel_registerName("auxiliaryPlanes");
    const SEL descForPlaneSel = sel_registerName("descriptorForPlane:");
    if ([desc respondsToSelector:auxPlanesSel]) {
        id auxMap = ((id (*)(id, SEL))objc_msgSend)(desc, auxPlanesSel);
        if (auxMap != nil && [auxMap respondsToSelector:descForPlaneSel]) {
            if (((id (*)(id, SEL, NSInteger))objc_msgSend)(auxMap, descForPlaneSel, kNMV2TensorPlaneData) != nil) {
                if (error) {
                    *error = nmv2_m4_tensor_error(
                        MTLTensorErrorInvalidDescriptor,
                        @"MTLTensorPlaneTypeData is not a valid auxiliary plane");
                }
                return NO;
            }
            scalesDesc = ((id (*)(id, SEL, NSInteger))objc_msgSend)(auxMap, descForPlaneSel, kNMV2TensorPlaneScales);
        }
    }
    if (scalesDesc != nil) {
        MTLTensorDataType scalesDT = MTLTensorDataTypeNone;
        if ([scalesDesc respondsToSelector:@selector(dataType)]) {
            scalesDT = ((MTLTensorDataType (*)(id, SEL))objc_msgSend)(scalesDesc, @selector(dataType));
        }
        if ((NSInteger)scalesDT != kNMV2TensorDTFloat8UE8M0) {
            if (error) {
                *error = nmv2_m4_tensor_error(
                    MTLTensorErrorInvalidDescriptor,
                    @"MTLTensorPlaneTypeScales auxiliary planes only support MTLTensorDataTypeMetalFloat8UE8M0");
            }
            return NO;
        }
        if (ebits > 8u) {
            if (error) {
                *error = nmv2_m4_tensor_error(
                    MTLTensorErrorInvalidDescriptor,
                    @"multi-plane tensors do not support data types larger than one byte per element");
            }
            return NO;
        }
        if ((desc.usage & MTLTensorUsageMachineLearning) != 0) {
            if (error) {
                *error = nmv2_m4_tensor_error(
                    MTLTensorErrorInvalidDescriptor,
                    @"multi-plane tensors do not support MTLTensorUsageMachineLearning");
            }
            return NO;
        }
        out.hasScales = YES;
        out.scalesDataType = scalesDT;
    }

    if (out.rank == 0u) {
        if (out.hasScales) {
            if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"multi-plane tensors do not support rank zero");
            return NO;
        }
        if (out.isFormatType) {
            if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"format MTLTensorDataType requires at least one dimension");
            return NO;
        }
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

    if (out.isFormatType && (out.extents[0] % 32ULL) != 0ULL) {
        if (error) {
            *error = nmv2_m4_tensor_error(
                MTLTensorErrorInvalidDescriptor,
                [NSString stringWithFormat:@"format MTLTensorDataType extent[0] (%llu) must be a multiple of 32 elements",
                                           (unsigned long long)out.extents[0]]);
        }
        return NO;
    }

    MTLTensorExtents *userStrides = desc.strides;
    if (userStrides && !allowExplicitStrides) {
        if (userStrides.rank != out.rank) {
            if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"strides rank must match dimensions rank");
            return NO;
        }
    }

    const uint64_t pack = nmv2_m4_tensor_pack_per_byte(desc.dataType);
    // For format dtypes, strides[1..rank-1] must be multiples of 128 bytes
    // (1024 / elemBits elements: 128 for FP8, 256 for 4-bit, 512 for 2-bit).
    const uint64_t formatStrideElemAlign = out.isFormatType ? (1024ULL / (uint64_t)ebits) : 1ULL;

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
            if (d >= 1u && out.isFormatType && ((uint64_t)st % formatStrideElemAlign) != 0ULL) {
                if (error) {
                    *error = nmv2_m4_tensor_error(
                        MTLTensorErrorInvalidDescriptor,
                        [NSString stringWithFormat:@"format MTLTensorDataType strides[%lu] (%ld) must be a multiple of %llu elements (128 bytes)",
                                                   (unsigned long)d, (long)st, (unsigned long long)formatStrideElemAlign]);
                }
                return NO;
            }
            if (d >= 1u && ebits < 8u && ((uint64_t)st % pack) != 0ULL) {
                if (error) {
                    *error = nmv2_m4_tensor_error(
                        MTLTensorErrorInvalidDescriptor,
                        @"sub-byte tensor outer strides must be byte-aligned");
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
    if (ebits < 8u) {
        if ((totalElems % pack) != 0ULL) {
            if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"sub-byte tensor element count is not byte-aligned");
            return NO;
        }
        out.requiredBytes = totalElems / pack;
    } else {
        if (totalElems > UINT64_MAX / (uint64_t)eb) {
            if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"tensor byte length overflow");
            return NO;
        }
        out.requiredBytes = totalElems * (uint64_t)eb;
    }

    if (out.hasScales) {
        MTLTensorExtents *bf = nil;
        const SEL bfSel = sel_registerName("blockFactors");
        if (scalesDesc && [scalesDesc respondsToSelector:bfSel]) {
            bf = ((MTLTensorExtents *(*)(id, SEL))objc_msgSend)(scalesDesc, bfSel);
        }
        if (bf != nil && bf.rank != out.rank) {
            if (error) {
                *error = nmv2_m4_tensor_error(
                    MTLTensorErrorInvalidDescriptor,
                    [NSString stringWithFormat:@"scales blockFactors rank (%lu) must match tensor rank (%lu)",
                                               (unsigned long)bf.rank, (unsigned long)out.rank]);
            }
            return NO;
        }
        uint64_t curStride = 1ULL;
        for (NSUInteger d = 0; d < out.rank; ++d) {
            const uint64_t expectedFactor = (d == 0u) ? 32ULL : 1ULL;
            uint64_t factor = expectedFactor;
            if (bf != nil) {
                const NSInteger fv = [bf extentAtDimensionIndex:d];
                if (fv != (NSInteger)expectedFactor) {
                    if (error) {
                        *error = nmv2_m4_tensor_error(
                            MTLTensorErrorInvalidDescriptor,
                            [NSString stringWithFormat:@"MTLTensorPlaneTypeScales blockFactors[%lu] (%ld) must be %llu",
                                                       (unsigned long)d, (long)fv, (unsigned long long)expectedFactor]);
                    }
                    return NO;
                }
                factor = (uint64_t)fv;
            }
            if ((out.extents[d] % factor) != 0ULL) {
                if (error) {
                    *error = nmv2_m4_tensor_error(
                        MTLTensorErrorInvalidDescriptor,
                        [NSString stringWithFormat:@"tensor extent[%lu] (%llu) not divisible by scales block factor %llu",
                                                   (unsigned long)d, (unsigned long long)out.extents[d],
                                                   (unsigned long long)factor]);
                }
                return NO;
            }
            out.scalesBlockFactors[d] = factor;
            out.scalesExtents[d] = out.extents[d] / factor;
            out.scalesStrides[d] = curStride;
            if (out.scalesExtents[d] > UINT64_MAX / curStride) {
                if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"scales plane byte size overflow");
                return NO;
            }
            curStride *= out.scalesExtents[d];
        }
        out.scalesRequiredBytes = curStride; // UE8M0 = 1 byte/element
    }
    return YES;
}

// Shared N-D slice validator (used by both Data and Scales CPU paths).
static BOOL nmv2_m4_validate_cpu_slice(
    NSUInteger rank,
    const uint64_t *extents,
    uint32_t packPerByte,
    MTLTensorExtents * _Nullable origin,
    MTLTensorExtents * _Nullable dims,
    MTLTensorExtents * _Nullable userStrides,
    uint64_t *outOrigin,
    uint64_t *outDims,
    uint64_t *outStrides) {
    if (!origin || !dims || !userStrides) return NO;
    if (origin.rank != rank || dims.rank != rank || userStrides.rank != rank) return NO;
    for (NSUInteger d = 0; d < rank; ++d) {
        const NSInteger o = [origin extentAtDimensionIndex:d];
        const NSInteger s = [dims extentAtDimensionIndex:d];
        const NSInteger st = [userStrides extentAtDimensionIndex:d];
        if (o < 0 || s < 0 || st < 0) return NO;
        if ((uint64_t)o > extents[d] || (uint64_t)s > extents[d] - (uint64_t)o) return NO;
        outOrigin[d] = (uint64_t)o;
        outDims[d] = (uint64_t)s;
        outStrides[d] = (uint64_t)st;
    }
    if (rank > 0u && packPerByte > 1u) {
        const uint64_t pack = (uint64_t)packPerByte;
        // Per MTLTensor.h, the first dimension of sliceOrigin and sliceDimensions
        // must be byte-aligned for sub-byte formats, and strides[0]==1 with
        // byte-aligned outer strides.
        if ((outOrigin[0] % pack) != 0ULL || (outDims[0] % pack) != 0ULL) return NO;
        if (outDims[0] > 0ULL && outStrides[0] != 1ULL) return NO;
        for (NSUInteger d = 1u; d < rank; ++d) {
            if (outDims[d] > 1ULL && (outStrides[d] % pack) != 0ULL) return NO;
        }
    }
    return YES;
}

// Generic N-D strided CPU copy helper (rank 0..16, handles dims[d]==0 safely).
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

// Byte-aligned packed sub-byte N-D CPU copy: converts validated byte-aligned
// element coords/strides to packed byte coords and reuses nmv2_m4_copy_nd_cpu.
static void nmv2_m4_copy_nd_cpu_subbyte_aligned(
    uint8_t *dstBase,
    const uint8_t *srcBase,
    NSUInteger rank,
    uint32_t packPerByte,
    const uint64_t *dims,
    const uint64_t *dstOrigin,
    const uint64_t *dstStridesElems,
    const uint64_t *srcOrigin,
    const uint64_t *srcStridesElems) {
    if (rank == 0u || packPerByte <= 1u) return;
    for (NSUInteger d = 0; d < rank; ++d) {
        if (dims[d] == 0ULL) return;
    }
    const uint64_t pack = (uint64_t)packPerByte;
    uint64_t bDims[MTL_TENSOR_MAX_RANK] = {};
    uint64_t bDstOrig[MTL_TENSOR_MAX_RANK] = {};
    uint64_t bDstStr[MTL_TENSOR_MAX_RANK] = {};
    uint64_t bSrcOrig[MTL_TENSOR_MAX_RANK] = {};
    uint64_t bSrcStr[MTL_TENSOR_MAX_RANK] = {};
    bDims[0] = dims[0] / pack;
    bDstOrig[0] = dstOrigin[0] / pack;
    bSrcOrig[0] = srcOrigin[0] / pack;
    bDstStr[0] = 1ULL;
    bSrcStr[0] = 1ULL;
    for (NSUInteger d = 1u; d < rank; ++d) {
        bDims[d] = dims[d];
        bDstOrig[d] = dstOrigin[d];
        bSrcOrig[d] = srcOrigin[d];
        bDstStr[d] = dstStridesElems[d] / pack;
        bSrcStr[d] = srcStridesElems[d] / pack;
    }
    nmv2_m4_copy_nd_cpu(dstBase, srcBase, rank, 1u, bDims, bDstOrig, bDstStr, bSrcOrig, bSrcStr);
}

} // namespace

// ============================================================================
// NMV2Metal4AuxiliaryPlane (<MTLTensorAuxiliaryPlane>, G05)
// Per Apple MTLTensor.h: buffer is nil and bufferOffset is 0 for standalone
// tensors; buffer and bufferOffset return the attached buffer/offset when
// created via newTensorWithDescriptor:attachments:error:.
// ============================================================================
#if defined(__MAC_27_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_27_0
@interface NMV2Metal4AuxiliaryPlane : NSObject <MTLTensorAuxiliaryPlane>
#else
@interface NMV2Metal4AuxiliaryPlane : NSObject
#endif
- (instancetype)initWithDataType:(MTLTensorDataType)dataType
                    blockFactors:(MTLTensorExtents *)blockFactors
                          buffer:(nullable id<MTLBuffer>)buffer
                    bufferOffset:(NSUInteger)bufferOffset
                        planeType:(NMV2TensorPlaneType)planeType;
@end

@implementation NMV2Metal4AuxiliaryPlane {
    MTLTensorDataType _dataType;
    MTLTensorExtents *_blockFactors;
    id<MTLBuffer> _buffer;
    NSUInteger _bufferOffset;
    NMV2TensorPlaneType _planeType;
}
+ (void)initialize {
    if (self == [NMV2Metal4AuxiliaryPlane class]) {
        if (Protocol *p = objc_getProtocol("MTLTensorAuxiliaryPlane")) {
            class_addProtocol(self, p);
        }
    }
}
- (instancetype)initWithDataType:(MTLTensorDataType)dataType
                    blockFactors:(MTLTensorExtents *)blockFactors
                          buffer:(nullable id<MTLBuffer>)buffer
                    bufferOffset:(NSUInteger)bufferOffset
                        planeType:(NMV2TensorPlaneType)planeType {
    self = [super init];
    if (self) {
        _dataType = dataType;
        _blockFactors = [blockFactors copy];
        _buffer = buffer;
        _bufferOffset = buffer ? bufferOffset : 0u;
        _planeType = planeType;
    }
    return self;
}
- (MTLTensorDataType)dataType { return _dataType; }
- (MTLTensorExtents *)blockFactors { return _blockFactors; }
- (nullable id<MTLBuffer>)buffer { return _buffer; }
- (NSUInteger)bufferOffset { return _bufferOffset; }
- (NMV2TensorPlaneType)planeType { return _planeType; }
@end

// ============================================================================
// NMV2Metal4Tensor (<MTLTensor>)
// ============================================================================

@implementation NMV2Metal4Tensor {
@private
    std::mutex _mu;
    __weak id<MTLDevice> _device;
    NSString *_label;
    id<MTLBuffer> _dataBuffer;
    id<MTLBuffer> _scalesBuffer;
    id<MTLBuffer> _descBuffer;
    NSUInteger _dataByteOffset;
    NSUInteger _scalesByteOffset;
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
    uint32_t _elemBits;
    BOOL _hasScales;
    MTLTensorDataType _scalesDataType;
    id _scalesPlane; // NMV2Metal4AuxiliaryPlane or nil
    NSUInteger _rank;
    uint64_t _extents[MTL_TENSOR_MAX_RANK];
    uint64_t _strides[MTL_TENSOR_MAX_RANK];
    uint64_t _scalesExtents[MTL_TENSOR_MAX_RANK];
    uint64_t _scalesStrides[MTL_TENSOR_MAX_RANK];
    uint64_t _descGpuVa;
}

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             descriptor:(MTLTensorDescriptor *)descriptor
                                 buffer:(nullable id<MTLBuffer>)buffer
                           bufferOffset:(NSUInteger)bufferOffset
                           scalesBuffer:(nullable id<MTLBuffer>)scalesBuffer
                     scalesBufferOffset:(NSUInteger)scalesBufferOffset
                         hasAttachments:(BOOL)hasAttachments
                                  error:(NSError * _Nullable * _Nullable)error {
    if (!device) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInternalError, @"device is nil");
        return nil;
    }
    const BOOL isBufBacked = (buffer != nil || hasAttachments);
    NMV2TensorLayout layout{};
    if (!nmv2_m4_compute_tensor_layout(descriptor, isBufBacked, layout, error)) {
        return nil;
    }
    if (buffer != nil && !hasAttachments && layout.hasScales) {
        if (error) {
            *error = nmv2_m4_tensor_error(
                MTLTensorErrorInvalidDescriptor,
                @"buffer-backed multi-plane tensors require MTLTensorBufferAttachments "
                @"(use newTensorWithDescriptor:attachments:error:)");
        }
        return nil;
    }

    id<MTLBuffer> dataBuf = nil;
    NSUInteger dataOff = 0u;
    id<MTLBuffer> scBuf = nil;
    NSUInteger scOff = 0u;

    if (isBufBacked) {
        if (!buffer) {
            if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"missing data plane buffer attachment");
            return nil;
        }
        const NSUInteger reqDataAlign = layout.isFormatType ? kNMV2TensorFormatAlign : (NSUInteger)layout.elemBytes;
        if ((bufferOffset % reqDataAlign) != 0u) {
            if (error) {
                *error = nmv2_m4_tensor_error(
                    MTLTensorErrorInvalidDescriptor,
                    [NSString stringWithFormat:@"tensor data buffer offset (%lu) must be aligned to %lu bytes",
                                               (unsigned long)bufferOffset, (unsigned long)reqDataAlign]);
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

        if (layout.hasScales) {
            if (!scalesBuffer) {
                if (error) {
                    *error = nmv2_m4_tensor_error(
                        MTLTensorErrorInvalidDescriptor,
                        @"missing MTLTensorPlaneTypeScales buffer attachment");
                }
                return nil;
            }
            if ((scalesBufferOffset % kNMV2TensorFormatAlign) != 0u) {
                if (error) {
                    *error = nmv2_m4_tensor_error(
                        MTLTensorErrorInvalidDescriptor,
                        [NSString stringWithFormat:@"scales plane buffer offset (%lu) must be aligned to 128 bytes",
                                                   (unsigned long)scalesBufferOffset]);
                }
                return nil;
            }
            if (scalesBufferOffset > scalesBuffer.length ||
                layout.scalesRequiredBytes > (uint64_t)(scalesBuffer.length - scalesBufferOffset)) {
                if (error) {
                    *error = nmv2_m4_tensor_error(
                        MTLTensorErrorInvalidDescriptor,
                        [NSString stringWithFormat:@"scales buffer too small (%luB) at offset %lu requiring %lluB",
                                                   (unsigned long)scalesBuffer.length,
                                                   (unsigned long)scalesBufferOffset,
                                                   (unsigned long long)layout.scalesRequiredBytes]);
                }
                return nil;
            }
            scBuf = scalesBuffer;
            scOff = scalesBufferOffset;
        }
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
        if (layout.hasScales) {
            const uint64_t scAlloc = std::max<uint64_t>(
                nmv2_align_up_u64(layout.scalesRequiredBytes, kNMV2TensorAlignBytes),
                kNMV2TensorAlignBytes);
            scBuf = [device newBufferWithLength:(NSUInteger)scAlloc options:bufOpts];
            if (!scBuf) {
                if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInternalError, @"failed to allocate tensor scales buffer");
                return nil;
            }
            if (scBuf.contents) std::memset(scBuf.contents, 0, (size_t)scAlloc);
            scOff = 0u;
        }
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
    gpuDesc.reserved0 = layout.hasScales ? 1u : 0u;
    gpuDesc.byte_length = (uint64_t)(dataBuf.length - dataOff);
    for (NSUInteger i = 0; i < MTL_TENSOR_MAX_RANK; ++i) {
        gpuDesc.extents[i] = layout.extents[i];
        gpuDesc.strides[i] = layout.strides[i];
    }
    std::vector<uint8_t> encodedDesc;
    nmv2_m4_encode_tensor_gpu_desc(gpuDesc, encodedDesc);
    std::memset(descBuf.contents, 0, kNMV2TensorDescBoBytes);
    std::memcpy(descBuf.contents, encodedDesc.data(), encodedDesc.size());

    self = [super init];
    if (!self) return nil;
    _device = device;
    _dataBuffer = dataBuf;
    _scalesBuffer = scBuf;
    _descBuffer = descBuf;
    _dataByteOffset = dataOff;
    _scalesByteOffset = scOff;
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
    _elemBits = layout.elemBits;
    _hasScales = layout.hasScales;
    _scalesDataType = layout.scalesDataType;
    if (_hasScales) {
        NSInteger bfVals[MTL_TENSOR_MAX_RANK]{};
        for (NSUInteger i = 0; i < layout.rank; ++i) bfVals[i] = (NSInteger)layout.scalesBlockFactors[i];
        MTLTensorExtents *bfExt = [[MTLTensorExtents alloc] initWithRank:layout.rank values:bfVals];
        _scalesPlane = [[NMV2Metal4AuxiliaryPlane alloc] initWithDataType:_scalesDataType
                                                            blockFactors:bfExt
                                                                  buffer:(isBufBacked ? _scalesBuffer : nil)
                                                            bufferOffset:(isBufBacked ? _scalesByteOffset : 0u)
                                                                planeType:(NMV2TensorPlaneType)kNMV2TensorPlaneScales];
    }
    _rank = layout.rank;
    std::memcpy(_extents, layout.extents, sizeof(_extents));
    std::memcpy(_strides, layout.strides, sizeof(_strides));
    std::memcpy(_scalesExtents, layout.scalesExtents, sizeof(_scalesExtents));
    std::memcpy(_scalesStrides, layout.scalesStrides, sizeof(_scalesStrides));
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
- (nullable id<MTLBuffer>)nmv2ScalesBuffer { return _scalesBuffer; }
- (NSUInteger)nmv2ScalesByteOffset { return _scalesByteOffset; }
- (uint32_t)nmv2ElementBytes { return _elemBytes; }
- (uint32_t)nmv2ElementBits { return _elemBits; }
- (BOOL)nmv2HasScales { return _hasScales; }

- (void)nmv2GetEffectiveExtents:(uint64_t * _Nonnull)outExtents
                        strides:(uint64_t * _Nonnull)outStrides
                           rank:(NSUInteger * _Nonnull)outRank {
    if (outRank) *outRank = _rank;
    if (outExtents) std::memcpy(outExtents, _extents, sizeof(_extents));
    if (outStrides) std::memcpy(outStrides, _strides, sizeof(_strides));
}

- (void)nmv2GetScalesExtents:(uint64_t * _Nonnull)outExtents
                     strides:(uint64_t * _Nonnull)outStrides
                        rank:(NSUInteger * _Nonnull)outRank {
    if (outRank) *outRank = _rank;
    if (outExtents) std::memcpy(outExtents, _scalesExtents, sizeof(_scalesExtents));
    if (outStrides) std::memcpy(outStrides, _scalesStrides, sizeof(_scalesStrides));
}

// --- MTLResource ---

- (NSString *)label {
    std::lock_guard<std::mutex> lock(_mu);
    return _label;
}

- (void)setLabel:(NSString *)label {
    std::lock_guard<std::mutex> lock(_mu);
    _label = label ? [label copy] : nil;
    if (!_isBufferBacked && _label) {
        _dataBuffer.label = _label;
        if (_scalesBuffer) _scalesBuffer.label = _label;
    }
}

- (id<MTLDevice>)device { return _device; }
- (MTLCPUCacheMode)cpuCacheMode { return _cpuCacheMode; }
- (MTLStorageMode)storageMode { return _storageMode; }
- (MTLHazardTrackingMode)hazardTrackingMode { return _hazardTrackingMode; }
- (MTLResourceOptions)resourceOptions { return _resourceOptions; }
- (id<MTLHeap>)heap { return _dataBuffer.heap; }
- (NSUInteger)heapOffset { return _isBufferBacked ? (_dataBuffer.heapOffset + _dataByteOffset) : _dataBuffer.heapOffset; }
- (NSUInteger)allocatedSize {
    return _dataBuffer.allocatedSize + ((!_isBufferBacked && _scalesBuffer) ? _scalesBuffer.allocatedSize : 0u);
}

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    if (!_isBufferBacked && _scalesBuffer) (void)[_scalesBuffer setPurgeableState:state];
    return [_dataBuffer setPurgeableState:state];
}

- (void)makeAliasable {
    [_dataBuffer makeAliasable];
    if (!_isBufferBacked && _scalesBuffer) [_scalesBuffer makeAliasable];
}
- (BOOL)isAliasable { return [_dataBuffer isAliasable]; }

- (kern_return_t)setOwnerWithIdentity:(task_id_token_t)task_id_token {
    if (!_isBufferBacked && _scalesBuffer) (void)[_scalesBuffer setOwnerWithIdentity:task_id_token];
    return [_dataBuffer setOwnerWithIdentity:task_id_token];
}

// --- MTLTensor ---

- (MTLResourceID)gpuResourceID { return MTLResourceID{_descGpuVa}; }
- (id<MTLBuffer>)buffer { return _isBufferBacked ? _dataBuffer : nil; }
- (NSUInteger)bufferOffset { return _isBufferBacked ? _dataByteOffset : 0u; }
- (MTLTensorExtents *)strides { return _exposedStrides; }
- (MTLTensorExtents *)dimensions { return _dimensions; }
- (MTLTensorDataType)dataType { return _dataType; }
- (MTLTensorUsage)usage { return _usage; }

#if defined(__MAC_27_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_27_0
- (NSArray<id<MTLTensorAuxiliaryPlane>> *)auxiliaryPlanes {
    return _scalesPlane ? @[ (id<MTLTensorAuxiliaryPlane>)_scalesPlane ] : @[];
}
#else
- (NSArray *)auxiliaryPlanes {
    return _scalesPlane ? @[ _scalesPlane ] : @[];
}
#endif

- (void)_nmv2CpuSliceIO:(BOOL)isWrite
                  plane:(NSInteger)plane
                  bytes:(void *)bytes
                strides:(MTLTensorExtents *)strides
            sliceOrigin:(MTLTensorExtents *)sliceOrigin
        sliceDimensions:(MTLTensorExtents *)sliceDimensions {
    if (!bytes) return;
    if (plane != kNMV2TensorPlaneData && plane != kNMV2TensorPlaneScales) {
        std::fprintf(stderr, "nmv2: MTLTensor %s: unsupported plane %ld (hasScales=%d) -- no-op\n",
                     isWrite ? "replaceSlice" : "getBytes", (long)plane, (int)_hasScales);
        return;
    }
    const BOOL isScales = (plane == kNMV2TensorPlaneScales);
    if (isScales && (!_hasScales || !_scalesBuffer)) {
        std::fprintf(stderr, "nmv2: MTLTensor %s: plane MTLTensorPlaneTypeScales requested on single-plane tensor -- no-op\n",
                     isWrite ? "replaceSlice" : "getBytes");
        return;
    }
    id<MTLBuffer> backing = isScales ? _scalesBuffer : _dataBuffer;
    const NSUInteger backingOff = isScales ? _scalesByteOffset : _dataByteOffset;
    if (backing.storageMode == MTLStorageModePrivate || !backing.contents) {
        std::fprintf(stderr, "nmv2: MTLTensor %s: plane %ld storage is Private/unmapped -- no-op\n",
                     isWrite ? "replaceSlice" : "getBytes", (long)plane);
        return;
    }
    const uint64_t *extents = isScales ? _scalesExtents : _extents;
    const uint64_t *tStrides = isScales ? _scalesStrides : _strides;
    const uint32_t pack = isScales ? 1u : nmv2_m4_tensor_pack_per_byte(_dataType);
    const uint32_t elemBytes = isScales ? 1u : _elemBytes;

    uint64_t orig[MTL_TENSOR_MAX_RANK] = {};
    uint64_t dims[MTL_TENSOR_MAX_RANK] = {};
    uint64_t usrStr[MTL_TENSOR_MAX_RANK] = {};
    uint64_t zeroOrig[MTL_TENSOR_MAX_RANK] = {};
    if (!nmv2_m4_validate_cpu_slice(_rank, extents, pack, sliceOrigin, sliceDimensions, strides,
                                    orig, dims, usrStr)) {
        std::fprintf(stderr, "nmv2: MTLTensor %s: invalid/misaligned slice on plane %ld -- no-op\n",
                     isWrite ? "replaceSlice" : "getBytes", (long)plane);
        return;
    }
    uint8_t *planePtr = (uint8_t *)backing.contents + backingOff;
    if (pack > 1u) {
        if (isWrite) {
            nmv2_m4_copy_nd_cpu_subbyte_aligned(planePtr, (const uint8_t *)bytes, _rank, pack,
                                                dims, orig, tStrides, zeroOrig, usrStr);
        } else {
            nmv2_m4_copy_nd_cpu_subbyte_aligned((uint8_t *)bytes, planePtr, _rank, pack,
                                                dims, zeroOrig, usrStr, orig, tStrides);
        }
    } else {
        if (isWrite) {
            nmv2_m4_copy_nd_cpu(planePtr, (const uint8_t *)bytes, _rank, elemBytes,
                                dims, orig, tStrides, zeroOrig, usrStr);
        } else {
            nmv2_m4_copy_nd_cpu((uint8_t *)bytes, planePtr, _rank, elemBytes,
                                dims, zeroOrig, usrStr, orig, tStrides);
        }
    }
}

- (void)replaceSliceOrigin:(MTLTensorExtents *)sliceOrigin
           sliceDimensions:(MTLTensorExtents *)sliceDimensions
                 withBytes:(const void *)bytes
                   strides:(MTLTensorExtents *)strides {
    [self _nmv2CpuSliceIO:YES plane:kNMV2TensorPlaneData bytes:(void *)bytes
                  strides:strides sliceOrigin:sliceOrigin sliceDimensions:sliceDimensions];
}

- (void)getBytes:(void *)bytes
         strides:(MTLTensorExtents *)strides
 fromSliceOrigin:(MTLTensorExtents *)sliceOrigin
 sliceDimensions:(MTLTensorExtents *)sliceDimensions {
    [self _nmv2CpuSliceIO:NO plane:kNMV2TensorPlaneData bytes:bytes
                  strides:strides sliceOrigin:sliceOrigin sliceDimensions:sliceDimensions];
}

- (void)getBytes:(void *)bytes
         strides:(MTLTensorExtents *)strides
 fromSliceOrigin:(MTLTensorExtents *)sliceOrigin
 sliceDimensions:(MTLTensorExtents *)sliceDimensions
           plane:(NMV2TensorPlaneType)plane {
    [self _nmv2CpuSliceIO:NO plane:(NSInteger)plane bytes:bytes
                  strides:strides sliceOrigin:sliceOrigin sliceDimensions:sliceDimensions];
}

- (void)replaceSliceOrigin:(MTLTensorExtents *)sliceOrigin
           sliceDimensions:(MTLTensorExtents *)sliceDimensions
                     plane:(NMV2TensorPlaneType)plane
                 withBytes:(const void *)bytes
                   strides:(MTLTensorExtents *)strides {
    [self _nmv2CpuSliceIO:YES plane:(NSInteger)plane bytes:(void *)bytes
                  strides:strides sliceOrigin:sliceOrigin sliceDimensions:sliceDimensions];
}

@end

// ============================================================================
// GPU Blit Tensor Copy (100% GPU-Side: Data, Scales, and Byte-Aligned Sub-Byte)
// ============================================================================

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
    NSError * _Nullable * _Nullable error) {
    if (!blitEnc ||
        ![(id)sourceTensor isKindOfClass:[NMV2Metal4Tensor class]] ||
        ![(id)destinationTensor isKindOfClass:[NMV2Metal4Tensor class]]) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"invalid tensor for copy");
        return NO;
    }
    if ((sourcePlane != kNMV2TensorPlaneData && sourcePlane != kNMV2TensorPlaneScales) ||
        (destinationPlane != kNMV2TensorPlaneData && destinationPlane != kNMV2TensorPlaneScales)) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"unsupported tensor plane in copyFromTensor");
        return NO;
    }
    if (sourcePlane != destinationPlane) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"copyFromTensor sourcePlane and destinationPlane must match");
        return NO;
    }
    NMV2Metal4Tensor *src = (NMV2Metal4Tensor *)sourceTensor;
    NMV2Metal4Tensor *dst = (NMV2Metal4Tensor *)destinationTensor;
    const BOOL isScales = (sourcePlane == kNMV2TensorPlaneScales);

    if (isScales) {
        if (![src nmv2HasScales] || ![dst nmv2HasScales] || ![src nmv2ScalesBuffer] || ![dst nmv2ScalesBuffer]) {
            if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"copyFromTensor Scales plane requires multi-plane source and destination tensors");
            return NO;
        }
    } else if (src.dataType != dst.dataType) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"copyFromTensor dataType mismatch");
        return NO;
    }

    NSUInteger srcRank = 0u, dstRank = 0u;
    uint64_t srcExt[MTL_TENSOR_MAX_RANK]{}, srcStr[MTL_TENSOR_MAX_RANK]{};
    uint64_t dstExt[MTL_TENSOR_MAX_RANK]{}, dstStr[MTL_TENSOR_MAX_RANK]{};
    if (isScales) {
        [src nmv2GetScalesExtents:srcExt strides:srcStr rank:&srcRank];
        [dst nmv2GetScalesExtents:dstExt strides:dstStr rank:&dstRank];
    } else {
        [src nmv2GetEffectiveExtents:srcExt strides:srcStr rank:&srcRank];
        [dst nmv2GetEffectiveExtents:dstExt strides:dstStr rank:&dstRank];
    }
    if (!sourceOrigin || !sourceDimensions || !destinationOrigin || !destinationDimensions ||
        sourceOrigin.rank != srcRank || sourceDimensions.rank != srcRank ||
        destinationOrigin.rank != dstRank || destinationDimensions.rank != dstRank) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"copyFromTensor rank mismatch");
        return NO;
    }

    const uint32_t pack = isScales ? 1u : nmv2_m4_tensor_pack_per_byte(src.dataType);
    const uint32_t eb = isScales ? 1u : [src nmv2ElementBytes];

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

    // For sub-byte tensors, convert byte-aligned dim-0 coords and outer strides
    // into packed byte units (per MTL4ComputeCommandEncoder.h, dim-0 origin and
    // dimensions must be byte aligned).
    if (pack > 1u) {
        if (srcRank == 0u || dstRank == 0u ||
            (sOrig[0] % pack) != 0ULL || (sDims[0] % pack) != 0ULL ||
            (dOrig[0] % pack) != 0ULL || (dDims[0] % pack) != 0ULL) {
            if (error) {
                *error = nmv2_m4_tensor_error(
                    MTLTensorErrorInvalidDescriptor,
                    @"copyFromTensor sub-byte origin[0] and dimensions[0] must be byte-aligned");
            }
            return NO;
        }
        sOrig[0] /= pack;
        sDims[0] /= pack;
        dOrig[0] /= pack;
        dDims[0] /= pack;
        for (NSUInteger d = 1u; d < srcRank; ++d) {
            if ((srcStr[d] % pack) != 0ULL) {
                if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"sub-byte source stride is not byte-aligned");
                return NO;
            }
            srcStr[d] /= pack;
        }
        for (NSUInteger d = 1u; d < dstRank; ++d) {
            if ((dstStr[d] % pack) != 0ULL) {
                if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"sub-byte destination stride is not byte-aligned");
                return NO;
            }
            dstStr[d] /= pack;
        }
        sElems /= pack;
    }

    id<MTLBuffer> srcBuf = isScales ? [src nmv2ScalesBuffer] : [src nmv2DataBuffer];
    id<MTLBuffer> dstBuf = isScales ? [dst nmv2ScalesBuffer] : [dst nmv2DataBuffer];
    const uint64_t srcBase = isScales ? [src nmv2ScalesByteOffset] : [src nmv2DataByteOffset];
    const uint64_t dstBase = isScales ? [dst nmv2ScalesByteOffset] : [dst nmv2DataByteOffset];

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

BOOL nmv2_m4_blit_copy_tensor(
    id<MTLBlitCommandEncoder> blitEnc,
    id<MTLTensor> sourceTensor,
    MTLTensorExtents *sourceOrigin,
    MTLTensorExtents *sourceDimensions,
    id<MTLTensor> destinationTensor,
    MTLTensorExtents *destinationOrigin,
    MTLTensorExtents *destinationDimensions,
    NSError * _Nullable * _Nullable error) {
    return nmv2_m4_blit_copy_tensor_plane(
        blitEnc, sourceTensor, sourceOrigin, sourceDimensions, kNMV2TensorPlaneData,
        destinationTensor, destinationOrigin, destinationDimensions, kNMV2TensorPlaneData, error);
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

BOOL nm_v2_m4_encode_copy_tensor_plane(id<MTLCommandBuffer> cb,
                                       id<MTLTensor> sourceTensor,
                                       MTLTensorExtents *sourceOrigin,
                                       MTLTensorExtents *sourceDimensions,
                                       NSInteger sourcePlane,
                                       id<MTLTensor> destinationTensor,
                                       MTLTensorExtents *destinationOrigin,
                                       MTLTensorExtents *destinationDimensions,
                                       NSInteger destinationPlane,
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
    const BOOL ok = nmv2_m4_blit_copy_tensor_plane(
        be, sourceTensor, sourceOrigin, sourceDimensions, sourcePlane,
        destinationTensor, destinationOrigin, destinationDimensions, destinationPlane, error);
    [be endEncoding];
    return ok;
}

BOOL nm_v2_m4_encode_copy_tensor(id<MTLCommandBuffer> cb,
                                 id<MTLTensor> sourceTensor,
                                 MTLTensorExtents *sourceOrigin,
                                 MTLTensorExtents *sourceDimensions,
                                 id<MTLTensor> destinationTensor,
                                 MTLTensorExtents *destinationOrigin,
                                 MTLTensorExtents *destinationDimensions,
                                 NSError * _Nullable * _Nullable error) {
    return nm_v2_m4_encode_copy_tensor_plane(
        cb, sourceTensor, sourceOrigin, sourceDimensions, kNMV2TensorPlaneData,
        destinationTensor, destinationOrigin, destinationDimensions, kNMV2TensorPlaneData, error);
}

MTLSizeAndAlign nmv2_m4_tensor_size_and_align(MTLTensorDescriptor * _Nullable descriptor) {
    NMV2TensorLayout layout{};
    if (!nmv2_m4_compute_tensor_layout(descriptor, YES, layout, nil)) {
        return MTLSizeAndAlign{0u, 0u};
    }
    const uint64_t align = layout.isFormatType ? kNMV2TensorFormatAlign : kNMV2TensorAlignBytes;
    const uint64_t sz = std::max<uint64_t>(nmv2_align_up_u64(layout.requiredBytes, align), align);
    return MTLSizeAndAlign{(NSUInteger)sz, (NSUInteger)align};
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
                                       scalesBuffer:nil
                                 scalesBufferOffset:0u
                                     hasAttachments:NO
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
                                       scalesBuffer:nil
                                 scalesBufferOffset:0u
                                     hasAttachments:NO
                                              error:error];
}

id<MTLTensor> _Nullable nmv2_m4_new_tensor_with_attachments(
    id<MTLDevice> device,
    MTLTensorDescriptor * _Nullable descriptor,
    id _Nullable attachments,
    NSError * _Nullable * _Nullable error) {
    if (!descriptor || !attachments) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"descriptor or buffer attachments is nil");
        return nil;
    }
    const SEL bufSel = sel_registerName("bufferForPlane:");
    const SEL offSel = sel_registerName("offsetForPlane:");
    if (![attachments respondsToSelector:bufSel] || ![attachments respondsToSelector:offSel]) {
        if (error) *error = nmv2_m4_tensor_error(MTLTensorErrorInvalidDescriptor, @"invalid MTLTensorBufferAttachments object");
        return nil;
    }
    id<MTLBuffer> dataBuf = ((id<MTLBuffer> (*)(id, SEL, NSInteger))objc_msgSend)(
        attachments, bufSel, kNMV2TensorPlaneData);
    const NSUInteger dataOff = ((NSUInteger (*)(id, SEL, NSInteger))objc_msgSend)(
        attachments, offSel, kNMV2TensorPlaneData);
    id<MTLBuffer> scalesBuf = ((id<MTLBuffer> (*)(id, SEL, NSInteger))objc_msgSend)(
        attachments, bufSel, kNMV2TensorPlaneScales);
    const NSUInteger scalesOff = ((NSUInteger (*)(id, SEL, NSInteger))objc_msgSend)(
        attachments, offSel, kNMV2TensorPlaneScales);
    return [[NMV2Metal4Tensor alloc] initWithDevice:device
                                         descriptor:descriptor
                                             buffer:dataBuf
                                       bufferOffset:dataOff
                                       scalesBuffer:scalesBuf
                                 scalesBufferOffset:scalesOff
                                     hasAttachments:YES
                                              error:error];
}

#pragma clang diagnostic pop
