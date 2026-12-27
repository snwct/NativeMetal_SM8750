// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "NMV2ResourceStateCommandEncoder.h"
#import "NMV2CounterSampleBuffer.h"

#include "native_metal/resource_contract.h"
#include "pm4_a740/ubwc_a740.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

static constexpr uint64_t kNmV2SparseHwPageBytes = 4096ULL;
static constexpr uint32_t kNmV2SparseMaxOpsPerCall = 127u;
static constexpr uint32_t kNmV2SparseUnmappedPage = UINT32_MAX;
static constexpr uint32_t kNmV2SparseMaxIndirectMappings = 2048u;

namespace {

static inline bool nmv2_sparse_is_r8g8_format(uint16_t fmt, uint32_t samples) {
    if (samples != 1u) return false;
    switch (fmt) {
        case NM_FMT_RG8_UNORM:
        case NM_FMT_RG8_UNORM_SRGB:
        case NM_FMT_RG8_SNORM:
        case NM_FMT_RG8_UINT:
        case NM_FMT_RG8_SINT:
            return true;
        default:
            return false;
    }
}

static inline uint32_t nmv2_sparse_log2_u32(uint32_t v) {
    uint32_t s = 0u;
    while (v > 1u) {
        v >>= 1u;
        ++s;
    }
    return s;
}

static inline uint64_t nmv2_sparse_align_up_u64(uint64_t v, uint64_t a) {
    return (a > 1ULL) ? ((v + a - 1ULL) & ~(a - 1ULL)) : v;
}

static inline uint32_t nmv2_sparse_ceil_div_u32(uint32_t a, uint32_t b) {
    return (b > 0u) ? ((a + b - 1u) / b) : 0u;
}

// Exact Mesa fd6_tiled_memcpy.cc::fdl6_get_ubwc_macrotile_size() (each macrotile == 4096 B).
static bool nmv2_sparse_macrotile_dims(uint32_t cpp, bool isR8G8, uint32_t *outW, uint32_t *outH) {
    uint32_t bw = 0u, bh = 0u;
    switch (cpp) {
        case 1u:  bw = 128u; bh = 32u; break;
        case 2u:
            if (isR8G8) { bw = 64u;  bh = 32u; }
            else        { bw = 128u; bh = 16u; }
            break;
        case 4u:  bw = 64u;  bh = 16u; break;
        case 8u:  bw = 32u;  bh = 16u; break;
        case 16u: bw = 16u;  bh = 16u; break;
        case 32u: bw = 16u;  bh = 8u;  break;
        case 64u: bw = 8u;   bh = 8u;  break;
        default: return false;
    }
    if (outW) *outW = bw;
    if (outH) *outH = bh;
    return true;
}

// Exact Mesa fd6_tiled_memcpy.cc::fdl6_get_bank_mask() + fdl6_get_bank_shift().
static void nmv2_sparse_bank_swizzle(uint32_t levelPitch,
                                     uint32_t cpp,
                                     bool isR8G8,
                                     uint32_t mtW,
                                     uint32_t mtH,
                                     uint32_t highestBankBit,
                                     uint32_t ubwcSwizzle,
                                     uint32_t *outBankMaskBlocks,
                                     uint32_t *outBankShift) {
    *outBankMaskBlocks = 0u;
    *outBankShift = 0u;
    if (highestBankBit < 13u || highestBankBit > 20u || ubwcSwizzle == 0u || mtW == 0u || mtH == 0u || cpp == 0u) {
        return;
    }
    const uint32_t macrotileRowBytes = mtW * cpp;
    if (macrotileRowBytes == 0u || (levelPitch % macrotileRowBytes) != 0u) {
        return;
    }
    const uint32_t macrotileStride = levelPitch / macrotileRowBytes;
    const uint32_t offset = (isR8G8 || cpp == 1u) ? 1u : 0u;
    uint32_t mask = 0u;
    const uint32_t s2 = highestBankBit - 12u + offset;
    const uint32_t s3 = highestBankBit - 11u + offset;
    const uint32_t s1 = highestBankBit - 10u + offset;
    if ((ubwcSwizzle & 0x2u) != 0u && s2 < 31u && (macrotileStride & ((1u << s2) - 1u)) == 0u) {
        mask |= 0x1u;
    }
    if ((ubwcSwizzle & 0x4u) != 0u && s3 < 31u && (macrotileStride & ((1u << s3) - 1u)) == 0u) {
        mask |= 0x2u;
    }
    if ((ubwcSwizzle & 0x1u) != 0u && s1 < 31u && (macrotileStride & ((1u << s1) - 1u)) == 0u) {
        mask |= 0x4u;
    }
    if (mask == 0u) return;
    const uint32_t logMtH = nmv2_sparse_log2_u32(mtH);
    const uint32_t rawShift = highestBankBit - 1u;
    if (rawShift < logMtH) return;
    *outBankMaskBlocks = mask * mtH;
    *outBankShift = rawShift - logMtH;
}

static uint64_t nmv2_sparse_level_slice_base(const NmV2LinearMipLayout &mipLayout,
                                             BOOL is3D,
                                             uint32_t depth0,
                                             uint32_t mipLevel,
                                             uint32_t slice,
                                             uint32_t tz) {
    if (is3D) {
        const uint32_t mipD = std::max<uint32_t>(1u, depth0 >> mipLevel);
        const uint64_t sliceStride = (mipD > 0u) ? ((uint64_t)mipLayout.level_size[mipLevel] / (uint64_t)mipD) : 0ULL;
        return (uint64_t)mipLayout.level_offset[mipLevel] + (uint64_t)tz * sliceStride;
    }
    return (uint64_t)slice * (uint64_t)mipLayout.layer_size_bytes + (uint64_t)mipLayout.level_offset[mipLevel];
}

static void nmv2_sparse_append_op_coalesced(std::vector<NmV2SparseBindOp> &ops,
                                            uint64_t dstOffset,
                                            uint64_t bytes,
                                            const NmV2ResourceInfo *srcResOrNull,
                                            uint64_t srcOffset) {
    if (bytes == 0ULL) return;
    const uint64_t srcId = srcResOrNull ? srcResOrNull->token_id : 0ULL;
    const uint32_t srcGen = srcResOrNull ? srcResOrNull->token_generation : 0u;
    const uint16_t srcKind = srcResOrNull ? srcResOrNull->token_kind : 0u;
    const uint16_t srcFlags = srcResOrNull ? srcResOrNull->token_flags : 0u;
    const uint64_t effSrcOff = srcResOrNull ? srcOffset : 0ULL;
    if (!ops.empty()) {
        NmV2SparseBindOp &prev = ops.back();
        if (prev.dst_offset + prev.bytes == dstOffset &&
            prev.src_token_id == srcId &&
            prev.src_token_generation == srcGen &&
            prev.src_token_kind == srcKind &&
            prev.src_token_flags == srcFlags &&
            (srcId == 0ULL || prev.src_offset + prev.bytes == effSrcOff)) {
            prev.bytes += bytes;
            return;
        }
    }
    NmV2SparseBindOp op{};
    op.dst_offset = dstOffset;
    op.bytes = bytes;
    op.src_token_id = srcId;
    op.src_token_generation = srcGen;
    op.src_token_kind = srcKind;
    op.src_token_flags = srcFlags;
    op.src_offset = effSrcOff;
    ops.push_back(op);
}

static BOOL nmv2_sparse_flush_ops(NmV2Device *ffiDev,
                                  const NmV2ResourceInfo &dstRes,
                                  const std::vector<NmV2SparseBindOp> &ops,
                                  NSError **outErr) {
    if (ops.empty()) return YES;
    if (!ffiDev || dstRes.token_id == 0ULL) {
        if (outErr) {
            *outErr = [NSError errorWithDomain:@"NativeAdrenoMetalV2"
                                          code:NM_V2_ERR_INVALID_ARG
                                      userInfo:@{NSLocalizedDescriptionKey: @"sparse bind: invalid device or resource"}];
        }
        return NO;
    }
    size_t idx = 0;
    while (idx < ops.size()) {
        const uint32_t chunk = (uint32_t)std::min<size_t>(ops.size() - idx, kNmV2SparseMaxOpsPerCall);
        const int32_t rc = nm_v2_resource_bind_sparse(
            ffiDev, dstRes.token_id, dstRes.token_generation,
            dstRes.token_kind, dstRes.token_flags,
            ops.data() + idx, chunk);
        if (rc != NM_V2_OK) {
            if (outErr) {
                *outErr = [NSError errorWithDomain:@"NativeAdrenoMetalV2"
                                              code:rc
                                          userInfo:@{NSLocalizedDescriptionKey:
                                              [NSString stringWithFormat:@"nm_v2_resource_bind_sparse failed rc=%d (chunk=%u)", rc, chunk]}];
            }
            return NO;
        }
        idx += chunk;
    }
    return YES;
}

static bool nmv2_sparse_supported_texture_type(MTLTextureType t) {
    switch (t) {
        case MTLTextureType2D:
        case MTLTextureType2DArray:
        case MTLTextureTypeCube:
        case MTLTextureTypeCubeArray:
        case MTLTextureType2DMultisample:
        case MTLTextureType2DMultisampleArray:
        case MTLTextureType3D:
            return true;
        default:
            return false;
    }
}

static bool nmv2_sparse_supported_pixel_format(uint16_t nmFmt) {
    if (nmFmt == NM_FMT_NONE) return false;
    // Exclude multi-planar formats (D32S8, YCbCr) which have separate plane layouts.
    if (nmFmt == NM_FMT_DEPTH32_FLOAT_STENCIL8 ||
        nmFmt == NM_FMT_YCBCR_420V ||
        nmFmt == NM_FMT_YCBCR_420F ||
        nmFmt == NM_FMT_YCBCR_P010 ||
        nmFmt == NM_FMT_GBGR422 ||
        nmFmt == NM_FMT_BGRG422) {
        return false;
    }
    const uint32_t bpb = nm_v2_block_size_bytes(nmFmt);
    return bpb == 1u || bpb == 2u || bpb == 4u || bpb == 8u || bpb == 16u;
}

} // namespace

// ============================================================================
// Pure Macrotile Offset Collectors (Exposed for Direct Unit Testing)
// ============================================================================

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
                                         std::vector<NmV2SparseMacrotileRef> &outRefs) {
    outRefs.clear();
    if (mipLevel >= mipLayout.mip_levels || tileSize.width == 0 || tileSize.height == 0) return;
    const uint32_t bw = std::max<uint32_t>(1u, nm_v2_block_width(nmPixelFormat));
    const uint32_t bh = std::max<uint32_t>(1u, nm_v2_block_height(nmPixelFormat));
    const uint32_t baseCpp = nm_v2_block_size_bytes(nmPixelFormat);
    const uint32_t samples = std::max<uint32_t>(1u, sampleCount);
    const uint32_t cpp = baseCpp * samples;
    const bool isR8G8 = nmv2_sparse_is_r8g8_format(nmPixelFormat, samples);
    uint32_t mtW = 0u, mtH = 0u;
    if (!nmv2_sparse_macrotile_dims(cpp, isR8G8, &mtW, &mtH)) return;

    const uint32_t tileBlocksW = (uint32_t)tileSize.width / bw;
    const uint32_t tileBlocksH = (uint32_t)tileSize.height / bh;
    if (tileBlocksW == 0u || tileBlocksH == 0u) return;

    const uint32_t mipW = std::max<uint32_t>(1u, width0 >> mipLevel);
    const uint32_t mipH = std::max<uint32_t>(1u, height0 >> mipLevel);
    const uint32_t mipBlocksX = nmv2_sparse_ceil_div_u32(mipW, bw);
    const uint32_t mipBlocksY = nmv2_sparse_ceil_div_u32(mipH, bh);
    const uint32_t levelPitch = mipLayout.level_pitch[mipLevel];
    if (levelPitch == 0u) return;

    const uint32_t maxPitchBlocks = levelPitch / cpp;
    const uint32_t mipD = is3D ? std::max<uint32_t>(1u, depth0 >> mipLevel) : 1u;
    if (is3D && tz >= mipD) return;
    const uint64_t planeSize = is3D
        ? ((uint64_t)mipLayout.level_size[mipLevel] / (uint64_t)mipD)
        : (uint64_t)mipLayout.level_size[mipLevel];
    const uint32_t maxPlaneBlocksY = (uint32_t)(planeSize / (uint64_t)levelPitch);

    const uint32_t bx0 = tx * tileBlocksW;
    const uint32_t by0 = ty * tileBlocksH;
    const uint32_t bxEnd = std::min<uint32_t>(bx0 + tileBlocksW,
                                              std::min<uint32_t>(maxPitchBlocks, nmv2_sparse_ceil_div_u32(mipBlocksX, mtW) * mtW));
    const uint32_t byEnd = std::min<uint32_t>(by0 + tileBlocksH,
                                              std::min<uint32_t>(maxPlaneBlocksY, nmv2_sparse_ceil_div_u32(mipBlocksY, mtH) * mtH));
    if (bx0 >= bxEnd || by0 >= byEnd) return;

    uint32_t bankMaskBlocks = 0u, bankShift = 0u;
    nmv2_sparse_bank_swizzle(levelPitch, cpp, isR8G8, mtW, mtH, highestBankBit, ubwcSwizzle,
                             &bankMaskBlocks, &bankShift);

    const uint64_t sliceBase = nmv2_sparse_level_slice_base(mipLayout, is3D, depth0, mipLevel, slice, tz);
    const uint32_t mtPerTileX = std::max<uint32_t>(1u, tileBlocksW / mtW);

    for (uint32_t y = by0; y < byEnd; y += mtH) {
        const uint32_t localMy = (y - by0) / mtH;
        const uint64_t rowBase = sliceBase + (uint64_t)levelPitch * (uint64_t)y;
        const uint64_t xSwizzle = (uint64_t)(y & bankMaskBlocks) << bankShift;
        for (uint32_t x = bx0; x < bxEnd; x += mtW) {
            const uint32_t localMx = (x - bx0) / mtW;
            const uint64_t xOff = ((uint64_t)x * (uint64_t)mtH * (uint64_t)cpp) ^ xSwizzle;
            const uint64_t dstOff = rowBase + xOff;
            if (dstOff + kNmV2SparseHwPageBytes <= mipLayout.total_bo_bytes) {
                outRefs.push_back(NmV2SparseMacrotileRef{
                    dstOff,
                    localMy * mtPerTileX + localMx,
                });
            }
        }
    }
}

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
                                         std::vector<NmV2SparseMacrotileRef> &outRefs) {
    outRefs.clear();
    if (firstMipmapInTail >= mipLevels) return;
    const uint32_t bw = std::max<uint32_t>(1u, nm_v2_block_width(nmPixelFormat));
    const uint32_t bh = std::max<uint32_t>(1u, nm_v2_block_height(nmPixelFormat));
    const uint32_t baseCpp = nm_v2_block_size_bytes(nmPixelFormat);
    const uint32_t samples = std::max<uint32_t>(1u, sampleCount);
    const uint32_t cpp = baseCpp * samples;
    const bool isR8G8 = nmv2_sparse_is_r8g8_format(nmPixelFormat, samples);
    uint32_t mtW = 0u, mtH = 0u;
    if (!nmv2_sparse_macrotile_dims(cpp, isR8G8, &mtW, &mtH)) return;

    uint32_t subIdx = 0u;
    for (uint32_t lvl = firstMipmapInTail; lvl < mipLevels; ++lvl) {
        const uint32_t mipW = std::max<uint32_t>(1u, width0 >> lvl);
        const uint32_t mipH = std::max<uint32_t>(1u, height0 >> lvl);
        const uint32_t mipD = is3D ? std::max<uint32_t>(1u, depth0 >> lvl) : 1u;
        const uint32_t levelPitch = mipLayout.level_pitch[lvl];
        if (levelPitch == 0u) continue;
        const uint32_t maxPitchBlocks = levelPitch / cpp;
        const uint64_t planeSize = is3D
            ? ((uint64_t)mipLayout.level_size[lvl] / (uint64_t)mipD)
            : (uint64_t)mipLayout.level_size[lvl];
        const uint32_t maxPlaneBlocksY = (uint32_t)(planeSize / (uint64_t)levelPitch);

        const uint32_t mipBlocksX = nmv2_sparse_ceil_div_u32(mipW, bw);
        const uint32_t mipBlocksY = nmv2_sparse_ceil_div_u32(mipH, bh);
        const uint32_t bxEnd = std::min<uint32_t>(maxPitchBlocks, nmv2_sparse_ceil_div_u32(mipBlocksX, mtW) * mtW);
        const uint32_t byEnd = std::min<uint32_t>(maxPlaneBlocksY, nmv2_sparse_ceil_div_u32(mipBlocksY, mtH) * mtH);

        uint32_t bankMaskBlocks = 0u, bankShift = 0u;
        nmv2_sparse_bank_swizzle(levelPitch, cpp, isR8G8, mtW, mtH, highestBankBit, ubwcSwizzle,
                                 &bankMaskBlocks, &bankShift);

        for (uint32_t z = 0u; z < mipD; ++z) {
            const uint64_t sliceBase = nmv2_sparse_level_slice_base(mipLayout, is3D, depth0, lvl, slice, z);
            for (uint32_t y = 0u; y < byEnd; y += mtH) {
                const uint64_t rowBase = sliceBase + (uint64_t)levelPitch * (uint64_t)y;
                const uint64_t xSwizzle = (uint64_t)(y & bankMaskBlocks) << bankShift;
                for (uint32_t x = 0u; x < bxEnd; x += mtW) {
                    const uint64_t xOff = ((uint64_t)x * (uint64_t)mtH * (uint64_t)cpp) ^ xSwizzle;
                    const uint64_t dstOff = rowBase + xOff;
                    if (dstOff + kNmV2SparseHwPageBytes <= mipLayout.total_bo_bytes) {
                        outRefs.push_back(NmV2SparseMacrotileRef{dstOff, subIdx++});
                    }
                }
            }
        }
    }
}

// ============================================================================
// Device-Level Sparse Queries & Layout Planning
// ============================================================================

BOOL nmv2_device_supports_sparse(NmV2Device *ffiDev) {
    if (!ffiDev) return NO;
    return (nm_v2_device_sparse_caps(ffiDev) & 1u) != 0u;
}

BOOL nmv2_device_sparse_prr_active(NmV2Device *ffiDev) {
    if (!ffiDev) return NO;
    return (nm_v2_device_sparse_caps(ffiDev) & 2u) != 0u;
}

NSUInteger nmv2_sparse_page_size_bytes(MTLSparsePageSize sparsePageSize) {
    switch (sparsePageSize) {
        case MTLSparsePageSize16:  return 16384u;
        case MTLSparsePageSize64:  return 65536u;
        case MTLSparsePageSize256: return 262144u;
        default:                   return 0u;
    }
}

MTLSparsePageSize nmv2_sparse_effective_page_size(MTLSparsePageSize requested) {
    if (nmv2_sparse_page_size_bytes(requested) != 0u) return requested;
    return MTLSparsePageSize16;
}

NSUInteger nmv2_sparse_page_size_bytes_or_default(MTLSparsePageSize sparsePageSize) {
    const NSUInteger exact = nmv2_sparse_page_size_bytes(sparsePageSize);
    return exact ? exact : 16384u;
}

MTLSize nmv2_sparse_tile_size(MTLTextureType textureType,
                              MTLPixelFormat pixelFormat,
                              NSUInteger sampleCount,
                              MTLSparsePageSize sparsePageSize) {
    if (!nmv2_sparse_supported_texture_type(textureType)) {
        return MTLSizeMake(0, 0, 0);
    }
    const NSUInteger pageBytes = nmv2_sparse_page_size_bytes(sparsePageSize);
    if (pageBytes == 0u) return MTLSizeMake(0, 0, 0);

    const NSUInteger samples = sampleCount ? sampleCount : 1u;
    if (samples != 1u && samples != 2u && samples != 4u) {
        return MTLSizeMake(0, 0, 0);
    }
    const uint16_t nmFmt = nm_v2_map_pixel_format_for_sparse(pixelFormat);
    if (!nmv2_sparse_supported_pixel_format(nmFmt)) {
        return MTLSizeMake(0, 0, 0);
    }
    const uint32_t bw = std::max<uint32_t>(1u, nm_v2_block_width(nmFmt));
    const uint32_t bh = std::max<uint32_t>(1u, nm_v2_block_height(nmFmt));
    const uint32_t bpb = nm_v2_block_size_bytes(nmFmt);
    const uint32_t effCpp = bpb * (uint32_t)samples;
    if (effCpp == 0u || (pageBytes % effCpp) != 0u) {
        return MTLSizeMake(0, 0, 0);
    }
    // Exact Apple Silicon / Adreno 4 KiB macrotile-aligned tile geometry:
    //   blocksPerPage = pageBytes / effCpp (power of 2 = 2^k)
    //   blocksW = 2^ceil(k/2), blocksH = 2^floor(k/2), depth = 1
    const uint32_t blocksPerPage = (uint32_t)(pageBytes / effCpp);
    if (blocksPerPage == 0u || (blocksPerPage & (blocksPerPage - 1u)) != 0u) {
        return MTLSizeMake(0, 0, 0);
    }
    const uint32_t k = nmv2_sparse_log2_u32(blocksPerPage);
    const uint32_t blocksW = 1u << ((k + 1u) / 2u);
    const uint32_t blocksH = 1u << (k / 2u);
    return MTLSizeMake((NSUInteger)blocksW * (NSUInteger)bw,
                       (NSUInteger)blocksH * (NSUInteger)bh,
                       1u);
}

void nmv2_convert_sparse_pixel_regions(const MTLRegion *pixelRegions,
                                       MTLRegion *tileRegions,
                                       MTLSize tileSize,
                                       MTLSparseTextureRegionAlignmentMode mode,
                                       NSUInteger numRegions) {
    if (!pixelRegions || !tileRegions || numRegions == 0u) return;
    const NSUInteger tw = tileSize.width ? tileSize.width : 1u;
    const NSUInteger th = tileSize.height ? tileSize.height : 1u;
    const NSUInteger td = tileSize.depth ? tileSize.depth : 1u;
    for (NSUInteger i = 0; i < numRegions; ++i) {
        const MTLRegion &p = pixelRegions[i];
        MTLRegion t{};
        if (mode == MTLSparseTextureRegionAlignmentModeOutward) {
            const NSUInteger ox = p.origin.x / tw;
            const NSUInteger oy = p.origin.y / th;
            const NSUInteger oz = p.origin.z / td;
            const NSUInteger ex = (p.origin.x + p.size.width + tw - 1u) / tw;
            const NSUInteger ey = (p.origin.y + p.size.height + th - 1u) / th;
            const NSUInteger ez = (p.origin.z + p.size.depth + td - 1u) / td;
            t.origin = MTLOriginMake(ox, oy, oz);
            t.size = MTLSizeMake(ex > ox ? (ex - ox) : 0u,
                                 ey > oy ? (ey - oy) : 0u,
                                 ez > oz ? (ez - oz) : 0u);
        } else {
            const NSUInteger ox = (p.origin.x + tw - 1u) / tw;
            const NSUInteger oy = (p.origin.y + th - 1u) / th;
            const NSUInteger oz = (p.origin.z + td - 1u) / td;
            const NSUInteger ex = (p.origin.x + p.size.width) / tw;
            const NSUInteger ey = (p.origin.y + p.size.height) / th;
            const NSUInteger ez = (p.origin.z + p.size.depth) / td;
            t.origin = MTLOriginMake(ox, oy, oz);
            t.size = MTLSizeMake(ex > ox ? (ex - ox) : 0u,
                                 ey > oy ? (ey - oy) : 0u,
                                 ez > oz ? (ez - oz) : 0u);
        }
        tileRegions[i] = t;
    }
}

void nmv2_convert_sparse_tile_regions(const MTLRegion *tileRegions,
                                      MTLRegion *pixelRegions,
                                      MTLSize tileSize,
                                      NSUInteger numRegions) {
    if (!tileRegions || !pixelRegions || numRegions == 0u) return;
    for (NSUInteger i = 0; i < numRegions; ++i) {
        const MTLRegion &t = tileRegions[i];
        pixelRegions[i] = MTLRegionMake3D(
            t.origin.x * tileSize.width,
            t.origin.y * tileSize.height,
            t.origin.z * tileSize.depth,
            t.size.width * tileSize.width,
            t.size.height * tileSize.height,
            t.size.depth * tileSize.depth);
    }
}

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
                                     uint64_t *outTotalBoBytes) {
    if (!desc || desc.width == 0 || desc.height == 0) return NO;
    const MTLSparsePageSize effPageSize = nmv2_sparse_effective_page_size(sparsePageSize);
    const uint64_t pageBytes = (uint64_t)nmv2_sparse_page_size_bytes(effPageSize);
    const uint32_t samples = desc.sampleCount ? (uint32_t)desc.sampleCount : 1u;
    const MTLSize tileSize = nmv2_sparse_tile_size(desc.textureType, desc.pixelFormat, samples, effPageSize);
    if (tileSize.width == 0 || tileSize.height == 0 || tileSize.depth == 0) return NO;

    const uint16_t nmFmt = nm_v2_map_pixel_format_for_sparse(desc.pixelFormat);
    if (!nmv2_sparse_supported_pixel_format(nmFmt)) return NO;

    const NSUInteger mips = desc.mipmapLevelCount ? desc.mipmapLevelCount : 1u;
    if (mips == 0u || mips > 15u) return NO;
    const BOOL is3D = (desc.textureType == MTLTextureType3D);
    if (samples > 1u && (mips > 1u || is3D)) return NO;

    uint32_t slices = 1u;
    if (!is3D) {
        const NSUInteger arr = desc.arrayLength ? desc.arrayLength : 1u;
        const NSUInteger faces = (desc.textureType == MTLTextureTypeCube ||
                                  desc.textureType == MTLTextureTypeCubeArray) ? 6u : 1u;
        slices = (uint32_t)(arr * faces);
    }

    NmV2LinearMipLayout ml{};
    if (is3D) {
        if (!nm_v2_compute_sparse_3d_tiled63_layout(desc, nmFmt, mips, &ml)) {
            return NO;
        }
    } else if (samples > 1u) {
        NmA740Tiled63Layout tiled{};
        if (nm_a740_compute_tiled63_layout((uint32_t)desc.width, (uint32_t)desc.height,
                                           nmFmt, samples, slices, &tiled) != NM_EMIT_OK) {
            return NO;
        }
        ml.width0 = (uint32_t)desc.width;
        ml.height0 = (uint32_t)desc.height;
        ml.mip_levels = 1u;
        ml.array_layers = slices;
        ml.cpp = tiled.cpp;
        ml.pitchalign_shift = tiled.pitchalign_rel + 6u;
        ml.level_offset[0] = 0u;
        ml.level_pitch[0] = tiled.pixel_pitch;
        ml.level_size[0] = tiled.layer_size;
        ml.layer_size_bytes = tiled.layer_size;
        ml.total_bo_bytes = tiled.total_bo_bytes;
    } else {
        if (nm_v2_compute_tiled63_mip_layout((uint32_t)desc.width, (uint32_t)desc.height,
                                             nmFmt, (uint32_t)mips, slices, &ml) != NM_V2_OK) {
            return NO;
        }
    }

    // Determine firstMipmapInTail: first mip level whose width < tileSize.width OR height < tileSize.height.
    // If all mips are >= tileSize, firstMipmapInTail == mips and tailSizeInBytes == 0.
    uint32_t firstTail = (uint32_t)mips;
    for (uint32_t l = 0u; l < (uint32_t)mips; ++l) {
        const uint32_t lw = std::max<uint32_t>(1u, (uint32_t)desc.width >> l);
        const uint32_t lh = std::max<uint32_t>(1u, (uint32_t)desc.height >> l);
        if (lw < tileSize.width || lh < tileSize.height) {
            firstTail = l;
            break;
        }
    }

    uint64_t tailBytes = 0ULL;
    if (firstTail < (uint32_t)mips) {
        std::vector<NmV2SparseMacrotileRef> tailRefs;
        const uint32_t depth0 = is3D ? (uint32_t)(desc.depth ? desc.depth : 1u) : 1u;
        nmv2_sparse_collect_tail_macrotiles(nmFmt, (uint32_t)desc.width, (uint32_t)desc.height,
                                            depth0, samples, is3D, ml, firstTail, (uint32_t)mips,
                                            0u, 0u, 0u, tailRefs);
        const uint64_t rawTailBytes = (uint64_t)tailRefs.size() * kNmV2SparseHwPageBytes;
        tailBytes = nmv2_sparse_align_up_u64(std::max<uint64_t>(rawTailBytes, kNmV2SparseHwPageBytes), pageBytes);
    }

    if (outNmFmt) *outNmFmt = nmFmt;
    if (outEffSampleCount) *outEffSampleCount = samples;
    if (outMipLayout) *outMipLayout = ml;
    if (outTileSize) *outTileSize = tileSize;
    if (outFirstMipmapInTail) *outFirstMipmapInTail = firstTail;
    if (outTailSizeInBytes) *outTailSizeInBytes = tailBytes;
    if (outLayerSizeBytes) *outLayerSizeBytes = ml.layer_size_bytes;
    if (outPitch0) *outPitch0 = ml.level_pitch[0];
    if (outTotalBoBytes) *outTotalBoBytes = ml.total_bo_bytes;
    return YES;
}

// ============================================================================
// NMV2SparseHeapPool
// ============================================================================

@implementation NMV2SparseHeapPool {
    std::mutex _mu;
    NmV2ResourceInfo _resInfo;
    uint64_t _pageSizeBytes;
    uint32_t _totalPages;
    uint32_t _allocatedPages;
    std::vector<uint32_t> _freePages;
    std::vector<uint8_t> _inUse;
}

- (nullable instancetype)initWithResourceInfo:(NmV2ResourceInfo)resInfo
                                pageSizeBytes:(uint64_t)pageSizeBytes {
    if (resInfo.token_id == 0ULL || pageSizeBytes < kNmV2SparseHwPageBytes ||
        (pageSizeBytes & (kNmV2SparseHwPageBytes - 1ULL)) != 0ULL ||
        resInfo.size_bytes < pageSizeBytes) {
        return nil;
    }
    self = [super init];
    if (!self) return nil;
    _resInfo = resInfo;
    _pageSizeBytes = pageSizeBytes;
    const uint64_t count64 = resInfo.size_bytes / pageSizeBytes;
    _totalPages = (count64 > (uint64_t)UINT32_MAX - 1u) ? (UINT32_MAX - 1u) : (uint32_t)count64;
    _allocatedPages = 0u;
    _freePages.reserve(_totalPages);
    _inUse.assign(_totalPages, 0u);
    for (uint32_t i = _totalPages; i > 0u; --i) {
        _freePages.push_back(i - 1u);
    }
    return self;
}

- (uint64_t)pageSizeBytes { return _pageSizeBytes; }
- (uint32_t)totalPages { return _totalPages; }
- (NmV2ResourceInfo)heapResInfo { return _resInfo; }

- (uint64_t)usedBytes {
    std::lock_guard<std::mutex> g(_mu);
    return (uint64_t)_allocatedPages * _pageSizeBytes;
}

- (uint64_t)freeBytes {
    std::lock_guard<std::mutex> g(_mu);
    return (uint64_t)_freePages.size() * _pageSizeBytes;
}

- (BOOL)allocatePage:(uint32_t *)outPageIndex {
    if (!outPageIndex) return NO;
    std::lock_guard<std::mutex> g(_mu);
    if (_freePages.empty()) return NO;
    const uint32_t idx = _freePages.back();
    _freePages.pop_back();
    _inUse[idx] = 1u;
    _allocatedPages += 1u;
    *outPageIndex = idx;
    return YES;
}

- (void)freePage:(uint32_t)pageIndex {
    std::lock_guard<std::mutex> g(_mu);
    if (pageIndex >= _totalPages || _inUse[pageIndex] == 0u) return;
    _inUse[pageIndex] = 0u;
    if (_allocatedPages > 0u) _allocatedPages -= 1u;
    _freePages.push_back(pageIndex);
}

- (uint64_t)byteOffsetForPage:(uint32_t)pageIndex {
    return (uint64_t)pageIndex * _pageSizeBytes;
}

@end

// ============================================================================
// NMV2SparseTextureState
// ============================================================================

@implementation NMV2SparseTextureState {
@public
    std::mutex _mu;
    NMV2SparseHeapPool *_pool;
    MTLSparsePageSize _sparsePageSize;
    uint64_t _pageSizeBytes;
    MTLSize _tileSize;
    uint32_t _firstMipmapInTail;
    uint64_t _tailSizeInBytes;
    uint32_t _tailPageCount;
    uint32_t _mipLevels;
    uint32_t _slices;
    uint32_t _width0;
    uint32_t _height0;
    uint32_t _depth0;
    uint32_t _sampleCount;
    uint16_t _nmPixelFormat;
    BOOL _is3D;
    MTLTextureType _textureType;
    MTLPixelFormat _pixelFormat;
    NmV2LinearMipLayout _mipLayout;
    uint32_t _highestBankBit;
    uint32_t _ubwcSwizzle;

    uint32_t _tilesX[16];
    uint32_t _tilesY[16];
    uint32_t _tilesZ[16];
    uint32_t _mipBaseIdx[16];
    uint32_t _tilesPerSlice;
    std::vector<uint32_t> _tileHeapPage;   // size = _slices * _tilesPerSlice
    std::vector<uint32_t> _tailHeapPages;  // size = _slices * _tailPageCount
}

- (NMV2SparseHeapPool *)pool { return _pool; }
- (MTLSparsePageSize)sparsePageSize { return _sparsePageSize; }
- (uint64_t)pageSizeBytes { return _pageSizeBytes; }
- (MTLSize)tileSize { return _tileSize; }
- (NSUInteger)firstMipmapInTail { return (NSUInteger)_firstMipmapInTail; }
- (NSUInteger)tailSizeInBytes { return (NSUInteger)_tailSizeInBytes; }
- (uint32_t)mipLevels { return _mipLevels; }
- (uint32_t)slices { return _slices; }
- (uint32_t)width0 { return _width0; }
- (uint32_t)height0 { return _height0; }
- (uint32_t)depth0 { return _depth0; }
- (uint32_t)sampleCount { return _sampleCount; }
- (uint16_t)nmPixelFormat { return _nmPixelFormat; }
- (BOOL)is3D { return _is3D; }
- (MTLTextureType)textureType { return _textureType; }
- (MTLPixelFormat)pixelFormat { return _pixelFormat; }
- (NmV2LinearMipLayout)mipLayout { return _mipLayout; }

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
                          ubwcSwizzle:(uint32_t)ubwcSwizzle {
    if (!pool || !desc || !mipLayout || mipLevels == 0u || mipLevels > 15u || slices == 0u ||
        tileSize.width == 0u || tileSize.height == 0u) {
        return nil;
    }
    self = [super init];
    if (!self) return nil;
    _pool = pool;
    _sparsePageSize = sparsePageSize;
    _pageSizeBytes = pool.pageSizeBytes;
    _tileSize = tileSize;
    _firstMipmapInTail = firstMipmapInTail;
    _tailSizeInBytes = tailSizeInBytes;
    _tailPageCount = (_pageSizeBytes > 0ULL && tailSizeInBytes > 0ULL)
        ? (uint32_t)(tailSizeInBytes / _pageSizeBytes)
        : 0u;
    _mipLevels = mipLevels;
    _slices = slices;
    _width0 = (uint32_t)desc.width;
    _height0 = (uint32_t)desc.height;
    _depth0 = (desc.textureType == MTLTextureType3D) ? (uint32_t)(desc.depth ? desc.depth : 1u) : 1u;
    _sampleCount = sampleCount ? sampleCount : 1u;
    _nmPixelFormat = nmPixelFormat;
    _is3D = (desc.textureType == MTLTextureType3D);
    _textureType = desc.textureType;
    _pixelFormat = desc.pixelFormat;
    _mipLayout = *mipLayout;
    _highestBankBit = highestBankBit;
    _ubwcSwizzle = ubwcSwizzle;

    memset(_tilesX, 0, sizeof(_tilesX));
    memset(_tilesY, 0, sizeof(_tilesY));
    memset(_tilesZ, 0, sizeof(_tilesZ));
    memset(_mipBaseIdx, 0, sizeof(_mipBaseIdx));

    uint64_t perSlice = 0ULL;
    for (uint32_t l = 0u; l < _mipLevels; ++l) {
        _mipBaseIdx[l] = (uint32_t)perSlice;
        if (l >= _firstMipmapInTail) continue;
        const uint32_t lw = std::max<uint32_t>(1u, _width0 >> l);
        const uint32_t lh = std::max<uint32_t>(1u, _height0 >> l);
        const uint32_t ld = _is3D ? std::max<uint32_t>(1u, _depth0 >> l) : 1u;
        _tilesX[l] = nmv2_sparse_ceil_div_u32(lw, (uint32_t)_tileSize.width);
        _tilesY[l] = nmv2_sparse_ceil_div_u32(lh, (uint32_t)_tileSize.height);
        _tilesZ[l] = nmv2_sparse_ceil_div_u32(ld, (uint32_t)(_tileSize.depth ? _tileSize.depth : 1u));
        const uint64_t mipTiles = (uint64_t)_tilesX[l] * (uint64_t)_tilesY[l] * (uint64_t)_tilesZ[l];
        if (perSlice > (1ULL << 26) || mipTiles > (1ULL << 26)) {
            return nil;
        }
        perSlice += mipTiles;
    }
    if (perSlice * (uint64_t)_slices > (1ULL << 26)) {
        return nil;
    }
    _tilesPerSlice = (uint32_t)perSlice;
    _tileHeapPage.assign((size_t)_slices * (size_t)_tilesPerSlice, kNmV2SparseUnmappedPage);
    _tailHeapPages.assign((size_t)_slices * (size_t)_tailPageCount, kNmV2SparseUnmappedPage);
    return self;
}

- (void)releaseAllHeapPages {
    std::lock_guard<std::mutex> g(_mu);
    for (uint32_t &p : _tileHeapPage) {
        if (p != kNmV2SparseUnmappedPage) {
            [_pool freePage:p];
            p = kNmV2SparseUnmappedPage;
        }
    }
    for (uint32_t &p : _tailHeapPages) {
        if (p != kNmV2SparseUnmappedPage) {
            [_pool freePage:p];
            p = kNmV2SparseUnmappedPage;
        }
    }
}

- (void)dealloc {
    [self releaseAllHeapPages];
}

// Caller MUST hold `_mu`.
- (BOOL)_tileIndexForSlice:(uint32_t)slice
                  mipLevel:(uint32_t)mipLevel
                        tx:(uint32_t)tx
                        ty:(uint32_t)ty
                        tz:(uint32_t)tz
                    outIdx:(size_t *)outIdx {
    if (slice >= _slices || mipLevel >= _firstMipmapInTail || mipLevel >= _mipLevels) return NO;
    if (tx >= _tilesX[mipLevel] || ty >= _tilesY[mipLevel] || tz >= _tilesZ[mipLevel]) return NO;
    const size_t idx = (size_t)slice * (size_t)_tilesPerSlice +
                       (size_t)_mipBaseIdx[mipLevel] +
                       ((size_t)tz * (size_t)_tilesY[mipLevel] + (size_t)ty) * (size_t)_tilesX[mipLevel] +
                       (size_t)tx;
    if (idx >= _tileHeapPage.size()) return NO;
    *outIdx = idx;
    return YES;
}

// Caller MUST hold `_mu`.
- (void)_appendTileOpsForSlice:(uint32_t)slice
                      mipLevel:(uint32_t)mipLevel
                            tx:(uint32_t)tx
                            ty:(uint32_t)ty
                            tz:(uint32_t)tz
                    heapPageOrUnmap:(uint32_t)heapPage
                         outOps:(std::vector<NmV2SparseBindOp> &)outOps {
    std::vector<NmV2SparseMacrotileRef> refs;
    nmv2_sparse_collect_tile_macrotiles(
        _nmPixelFormat, _width0, _height0, _depth0, _sampleCount, _is3D,
        _mipLayout, mipLevel, slice, _tileSize, tx, ty, tz,
        _highestBankBit, _ubwcSwizzle, refs);
    if (refs.empty()) return;
    const BOOL isMap = (heapPage != kNmV2SparseUnmappedPage);
    const NmV2ResourceInfo heapRes = _pool.heapResInfo;
    const uint64_t heapPageBase = isMap ? [_pool byteOffsetForPage:heapPage] : 0ULL;
    const uint32_t hwPagesPerTile = (uint32_t)(_pageSizeBytes / kNmV2SparseHwPageBytes);
    for (const NmV2SparseMacrotileRef &r : refs) {
        if (isMap && r.subPageIndex >= hwPagesPerTile) continue;
        nmv2_sparse_append_op_coalesced(
            outOps,
            r.dstOffset,
            kNmV2SparseHwPageBytes,
            isMap ? &heapRes : nullptr,
            isMap ? (heapPageBase + (uint64_t)r.subPageIndex * kNmV2SparseHwPageBytes) : 0ULL);
    }
}

// Caller MUST hold `_mu`.
- (void)_applyRegionLocked:(MTLRegion)region
                  mipLevel:(uint32_t)mipLevel
                     slice:(uint32_t)slice
                      mode:(MTLSparseTextureMappingMode)mode
                    outOps:(std::vector<NmV2SparseBindOp> &)outOps {
    if (slice >= _slices || mipLevel >= _mipLevels) return;
    if (region.size.width == 0 || region.size.height == 0 || region.size.depth == 0) return;

    // Mip tail mapping / unmapping: Metal maps/unmaps the entire tail for `slice` when mipLevel >= firstMipmapInTail.
    if (mipLevel >= _firstMipmapInTail) {
        if (_tailPageCount == 0u) return;
        const size_t tailBase = (size_t)slice * (size_t)_tailPageCount;
        std::vector<NmV2SparseMacrotileRef> tailRefs;
        nmv2_sparse_collect_tail_macrotiles(
            _nmPixelFormat, _width0, _height0, _depth0, _sampleCount, _is3D,
            _mipLayout, _firstMipmapInTail, _mipLevels, slice,
            _highestBankBit, _ubwcSwizzle, tailRefs);
        if (tailRefs.empty()) return;

        const uint32_t hwPagesPerSlot = (uint32_t)(_pageSizeBytes / kNmV2SparseHwPageBytes);
        if (mode == MTLSparseTextureMappingModeMap) {
            // Check if already mapped (all tail slots valid).
            bool alreadyMapped = true;
            for (uint32_t k = 0u; k < _tailPageCount; ++k) {
                if (_tailHeapPages[tailBase + k] == kNmV2SparseUnmappedPage) {
                    alreadyMapped = false;
                    break;
                }
            }
            if (alreadyMapped) return;

            std::vector<uint32_t> newSlots(_tailPageCount, kNmV2SparseUnmappedPage);
            bool allocOk = true;
            for (uint32_t k = 0u; k < _tailPageCount; ++k) {
                if (_tailHeapPages[tailBase + k] != kNmV2SparseUnmappedPage) {
                    newSlots[k] = _tailHeapPages[tailBase + k];
                } else if (![_pool allocatePage:&newSlots[k]]) {
                    allocOk = false;
                    break;
                }
            }
            if (!allocOk) {
                for (uint32_t k = 0u; k < _tailPageCount; ++k) {
                    if (newSlots[k] != kNmV2SparseUnmappedPage &&
                        _tailHeapPages[tailBase + k] == kNmV2SparseUnmappedPage) {
                        [_pool freePage:newSlots[k]];
                    }
                }
                return;
            }
            const NmV2ResourceInfo heapRes = _pool.heapResInfo;
            for (uint32_t k = 0u; k < _tailPageCount; ++k) {
                _tailHeapPages[tailBase + k] = newSlots[k];
            }
            for (const NmV2SparseMacrotileRef &r : tailRefs) {
                const uint32_t slotIdx = r.subPageIndex / hwPagesPerSlot;
                const uint32_t inSlot = r.subPageIndex % hwPagesPerSlot;
                if (slotIdx >= _tailPageCount) continue;
                const uint64_t srcOff = [_pool byteOffsetForPage:newSlots[slotIdx]] +
                                        (uint64_t)inSlot * kNmV2SparseHwPageBytes;
                nmv2_sparse_append_op_coalesced(outOps, r.dstOffset, kNmV2SparseHwPageBytes, &heapRes, srcOff);
            }
        } else {
            bool anyMapped = false;
            for (uint32_t k = 0u; k < _tailPageCount; ++k) {
                if (_tailHeapPages[tailBase + k] != kNmV2SparseUnmappedPage) {
                    anyMapped = true;
                    [_pool freePage:_tailHeapPages[tailBase + k]];
                    _tailHeapPages[tailBase + k] = kNmV2SparseUnmappedPage;
                }
            }
            if (!anyMapped) return;
            for (const NmV2SparseMacrotileRef &r : tailRefs) {
                nmv2_sparse_append_op_coalesced(outOps, r.dstOffset, kNmV2SparseHwPageBytes, nullptr, 0ULL);
            }
        }
        return;
    }

    const uint32_t tx0 = (uint32_t)region.origin.x;
    const uint32_t ty0 = (uint32_t)region.origin.y;
    const uint32_t tz0 = (uint32_t)region.origin.z;
    const uint32_t txEnd = std::min<uint32_t>(_tilesX[mipLevel], tx0 + (uint32_t)region.size.width);
    const uint32_t tyEnd = std::min<uint32_t>(_tilesY[mipLevel], ty0 + (uint32_t)region.size.height);
    const uint32_t tzEnd = std::min<uint32_t>(_tilesZ[mipLevel], tz0 + (uint32_t)region.size.depth);

    for (uint32_t tz = tz0; tz < tzEnd; ++tz) {
        for (uint32_t ty = ty0; ty < tyEnd; ++ty) {
            for (uint32_t tx = tx0; tx < txEnd; ++tx) {
                size_t idx = 0;
                if (![self _tileIndexForSlice:slice mipLevel:mipLevel tx:tx ty:ty tz:tz outIdx:&idx]) {
                    continue;
                }
                const uint32_t curPage = _tileHeapPage[idx];
                if (mode == MTLSparseTextureMappingModeMap) {
                    if (curPage != kNmV2SparseUnmappedPage) continue;
                    uint32_t newPage = kNmV2SparseUnmappedPage;
                    if (![_pool allocatePage:&newPage]) continue;
                    _tileHeapPage[idx] = newPage;
                    [self _appendTileOpsForSlice:slice mipLevel:mipLevel tx:tx ty:ty tz:tz
                                 heapPageOrUnmap:newPage outOps:outOps];
                } else {
                    if (curPage == kNmV2SparseUnmappedPage) continue;
                    _tileHeapPage[idx] = kNmV2SparseUnmappedPage;
                    [_pool freePage:curPage];
                    [self _appendTileOpsForSlice:slice mipLevel:mipLevel tx:tx ty:ty tz:tz
                                 heapPageOrUnmap:kNmV2SparseUnmappedPage outOps:outOps];
                }
            }
        }
    }
}

@end

// ============================================================================
// NMV2SparseBufferState & Direct Buffer Bind Helper
// ============================================================================

@implementation NMV2SparseBufferState {
    MTLSparsePageSize _sparsePageSize;
    uint64_t _pageSizeBytes;
    uint64_t _lengthBytes;
}

- (MTLSparsePageSize)sparsePageSize { return _sparsePageSize; }
- (uint64_t)pageSizeBytes { return _pageSizeBytes; }
- (uint64_t)lengthBytes { return _lengthBytes; }

- (nullable instancetype)initWithSparsePageSize:(MTLSparsePageSize)sparsePageSize
                                    lengthBytes:(uint64_t)lengthBytes {
    const uint64_t pageBytes = (uint64_t)nmv2_sparse_page_size_bytes(sparsePageSize);
    if (pageBytes == 0ULL || lengthBytes == 0ULL) return nil;
    self = [super init];
    if (!self) return nil;
    _sparsePageSize = sparsePageSize;
    _pageSizeBytes = pageBytes;
    _lengthBytes = lengthBytes;
    return self;
}

@end

extern "C" __attribute__((visibility("default")))
BOOL nmv2_sparse_bind_buffer(id<MTLDevice> device,
                             id<MTLBuffer> sparseBuf,
                             uint64_t dstOffset,
                             uint64_t bytes,
                             id<MTLBuffer> backingBuf,
                             uint64_t backingOffset) {
    NmV2Device *ffiDev = nm_v2_get_ffi_device(device);
    if (!ffiDev || !sparseBuf || bytes == 0ULL) return NO;
    if ((dstOffset & (kNmV2SparseHwPageBytes - 1ULL)) != 0ULL ||
        (bytes & (kNmV2SparseHwPageBytes - 1ULL)) != 0ULL ||
        (backingBuf && (backingOffset & (kNmV2SparseHwPageBytes - 1ULL)) != 0ULL)) {
        return NO;
    }
    NmV2ResourceInfo dstRes{};
    if (!nm_v2_buffer_get_res_info(sparseBuf, &dstRes, nullptr, nullptr) || dstRes.token_id == 0ULL) {
        return NO;
    }
    NmV2ResourceInfo srcRes{};
    const NmV2ResourceInfo *srcPtr = nullptr;
    if (backingBuf) {
        if (!nm_v2_buffer_get_res_info(backingBuf, &srcRes, nullptr, nullptr) || srcRes.token_id == 0ULL) {
            return NO;
        }
        srcPtr = &srcRes;
    }
    NmV2SparseBindOp op{};
    op.dst_offset = dstOffset;
    op.bytes = bytes;
    if (srcPtr) {
        op.src_token_id = srcPtr->token_id;
        op.src_token_generation = srcPtr->token_generation;
        op.src_token_kind = srcPtr->token_kind;
        op.src_token_flags = srcPtr->token_flags;
        op.src_offset = backingOffset;
    }
    (void)nm_v2_device_wait_idle(ffiDev, 5000000000ULL);
    return nm_v2_resource_bind_sparse(ffiDev, dstRes.token_id, dstRes.token_generation,
                                      dstRes.token_kind, dstRes.token_flags, &op, 1u) == NM_V2_OK;
}

// ============================================================================
// NMV2ResourceStateCommandEncoder
// ============================================================================

enum class NmV2RseOpKind : uint8_t {
    UpdateRegion = 0,
    UpdateIndirect = 1,
    MoveMappings = 2,
};

@interface NMV2RseRecordedOp : NSObject {
@public
    NmV2RseOpKind _kind;
    id<MTLTexture> _texture;
    MTLSparseTextureMappingMode _mode;
    MTLRegion _region;
    NSUInteger _mipLevel;
    NSUInteger _slice;

    // Indirect
    id<MTLBuffer> _indirectBuffer;
    id<MTLBuffer> _indirectStaging;
    NSUInteger _indirectOffset;
    uint64_t _indirectCopyBytes;

    // Move
    id<MTLTexture> _dstTexture;
    NSUInteger _dstSlice;
    NSUInteger _dstLevel;
    MTLOrigin _dstOrigin;
}
@end
@implementation NMV2RseRecordedOp
@end

@interface NMV2ResourceStateCommandEncoder : NSObject <MTLResourceStateCommandEncoder> {
@public
    id<MTLCommandBuffer> _cmdBuf;
    __weak id<MTLDevice> _device;
    NSString *_label;
    NSMutableArray<NMV2RseRecordedOp *> *_ops;
    NSMutableArray<id<MTLFence>> *_updateFences;
    NSMutableArray *_endCounterSamples;
    BOOL _ended;
}
@property(copy, nullable) NSString *label;
@end

@implementation NMV2ResourceStateCommandEncoder
@synthesize label = _label;

- (id<MTLDevice>)device { return _device; }

- (void)insertDebugSignpost:(NSString *)string { (void)string; }
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}
- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages
                   beforeStages:(MTLStages)beforeStages {
    (void)afterQueueStages; (void)beforeStages;
    if (_ended || !_cmdBuf) return;
    (void)nm_v2_cb_emit_sparse_cache_invalidate(_cmdBuf);
}

- (void)updateFence:(id<MTLFence>)fence {
    if (_ended || !fence || !_cmdBuf) return;
    // Defer fence update until after sparse ops & GPU cache invalidation in endEncoding.
    [_updateFences addObject:fence];
}

- (void)waitForFence:(id<MTLFence>)fence {
    if (_ended || !fence || !_cmdBuf) return;
    (void)nm_v2_cb_sparse_fence_sync(_cmdBuf, fence, NO);
}

- (void)updateTextureMapping:(id<MTLTexture>)texture
                        mode:(const MTLSparseTextureMappingMode)mode
                      region:(const MTLRegion)region
                    mipLevel:(const NSUInteger)mipLevel
                       slice:(const NSUInteger)slice {
    if (_ended || !texture) return;
    if (region.size.width == 0 || region.size.height == 0 || region.size.depth == 0) return;
    NMV2RseRecordedOp *op = [[NMV2RseRecordedOp alloc] init];
    op->_kind = NmV2RseOpKind::UpdateRegion;
    op->_texture = texture;
    op->_mode = mode;
    op->_region = region;
    op->_mipLevel = mipLevel;
    op->_slice = slice;
    [_ops addObject:op];
}

- (void)updateTextureMappings:(id<MTLTexture>)texture
                         mode:(const MTLSparseTextureMappingMode)mode
                      regions:(const MTLRegion *)regions
                    mipLevels:(const NSUInteger *)mipLevels
                       slices:(const NSUInteger *)slices
                   numRegions:(NSUInteger)numRegions {
    if (_ended || !texture || !regions || !mipLevels || !slices || numRegions == 0u) return;
    for (NSUInteger i = 0; i < numRegions; ++i) {
        [self updateTextureMapping:texture mode:mode region:regions[i]
                          mipLevel:mipLevels[i] slice:slices[i]];
    }
}

- (void)updateTextureMapping:(id<MTLTexture>)texture
                        mode:(const MTLSparseTextureMappingMode)mode
              indirectBuffer:(id<MTLBuffer>)indirectBuffer
        indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (_ended || !texture || !indirectBuffer) return;
    NmV2ResourceInfo bufRes{};
    void *cpuPtr = nullptr;
    uint64_t bufLen = 0ULL;
    if (!nm_v2_buffer_get_res_info(indirectBuffer, &bufRes, &cpuPtr, &bufLen)) return;
    if ((uint64_t)indirectBufferOffset + sizeof(uint32_t) > bufLen) return;

    NMV2RseRecordedOp *op = [[NMV2RseRecordedOp alloc] init];
    op->_kind = NmV2RseOpKind::UpdateIndirect;
    op->_texture = texture;
    op->_mode = mode;
    op->_indirectBuffer = indirectBuffer;
    op->_indirectOffset = indirectBufferOffset;
    if (!cpuPtr) {
        // MTLStorageModePrivate indirect buffer: stage via GPU blit before the CPU sparse-bind drain!
        const uint64_t avail = bufLen - (uint64_t)indirectBufferOffset;
        const uint64_t maxSpan = sizeof(uint32_t) + (uint64_t)kNmV2SparseMaxIndirectMappings * sizeof(MTLMapIndirectArguments);
        const uint64_t copyBytes = std::min<uint64_t>(avail, maxSpan);
        id<MTLBuffer> staging = nil;
        if (nm_v2_cb_copy_buffer_to_staging(_cmdBuf, indirectBuffer, (uint64_t)indirectBufferOffset, copyBytes, &staging) &&
            staging != nil) {
            op->_indirectStaging = staging;
            op->_indirectCopyBytes = copyBytes;
        } else {
            return;
        }
    }
    [_ops addObject:op];
}

- (void)moveTextureMappingsFromTexture:(id<MTLTexture>)sourceTexture
                           sourceSlice:(NSUInteger)sourceSlice
                           sourceLevel:(NSUInteger)sourceLevel
                          sourceOrigin:(MTLOrigin)sourceOrigin
                            sourceSize:(MTLSize)sourceSize
                             toTexture:(id<MTLTexture>)destinationTexture
                      destinationSlice:(NSUInteger)destinationSlice
                      destinationLevel:(NSUInteger)destinationLevel
                     destinationOrigin:(MTLOrigin)destinationOrigin {
    if (_ended || !sourceTexture || !destinationTexture) return;
    if (sourceSize.width == 0 || sourceSize.height == 0 || sourceSize.depth == 0) return;
    NMV2RseRecordedOp *op = [[NMV2RseRecordedOp alloc] init];
    op->_kind = NmV2RseOpKind::MoveMappings;
    op->_texture = sourceTexture;
    op->_slice = sourceSlice;
    op->_mipLevel = sourceLevel;
    op->_region = MTLRegionMake3D(sourceOrigin.x, sourceOrigin.y, sourceOrigin.z,
                                  sourceSize.width, sourceSize.height, sourceSize.depth);
    op->_dstTexture = destinationTexture;
    op->_dstSlice = destinationSlice;
    op->_dstLevel = destinationLevel;
    op->_dstOrigin = destinationOrigin;
    [_ops addObject:op];
}

static BOOL nmv2_rse_execute_ops(NmV2Device *ffiDev,
                                 NSArray<NMV2RseRecordedOp *> *ops,
                                 NSError **outErr) {
    if (ops.count == 0u) return YES;
    if (!ffiDev) {
        if (outErr) {
            *outErr = [NSError errorWithDomain:@"NativeAdrenoMetalV2"
                                          code:NM_V2_ERR_INVALID_ARG
                                      userInfo:@{NSLocalizedDescriptionKey: @"sparse update: device unavailable"}];
        }
        return NO;
    }

    // Batch bind ops per target texture BO token while preserving strict op order on each texture.
    // Note: always index `perTex` by slot index (never cache raw element pointers across push_back).
    struct PendingTexBinds {
        NmV2ResourceInfo res;
        std::vector<NmV2SparseBindOp> bindOps;
    };
    std::vector<PendingTexBinds> perTex;
    std::unordered_map<uint64_t, size_t> texMap;
    static constexpr size_t kInvalidTexSlot = static_cast<size_t>(-1);

    auto slotForTex = [&](id<MTLTexture> tex) -> size_t {
        NmV2ResourceInfo res{};
        if (!nm_v2_texture_get_res_info(tex, &res) || res.token_id == 0ULL) return kInvalidTexSlot;
        auto it = texMap.find(res.token_id);
        if (it != texMap.end()) return it->second;
        const size_t idx = perTex.size();
        texMap.emplace(res.token_id, idx);
        perTex.push_back(PendingTexBinds{res, {}});
        return idx;
    };

    for (NMV2RseRecordedOp *op in ops) {
        if (op->_kind == NmV2RseOpKind::UpdateRegion) {
            NMV2SparseTextureState *st = nm_v2_texture_get_sparse_state(op->_texture);
            const size_t slot = slotForTex(op->_texture);
            if (!st || slot == kInvalidTexSlot) continue;
            std::lock_guard<std::mutex> g(st->_mu);
            [st _applyRegionLocked:op->_region
                          mipLevel:(uint32_t)op->_mipLevel
                             slice:(uint32_t)op->_slice
                              mode:op->_mode
                            outOps:perTex[slot].bindOps];
        } else if (op->_kind == NmV2RseOpKind::UpdateIndirect) {
            NMV2SparseTextureState *st = nm_v2_texture_get_sparse_state(op->_texture);
            const size_t slot = slotForTex(op->_texture);
            if (!st || slot == kInvalidTexSlot) continue;
            const uint8_t *basePtr = nullptr;
            uint64_t availBytes = 0ULL;
            if (op->_indirectStaging) {
                void *cpuPtr = nullptr;
                uint64_t len = 0ULL;
                if (nm_v2_buffer_get_res_info(op->_indirectStaging, nullptr, &cpuPtr, &len) && cpuPtr) {
                    basePtr = (const uint8_t *)cpuPtr;
                    availBytes = std::min<uint64_t>(len, op->_indirectCopyBytes);
                }
            } else if (op->_indirectBuffer) {
                void *cpuPtr = nullptr;
                uint64_t len = 0ULL;
                if (nm_v2_buffer_get_res_info(op->_indirectBuffer, nullptr, &cpuPtr, &len) &&
                    cpuPtr && (uint64_t)op->_indirectOffset < len) {
                    basePtr = (const uint8_t *)cpuPtr + op->_indirectOffset;
                    availBytes = len - (uint64_t)op->_indirectOffset;
                }
            }
            if (!basePtr || availBytes < sizeof(uint32_t)) continue;
            uint32_t numMappings = 0u;
            memcpy(&numMappings, basePtr, sizeof(uint32_t));
            const uint64_t maxFit = (availBytes - sizeof(uint32_t)) / sizeof(MTLMapIndirectArguments);
            const uint32_t count = (uint32_t)std::min<uint64_t>(
                numMappings, std::min<uint64_t>(maxFit, kNmV2SparseMaxIndirectMappings));
            if (count == 0u) continue;
            std::lock_guard<std::mutex> g(st->_mu);
            for (uint32_t m = 0u; m < count; ++m) {
                MTLMapIndirectArguments arg{};
                memcpy(&arg, basePtr + sizeof(uint32_t) + (size_t)m * sizeof(MTLMapIndirectArguments),
                       sizeof(MTLMapIndirectArguments));
                const MTLRegion reg = MTLRegionMake3D(
                    arg.regionOriginX, arg.regionOriginY, arg.regionOriginZ,
                    arg.regionSizeWidth, arg.regionSizeHeight, arg.regionSizeDepth);
                [st _applyRegionLocked:reg
                              mipLevel:arg.mipMapLevel
                                 slice:arg.sliceId
                                  mode:op->_mode
                                outOps:perTex[slot].bindOps];
            }
        } else if (op->_kind == NmV2RseOpKind::MoveMappings) {
            NMV2SparseTextureState *srcSt = nm_v2_texture_get_sparse_state(op->_texture);
            NMV2SparseTextureState *dstSt = nm_v2_texture_get_sparse_state(op->_dstTexture);
            const size_t srcSlot = slotForTex(op->_texture);
            const size_t dstSlot = slotForTex(op->_dstTexture);
            if (!srcSt || !dstSt || srcSlot == kInvalidTexSlot || dstSlot == kInvalidTexSlot) continue;
            if (srcSt->_pool != dstSt->_pool ||
                srcSt->_nmPixelFormat != dstSt->_nmPixelFormat ||
                srcSt->_sampleCount != dstSt->_sampleCount ||
                srcSt->_textureType != dstSt->_textureType) {
                continue;
            }
            const BOOL sameTex = (srcSt == dstSt);
            std::unique_lock<std::mutex> lockA(srcSt->_mu, std::defer_lock);
            std::unique_lock<std::mutex> lockB(dstSt->_mu, std::defer_lock);
            if (sameTex) {
                lockA.lock();
            } else {
                std::lock(lockA, lockB);
            }

            struct TileMove {
                size_t srcIdx;
                size_t dstIdx;
                uint32_t sx, sy, sz;
                uint32_t dx, dy, dz;
                uint32_t heapPage;
            };
            std::vector<TileMove> moves;
            const uint32_t sSlice = (uint32_t)op->_slice;
            const uint32_t sLevel = (uint32_t)op->_mipLevel;
            const uint32_t dSlice = (uint32_t)op->_dstSlice;
            const uint32_t dLevel = (uint32_t)op->_dstLevel;
            if (sLevel >= srcSt->_firstMipmapInTail || dLevel >= dstSt->_firstMipmapInTail) {
                continue;
            }
            for (uint32_t dz = 0u; dz < (uint32_t)op->_region.size.depth; ++dz) {
                for (uint32_t dy = 0u; dy < (uint32_t)op->_region.size.height; ++dy) {
                    for (uint32_t dx = 0u; dx < (uint32_t)op->_region.size.width; ++dx) {
                        const uint32_t sx = (uint32_t)op->_region.origin.x + dx;
                        const uint32_t sy = (uint32_t)op->_region.origin.y + dy;
                        const uint32_t sz = (uint32_t)op->_region.origin.z + dz;
                        const uint32_t tx = (uint32_t)op->_dstOrigin.x + dx;
                        const uint32_t ty = (uint32_t)op->_dstOrigin.y + dy;
                        const uint32_t tz = (uint32_t)op->_dstOrigin.z + dz;
                        size_t sIdx = 0, dIdx = 0;
                        if (![srcSt _tileIndexForSlice:sSlice mipLevel:sLevel tx:sx ty:sy tz:sz outIdx:&sIdx] ||
                            ![dstSt _tileIndexForSlice:dSlice mipLevel:dLevel tx:tx ty:ty tz:tz outIdx:&dIdx]) {
                            continue;
                        }
                        if (sameTex && sIdx == dIdx) continue;
                        const uint32_t sPage = srcSt->_tileHeapPage[sIdx];
                        const uint32_t dPage = dstSt->_tileHeapPage[dIdx];
                        // Metal spec: move ONLY when source is mapped AND destination is unmapped!
                        if (sPage != kNmV2SparseUnmappedPage && dPage == kNmV2SparseUnmappedPage) {
                            moves.push_back(TileMove{sIdx, dIdx, sx, sy, sz, tx, ty, tz, sPage});
                        }
                    }
                }
            }
            // Phase 1: unbind all moved source tiles (before binding dst, safe for overlapping same-tex moves).
            for (const TileMove &m : moves) {
                srcSt->_tileHeapPage[m.srcIdx] = kNmV2SparseUnmappedPage;
                [srcSt _appendTileOpsForSlice:sSlice mipLevel:sLevel tx:m.sx ty:m.sy tz:m.sz
                              heapPageOrUnmap:kNmV2SparseUnmappedPage outOps:perTex[srcSlot].bindOps];
            }
            // Phase 2: bind destination tiles to the moved physical heap pages.
            for (const TileMove &m : moves) {
                dstSt->_tileHeapPage[m.dstIdx] = m.heapPage;
                [dstSt _appendTileOpsForSlice:dSlice mipLevel:dLevel tx:m.dx ty:m.dy tz:m.dz
                              heapPageOrUnmap:m.heapPage outOps:perTex[dstSlot].bindOps];
            }
        }
    }

    for (const PendingTexBinds &pt : perTex) {
        if (!nmv2_sparse_flush_ops(ffiDev, pt.res, pt.bindOps, outErr)) {
            return NO;
        }
    }
    return YES;
}

- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    NSArray<NMV2RseRecordedOp *> *capturedOps = [_ops copy];
    [_ops removeAllObjects];
    if (capturedOps.count > 0u && _cmdBuf) {
        (void)nm_v2_cb_append_sparse_action(_cmdBuf, ^BOOL(NmV2Device *ffiDev, NSError **outErr) {
            return nmv2_rse_execute_ops(ffiDev, capturedOps, outErr);
        });
        // Flush/invalidate Adreno GPU UCHE/CCU/TPL1 caches after SMMU PTE remap so subsequent
        // GPU work in this or later command buffers never reads stale VA-tagged cache lines.
        (void)nm_v2_cb_emit_sparse_cache_invalidate(_cmdBuf);
    }
    if (_updateFences.count > 0u && _cmdBuf) {
        for (id<MTLFence> fence in _updateFences) {
            (void)nm_v2_cb_sparse_fence_sync(_cmdBuf, fence, YES);
        }
        [_updateFences removeAllObjects];
    }
    if (_endCounterSamples.count > 0u && _cmdBuf) {
        nmv2_counter_emit_end_samples(_cmdBuf, _endCounterSamples);
        _endCounterSamples = nil;
    }
    _cmdBuf = nil;
}

@end

id<MTLResourceStateCommandEncoder> nmv2_new_resource_state_encoder(
    id<MTLCommandBuffer> cb,
    MTLResourceStatePassDescriptor *descriptor) {
    if (!cb) return nil;
    NMV2ResourceStateCommandEncoder *enc = [[NMV2ResourceStateCommandEncoder alloc] init];
    if (!enc) return nil;
    enc->_cmdBuf = cb;
    enc->_device = cb.device;
    enc->_ops = [[NSMutableArray alloc] init];
    enc->_updateFences = [[NSMutableArray alloc] init];
    if (descriptor && descriptor.sampleBufferAttachments) {
        NSMutableArray *endSamples = [[NSMutableArray alloc] init];
        for (NSUInteger i = 0; i < 4u; ++i) {
            MTLResourceStatePassSampleBufferAttachmentDescriptor *att = descriptor.sampleBufferAttachments[i];
            if (!att || !att.sampleBuffer) continue;
            if (att.startOfEncoderSampleIndex != MTLCounterDontSample) {
                nmv2_counter_emit_sample(cb, att.sampleBuffer, att.startOfEncoderSampleIndex, NO);
            }
            if (att.endOfEncoderSampleIndex != MTLCounterDontSample) {
                [endSamples addObject:@[att.sampleBuffer, @(att.endOfEncoderSampleIndex)]];
            }
        }
        if (endSamples.count > 0u) {
            enc->_endCounterSamples = endSamples;
        }
    }
    return enc;
}
