// SPDX-License-Identifier: BSD-2-Clause-Patent
// NativeAdrenoMetalV2 Pooled Staging Buffers for Tiled/UBWC CPU Texture Transfers.
// Eliminates per-call Shared BO allocation, page-fault zeroing, and SMMU map/unmap
// overhead on replaceRegion: and getBytes: against NM_LAYOUT_TILED_6_3 / NM_LAYOUT_UBWC_4
// textures while bounding idle memory footprint via byte/count caps and idle TTL eviction.
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Acquire a MTLResourceStorageModeShared staging buffer of at least `minBytes`.
// Reuses an idle pooled buffer owned by `ownerKey` when available; never shares an
// in-flight buffer across concurrent callers. Returns nil if `device` is nil, `minBytes`
// is 0 or > 256 MiB, or allocation fails.
id<MTLBuffer> _Nullable nmv2_staging_pool_acquire(
    const void * _Nullable ownerKey,
    id<MTLDevice> _Nonnull device,
    uint64_t minBytes);

// Return an idle staging buffer (after its GPU blit has completed, or if never submitted)
// to `ownerKey`'s pool. Oversized buffers (> 32 MiB) or evicted LRU entries are released
// strictly outside the pool lock.
void nmv2_staging_pool_release_buffer(
    const void * _Nullable ownerKey,
    id<MTLBuffer> _Nullable buffer);

// Release all idle pooled staging buffers belonging to `ownerKey` (device teardown / OOM reclaim).
void nmv2_staging_pool_drain_owner(const void * _Nullable ownerKey);

// Inspect current idle buffer count and total pooled bytes for `ownerKey` (diagnostics / unit tests).
void nmv2_staging_pool_idle_stats(
    const void * _Nullable ownerKey,
    uint32_t * _Nullable outCount,
    uint64_t * _Nullable outTotalBytes);

// Fast pitched 2D/3D slice copy between CPU pixel memory and linear staging buffer memory.
// Collapses contiguous rows/slices into a single memcpy whenever strides match `copyRowBytes`.
void nmv2_staging_copy_2d_slices(
    uint8_t * _Nonnull dstBase,
    uint64_t dstRowBytes,
    uint64_t dstSliceBytes,
    const uint8_t * _Nonnull srcBase,
    uint64_t srcRowBytes,
    uint64_t srcSliceBytes,
    uint64_t copyRowBytes,
    uint64_t copyRows,
    uint64_t depth);

#ifdef __cplusplus
}
#endif
