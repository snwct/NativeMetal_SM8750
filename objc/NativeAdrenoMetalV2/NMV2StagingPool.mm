// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "NMV2StagingPool.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

static constexpr uint64_t kNMV2StagingMaxRequestBytes = 256ULL * 1024ULL * 1024ULL;
static constexpr uint64_t kNMV2StagingMinAllocBytes = 4096ULL;
static constexpr uint64_t kNMV2StagingPow2CutoffBytes = 4ULL * 1024ULL * 1024ULL;
static constexpr uint64_t kNMV2StagingLargeStepBytes = 4ULL * 1024ULL * 1024ULL;
static constexpr uint64_t kNMV2StagingMaxSinglePoolBytes = 32ULL * 1024ULL * 1024ULL;
static constexpr uint64_t kNMV2StagingMaxTotalPoolBytes = 48ULL * 1024ULL * 1024ULL;
static constexpr size_t   kNMV2StagingMaxIdleBuffers = 4u;
static constexpr uint64_t kNMV2StagingIdleTtlNs = 10ULL * 1000ULL * 1000ULL * 1000ULL;

struct NMV2StagingEntry {
    id<MTLBuffer> buf = nil;
    uint64_t bytes = 0ULL;
    uint64_t lastUsedNs = 0ULL;
};

struct NMV2OwnerStagingPool {
    std::vector<NMV2StagingEntry> idle;
    uint64_t totalBytes = 0ULL;
};

std::mutex g_staging_mu;
std::unordered_map<uintptr_t, NMV2OwnerStagingPool> g_staging_pools;

static inline uint64_t nmv2_staging_now_ns() {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static inline bool nmv2_staging_pool_disabled() {
    const char *e = std::getenv("NATIVE_METAL_DISABLE_STAGING_POOL");
    return e && e[0] != '\0' && e[0] != '0';
}

static inline uintptr_t nmv2_staging_owner_id(const void *ownerKey, id<MTLDevice> device) {
    return ownerKey ? reinterpret_cast<uintptr_t>(ownerKey)
                    : reinterpret_cast<uintptr_t>((__bridge const void *)device);
}

// Bucket request size to maximize reuse across slightly varying regions while keeping
// memory overhead tightly bounded:
//   - <= 4 KiB: 4 KiB
//   - <= 4 MiB: next power of two (8 KiB .. 4 MiB)
//   - <= 32 MiB: next 4 MiB multiple (8 MiB .. 32 MiB; 16 MiB stays exact 16 MiB)
//   - > 32 MiB: 4 KiB-aligned exact size (never pooled on release)
static uint64_t nmv2_staging_bucket_bytes(uint64_t minBytes) {
    if (minBytes <= kNMV2StagingMinAllocBytes) return kNMV2StagingMinAllocBytes;
    if (minBytes <= kNMV2StagingPow2CutoffBytes) {
        uint64_t v = kNMV2StagingMinAllocBytes;
        while (v < minBytes) v <<= 1u;
        return v;
    }
    if (minBytes <= kNMV2StagingMaxSinglePoolBytes) {
        return ((minBytes + kNMV2StagingLargeStepBytes - 1ULL) / kNMV2StagingLargeStepBytes) *
               kNMV2StagingLargeStepBytes;
    }
    const uint64_t aligned = (minBytes + 4095ULL) & ~4095ULL;
    return std::min<uint64_t>(aligned, kNMV2StagingMaxRequestBytes);
}

static void nmv2_staging_evict_expired_locked(NMV2OwnerStagingPool &pool,
                                              uint64_t nowNs,
                                              std::vector<id<MTLBuffer>> &evicted) {
    size_t writeIdx = 0u;
    for (size_t i = 0u; i < pool.idle.size(); ++i) {
        NMV2StagingEntry &e = pool.idle[i];
        const bool expired = (nowNs >= e.lastUsedNs) && ((nowNs - e.lastUsedNs) > kNMV2StagingIdleTtlNs);
        if (expired) {
            pool.totalBytes = (pool.totalBytes >= e.bytes) ? (pool.totalBytes - e.bytes) : 0ULL;
            if (e.buf) evicted.push_back(e.buf);
            e.buf = nil;
        } else {
            if (writeIdx != i) {
                pool.idle[writeIdx] = std::move(e);
            }
            ++writeIdx;
        }
    }
    pool.idle.resize(writeIdx);
}

} // namespace

extern "C" id<MTLBuffer> _Nullable nmv2_staging_pool_acquire(
    const void * _Nullable ownerKey,
    id<MTLDevice> _Nonnull device,
    uint64_t minBytes) {
    if (!device || minBytes == 0ULL || minBytes > kNMV2StagingMaxRequestBytes) {
        return nil;
    }
    const uint64_t allocBytes = nmv2_staging_bucket_bytes(minBytes);
    if (nmv2_staging_pool_disabled() || minBytes > kNMV2StagingMaxSinglePoolBytes) {
        id<MTLBuffer> fresh = [device newBufferWithLength:(NSUInteger)allocBytes
                                                  options:MTLResourceStorageModeShared];
        return (fresh && fresh.contents) ? fresh : nil;
    }

    const uintptr_t key = nmv2_staging_owner_id(ownerKey, device);
    const uint64_t nowNs = nmv2_staging_now_ns();
    const uint64_t maxAcceptable = std::max<uint64_t>(
        allocBytes * 2ULL, minBytes + kNMV2StagingLargeStepBytes);
    id<MTLBuffer> hit = nil;
    std::vector<id<MTLBuffer>> evicted;

    {
        std::lock_guard<std::mutex> lk(g_staging_mu);
        auto it = g_staging_pools.find(key);
        if (it != g_staging_pools.end()) {
            NMV2OwnerStagingPool &pool = it->second;
            nmv2_staging_evict_expired_locked(pool, nowNs, evicted);

            size_t bestIdx = pool.idle.size();
            uint64_t bestBytes = UINT64_MAX;
            for (size_t i = 0u; i < pool.idle.size(); ++i) {
                const NMV2StagingEntry &e = pool.idle[i];
                if (e.buf && e.bytes >= minBytes && e.bytes <= maxAcceptable && e.bytes < bestBytes) {
                    bestBytes = e.bytes;
                    bestIdx = i;
                }
            }
            if (bestIdx < pool.idle.size()) {
                hit = pool.idle[bestIdx].buf;
                const uint64_t sz = pool.idle[bestIdx].bytes;
                pool.totalBytes = (pool.totalBytes >= sz) ? (pool.totalBytes - sz) : 0ULL;
                pool.idle.erase(pool.idle.begin() + static_cast<ptrdiff_t>(bestIdx));
            }
            if (pool.idle.empty()) {
                g_staging_pools.erase(it);
            }
        }
    }
    // Release any TTL-evicted buffers strictly outside g_staging_mu.
    evicted.clear();

    if (hit && hit.contents) {
        return hit;
    }
    id<MTLBuffer> fresh = [device newBufferWithLength:(NSUInteger)allocBytes
                                              options:MTLResourceStorageModeShared];
    return (fresh && fresh.contents) ? fresh : nil;
}

extern "C" void nmv2_staging_pool_release_buffer(
    const void * _Nullable ownerKey,
    id<MTLBuffer> _Nullable buffer) {
    if (!ownerKey || !buffer) return;
    if (nmv2_staging_pool_disabled()) return;
    const uint64_t bufBytes = static_cast<uint64_t>(buffer.length);
    if (bufBytes == 0ULL || bufBytes > kNMV2StagingMaxSinglePoolBytes || !buffer.contents) {
        return;
    }

    const uintptr_t key = reinterpret_cast<uintptr_t>(ownerKey);
    const uint64_t nowNs = nmv2_staging_now_ns();
    std::vector<id<MTLBuffer>> evicted;

    {
        std::lock_guard<std::mutex> lk(g_staging_mu);
        NMV2OwnerStagingPool &pool = g_staging_pools[key];
        nmv2_staging_evict_expired_locked(pool, nowNs, evicted);

        // Guard against accidental double-return of the same buffer pointer.
        for (const NMV2StagingEntry &e : pool.idle) {
            if (e.buf == buffer) {
                return;
            }
        }

        // Evict oldest (front) entries until count and total bytes stay within budget.
        while (!pool.idle.empty() &&
               (pool.idle.size() >= kNMV2StagingMaxIdleBuffers ||
                pool.totalBytes + bufBytes > kNMV2StagingMaxTotalPoolBytes)) {
            NMV2StagingEntry &oldest = pool.idle.front();
            pool.totalBytes = (pool.totalBytes >= oldest.bytes) ? (pool.totalBytes - oldest.bytes) : 0ULL;
            if (oldest.buf) evicted.push_back(oldest.buf);
            pool.idle.erase(pool.idle.begin());
        }

        if (pool.totalBytes + bufBytes <= kNMV2StagingMaxTotalPoolBytes &&
            pool.idle.size() < kNMV2StagingMaxIdleBuffers) {
            pool.idle.push_back(NMV2StagingEntry{buffer, bufBytes, nowNs});
            pool.totalBytes += bufBytes;
        }
        if (pool.idle.empty()) {
            g_staging_pools.erase(key);
        }
    }
    // Release evicted buffers strictly outside g_staging_mu.
    evicted.clear();
}

extern "C" void nmv2_staging_pool_drain_owner(const void * _Nullable ownerKey) {
    if (!ownerKey) return;
    const uintptr_t key = reinterpret_cast<uintptr_t>(ownerKey);
    std::vector<NMV2StagingEntry> drained;
    {
        std::lock_guard<std::mutex> lk(g_staging_mu);
        auto it = g_staging_pools.find(key);
        if (it != g_staging_pools.end()) {
            drained = std::move(it->second.idle);
            g_staging_pools.erase(it);
        }
    }
    // Release drained buffers strictly outside g_staging_mu.
    drained.clear();
}

extern "C" void nmv2_staging_pool_idle_stats(
    const void * _Nullable ownerKey,
    uint32_t * _Nullable outCount,
    uint64_t * _Nullable outTotalBytes) {
    uint32_t cnt = 0u;
    uint64_t tot = 0ULL;
    if (ownerKey) {
        std::lock_guard<std::mutex> lk(g_staging_mu);
        auto it = g_staging_pools.find(reinterpret_cast<uintptr_t>(ownerKey));
        if (it != g_staging_pools.end()) {
            cnt = static_cast<uint32_t>(it->second.idle.size());
            tot = it->second.totalBytes;
        }
    }
    if (outCount) *outCount = cnt;
    if (outTotalBytes) *outTotalBytes = tot;
}

extern "C" void nmv2_staging_copy_2d_slices(
    uint8_t * _Nonnull dstBase,
    uint64_t dstRowBytes,
    uint64_t dstSliceBytes,
    const uint8_t * _Nonnull srcBase,
    uint64_t srcRowBytes,
    uint64_t srcSliceBytes,
    uint64_t copyRowBytes,
    uint64_t copyRows,
    uint64_t depth) {
    if (!dstBase || !srcBase || copyRowBytes == 0ULL || copyRows == 0ULL || depth == 0ULL) {
        return;
    }
    const bool rowsContiguous = (dstRowBytes == copyRowBytes && srcRowBytes == copyRowBytes);
    const uint64_t tightSliceBytes = copyRowBytes * copyRows;
    if (rowsContiguous && (depth == 1ULL || (dstSliceBytes == tightSliceBytes && srcSliceBytes == tightSliceBytes))) {
        std::memcpy(dstBase, srcBase, static_cast<size_t>(tightSliceBytes * depth));
        return;
    }
    for (uint64_t z = 0ULL; z < depth; ++z) {
        uint8_t *dstSlice = dstBase + z * dstSliceBytes;
        const uint8_t *srcSlice = srcBase + z * srcSliceBytes;
        if (rowsContiguous) {
            std::memcpy(dstSlice, srcSlice, static_cast<size_t>(tightSliceBytes));
        } else {
            for (uint64_t y = 0ULL; y < copyRows; ++y) {
                std::memcpy(dstSlice + y * dstRowBytes, srcSlice + y * srcRowBytes,
                            static_cast<size_t>(copyRowBytes));
            }
        }
    }
}
