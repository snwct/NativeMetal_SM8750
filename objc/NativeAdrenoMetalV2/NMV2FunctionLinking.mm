// SPDX-License-Identifier: BSD-2-Clause-Patent
// Metal 3 Function Linking, Visible Function Table specialization helpers,
// argument-buffer VFT side-table tracking, and BinaryArchive Metal 3 key codecs.

#import "NMV2FunctionLinking.h"
#import "NMV2Metal4Bridge.h"
#import "NMV2BinaryArchiveCodec.h"

#include "air_to_nir/le_codec.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace {

// Distinctive tagged 64-bit gpuResourceID namespace for NMV2VisibleFunctionTable
// ("VFT1" << 32): strictly outside Adreno 48-bit GPU VAs and Tier-2 tex/smp heap IDs.
static constexpr uint64_t kNMV2VftResourceIdMask  = 0xFFFFFFFF00000000ULL;
static constexpr uint64_t kNMV2VftResourceIdMagic = 0x5646543100000000ULL;

struct VftResourceIdTable {
    std::mutex mu;
    std::atomic<uint32_t> nextSeq{1u};
    std::unordered_map<uint64_t, __weak id<MTLVisibleFunctionTable>> byId;
};

VftResourceIdTable &vft_resource_id_table() {
    static VftResourceIdTable *s = new VftResourceIdTable();
    return *s;
}

struct ArgBufVftEntry {
    uint64_t argBufOffset = 0ULL;
    uint32_t fieldId = 0u;
    __weak id<MTLVisibleFunctionTable> vft = nil;
};

struct ArgBufVftSideTable {
    std::mutex mu;
    std::unordered_map<uintptr_t, std::vector<ArgBufVftEntry>> byBuffer;
};

ArgBufVftSideTable &argbuf_vft_table() {
    static ArgBufVftSideTable *s = new ArgBufVftSideTable();
    return *s;
}

void hash_nsstring(CC_SHA256_CTX &ctx, NSString *s) {
    const char *utf8 = (s && s.length > 0) ? s.UTF8String : "";
    const uint32_t len = (uint32_t)std::strlen(utf8);
    CC_SHA256_Update(&ctx, &len, (CC_LONG)sizeof(len));
    if (len > 0u) {
        CC_SHA256_Update(&ctx, utf8, (CC_LONG)len);
    }
}

void append_key_prefix(std::vector<uint8_t> &buf,
                       uint32_t entryKind,
                       uint32_t chipId,
                       uint32_t abiVersion,
                       const std::string &compilerRev) {
    static const uint8_t kDomain[8] = {'N', 'M', 'B', 'A', 'K', 'E', 'Y', '1'};
    nm::le::put_bytes(buf, kDomain, sizeof(kDomain));
    nm::le::put_u32(buf, entryKind);
    nm::le::put_u32(buf, chipId);
    nm::le::put_u32(buf, abiVersion);
    nm::le::put_lstr(buf, compilerRev);
}

} // namespace

uint64_t nm_v2_vft_register_resource_id(id<MTLVisibleFunctionTable> vft) {
    if (!vft) return 0ULL;
    auto &tbl = vft_resource_id_table();
    uint32_t seq = tbl.nextSeq.fetch_add(1u, std::memory_order_relaxed);
    if (seq == 0u) seq = tbl.nextSeq.fetch_add(1u, std::memory_order_relaxed);
    const uint64_t resId = kNMV2VftResourceIdMagic | (uint64_t)seq;
    std::lock_guard<std::mutex> lk(tbl.mu);
    tbl.byId[resId] = vft;
    nm_v2_m4_register_resource_id(resId, vft);
    return resId;
}

void nm_v2_vft_unregister_resource_id(uint64_t resId) {
    if ((resId & kNMV2VftResourceIdMask) != kNMV2VftResourceIdMagic) return;
    nm_v2_m4_unregister_resource_id(resId);
    auto &tbl = vft_resource_id_table();
    std::lock_guard<std::mutex> lk(tbl.mu);
    tbl.byId.erase(resId);
}

void nm_v2_argbuf_vft_scan_tier2(const void *cpuPtr,
                                 size_t byteLen,
                                 NMV2VftBindingList &outBindings) {
    if (!cpuPtr || byteLen < 8u) return;
    const size_t scanBytes = std::min<size_t>(byteLen, 512u) & ~size_t(7u);
    const uint8_t *bytes = static_cast<const uint8_t *>(cpuPtr);
    auto &tbl = vft_resource_id_table();
    for (size_t off = 0u; off < scanBytes; off += 8u) {
        uint64_t word = 0ULL;
        std::memcpy(&word, bytes + off, sizeof(word));
        if ((word & kNMV2VftResourceIdMask) != kNMV2VftResourceIdMagic) continue;
        id<MTLVisibleFunctionTable> strongVft = nil;
        {
            std::lock_guard<std::mutex> lk(tbl.mu);
            auto it = tbl.byId.find(word);
            if (it != tbl.byId.end()) {
                strongVft = it->second;
            }
        }
        if (strongVft) {
            nm_v2_vft_merge_slot((uint32_t)(off / 8u), strongVft, outBindings);
        }
    }
}

void nm_v2_argbuf_vft_record(id argBuf,
                             uint64_t argBufOffset,
                             uint32_t fieldId,
                             id<MTLVisibleFunctionTable> vft) {
    if (!argBuf) return;
    const uintptr_t key = (uintptr_t)(__bridge void *)argBuf;
    auto &tbl = argbuf_vft_table();
    std::lock_guard<std::mutex> lk(tbl.mu);
    auto &vec = tbl.byBuffer[key];
    // Prune expired weak entries and update any existing (argBufOffset, fieldId) slot.
    bool updated = false;
    size_t writeIdx = 0u;
    for (size_t i = 0u; i < vec.size(); ++i) {
        id<MTLVisibleFunctionTable> cur = vec[i].vft;
        if (vec[i].argBufOffset == argBufOffset && vec[i].fieldId == fieldId) {
            if (vft) {
                vec[writeIdx] = ArgBufVftEntry{argBufOffset, fieldId, vft};
                ++writeIdx;
            }
            updated = true;
            continue;
        }
        if (cur != nil) {
            if (writeIdx != i) vec[writeIdx] = std::move(vec[i]);
            ++writeIdx;
        }
    }
    vec.resize(writeIdx);
    if (!updated && vft) {
        vec.push_back(ArgBufVftEntry{argBufOffset, fieldId, vft});
    }
    if (vec.empty()) {
        tbl.byBuffer.erase(key);
    }
}

void nm_v2_argbuf_vft_forget(id argBuf) {
    if (!argBuf) return;
    const uintptr_t key = (uintptr_t)(__bridge void *)argBuf;
    auto &tbl = argbuf_vft_table();
    std::lock_guard<std::mutex> lk(tbl.mu);
    tbl.byBuffer.erase(key);
}

void nm_v2_argbuf_vft_collect(id argBuf,
                              uint64_t argBufOffset,
                              NMV2VftBindingList &outBindings) {
    if (!argBuf) return;
    const uintptr_t key = (uintptr_t)(__bridge void *)argBuf;
    auto &tbl = argbuf_vft_table();
    std::lock_guard<std::mutex> lk(tbl.mu);
    auto it = tbl.byBuffer.find(key);
    if (it == tbl.byBuffer.end()) return;
    for (const auto &e : it->second) {
        if (e.argBufOffset != argBufOffset) continue;
        id<MTLVisibleFunctionTable> strongVft = e.vft;
        if (!strongVft) continue;
        nm_v2_vft_merge_slot(e.fieldId, strongVft, outBindings);
    }
}

void nm_v2_vft_merge_slot(uint32_t locationIndex,
                          id<MTLVisibleFunctionTable> vft,
                          NMV2VftBindingList &outBindings) {
    if (!vft) return;
    for (auto &b : outBindings) {
        if (b.locationIndex == locationIndex) {
            b.vft = vft;
            return;
        }
    }
    outBindings.push_back(NMV2VftBinding{locationIndex, vft});
}

NSString *nm_v2_vft_compute_cache_key(const NMV2VftBindingList &bindings) {
    if (bindings.empty()) return nil;
    NMV2VftBindingList sorted = bindings;
    std::sort(sorted.begin(), sorted.end(), [](const NMV2VftBinding &a, const NMV2VftBinding &b) {
        return a.locationIndex < b.locationIndex;
    });

    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    static const char kTag[] = "nm-v2-vft-key-v1";
    CC_SHA256_Update(&ctx, kTag, (CC_LONG)(sizeof(kTag) - 1u));
    const uint32_t tblCount = (uint32_t)sorted.size();
    CC_SHA256_Update(&ctx, &tblCount, (CC_LONG)sizeof(tblCount));

    for (const auto &b : sorted) {
        CC_SHA256_Update(&ctx, &b.locationIndex, (CC_LONG)sizeof(b.locationIndex));
        if (![b.vft conformsToProtocol:@protocol(NMV2VftInspectable)]) {
            const uint32_t zero = 0u;
            CC_SHA256_Update(&ctx, &zero, (CC_LONG)sizeof(zero));
            continue;
        }
        id<NMV2VftInspectable> insp = (id<NMV2VftInspectable>)b.vft;
        NSArray *entries = [insp nmV2VftEntriesSnapshot];
        const uint32_t n = (uint32_t)entries.count;
        CC_SHA256_Update(&ctx, &n, (CC_LONG)sizeof(n));
        for (id item in entries) {
            if (!item || item == [NSNull null] ||
                ![item conformsToProtocol:@protocol(NMV2VftHandleInspectable)]) {
                const uint8_t tag = 0u;
                CC_SHA256_Update(&ctx, &tag, 1u);
                continue;
            }
            id<NMV2VftFunctionInspectable> fn = [(id<NMV2VftHandleInspectable>)item nmV2ReferencedFunction];
            if (!fn) {
                const uint8_t tag = 0u;
                CC_SHA256_Update(&ctx, &tag, 1u);
                continue;
            }
            const uint8_t tag = [fn nmV2IsStitched] ? 2u : 1u;
            CC_SHA256_Update(&ctx, &tag, 1u);
            hash_nsstring(ctx, [fn nmV2FunctionName]);
            hash_nsstring(ctx, [fn nmV2SpecializedName]);
            uint8_t bcHash[32]{};
            uint8_t fcHash[32]{};
            [fn nmV2CopyBitcodeHash:bcHash fcHash:fcHash];
            CC_SHA256_Update(&ctx, bcHash, 32u);
            CC_SHA256_Update(&ctx, fcHash, 32u);
            if (tag == 2u) {
                const uintptr_t ptrVal = (uintptr_t)(__bridge void *)fn;
                CC_SHA256_Update(&ctx, &ptrVal, (CC_LONG)sizeof(ptrVal));
            }
        }
    }

    uint8_t digest[CC_SHA256_DIGEST_LENGTH]{};
    CC_SHA256_Final(digest, &ctx);
    char hex[CC_SHA256_DIGEST_LENGTH * 2u + 1u];
    static const char kHex[] = "0123456789abcdef";
    for (size_t i = 0u; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        hex[i * 2u] = kHex[digest[i] >> 4u];
        hex[i * 2u + 1u] = kHex[digest[i] & 0xFu];
    }
    hex[CC_SHA256_DIGEST_LENGTH * 2u] = '\0';
    return [NSString stringWithUTF8String:hex];
}

void nmba_compute_standalone_function_key(uint32_t chipId,
                                          uint32_t abiVersion,
                                          const std::string &compilerRev,
                                          NSString *fnName,
                                          NSString *specializedName,
                                          uint32_t fnType,
                                          const uint8_t bitcodeHash[32],
                                          const uint8_t fcHash[32],
                                          uint8_t outKey[32]) {
    std::vector<uint8_t> buf;
    buf.reserve(256u);
    append_key_prefix(buf, kNMV2ArchiveEntryFunction, chipId, abiVersion, compilerRev);
    nm::le::put_u32(buf, fnType);
    nm::le::put_lstr(buf, (fnName && fnName.UTF8String) ? fnName.UTF8String : "");
    nm::le::put_lstr(buf, (specializedName && specializedName.UTF8String) ? specializedName.UTF8String : "");
    nm::le::put_bytes(buf, bitcodeHash, 32u);
    nm::le::put_bytes(buf, fcHash, 32u);
    nmba_sha256_bytes(buf.data(), buf.size(), outKey);
}

void nmba_compute_stitched_library_key(uint32_t chipId,
                                       uint32_t abiVersion,
                                       const std::string &compilerRev,
                                       MTLStitchedLibraryDescriptor *descriptor,
                                       const std::vector<std::array<uint8_t, 32>> &fnHashes,
                                       uint8_t outKey[32]) {
    std::vector<uint8_t> buf;
    buf.reserve(512u);
    append_key_prefix(buf, kNMV2ArchiveEntryStitchedLibrary, chipId, abiVersion, compilerRev);
    NSArray<MTLFunctionStitchingGraph *> *graphs = descriptor.functionGraphs ?: @[];
    nm::le::put_u32(buf, (uint32_t)graphs.count);
    for (MTLFunctionStitchingGraph *g in graphs) {
        nm::le::put_lstr(buf, (g.functionName && g.functionName.UTF8String) ? g.functionName.UTF8String : "");
        NSArray<MTLFunctionStitchingFunctionNode *> *nodes = g.nodes ?: @[];
        nm::le::put_u32(buf, (uint32_t)nodes.count);
        for (MTLFunctionStitchingFunctionNode *n in nodes) {
            nm::le::put_lstr(buf, (n.name && n.name.UTF8String) ? n.name.UTF8String : "");
            nm::le::put_u32(buf, (uint32_t)n.arguments.count);
        }
        MTLFunctionStitchingFunctionNode *outN = g.outputNode;
        nm::le::put_lstr(buf, (outN.name && outN.name.UTF8String) ? outN.name.UTF8String : "");
    }
    nm::le::put_u32(buf, (uint32_t)fnHashes.size());
    for (const auto &h : fnHashes) {
        nm::le::put_bytes(buf, h.data(), 32u);
    }
    nmba_sha256_bytes(buf.data(), buf.size(), outKey);
}
