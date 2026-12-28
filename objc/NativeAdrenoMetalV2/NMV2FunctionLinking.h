// SPDX-License-Identifier: BSD-2-Clause-Patent
// Metal 3 Function Linking, Visible Function Table specialization helpers,
// argument-buffer VFT side-table tracking, and BinaryArchive Metal 3 key codecs.
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

@protocol NMV2VftFunctionInspectable <NSObject>
- (NSString *)nmV2FunctionName;
- (NSString *)nmV2SpecializedName;
- (BOOL)nmV2IsStitched;
- (void)nmV2CopyBitcodeHash:(uint8_t[32])outHash fcHash:(uint8_t[32])outFcHash;
@end

@protocol NMV2VftHandleInspectable <NSObject>
- (id<NMV2VftFunctionInspectable>)nmV2ReferencedFunction;
@end

@protocol NMV2VftInspectable <NSObject>
- (NSUInteger)nmV2VftFunctionCount;
- (NSArray *)nmV2VftEntriesSnapshot;
- (uint64_t)nmV2VftVersion;
@end

struct NMV2VftBinding {
    uint32_t locationIndex = 0u;
    __strong id<MTLVisibleFunctionTable> vft = nil;
};

using NMV2VftBindingList = std::vector<NMV2VftBinding>;

// Register/unregister a unique tagged Tier-2 gpuResourceID for a VisibleFunctionTable
// so Tier-2 direct argument buffers (memcpy(&vft.gpuResourceID, ...)) resolve cleanly
// across Compute, Render, Object, and Mesh pipelines without requiring MTLArgumentEncoder.
uint64_t nm_v2_vft_register_resource_id(id<MTLVisibleFunctionTable> vft);
void nm_v2_vft_unregister_resource_id(uint64_t resId);

// Scan a CPU-mapped Tier-2 argument buffer slice for tagged VFT gpuResourceID handles.
void nm_v2_argbuf_vft_scan_tier2(const void *cpuPtr,
                                 size_t byteLen,
                                 NMV2VftBindingList &outBindings);

// Record or clear a VisibleFunctionTable encoded into an argument buffer at (argBufOffset, fieldId).
void nm_v2_argbuf_vft_record(id argBuf,
                             uint64_t argBufOffset,
                             uint32_t fieldId,
                             id<MTLVisibleFunctionTable> vft);

// Remove all side-table entries owned by `argBuf` (called from NMV2Buffer -dealloc).
void nm_v2_argbuf_vft_forget(id argBuf);

// Append any VFTs encoded into `argBuf` at `argBufOffset` into `outBindings`.
void nm_v2_argbuf_vft_collect(id argBuf,
                              uint64_t argBufOffset,
                              NMV2VftBindingList &outBindings);

// Merge a direct encoder-bound VFT slot into `outBindings` (replaces any duplicate locationIndex).
void nm_v2_vft_merge_slot(uint32_t locationIndex,
                          id<MTLVisibleFunctionTable> vft,
                          NMV2VftBindingList &outBindings);

// Compute a deterministic SHA-256 hex cache key covering every bound VFT's locationIndex and
// slot contents (function names, specialized names, bitcode hashes, function-constant hashes).
// Returns nil if `bindings` is empty.
NSString *nm_v2_vft_compute_cache_key(const NMV2VftBindingList &bindings);

// Compute a deterministic 32-byte BinaryArchive key for standalone MTLFunctionDescriptor insertion.
void nmba_compute_standalone_function_key(uint32_t chipId,
                                          uint32_t abiVersion,
                                          const std::string &compilerRev,
                                          NSString *fnName,
                                          NSString *specializedName,
                                          uint32_t fnType,
                                          const uint8_t bitcodeHash[32],
                                          const uint8_t fcHash[32],
                                          uint8_t outKey[32]);

// Compute a deterministic 32-byte BinaryArchive key for MTLStitchedLibraryDescriptor insertion.
void nmba_compute_stitched_library_key(uint32_t chipId,
                                       uint32_t abiVersion,
                                       const std::string &compilerRev,
                                       MTLStitchedLibraryDescriptor *descriptor,
                                       const std::vector<std::array<uint8_t, 32>> &fnHashes,
                                       uint8_t outKey[32]);
