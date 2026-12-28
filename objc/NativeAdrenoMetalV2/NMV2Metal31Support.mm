// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "NMV2Metal31Support.h"
#include "native_metal/resource_contract.h"

#include <mutex>
#include <unordered_map>

// Concrete MTLArchitecture subclass reporting the real Qualcomm Adreno GPU
// architecture instead of _MTLDevice's default "Unknown".
@interface NMV2Architecture : MTLArchitecture {
@private
    NSString *_nmName;
    NSString *_nmRevision;
}
- (instancetype)initWithArchName:(NSString *)name revision:(NSString *)revision;
@end

@implementation NMV2Architecture

- (instancetype)initWithArchName:(NSString *)name revision:(NSString *)revision {
    self = [super init];
    if (self) {
        _nmName = [name copy] ?: @"adreno_unknown";
        _nmRevision = [revision copy] ?: @"1";
    }
    return self;
}

- (NSString *)name {
    return _nmName;
}

- (NSString *)revision {
    return _nmRevision;
}

- (id)copyWithZone:(NSZone *)zone {
    (void)zone;
    // Immutable value object: returning self is safe under ARC and matches NSCopying.
    return self;
}

- (BOOL)isEqual:(id)object {
    if (self == object) return YES;
    if (![object isKindOfClass:[MTLArchitecture class]]) return NO;
    NSString *otherName = [(MTLArchitecture *)object name];
    return otherName ? [_nmName isEqualToString:otherName] : NO;
}

- (NSUInteger)hash {
    return _nmName.hash;
}

- (NSString *)description {
    return [NSString stringWithFormat:@"<MTLArchitecture: %p name='%@'>", self, _nmName];
}

@end

NSString *nmv2_architecture_name_for_chip_id(uint32_t chipId) {
    const NmGpuProfile *prof = nm_gpu_profile_for_chip(chipId);
    if (prof && prof->gpu_gen >= NM_GPU_GEN_A8XX) {
        return @"adreno_a830";
    }
    if (chipId == 0x43050C01u) {
        return @"adreno_x1_85";
    }
    if (chipId == 0x43051401u) {
        return @"adreno_a750";
    }
    if (chipId == 0x43050A01u) {
        return @"adreno_a740";
    }
    return @"adreno_a7xx";
}

MTLArchitecture *nmv2_architecture_for_chip_id(uint32_t chipId) {
    static std::mutex sArchMu;
    static std::unordered_map<uint32_t, NMV2Architecture *> sArchCache;

    std::lock_guard<std::mutex> lock(sArchMu);
    auto it = sArchCache.find(chipId);
    if (it != sArchCache.end()) {
        return it->second;
    }
    NSString *name = nmv2_architecture_name_for_chip_id(chipId);
    NSString *rev = [NSString stringWithFormat:@"0x%08x", chipId];
    NMV2Architecture *arch = [[NMV2Architecture alloc] initWithArchName:name revision:rev];
    sArchCache.emplace(chipId, arch);
    return arch;
}
