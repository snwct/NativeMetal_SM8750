// SPDX-License-Identifier: BSD-2-Clause-Patent
#ifndef NATIVEMETAL_NMV2_RESIDENCY_SET_H
#define NATIVEMETAL_NMV2_RESIDENCY_SET_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>

NS_ASSUME_NONNULL_BEGIN

// Metal 3.2 (macOS 15.0) MTLResidencySet implementation extracted from
// NativeAdrenoMetalV2.mm (#107 modularity).
//
// Atomic commit semantics:
//  * addAllocation:/removeAllocation:/removeAllAllocations mutate only the
//    pending set until -commit is invoked.
//  * containsAllocation:/allAllocations/allocationCount inspect the current
//    pending set (matching MTLResidencySet.h).
//  * allocatedSize and -nmv2CommittedSnapshot reflect strictly the committed
//    snapshot from the last -commit (never leaking uncommitted changes).
//  * requestResidency/endResidency track residency pinning on the committed
//    snapshot and retain committed allocations while resident.
@interface NMV2ResidencySet : NSObject <MTLResidencySet>

- (instancetype)initWithDevice:(id<MTLDevice>)device
                    descriptor:(MTLResidencySetDescriptor *)descriptor;

// Returns an immutable snapshot of allocations as of the last -commit.
- (NSArray<id<MTLAllocation>> *)nmv2CommittedSnapshot;

// Returns YES if requestResidency is currently active.
- (BOOL)nmv2IsResident;

// MTLResidencySetSPI helpers.
@property(readonly, copy) NSArray<id<MTLAllocation>> *allCommittedAllocations;
@property(readonly) uint64_t currentGeneration;
@property(readonly) uint64_t expiredGeneration;
- (uint64_t)generationForAllocation:(id<MTLAllocation>)allocation;
- (uint64_t)globalTraceObjectID;
+ (const char *)nmV2ReferenceIOGPUClassName;

@end

// Factory helper invoked by NMV2DeviceMethods -newResidencySetWithDescriptor:error:.
id<MTLResidencySet> _Nullable nmv2_new_residency_set(
    id<MTLDevice> device,
    MTLResidencySetDescriptor * _Nullable descriptor,
    NSError * _Nullable * _Nullable error);

NS_ASSUME_NONNULL_END

#endif // NATIVEMETAL_NMV2_RESIDENCY_SET_H
