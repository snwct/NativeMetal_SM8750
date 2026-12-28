// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "NMV2ResidencySet.h"

#include <atomic>
#include <mutex>
#include <unordered_map>

namespace {

static std::atomic<uint64_t> gNmV2ResidencyTraceId{0x5253000000000001ULL};

static uint64_t nmv2_allocation_size_bytes(id<MTLAllocation> alloc) {
    if (!alloc) return 0ULL;
    if ([alloc respondsToSelector:@selector(allocatedSize)]) {
        return (uint64_t)[alloc allocatedSize];
    }
    if ([alloc respondsToSelector:@selector(currentAllocatedSize)]) {
        return (uint64_t)[(id<MTLHeap>)alloc currentAllocatedSize];
    }
    if ([alloc respondsToSelector:@selector(size)]) {
        return (uint64_t)[(id<MTLHeap>)alloc size];
    }
    return 0ULL;
}

} // namespace

@implementation NMV2ResidencySet {
@private
    std::mutex _mu;
    __weak id<MTLDevice> _device;
    NSString *_label;
    uint64_t _traceId;
    NSMutableOrderedSet<id<MTLAllocation>> *_pending;
    NSArray<id<MTLAllocation>> *_committed;
    NSArray<id<MTLAllocation>> *_residentRetained;
    std::unordered_map<const void *, uint64_t> _allocCommitGen;
    uint64_t _allocatedSize;
    uint64_t _generation;
    BOOL _resident;
}

+ (const char *)nmV2ReferenceIOGPUClassName {
    return "IOGPUMetalResidencySet";
}

- (instancetype)init {
    self = [super init];
    if (!self) return nil;
    _traceId = gNmV2ResidencyTraceId.fetch_add(1ULL, std::memory_order_relaxed);
    _pending = [[NSMutableOrderedSet alloc] init];
    _committed = @[];
    _allocatedSize = 0ULL;
    _generation = 0ULL;
    _resident = NO;
    return self;
}

- (instancetype)initWithDevice:(id<MTLDevice>)device
                    descriptor:(MTLResidencySetDescriptor *)descriptor {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _label = descriptor.label ? [descriptor.label copy] : nil;
    _traceId = gNmV2ResidencyTraceId.fetch_add(1ULL, std::memory_order_relaxed);
    const NSUInteger cap = descriptor ? descriptor.initialCapacity : 0u;
    _pending = (cap > 0u)
        ? [[NSMutableOrderedSet alloc] initWithCapacity:cap]
        : [[NSMutableOrderedSet alloc] init];
    if (!_pending) return nil;
    _committed = @[];
    _allocatedSize = 0ULL;
    _generation = 0ULL;
    _resident = NO;
    return self;
}

- (uint64_t)globalTraceObjectID {
    return _traceId;
}

- (id<MTLDevice>)device {
    return _device;
}

- (NSString *)label {
    return _label;
}

- (uint64_t)allocatedSize {
    std::lock_guard<std::mutex> lock(_mu);
    return _allocatedSize;
}

- (uint64_t)currentGeneration {
    std::lock_guard<std::mutex> lock(_mu);
    return _generation;
}

- (uint64_t)expiredGeneration {
    return 0ULL;
}

- (uint64_t)generationForAllocation:(id<MTLAllocation>)allocation {
    if (!allocation) return 0ULL;
    std::lock_guard<std::mutex> lock(_mu);
    auto it = _allocCommitGen.find((__bridge const void *)allocation);
    return (it != _allocCommitGen.end()) ? it->second : 0ULL;
}

- (BOOL)nmv2IsResident {
    std::lock_guard<std::mutex> lock(_mu);
    return _resident;
}

- (void)requestResidency {
    std::lock_guard<std::mutex> lock(_mu);
    _resident = YES;
    _residentRetained = _committed;
}

- (void)endResidency {
    std::lock_guard<std::mutex> lock(_mu);
    _resident = NO;
    _residentRetained = nil;
}

- (void)addAllocation:(id<MTLAllocation>)allocation {
    if (!allocation) return;
    std::lock_guard<std::mutex> lock(_mu);
    if (!_pending) _pending = [[NSMutableOrderedSet alloc] init];
    [_pending addObject:allocation];
}

- (void)addAllocations:(const id<MTLAllocation> _Nonnull[_Nonnull])allocations
                 count:(NSUInteger)count {
    if (!allocations || count == 0u) return;
    std::lock_guard<std::mutex> lock(_mu);
    if (!_pending) _pending = [[NSMutableOrderedSet alloc] initWithCapacity:count];
    for (NSUInteger i = 0u; i < count; ++i) {
        if (allocations[i]) {
            [_pending addObject:allocations[i]];
        }
    }
}

- (void)removeAllocation:(id<MTLAllocation>)allocation {
    if (!allocation) return;
    std::lock_guard<std::mutex> lock(_mu);
    [_pending removeObject:allocation];
}

- (void)removeAllocations:(const id<MTLAllocation> _Nonnull[_Nonnull])allocations
                    count:(NSUInteger)count {
    if (!allocations || count == 0u) return;
    std::lock_guard<std::mutex> lock(_mu);
    for (NSUInteger i = 0u; i < count; ++i) {
        if (allocations[i]) {
            [_pending removeObject:allocations[i]];
        }
    }
}

- (void)removeAllAllocations {
    std::lock_guard<std::mutex> lock(_mu);
    [_pending removeAllObjects];
}

- (BOOL)containsAllocation:(id<MTLAllocation>)anAllocation {
    if (!anAllocation) return NO;
    std::lock_guard<std::mutex> lock(_mu);
    return [_pending containsObject:anAllocation];
}

- (NSArray<id<MTLAllocation>> *)allAllocations {
    std::lock_guard<std::mutex> lock(_mu);
    return _pending ? [_pending.array copy] : @[];
}

- (NSArray<id<MTLAllocation>> *)allCommittedAllocations {
    std::lock_guard<std::mutex> lock(_mu);
    return _committed ?: @[];
}

- (NSUInteger)allocationCount {
    std::lock_guard<std::mutex> lock(_mu);
    return _pending ? _pending.count : 0u;
}

- (void)commit {
    std::lock_guard<std::mutex> lock(_mu);
    NSArray<id<MTLAllocation>> *next = _pending ? [_pending.array copy] : @[];
    _generation += 1ULL;
    uint64_t total = 0ULL;
    std::unordered_map<const void *, uint64_t> nextGen;
    nextGen.reserve(next.count);
    for (id<MTLAllocation> a in next) {
        total += nmv2_allocation_size_bytes(a);
        const void *key = (__bridge const void *)a;
        auto prev = _allocCommitGen.find(key);
        nextGen.emplace(key, (prev != _allocCommitGen.end()) ? prev->second : _generation);
    }
    _committed = next;
    _allocCommitGen.swap(nextGen);
    _allocatedSize = total;
    if (_resident) {
        _residentRetained = _committed;
    }
}

- (NSArray<id<MTLAllocation>> *)nmv2CommittedSnapshot {
    std::lock_guard<std::mutex> lock(_mu);
    return _committed ?: @[];
}

- (NSString *)description {
    std::lock_guard<std::mutex> lock(_mu);
    return [NSString stringWithFormat:@"<NMV2ResidencySet %p label='%@' count=%lu committed=%lu size=%llu resident=%d>",
            self, _label ?: @"", (unsigned long)(_pending ? _pending.count : 0u),
            (unsigned long)_committed.count, (unsigned long long)_allocatedSize, _resident ? 1 : 0];
}

@end

id<MTLResidencySet> _Nullable nmv2_new_residency_set(
    id<MTLDevice> device,
    MTLResidencySetDescriptor * _Nullable descriptor,
    NSError * _Nullable * _Nullable error) {
    if (error) *error = nil;
    if (!device || !descriptor) {
        if (error) {
            *error = [NSError errorWithDomain:@"NativeAdrenoMetalV2"
                                         code:-1
                                     userInfo:@{NSLocalizedDescriptionKey: @"MTLResidencySetDescriptor is nil"}];
        }
        return nil;
    }
    NMV2ResidencySet *rs = [[NMV2ResidencySet alloc] initWithDevice:device descriptor:descriptor];
    if (!rs) {
        if (error) {
            *error = [NSError errorWithDomain:@"NativeAdrenoMetalV2"
                                         code:-2
                                     userInfo:@{NSLocalizedDescriptionKey: @"failed to allocate NMV2ResidencySet"}];
        }
        return nil;
    }
    return rs;
}
