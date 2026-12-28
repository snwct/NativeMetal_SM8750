// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "NMV2Metal4ArgumentTable.h"
#import "NMV2Metal4Bridge.h"

#include <atomic>
#include <mutex>
#include <unordered_map>
#include <vector>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

namespace {

struct NMV2M4WeakIdEntry {
    __weak id obj;
};

struct NMV2M4WeakRegistries {
    std::mutex mu;
    // Keyed by ((uint64_t)(uintptr_t)device << 16) | slot for Tier-2 tex/smp heaps.
    std::unordered_map<uint64_t, NMV2M4WeakIdEntry> texByDevSlot;
    std::unordered_map<uint64_t, NMV2M4WeakIdEntry> smpByDevSlot;
    std::unordered_map<uint64_t, NMV2M4WeakIdEntry> genericById;
};

static NMV2M4WeakRegistries &nmv2_m4_registries() {
    static NMV2M4WeakRegistries *s = new NMV2M4WeakRegistries();
    return *s;
}

static inline uint64_t nmv2_m4_dev_slot_key(id<MTLDevice> device, uint32_t slot) {
    return ((uint64_t)(uintptr_t)(__bridge const void *)device << 16u) | (uint64_t)(slot & 0xFFFFu);
}

static NSError *nmv2_m4_arg_error(NSString *msg) {
    return [NSError errorWithDomain:@"org.unixnu.nativemetal.metal4"
                               code:1
                           userInfo:@{NSLocalizedDescriptionKey: msg ?: @"invalid argument"}];
}

// Fallback virtual resource IDs for MTLTextureViewPool when Tier-2 heap slots are unavailable.
static std::atomic<uint64_t> gNmV2M4ViewPoolFallbackId{0x5456500000010000ULL};

static id<MTLTexture> nmv2_m4_resolve_texture_id(id<MTLDevice> device, uint64_t rid) {
    if (rid == 0ULL) return nil;
    id<MTLTexture> tex = nm_v2_m4_lookup_texture_for_resource_id(device, rid);
    if (tex) return tex;
    id obj = nm_v2_m4_lookup_resource_for_id(rid);
    if ([obj conformsToProtocol:@protocol(MTLTexture)]) {
        return (id<MTLTexture>)obj;
    }
    return nil;
}

} // namespace

// ============================================================================
// NMV2Metal4ArgumentTable
// ============================================================================

@implementation NMV2Metal4ArgumentTable {
@private
    std::mutex _mu;
    __weak id<MTLDevice> _device;
    NSString *_label;
    NSUInteger _maxBufferBindCount;
    NSUInteger _maxTextureBindCount;
    NSUInteger _maxSamplerStateBindCount;
    BOOL _supportAttributeStrides;
    NMV2M4BufSlot _buffers[kNMV2M4MaxBufferBinds];
    uint64_t _textures[kNMV2M4MaxTextureBinds];
    uint64_t _samplers[kNMV2M4MaxSamplerBinds];
}

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             descriptor:(MTL4ArgumentTableDescriptor *)descriptor
                                  error:(NSError * _Nullable * _Nullable)error {
    if (!device || !descriptor) {
        if (error) *error = nmv2_m4_arg_error(@"MTL4ArgumentTableDescriptor is nil");
        return nil;
    }
    if (descriptor.maxBufferBindCount > kNMV2M4MaxBufferBinds) {
        if (error) {
            *error = nmv2_m4_arg_error([NSString stringWithFormat:
                @"maxBufferBindCount (%lu) exceeds limit (%lu)",
                (unsigned long)descriptor.maxBufferBindCount,
                (unsigned long)kNMV2M4MaxBufferBinds]);
        }
        return nil;
    }
    if (descriptor.maxTextureBindCount > kNMV2M4MaxTextureBinds) {
        if (error) {
            *error = nmv2_m4_arg_error([NSString stringWithFormat:
                @"maxTextureBindCount (%lu) exceeds limit (%lu)",
                (unsigned long)descriptor.maxTextureBindCount,
                (unsigned long)kNMV2M4MaxTextureBinds]);
        }
        return nil;
    }
    if (descriptor.maxSamplerStateBindCount > kNMV2M4MaxSamplerBinds) {
        if (error) {
            *error = nmv2_m4_arg_error([NSString stringWithFormat:
                @"maxSamplerStateBindCount (%lu) exceeds limit (%lu)",
                (unsigned long)descriptor.maxSamplerStateBindCount,
                (unsigned long)kNMV2M4MaxSamplerBinds]);
        }
        return nil;
    }
    self = [super init];
    if (!self) return nil;
    _device = device;
    _label = descriptor.label ? [descriptor.label copy] : nil;
    _maxBufferBindCount = descriptor.maxBufferBindCount;
    _maxTextureBindCount = descriptor.maxTextureBindCount;
    _maxSamplerStateBindCount = descriptor.maxSamplerStateBindCount;
    _supportAttributeStrides = descriptor.supportAttributeStrides;
    // Always zero-initialize our backing arrays cleanly (safe whether initializeBindings is YES or NO).
    for (NSUInteger i = 0; i < kNMV2M4MaxBufferBinds; ++i) {
        _buffers[i] = NMV2M4BufSlot{};
    }
    for (NSUInteger i = 0; i < kNMV2M4MaxTextureBinds; ++i) {
        _textures[i] = 0ULL;
    }
    for (NSUInteger i = 0; i < kNMV2M4MaxSamplerBinds; ++i) {
        _samplers[i] = 0ULL;
    }
    return self;
}

- (id<MTLDevice>)device {
    return _device;
}

- (NSString *)label {
    return _label;
}

- (void)setAddress:(MTLGPUAddress)gpuAddress atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex >= _maxBufferBindCount) return;
    std::lock_guard<std::mutex> lock(_mu);
    _buffers[bindingIndex].value = (uint64_t)gpuAddress;
    _buffers[bindingIndex].stride = 0ULL;
    _buffers[bindingIndex].kind = (gpuAddress != 0ULL) ? kNMV2M4BufSlotAddress : kNMV2M4BufSlotUnset;
}

- (void)setAddress:(MTLGPUAddress)gpuAddress
   attributeStride:(NSUInteger)stride
           atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex >= _maxBufferBindCount) return;
    std::lock_guard<std::mutex> lock(_mu);
    _buffers[bindingIndex].value = (uint64_t)gpuAddress;
    _buffers[bindingIndex].stride = (uint64_t)stride;
    if (gpuAddress == 0ULL) {
        _buffers[bindingIndex].kind = kNMV2M4BufSlotUnset;
    } else if (_supportAttributeStrides) {
        _buffers[bindingIndex].kind = kNMV2M4BufSlotAddressWithStride;
    } else {
        _buffers[bindingIndex].kind = kNMV2M4BufSlotAddress;
    }
}

- (void)setResource:(MTLResourceID)resourceID atBufferIndex:(NSUInteger)bindingIndex {
    if (bindingIndex >= _maxBufferBindCount) return;
    std::lock_guard<std::mutex> lock(_mu);
    _buffers[bindingIndex].value = resourceID._impl;
    _buffers[bindingIndex].stride = 0ULL;
    _buffers[bindingIndex].kind = (resourceID._impl != 0ULL) ? kNMV2M4BufSlotResourceID : kNMV2M4BufSlotUnset;
}

- (void)setTexture:(MTLResourceID)resourceID atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex >= _maxTextureBindCount) return;
    std::lock_guard<std::mutex> lock(_mu);
    _textures[bindingIndex] = resourceID._impl;
}

- (void)setSamplerState:(MTLResourceID)resourceID atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex >= _maxSamplerStateBindCount) return;
    std::lock_guard<std::mutex> lock(_mu);
    _samplers[bindingIndex] = resourceID._impl;
}

- (void)nmv2CaptureSnapshot:(NMV2Metal4ArgTableSnapshot *)outSnapshot {
    if (!outSnapshot) return;
    std::lock_guard<std::mutex> lock(_mu);
    outSnapshot->bufCount = (uint8_t)_maxBufferBindCount;
    outSnapshot->texCount = (uint8_t)_maxTextureBindCount;
    outSnapshot->smpCount = (uint8_t)_maxSamplerStateBindCount;
    outSnapshot->supportStrides = (_supportAttributeStrides != NO);
    outSnapshot->valid = true;
    for (NSUInteger i = 0; i < _maxBufferBindCount; ++i) {
        outSnapshot->buffers[i] = _buffers[i];
    }
    for (NSUInteger i = 0; i < _maxTextureBindCount; ++i) {
        outSnapshot->textures[i] = _textures[i];
    }
    for (NSUInteger i = 0; i < _maxSamplerStateBindCount; ++i) {
        outSnapshot->samplers[i] = _samplers[i];
    }
}

@end

// ============================================================================
// Apply Helpers (Replay Captured Snapshot onto NMV2 Compute / Render Encoders)
// ============================================================================

void nmv2_m4_apply_argtable_to_compute(
    id<MTLDevice> device,
    id<MTLComputeCommandEncoder> encoder,
    const NMV2Metal4ArgTableSnapshot &snapshot) {
    if (!device || !encoder || !snapshot.valid) return;

    for (NSUInteger i = 0; i < snapshot.bufCount; ++i) {
        const NMV2M4BufSlot &slot = snapshot.buffers[i];
        if (slot.kind == kNMV2M4BufSlotUnset || slot.value == 0ULL) continue;

        if (slot.kind == kNMV2M4BufSlotAddress || slot.kind == kNMV2M4BufSlotAddressWithStride) {
            uint64_t off = 0ULL;
            id<MTLBuffer> buf = nm_v2_m4_lookup_buffer_for_gpu_va(device, slot.value, &off);
            if (!buf) continue;
            if (slot.kind == kNMV2M4BufSlotAddressWithStride &&
                [encoder respondsToSelector:@selector(setBuffer:offset:attributeStride:atIndex:)]) {
                [encoder setBuffer:buf offset:(NSUInteger)off attributeStride:(NSUInteger)slot.stride atIndex:i];
            } else {
                [encoder setBuffer:buf offset:(NSUInteger)off atIndex:i];
            }
        } else if (slot.kind == kNMV2M4BufSlotResourceID) {
            id obj = nm_v2_m4_lookup_resource_for_id(slot.value);
            id<MTLBuffer> tensorDescBuf = nm_v2_m4_tensor_descriptor_buffer(obj);
            if (tensorDescBuf) {
                [encoder setBuffer:tensorDescBuf offset:0 atIndex:i];
                id<MTLBuffer> dataBuf = nm_v2_m4_tensor_data_buffer(obj);
                if (dataBuf) {
                    [encoder useResource:dataBuf usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
                }
            } else if ([obj conformsToProtocol:@protocol(MTLAccelerationStructure)]) {
                [encoder setAccelerationStructure:(id<MTLAccelerationStructure>)obj atBufferIndex:i];
            } else if ([obj conformsToProtocol:@protocol(MTLVisibleFunctionTable)]) {
                [encoder setVisibleFunctionTable:(id<MTLVisibleFunctionTable>)obj atBufferIndex:i];
            } else if ([obj conformsToProtocol:@protocol(MTLIntersectionFunctionTable)]) {
                [encoder setIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)obj atBufferIndex:i];
            } else {
                // Fallback: treat resourceID._impl as a direct buffer GPU address if registered.
                uint64_t off = 0ULL;
                id<MTLBuffer> buf = nm_v2_m4_lookup_buffer_for_gpu_va(device, slot.value, &off);
                if (buf) {
                    [encoder setBuffer:buf offset:(NSUInteger)off atIndex:i];
                }
            }
        }
    }

    for (NSUInteger i = 0; i < snapshot.texCount; ++i) {
        const uint64_t rid = snapshot.textures[i];
        if (rid == 0ULL) continue;
        id<MTLTexture> tex = nmv2_m4_resolve_texture_id(device, rid);
        if (tex) {
            [encoder setTexture:tex atIndex:i];
        }
    }

    for (NSUInteger i = 0; i < snapshot.smpCount; ++i) {
        const uint64_t rid = snapshot.samplers[i];
        if (rid == 0ULL) continue;
        id<MTLSamplerState> smp = nm_v2_m4_lookup_sampler_for_resource_id(device, rid);
        if (smp) {
            [encoder setSamplerState:smp atIndex:i];
        }
    }
}

void nmv2_m4_apply_argtable_to_render(
    id<MTLDevice> device,
    id<MTLRenderCommandEncoder> encoder,
    MTLRenderStages stages,
    const NMV2Metal4ArgTableSnapshot &snapshot) {
    if (!device || !encoder || !snapshot.valid || stages == 0u) return;

    const BOOL doVert = (stages & MTLRenderStageVertex) != 0;
    const BOOL doFrag = (stages & MTLRenderStageFragment) != 0;
    const BOOL doTile = (stages & MTLRenderStageTile) != 0;
    const BOOL doObj  = (stages & MTLRenderStageObject) != 0;
    const BOOL doMesh = (stages & MTLRenderStageMesh) != 0;

    for (NSUInteger i = 0; i < snapshot.bufCount; ++i) {
        const NMV2M4BufSlot &slot = snapshot.buffers[i];
        if (slot.kind == kNMV2M4BufSlotUnset || slot.value == 0ULL) continue;

        if (slot.kind == kNMV2M4BufSlotAddress || slot.kind == kNMV2M4BufSlotAddressWithStride) {
            uint64_t off = 0ULL;
            id<MTLBuffer> buf = nm_v2_m4_lookup_buffer_for_gpu_va(device, slot.value, &off);
            if (!buf) continue;
            if (doVert) {
                if (slot.kind == kNMV2M4BufSlotAddressWithStride &&
                    [encoder respondsToSelector:@selector(setVertexBuffer:offset:attributeStride:atIndex:)]) {
                    [encoder setVertexBuffer:buf offset:(NSUInteger)off attributeStride:(NSUInteger)slot.stride atIndex:i];
                } else {
                    [encoder setVertexBuffer:buf offset:(NSUInteger)off atIndex:i];
                }
            }
            if (doFrag) [encoder setFragmentBuffer:buf offset:(NSUInteger)off atIndex:i];
            if (doTile) [encoder setTileBuffer:buf offset:(NSUInteger)off atIndex:i];
            if (doObj)  [encoder setObjectBuffer:buf offset:(NSUInteger)off atIndex:i];
            if (doMesh) [encoder setMeshBuffer:buf offset:(NSUInteger)off atIndex:i];
        } else if (slot.kind == kNMV2M4BufSlotResourceID) {
            id obj = nm_v2_m4_lookup_resource_for_id(slot.value);
            id<MTLBuffer> tensorDescBuf = nm_v2_m4_tensor_descriptor_buffer(obj);
            if (tensorDescBuf) {
                if (doVert) [encoder setVertexBuffer:tensorDescBuf offset:0 atIndex:i];
                if (doFrag) [encoder setFragmentBuffer:tensorDescBuf offset:0 atIndex:i];
                if (doTile) [encoder setTileBuffer:tensorDescBuf offset:0 atIndex:i];
                if (doObj)  [encoder setObjectBuffer:tensorDescBuf offset:0 atIndex:i];
                if (doMesh) [encoder setMeshBuffer:tensorDescBuf offset:0 atIndex:i];
                id<MTLBuffer> dataBuf = nm_v2_m4_tensor_data_buffer(obj);
                if (dataBuf) {
                    [encoder useResource:dataBuf
                                   usage:(MTLResourceUsageRead | MTLResourceUsageWrite)
                                  stages:stages];
                }
            } else if ([obj conformsToProtocol:@protocol(MTLAccelerationStructure)]) {
                id<MTLAccelerationStructure> as = (id<MTLAccelerationStructure>)obj;
                if (doVert) [encoder setVertexAccelerationStructure:as atBufferIndex:i];
                if (doFrag) [encoder setFragmentAccelerationStructure:as atBufferIndex:i];
                if (doTile) [encoder setTileAccelerationStructure:as atBufferIndex:i];
            } else if ([obj conformsToProtocol:@protocol(MTLVisibleFunctionTable)]) {
                id<MTLVisibleFunctionTable> vft = (id<MTLVisibleFunctionTable>)obj;
                if (doVert) [encoder setVertexVisibleFunctionTable:vft atBufferIndex:i];
                if (doFrag) [encoder setFragmentVisibleFunctionTable:vft atBufferIndex:i];
                if (doTile) [encoder setTileVisibleFunctionTable:vft atBufferIndex:i];
            } else if ([obj conformsToProtocol:@protocol(MTLIntersectionFunctionTable)]) {
                id<MTLIntersectionFunctionTable> ift = (id<MTLIntersectionFunctionTable>)obj;
                if (doVert) [encoder setVertexIntersectionFunctionTable:ift atBufferIndex:i];
                if (doFrag) [encoder setFragmentIntersectionFunctionTable:ift atBufferIndex:i];
                if (doTile) [encoder setTileIntersectionFunctionTable:ift atBufferIndex:i];
            } else {
                uint64_t off = 0ULL;
                id<MTLBuffer> buf = nm_v2_m4_lookup_buffer_for_gpu_va(device, slot.value, &off);
                if (buf) {
                    if (doVert) [encoder setVertexBuffer:buf offset:(NSUInteger)off atIndex:i];
                    if (doFrag) [encoder setFragmentBuffer:buf offset:(NSUInteger)off atIndex:i];
                    if (doTile) [encoder setTileBuffer:buf offset:(NSUInteger)off atIndex:i];
                    if (doObj)  [encoder setObjectBuffer:buf offset:(NSUInteger)off atIndex:i];
                    if (doMesh) [encoder setMeshBuffer:buf offset:(NSUInteger)off atIndex:i];
                }
            }
        }
    }

    for (NSUInteger i = 0; i < snapshot.texCount; ++i) {
        const uint64_t rid = snapshot.textures[i];
        if (rid == 0ULL) continue;
        id<MTLTexture> tex = nmv2_m4_resolve_texture_id(device, rid);
        if (!tex) continue;
        if (doVert) [encoder setVertexTexture:tex atIndex:i];
        if (doFrag) [encoder setFragmentTexture:tex atIndex:i];
        if (doTile) [encoder setTileTexture:tex atIndex:i];
        if (doObj)  [encoder setObjectTexture:tex atIndex:i];
        if (doMesh) [encoder setMeshTexture:tex atIndex:i];
    }

    for (NSUInteger i = 0; i < snapshot.smpCount; ++i) {
        const uint64_t rid = snapshot.samplers[i];
        if (rid == 0ULL) continue;
        id<MTLSamplerState> smp = nm_v2_m4_lookup_sampler_for_resource_id(device, rid);
        if (!smp) continue;
        if (doVert) [encoder setVertexSamplerState:smp atIndex:i];
        if (doFrag) [encoder setFragmentSamplerState:smp atIndex:i];
        if (doTile) [encoder setTileSamplerState:smp atIndex:i];
        if (doObj)  [encoder setObjectSamplerState:smp atIndex:i];
        if (doMesh) [encoder setMeshSamplerState:smp atIndex:i];
    }
}

// ============================================================================
// NMV2TextureViewPool (<MTLTextureViewPool>)
// ============================================================================

@implementation NMV2TextureViewPool {
@private
    std::mutex _mu;
    __weak id<MTLDevice> _device;
    NSString *_label;
    NSUInteger _resourceViewCount;
    uint64_t _baseId;
    uint32_t _tier2BaseSlot;
    NSMutableArray<id> *_views; // NSNull for empty, id<MTLTexture> for populated
}

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             descriptor:(MTLResourceViewPoolDescriptor *)descriptor
                                  error:(NSError * _Nullable * _Nullable)error {
    if (!device || !descriptor) {
        if (error) *error = nmv2_m4_arg_error(@"MTLResourceViewPoolDescriptor is nil");
        return nil;
    }
    if (descriptor.resourceViewCount == 0u || descriptor.resourceViewCount > 65535u) {
        if (error) {
            *error = nmv2_m4_arg_error(@"MTLResourceViewPoolDescriptor resourceViewCount must be in 1..65535");
        }
        return nil;
    }
    self = [super init];
    if (!self) return nil;
    _device = device;
    _label = descriptor.label ? [descriptor.label copy] : nil;
    _resourceViewCount = descriptor.resourceViewCount;
    _tier2BaseSlot = nm_v2_m4_alloc_tier2_tex_slot_block(device, (uint32_t)_resourceViewCount);
    if (_tier2BaseSlot != 0u) {
        _baseId = (uint64_t)_tier2BaseSlot;
    } else {
        _baseId = gNmV2M4ViewPoolFallbackId.fetch_add((uint64_t)_resourceViewCount, std::memory_order_relaxed);
    }
    _views = [[NSMutableArray alloc] initWithCapacity:_resourceViewCount];
    for (NSUInteger i = 0; i < _resourceViewCount; ++i) {
        [_views addObject:[NSNull null]];
    }
    return self;
}

- (void)dealloc {
    id<MTLDevice> dev = _device;
    for (NSUInteger i = 0; i < _resourceViewCount; ++i) {
        const uint64_t rid = _baseId + (uint64_t)i;
        if (_tier2BaseSlot != 0u && dev) {
            nm_v2_m4_unregister_tier2_tex_owner(dev, _tier2BaseSlot + (uint32_t)i);
        }
        nm_v2_m4_unregister_resource_id(rid);
    }
    if (_tier2BaseSlot != 0u && dev) {
        nm_v2_m4_free_tier2_tex_slot_block(dev, _tier2BaseSlot, (uint32_t)_resourceViewCount);
        _tier2BaseSlot = 0u;
    }
}

- (MTLResourceID)baseResourceID {
    return MTLResourceID{_baseId};
}

- (NSUInteger)resourceViewCount {
    return _resourceViewCount;
}

- (id<MTLDevice>)device {
    return _device;
}

- (NSString *)label {
    return _label;
}

- (MTLResourceID)_storeViewLocked:(nullable id<MTLTexture>)view atIndex:(NSUInteger)index {
    const uint64_t rid = _baseId + (uint64_t)index;
    id<MTLDevice> dev = _device;
    if (view) {
        _views[index] = view;
        nm_v2_m4_register_resource_id(rid, view);
        if (_tier2BaseSlot != 0u && dev) {
            uint32_t dwords[16]{};
            if (nm_v2_m4_pack_texture_descriptor(view, dwords)) {
                nm_v2_m4_write_tier2_tex_slot(dev, _tier2BaseSlot + (uint32_t)index, dwords);
            }
            nm_v2_m4_register_tier2_tex_owner(dev, _tier2BaseSlot + (uint32_t)index, view);
        }
    } else {
        _views[index] = [NSNull null];
        nm_v2_m4_unregister_resource_id(rid);
        if (_tier2BaseSlot != 0u && dev) {
            nm_v2_m4_unregister_tier2_tex_owner(dev, _tier2BaseSlot + (uint32_t)index);
        }
    }
    return MTLResourceID{rid};
}

- (nullable id<MTLTexture>)nmv2TextureAtSlotIndex:(NSUInteger)index {
    std::lock_guard<std::mutex> lock(_mu);
    if (index >= _resourceViewCount) return nil;
    id obj = _views[index];
    return (obj && obj != [NSNull null]) ? (id<MTLTexture>)obj : nil;
}

- (MTLResourceID)setTextureView:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index >= _resourceViewCount) return MTLResourceID{0ULL};
    std::lock_guard<std::mutex> lock(_mu);
    return [self _storeViewLocked:texture atIndex:index];
}

- (MTLResourceID)setTextureView:(id<MTLTexture>)texture
                     descriptor:(MTLTextureViewDescriptor *)descriptor
                        atIndex:(NSUInteger)index {
    if (!texture || !descriptor || index >= _resourceViewCount) return MTLResourceID{0ULL};
    id<MTLTexture> view = nil;
    if ([texture respondsToSelector:@selector(newTextureViewWithDescriptor:)]) {
        view = [texture newTextureViewWithDescriptor:descriptor];
    }
    if (!view) {
        view = [texture newTextureViewWithPixelFormat:descriptor.pixelFormat
                                          textureType:descriptor.textureType
                                               levels:descriptor.levelRange
                                               slices:descriptor.sliceRange
                                              swizzle:descriptor.swizzle];
    }
    std::lock_guard<std::mutex> lock(_mu);
    return [self _storeViewLocked:view atIndex:index];
}

- (MTLResourceID)setTextureViewFromBuffer:(id<MTLBuffer>)buffer
                               descriptor:(MTLTextureDescriptor *)descriptor
                                   offset:(NSUInteger)offset
                              bytesPerRow:(NSUInteger)bytesPerRow
                                  atIndex:(NSUInteger)index {
    if (!buffer || !descriptor || index >= _resourceViewCount) return MTLResourceID{0ULL};
    id<MTLTexture> view = [buffer newTextureWithDescriptor:descriptor offset:offset bytesPerRow:bytesPerRow];
    std::lock_guard<std::mutex> lock(_mu);
    return [self _storeViewLocked:view atIndex:index];
}

- (MTLResourceID)copyResourceViewsFromPool:(id<MTLResourceViewPool>)sourcePool
                               sourceRange:(NSRange)sourceRange
                          destinationIndex:(NSUInteger)destinationIndex {
    if (![sourcePool isKindOfClass:[NMV2TextureViewPool class]]) return MTLResourceID{0ULL};
    if (destinationIndex >= _resourceViewCount || sourceRange.length == 0u) {
        return MTLResourceID{destinationIndex < _resourceViewCount ? (_baseId + destinationIndex) : 0ULL};
    }
    NMV2TextureViewPool *src = (NMV2TextureViewPool *)sourcePool;
    const NSUInteger copyCount = MIN(sourceRange.length, _resourceViewCount - destinationIndex);
    NSMutableArray<id> *copied = [[NSMutableArray alloc] initWithCapacity:copyCount];
    for (NSUInteger i = 0; i < copyCount; ++i) {
        id<MTLTexture> t = [src nmv2TextureAtSlotIndex:(sourceRange.location + i)];
        [copied addObject:(t ?: (id)[NSNull null])];
    }
    std::lock_guard<std::mutex> lock(_mu);
    for (NSUInteger i = 0; i < copyCount; ++i) {
        id obj = copied[i];
        id<MTLTexture> tex = (obj != [NSNull null]) ? (id<MTLTexture>)obj : nil;
        [self _storeViewLocked:tex atIndex:(destinationIndex + i)];
    }
    return MTLResourceID{_baseId + (uint64_t)destinationIndex};
}

@end

// ============================================================================
// Device Factory Entrypoints
// ============================================================================

id<MTL4ArgumentTable> _Nullable nmv2_m4_new_argument_table(
    id<MTLDevice> device,
    MTL4ArgumentTableDescriptor * _Nullable descriptor,
    NSError * _Nullable * _Nullable error) {
    return [[NMV2Metal4ArgumentTable alloc] initWithDevice:device descriptor:descriptor error:error];
}

id<MTLTextureViewPool> _Nullable nmv2_m4_new_texture_view_pool(
    id<MTLDevice> device,
    MTLResourceViewPoolDescriptor * _Nullable descriptor,
    NSError * _Nullable * _Nullable error) {
    return [[NMV2TextureViewPool alloc] initWithDevice:device descriptor:descriptor error:error];
}

// ============================================================================
// Weak-Reference Resource ID Registries (NMV2Metal4Bridge.h)
// ============================================================================

void nm_v2_m4_register_tier2_tex_owner(id<MTLDevice> device, uint32_t slot, id<MTLTexture> tex) {
    if (!device || slot == 0u || !tex) return;
    auto &r = nmv2_m4_registries();
    std::lock_guard<std::mutex> lock(r.mu);
    r.texByDevSlot[nmv2_m4_dev_slot_key(device, slot)].obj = tex;
}

void nm_v2_m4_unregister_tier2_tex_owner(id<MTLDevice> device, uint32_t slot) {
    if (!device || slot == 0u) return;
    auto &r = nmv2_m4_registries();
    std::lock_guard<std::mutex> lock(r.mu);
    r.texByDevSlot.erase(nmv2_m4_dev_slot_key(device, slot));
}

id<MTLTexture> _Nullable nm_v2_m4_lookup_texture_for_resource_id(id<MTLDevice> device, uint64_t resourceID) {
    if (!device || resourceID == 0ULL) return nil;
    auto &r = nmv2_m4_registries();
    std::lock_guard<std::mutex> lock(r.mu);
    if (resourceID < 65536ULL) {
        auto it = r.texByDevSlot.find(nmv2_m4_dev_slot_key(device, (uint32_t)resourceID));
        if (it != r.texByDevSlot.end()) {
            id strong = it->second.obj;
            if (strong && [strong conformsToProtocol:@protocol(MTLTexture)]) {
                return (id<MTLTexture>)strong;
            }
            if (!strong) r.texByDevSlot.erase(it);
        }
    }
    auto git = r.genericById.find(resourceID);
    if (git != r.genericById.end()) {
        id strong = git->second.obj;
        if (strong && [strong conformsToProtocol:@protocol(MTLTexture)]) {
            return (id<MTLTexture>)strong;
        }
        if (!strong) r.genericById.erase(git);
    }
    return nil;
}

void nm_v2_m4_register_tier2_smp_owner(id<MTLDevice> device, uint32_t slot, id<MTLSamplerState> smp) {
    if (!device || slot == 0u || !smp) return;
    auto &r = nmv2_m4_registries();
    std::lock_guard<std::mutex> lock(r.mu);
    r.smpByDevSlot[nmv2_m4_dev_slot_key(device, slot)].obj = smp;
}

void nm_v2_m4_unregister_tier2_smp_owner(id<MTLDevice> device, uint32_t slot) {
    if (!device || slot == 0u) return;
    auto &r = nmv2_m4_registries();
    std::lock_guard<std::mutex> lock(r.mu);
    r.smpByDevSlot.erase(nmv2_m4_dev_slot_key(device, slot));
}

id<MTLSamplerState> _Nullable nm_v2_m4_lookup_sampler_for_resource_id(id<MTLDevice> device, uint64_t resourceID) {
    if (!device || resourceID == 0ULL) return nil;
    auto &r = nmv2_m4_registries();
    std::lock_guard<std::mutex> lock(r.mu);
    if (resourceID < 4096ULL) {
        auto it = r.smpByDevSlot.find(nmv2_m4_dev_slot_key(device, (uint32_t)resourceID));
        if (it != r.smpByDevSlot.end()) {
            id strong = it->second.obj;
            if (strong && [strong conformsToProtocol:@protocol(MTLSamplerState)]) {
                return (id<MTLSamplerState>)strong;
            }
            if (!strong) r.smpByDevSlot.erase(it);
        }
    }
    auto git = r.genericById.find(resourceID);
    if (git != r.genericById.end()) {
        id strong = git->second.obj;
        if (strong && [strong conformsToProtocol:@protocol(MTLSamplerState)]) {
            return (id<MTLSamplerState>)strong;
        }
        if (!strong) r.genericById.erase(git);
    }
    return nil;
}

void nm_v2_m4_register_resource_id(uint64_t resourceID, id resource) {
    if (resourceID == 0ULL || !resource) return;
    auto &r = nmv2_m4_registries();
    std::lock_guard<std::mutex> lock(r.mu);
    r.genericById[resourceID].obj = resource;
}

void nm_v2_m4_unregister_resource_id(uint64_t resourceID) {
    if (resourceID == 0ULL) return;
    auto &r = nmv2_m4_registries();
    std::lock_guard<std::mutex> lock(r.mu);
    r.genericById.erase(resourceID);
}

id _Nullable nm_v2_m4_lookup_resource_for_id(uint64_t resourceID) {
    if (resourceID == 0ULL) return nil;
    auto &r = nmv2_m4_registries();
    std::lock_guard<std::mutex> lock(r.mu);
    auto it = r.genericById.find(resourceID);
    if (it == r.genericById.end()) return nil;
    id strong = it->second.obj;
    if (!strong) {
        r.genericById.erase(it);
        return nil;
    }
    return strong;
}

#pragma clang diagnostic pop
