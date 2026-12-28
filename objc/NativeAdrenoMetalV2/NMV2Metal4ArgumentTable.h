// SPDX-License-Identifier: BSD-2-Clause-Patent
#ifndef NATIVEMETAL_NMV2_METAL4_ARGUMENT_TABLE_H
#define NATIVEMETAL_NMV2_METAL4_ARGUMENT_TABLE_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

NS_ASSUME_NONNULL_BEGIN

static constexpr NSUInteger kNMV2M4MaxBufferBinds = 31u;
static constexpr NSUInteger kNMV2M4MaxTextureBinds = 128u;
static constexpr NSUInteger kNMV2M4MaxSamplerBinds = 16u;

enum NMV2M4BufSlotKind : uint8_t {
    kNMV2M4BufSlotUnset = 0,
    kNMV2M4BufSlotAddress = 1,
    kNMV2M4BufSlotAddressWithStride = 2,
    kNMV2M4BufSlotResourceID = 3,
};

struct NMV2M4BufSlot {
    uint64_t value = 0ULL;   // gpuAddress or resourceID._impl
    uint64_t stride = 0ULL;  // attributeStride (when kind == kNMV2M4BufSlotAddressWithStride)
    NMV2M4BufSlotKind kind = kNMV2M4BufSlotUnset;
};

// Immutable draw/dispatch-time snapshot of an MTL4ArgumentTable.
// Apple M4 snapshots bound argument-table slots at every draw/dispatch call so
// mutating the same MTL4ArgumentTable between dispatches affects only later work.
struct NMV2Metal4ArgTableSnapshot {
    uint8_t bufCount = 0;
    uint8_t texCount = 0;
    uint8_t smpCount = 0;
    bool supportStrides = false;
    bool valid = false;
    NMV2M4BufSlot buffers[kNMV2M4MaxBufferBinds];
    uint64_t textures[kNMV2M4MaxTextureBinds];
    uint64_t samplers[kNMV2M4MaxSamplerBinds];

    NMV2Metal4ArgTableSnapshot() {
        for (NSUInteger i = 0; i < kNMV2M4MaxTextureBinds; ++i) textures[i] = 0ULL;
        for (NSUInteger i = 0; i < kNMV2M4MaxSamplerBinds; ++i) samplers[i] = 0ULL;
    }
};

API_AVAILABLE(macos(26.0))
@interface NMV2Metal4ArgumentTable : NSObject <MTL4ArgumentTable>

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             descriptor:(MTL4ArgumentTableDescriptor *)descriptor
                                  error:(NSError * _Nullable * _Nullable)error;

- (void)nmv2CaptureSnapshot:(NMV2Metal4ArgTableSnapshot *)outSnapshot;

@end

API_AVAILABLE(macos(26.0))
@interface NMV2TextureViewPool : NSObject <MTLTextureViewPool>

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             descriptor:(MTLResourceViewPoolDescriptor *)descriptor
                                  error:(NSError * _Nullable * _Nullable)error;

- (nullable id<MTLTexture>)nmv2TextureAtSlotIndex:(NSUInteger)index;

@end

// Device factory helpers invoked by NMV2DeviceMethods.
id<MTL4ArgumentTable> _Nullable nmv2_m4_new_argument_table(
    id<MTLDevice> device,
    MTL4ArgumentTableDescriptor * _Nullable descriptor,
    NSError * _Nullable * _Nullable error);

id<MTLTextureViewPool> _Nullable nmv2_m4_new_texture_view_pool(
    id<MTLDevice> device,
    MTLResourceViewPoolDescriptor * _Nullable descriptor,
    NSError * _Nullable * _Nullable error);

// Applies a captured argument-table snapshot onto an underlying NMV2 encoder.
void nmv2_m4_apply_argtable_to_compute(
    id<MTLDevice> device,
    id<MTLComputeCommandEncoder> encoder,
    const NMV2Metal4ArgTableSnapshot &snapshot);

void nmv2_m4_apply_argtable_to_render(
    id<MTLDevice> device,
    id<MTLRenderCommandEncoder> encoder,
    MTLRenderStages stages,
    const NMV2Metal4ArgTableSnapshot &snapshot);

NS_ASSUME_NONNULL_END

#pragma clang diagnostic pop

#endif // NATIVEMETAL_NMV2_METAL4_ARGUMENT_TABLE_H
