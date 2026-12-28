// SPDX-License-Identifier: BSD-2-Clause-Patent
#ifndef NMV2_METAL31_SUPPORT_H
#define NMV2_METAL31_SUPPORT_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>

// Metal 3.1 (macOS 14.0 / iOS 17.0) texture usage bit for shader atomics.
// Defined defensively for SDKs older than macOS 14.0.
static constexpr MTLTextureUsage kNMV2TextureUsageShaderAtomic = (MTLTextureUsage)0x0020u;

static inline BOOL nm_v2_usage_has_shader_atomic(MTLTextureUsage usage) {
    return (usage & kNMV2TextureUsageShaderAtomic) != 0;
}

static inline BOOL nm_v2_usage_is_shader_writable(MTLTextureUsage usage) {
    return (usage & (MTLTextureUsageShaderWrite | kNMV2TextureUsageShaderAtomic)) != 0;
}

// Metal 3.1 packed float vertex formats (defensive constants for older SDKs).
static constexpr MTLVertexFormat kNMV2VertexFormatFloatRG11B10 = (MTLVertexFormat)54u;
static constexpr MTLVertexFormat kNMV2VertexFormatFloatRGB9E5  = (MTLVertexFormat)55u;

static inline uint32_t nm_v2_rgb9e5_vertex_attr_mask(MTLVertexDescriptor *vdesc) {
    if (!vdesc) return 0u;
    uint32_t mask = 0u;
    for (NSUInteger a = 0u; a < 31u; ++a) {
        MTLVertexAttributeDescriptor *ad = vdesc.attributes[a];
        if (ad && ad.format == kNMV2VertexFormatFloatRGB9E5) {
            mask |= (1u << (uint32_t)a);
        }
    }
    return mask;
}

#ifdef __cplusplus
extern "C" {
#endif

// Returns a cached MTLArchitecture instance identifying the active Adreno GPU
// generation ("adreno_a830", "adreno_a750", "adreno_a740", "adreno_x1_85").
MTLArchitecture *nmv2_architecture_for_chip_id(uint32_t chipId);

// Returns the architecture string name for a given Adreno chip ID.
NSString *nmv2_architecture_name_for_chip_id(uint32_t chipId);

#ifdef __cplusplus
}
#endif

#endif // NMV2_METAL31_SUPPORT_H
