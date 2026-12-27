// SPDX-License-Identifier: BSD-2-Clause-Patent
// NativeAdrenoMetalV2 Custom Sampler Border Color Table (Metal 3 M3-P1-2d).
// Manages a lazy device-global 128B-aligned bcolor_entry table BO (256 slots = 32 KiB)
// programmed via TPL1_GFX_BORDER_COLOR_BASE / TPL1_CS_BORDER_COLOR_BASE.
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "pm4_a740/descriptors_a740.h"

#ifdef __cplusplus
extern "C" {
#endif

// Inspect MTLSamplerDescriptor for custom border color (borderColorSPI == 3 / Custom).
// If custom, lazily allocates a deduplicated 128B slot on the owner's border color table BO,
// sets outParams->border_color = NM_A740_BORDER_CUSTOM and outParams->border_color_slot,
// and returns the backing id<MTLBuffer> (to pin RO whenever this sampler is bound).
// Returns nil for standard TransparentBlack / OpaqueBlack / OpaqueWhite samplers.
id<MTLBuffer> _Nullable nmv2_border_color_configure_sampler(
    const void * _Nullable ownerKey,
    id<MTLDevice> _Nonnull device,
    MTLSamplerDescriptor * _Nullable descriptor,
    NmA740SamplerDescParams * _Nonnull outParams);

// Return the active border color table BO for an owner (if any custom sampler has been created).
id<MTLBuffer> _Nullable nmv2_border_color_get_buffer(const void * _Nullable ownerKey);

// Release the cached border color table when a device state is torn down.
void nmv2_border_color_release_owner(const void * _Nullable ownerKey);

#ifdef __cplusplus
}
#endif
