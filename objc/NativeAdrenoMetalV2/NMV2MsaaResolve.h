// SPDX-License-Identifier: BSD-2-Clause-Patent
// NativeAdrenoMetalV2 MSAA Depth / Stencil Resolve (Metal 3 M3-P1-2e).
// Executes post-pass shader-based MSAA depth & stencil resolves supporting:
//   - MTLMultisampleDepthResolveFilter: Sample0, Min, Max (2x & 4x, D32F / D16 / D32F_S8)
//   - MTLMultisampleStencilResolveFilter: Sample0, DepthResolvedSample (2x & 4x, S8 / D32F_S8)
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>

struct NMV2MsaaDepthStencilResolve {
    id<MTLTexture> _Nullable depthSrc = nil;
    id<MTLTexture> _Nullable depthDst = nil;
    id<MTLTexture> _Nullable stencilSrc = nil;
    id<MTLTexture> _Nullable stencilDst = nil;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t sampleCount = 0u;
    uint32_t layers = 1u;
    uint32_t depthFilter = 0u;   // MTLMultisampleDepthResolveFilter
    uint32_t stencilFilter = 0u; // MTLMultisampleStencilResolveFilter
    BOOL depthActive = NO;
    BOOL depthDeferred = NO;
    BOOL stencilActive = NO;
    BOOL stencilDeferred = NO;
};

#ifdef __cplusplus
extern "C" {
#endif

// Execute any active MSAA depth and/or stencil resolves on `cmdBuf` immediately after
// the originating render pass ends. Returns YES on success or no-op, NO if pipeline setup fails.
BOOL nmv2_msaa_execute_depth_stencil_resolve(
    const void * _Nullable ownerKey,
    id<MTLCommandBuffer> _Nonnull cmdBuf,
    const NMV2MsaaDepthStencilResolve * _Nonnull req);

// Release cached resolve libraries/pipelines when a device state is torn down.
void nmv2_msaa_resolve_release_owner(const void * _Nullable ownerKey);

#ifdef __cplusplus
}
#endif
