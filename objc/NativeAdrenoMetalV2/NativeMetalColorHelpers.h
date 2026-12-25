// SPDX-License-Identifier: BSD-2-Clause-Patent
// Modular color pipeline helpers for NativeAdrenoMetalV2:
//   - Linear-space sRGB MSAA 2x/4x resolve shader & gate
//   - Apple private bi-planar YCbCr (500..545) classifier & BT.601/BT.709/BT.2020 matrix builder
#pragma once

#import <CoreFoundation/CoreFoundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "native_metal/resource_contract.h"

namespace nm_v2_color {

constexpr bool isSrgbColorFormat(uint16_t nmFmt) {
    return nmFmt == NM_FMT_BGRA8_UNORM_SRGB ||
           nmFmt == NM_FMT_RGBA8_UNORM_SRGB ||
           nmFmt == NM_FMT_RG8_UNORM_SRGB ||
           nmFmt == NM_FMT_R8_UNORM_SRGB;
}

inline bool linearSrgbMsaaResolveEnabled() {
    static const bool enabled = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_LINEAR_SRGB_MSAA_RESOLVE");
        return !(e && e[0] != '\0' && e[0] != '0');
    }();
    return enabled;
}

inline bool gpuYcbcrConvertEnabled() {
    static const bool enabled = []() {
        const char *e = getenv("NATIVE_METAL_DISABLE_YCBCR_RGB_CONVERT");
        return !(e && e[0] != '\0' && e[0] != '0');
    }();
    return enabled;
}

// Embedded MSL for exact linear-space sRGB MSAA resolve (TPL1 hardware sRGB->linear
// decode on texture2d_ms::read + FP32 average + RB hardware linear->sRGB encode).
static constexpr const char *kLinearSrgbMsaaResolveMsl = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct NmColorVsOut {
    float4 pos [[position]];
};

vertex NmColorVsOut nm_color_full_vs(uint vid [[vertex_id]]) {
    float2 uv = float2(float((vid << 1) & 2u), float(vid & 2u));
    NmColorVsOut o;
    o.pos = float4(uv * 2.0f - 1.0f, 0.0f, 1.0f);
    return o;
}

fragment float4 nm_srgb_msaa_resolve_2x_fs(NmColorVsOut in [[stage_in]],
                                           texture2d_ms<float> ms [[texture(0)]]) {
    uint2 p = uint2(in.pos.xy);
    return 0.5f * (ms.read(p, 0) + ms.read(p, 1));
}

fragment float4 nm_srgb_msaa_resolve_4x_fs(NmColorVsOut in [[stage_in]],
                                           texture2d_ms<float> ms [[texture(0)]]) {
    uint2 p = uint2(in.pos.xy);
    return 0.25f * (ms.read(p, 0) + ms.read(p, 1) + ms.read(p, 2) + ms.read(p, 3));
}
)MSL";

// Apple private YCbCr pixel formats (500..545) used by CoreAnimation / AVFoundation / VideoToolbox.
enum class YcbcrMode : uint8_t {
    None = 0,
    ConvertedRgb8 = 1,      // 500, 502, 503 -> RGBA8Unorm
    ConvertedSrgb8 = 2,     // 520, 522, 523 -> RGBA8Unorm_sRGB
    ConvertedRgb10 = 3,     // 505, 506, 507 -> RGB10A2Unorm
    RawCodes8 = 4,          // 540, 541, 542 -> raw (Cr, Y, Cb, 1)
    RawCodes10 = 5,         // 543, 544, 545 -> raw (Cr, Y, Cb, 1)
};

constexpr YcbcrMode classifyAppleYcbcrFormat(uint64_t mtlFmt) {
    switch (mtlFmt) {
        case 500u: case 502u: case 503u:
            return YcbcrMode::ConvertedRgb8;
        case 520u: case 522u: case 523u:
            return YcbcrMode::ConvertedSrgb8;
        case 505u: case 506u: case 507u:
            return YcbcrMode::ConvertedRgb10;
        case 540u: case 541u: case 542u:
            return YcbcrMode::RawCodes8;
        case 543u: case 544u: case 545u:
            return YcbcrMode::RawCodes10;
        default:
            return YcbcrMode::None;
    }
}

constexpr bool isConvertedYcbcrMode(YcbcrMode mode) {
    return mode == YcbcrMode::ConvertedRgb8 ||
           mode == YcbcrMode::ConvertedSrgb8 ||
           mode == YcbcrMode::ConvertedRgb10;
}

constexpr MTLPixelFormat convertedTargetPixelFormat(YcbcrMode mode) {
    switch (mode) {
        case YcbcrMode::ConvertedSrgb8: return MTLPixelFormatRGBA8Unorm_sRGB;
        case YcbcrMode::ConvertedRgb10: return MTLPixelFormatRGB10A2Unorm;
        default:                        return MTLPixelFormatRGBA8Unorm;
    }
}

enum class YcbcrStandard : uint8_t {
    BT601 = 0,
    BT709 = 1,
    BT2020 = 2,
};

struct YcbcrMatrixUniform {
    // Rows compute R, G, B from normalized (Y, Cb, Cr, 1.0):
    //   r = dot(row0, float4(y, cb, cr, 1.0))
    //   g = dot(row1, float4(y, cb, cr, 1.0))
    //   b = dot(row2, float4(y, cb, cr, 1.0))
    float row0[4];
    float row1[4];
    float row2[4];
    float invSize[4]; // (1/w, 1/h, 0, 0)
};

inline YcbcrStandard ycbcrStandardFromCfString(CFTypeRef matrixVal) {
    if (matrixVal && CFGetTypeID(matrixVal) == CFStringGetTypeID()) {
        if (CFEqual(matrixVal, CFSTR("ITU_R_709_2")) ||
            CFEqual(matrixVal, CFSTR("SMPTE_240M_1995"))) {
            return YcbcrStandard::BT709;
        }
        if (CFEqual(matrixVal, CFSTR("ITU_R_2020"))) {
            return YcbcrStandard::BT2020;
        }
    }
    return YcbcrStandard::BT601;
}

inline void buildYcbcrToRgbMatrix(YcbcrStandard stdKind, bool fullRange, uint32_t bits,
                                  uint32_t width, uint32_t height, YcbcrMatrixUniform &out) {
    double kr = 0.299;
    double kb = 0.114;
    if (stdKind == YcbcrStandard::BT709) {
        kr = 0.2126;
        kb = 0.0722;
    } else if (stdKind == YcbcrStandard::BT2020) {
        kr = 0.2627;
        kb = 0.0593;
    }
    const double kg = 1.0 - kr - kb;

    // Input (Y, Cb, Cr) from Adreno TPL1 hardware FMT6_R8_G8B8_2PLANE_420_UNORM / FMT6_P010:
    // - 8-bit UNORM maps code c in [0..255] to c / 255.0
    // - P010 UNORM maps 10-bit code c in [0..1023] stored in upper 10 bits to (c * 64) / 65535.0
    const double maxNorm = (bits == 10u) ? (65535.0 / 64.0) : 255.0;
    const double yOff = fullRange ? 0.0 : (bits == 10u ? 64.0 : 16.0);
    const double ySpan = fullRange ? (bits == 10u ? 1023.0 : 255.0)
                                   : (bits == 10u ? 876.0 : 219.0);
    const double cMid = (bits == 10u ? 512.0 : 128.0);
    const double cSpan = fullRange ? (bits == 10u ? 1023.0 : 255.0)
                                   : (bits == 10u ? 896.0 : 224.0);

    const double sy = maxNorm / ySpan;
    const double sc = maxNorm / cSpan;
    const double by = -yOff / ySpan;
    const double bc = -cMid / cSpan;

    const double rCr = 2.0 * (1.0 - kr);
    const double gCb = -2.0 * (1.0 - kb) * kb / kg;
    const double gCr = -2.0 * (1.0 - kr) * kr / kg;
    const double bCb = 2.0 * (1.0 - kb);

    out.row0[0] = (float)sy;
    out.row0[1] = 0.0f;
    out.row0[2] = (float)(rCr * sc);
    out.row0[3] = (float)(by + rCr * bc);

    out.row1[0] = (float)sy;
    out.row1[1] = (float)(gCb * sc);
    out.row1[2] = (float)(gCr * sc);
    out.row1[3] = (float)(by + (gCb + gCr) * bc);

    out.row2[0] = (float)sy;
    out.row2[1] = (float)(bCb * sc);
    out.row2[2] = 0.0f;
    out.row2[3] = (float)(by + bCb * bc);

    out.invSize[0] = width ? (1.0f / (float)width) : 0.0f;
    out.invSize[1] = height ? (1.0f / (float)height) : 0.0f;
    out.invSize[2] = 0.0f;
    out.invSize[3] = 0.0f;
}

// Embedded MSL for GPU-accelerated YCbCr 2-plane -> RGB conversion (hardware TPL1
// chroma upsampling + exact BT.601/BT.709/BT.2020 color matrix in a single draw).
static constexpr const char *kYcbcrToRgbMsl = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct NmYuvVsOut {
    float4 pos [[position]];
};

struct NmYuvMat {
    float4 row0;
    float4 row1;
    float4 row2;
    float4 invSize;
};

vertex NmYuvVsOut nm_ycbcr_full_vs(uint vid [[vertex_id]]) {
    float2 uv = float2(float((vid << 1) & 2u), float(vid & 2u));
    NmYuvVsOut o;
    o.pos = float4(uv * 2.0f - 1.0f, 0.0f, 1.0f);
    return o;
}

fragment float4 nm_ycbcr_to_rgb_fs(NmYuvVsOut in [[stage_in]],
                                   texture2d<float> src [[texture(0)]],
                                   constant NmYuvMat &m [[buffer(0)]]) {
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = in.pos.xy * m.invSize.xy;
    float3 ycc = src.sample(s, uv).xyz;
    float4 v = float4(ycc, 1.0f);
    float r = saturate(dot(m.row0, v));
    float g = saturate(dot(m.row1, v));
    float b = saturate(dot(m.row2, v));
    return float4(r, g, b, 1.0f);
}
)MSL";

} // namespace nm_v2_color
