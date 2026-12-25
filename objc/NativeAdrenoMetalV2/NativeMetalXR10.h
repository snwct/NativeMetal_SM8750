// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#import <Metal/Metal.h>
#include <TargetConditionals.h>
#include <algorithm>
#include <cmath>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <string_view>

// Extended XR10 format support (BGRA10_XR, BGRA10_XR_sRGB, BGR10_XR, BGR10_XR_sRGB).
// Adreno GPUs lack native 10-bit biased [-0.752941, 1.25098] XR10 storage, so XR10
// textures are backed by linear RGBA16Float on GPU (whose [-65504, 65504] range and
// 11-bit significand strictly cover XR10 with zero clamping) while CPU replaceRegion:/
// getBytes: convert exact Metal XR10 biased-10-bit (and mirrored extended-sRGB) rows.
// WindowServer retains its narrow BGRA10_XR private-2D/scanout convention.
namespace nm_v2_xr10 {

constexpr bool windowServer(const char *program) {
#if TARGET_OS_OSX
    return program && std::string_view(program) == "WindowServer";
#else
    (void)program;
    return false;
#endif
}

inline bool currentProcess() {
    static const bool enabled = windowServer(getprogname());
    return enabled;
}

constexpr bool isExtendedXR10(MTLPixelFormat format) {
    return format == MTLPixelFormatBGRA10_XR ||
           format == MTLPixelFormatBGRA10_XR_sRGB ||
           format == MTLPixelFormatBGR10_XR ||
           format == MTLPixelFormatBGR10_XR_sRGB;
}

constexpr bool isExtendedXR10SRGB(MTLPixelFormat format) {
    return format == MTLPixelFormatBGRA10_XR_sRGB ||
           format == MTLPixelFormatBGR10_XR_sRGB;
}

constexpr bool isExtendedXR10Opaque(MTLPixelFormat format) {
    return format == MTLPixelFormatBGR10_XR ||
           format == MTLPixelFormatBGR10_XR_sRGB;
}

constexpr uint32_t bytesPerPixel(MTLPixelFormat format) {
    if (format == MTLPixelFormatBGRA10_XR || format == MTLPixelFormatBGRA10_XR_sRGB) return 8u;
    if (format == MTLPixelFormatBGR10_XR || format == MTLPixelFormatBGR10_XR_sRGB) return 4u;
    return 0u;
}

constexpr bool sameLayoutFamily(MTLPixelFormat a, MTLPixelFormat b) {
    if (a == b) return isExtendedXR10(a);
    const bool aBgra = (a == MTLPixelFormatBGRA10_XR || a == MTLPixelFormatBGRA10_XR_sRGB);
    const bool bBgra = (b == MTLPixelFormatBGRA10_XR || b == MTLPixelFormatBGRA10_XR_sRGB);
    if (aBgra && bBgra) return true;
    const bool aBgr = (a == MTLPixelFormatBGR10_XR || a == MTLPixelFormatBGR10_XR_sRGB);
    const bool bBgr = (b == MTLPixelFormatBGR10_XR || b == MTLPixelFormatBGR10_XR_sRGB);
    return aBgr && bBgr;
}

constexpr bool usesFP16(MTLPixelFormat format, bool compositor = currentProcess()) {
    if (compositor) {
        return format == MTLPixelFormatBGRA10_XR;
    }
    return isExtendedXR10(format);
}

constexpr bool private2D(MTLStorageMode storage, MTLTextureType type) {
    return storage == MTLStorageModePrivate && type == MTLTextureType2D;
}

// A display driver may opt in to the same private representation for an
// exact scanout layout. Never infer it from the FourCC or row pitch alone.
using PanelLayout = bool (*)(uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);

constexpr bool scanout(PanelLayout accepts, uint32_t fourCC, uint64_t planes, uint64_t plane,
                       uint64_t width, uint64_t height, uint64_t planeHeight, uint64_t offset,
                       uint64_t pitch, uint64_t allocation, uint64_t available) {
    if (!accepts || planes != 1 || plane != 0 || offset != 0 || !width || !height || !pitch ||
        planeHeight != height || pitch / 8 < width || allocation / pitch < height ||
        available < (height - 1) * pitch + width * 8) return false;
    return accepts(fourCC, 1, width, height, offset, pitch, allocation);
}

inline float extSrgbToLinear(float v) {
    const float a = fabsf(v);
    const float lin = (a <= 0.04045f) ? (a / 12.92f) : powf((a + 0.055f) / 1.055f, 2.4f);
    return (v < 0.0f) ? -lin : lin;
}

inline float linearToExtSrgb(float v) {
    const float a = fabsf(v);
    const float enc = (a <= 0.0031308f) ? (a * 12.92f) : (1.055f * powf(a, 1.0f / 2.4f) - 0.055f);
    return (v < 0.0f) ? -enc : enc;
}

inline uint16_t f32ToF16(float v) {
    uint32_t x = 0u;
    memcpy(&x, &v, sizeof(x));
    const uint32_t sign = (x >> 16u) & 0x8000u;
    const int32_t exp = (int32_t)((x >> 23u) & 0xFFu) - 127;
    const uint32_t mant = x & 0x007FFFFFu;
    if (exp == 128) {
        return (uint16_t)(sign | 0x7C00u | (mant ? (0x0200u | (mant >> 13u)) : 0u));
    }
    if (exp > 15) return (uint16_t)(sign | 0x7C00u);
    if (exp < -14) {
        if (exp < -24) return (uint16_t)sign;
        const uint32_t m = mant | 0x00800000u;
        const uint32_t shift = (uint32_t)(-14 - exp + 13);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return (uint16_t)(sign | h);
    }
    uint32_t h = ((uint32_t)(exp + 15) << 10u) | (mant >> 13u);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t)(sign | h);
}

inline float f16ToF32(uint16_t h) {
    const uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16u;
    const uint32_t exp = (h >> 10u) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | ((uint32_t)(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint32_t floatToXr10Code(float v) {
    if (std::isnan(v)) return 384u;
    const long code = lroundf(v * 510.0f + 384.0f);
    if (code <= 0) return 0u;
    if (code >= 1023) return 1023u;
    return (uint32_t)code;
}

inline float xr10CodeToFloat(uint32_t code) {
    return ((float)(code & 0x3FFu) - 384.0f) / 510.0f;
}

// Unpack one row of Metal XR10 pixels into linear RGBA16Float (4 x uint16_t per pixel).
inline void unpackRowToRgba16F(MTLPixelFormat format, const void *srcRow,
                               uint16_t *dstRgba16F, size_t width) {
    const bool srgb = isExtendedXR10SRGB(format);
    const bool opaque = isExtendedXR10Opaque(format);
    const uint8_t *src = (const uint8_t *)srcRow;
    for (size_t x = 0; x < width; ++x) {
        float r = 0.0f, g = 0.0f, b = 0.0f, a = 1.0f;
        if (opaque) {
            uint32_t w = 0u;
            memcpy(&w, src + x * 4u, 4u);
            b = xr10CodeToFloat(w & 0x3FFu);
            g = xr10CodeToFloat((w >> 10u) & 0x3FFu);
            r = xr10CodeToFloat((w >> 20u) & 0x3FFu);
        } else {
            uint16_t lanes[4] = {};
            memcpy(lanes, src + x * 8u, 8u);
            b = xr10CodeToFloat(lanes[0] >> 6u);
            g = xr10CodeToFloat(lanes[1] >> 6u);
            r = xr10CodeToFloat(lanes[2] >> 6u);
            a = xr10CodeToFloat(lanes[3] >> 6u);
        }
        if (srgb) {
            r = extSrgbToLinear(r);
            g = extSrgbToLinear(g);
            b = extSrgbToLinear(b);
        }
        dstRgba16F[x * 4u + 0u] = f32ToF16(r);
        dstRgba16F[x * 4u + 1u] = f32ToF16(g);
        dstRgba16F[x * 4u + 2u] = f32ToF16(b);
        dstRgba16F[x * 4u + 3u] = f32ToF16(a);
    }
}

// Pack one row of linear RGBA16Float pixels into Metal XR10 layout.
inline void packRowFromRgba16F(MTLPixelFormat format, const uint16_t *srcRgba16F,
                               void *dstRow, size_t width) {
    const bool srgb = isExtendedXR10SRGB(format);
    const bool opaque = isExtendedXR10Opaque(format);
    uint8_t *dst = (uint8_t *)dstRow;
    for (size_t x = 0; x < width; ++x) {
        float r = f16ToF32(srcRgba16F[x * 4u + 0u]);
        float g = f16ToF32(srcRgba16F[x * 4u + 1u]);
        float b = f16ToF32(srcRgba16F[x * 4u + 2u]);
        float a = f16ToF32(srcRgba16F[x * 4u + 3u]);
        if (srgb) {
            r = linearToExtSrgb(r);
            g = linearToExtSrgb(g);
            b = linearToExtSrgb(b);
        }
        const uint32_t rc = floatToXr10Code(r);
        const uint32_t gc = floatToXr10Code(g);
        const uint32_t bc = floatToXr10Code(b);
        if (opaque) {
            const uint32_t w = (bc & 0x3FFu) | ((gc & 0x3FFu) << 10u) | ((rc & 0x3FFu) << 20u);
            memcpy(dst + x * 4u, &w, 4u);
        } else {
            const uint32_t ac = floatToXr10Code(a);
            const uint16_t lanes[4] = {
                (uint16_t)(bc << 6u),
                (uint16_t)(gc << 6u),
                (uint16_t)(rc << 6u),
                (uint16_t)(ac << 6u),
            };
            memcpy(dst + x * 8u, lanes, 8u);
        }
    }
}

} // namespace nm_v2_xr10
