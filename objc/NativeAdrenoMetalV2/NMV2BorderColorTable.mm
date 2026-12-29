// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "NMV2BorderColorTable.h"
#include "pm4_a740/pm4_a740_cabi.h"

#include <TargetConditionals.h>
#import <objc/message.h>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace {

static constexpr uint32_t kNMV2MaxBorderColorSlots = 256u;
static constexpr uint32_t kNMV2BorderColorEntryBytes = 128u;
static constexpr uint32_t kNMV2BorderColorTableBytes = kNMV2MaxBorderColorSlots * kNMV2BorderColorEntryBytes;

struct NMV2BorderSlotKey {
    uint32_t rgba[4];
    uint32_t isInt;
};

struct NMV2DeviceBorderTable {
    id<MTLBuffer> buf = nil;
    uint32_t count = 0u;
    NMV2BorderSlotKey keys[kNMV2MaxBorderColorSlots]{};
};

std::mutex g_bcolor_mu;
std::unordered_map<uintptr_t, NMV2DeviceBorderTable> g_bcolor_tables;

static BOOL nmv2_pixel_format_is_integer(MTLPixelFormat fmt) {
    switch (fmt) {
        case MTLPixelFormatR8Uint:
        case MTLPixelFormatR8Sint:
        case MTLPixelFormatR16Uint:
        case MTLPixelFormatR16Sint:
        case MTLPixelFormatRG8Uint:
        case MTLPixelFormatRG8Sint:
        case MTLPixelFormatR32Uint:
        case MTLPixelFormatR32Sint:
        case MTLPixelFormatRG16Uint:
        case MTLPixelFormatRG16Sint:
        case MTLPixelFormatRGBA8Uint:
        case MTLPixelFormatRGBA8Sint:
        case MTLPixelFormatRGB10A2Uint:
        case MTLPixelFormatRG32Uint:
        case MTLPixelFormatRG32Sint:
        case MTLPixelFormatRGBA16Uint:
        case MTLPixelFormatRGBA16Sint:
        case MTLPixelFormatRGBA32Uint:
        case MTLPixelFormatRGBA32Sint:
        case MTLPixelFormatStencil8:
        case MTLPixelFormatX32_Stencil8:
#if TARGET_OS_OSX || TARGET_OS_MACCATALYST
        case MTLPixelFormatX24_Stencil8:
#endif
            return YES;
        default:
            return NO;
    }
}

} // namespace

extern "C" id<MTLBuffer> _Nullable nmv2_border_color_configure_sampler(
    const void * _Nullable ownerKey,
    id<MTLDevice> _Nonnull device,
    MTLSamplerDescriptor * _Nullable descriptor,
    NmA740SamplerDescParams * _Nonnull outParams) {
    if (!device || !descriptor || !outParams) return nil;

    NSUInteger bcVal = (NSUInteger)descriptor.borderColor;
    SEL spiSel = sel_registerName("borderColorSPI");
    if ([descriptor respondsToSelector:spiSel]) {
        bcVal = ((NSUInteger (*)(id, SEL))objc_msgSend)(descriptor, spiSel);
    }
    // MTLSamplerBorderColorCustom SPI == 3 (0=TransparentBlack, 1=OpaqueBlack, 2=OpaqueWhite).
    if (bcVal != 3u) return nil;

    uint32_t rgba[4] = {0u, 0u, 0u, 0u};
    SEL c0 = sel_registerName("customBorderColorValue_0");
    SEL c1 = sel_registerName("customBorderColorValue_1");
    SEL c2 = sel_registerName("customBorderColorValue_2");
    SEL c3 = sel_registerName("customBorderColorValue_3");
    if ([descriptor respondsToSelector:c0]) rgba[0] = ((uint32_t (*)(id, SEL))objc_msgSend)(descriptor, c0);
    if ([descriptor respondsToSelector:c1]) rgba[1] = ((uint32_t (*)(id, SEL))objc_msgSend)(descriptor, c1);
    if ([descriptor respondsToSelector:c2]) rgba[2] = ((uint32_t (*)(id, SEL))objc_msgSend)(descriptor, c2);
    if ([descriptor respondsToSelector:c3]) rgba[3] = ((uint32_t (*)(id, SEL))objc_msgSend)(descriptor, c3);

    uint32_t isInt = 0u;
    SEL pfSel = sel_registerName("pixelFormat");
    if ([descriptor respondsToSelector:pfSel]) {
        const MTLPixelFormat pf = (MTLPixelFormat)((NSUInteger (*)(id, SEL))objc_msgSend)(descriptor, pfSel);
        if (nmv2_pixel_format_is_integer(pf)) isInt = 1u;
    }

    std::lock_guard<std::mutex> lk(g_bcolor_mu);
    const uintptr_t key = ownerKey ? (uintptr_t)ownerKey : (uintptr_t)(__bridge const void *)device;
    NMV2DeviceBorderTable &tbl = g_bcolor_tables[key];
    if (!tbl.buf) {
        id<MTLBuffer> buf = [device newBufferWithLength:kNMV2BorderColorTableBytes
                                                options:MTLResourceStorageModeShared];
        if (!buf || !buf.contents) return nil;
        std::memset(buf.contents, 0, kNMV2BorderColorTableBytes);
        tbl.buf = buf;
        tbl.count = 0u;
    }
    const uint64_t gpuVa = [tbl.buf gpuAddress];
    if (gpuVa != 0ULL && (gpuVa & 0x7FULL) == 0ULL) {
        nm_pm4_set_border_color_base(gpuVa);
    }

    // Deduplicate identical border colors to keep slot usage minimal across long-lived apps.
    uint32_t slot = UINT32_MAX;
    for (uint32_t i = 0u; i < tbl.count; ++i) {
        if (tbl.keys[i].isInt == isInt && std::memcmp(tbl.keys[i].rgba, rgba, 16u) == 0) {
            slot = i;
            break;
        }
    }
    if (slot == UINT32_MAX) {
        if (tbl.count >= kNMV2MaxBorderColorSlots) {
            return nil;
        }
        slot = tbl.count++;
        std::memcpy(tbl.keys[slot].rgba, rgba, 16u);
        tbl.keys[slot].isInt = isInt;
        uint8_t *dst = static_cast<uint8_t *>(tbl.buf.contents) + (size_t)slot * kNMV2BorderColorEntryBytes;
        nm_a830_pack_border_color_entry(rgba, isInt, dst);
    }

    outParams->border_color = NM_A740_BORDER_CUSTOM;
    outParams->border_color_slot = slot;
    return tbl.buf;
}

extern "C" id<MTLBuffer> _Nullable nmv2_border_color_get_buffer(const void * _Nullable ownerKey) {
    if (!ownerKey) return nil;
    std::lock_guard<std::mutex> lk(g_bcolor_mu);
    auto it = g_bcolor_tables.find((uintptr_t)ownerKey);
    return (it != g_bcolor_tables.end()) ? it->second.buf : nil;
}

extern "C" void nmv2_border_color_release_owner(const void * _Nullable ownerKey) {
    if (!ownerKey) return;
    std::lock_guard<std::mutex> lk(g_bcolor_mu);
    g_bcolor_tables.erase((uintptr_t)ownerKey);
    if (g_bcolor_tables.empty()) {
        nm_pm4_set_border_color_base(0ULL);
    }
}
