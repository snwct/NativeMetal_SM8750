// SPDX-License-Identifier: BSD-2-Clause-Patent
// Internal shared Gen8 (Adreno 830 / 0x44050001) IB writer & A2D helpers used by
// emitter_a830.cpp and sysmem_3d_a830.cpp. Strictly CP_PROTECT-clean against the
// 48-entry Sm8750Gpu A830HwInitProtectRegs table; zero shared mutable state with A740/A750.
#pragma once

#include "pm4_a740/emitter_a830.hpp"
#include "pm4_a740/fail_site.hpp"
#include "pm4_a740/mesa_a740_regs.hpp"
#include "pm4_a740/ubwc_a740.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace nm::pm4::a830 {

// Exact 12 MiB A830 Sysmem GMEM cache partition from Mesa 6faf5977
// fd6_gmem_cache.h (__calc_gmem_cache_offsets) + freedreno_devices.py (a8xx_gen1 + a8xx_vpc_cache_lg,
// num_ccu = 6, gmem_size = 12 MiB = 0xC00000):
//   0x870000..0x9F0000 : Depth CCU  (6 * 256 KiB = 1536 KiB)
//   0x9F0000..0xAB0000 : Color CCU  (6 * 128 KiB =  768 KiB)
//   0xAB0000..0xB10000 : VPC Pos    (6 *  64 KiB =  384 KiB)
//   0xB10000..0xBD0000 : VPC Attr   (6 * 128 KiB =  768 KiB)
//   0xBD0000..0xC00000 : VPC BV Pos (6 *  32 KiB =  192 KiB)
inline constexpr uint32_t kSysmemVpcAttrBufSize = 0x00020000u;   // 128 KiB
inline constexpr uint32_t kSysmemVpcAttrBufOffset = 0x00B10000u;
inline constexpr uint32_t kSysmemVpcPosBufSize = 0x00010000u;    // 64 KiB
inline constexpr uint32_t kSysmemVpcPosBufOffset = 0x00AB0000u;
inline constexpr uint32_t kSysmemVpcBvPosBufSize = 0x00008000u;  // 32 KiB
inline constexpr uint32_t kSysmemVpcBvPosBufOffset = 0x00BD0000u;

inline constexpr uint32_t kA830PreambleDwords = 200u;
inline constexpr uint32_t kA830PostBarrierReserveDwords = 28u;
inline constexpr uint32_t kA8303dStaticInitDwords = 140u;

inline uint32_t pack_a830_set_marker(enum a6xx_marker mode, bool uses_gmem = false) {
    return A8XX_CP_SET_MARKER_0_MODE(mode) |
           (uses_gmem ? A8XX_CP_SET_MARKER_0_USES_GMEM : 0u);
}

inline enum a6xx_format map_a830_pixel_format(uint16_t fmt, enum a3xx_color_swap &swap_out,
                                              enum adreno_2d_ifmt &ifmt_out, bool &srgb_out) {
    swap_out = WZYX;
    ifmt_out = R2D_UNORM8;
    srgb_out = false;
    switch (fmt) {
        case NM_FMT_A8_UNORM:               return FMT6_A8_UNORM;
        case NM_FMT_R8_UNORM:               return FMT6_8_UNORM;
        case NM_FMT_R8_UNORM_SRGB:          ifmt_out = R2D_UNORM8_SRGB; srgb_out = true; return FMT6_8_UNORM;
        case NM_FMT_R8_SNORM:               return FMT6_8_SNORM;
        case NM_FMT_R8_UINT:
        case NM_FMT_STENCIL8:               ifmt_out = R2D_INT8; return FMT6_8_UINT;
        case NM_FMT_R8_SINT:                ifmt_out = R2D_INT8; return FMT6_8_SINT;
        case NM_FMT_R16_UNORM:
        case NM_FMT_DEPTH16_UNORM:          ifmt_out = R2D_FLOAT32; return FMT6_16_UNORM;
        case NM_FMT_R16_SNORM:              ifmt_out = R2D_FLOAT32; return FMT6_16_SNORM;
        case NM_FMT_R16_UINT:               ifmt_out = R2D_INT16; return FMT6_16_UINT;
        case NM_FMT_R16_SINT:               ifmt_out = R2D_INT16; return FMT6_16_SINT;
        case NM_FMT_R16_FLOAT:              ifmt_out = R2D_FLOAT16; return FMT6_16_FLOAT;
        case NM_FMT_RG8_UNORM:              return FMT6_8_8_UNORM;
        case NM_FMT_RG8_UNORM_SRGB:         ifmt_out = R2D_UNORM8_SRGB; srgb_out = true; return FMT6_8_8_UNORM;
        case NM_FMT_RG8_SNORM:              return FMT6_8_8_SNORM;
        case NM_FMT_RG8_UINT:               ifmt_out = R2D_INT8; return FMT6_8_8_UINT;
        case NM_FMT_RG8_SINT:               ifmt_out = R2D_INT8; return FMT6_8_8_SINT;
        case NM_FMT_B5G6R5_UNORM:           swap_out = WXYZ; return FMT6_5_6_5_UNORM;
        case NM_FMT_A1BGR5_UNORM:           swap_out = XYZW; return FMT6_5_5_5_1_UNORM;
        case NM_FMT_ABGR4_UNORM:            swap_out = XYZW; return FMT6_4_4_4_4_UNORM;
        case NM_FMT_BGR5A1_UNORM:           swap_out = WXYZ; return FMT6_5_5_5_1_UNORM;
        case NM_FMT_R32_UINT:               ifmt_out = R2D_INT32; return FMT6_32_UINT;
        case NM_FMT_R32_SINT:               ifmt_out = R2D_INT32; return FMT6_32_SINT;
        case NM_FMT_R32_FLOAT:
        case NM_FMT_DEPTH32_FLOAT:          ifmt_out = R2D_FLOAT32; return FMT6_32_FLOAT;
        case NM_FMT_RG16_UNORM:             ifmt_out = R2D_FLOAT32; return FMT6_16_16_UNORM;
        case NM_FMT_RG16_SNORM:             ifmt_out = R2D_FLOAT32; return FMT6_16_16_SNORM;
        case NM_FMT_RG16_UINT:              ifmt_out = R2D_INT16; return FMT6_16_16_UINT;
        case NM_FMT_RG16_SINT:              ifmt_out = R2D_INT16; return FMT6_16_16_SINT;
        case NM_FMT_RG16_FLOAT:             ifmt_out = R2D_FLOAT16; return FMT6_16_16_FLOAT;
        case NM_FMT_RGBA8_UNORM:            return FMT6_8_8_8_8_UNORM;
        case NM_FMT_RGBA8_UNORM_SRGB:       ifmt_out = R2D_UNORM8_SRGB; srgb_out = true; return FMT6_8_8_8_8_UNORM;
        case NM_FMT_RGBA8_SNORM:            return FMT6_8_8_8_8_SNORM;
        case NM_FMT_RGBA8_UINT:             ifmt_out = R2D_INT8; return FMT6_8_8_8_8_UINT;
        case NM_FMT_RGBA8_SINT:             ifmt_out = R2D_INT8; return FMT6_8_8_8_8_SINT;
        case NM_FMT_BGRA8_UNORM:            swap_out = WXYZ; return FMT6_8_8_8_8_UNORM;
        case NM_FMT_BGRA8_UNORM_SRGB:       swap_out = WXYZ; ifmt_out = R2D_UNORM8_SRGB; srgb_out = true; return FMT6_8_8_8_8_UNORM;
        case NM_FMT_RGB10A2_UNORM:          ifmt_out = R2D_FLOAT16; return FMT6_10_10_10_2_UNORM_DEST;
        case NM_FMT_RGB10A2_UINT:           ifmt_out = R2D_INT16; return FMT6_10_10_10_2_UINT;
        case NM_FMT_BGR10A2_UNORM:          swap_out = WXYZ; ifmt_out = R2D_FLOAT16; return FMT6_10_10_10_2_UNORM_DEST;
        case NM_FMT_RG11B10_FLOAT:          ifmt_out = R2D_FLOAT16; return FMT6_11_11_10_FLOAT;
        case NM_FMT_RGB9E5_FLOAT:           ifmt_out = R2D_FLOAT32; return FMT6_9_9_9_E5_FLOAT;
        case NM_FMT_RG32_UINT:              ifmt_out = R2D_INT32; return FMT6_32_32_UINT;
        case NM_FMT_RG32_SINT:              ifmt_out = R2D_INT32; return FMT6_32_32_SINT;
        case NM_FMT_RG32_FLOAT:             ifmt_out = R2D_FLOAT32; return FMT6_32_32_FLOAT;
        case NM_FMT_RGBA16_UNORM:           ifmt_out = R2D_FLOAT32; return FMT6_16_16_16_16_UNORM;
        case NM_FMT_RGBA16_SNORM:           ifmt_out = R2D_FLOAT32; return FMT6_16_16_16_16_SNORM;
        case NM_FMT_RGBA16_UINT:            ifmt_out = R2D_INT16; return FMT6_16_16_16_16_UINT;
        case NM_FMT_RGBA16_SINT:            ifmt_out = R2D_INT16; return FMT6_16_16_16_16_SINT;
        case NM_FMT_RGBA16_FLOAT:           ifmt_out = R2D_FLOAT16; return FMT6_16_16_16_16_FLOAT;
        case NM_FMT_RGBA32_UINT:            ifmt_out = R2D_INT32; return FMT6_32_32_32_32_UINT;
        case NM_FMT_RGBA32_SINT:            ifmt_out = R2D_INT32; return FMT6_32_32_32_32_SINT;
        case NM_FMT_RGBA32_FLOAT:           ifmt_out = R2D_FLOAT32; return FMT6_32_32_32_32_FLOAT;
        default:                            return FMT6_NONE;
    }
}

inline uint32_t a830_pixel_format_bpp(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_A8_UNORM:
        case NM_FMT_R8_UNORM:
        case NM_FMT_R8_UNORM_SRGB:
        case NM_FMT_R8_SNORM:
        case NM_FMT_R8_UINT:
        case NM_FMT_R8_SINT:
        case NM_FMT_STENCIL8:               return 1u;
        case NM_FMT_R16_UNORM:
        case NM_FMT_R16_SNORM:
        case NM_FMT_R16_UINT:
        case NM_FMT_R16_SINT:
        case NM_FMT_R16_FLOAT:
        case NM_FMT_RG8_UNORM:
        case NM_FMT_RG8_UNORM_SRGB:
        case NM_FMT_RG8_SNORM:
        case NM_FMT_RG8_UINT:
        case NM_FMT_RG8_SINT:
        case NM_FMT_B5G6R5_UNORM:
        case NM_FMT_A1BGR5_UNORM:
        case NM_FMT_ABGR4_UNORM:
        case NM_FMT_BGR5A1_UNORM:
        case NM_FMT_DEPTH16_UNORM:          return 2u;
        case NM_FMT_R32_UINT:
        case NM_FMT_R32_SINT:
        case NM_FMT_R32_FLOAT:
        case NM_FMT_RG16_UNORM:
        case NM_FMT_RG16_SNORM:
        case NM_FMT_RG16_UINT:
        case NM_FMT_RG16_SINT:
        case NM_FMT_RG16_FLOAT:
        case NM_FMT_RGBA8_UNORM:
        case NM_FMT_RGBA8_UNORM_SRGB:
        case NM_FMT_RGBA8_SNORM:
        case NM_FMT_RGBA8_UINT:
        case NM_FMT_RGBA8_SINT:
        case NM_FMT_BGRA8_UNORM:
        case NM_FMT_BGRA8_UNORM_SRGB:
        case NM_FMT_RGB10A2_UNORM:
        case NM_FMT_RGB10A2_UINT:
        case NM_FMT_BGR10A2_UNORM:
        case NM_FMT_RG11B10_FLOAT:
        case NM_FMT_RGB9E5_FLOAT:
        case NM_FMT_DEPTH32_FLOAT:          return 4u;
        case NM_FMT_RG32_UINT:
        case NM_FMT_RG32_SINT:
        case NM_FMT_RG32_FLOAT:
        case NM_FMT_RGBA16_UNORM:
        case NM_FMT_RGBA16_SNORM:
        case NM_FMT_RGBA16_UINT:
        case NM_FMT_RGBA16_SINT:
        case NM_FMT_RGBA16_FLOAT:           return 8u;
        case NM_FMT_RGBA32_UINT:
        case NM_FMT_RGBA32_SINT:
        case NM_FMT_RGBA32_FLOAT:           return 16u;
        default:                            return 0u;
    }
}

inline bool a830_is_pure_uint(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_R8_UINT:
        case NM_FMT_R16_UINT:
        case NM_FMT_RG8_UINT:
        case NM_FMT_R32_UINT:
        case NM_FMT_RG16_UINT:
        case NM_FMT_RGBA8_UINT:
        case NM_FMT_RGB10A2_UINT:
        case NM_FMT_RG32_UINT:
        case NM_FMT_RGBA16_UINT:
        case NM_FMT_RGBA32_UINT:
            return true;
        default:
            return false;
    }
}

inline bool a830_is_pure_sint(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_R8_SINT:
        case NM_FMT_R16_SINT:
        case NM_FMT_RG8_SINT:
        case NM_FMT_R32_SINT:
        case NM_FMT_RG16_SINT:
        case NM_FMT_RGBA8_SINT:
        case NM_FMT_RG32_SINT:
        case NM_FMT_RGBA16_SINT:
        case NM_FMT_RGBA32_SINT:
            return true;
        default:
            return false;
    }
}

inline bool a830_is_pure_int(uint16_t fmt) {
    return a830_is_pure_uint(fmt) || a830_is_pure_sint(fmt);
}

inline enum a6xx_depth_format a830_map_depth_fmt(uint16_t fmt) {
    switch (fmt) {
        case NM_FMT_DEPTH16_UNORM:          return DEPTH6_16;
        case NM_FMT_DEPTH32_FLOAT:
        case NM_FMT_DEPTH32_FLOAT_STENCIL8: return DEPTH6_32;
        default:                            return DEPTH6_NONE;
    }
}

inline enum a3xx_msaa_samples a830_map_samples(uint32_t sample_count, bool &msaa_disable) {
    switch (sample_count) {
        case 2u: msaa_disable = false; return MSAA_TWO;
        case 4u: msaa_disable = false; return MSAA_FOUR;
        default: msaa_disable = true; return MSAA_ONE;
    }
}

inline enum adreno_compare_func a830_map_compare_func(uint32_t f) {
    switch (f) {
        case NM_COMPARE_NEVER:         return FUNC_NEVER;
        case NM_COMPARE_LESS:          return FUNC_LESS;
        case NM_COMPARE_EQUAL:         return FUNC_EQUAL;
        case NM_COMPARE_LESS_EQUAL:    return FUNC_LEQUAL;
        case NM_COMPARE_GREATER:       return FUNC_GREATER;
        case NM_COMPARE_NOT_EQUAL:     return FUNC_NOTEQUAL;
        case NM_COMPARE_GREATER_EQUAL: return FUNC_GEQUAL;
        default:                       return FUNC_ALWAYS;
    }
}

inline enum adreno_stencil_op a830_map_stencil_op(uint32_t op) {
    switch (op & 0x7u) {
        case 1u: return STENCIL_ZERO;
        case 2u: return STENCIL_REPLACE;
        case 3u: return STENCIL_INCR_CLAMP;
        case 4u: return STENCIL_DECR_CLAMP;
        case 5u: return STENCIL_INVERT;
        case 6u: return STENCIL_INCR_WRAP;
        case 7u: return STENCIL_DECR_WRAP;
        default: return STENCIL_KEEP;
    }
}

inline void a830_extract_stencil_actions(const NmRenderPassAttachmentDesc &ds,
                                         uint32_t &s_load, uint32_t &s_store) {
    if ((ds.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS) != 0u) {
        s_load = (ds.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) & NM_ATT_FLAG_STENCIL_LOAD_MASK;
        s_store = (ds.flags >> NM_ATT_FLAG_STENCIL_STORE_SHIFT) & NM_ATT_FLAG_STENCIL_STORE_MASK;
    } else {
        s_load = ds.load_action;
        s_store = ds.store_action;
    }
}

inline enum adreno_2d_output_ifmt_type map_a830_a2d_output_ifmt(uint16_t fmt) {
    if (fmt == NM_FMT_STENCIL8 || a830_is_pure_uint(fmt)) {
        return OUTPUT_IFMT_2D_UINT;
    }
    if (a830_is_pure_sint(fmt)) {
        return OUTPUT_IFMT_2D_SINT;
    }
    return OUTPUT_IFMT_2D_FLOAT;
}

inline bool map_a830_a2d_half_precision(uint16_t fmt) {
    return fmt == NM_FMT_R16_FLOAT || fmt == NM_FMT_RG16_FLOAT ||
           fmt == NM_FMT_RGBA16_FLOAT || fmt == NM_FMT_RG11B10_FLOAT;
}

inline enum a6xx_format map_a830_a2d_raw_copy_fmt(enum a6xx_format hw_fmt) {
    switch (hw_fmt) {
        case FMT6_8_SNORM:       return FMT6_8_UNORM;
        case FMT6_8_8_SNORM:     return FMT6_8_8_UNORM;
        case FMT6_8_8_8_8_SNORM: return FMT6_8_8_8_8_UNORM;
        default:                 return hw_fmt;
    }
}

inline enum a6xx_format map_a830_a2d_src_fmt(uint16_t nm_fmt, enum a6xx_tile_mode tile,
                                             enum a6xx_format hw_fmt, enum a3xx_color_swap &swap) {
    if (nm_fmt == NM_FMT_A1BGR5_UNORM && tile == TILE6_LINEAR && hw_fmt == FMT6_5_5_5_1_UNORM) {
        swap = WXYZ;
        return FMT6_1_5_5_5_UNORM;
    }
    return (hw_fmt == FMT6_10_10_10_2_UNORM_DEST) ? FMT6_10_10_10_2_UNORM : hw_fmt;
}

inline enum a6xx_format map_a830_a2d_sp_fmt(enum a6xx_format hw_fmt) {
    return (hw_fmt == FMT6_10_10_10_2_UNORM_DEST) ? FMT6_16_16_16_16_FLOAT : hw_fmt;
}

inline bool a830_fast_sync_enabled() {
    static const bool sEnabled = []() {
        const char *d = std::getenv("NATIVE_METAL_DISABLE_FAST_SYNC");
        if (d && d[0] != '\0' && d[0] != '0') return false;
        const char *e = std::getenv("NATIVE_METAL_A8XX_FAST_SYNC");
        if (e && e[0] == '0' && e[1] == '\0') return false;
        return true;
    }();
    return sEnabled;
}

class Gen8IbWriter {
public:
    explicit Gen8IbWriter(const IbLimits &limits)
        : limits_(limits), batch_(owned_batch_) {
        init_limits();
    }

    Gen8IbWriter(const IbLimits &limits, SegmentedBatch &target_batch)
        : limits_(limits), batch_(target_batch) {
        init_limits();
        batch_.words.clear();
        batch_.segments.clear();
        batch_.bo_refs.clear();
        batch_.relocs.clear();
        batch_.fences.clear();
        batch_.ib2_words.clear();
        batch_.ib2_patches.clear();
    }

    [[nodiscard]] const uint32_t *words_data() const { return batch_.words.data(); }

    [[nodiscard]] uint32_t segment_count() const {
        return static_cast<uint32_t>(batch_.segments.size());
    }
    [[nodiscard]] uint32_t word_count() const {
        return static_cast<uint32_t>(batch_.words.size());
    }
    [[nodiscard]] const IbLimits &limits() const { return limits_; }
    void patch_word(uint32_t word_index, uint32_t value) {
        if (word_index < batch_.words.size()) {
            batch_.words[word_index] = value;
        }
    }
    [[nodiscard]] bool in_pass() const { return active_pass_id_ != 0u; }
    [[nodiscard]] bool in_unsplittable_pass() const {
        return active_pass_id_ != 0u && pass_unsplittable_;
    }
    [[nodiscard]] const PersistentComputeState &compute_state() const {
        return compute_state_;
    }
    void set_compute_state(const PersistentComputeState &cs) {
        uint64_t saved_va[8]{};
        NmResourceToken saved_tok[8]{};
        std::memcpy(saved_va, compute_state_.bindless_va, sizeof(saved_va));
        std::memcpy(saved_tok, compute_state_.bindless_tokens, sizeof(saved_tok));
        compute_state_ = cs;
        for (uint32_t s = 0u; s < 8u; ++s) {
            if (compute_state_.bindless_va[s] == 0ULL && saved_va[s] != 0ULL) {
                compute_state_.bindless_va[s] = saved_va[s];
                compute_state_.bindless_tokens[s] = saved_tok[s];
            }
        }
    }
    void set_compute_bindless(uint32_t slot, uint64_t va, const NmResourceToken &tok) {
        if (slot < 8u) {
            compute_state_.bindless_va[slot] = va;
            compute_state_.bindless_tokens[slot] = tok;
        }
    }

    void mark_external_ib2_executed() {
        compute_state_.valid = false;
        for (uint32_t s = 0u; s < 8u; ++s) {
            compute_state_.bindless_va[s] = 0ULL;
            compute_state_.bindless_tokens[s] = NmResourceToken{};
        }
        dirty_ccu_ = true;
        dirty_ccu_depth_ = true;
        dirty_uche_ = true;
        stale_ccu_color_read_ = true;
        stale_ccu_depth_read_ = true;
        stale_uche_read_ = true;
    }

    NmEmitStatus begin_pass(uint32_t pass_id, bool unsplittable) {
        if (pass_id == 0u || active_pass_id_ != 0u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        active_pass_id_ = pass_id;
        pass_unsplittable_ = unsplittable;
        pass_has_depth_ = true;
        pass_has_uav_write_ = true;
        return NM_EMIT_OK;
    }

    NmEmitStatus end_pass(uint32_t pass_id) {
        if (active_pass_id_ == 0u || active_pass_id_ != pass_id) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        active_pass_id_ = 0u;
        pass_unsplittable_ = false;
        pass_has_depth_ = false;
        pass_has_uav_write_ = false;
        return NM_EMIT_OK;
    }

    void set_pass_dirty_profile(bool has_depth, bool has_uav_write) {
        pass_has_depth_ = has_depth;
        pass_has_uav_write_ = has_uav_write;
    }

    [[nodiscard]] bool sysmem_fast_chain() const { return sysmem_fast_chain_; }
    [[nodiscard]] uint32_t sysmem_fast_gras_sc() const { return sysmem_fast_gras_sc_; }
    void set_sysmem_fast_chain(bool enabled, uint32_t gras_sc) {
        sysmem_fast_chain_ = enabled;
        sysmem_fast_gras_sc_ = gras_sc;
    }
    void set_sysmem_fast_gras_sc(uint32_t gras_sc) { sysmem_fast_gras_sc_ = gras_sc; }
    void invalidate_sysmem_fast_chain() { sysmem_fast_chain_ = false; }

    [[nodiscard]] uint8_t sysmem_mrt_dirty_mask() const { return sysmem_mrt_dirty_mask_; }
    void set_sysmem_mrt_dirty_mask(uint8_t mask) { sysmem_mrt_dirty_mask_ = mask; }
    void reset_sysmem_mrt_dirty_mask() { sysmem_mrt_dirty_mask_ = 0xFFu; }

    [[nodiscard]] bool dirty_ccu() const { return dirty_ccu_; }
    [[nodiscard]] bool dirty_ccu_depth() const { return dirty_ccu_depth_; }
    [[nodiscard]] bool dirty_blit() const { return dirty_blit_; }
    [[nodiscard]] bool dirty_uche() const { return dirty_uche_; }
    [[nodiscard]] bool has_prior_work() const { return has_prior_work_; }

    NmEmitStatus emit_a830_pre_generic_clear_sync(bool color_cleared, bool ds_cleared) {
        const bool need_clean_c = color_cleared && (dirty_ccu_ || dirty_blit_);
        const bool need_clean_d = ds_cleared && dirty_ccu_depth_;
        const bool need_inv_c = color_cleared && (need_clean_c || stale_ccu_color_read_);
        const bool need_inv_d = ds_cleared && (need_clean_d || stale_ccu_depth_read_);
        if (!need_clean_c && !need_clean_d && !need_inv_c && !need_inv_d && !dirty_uche_ && !dirty_cp_mem_) {
            return NM_EMIT_OK;
        }
        return emit_barrier(dirty_uche_, need_inv_c || need_inv_d, need_clean_c || need_inv_c,
                            need_clean_d || need_inv_d);
    }

    NmEmitStatus emit_a830_post_generic_clear_sync() {
        NmEmitStatus st = emit_event(CCU_RESOLVE_CLEAN);
        if (st != NM_EMIT_OK) return st;
        st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0u);
        if (st != NM_EMIT_OK) return st;
        dirty_blit_ = false;
        stale_uche_read_ = true;
        return emit_wfi();
    }
    [[nodiscard]] bool any_dirty() const {
        return dirty_ccu_ || dirty_ccu_depth_ || dirty_blit_ || dirty_uche_ || dirty_cp_mem_;
    }

    // Legal pass-boundary pre-split: if an open segment already contains earlier commands and
    // cannot hold the upcoming render pass, split cleanly BEFORE begin_pass().
    NmEmitStatus prepare_segment_for_pass(uint32_t est_dwords, uint32_t new_bo_refs,
                                          uint32_t new_relocs, uint32_t seg_kind_flag) {
        if (active_pass_id_ != 0u) {
            return NM_EMIT_ERR_UNSPLITTABLE_PASS;
        }
        if (!segment_open_) {
            return ensure_budget(est_dwords, new_bo_refs, new_relocs, seg_kind_flag);
        }
        const uint32_t post_ovh = limits_.emit_ib1_preamble ? kA830PostBarrierReserveDwords : 0u;
        const auto &seg = batch_.segments.back();
        const uint32_t init_ovh = static_3d_init_done_ ? 0u : kA8303dStaticInitDwords;
        if (static_cast<uint64_t>(seg.word_count) + est_dwords + init_ovh + post_ovh <=
                limits_.max_dwords_per_ib &&
            static_cast<uint64_t>(seg.bo_ref_count) + new_bo_refs <= limits_.max_bo_refs_per_ib &&
            static_cast<uint64_t>(seg.reloc_count) + new_relocs <= limits_.max_relocs_per_ib) {
            batch_.segments.back().flags |= seg_kind_flag;
            return NM_EMIT_OK;
        }
        if (batch_.segments.size() >= limits_.max_segments) {
            return NM_EMIT_ERR_SEGMENT_LIMIT_EXCEEDED;
        }
        NmEmitStatus st = close_current_segment(true, false);
        if (st != NM_EMIT_OK) return st;
        st = open_segment(true);
        if (st != NM_EMIT_OK) return st;
        auto &next_seg = batch_.segments.back();
        if (static_cast<uint64_t>(next_seg.word_count) + est_dwords + kA8303dStaticInitDwords +
                    post_ovh >
                limits_.max_dwords_per_ib ||
            new_bo_refs > limits_.max_bo_refs_per_ib ||
            new_relocs > limits_.max_relocs_per_ib) {
            return NM_EMIT_ERR_UNSPLITTABLE_PASS;
        }
        next_seg.flags |= seg_kind_flag;
        return NM_EMIT_OK;
    }

    NmEmitStatus ensure_budget(uint32_t worst_case_dwords, uint32_t new_bo_refs,
                               uint32_t new_relocs, uint32_t seg_kind_flag) {
        const uint32_t pre_ovh = limits_.emit_ib1_preamble ? kA830PreambleDwords : 0u;
        const uint32_t post_ovh = limits_.emit_ib1_preamble ? kA830PostBarrierReserveDwords : 0u;

        if (!segment_open_) {
            if (static_cast<uint64_t>(pre_ovh) + worst_case_dwords + post_ovh >
                    limits_.max_dwords_per_ib ||
                new_bo_refs > limits_.max_bo_refs_per_ib ||
                new_relocs > limits_.max_relocs_per_ib) {
                return active_pass_id_ != 0u ? NM_EMIT_ERR_UNSPLITTABLE_PASS
                                             : NM_EMIT_ERR_OUT_OF_CAPACITY;
            }
            NmEmitStatus st = open_segment(false);
            if (st != NM_EMIT_OK) return st;
            batch_.segments.back().flags |= seg_kind_flag;
            return NM_EMIT_OK;
        }

        auto &seg = batch_.segments.back();
        if (static_cast<uint64_t>(seg.word_count) + worst_case_dwords + post_ovh <=
                limits_.max_dwords_per_ib &&
            static_cast<uint64_t>(seg.bo_ref_count) + new_bo_refs <= limits_.max_bo_refs_per_ib &&
            static_cast<uint64_t>(seg.reloc_count) + new_relocs <= limits_.max_relocs_per_ib) {
            seg.flags |= seg_kind_flag;
            return NM_EMIT_OK;
        }

        // Contract 3: never split mid-render-pass.
        if (active_pass_id_ != 0u) {
            return NM_EMIT_ERR_UNSPLITTABLE_PASS;
        }

        // Legal segment split at command boundary.
        if (batch_.segments.size() >= limits_.max_segments) {
            return NM_EMIT_ERR_SEGMENT_LIMIT_EXCEEDED;
        }
        NmEmitStatus st = close_current_segment(true, false);
        if (st != NM_EMIT_OK) return st;

        st = open_segment(true);
        if (st != NM_EMIT_OK) return st;

        auto &next_seg = batch_.segments.back();
        if (static_cast<uint64_t>(next_seg.word_count) + worst_case_dwords + post_ovh >
                limits_.max_dwords_per_ib ||
            static_cast<uint64_t>(next_seg.bo_ref_count) + new_bo_refs >
                limits_.max_bo_refs_per_ib ||
            static_cast<uint64_t>(next_seg.reloc_count) + new_relocs >
                limits_.max_relocs_per_ib) {
            return NM_EMIT_ERR_OUT_OF_CAPACITY;
        }
        next_seg.flags |= seg_kind_flag;
        return NM_EMIT_OK;
    }

    NmEmitStatus add_bo_ref(const NmResourceToken &tok) {
        if (!segment_open_ || batch_.segments.empty() || tok.id == 0ULL) {
            return NM_EMIT_OK;
        }
        auto &seg = batch_.segments.back();
        const NmResourceToken *base = batch_.bo_refs.data() + seg.bo_ref_start;
        if (bo_index_.find(base, seg.bo_ref_count, tok) != UINT32_MAX) {
            return NM_EMIT_OK;
        }
        if (seg.bo_ref_count >= limits_.max_bo_refs_per_ib) {
            return active_pass_id_ != 0u ? NM_EMIT_ERR_UNSPLITTABLE_PASS
                                         : NM_EMIT_ERR_OUT_OF_CAPACITY;
        }
        batch_.bo_refs.push_back(tok);
        seg.bo_ref_count += 1u;
        bo_index_.note_appended(batch_.bo_refs.data() + seg.bo_ref_start, seg.bo_ref_count);
        return NM_EMIT_OK;
    }

    NmEmitStatus add_reloc(const NmRelocEntry &reloc) {
        if (!segment_open_ || batch_.segments.empty() || limits_.skip_reloc_tables) {
            return NM_EMIT_OK;
        }
        auto &seg = batch_.segments.back();
        if (seg.reloc_count >= limits_.max_relocs_per_ib) {
            return active_pass_id_ != 0u ? NM_EMIT_ERR_UNSPLITTABLE_PASS
                                         : NM_EMIT_ERR_OUT_OF_CAPACITY;
        }
        batch_.relocs.push_back(reloc);
        seg.reloc_count += 1u;
        return NM_EMIT_OK;
    }

    void add_fence(const NmFenceDependency &fence) {
        if (!limits_.skip_reloc_tables) {
            batch_.fences.push_back(fence);
        }
    }

    NmEmitStatus emit_pkt4(uint32_t reg, const uint32_t *values, uint32_t count) {
        if (reg == 0u || reg > 0xFFFFu || count == 0u || count >= 0x7Fu || !values) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        for (uint32_t i = 0u; i < count; ++i) {
            if (is_reg_write_protected(reg + i)) {
                return NM_EMIT_FAIL(NM_EMIT_ERR_INVALID_ARGUMENT);
            }
        }
        NmEmitStatus st = claim_words(1u + count);
        if (st != NM_EMIT_OK) return st;
        batch_.words.push_back(pm4_pkt4_hdr(static_cast<uint16_t>(reg), static_cast<uint16_t>(count)));
        batch_.words.insert(batch_.words.end(), values, values + count);
        return NM_EMIT_OK;
    }

    NmEmitStatus emit_reg32(struct fd_reg_pair reg) {
        const uint32_t v = static_cast<uint32_t>(reg.value & 0xFFFFFFFFu);
        return emit_pkt4(reg.reg, &v, 1u);
    }

    NmEmitStatus emit_reg64(struct fd_reg_pair reg_lo, uint64_t value) {
        const uint64_t combined = value | reg_lo.value;
        const uint32_t v[2] = {
            static_cast<uint32_t>(combined & 0xFFFFFFFFu),
            static_cast<uint32_t>((combined >> 32u) & 0xFFFFFFFFu),
        };
        return emit_pkt4(reg_lo.reg, v, 2u);
    }

    NmEmitStatus emit_pkt7_load_state6_direct(enum adreno_pm4_type3_packets opcode,
                                              uint32_t ls0_word,
                                              const uint8_t *data,
                                              uint32_t byte_len,
                                              uint32_t dwords) {
        const uint32_t pkt_words = 3u + dwords;
        if (pkt_words > 0x3FFFu || (byte_len > 0u && !data)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        NmEmitStatus st = claim_words(1u + pkt_words);
        if (st != NM_EMIT_OK) return st;
        const size_t base = batch_.words.size();
        batch_.words.resize(base + 1u + pkt_words);
        uint32_t *dst = batch_.words.data() + base;
        dst[0] = pm4_pkt7_hdr(static_cast<uint8_t>(opcode), static_cast<uint16_t>(pkt_words));
        dst[1] = ls0_word;
        dst[2] = 0u;
        dst[3] = 0u;
        if (byte_len > 0u) {
            std::memcpy(dst + 4u, data, byte_len);
        }
        const uint32_t total_bytes = dwords * 4u;
        if (total_bytes > byte_len) {
            std::memset(reinterpret_cast<uint8_t *>(dst + 4u) + byte_len, 0, total_bytes - byte_len);
        }
        return NM_EMIT_OK;
    }

    // Fast path for pre-validated register-write words replayed from the per-pass SDS dynamic cache.
    NmEmitStatus emit_reg_words(const uint32_t *words, uint32_t count) {
        if (count == 0u) return NM_EMIT_OK;
        if (!words) return NM_EMIT_ERR_INVALID_ARGUMENT;
        NmEmitStatus st = claim_words(count);
        if (st != NM_EMIT_OK) return st;
        batch_.words.insert(batch_.words.end(), words, words + count);
        return NM_EMIT_OK;
    }

    NmEmitStatus emit_pkt7(enum adreno_pm4_type3_packets opcode, const uint32_t *payload,
                           uint32_t count) {
        if (count > 0x3FFFu || (count > 0u && !payload)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        NmEmitStatus st = claim_words(1u + count);
        if (st != NM_EMIT_OK) return st;
        batch_.words.push_back(
            pm4_pkt7_hdr(static_cast<uint8_t>(opcode), static_cast<uint16_t>(count)));
        if (count > 0u) {
            batch_.words.insert(batch_.words.end(), payload, payload + count);
        }
        switch (opcode) {
            case CP_EXEC_CS:
            case CP_EXEC_CS_INDIRECT:
                dirty_uche_ = true;
                stale_uche_read_ = true;
                has_prior_work_ = true;
                sysmem_fast_chain_ = false;
                break;
            case CP_BLIT:
                dirty_ccu_ = true;
                dirty_blit_ = true;
                stale_ccu_color_read_ = true;
                stale_uche_read_ = true;
                has_prior_work_ = true;
                sysmem_fast_chain_ = false;
                break;
            case CP_DRAW_INDX_OFFSET:
            case CP_DRAW_INDIRECT_MULTI:
                dirty_ccu_ = true;
                stale_ccu_color_read_ = true;
                stale_uche_read_ = true;
                if (!in_pass() || pass_has_depth_) {
                    dirty_ccu_depth_ = true;
                    stale_ccu_depth_read_ = true;
                }
                if (!in_pass() || pass_has_uav_write_) {
                    dirty_uche_ = true;
                    stale_uche_read_ = true;
                }
                has_prior_work_ = true;
                break;
            case CP_MEM_WRITE:
            case CP_MEM_TO_MEM:
                dirty_cp_mem_ = true;
                stale_uche_read_ = true;
                has_prior_work_ = true;
                break;
            default:
                break;
        }
        return NM_EMIT_OK;
    }

    NmEmitStatus emit_context_reg_bunch(const std::pair<uint32_t, uint32_t> *pairs, size_t count) {
        if (!pairs || count == 0u || count > 0x1FFFu) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        for (size_t i = 0u; i < count; ++i) {
            const uint32_t reg = pairs[i].first;
            // Gen8 CP_CONTEXT_REG_BUNCH strictly forbids non-context, A2D, and debug/perfctr
            // registers: hardware context banks are 0x8000..0xBFFF with bit 10 (0x0400) == 0,
            // excluding non-context TPL1 window 0xB2C0..0xB2CF and CP_PROTECT ranges.
            if (reg < 0x8000u || reg >= 0xC000u ||
                (reg & 0x0400u) != 0u ||
                (reg >= 0xB2C0u && reg <= 0xB2CFu) ||
                is_reg_write_protected(reg)) {
                return NM_EMIT_FAIL(NM_EMIT_ERR_INVALID_ARGUMENT);
            }
        }
        const uint32_t payload_words = static_cast<uint32_t>(count * 2u);
        NmEmitStatus st = claim_words(1u + payload_words);
        if (st != NM_EMIT_OK) return st;
        batch_.words.push_back(
            pm4_pkt7_hdr(static_cast<uint8_t>(CP_CONTEXT_REG_BUNCH),
                         static_cast<uint16_t>(payload_words)));
        for (size_t i = 0u; i < count; ++i) {
            batch_.words.push_back(pairs[i].first);
            batch_.words.push_back(pairs[i].second);
        }
        return NM_EMIT_OK;
    }

    NmEmitStatus emit_event(enum vgt_event_type ev) {
        const auto ew0 = CP_EVENT_WRITE7_0(
            .event = ev,
            .write_src = EV_WRITE_USER_32B,
            .write_dst = EV_DST_RAM,
        );
        const uint32_t w0 = static_cast<uint32_t>(ew0.value);
        return emit_pkt7(CP_EVENT_WRITE7, &w0, 1u);
    }

    NmEmitStatus emit_wfi() {
        return emit_pkt7(CP_WAIT_FOR_IDLE, nullptr, 0u);
    }

    void mark_ccu_depth_dirty() {
        dirty_ccu_depth_ = true;
        stale_ccu_depth_read_ = true;
        stale_uche_read_ = true;
        has_prior_work_ = true;
    }
    void mark_ccu_color_dirty() {
        dirty_ccu_ = true;
        stale_ccu_color_read_ = true;
        stale_uche_read_ = true;
        has_prior_work_ = true;
    }
    void mark_uche_dirty() {
        dirty_uche_ = true;
        stale_uche_read_ = true;
        has_prior_work_ = true;
    }

    NmEmitStatus emit_barrier(bool flush_writes, bool invalidate_reads, bool clean_ccu,
                              bool clean_depth = false) {
        NmEmitStatus st = NM_EMIT_OK;
        if (clean_ccu) {
            st = emit_event(CCU_CLEAN_COLOR);
            if (st != NM_EMIT_OK) return st;
            if (clean_depth || dirty_ccu_depth_) {
                st = emit_event(CCU_CLEAN_DEPTH);
                if (st != NM_EMIT_OK) return st;
            }
            st = emit_event(CCU_RESOLVE_CLEAN);
            if (st != NM_EMIT_OK) return st;
            if (invalidate_reads) {
                st = emit_event(CCU_INVALIDATE_COLOR);
                if (st != NM_EMIT_OK) return st;
                stale_ccu_color_read_ = false;
                if (clean_depth || dirty_ccu_depth_ || stale_ccu_depth_read_) {
                    st = emit_event(CCU_INVALIDATE_DEPTH);
                    if (st != NM_EMIT_OK) return st;
                    stale_ccu_depth_read_ = false;
                }
            }
            dirty_ccu_ = false;
            dirty_ccu_depth_ = false;
            dirty_blit_ = false;
        }
        if (flush_writes) {
            st = emit_event(CACHE_CLEAN);
            if (st != NM_EMIT_OK) return st;
            dirty_uche_ = false;
        }
        if (invalidate_reads) {
            st = emit_event(CACHE_INVALIDATE7);
            if (st != NM_EMIT_OK) return st;
            stale_uche_read_ = false;
        }
        st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0u);
        if (st != NM_EMIT_OK) return st;
        dirty_cp_mem_ = false;
        return emit_wfi();
    }

    // Domain-aware inter-pass barrier for A830: tracks write-dirty and read-stale cache domains
    // separately so flush-only barriers (e.g. NM_CMD_PRESENT_SCANOUT) never cause subsequent
    // read-invalidation barriers to silently skip CACHE_INVALIDATE7 / CCU_INVALIDATE_*.
    NmEmitStatus emit_barrier_ex(bool flush_writes, bool invalidate_reads,
                                 uint32_t src_stages, uint32_t dst_stages,
                                 uint32_t resource_hints) {
        (void)dst_stages;
        const bool is_explicit_untracked = (resource_hints & 128u) != 0u;
        const bool has_ubwc_hint = (resource_hints & 2u) != 0u;
        const bool any_ccu_dirty = dirty_ccu_ || dirty_ccu_depth_ || dirty_blit_;
        const bool do_inv_reads = invalidate_reads || !flush_writes;
        const bool any_read_stale =
            do_inv_reads && (stale_uche_read_ || stale_ccu_color_read_ || stale_ccu_depth_read_);
        if (has_prior_work_ && !any_dirty() && !any_read_stale && !is_explicit_untracked) {
            // Prior pass/epilogue already flushed & invalidated all dirty/stale cache domains.
            return NM_EMIT_OK;
        }
        // Preserve conservative full barrier when no prior work was observed in this segment
        // (e.g. standalone barrier batches or cross-submit explicit barriers).
        if (!has_prior_work_ || is_explicit_untracked) {
            return emit_barrier(flush_writes || !invalidate_reads,
                                invalidate_reads || !flush_writes,
                                true,
                                true);
        }
        constexpr uint32_t kSpStages = NM_STAGE_COMPUTE | NM_STAGE_VERTEX | NM_STAGE_FRAGMENT;
        // resource_hints bitmask contract (shared with metal-plan & ib_writer.cpp):
        //   bit 0 (1u)   = HAS_TEXTURE
        //   bit 1 (2u)   = HAS_UBWC
        //   bit 2 (4u)   = HAS_BUFFER
        //   bit 3 (8u)   = HAS_HEAP
        //   bit 4 (16u)  = HAS_UNTRACKED_BUF
        //   bit 5 (32u)  = PURE_STANDALONE_TEX
        //   bit 6 (64u)  = INDIRECT_READ (CP_EXEC_CS_INDIRECT / CP_DRAW_INDIRECT reads DDR directly)
        //   bit 7 (128u) = EXPLICIT_UNTRACKED
        const bool is_indirect_read = (resource_hints & 64u) != 0u;
        const bool dst_is_sp_only = (dst_stages != 0u) && ((dst_stages & ~kSpStages) == 0u);
        const bool pure_sp_src =
            (src_stages != 0u) && ((src_stages & ~kSpStages) == 0u) &&
            !any_ccu_dirty && !stale_ccu_color_read_ && !stale_ccu_depth_read_;
        const bool pure_blit_src =
            (src_stages == NM_STAGE_BLIT) && !dirty_uche_ && !dirty_ccu_depth_ && !dirty_cp_mem_;
        // A830 FastSync A2D->A2D blit coherence (Mesa tu_cmd_buffer.cc:6160 / tu_clear_blit.cc:814):
        // - WAW (flush_writes && !invalidate_reads): A2D operations execute strictly in-order
        //   through the 2D engine / CCU, so consecutive overwrites need zero flushes or WFI.
        // - RAW (invalidate_reads): A2D writes via CCU and reads via TPL1/UCHE (never CCU/UCHE write),
        //   so only CCU_CLEAN_COLOR + CCU_RESOLVE_CLEAN + CACHE_INVALIDATE7 + WFI are required
        //   (no bogus 2 MiB L2 CACHE_CLEAN, no CCU_INVALIDATE_COLOR, no CP_WAIT_MEM_WRITES).
        if (a830_fast_sync_enabled() && pure_blit_src && dst_stages == NM_STAGE_BLIT) {
            if (!do_inv_reads) {
                // WAW (flush_writes && !invalidate_reads): A2D writes hit the same CCU
                // color cache in strict order. Keep dirty_ccu_/dirty_blit_/stale_ccu_color_read_
                // set so any later RAW consumer or segment epilogue still cleans CCU.
                return NM_EMIT_OK;
            }
            NmEmitStatus st = NM_EMIT_OK;
            if (dirty_ccu_ || dirty_blit_) {
                st = emit_event(CCU_CLEAN_COLOR);
                if (st != NM_EMIT_OK) return st;
                st = emit_event(CCU_RESOLVE_CLEAN);
                if (st != NM_EMIT_OK) return st;
                dirty_ccu_ = false;
                dirty_blit_ = false;
            }
            st = emit_event(CACHE_INVALIDATE7);
            if (st != NM_EMIT_OK) return st;
            stale_uche_read_ = false;
            return emit_wfi();
        }
        // A830 FastSync L2-coherent SP-only barrier: non-UBWC shader-to-shader buffer/image
        // hazards stay coherent inside UCHE L2; emit WFI (+ CP_CCHE_INVALIDATE unless pure
        // standalone texture-only) instead of full CACHE_CLEAN + CACHE_INVALIDATE7. Keep
        // dirty_uche_ / stale_uche_read_ intact so any later non-SP consumer or segment close
        // still flushes UCHE to memory.
        if (a830_fast_sync_enabled() &&
            pure_sp_src && dst_is_sp_only &&
            !dirty_cp_mem_ && !is_indirect_read && !has_ubwc_hint) {
            NmEmitStatus st = emit_wfi();
            if (st != NM_EMIT_OK) return st;
            const bool pure_tex_no_cche =
                ((resource_hints & 32u) != 0u) && ((resource_hints & (4u | 8u | 16u)) == 0u);
            if (!pure_tex_no_cche) {
                st = emit_pkt7(CP_CCHE_INVALIDATE, nullptr, 0u);
                if (st != NM_EMIT_OK) return st;
            }
            return NM_EMIT_OK;
        }
        const bool do_clean_ccu_color = !pure_sp_src && (dirty_ccu_ || dirty_blit_);
        const bool do_clean_ccu_depth = !pure_sp_src && dirty_ccu_depth_;
        const bool do_inv_ccu_color =
            do_inv_reads && !pure_sp_src && (do_clean_ccu_color || stale_ccu_color_read_);
        const bool do_inv_ccu_depth =
            do_inv_reads && !pure_sp_src && (do_clean_ccu_depth || stale_ccu_depth_read_);
        const bool do_flush_uche =
            (flush_writes || !invalidate_reads) &&
            (dirty_uche_ || (has_ubwc_hint && !pure_blit_src) ||
             (src_stages == 0u && !do_clean_ccu_color && !do_clean_ccu_depth && any_dirty()));

        NmEmitStatus st = NM_EMIT_OK;
        if (do_clean_ccu_color) {
            st = emit_event(CCU_CLEAN_COLOR);
            if (st != NM_EMIT_OK) return st;
            st = emit_event(CCU_RESOLVE_CLEAN);
            if (st != NM_EMIT_OK) return st;
            dirty_ccu_ = false;
            dirty_blit_ = false;
        }
        if (do_clean_ccu_depth) {
            st = emit_event(CCU_CLEAN_DEPTH);
            if (st != NM_EMIT_OK) return st;
            dirty_ccu_depth_ = false;
        }
        if (do_inv_ccu_color) {
            st = emit_event(CCU_INVALIDATE_COLOR);
            if (st != NM_EMIT_OK) return st;
            stale_ccu_color_read_ = false;
        }
        if (do_inv_ccu_depth) {
            st = emit_event(CCU_INVALIDATE_DEPTH);
            if (st != NM_EMIT_OK) return st;
            stale_ccu_depth_read_ = false;
        }
        if (do_flush_uche) {
            st = emit_event(CACHE_CLEAN);
            if (st != NM_EMIT_OK) return st;
            dirty_uche_ = false;
        }
        if (do_inv_reads) {
            st = emit_event(CACHE_INVALIDATE7);
            if (st != NM_EMIT_OK) return st;
            stale_uche_read_ = false;
        }
        if (dirty_cp_mem_ || do_flush_uche) {
            st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0u);
            if (st != NM_EMIT_OK) return st;
            dirty_cp_mem_ = false;
        }
        return emit_wfi();
    }

    // On-chip GMEM tile FB-fetch barrier: invalidate UCHE (TPL1 reads GMEM through UCHE)
    // without flushing CCU to SYSMEM mid-tile (zero DDR roundtrip).
    NmEmitStatus emit_gmem_fb_fetch_barrier() {
        NmEmitStatus st = emit_wfi();
        if (st != NM_EMIT_OK) return st;
        st = emit_event(CACHE_INVALIDATE7);
        if (st != NM_EMIT_OK) return st;
        return emit_wfi();
    }

    // Load 1..8 non-bindless SB6_FS_TEX descriptors from the IB2 descriptor tail for
    // Metal [[color(0..7)]] framebuffer fetch (exact 9-dword Mesa 6faf5977 tu_cmd_buffer.cc:3011-3023).
    NmEmitStatus emit_fs_tex_indirect_load(uint32_t ib2_desc_word_offset, uint32_t num_tex) {
        if (!segment_open_ || batch_.segments.empty() || num_tex == 0u || num_tex > 8u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        const uint32_t desc_words = num_tex * 16u;
        if (static_cast<uint64_t>(ib2_desc_word_offset) + desc_words > batch_.ib2_words.size()) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        const uint32_t seg_idx = static_cast<uint32_t>(batch_.segments.size() - 1u);
        const uint32_t state0 =
            CP_LOAD_STATE6_0_DST_OFF(0u) |
            CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
            CP_LOAD_STATE6_0_STATE_SRC(SS6_INDIRECT) |
            CP_LOAD_STATE6_0_STATE_BLOCK(SB6_FS_TEX) |
            CP_LOAD_STATE6_0_NUM_UNIT(num_tex);
        const uint32_t load_patch_off = batch_.segments.back().word_count + 2u;
        const uint32_t load_payload[3] = {state0, 0u, 0u};
        NmEmitStatus st = emit_pkt7(CP_LOAD_STATE6_FRAG, load_payload, 3u);
        if (st != NM_EMIT_OK) return st;

        NmPm4Ib2Patch load_patch{};
        load_patch.segment_index = seg_idx;
        load_patch.ib1_word_offset = load_patch_off;
        load_patch.ib2_word_offset = ib2_desc_word_offset;
        load_patch.ib2_word_count = desc_words;
        batch_.ib2_patches.push_back(load_patch);

        const uint32_t base_patch_off = batch_.segments.back().word_count + 1u;
        const uint32_t zero_qw[2] = {0u, 0u};
        st = emit_pkt4(REG_A6XX_SP_PS_TEXMEMOBJ_BASE, zero_qw, 2u);
        if (st != NM_EMIT_OK) return st;

        NmPm4Ib2Patch base_patch{};
        base_patch.segment_index = seg_idx;
        base_patch.ib1_word_offset = base_patch_off;
        base_patch.ib2_word_offset = ib2_desc_word_offset;
        base_patch.ib2_word_count = desc_words;
        batch_.ib2_patches.push_back(base_patch);

        return emit_reg32(A6XX_SP_PS_TSIZE(.sp_ps_tsize = num_tex));
    }

    // Turnip 0029-turnip-darwin-sysmem-feedback-flush.patch + Mesa a7xx_gen3/a830
    // `ubwc_coherency_quirk`: clean CCU color/depth, clean + invalidate UCHE (required for
    // UBWC UAV-write -> texture-read coherency), clean blit cache, and drain writes + WFI + WFM.
    NmEmitStatus emit_sysmem_feedback_barrier() {
        NmEmitStatus st = emit_event(CCU_CLEAN_COLOR);
        if (st != NM_EMIT_OK) return st;
        st = emit_event(CCU_CLEAN_DEPTH);
        if (st != NM_EMIT_OK) return st;
        st = emit_event(CACHE_CLEAN);
        if (st != NM_EMIT_OK) return st;
        st = emit_event(CACHE_INVALIDATE7);
        if (st != NM_EMIT_OK) return st;
        st = emit_event(CCU_RESOLVE_CLEAN);
        if (st != NM_EMIT_OK) return st;
        st = emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0u);
        if (st != NM_EMIT_OK) return st;
        st = emit_wfi();
        if (st != NM_EMIT_OK) return st;
        return emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0u);
    }

    // Emit the 9-register A8XX VPC/PC GMEM carveout CRB (Mesa fd6_gmem_cache.h).
    // Shared between IB1 preamble (sysmem), GMEM pass begin/epilogue, and L1 bin_preamble (gmem).
    NmEmitStatus emit_a830_vpc_gmem_buffers_inline(bool gmem) {
        const uint32_t attr_sz = gmem ? 0x0000C000u : kSysmemVpcAttrBufSize;
        const uint32_t attr_off = gmem ? 0x00B88000u : kSysmemVpcAttrBufOffset;
        const uint32_t pos_sz = gmem ? 0x00006000u : kSysmemVpcPosBufSize;
        const uint32_t pos_off = gmem ? 0x00B64000u : kSysmemVpcPosBufOffset;
        const uint32_t bv_sz = gmem ? 0x00008000u : kSysmemVpcBvPosBufSize;
        const uint32_t bv_off = gmem ? 0x00BD0000u : kSysmemVpcBvPosBufOffset;

        const auto v_attr_sz = VPC_ATTR_BUF_GMEM_SIZE(A8XX, .vpc_attr_buf_gmem_size = attr_sz);
        const auto v_attr_base = VPC_ATTR_BUF_GMEM_BASE(A8XX, .vpc_attr_buf_gmem_base = attr_off);
        const auto p_attr_sz = PC_ATTR_BUF_GMEM_SIZE(A8XX, .pc_attr_buf_gmem_size = attr_sz);
        const auto v_pos_sz = VPC_POS_BUF_GMEM_SIZE(A8XX, .vpc_pos_buf_gmem_size = pos_sz);
        const auto v_pos_base = VPC_POS_BUF_GMEM_BASE(A8XX, .vpc_pos_buf_gmem_base = pos_off);
        const auto p_pos_sz = PC_POS_BUF_GMEM_SIZE(A8XX, .pc_pos_buf_gmem_size = pos_sz);
        const auto v_bv_base = VPC_BV_POS_BUF_GMEM_BASE(A8XX, .vpc_bv_pos_buf_gmem_base = bv_off);
        const auto v_bv_sz = VPC_BV_POS_BUF_GMEM_SIZE(A8XX, .vpc_bv_pos_buf_gmem_size = bv_sz);
        const auto p_bv_sz = PC_BV_POS_BUF_GMEM_SIZE(A8XX, .pc_bv_pos_buf_gmem_size = bv_sz);

        const std::pair<uint32_t, uint32_t> vpc_crb[9] = {
            {v_attr_sz.reg, static_cast<uint32_t>(v_attr_sz.value)},
            {v_attr_base.reg, static_cast<uint32_t>(v_attr_base.value)},
            {p_attr_sz.reg, static_cast<uint32_t>(p_attr_sz.value)},
            {v_pos_sz.reg, static_cast<uint32_t>(v_pos_sz.value)},
            {v_pos_base.reg, static_cast<uint32_t>(v_pos_base.value)},
            {p_pos_sz.reg, static_cast<uint32_t>(p_pos_sz.value)},
            {v_bv_base.reg, static_cast<uint32_t>(v_bv_base.value)},
            {v_bv_sz.reg, static_cast<uint32_t>(v_bv_sz.value)},
            {p_bv_sz.reg, static_cast<uint32_t>(p_bv_sz.value)},
        };
        return emit_context_reg_bunch(vpc_crb, 9u);
    }

    // Shared CP_PROTECT-clean A830 static register init (Mesa 6faf5977 tu6_init_static_regs<A8XX>
    // + a8xx_base_raw_magic_regs). Used identically by IB1 open_segment() (BOTH threads),
    // ensure_a830_3d_static_init() (preamble-free scratch), and L1 bin_preamble (BR & BV).
    NmEmitStatus emit_a830_static_regs(uint64_t bcolor_va, bool include_hw_rp_regs) {
        const auto sp_upd_all = SP_UPDATE_CNTL(
            A8XX,
            .vs_state = true,
            .hs_state = true,
            .ds_state = true,
            .gs_state = true,
            .fs_state = true,
            .cs_state = true,
        );
        NmEmitStatus st = emit_reg32(sp_upd_all);
        if (st != NM_EMIT_OK) return st;
        st = emit_reg32(A6XX_SP_CS_BINDLESS_INVALIDATE(.dword = 1u));
        if (st != NM_EMIT_OK) return st;

        const auto gras_foveat_fdm0 = GRAS_BIN_FOVEAT_XY_FDM_OFFSET(A8XX, 0, .dword = 0u);
        const auto gras_foveat_fdm1 = GRAS_BIN_FOVEAT_XY_FDM_OFFSET(A8XX, 1, .dword = 0u);
        const auto gras_foveat_fdm2 = GRAS_BIN_FOVEAT_XY_FDM_OFFSET(A8XX, 2, .dword = 0u);
        const auto gras_foveat_fdm3 = GRAS_BIN_FOVEAT_XY_FDM_OFFSET(A8XX, 3, .dword = 0u);
        const auto gras_foveat_fdm4 = GRAS_BIN_FOVEAT_XY_FDM_OFFSET(A8XX, 4, .dword = 0u);
        const auto gras_foveat_fdm5 = GRAS_BIN_FOVEAT_XY_FDM_OFFSET(A8XX, 5, .dword = 0u);

        const auto rb_lrz2 = RB_LRZ_CNTL2(A8XX, .dword = 0u);
        const auto rb_res5 = RB_RESOLVE_CNTL_5(A8XX, .dword = 1u);
        const auto sp_ab01 = SP_UNKNOWN_AB01(A8XX, .dword = 0u);
        const auto sp_hlsq_mode = SP_HLSQ_MODE_CNTL(A8XX, .shared_consts_enable = false);
        const auto sp_ab23 = SP_UNKNOWN_AB23(A8XX, .dword = 0u);
        const auto pc_980b = PC_UNKNOWN_980B(A8XX, .dword = 0x00800280u);
        const auto pc_mode = PC_MODE_CNTL(A8XX, .dword = 0x00003f00u);
        const auto sp_usize = SP_GFX_USIZE(A8XX, .dword = 0u);
        const auto sp_mode = A6XX_SP_MODE_CNTL(
            .constant_demotion_enable = true,
            .isammode = ISAMMODE_GL,
            .shared_consts_enable = false,
        );
        const auto vfd_mode = A6XX_VFD_MODE_CNTL(.vertex = true, .instance = true);
        const auto gras_mode = GRAS_MODE_CNTL(A8XX, .dword = 0x2u);
        const auto vpc_repl = VPC_REPLACE_MODE_CNTL(A8XX, .dword = 0u);
        const auto vpc_rot = VPC_ROTATION_CNTL(A8XX, .dword = 0u);
        const auto vpc_so = VPC_SO_OVERRIDE(A8XX, .disable = true);
        const auto gras_sc_sc_cntl = GRAS_SC_SCREEN_SCISSOR_CNTL(A8XX, .dword = 0u);
        const auto tpl_mode = TPL1_MODE_CNTL(
            A8XX,
            .isammode = ISAMMODE_GL,
            .texcoordroundmode = COORD_TRUNCATE,
            .nearestmipsnap = CLAMP_ROUND_TRUNCATE,
            .destdatatypeoverride = true,
            .clamp_disable = true,
        );
        const auto sp_prog3 = SP_REG_PROG_ID_3(A8XX, .dword = 0xfcu);
        const auto vfd_rm = A6XX_VFD_RENDER_MODE(.render_mode = RENDERING_PASS);
        const auto rb_alpha = A6XX_RB_ALPHA_TEST_CNTL(.dword = 0u);
        const auto sp_alpha = SP_ALPHA_TEST_CNTL(A8XX, .alpha_test = false);
        const auto sp_ps0 = A6XX_SP_PS_CNTL_0(.dword = 0u);
        const auto sp_vs_ccfg = SP_VS_CONST_CONFIG(A8XX, .constlen = 8u, .enabled = true);
        const auto sp_hs_ccfg = SP_HS_CONST_CONFIG(A8XX, .dword = 0u);
        const auto sp_ds_ccfg = SP_DS_CONST_CONFIG(A8XX, .dword = 0u);
        const auto sp_gs_ccfg = SP_GS_CONST_CONFIG(A8XX, .dword = 0u);
        const auto sp_vs_hyst = SP_VS_HYSTERESIS(A8XX, .dword = 0u);
        const auto sp_ps_hyst = SP_PS_HYSTERESIS(A8XX, .dword = 0u);
        const auto sp_vs_vgs = SP_VS_VGS_CNTL(A8XX, .dword = 0u);
        const auto sp_ps_vgs = SP_PS_VGS_CNTL(A8XX, .dword = 0u);
        const auto vpc_unk = VPC_UNKNOWN_CNTL(A8XX, .dword = 0u);
        const auto gras_fov = GRAS_BIN_FOVEAT(A8XX, .dword = 0u);
        const auto rb_fov = RB_BIN_FOVEAT(A8XX, .dword = 0u);
        const auto gfx_bl_inv = A6XX_SP_GFX_BINDLESS_INVALIDATE(.dword = 1u);

        const std::pair<uint32_t, uint32_t> static_crb[] = {
            {gras_foveat_fdm0.reg, static_cast<uint32_t>(gras_foveat_fdm0.value)},
            {gras_foveat_fdm1.reg, static_cast<uint32_t>(gras_foveat_fdm1.value)},
            {gras_foveat_fdm2.reg, static_cast<uint32_t>(gras_foveat_fdm2.value)},
            {gras_foveat_fdm3.reg, static_cast<uint32_t>(gras_foveat_fdm3.value)},
            {gras_foveat_fdm4.reg, static_cast<uint32_t>(gras_foveat_fdm4.value)},
            {gras_foveat_fdm5.reg, static_cast<uint32_t>(gras_foveat_fdm5.value)},
            {REG_A6XX_RB_UNKNOWN_8818, 0u},
            {REG_A6XX_RB_UNKNOWN_8819, 0u},
            {REG_A6XX_RB_UNKNOWN_881A, 0u},
            {REG_A6XX_RB_UNKNOWN_881B, 0u},
            {REG_A6XX_RB_UNKNOWN_881C, 0u},
            {REG_A6XX_RB_UNKNOWN_881D, 0u},
            {REG_A6XX_RB_UNKNOWN_881E, 0u},
            {rb_lrz2.reg, static_cast<uint32_t>(rb_lrz2.value)},
            {rb_res5.reg, static_cast<uint32_t>(rb_res5.value)},
            {sp_ab01.reg, static_cast<uint32_t>(sp_ab01.value)},
            {sp_hlsq_mode.reg, static_cast<uint32_t>(sp_hlsq_mode.value)},
            {sp_ab23.reg, static_cast<uint32_t>(sp_ab23.value)},
            {pc_980b.reg, static_cast<uint32_t>(pc_980b.value)},
            {pc_mode.reg, static_cast<uint32_t>(pc_mode.value)},
            {sp_usize.reg, static_cast<uint32_t>(sp_usize.value)},
            {REG_A6XX_TPL1_PS_ROTATION_CNTL, 0u},
            {REG_A6XX_SP_UNKNOWN_A9A8, 0u},
            {sp_mode.reg, static_cast<uint32_t>(sp_mode.value)},
            {vfd_mode.reg, static_cast<uint32_t>(vfd_mode.value)},
            {REG_A6XX_RB_MODE_CNTL, 0x10u},
            {gras_mode.reg, static_cast<uint32_t>(gras_mode.value)},
            {vpc_repl.reg, static_cast<uint32_t>(vpc_repl.value)},
            {vpc_rot.reg, static_cast<uint32_t>(vpc_rot.value)},
            {vpc_so.reg, static_cast<uint32_t>(vpc_so.value)},
            {REG_A6XX_TPL1_PS_SWIZZLE_CNTL, 0u},
            {gras_sc_sc_cntl.reg, static_cast<uint32_t>(gras_sc_sc_cntl.value)},
            {tpl_mode.reg, static_cast<uint32_t>(tpl_mode.value)},
            {sp_prog3.reg, static_cast<uint32_t>(sp_prog3.value)},
            {vfd_rm.reg, static_cast<uint32_t>(vfd_rm.value)},
            {rb_alpha.reg, static_cast<uint32_t>(rb_alpha.value)},
            {sp_alpha.reg, static_cast<uint32_t>(sp_alpha.value)},
            {sp_ps0.reg, static_cast<uint32_t>(sp_ps0.value)},
            {sp_vs_ccfg.reg, static_cast<uint32_t>(sp_vs_ccfg.value)},
            {sp_hs_ccfg.reg, static_cast<uint32_t>(sp_hs_ccfg.value)},
            {sp_ds_ccfg.reg, static_cast<uint32_t>(sp_ds_ccfg.value)},
            {sp_gs_ccfg.reg, static_cast<uint32_t>(sp_gs_ccfg.value)},
            {sp_vs_hyst.reg, static_cast<uint32_t>(sp_vs_hyst.value)},
            {sp_ps_hyst.reg, static_cast<uint32_t>(sp_ps_hyst.value)},
            {sp_vs_vgs.reg, static_cast<uint32_t>(sp_vs_vgs.value)},
            {sp_ps_vgs.reg, static_cast<uint32_t>(sp_ps_vgs.value)},
            {vpc_unk.reg, static_cast<uint32_t>(vpc_unk.value)},
            {gras_fov.reg, static_cast<uint32_t>(gras_fov.value)},
            {rb_fov.reg, static_cast<uint32_t>(rb_fov.value)},
            {gfx_bl_inv.reg, static_cast<uint32_t>(gfx_bl_inv.value)},
        };
        st = emit_context_reg_bunch(static_crb, sizeof(static_crb) / sizeof(static_crb[0]));
        if (st != NM_EMIT_OK) return st;

        // Non-context registers (bit 10 == 1) MUST use PKT4, never CP_CONTEXT_REG_BUNCH.
        const uint32_t perf_mask = 0x3fu;
        st = emit_pkt4(REG_A6XX_SP_PERFCTR_SHADER_MASK, &perf_mask, 1u);
        if (st != NM_EMIT_OK) return st;
        if (include_hw_rp_regs) {
            st = emit_reg32(RB_A2D_DEST_BUFFER_ARRAY_PITCH(A8XX, .dword = 0u));
            if (st != NM_EMIT_OK) return st;
        }
        if (bcolor_va != 0ULL && (bcolor_va & 0x7FULL) == 0ULL) {
            st = emit_reg64(fd_reg_pair{.reg = REG_A6XX_TPL1_GFX_BORDER_COLOR_BASE, .value = 0ULL}, bcolor_va);
            if (st != NM_EMIT_OK) return st;
            st = emit_reg64(fd_reg_pair{.reg = REG_A6XX_TPL1_CS_BORDER_COLOR_BASE, .value = 0ULL}, bcolor_va);
            if (st != NM_EMIT_OK) return st;
        }
        return NM_EMIT_OK;
    }

    // Emit Mesa 6faf5977 tu_emit_bin_preamble<A8XX>(dev, cs, is_bv) for L1 SKIP_SAVE_RESTORE preemption.
    NmEmitStatus emit_a830_bin_preamble_words(bool is_bv, uint64_t bcolor_va) {
        NmEmitStatus st = emit_a830_static_regs(bcolor_va, /*include_hw_rp_regs=*/!is_bv);
        if (st != NM_EMIT_OK) return st;
        if (!is_bv) {
            // Exact A830 12 MiB GMEM RB_CCU_CACHE_CNTL (0x09CCCB4C).
            const auto ccu_gmem = RB_CCU_CACHE_CNTL(
                A8XX,
                .depth_cache_size = CCU_CACHE_SIZE_FULL,
                .depth_offset = 0x009CC000u,
                .color_cache_size = CCU_CACHE_SIZE_EIGHTH,
                .color_offset = 0x00B4C000u,
            );
            static_assert(
                RB_CCU_CACHE_CNTL(A8XX, .depth_cache_size = CCU_CACHE_SIZE_FULL,
                                  .depth_offset = 0x009CC000u,
                                  .color_cache_size = CCU_CACHE_SIZE_EIGHTH,
                                  .color_offset = 0x00B4C000u)
                    .value == 0x09CCCB4Cu,
                "A830 GMEM RB_CCU_CACHE_CNTL must match 0x09CCCB4C");
            st = emit_reg32(ccu_gmem);
            if (st != NM_EMIT_OK) return st;
            st = emit_reg32(RB_BUFFER_CNTL(A8XX, .dword = 0u));
            if (st != NM_EMIT_OK) return st;
            st = emit_reg32(RB_CLEAR_TARGET(A8XX, .clear_mode = CLEAR_MODE_GMEM));
            if (st != NM_EMIT_OK) return st;
        }
        return emit_a830_vpc_gmem_buffers_inline(true);
    }

    // Lazily emit Gen8 CP_PROTECT-clean 3D static context init once per IB1 segment when
    // emit_ib1_preamble == false (normal IB1 segments already ran this on BOTH threads in open_segment).
    NmEmitStatus ensure_a830_3d_static_init() {
        if (static_3d_init_done_) {
            return NM_EMIT_OK;
        }
        static_3d_init_done_ = true;
        NmEmitStatus st = emit_a830_static_regs(nm_pm4_get_border_color_base(), /*include_hw_rp_regs=*/true);
        if (st != NM_EMIT_OK) return st;
        return emit_a830_vpc_gmem_buffers_inline(false);
    }

    NmEmitStatus emit_raw_words(const uint32_t *words, uint32_t count) {
        if (count == 0u) return NM_EMIT_OK;
        if (!words) return NM_EMIT_ERR_INVALID_ARGUMENT;
        NmEmitStatus st = claim_words(count);
        if (st != NM_EMIT_OK) return st;
        batch_.words.insert(batch_.words.end(), words, words + count);
        dirty_ccu_ = true;
        dirty_ccu_depth_ = true;
        dirty_uche_ = true;
        stale_ccu_color_read_ = true;
        stale_ccu_depth_read_ = true;
        stale_uche_read_ = true;
        return NM_EMIT_OK;
    }

    NmEmitStatus append_ib2_words(const uint32_t *words, uint32_t count,
                                  uint32_t *out_ib2_word_offset) {
        if (!words || count == 0u || !out_ib2_word_offset) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (batch_.ib2_words.size() > UINT32_MAX - count) {
            return NM_EMIT_ERR_OUT_OF_CAPACITY;
        }
        // Align each IB2 stream to 16 dwords (64 bytes) for clean CP prefetch.
        while ((batch_.ib2_words.size() & 0xFu) != 0u) {
            batch_.ib2_words.push_back(pm4_pkt7_hdr(static_cast<uint8_t>(CP_NOP), 0u));
        }
        *out_ib2_word_offset = static_cast<uint32_t>(batch_.ib2_words.size());
        batch_.ib2_words.insert(batch_.ib2_words.end(), words, words + count);
        return NM_EMIT_OK;
    }

    NmEmitStatus emit_ib2_call(uint32_t ib2_word_offset, uint32_t ib2_word_count) {
        if (!segment_open_ || batch_.segments.empty() || ib2_word_count == 0u ||
            ib2_word_count > 0xFFFFFu ||
            static_cast<uint64_t>(ib2_word_offset) + ib2_word_count > batch_.ib2_words.size()) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        const uint32_t seg_idx = static_cast<uint32_t>(batch_.segments.size() - 1u);
        const uint32_t ib1_payload_off = batch_.segments.back().word_count + 1u;
        const uint32_t payload[3] = {0u, 0u, ib2_word_count};
        NmEmitStatus st = emit_pkt7(CP_INDIRECT_BUFFER, payload, 3u);
        if (st != NM_EMIT_OK) return st;
        NmPm4Ib2Patch patch{};
        patch.segment_index = seg_idx;
        patch.ib1_word_offset = ib1_payload_off;
        patch.ib2_word_offset = ib2_word_offset;
        patch.ib2_word_count = ib2_word_count;
        batch_.ib2_patches.push_back(patch);
        dirty_ccu_ = true;
        dirty_ccu_depth_ = true;
        dirty_uche_ = true;
        stale_ccu_color_read_ = true;
        stale_ccu_depth_read_ = true;
        stale_uche_read_ = true;
        return NM_EMIT_OK;
    }

    NmEmitStatus emit_draw_state_group(uint32_t group_id, uint64_t va, uint32_t dwords,
                                       bool binning = true, bool gmem = true,
                                       bool sysmem = true) {
        if (group_id >= 32u || va == 0ULL || (va & 0xFULL) != 0ULL ||
            dwords == 0u || dwords > 0xFFFFu) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        const uint32_t w0 = static_cast<uint32_t>(CP_SET_DRAW_STATE__0(
            0,
            .count = dwords,
            .dirty = true,
            .binning = binning,
            .gmem = gmem,
            .sysmem = sysmem,
            .group_id = group_id,
        ).value);
        const uint32_t pkt[3] = {
            w0,
            static_cast<uint32_t>(va & 0xFFFFFFFFu),
            static_cast<uint32_t>((va >> 32u) & 0xFFFFFFFFu),
        };
        return emit_pkt7(CP_SET_DRAW_STATE, pkt, 3u);
    }

    NmEmitStatus emit_disable_all_draw_states() {
        const uint32_t sds_disable[3] = {
            CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS,
            0u,
            0u,
        };
        return emit_pkt7(CP_SET_DRAW_STATE, sds_disable, 3u);
    }

    NmEmitStatus emit_compute_bindless(uint32_t slot, uint64_t va) {
        if (slot >= 8u || va == 0ULL || (va & 0x3FULL) != 0ULL) {
            return NM_EMIT_ERR_INVALID_ALIGNMENT;
        }
        const auto bl_desc = __SP_CS_BINDLESS_BASE_DESCRIPTOR<A8XX>(
            slot, {
                      .desc_size = BINDLESS_DESCRIPTOR_64B,
                      .qword = va,
                  });
        NmEmitStatus st = emit_reg64(bl_desc, 0ULL);
        if (st != NM_EMIT_OK) return st;
        // On A8XX, SP_UPDATE_CNTL no longer has cs_bindless; invalidate via SP_CS_BINDLESS_INVALIDATE (0xa9c0).
        return emit_reg32(A6XX_SP_CS_BINDLESS_INVALIDATE(.dword = 1u));
    }

    NmEmitStatus emit_compute_pipeline_state(const PersistentComputeState &state) {
        if (state.shared_size_blocks > 31u || state.ntex > 255u || state.nsamp > 31u ||
            state.nuav > 127u || state.constlen_vec4s > 512u || state.full_regs > 63u ||
            state.half_regs > 63u || state.branchstack > 64u ||
            state.pvtmem_hw_stack_size > 0xFFu) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_INVALID_ARGUMENT);
        }
        uint32_t eff_stack_offset = state.pvtmem_stack_offset;
        if (state.pvtmem_size_per_item != 0u || state.pvtmem_total_size != 0u ||
            state.pvtmem_va != 0ULL) {
            if (state.pvtmem_va == 0ULL || (state.pvtmem_va & 0x1FULL) != 0ULL ||
                state.pvtmem_size_per_item == 0u || state.pvtmem_total_size == 0u ||
                (state.pvtmem_size_per_item & 0x1FFu) != 0u ||
                (state.pvtmem_total_size & 0xFFFu) != 0u ||
                (state.pvtmem_size_per_item >> 9u) > 0xFFu ||
                (state.pvtmem_total_size >> 12u) > 0x3FFFFu) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
            const uint32_t min_per_sp =
                min_pvtmem_per_sp_bytes(state.pvtmem_size_per_item, state.pvtmem_per_wave);
            if (min_per_sp == 0u || state.pvtmem_total_size < min_per_sp) {
                return NM_EMIT_FAIL(NM_EMIT_ERR_BOUNDS_OVERFLOW);
            }
            if (eff_stack_offset == 0u) {
                eff_stack_offset = state.pvtmem_total_size;
            }
            if ((eff_stack_offset & 0x7FFu) != 0u || (eff_stack_offset >> 11u) > 0x7FFFFu) {
                return NM_EMIT_ERR_INVALID_ARGUMENT;
            }
        }

        auto is_valid_wie_gpr = [](uint32_t reg) {
            return reg == 0xFCu || (reg >= 0xC0u && reg < 0xE0u);
        };
        if (!is_valid_wie_gpr(state.wgid_constid) ||
            !is_valid_wie_gpr(state.wgsize_constid) ||
            !is_valid_wie_gpr(state.wgoffset_constid)) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }

        const uint32_t aligned_constlen = (state.constlen_vec4s + 3u) & ~3u;
        if (aligned_constlen > 512u) {
            return NM_EMIT_FAIL(NM_EMIT_ERR_INVALID_ARGUMENT);
        }

        constexpr enum a6xx_threadsize kCsThrsz = THREAD128;
        enum a6xx_const_ram_mode ram_mode = CONSTLEN_128;
        if (aligned_constlen > 256u) {
            ram_mode = CONSTLEN_512;
        } else if (aligned_constlen > 192u) {
            ram_mode = CONSTLEN_256;
        } else if (aligned_constlen > 128u) {
            ram_mode = CONSTLEN_192;
        }

        const auto sp_update = SP_UPDATE_CNTL(A8XX, .cs_state = true);
        const auto sp_mode = A6XX_SP_MODE_CNTL(
            .constant_demotion_enable = true,
            .isammode = ISAMMODE_GL,
            .shared_consts_enable = false,
        );
        const auto cs_const_cfg = SP_CS_CONST_CONFIG(
            A8XX,
            .constlen = aligned_constlen,
            .enabled = true,
            .read_imm_shared_consts = true,
        );
        const auto cs_config = A6XX_SP_CS_CONFIG(
            .bindless_tex = state.bindless_tex,
            .bindless_samp = state.bindless_samp,
            .bindless_uav = state.bindless_uav,
            .bindless_ubo = state.bindless_ubo,
            .enabled = true,
            .ntex = state.ntex,
            .nsamp = state.nsamp,
            .nuav = state.nuav,
        );
        const auto cs_cntl_0 = A6XX_SP_CS_CNTL_0(
            .threadmode = MULTI,
            .halfregfootprint = state.half_regs,
            .fullregfootprint = state.full_regs,
            .branchstack = state.branchstack,
            .threadsize = kCsThrsz,
            .computerrmodeen = state.round_robin_mode,
            .earlypreamble = state.early_preamble,
            .mergedregs = true,
        );
        const auto cs_instr_size = A6XX_SP_CS_INSTR_SIZE(
            .sp_cs_instr_size = state.instrlen > 0u ? state.instrlen : 1u,
        );
        const auto cs_pc_offset = A6XX_SP_CS_PROGRAM_COUNTER_OFFSET(
            .sp_cs_program_counter_offset = 0u,
        );
        const auto cs_base = pack_A6XX_SP_CS_BASE({.qword = state.shader_va});
        const auto cs_pvt_param = A6XX_SP_CS_PVT_MEM_PARAM(
            .memsizeperitem = state.pvtmem_size_per_item,
            .hwstacksizeperthread = state.pvtmem_hw_stack_size,
        );
        const auto cs_pvt_base = pack_A6XX_SP_CS_PVT_MEM_BASE({.qword = state.pvtmem_va});
        const auto cs_pvt_size = A6XX_SP_CS_PVT_MEM_SIZE(
            .totalpvtmemsize = state.pvtmem_total_size,
            .perwavememlayout = state.pvtmem_per_wave,
        );
        const auto cs_pvt_stack = A6XX_SP_CS_PVT_MEM_STACK_OFFSET(.offset = eff_stack_offset);
        const auto cs_vgs = SP_CS_VGS_CNTL(A8XX, .dword = 0u);
        const auto cs_cntl_1 = A6XX_SP_CS_CNTL_1(
            .shared_size = state.shared_size_blocks,
            .constantrammode = ram_mode,
        );
        const auto cs_wge = SP_CS_WGE_CNTL(
            A8XX,
            .linearlocalidregid = state.linear_local_id_regid,
            .threadsize = kCsThrsz,
            .workgrouprastorderzfirsten = state.wg_rast_z_first,
            .wgtilewidth = state.wg_tile_width > 0u ? state.wg_tile_width : 4u,
            .wgtileheight = state.wg_tile_height > 0u ? state.wg_tile_height : 4u,
        );
        const auto ps_wave = SP_PS_WAVE_CNTL(A8XX, .varyings = false);
        const auto cs_wie_0 = A6XX_SP_CS_WIE_CNTL_0(
            .wgidconstid = state.wgid_constid,
            .wgsizeconstid = state.wgsize_constid,
            .wgoffsetconstid = state.wgoffset_constid,
            .localidregid = state.local_id_regid,
        );
        const auto cs_wie_1 = SP_CS_WIE_CNTL_1(
            A8XX,
            .linearlocalidregid = state.linear_local_id_regid,
            .threadsize = kCsThrsz,
            .workitemrastorder = state.workitem_rast_tiled
                ? WORKITEMRASTORDER_TILED
                : WORKITEMRASTORDER_LINEAR,
        );
        const auto cs_hyst = SP_CS_HYSTERESIS(A8XX, .dword = 0u);

        const std::pair<uint32_t, uint32_t> bunch[21] = {
            {sp_update.reg, static_cast<uint32_t>(sp_update.value)},
            {sp_mode.reg, static_cast<uint32_t>(sp_mode.value)},
            {cs_const_cfg.reg, static_cast<uint32_t>(cs_const_cfg.value)},
            {cs_config.reg, static_cast<uint32_t>(cs_config.value)},
            {cs_cntl_0.reg, static_cast<uint32_t>(cs_cntl_0.value)},
            {cs_instr_size.reg, static_cast<uint32_t>(cs_instr_size.value)},
            {cs_pc_offset.reg, static_cast<uint32_t>(cs_pc_offset.value)},
            {cs_base.reg, static_cast<uint32_t>(cs_base.value & 0xFFFFFFFFu)},
            {cs_base.reg + 1u, static_cast<uint32_t>((cs_base.value >> 32u) & 0xFFFFFFFFu)},
            {cs_pvt_param.reg, static_cast<uint32_t>(cs_pvt_param.value)},
            {cs_pvt_base.reg, static_cast<uint32_t>(cs_pvt_base.value & 0xFFFFFFFFu)},
            {cs_pvt_base.reg + 1u, static_cast<uint32_t>((cs_pvt_base.value >> 32u) & 0xFFFFFFFFu)},
            {cs_pvt_size.reg, static_cast<uint32_t>(cs_pvt_size.value)},
            {cs_pvt_stack.reg, static_cast<uint32_t>(cs_pvt_stack.value)},
            {cs_vgs.reg, static_cast<uint32_t>(cs_vgs.value)},
            {cs_cntl_1.reg, static_cast<uint32_t>(cs_cntl_1.value)},
            {cs_wge.reg, static_cast<uint32_t>(cs_wge.value)},
            {ps_wave.reg, static_cast<uint32_t>(ps_wave.value)},
            {cs_wie_0.reg, static_cast<uint32_t>(cs_wie_0.value)},
            {cs_wie_1.reg, static_cast<uint32_t>(cs_wie_1.value)},
            {cs_hyst.reg, static_cast<uint32_t>(cs_hyst.value)},
        };
        return emit_context_reg_bunch(bunch, 21u);
    }

    NmEmitStatus finish(SegmentedBatch &out) {
        if (active_pass_id_ != 0u) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        if (segment_open_) {
            NmEmitStatus st = close_current_segment(limits_.emit_ib1_preamble, true);
            if (st != NM_EMIT_OK) return st;
        }
        if (&out != &batch_) {
            out = std::move(batch_);
        }
        return NM_EMIT_OK;
    }

private:
    void init_limits() {
        if (limits_.max_dwords_per_ib == 0u) limits_.max_dwords_per_ib = 16384u;
        if (limits_.max_bo_refs_per_ib == 0u) limits_.max_bo_refs_per_ib = 256u;
        if (limits_.max_relocs_per_ib == 0u) limits_.max_relocs_per_ib = 1024u;
        if (limits_.max_segments == 0u) limits_.max_segments = NM_MAX_IB_SEGMENTS_PER_SUBMIT;
    }
    NmEmitStatus claim_words(uint32_t count) {
        if (!segment_open_ || batch_.segments.empty()) {
            return NM_EMIT_ERR_INVALID_ARGUMENT;
        }
        auto &seg = batch_.segments.back();
        if (static_cast<uint64_t>(seg.word_count) + count > limits_.max_dwords_per_ib) {
            return active_pass_id_ != 0u ? NM_EMIT_ERR_UNSPLITTABLE_PASS
                                         : NM_EMIT_ERR_OUT_OF_CAPACITY;
        }
        seg.word_count += count;
        return NM_EMIT_OK;
    }

    NmEmitStatus open_segment(bool is_continuation) {
        if (batch_.segments.size() >= limits_.max_segments) {
            return NM_EMIT_ERR_SEGMENT_LIMIT_EXCEEDED;
        }
        NmIbSegmentDesc seg{};
        seg.ib_index = static_cast<uint32_t>(batch_.segments.size());
        seg.word_offset = static_cast<uint32_t>(batch_.words.size());
        seg.word_count = 0u;
        seg.bo_ref_start = static_cast<uint32_t>(batch_.bo_refs.size());
        seg.bo_ref_count = 0u;
        seg.reloc_start = static_cast<uint32_t>(batch_.relocs.size());
        seg.reloc_count = 0u;
        seg.flags = is_continuation
            ? (NM_IB_SEG_HAS_PRE_BARRIER | NM_IB_SEG_REQUIRES_STATE_RESTORE)
            : 0u;
        batch_.segments.push_back(seg);
        bo_index_.reset();
        segment_open_ = true;
        static_3d_init_done_ = false;
        dirty_ccu_ = false;
        dirty_ccu_depth_ = false;
        dirty_blit_ = false;
        dirty_uche_ = false;
        dirty_cp_mem_ = false;
        stale_ccu_color_read_ = false;
        stale_ccu_depth_read_ = false;
        stale_uche_read_ = false;
        has_prior_work_ = false;
        sysmem_fast_chain_ = false;
        sysmem_fast_gras_sc_ = 0u;
        sysmem_mrt_dirty_mask_ = 0xFFu;

        if (!limits_.emit_ib1_preamble) {
            return NM_EMIT_OK;
        }

        // Match Mesa 6faf5977 tu_init_hw<A8XX> + TurnipMetal preemption invariants:
        // 1. Word 0 MUST be CP_THREAD_CONTROL(BOTH) so BR & BV both run cache invalidates,
        //    static init, sysmem CCU/VPC setup, draw-state disable, and CP_BV_BR_COUNT_OPS.
        // 2. Register BR and BV BIN_PREAMBLE_AMBLE_TYPE streams and clear PREAMBLE/POSTAMBLE
        //    so L1 SKIP_SAVE_RESTORE preemption cleanly restores GMEM state on switch-back.
        // 3. Emit CP_WAIT_FOR_ME after the preamble WFI so CP never races past WFI into
        //    subsequent dispatches and starves higher-priority ring preemption.
        const uint32_t tc_both = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BOTH);
        NmEmitStatus st = emit_pkt7(CP_THREAD_CONTROL, &tc_both, 1u);
        if (st != NM_EMIT_OK) return st;

        const uint32_t set_mode0 = 0u;
        st = emit_pkt7(CP_SET_MODE, &set_mode0, 1u);
        if (st != NM_EMIT_OK) return st;

        st = emit_event(CCU_INVALIDATE_COLOR);
        if (st != NM_EMIT_OK) return st;
        st = emit_event(CCU_INVALIDATE_DEPTH);
        if (st != NM_EMIT_OK) return st;
        st = emit_event(LRZ_CACHE_INVALIDATE);
        if (st != NM_EMIT_OK) return st;
        st = emit_event(CACHE_INVALIDATE7);
        if (st != NM_EMIT_OK) return st;

        st = emit_a830_static_regs(nm_pm4_get_border_color_base(), /*include_hw_rp_regs=*/true);
        if (st != NM_EMIT_OK) return st;
        static_3d_init_done_ = true;

        const auto rb_ccu = RB_CCU_CACHE_CNTL(
            A8XX,
            .depth_cache_size = CCU_CACHE_SIZE_FULL,
            .depth_offset = kSysmemCcuDepthOffset,
            .color_cache_size = CCU_CACHE_SIZE_FULL,
            .color_offset = kSysmemCcuColorOffset,
        );
        static_assert(
            RB_CCU_CACHE_CNTL(A8XX, .depth_cache_size = CCU_CACHE_SIZE_FULL,
                              .depth_offset = kSysmemCcuDepthOffset,
                              .color_cache_size = CCU_CACHE_SIZE_FULL,
                              .color_offset = kSysmemCcuColorOffset)
                .value == kSysmemRbCcuCacheCntl,
            "A830 sysmem RB_CCU_CACHE_CNTL must match 0x087009F0");
        st = emit_reg32(rb_ccu);
        if (st != NM_EMIT_OK) return st;
        st = emit_a830_vpc_gmem_buffers_inline(false);
        if (st != NM_EMIT_OK) return st;

        st = emit_disable_all_draw_states();
        if (st != NM_EMIT_OK) return st;
        // Single WFI + WFM drains all 4 cache invalidates, SP_CS_BINDLESS_INVALIDATE, and static
        // register init on BOTH threads while keeping CP preemption latency bounded.
        st = emit_wfi();
        if (st != NM_EMIT_OK) return st;
        st = emit_pkt7(CP_WAIT_FOR_ME, nullptr, 0u);
        if (st != NM_EMIT_OK) return st;

        const uint32_t bv_br_ops[2] = {
            CP_BV_BR_COUNT_OPS_0_OP(PIPE_SET_BR_OFFSET),
            1u,
        };
        st = emit_pkt7(CP_BV_BR_COUNT_OPS, bv_br_ops, 2u);
        if (st != NM_EMIT_OK) return st;

        const uint32_t tc_br =
            CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
            CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE;
        st = emit_pkt7(CP_THREAD_CONTROL, &tc_br, 1u);
        if (st != NM_EMIT_OK) return st;

        const bool has_br_amble =
            limits_.a830_bin_preamble_br_va != 0ULL && limits_.a830_bin_preamble_br_dwords > 0u;
        const uint32_t br_amble[3] = {
            has_br_amble ? static_cast<uint32_t>(limits_.a830_bin_preamble_br_va & 0xFFFFFFFFu) : 0u,
            has_br_amble ? static_cast<uint32_t>((limits_.a830_bin_preamble_br_va >> 32u) & 0xFFFFFFFFu) : 0u,
            CP_SET_AMBLE_2_DWORDS(has_br_amble ? limits_.a830_bin_preamble_br_dwords : 0u) |
                CP_SET_AMBLE_2_TYPE(BIN_PREAMBLE_AMBLE_TYPE),
        };
        st = emit_pkt7(CP_SET_AMBLE, br_amble, 3u);
        if (st != NM_EMIT_OK) return st;

        const uint32_t tc_bv = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BV);
        st = emit_pkt7(CP_THREAD_CONTROL, &tc_bv, 1u);
        if (st != NM_EMIT_OK) return st;

        const bool has_bv_amble =
            limits_.a830_bin_preamble_bv_va != 0ULL && limits_.a830_bin_preamble_bv_dwords > 0u;
        const uint32_t bv_amble[3] = {
            has_bv_amble ? static_cast<uint32_t>(limits_.a830_bin_preamble_bv_va & 0xFFFFFFFFu) : 0u,
            has_bv_amble ? static_cast<uint32_t>((limits_.a830_bin_preamble_bv_va >> 32u) & 0xFFFFFFFFu) : 0u,
            CP_SET_AMBLE_2_DWORDS(has_bv_amble ? limits_.a830_bin_preamble_bv_dwords : 0u) |
                CP_SET_AMBLE_2_TYPE(BIN_PREAMBLE_AMBLE_TYPE),
        };
        st = emit_pkt7(CP_SET_AMBLE, bv_amble, 3u);
        if (st != NM_EMIT_OK) return st;

        st = emit_pkt7(CP_THREAD_CONTROL, &tc_both, 1u);
        if (st != NM_EMIT_OK) return st;

        const uint32_t clr_pre[3] = {0u, 0u, CP_SET_AMBLE_2_TYPE(PREAMBLE_AMBLE_TYPE)};
        st = emit_pkt7(CP_SET_AMBLE, clr_pre, 3u);
        if (st != NM_EMIT_OK) return st;
        const uint32_t clr_post[3] = {0u, 0u, CP_SET_AMBLE_2_TYPE(POSTAMBLE_AMBLE_TYPE)};
        st = emit_pkt7(CP_SET_AMBLE, clr_post, 3u);
        if (st != NM_EMIT_OK) return st;

        st = emit_pkt7(CP_THREAD_CONTROL, &tc_br, 1u);
        if (st != NM_EMIT_OK) return st;

        if (is_continuation && compute_state_.valid) {
            if (compute_state_.shader_token.id != 0ULL) {
                st = add_bo_ref(compute_state_.shader_token);
                if (st != NM_EMIT_OK) return st;
            }
            if (compute_state_.pvtmem_token.id != 0ULL) {
                st = add_bo_ref(compute_state_.pvtmem_token);
                if (st != NM_EMIT_OK) return st;
            }
            st = emit_compute_pipeline_state(compute_state_);
            if (st != NM_EMIT_OK) return st;
            for (uint32_t slot = 0u; slot < 8u; ++slot) {
                if (compute_state_.bindless_va[slot] != 0ULL) {
                    if (compute_state_.bindless_tokens[slot].id != 0ULL) {
                        st = add_bo_ref(compute_state_.bindless_tokens[slot]);
                        if (st != NM_EMIT_OK) return st;
                    }
                    st = emit_compute_bindless(slot, compute_state_.bindless_va[slot]);
                    if (st != NM_EMIT_OK) return st;
                }
            }
        }
        return NM_EMIT_OK;
    }

    NmEmitStatus close_current_segment(bool emit_post_barrier, bool is_final) {
        if (!segment_open_) return NM_EMIT_OK;
        if (emit_post_barrier &&
            (dirty_ccu_ || dirty_ccu_depth_ || dirty_blit_ || dirty_uche_ || dirty_cp_mem_ || !is_final)) {
            NmEmitStatus st = emit_barrier(
                dirty_uche_ || !is_final,
                !is_final,
                dirty_ccu_ || dirty_ccu_depth_ || dirty_blit_ || !is_final,
                dirty_ccu_depth_ || !is_final);
            if (st != NM_EMIT_OK) return st;
            batch_.segments.back().flags |= NM_IB_SEG_HAS_POST_BARRIER;
        }
        segment_open_ = false;
        return NM_EMIT_OK;
    }

    IbLimits limits_;
    SegmentedBatch owned_batch_;
    SegmentedBatch &batch_;
    TokenIndex bo_index_;
    PersistentComputeState compute_state_;
    uint32_t active_pass_id_ = 0u;
    bool pass_unsplittable_ = false;
    bool segment_open_ = false;
    bool static_3d_init_done_ = false;
    bool dirty_ccu_ = false;
    bool dirty_ccu_depth_ = false;
    bool dirty_blit_ = false;
    bool dirty_uche_ = false;
    bool dirty_cp_mem_ = false;
    bool stale_ccu_color_read_ = false;
    bool stale_ccu_depth_read_ = false;
    bool stale_uche_read_ = false;
    bool has_prior_work_ = false;
    bool pass_has_depth_ = false;
    bool pass_has_uav_write_ = false;
    bool sysmem_fast_chain_ = false;
    uint32_t sysmem_fast_gras_sc_ = 0u;
    uint8_t sysmem_mrt_dirty_mask_ = 0xFFu;
};

} // namespace nm::pm4::a830
