// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "NMV2IndirectCommandBuffer.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

// =============================================================================
// Device-scoped ICB PSO Record Arena & Built-in GPU Compiler Kernel Cache
// =============================================================================

namespace {

struct NMV2IcbRegisteredPso {
    uint64_t handle = 0ULL;
    uint32_t slotIndex = 0u;
    BOOL isCompute = NO;
    NmV2ResourceInfo shaderRes[4]{};
    uint32_t shaderResCount = 0u;
};

struct NMV2IcbDeviceContext {
    std::mutex mu;
    id<MTLBuffer> psoArena = nil; // 4 MiB UMA BO: kNMV2IcbPsoMaxSlots x 4096B
    NmV2ResourceInfo psoArenaRes{};
    std::vector<uint32_t> freeSlots;
    std::unordered_map<uint64_t, NMV2IcbRegisteredPso> psos;
    id<MTLComputePipelineState> compileComputeIb2Pso = nil;
    id<MTLComputePipelineState> compileRenderIb2Pso = nil;
    BOOL compileAttempted = NO;
    BOOL tplValid = NO;
    NmA830IcbPm4Template pm4Tpl{};
};

static std::mutex g_icbDevMu;
static std::unordered_map<void *, NMV2IcbDeviceContext *> g_icbDevMap;

static NMV2IcbDeviceContext *icb_get_dev_ctx(id<MTLDevice> device, BOOL create) {
    if (!device) return nullptr;
    void *key = (__bridge void *)device;
    std::lock_guard<std::mutex> g(g_icbDevMu);
    auto it = g_icbDevMap.find(key);
    if (it != g_icbDevMap.end()) return it->second;
    if (!create) return nullptr;
    auto *ctx = new NMV2IcbDeviceContext();
    // Reserve slot 0 so valid PSO handles are strictly > psoArenaBaseVa.
    ctx->freeSlots.reserve(kNMV2IcbPsoMaxSlots - 1u);
    for (uint32_t s = kNMV2IcbPsoMaxSlots - 1u; s >= 1u; --s) {
        ctx->freeSlots.push_back(s);
    }
    g_icbDevMap[key] = ctx;
    return ctx;
}

static BOOL icb_force_gpu_path(void) {
    static const BOOL sForce = []() -> BOOL {
        const char *e = getenv("NM_V2_FORCE_GPU_ICB");
        return (e && e[0] != '\0' && e[0] != '0') ? YES : NO;
    }();
    return sForce;
}

static BOOL icb_ensure_pso_arena_locked(id<MTLDevice> device, NMV2IcbDeviceContext *ctx) {
    if (ctx->psoArena) return YES;
    const NSUInteger totalBytes = (NSUInteger)kNMV2IcbPsoMaxSlots * (NSUInteger)kNMV2IcbPsoSlotBytes;
    id<MTLBuffer> buf = nmv2_icb_alloc_shared_buffer(device, totalBytes);
    if (!buf) return NO;
    NmV2ResourceInfo info{};
    if (!nmv2_icb_get_buffer_res_info(buf, &info) || info.gpu_va == 0ULL) return NO;
    memset(buf.contents, 0, totalBytes);
    ctx->psoArena = buf;
    ctx->psoArenaRes = info;
    return YES;
}

static BOOL icb_ensure_pm4_tpl_locked(NMV2IcbDeviceContext *ctx) {
    if (ctx->tplValid) return YES;
    if (nm_pm4_a830_fill_icb_pm4_template(&ctx->pm4Tpl) != NM_EMIT_OK) return NO;
    ctx->tplValid = YES;
    return YES;
}

// Uniform parameter blocks shared bit-exact with the embedded MSL 3.0 IB2 compiler kernels.
struct NMV2IcbCompileComputeParams {
    NmA830IcbPm4Template tpl;
    uint64_t parentVaTable[32];
    uint32_t parentTgLens[32];
    uint32_t defaultDynTgSlots[32];
    uint64_t scratchBaseVa;
    uint64_t psoArenaBaseVa;
    uint32_t psoArenaBytes;
    uint32_t descSliceBytes;
    uint32_t parentDescDwords;
    uint32_t ib2TotalWords;
    uint32_t rangeLoc;
    uint32_t rangeLen;
    uint32_t useIndirectRange;
    uint32_t inheritPso;
    uint32_t inheritBufs;
    uint32_t defaultDpVec4;
    uint32_t defaultSubgroupSize;
    uint32_t defaultStaticSharedBytes;
    uint32_t defaultConstlenVec4s;
    uint32_t defaultDynTgSlotCount;
    uint32_t maxCommands;
    uint32_t reserved0;
};

struct NMV2IcbCompileRenderParams {
    NmA830IcbPm4Template tpl;
    uint64_t parentVsVaTable[32];
    uint64_t parentFsVaTable[32];
    uint32_t defaultVfdMetalSlot[16];
    uint32_t defaultVfdDefaultStride[16];
    uint64_t scratchBaseVa;
    uint64_t psoArenaBaseVa;
    uint32_t psoArenaBytes;
    uint32_t vsDescSliceBytes;
    uint32_t fsDescSliceBytes;
    uint32_t parentVsDescDwords;
    uint32_t parentFsDescDwords;
    uint32_t ib2TotalWords;
    uint32_t rangeLoc;
    uint32_t rangeLen;
    uint32_t useIndirectRange;
    uint32_t inheritPso;
    uint32_t inheritBufs;
    uint32_t defaultVsDpOffset;
    uint32_t defaultVsDpDwords;
    uint32_t defaultFlags;
    uint32_t defaultVfdBindingCount;
    uint32_t maxCommands;
    uint32_t reserved0;
};

// Pure standard MSL 3.0 GPU ICB-to-IB2 PM4 translator kernels (zero hardcoded A830 registers).
static NSString *const kNMV2IcbCompilerMSL = @R"MSL(
#include <metal_stdlib>
using namespace metal;

struct Pm4Tpl {
    uint pkt7_nop_prefix;
    uint pkt7_wfi_hdr;
    uint pkt7_set_marker_hdr;
    uint marker_compute_val;
    uint pkt7_exec_cs_hdr;
    uint pkt7_ls6_cs_const_hdr[4];
    uint pkt7_load_state6_geom_7;
    uint ls6_cs_const_w0_base[4];
    uint ls6_vs_const_w0_base;
    uint pkt4_cs_bl0_hdr;
    uint cs_bl_desc_size_lo;
    uint pkt4_cs_bl_inv_hdr;
    uint pkt4_gfx_bl0_hdr;
    uint pkt4_gfx_bl1_hdr;
    uint gfx_bl_desc_size_lo;
    uint pkt4_gfx_bl_inv_hdr;
    uint pkt4_cs_ndrange0_hdr;
    uint cs_ndrange0_kdim3;
    uint pkt4_cs_ndrange7_hdr;
    uint pkt4_vfd_idx_off_hdr;
    uint pkt4_vfd_inst_off_hdr;
    uint pkt4_pc_cntl_hdr;
    uint pkt4_vpc_pc_cntl_hdr;
    uint pkt4_pc_restart_idx_hdr;
    uint pc_cntl_pr_en;
    uint pc_cntl_pr_dis;
    uint vpc_pc_cntl_pr_en;
    uint vpc_pc_cntl_pr_dis;
    uint pkt7_draw_auto_hdr;
    uint pkt7_draw_idx_hdr;
    uint draw_w0_auto[5];
    uint draw_w0_idx16[5];
    uint draw_w0_idx32[5];
    uint ubo1_size_384;
    uint pkt4_vfd_vb_hdr[16];
    uint cs_barrier_word_count;
    uint cs_barrier_words[16];
};

struct CompileComputeParams {
    Pm4Tpl tpl;
    ulong parentVaTable[32];
    uint parentTgLens[32];
    uint defaultDynTgSlots[32];
    ulong scratchBaseVa;
    ulong psoArenaBaseVa;
    uint psoArenaBytes;
    uint descSliceBytes;
    uint parentDescDwords;
    uint ib2TotalWords;
    uint rangeLoc;
    uint rangeLen;
    uint useIndirectRange;
    uint inheritPso;
    uint inheritBufs;
    uint defaultDpVec4;
    uint defaultSubgroupSize;
    uint defaultStaticSharedBytes;
    uint defaultConstlenVec4s;
    uint defaultDynTgSlotCount;
    uint maxCommands;
    uint reserved0;
};

struct CompileRenderParams {
    Pm4Tpl tpl;
    ulong parentVsVaTable[32];
    ulong parentFsVaTable[32];
    uint defaultVfdMetalSlot[16];
    uint defaultVfdDefaultStride[16];
    ulong scratchBaseVa;
    ulong psoArenaBaseVa;
    uint psoArenaBytes;
    uint vsDescSliceBytes;
    uint fsDescSliceBytes;
    uint parentVsDescDwords;
    uint parentFsDescDwords;
    uint ib2TotalWords;
    uint rangeLoc;
    uint rangeLen;
    uint useIndirectRange;
    uint inheritPso;
    uint inheritBufs;
    uint defaultVsDpOffset;
    uint defaultVsDpDwords;
    uint defaultFlags;
    uint defaultVfdBindingCount;
    uint maxCommands;
    uint reserved0;
};

static inline uint make_nop_hdr(uint nopPrefix, uint payloadCnt) {
    uint c = payloadCnt & 0x7FFFu;
    uint oddParity = (~popcount(c)) & 1u;
    return nopPrefix | c | (oddParity << 15u);
}

static inline void pad_ib2_tail(device uint *ib2Out, uint w, uint totalWords, uint nopPrefix) {
    while (w < totalWords) {
        uint rem = totalWords - w;
        uint cnt = (rem - 1u < 0x3FFFu) ? (rem - 1u) : 0x3FFFu;
        ib2Out[w] = make_nop_hdr(nopPrefix, cnt);
        w += 1u + cnt;
    }
}

static inline void emit_w(device uint *ib2Out, thread uint &w, uint cap, uint v) {
    if (w < cap) {
        ib2Out[w] = v;
        w += 1u;
    }
}

kernel void nmv2_icb_compile_compute_ib2(
    device const uint *icbRaw          [[buffer(0)]],
    device uint       *ib2Out          [[buffer(1)]],
    device uint       *scratchOut      [[buffer(2)]],
    device const uint *parentDescSlice [[buffer(3)]],
    device const uint *indirectRange   [[buffer(4)]],
    constant CompileComputeParams &p   [[buffer(5)]],
    device const uint *psoArena        [[buffer(6)]],
    uint tid                           [[thread_position_in_grid]])
{
    if (tid != 0u) return;

    uint w = 0u;
    uint cap = p.ib2TotalWords;
    uint hdrMax = icbRaw[1];
    uint maxCmds = (hdrMax < p.maxCommands) ? hdrMax : p.maxCommands;

    uint loc = p.useIndirectRange ? indirectRange[0] : p.rangeLoc;
    uint len = p.useIndirectRange ? indirectRange[1] : p.rangeLen;
    if (loc > maxCmds) {
        loc = maxCmds;
        len = 0u;
    }
    if (len > maxCmds - loc) {
        len = maxCmds - loc;
    }

    ulong curPsoHandle = 0ul;
    uint dpVec4 = p.defaultDpVec4;
    uint sgSize = p.defaultSubgroupSize ? p.defaultSubgroupSize : 64u;
    uint staticShared = p.defaultStaticSharedBytes;
    uint constlenVec4s = p.defaultConstlenVec4s;
    uint dynTgCount = p.defaultDynTgSlotCount;
    uint dynTgSlots[32];
    for (uint i = 0u; i < 32u; ++i) dynTgSlots[i] = p.defaultDynTgSlots[i];

    // Per-slot scratch layout (64B-aligned): 384B vaTable (96 dw) + descSliceBytes
    uint perSlotScratchBytes = 384u + p.descSliceBytes;
    uint perSlotScratchDw = perSlotScratchBytes >> 2u;
    uint descSliceDw = p.descSliceBytes >> 2u;

    for (uint k = 0u; k < len; ++k) {
        uint slotIdx = loc + k;
        uint sbase = 16u + (slotIdx << 8u); // 64B header + slotIdx * 1024B
        uint cmdKind = icbRaw[sbase + 0u];
        if (cmdKind != 3u && cmdKind != 4u) continue;

        uint flags = icbRaw[sbase + 1u];
        uint gx = icbRaw[sbase + 4u];
        uint gy = icbRaw[sbase + 5u];
        uint gz = icbRaw[sbase + 6u];
        uint lx = icbRaw[sbase + 8u];
        uint ly = icbRaw[sbase + 9u];
        uint lz = icbRaw[sbase + 10u];
        if (gx == 0u || gy == 0u || gz == 0u || lx == 0u || ly == 0u || lz == 0u) continue;
        if (lx > 1024u || ly > 1024u || lz > 64u || lx * ly * lz > 1024u) continue;

        uint disGx = gx, disGy = gy, disGz = gz;
        uint llx = lx, lly = ly, llz = lz;
        uint nuX = 0u, nuY = 0u, nuZ = 0u;
        if (cmdKind == 4u) {
            disGx = (gx + lx - 1u) / lx;
            disGy = (gy + ly - 1u) / ly;
            disGz = (gz + lz - 1u) / lz;
            llx = ((gx - 1u) % lx) + 1u;
            lly = ((gy - 1u) % ly) + 1u;
            llz = ((gz - 1u) % lz) + 1u;
            nuX = gx;
            nuY = gy;
            nuZ = gz;
        }
        uint gsx = (disGx - 1u) * lx + llx;
        uint gsy = (disGy - 1u) * ly + lly;
        uint gsz = (disGz - 1u) * lz + llz;

        // 1. Optional intra-ICB compute memory barrier (set_barrier).
        if ((flags & 2u) != 0u) {
            uint bcnt = p.tpl.cs_barrier_word_count;
            if (bcnt > 16u) bcnt = 16u;
            for (uint bi = 0u; bi < bcnt; ++bi) {
                emit_w(ib2Out, w, cap, p.tpl.cs_barrier_words[bi]);
            }
        }

        // 2. Optional per-command Compute PSO switch (!inheritPipelineState).
        if (p.inheritPso == 0u) {
            if ((flags & 1u) == 0u) continue;
            ulong psoH = ulong(icbRaw[sbase + 2u]) | (ulong(icbRaw[sbase + 3u]) << 32u);
            if (psoH == 0ul) continue;
            if (psoH != curPsoHandle) {
                if (psoH < p.psoArenaBaseVa) continue;
                ulong delta = psoH - p.psoArenaBaseVa;
                if (delta >= ulong(p.psoArenaBytes) || (delta & 4095ul) != 0ul) continue;
                uint rbase = uint(delta >> 2u);
                if (psoArena[rbase + 0u] != 0x4E4D4350u) continue;
                uint pm4Cnt = psoArena[rbase + 1u];
                if (pm4Cnt > 984u) pm4Cnt = 984u;
                for (uint pi = 0u; pi < pm4Cnt; ++pi) {
                    emit_w(ib2Out, w, cap, psoArena[rbase + 40u + pi]);
                }
                curPsoHandle = psoH;
                dpVec4 = psoArena[rbase + 2u];
                sgSize = psoArena[rbase + 3u] ? psoArena[rbase + 3u] : 64u;
                staticShared = psoArena[rbase + 4u];
                constlenVec4s = psoArena[rbase + 5u];
                dynTgCount = psoArena[rbase + 6u];
                if (dynTgCount > 32u) dynTgCount = 32u;
                for (uint ti = 0u; ti < dynTgCount; ++ti) {
                    dynTgSlots[ti] = psoArena[rbase + 8u + ti];
                }
            }
        }

        // 3. Build per-slot vaTable + bindless descriptor slice (slot 31 = vaTable UBO).
        uint kbufMask = icbRaw[sbase + 11u];
        uint ktgMask = icbRaw[sbase + 12u];
        if (k == 0u || p.inheritBufs == 0u || p.inheritPso == 0u || ktgMask != 0u) {
            uint scDw = k * perSlotScratchDw;
            ulong vaTblGpuVa = p.scratchBaseVa + ulong(k) * ulong(perSlotScratchBytes);
            ulong descGpuVa = vaTblGpuVa + 384ul;
            uint descDw = scDw + 96u;

            for (uint s = 0u; s < 31u; ++s) {
                ulong va = p.parentVaTable[s];
                if (p.inheritBufs == 0u && ((kbufMask >> s) & 1u) != 0u) {
                    uint off = sbase + 24u + s * 2u;
                    va = ulong(icbRaw[off]) | (ulong(icbRaw[off + 1u]) << 32u);
                }
                scratchOut[scDw + s * 2u] = uint(va & 0xFFFFFFFFul);
                scratchOut[scDw + s * 2u + 1u] = uint(va >> 32u);
            }
            scratchOut[scDw + 62u] = 0u;
            scratchOut[scDw + 63u] = 0u;

            // Compute dynamic threadgroup memory offsets into vaTable.dynTgBases[ordinal].
            for (uint s = 0u; s < 32u; ++s) scratchOut[scDw + 64u + s] = 0u;
            uint tgOff = (staticShared + 15u) & ~15u;
            for (uint ti = 0u; ti < dynTgCount; ++ti) {
                uint slot = dynTgSlots[ti];
                if (slot < 31u) {
                    uint tlen = (((ktgMask >> slot) & 1u) != 0u)
                        ? icbRaw[sbase + 88u + slot]
                        : p.parentTgLens[slot];
                    scratchOut[scDw + 64u + ti] = tgOff;
                    tgOff = (tgOff + tlen + 15u) & ~15u;
                }
            }

            // Copy parent bindless slice (preserving textures/samplers/inline samplers) and patch slot 31.
            uint copyDw = (p.parentDescDwords < descSliceDw) ? p.parentDescDwords : descSliceDw;
            for (uint di = 0u; di < copyDw; ++di) {
                scratchOut[descDw + di] = parentDescSlice[di];
            }
            uint slot31 = descDw + 31u * 16u;
            scratchOut[slot31 + 0u] = uint(vaTblGpuVa & 0xFFFFFFFFul);
            scratchOut[slot31 + 1u] = (uint(vaTblGpuVa >> 32u) & 0x1FFFFu) | p.tpl.ubo1_size_384;
            for (uint zi = 2u; zi < 16u; ++zi) scratchOut[slot31 + zi] = 0u;

            emit_w(ib2Out, w, cap, p.tpl.pkt4_cs_bl0_hdr);
            emit_w(ib2Out, w, cap, uint(descGpuVa & 0xFFFFFFFFul) | p.tpl.cs_bl_desc_size_lo);
            emit_w(ib2Out, w, cap, uint(descGpuVa >> 32u));
            emit_w(ib2Out, w, cap, p.tpl.pkt4_cs_bl_inv_hdr);
            emit_w(ib2Out, w, cap, 1u);
        }

        // 4. Upload compute driver params (num_workgroups, non-uniform grid, local_size, subgroup_size).
        if (dpVec4 != 0xFFFFFFFFu && dpVec4 < 512u) {
            uint sgShift = (sgSize >= 128u) ? 7u : 6u;
            uint alignedCl = (constlenVec4s + 3u) & ~3u;
            uint sendVec4 = (alignedCl > dpVec4) ? min(alignedCl - dpVec4, 4u) : 4u;
            if (sendVec4 >= 1u) {
                uint dpData[16] = {
                    disGx, disGy, disGz, 3u,
                    nuX,   nuY,   nuZ,   sgSize,
                    lx,    ly,    lz,    sgShift,
                    0u,    0u,    0u,    0u
                };
                emit_w(ib2Out, w, cap, p.tpl.pkt7_ls6_cs_const_hdr[sendVec4 - 1u]);
                emit_w(ib2Out, w, cap, p.tpl.ls6_cs_const_w0_base[sendVec4 - 1u] | (dpVec4 & 0x3FFFu));
                emit_w(ib2Out, w, cap, 0u);
                emit_w(ib2Out, w, cap, 0u);
                uint dwCnt = sendVec4 * 4u;
                for (uint dwi = 0u; dwi < dwCnt; ++dwi) {
                    emit_w(ib2Out, w, cap, dpData[dwi]);
                }
            }
        }

        // 5. Emit RM6_COMPUTE marker + SP_CS_NDRANGE_0..7 + CP_EXEC_CS.
        emit_w(ib2Out, w, cap, p.tpl.pkt7_set_marker_hdr);
        emit_w(ib2Out, w, cap, p.tpl.marker_compute_val);

        uint nd0 = p.tpl.cs_ndrange0_kdim3 |
                   (((lx - 1u) & 0x3FFu) << 2u) |
                   (((ly - 1u) & 0x3FFu) << 12u) |
                   (((lz - 1u) & 0x3FFu) << 22u);
        emit_w(ib2Out, w, cap, p.tpl.pkt4_cs_ndrange0_hdr);
        emit_w(ib2Out, w, cap, nd0);
        emit_w(ib2Out, w, cap, gsx);
        emit_w(ib2Out, w, cap, 0u);
        emit_w(ib2Out, w, cap, gsy);
        emit_w(ib2Out, w, cap, 0u);
        emit_w(ib2Out, w, cap, gsz);
        emit_w(ib2Out, w, cap, 0u);

        uint nd7 = (((llx - 1u) & 0x3FFu) << 2u) |
                   (((lly - 1u) & 0x3FFu) << 12u) |
                   (((llz - 1u) & 0x3FFu) << 22u);
        emit_w(ib2Out, w, cap, p.tpl.pkt4_cs_ndrange7_hdr);
        emit_w(ib2Out, w, cap, nd7);

        emit_w(ib2Out, w, cap, p.tpl.pkt7_exec_cs_hdr);
        emit_w(ib2Out, w, cap, 0u);
        emit_w(ib2Out, w, cap, disGx);
        emit_w(ib2Out, w, cap, disGy);
        emit_w(ib2Out, w, cap, disGz);
    }

    pad_ib2_tail(ib2Out, w, cap, p.tpl.pkt7_nop_prefix);
}

kernel void nmv2_icb_compile_render_ib2(
    device const uint *icbRaw            [[buffer(0)]],
    device uint       *ib2Out            [[buffer(1)]],
    device uint       *scratchOut        [[buffer(2)]],
    device const uint *parentVsDescSlice [[buffer(3)]],
    device const uint *parentFsDescSlice [[buffer(4)]],
    device const uint *indirectRange     [[buffer(5)]],
    constant CompileRenderParams &p      [[buffer(6)]],
    device const uint *psoArena          [[buffer(7)]],
    uint tid                             [[thread_position_in_grid]])
{
    if (tid != 0u) return;

    uint w = 0u;
    uint cap = p.ib2TotalWords;
    uint hdrMax = icbRaw[1];
    uint maxCmds = (hdrMax < p.maxCommands) ? hdrMax : p.maxCommands;

    uint loc = p.useIndirectRange ? indirectRange[0] : p.rangeLoc;
    uint len = p.useIndirectRange ? indirectRange[1] : p.rangeLen;
    if (loc > maxCmds) {
        loc = maxCmds;
        len = 0u;
    }
    if (len > maxCmds - loc) {
        len = maxCmds - loc;
    }

    ulong curPsoHandle = 0ul;
    uint vsDpOff = p.defaultVsDpOffset;
    uint vsDpDwords = p.defaultVsDpDwords;
    uint psoFlags = p.defaultFlags;
    uint vfdCount = p.defaultVfdBindingCount;
    uint vfdSlots[16];
    uint vfdStrides[16];
    for (uint i = 0u; i < 16u; ++i) {
        vfdSlots[i] = p.defaultVfdMetalSlot[i];
        vfdStrides[i] = p.defaultVfdDefaultStride[i];
    }

    // Per-slot scratch layout (64B-aligned):
    //   VS vaTable (384B) + VS descSlice + FS vaTable (384B) + FS descSlice
    uint perSlotScratchBytes = 384u + p.vsDescSliceBytes + 384u + p.fsDescSliceBytes;
    uint perSlotScratchDw = perSlotScratchBytes >> 2u;
    uint vsDescDw = p.vsDescSliceBytes >> 2u;
    uint fsDescDw = p.fsDescSliceBytes >> 2u;

    for (uint k = 0u; k < len; ++k) {
        uint slotIdx = loc + k;
        uint sbase = 16u + (slotIdx << 8u);
        uint cmdKind = icbRaw[sbase + 0u];
        if (cmdKind != 1u && cmdKind != 2u) continue;

        uint primType = icbRaw[sbase + 1u];
        if (primType >= 5u) continue;
        uint idxType = icbRaw[sbase + 2u];
        uint flags = icbRaw[sbase + 3u];
        uint vstartOrBvtx = icbRaw[sbase + 6u];
        uint count = icbRaw[sbase + 7u];
        uint instCount = icbRaw[sbase + 8u];
        uint baseInst = icbRaw[sbase + 9u];
        ulong idxBufVa = ulong(icbRaw[sbase + 10u]) | (ulong(icbRaw[sbase + 11u]) << 32u);
        if (count == 0u || instCount == 0u) continue;
        if (cmdKind == 2u && idxBufVa == 0ul) continue;

        // 1. Optional per-command Render PSO switch (!inheritPipelineState).
        if (p.inheritPso == 0u) {
            if ((flags & 1u) == 0u) continue;
            ulong psoH = ulong(icbRaw[sbase + 4u]) | (ulong(icbRaw[sbase + 5u]) << 32u);
            if (psoH == 0ul) continue;
            if (psoH != curPsoHandle) {
                if (psoH < p.psoArenaBaseVa) continue;
                ulong delta = psoH - p.psoArenaBaseVa;
                if (delta >= ulong(p.psoArenaBytes) || (delta & 4095ul) != 0ul) continue;
                uint rbase = uint(delta >> 2u);
                if (psoArena[rbase + 0u] != 0x4E4D5250u) continue;
                uint pm4Cnt = psoArena[rbase + 1u];
                if (pm4Cnt > 984u) pm4Cnt = 984u;
                for (uint pi = 0u; pi < pm4Cnt; ++pi) {
                    emit_w(ib2Out, w, cap, psoArena[rbase + 40u + pi]);
                }
                curPsoHandle = psoH;
                vsDpOff = psoArena[rbase + 2u];
                vsDpDwords = psoArena[rbase + 3u];
                psoFlags = psoArena[rbase + 4u];
                vfdCount = psoArena[rbase + 5u];
                if (vfdCount > 16u) vfdCount = 16u;
                for (uint vi = 0u; vi < vfdCount; ++vi) {
                    vfdSlots[vi] = psoArena[rbase + 8u + vi];
                    vfdStrides[vi] = psoArena[rbase + 24u + vi];
                }
            }
        }

        // 2. Per-command VS/FS vaTables, bindless descriptor slices, and VFD vertex buffers.
        uint vbufMask = icbRaw[sbase + 12u];
        uint fbufMask = icbRaw[sbase + 13u];
        uint strideMask = icbRaw[sbase + 22u];
        if (k == 0u || p.inheritBufs == 0u || p.inheritPso == 0u) {
            uint scDw = k * perSlotScratchDw;
            ulong vsVaTblGpuVa = p.scratchBaseVa + ulong(k) * ulong(perSlotScratchBytes);
            ulong vsDescGpuVa = vsVaTblGpuVa + 384ul;
            ulong fsVaTblGpuVa = vsDescGpuVa + ulong(p.vsDescSliceBytes);
            ulong fsDescGpuVa = fsVaTblGpuVa + 384ul;

            uint vsVaDw = scDw;
            uint vsSliceDwOff = scDw + 96u;
            uint fsVaDw = vsSliceDwOff + vsDescDw;
            uint fsSliceDwOff = fsVaDw + 96u;

            ulong effVsVa[31];
            for (uint s = 0u; s < 31u; ++s) {
                ulong va = p.parentVsVaTable[s];
                if (p.inheritBufs == 0u && ((vbufMask >> s) & 1u) != 0u) {
                    uint off = sbase + 24u + s * 2u; // +96B
                    va = ulong(icbRaw[off]) | (ulong(icbRaw[off + 1u]) << 32u);
                }
                effVsVa[s] = va;
                scratchOut[vsVaDw + s * 2u] = uint(va & 0xFFFFFFFFul);
                scratchOut[vsVaDw + s * 2u + 1u] = uint(va >> 32u);
            }
            for (uint zi = 62u; zi < 96u; ++zi) scratchOut[vsVaDw + zi] = 0u;

            for (uint s = 0u; s < 31u; ++s) {
                ulong va = p.parentFsVaTable[s];
                if (p.inheritBufs == 0u && ((fbufMask >> s) & 1u) != 0u) {
                    uint off = sbase + 88u + s * 2u; // +352B
                    va = ulong(icbRaw[off]) | (ulong(icbRaw[off + 1u]) << 32u);
                }
                scratchOut[fsVaDw + s * 2u] = uint(va & 0xFFFFFFFFul);
                scratchOut[fsVaDw + s * 2u + 1u] = uint(va >> 32u);
            }
            for (uint zi = 62u; zi < 96u; ++zi) scratchOut[fsVaDw + zi] = 0u;

            uint copyVs = (p.parentVsDescDwords < vsDescDw) ? p.parentVsDescDwords : vsDescDw;
            for (uint di = 0u; di < copyVs; ++di) {
                scratchOut[vsSliceDwOff + di] = parentVsDescSlice[di];
            }
            uint vsSlot31 = vsSliceDwOff + 31u * 16u;
            scratchOut[vsSlot31 + 0u] = uint(vsVaTblGpuVa & 0xFFFFFFFFul);
            scratchOut[vsSlot31 + 1u] = (uint(vsVaTblGpuVa >> 32u) & 0x1FFFFu) | p.tpl.ubo1_size_384;
            for (uint zi = 2u; zi < 16u; ++zi) scratchOut[vsSlot31 + zi] = 0u;

            uint copyFs = (p.parentFsDescDwords < fsDescDw) ? p.parentFsDescDwords : fsDescDw;
            for (uint di = 0u; di < copyFs; ++di) {
                scratchOut[fsSliceDwOff + di] = parentFsDescSlice[di];
            }
            uint fsSlot31 = fsSliceDwOff + 31u * 16u;
            scratchOut[fsSlot31 + 0u] = uint(fsVaTblGpuVa & 0xFFFFFFFFul);
            scratchOut[fsSlot31 + 1u] = (uint(fsVaTblGpuVa >> 32u) & 0x1FFFFu) | p.tpl.ubo1_size_384;
            for (uint zi = 2u; zi < 16u; ++zi) scratchOut[fsSlot31 + zi] = 0u;

            emit_w(ib2Out, w, cap, p.tpl.pkt4_gfx_bl0_hdr);
            emit_w(ib2Out, w, cap, uint(vsDescGpuVa & 0xFFFFFFFFul) | p.tpl.gfx_bl_desc_size_lo);
            emit_w(ib2Out, w, cap, uint(vsDescGpuVa >> 32u));

            emit_w(ib2Out, w, cap, p.tpl.pkt4_gfx_bl1_hdr);
            emit_w(ib2Out, w, cap, uint(fsDescGpuVa & 0xFFFFFFFFul) | p.tpl.gfx_bl_desc_size_lo);
            emit_w(ib2Out, w, cap, uint(fsDescGpuVa >> 32u));

            emit_w(ib2Out, w, cap, p.tpl.pkt4_gfx_bl_inv_hdr);
            emit_w(ib2Out, w, cap, 1u);

            // Emit VFD vertex buffer base/size/stride for [[stage_in]] streams.
            for (uint vb = 0u; vb < vfdCount; ++vb) {
                uint mslot = vfdSlots[vb];
                if (mslot >= 31u) continue;
                ulong vbVa = effVsVa[mslot];
                if (vbVa == 0ul) continue;
                uint stride = (p.inheritBufs == 0u && ((strideMask >> mslot) & 1u) != 0u)
                    ? icbRaw[sbase + 152u + mslot] // +608B
                    : vfdStrides[vb];
                emit_w(ib2Out, w, cap, p.tpl.pkt4_vfd_vb_hdr[vb]);
                emit_w(ib2Out, w, cap, uint(vbVa & 0xFFFFFFFFul));
                emit_w(ib2Out, w, cap, uint(vbVa >> 32u));
                emit_w(ib2Out, w, cap, 0x7FFFFFFFu);
                emit_w(ib2Out, w, cap, stride);
            }
        }

        // 3. Emit VFD offsets, VS driver params, primitive restart, and CP_DRAW_INDX_OFFSET.
        emit_w(ib2Out, w, cap, p.tpl.pkt4_vfd_idx_off_hdr);
        emit_w(ib2Out, w, cap, vstartOrBvtx);
        emit_w(ib2Out, w, cap, p.tpl.pkt4_vfd_inst_off_hdr);
        emit_w(ib2Out, w, cap, baseInst);

        if (vsDpDwords > 0u && vsDpOff < 512u) {
            emit_w(ib2Out, w, cap, p.tpl.pkt7_load_state6_geom_7);
            emit_w(ib2Out, w, cap, p.tpl.ls6_vs_const_w0_base | (vsDpOff & 0x3FFFu));
            emit_w(ib2Out, w, cap, 0u);
            emit_w(ib2Out, w, cap, 0u);
            emit_w(ib2Out, w, cap, 0u);
            emit_w(ib2Out, w, cap, vstartOrBvtx);
            emit_w(ib2Out, w, cap, baseInst);
            emit_w(ib2Out, w, cap, 0u);
        }

        if (cmdKind == 1u) {
            emit_w(ib2Out, w, cap, p.tpl.pkt4_pc_cntl_hdr);
            emit_w(ib2Out, w, cap, p.tpl.pc_cntl_pr_dis);
            emit_w(ib2Out, w, cap, p.tpl.pkt4_vpc_pc_cntl_hdr);
            emit_w(ib2Out, w, cap, p.tpl.vpc_pc_cntl_pr_dis);
            emit_w(ib2Out, w, cap, p.tpl.pkt7_draw_auto_hdr);
            emit_w(ib2Out, w, cap, p.tpl.draw_w0_auto[primType]);
            emit_w(ib2Out, w, cap, instCount);
            emit_w(ib2Out, w, cap, count);
        } else {
            bool isU32 = (idxType != 0u);
            emit_w(ib2Out, w, cap, p.tpl.pkt4_pc_restart_idx_hdr);
            emit_w(ib2Out, w, cap, isU32 ? 0xFFFFFFFFu : 0xFFFFu);
            emit_w(ib2Out, w, cap, p.tpl.pkt4_pc_cntl_hdr);
            emit_w(ib2Out, w, cap, p.tpl.pc_cntl_pr_en);
            emit_w(ib2Out, w, cap, p.tpl.pkt4_vpc_pc_cntl_hdr);
            emit_w(ib2Out, w, cap, p.tpl.vpc_pc_cntl_pr_en);
            emit_w(ib2Out, w, cap, p.tpl.pkt7_draw_idx_hdr);
            emit_w(ib2Out, w, cap, isU32 ? p.tpl.draw_w0_idx32[primType] : p.tpl.draw_w0_idx16[primType]);
            emit_w(ib2Out, w, cap, instCount);
            emit_w(ib2Out, w, cap, count);
            emit_w(ib2Out, w, cap, 0u);
            emit_w(ib2Out, w, cap, uint(idxBufVa & 0xFFFFFFFFul));
            emit_w(ib2Out, w, cap, uint(idxBufVa >> 32u));
            emit_w(ib2Out, w, cap, count);
        }
    }

    pad_ib2_tail(ib2Out, w, cap, p.tpl.pkt7_nop_prefix);
}
)MSL";

static BOOL icb_ensure_compiler_psos(id<MTLDevice> device,
                                     id<MTLComputePipelineState> *outCsPso,
                                     id<MTLComputePipelineState> *outGfxPso) {
#if defined(NM_V2_NO_AIR_COMPILER)
    (void)device; (void)outCsPso; (void)outGfxPso;
    return NO;
#else
    NMV2IcbDeviceContext *ctx = icb_get_dev_ctx(device, YES);
    if (!ctx) return NO;
    {
        std::lock_guard<std::mutex> g(ctx->mu);
        if (ctx->compileAttempted) {
            if (outCsPso) *outCsPso = ctx->compileComputeIb2Pso;
            if (outGfxPso) *outGfxPso = ctx->compileRenderIb2Pso;
            return (ctx->compileComputeIb2Pso != nil && ctx->compileRenderIb2Pso != nil);
        }
    }
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion3_0;
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:kNMV2IcbCompilerMSL options:opts error:&err];
    id<MTLComputePipelineState> csPso = nil;
    id<MTLComputePipelineState> gfxPso = nil;
    if (lib) {
        id<MTLFunction> fCs = [lib newFunctionWithName:@"nmv2_icb_compile_compute_ib2"];
        id<MTLFunction> fGfx = [lib newFunctionWithName:@"nmv2_icb_compile_render_ib2"];
        if (fCs) csPso = [device newComputePipelineStateWithFunction:fCs error:&err];
        if (fGfx) gfxPso = [device newComputePipelineStateWithFunction:fGfx error:&err];
    }
    std::lock_guard<std::mutex> g(ctx->mu);
    if (!ctx->compileAttempted) {
        ctx->compileComputeIb2Pso = csPso;
        ctx->compileRenderIb2Pso = gfxPso;
        ctx->compileAttempted = YES;
    }
    if (outCsPso) *outCsPso = ctx->compileComputeIb2Pso;
    if (outGfxPso) *outGfxPso = ctx->compileRenderIb2Pso;
    return (ctx->compileComputeIb2Pso != nil && ctx->compileRenderIb2Pso != nil);
#endif
}

// Per-slot CPU-side ObjC references (retained for Phase A direct replay + BO residency).
struct NMV2IcbCpuRenderRefs {
    id<MTLRenderPipelineState> pso = nil;
    id<MTLDepthStencilState> dss = nil;
    id<MTLBuffer> vbufs[31]{};
    uint64_t voffs[31]{};
    uint32_t vstrides[31]{};
    uint32_t vstrideMask = 0u;
    id<MTLBuffer> fbufs[31]{};
    uint64_t foffs[31]{};
    id<MTLBuffer> indexBuf = nil;
    uint64_t indexOff = 0ULL;
    void reset() {
        pso = nil;
        dss = nil;
        for (uint32_t i = 0u; i < 31u; ++i) {
            vbufs[i] = nil;
            voffs[i] = 0ULL;
            vstrides[i] = 0u;
            fbufs[i] = nil;
            foffs[i] = 0ULL;
        }
        vstrideMask = 0u;
        indexBuf = nil;
        indexOff = 0ULL;
    }
};

struct NMV2IcbCpuComputeRefs {
    id<MTLComputePipelineState> pso = nil;
    id<MTLBuffer> kbufs[31]{};
    uint64_t koffs[31]{};
    uint32_t kstrides[31]{};
    uint32_t kstrideMask = 0u;
    void reset() {
        pso = nil;
        for (uint32_t i = 0u; i < 31u; ++i) {
            kbufs[i] = nil;
            koffs[i] = 0ULL;
            kstrides[i] = 0u;
        }
        kstrideMask = 0u;
    }
};

static inline void append_unique_res(std::vector<NmV2ResourceInfo> &resList,
                                     std::vector<uint8_t> &wrList,
                                     const NmV2ResourceInfo &info,
                                     uint8_t isWrite) {
    if (info.token_id == 0ULL) return;
    for (size_t i = 0; i < resList.size(); ++i) {
        if (resList[i].token_id == info.token_id &&
            resList[i].token_generation == info.token_generation) {
            if (isWrite) wrList[i] = 1u;
            return;
        }
    }
    resList.push_back(info);
    wrList.push_back(isWrite);
}

} // namespace

// =============================================================================
// NMV2IndirectCommandBuffer + NMV2IndirectRenderCommand + NMV2IndirectComputeCommand
// =============================================================================

@interface NMV2IndirectCommandBuffer () {
@public
    __weak id<MTLDevice> _device;
    NSString *_label;
    MTLIndirectCommandBufferDescriptor *_descriptor;
    NSUInteger _maxCommandCount;
    MTLResourceOptions _resourceOptions;
    MTLStorageMode _storageMode;
    MTLCPUCacheMode _cpuCacheMode;
    MTLHazardTrackingMode _hazardTrackingMode;
    MTLPurgeableState _purgeableState;
    BOOL _isCompute;
    BOOL _inheritPipelineState;
    BOOL _inheritBuffers;
    BOOL _supportDynamicAttributeStride;
    NSUInteger _maxVertexBufferBindCount;
    NSUInteger _maxFragmentBufferBindCount;
    NSUInteger _maxKernelBufferBindCount;
    NSUInteger _maxKernelThreadgroupMemoryBindCount;
    id<MTLBuffer> _backingBuffer;
    NmV2ResourceInfo _backingRes;
    std::atomic<bool> _gpuDirty;
    std::mutex _cpuMu;
    std::vector<NMV2IcbCpuRenderRefs> _cpuRenderRefs;
    std::vector<NMV2IcbCpuComputeRefs> _cpuComputeRefs;
}
- (NMV2IcbRenderSlot *)_renderSlotAtIndex:(NSUInteger)index;
- (NMV2IcbComputeSlot *)_computeSlotAtIndex:(NSUInteger)index;
@end

@interface NMV2IndirectRenderCommand : NSObject <MTLIndirectRenderCommand> {
@public
    NMV2IndirectCommandBuffer *_icb;
    NSUInteger _index;
}
- (instancetype)initWithICB:(NMV2IndirectCommandBuffer *)icb index:(NSUInteger)index;
@end

@interface NMV2IndirectComputeCommand : NSObject <MTLIndirectComputeCommand> {
@public
    NMV2IndirectCommandBuffer *_icb;
    NSUInteger _index;
}
- (instancetype)initWithICB:(NMV2IndirectCommandBuffer *)icb index:(NSUInteger)index;
@end

@implementation NMV2IndirectRenderCommand
- (instancetype)initWithICB:(NMV2IndirectCommandBuffer *)icb index:(NSUInteger)index {
    self = [super init];
    if (self) {
        _icb = icb;
        _index = index;
    }
    return self;
}

- (void)reset {
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbRenderSlot *s = [_icb _renderSlotAtIndex:_index];
    if (s) memset(s, 0, sizeof(*s));
    if (_index < _icb->_cpuRenderRefs.size()) _icb->_cpuRenderRefs[_index].reset();
}

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    if (_icb->_inheritPipelineState) return;
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbRenderSlot *s = [_icb _renderSlotAtIndex:_index];
    if (!s) return;
    s->pso_handle = pipelineState ? pipelineState.gpuResourceID._impl : 0ULL;
    s->flags |= 1u;
    if (_index < _icb->_cpuRenderRefs.size()) {
        _icb->_cpuRenderRefs[_index].pso = pipelineState;
    }
}

- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_icb->_inheritBuffers || index >= 31u || index >= _icb->_maxVertexBufferBindCount) return;
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbRenderSlot *s = [_icb _renderSlotAtIndex:_index];
    if (!s) return;
    s->vbuf_va[index] = buffer ? (buffer.gpuAddress + (uint64_t)offset) : 0ULL;
    s->vbuf_mask |= (1u << (uint32_t)index);
    if (_index < _icb->_cpuRenderRefs.size()) {
        _icb->_cpuRenderRefs[_index].vbufs[index] = buffer;
        _icb->_cpuRenderRefs[_index].voffs[index] = (uint64_t)offset;
    }
}

- (void)setVertexBuffer:(id<MTLBuffer>)buffer
                 offset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index {
    if (_icb->_inheritBuffers || index >= 31u || index >= _icb->_maxVertexBufferBindCount) return;
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbRenderSlot *s = [_icb _renderSlotAtIndex:_index];
    if (!s) return;
    s->vbuf_va[index] = buffer ? (buffer.gpuAddress + (uint64_t)offset) : 0ULL;
    s->vbuf_mask |= (1u << (uint32_t)index);
    s->vbuf_stride[index] = (uint32_t)stride;
    s->vbuf_stride_mask |= (1u << (uint32_t)index);
    if (_index < _icb->_cpuRenderRefs.size()) {
        _icb->_cpuRenderRefs[_index].vbufs[index] = buffer;
        _icb->_cpuRenderRefs[_index].voffs[index] = (uint64_t)offset;
        _icb->_cpuRenderRefs[_index].vstrides[index] = (uint32_t)stride;
        _icb->_cpuRenderRefs[_index].vstrideMask |= (1u << (uint32_t)index);
    }
}

- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_icb->_inheritBuffers || index >= 31u || index >= _icb->_maxFragmentBufferBindCount) return;
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbRenderSlot *s = [_icb _renderSlotAtIndex:_index];
    if (!s) return;
    s->fbuf_va[index] = buffer ? (buffer.gpuAddress + (uint64_t)offset) : 0ULL;
    s->fbuf_mask |= (1u << (uint32_t)index);
    if (_index < _icb->_cpuRenderRefs.size()) {
        _icb->_cpuRenderRefs[_index].fbufs[index] = buffer;
        _icb->_cpuRenderRefs[_index].foffs[index] = (uint64_t)offset;
    }
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance {
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbRenderSlot *s = [_icb _renderSlotAtIndex:_index];
    if (!s) return;
    s->cmd_kind = kNMV2IcbCmdDraw;
    s->prim_type = (uint32_t)primitiveType;
    s->vstart_or_bvtx = (uint32_t)vertexStart;
    s->v_or_idx_count = (uint32_t)vertexCount;
    s->instance_count = (uint32_t)instanceCount;
    s->base_instance = (uint32_t)baseInstance;
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance {
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbRenderSlot *s = [_icb _renderSlotAtIndex:_index];
    if (!s) return;
    s->cmd_kind = kNMV2IcbCmdDrawIndexed;
    s->prim_type = (uint32_t)primitiveType;
    s->index_type = (indexType == MTLIndexTypeUInt32) ? 1u : 0u;
    s->vstart_or_bvtx = (uint32_t)(int32_t)baseVertex;
    s->v_or_idx_count = (uint32_t)indexCount;
    s->instance_count = (uint32_t)instanceCount;
    s->base_instance = (uint32_t)baseInstance;
    s->index_buffer_va = indexBuffer ? (indexBuffer.gpuAddress + (uint64_t)indexBufferOffset) : 0ULL;
    if (_index < _icb->_cpuRenderRefs.size()) {
        _icb->_cpuRenderRefs[_index].indexBuf = indexBuffer;
        _icb->_cpuRenderRefs[_index].indexOff = (uint64_t)indexBufferOffset;
    }
}

- (void)setCullMode:(MTLCullMode)cullMode {
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbRenderSlot *s = [_icb _renderSlotAtIndex:_index];
    if (!s) return;
    s->state_packed = (s->state_packed & ~0xFFu) | ((uint32_t)cullMode & 0xFFu);
    s->flags |= (1u << 1u);
}

- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding {
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbRenderSlot *s = [_icb _renderSlotAtIndex:_index];
    if (!s) return;
    s->state_packed = (s->state_packed & ~0xFF00u) | (((uint32_t)frontFacingWinding & 0xFFu) << 8u);
    s->flags |= (1u << 2u);
}

- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode {
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbRenderSlot *s = [_icb _renderSlotAtIndex:_index];
    if (!s) return;
    s->state_packed = (s->state_packed & ~0xFF0000u) | (((uint32_t)fillMode & 0xFFu) << 16u);
    s->flags |= (1u << 3u);
}

- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp {
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbRenderSlot *s = [_icb _renderSlotAtIndex:_index];
    if (!s) return;
    s->depth_bias = depthBias;
    s->depth_slope = slopeScale;
    s->depth_clamp = clamp;
    s->flags |= (1u << 4u);
}

- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode {
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbRenderSlot *s = [_icb _renderSlotAtIndex:_index];
    if (!s) return;
    s->state_packed = (s->state_packed & ~0xFF000000u) | (((uint32_t)depthClipMode & 0xFFu) << 24u);
    s->flags |= (1u << 5u);
}

- (void)setDepthStencilState:(nullable id<MTLDepthStencilState>)depthStencilState {
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbRenderSlot *s = [_icb _renderSlotAtIndex:_index];
    if (!s) return;
    s->dss_handle = (uint64_t)(uintptr_t)(__bridge void *)depthStencilState;
    s->flags |= (1u << 6u);
    if (_index < _icb->_cpuRenderRefs.size()) {
        _icb->_cpuRenderRefs[_index].dss = depthStencilState;
    }
}

- (void)setBarrier {}
- (void)clearBarrier {}
- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index { (void)length; (void)index; }
- (void)setObjectBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index { (void)buffer; (void)offset; (void)index; }
- (void)setMeshBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index { (void)buffer; (void)offset; (void)index; }
- (void)drawMeshThreadgroups:(MTLSize)a threadsPerObjectThreadgroup:(MTLSize)b threadsPerMeshThreadgroup:(MTLSize)c { (void)a; (void)b; (void)c; }
- (void)drawMeshThreads:(MTLSize)a threadsPerObjectThreadgroup:(MTLSize)b threadsPerMeshThreadgroup:(MTLSize)c { (void)a; (void)b; (void)c; }
- (void)drawPatches:(NSUInteger)a patchStart:(NSUInteger)b patchCount:(NSUInteger)c patchIndexBuffer:(id<MTLBuffer>)d patchIndexBufferOffset:(NSUInteger)e instanceCount:(NSUInteger)f baseInstance:(NSUInteger)g tessellationFactorBuffer:(id<MTLBuffer>)h tessellationFactorBufferOffset:(NSUInteger)i tessellationFactorBufferInstanceStride:(NSUInteger)j { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;(void)i;(void)j; }
- (void)drawIndexedPatches:(NSUInteger)a patchStart:(NSUInteger)b patchCount:(NSUInteger)c patchIndexBuffer:(id<MTLBuffer>)d patchIndexBufferOffset:(NSUInteger)e controlPointIndexBuffer:(id<MTLBuffer>)f controlPointIndexBufferOffset:(NSUInteger)g instanceCount:(NSUInteger)h baseInstance:(NSUInteger)i tessellationFactorBuffer:(id<MTLBuffer>)j tessellationFactorBufferOffset:(NSUInteger)k tessellationFactorBufferInstanceStride:(NSUInteger)l { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;(void)i;(void)j;(void)k;(void)l; }
@end

@implementation NMV2IndirectComputeCommand
- (instancetype)initWithICB:(NMV2IndirectCommandBuffer *)icb index:(NSUInteger)index {
    self = [super init];
    if (self) {
        _icb = icb;
        _index = index;
    }
    return self;
}

- (void)reset {
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbComputeSlot *s = [_icb _computeSlotAtIndex:_index];
    if (s) memset(s, 0, sizeof(*s));
    if (_index < _icb->_cpuComputeRefs.size()) _icb->_cpuComputeRefs[_index].reset();
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipelineState {
    if (_icb->_inheritPipelineState) return;
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbComputeSlot *s = [_icb _computeSlotAtIndex:_index];
    if (!s) return;
    s->pso_handle = pipelineState ? pipelineState.gpuResourceID._impl : 0ULL;
    s->flags |= 1u;
    if (_index < _icb->_cpuComputeRefs.size()) {
        _icb->_cpuComputeRefs[_index].pso = pipelineState;
    }
}

- (void)setKernelBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_icb->_inheritBuffers || index >= 31u || index >= _icb->_maxKernelBufferBindCount) return;
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbComputeSlot *s = [_icb _computeSlotAtIndex:_index];
    if (!s) return;
    s->kbuf_va[index] = buffer ? (buffer.gpuAddress + (uint64_t)offset) : 0ULL;
    s->kbuf_mask |= (1u << (uint32_t)index);
    if (_index < _icb->_cpuComputeRefs.size()) {
        _icb->_cpuComputeRefs[_index].kbufs[index] = buffer;
        _icb->_cpuComputeRefs[_index].koffs[index] = (uint64_t)offset;
    }
}

- (void)setKernelBuffer:(id<MTLBuffer>)buffer
                 offset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index {
    if (_icb->_inheritBuffers || index >= 31u || index >= _icb->_maxKernelBufferBindCount) return;
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbComputeSlot *s = [_icb _computeSlotAtIndex:_index];
    if (!s) return;
    s->kbuf_va[index] = buffer ? (buffer.gpuAddress + (uint64_t)offset) : 0ULL;
    s->kbuf_mask |= (1u << (uint32_t)index);
    s->kbuf_stride[index] = (uint32_t)stride;
    s->kbuf_stride_mask |= (1u << (uint32_t)index);
    if (_index < _icb->_cpuComputeRefs.size()) {
        _icb->_cpuComputeRefs[_index].kbufs[index] = buffer;
        _icb->_cpuComputeRefs[_index].koffs[index] = (uint64_t)offset;
        _icb->_cpuComputeRefs[_index].kstrides[index] = (uint32_t)stride;
        _icb->_cpuComputeRefs[_index].kstrideMask |= (1u << (uint32_t)index);
    }
}

- (void)concurrentDispatchThreadgroups:(MTLSize)threadgroupsPerGrid
                 threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbComputeSlot *s = [_icb _computeSlotAtIndex:_index];
    if (!s) return;
    s->cmd_kind = kNMV2IcbCmdDispatchThreadgroups;
    s->grid[0] = (uint32_t)threadgroupsPerGrid.width;
    s->grid[1] = (uint32_t)threadgroupsPerGrid.height;
    s->grid[2] = (uint32_t)threadgroupsPerGrid.depth;
    s->tg[0] = (uint32_t)threadsPerThreadgroup.width;
    s->tg[1] = (uint32_t)threadsPerThreadgroup.height;
    s->tg[2] = (uint32_t)threadsPerThreadgroup.depth;
}

- (void)concurrentDispatchThreads:(MTLSize)threadsPerGrid
            threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbComputeSlot *s = [_icb _computeSlotAtIndex:_index];
    if (!s) return;
    s->cmd_kind = kNMV2IcbCmdDispatchThreads;
    s->grid[0] = (uint32_t)threadsPerGrid.width;
    s->grid[1] = (uint32_t)threadsPerGrid.height;
    s->grid[2] = (uint32_t)threadsPerGrid.depth;
    s->tg[0] = (uint32_t)threadsPerThreadgroup.width;
    s->tg[1] = (uint32_t)threadsPerThreadgroup.height;
    s->tg[2] = (uint32_t)threadsPerThreadgroup.depth;
}

- (void)setBarrier {
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbComputeSlot *s = [_icb _computeSlotAtIndex:_index];
    if (s) s->flags |= 2u;
}

- (void)clearBarrier {
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbComputeSlot *s = [_icb _computeSlotAtIndex:_index];
    if (s) s->flags &= ~2u;
}

- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index >= 31u || index >= _icb->_maxKernelThreadgroupMemoryBindCount) return;
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbComputeSlot *s = [_icb _computeSlotAtIndex:_index];
    if (!s) return;
    s->ktg_len[index] = (uint32_t)length;
    s->ktg_mask |= (1u << (uint32_t)index);
}

- (void)setStageInRegion:(MTLRegion)region {
    std::lock_guard<std::mutex> g(_icb->_cpuMu);
    NMV2IcbComputeSlot *s = [_icb _computeSlotAtIndex:_index];
    if (!s) return;
    s->stage_in_orig[0] = (uint32_t)region.origin.x;
    s->stage_in_orig[1] = (uint32_t)region.origin.y;
    s->stage_in_orig[2] = (uint32_t)region.origin.z;
    s->stage_in_size[0] = (uint32_t)region.size.width;
    s->stage_in_size[1] = (uint32_t)region.size.height;
    s->stage_in_size[2] = (uint32_t)region.size.depth;
    s->flags |= 4u;
}

- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height {
    (void)width; (void)height;
}
@end

@implementation NMV2IndirectCommandBuffer
- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }
- (NSUInteger)size { return _maxCommandCount; }
- (MTLResourceID)gpuResourceID {
    // Accessing gpuResourceID may expose the ICB handle to GPU compute encoders via ArgBuf or bytes.
    _gpuDirty.store(true, std::memory_order_release);
    return MTLResourceID{_backingRes.gpu_va};
}
- (uint64_t)gpuHandle { return [self gpuResourceID]._impl; }
- (BOOL)isCompute { return _isCompute; }
- (BOOL)inheritPipelineState { return _inheritPipelineState; }
- (BOOL)inheritBuffers { return _inheritBuffers; }
- (id<MTLBuffer>)backingBuffer { return _backingBuffer; }
- (MTLCPUCacheMode)cpuCacheMode { return _cpuCacheMode; }
- (MTLStorageMode)storageMode { return _storageMode; }
- (MTLHazardTrackingMode)hazardTrackingMode { return _hazardTrackingMode; }
- (MTLResourceOptions)resourceOptions { return _resourceOptions; }
- (id<MTLHeap>)heap { return nil; }
- (NSUInteger)heapOffset { return 0; }
- (NSUInteger)allocatedSize { return _backingBuffer ? _backingBuffer.allocatedSize : 0; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    MTLPurgeableState prev = _purgeableState;
    if (state != MTLPurgeableStateKeepCurrent) _purgeableState = state;
    return prev;
}
- (void)makeAliasable {}
- (BOOL)isAliasable { return NO; }
- (int)setOwnerWithIdentity:(task_id_token_t)task_id_token { (void)task_id_token; return 0; }

- (void)nmv2MarkGpuDirty {
    _gpuDirty.store(true, std::memory_order_release);
}

- (NMV2IcbRenderSlot *)_renderSlotAtIndex:(NSUInteger)index {
    if (_isCompute || index >= _maxCommandCount || !_backingBuffer || !_backingBuffer.contents) return nullptr;
    uint8_t *base = (uint8_t *)_backingBuffer.contents;
    return reinterpret_cast<NMV2IcbRenderSlot *>(base + kNMV2IcbHeaderBytes + index * kNMV2IcbSlotStride);
}

- (NMV2IcbComputeSlot *)_computeSlotAtIndex:(NSUInteger)index {
    if (!_isCompute || index >= _maxCommandCount || !_backingBuffer || !_backingBuffer.contents) return nullptr;
    uint8_t *base = (uint8_t *)_backingBuffer.contents;
    return reinterpret_cast<NMV2IcbComputeSlot *>(base + kNMV2IcbHeaderBytes + index * kNMV2IcbSlotStride);
}

- (void)resetWithRange:(NSRange)range {
    if (range.location > _maxCommandCount || range.length > _maxCommandCount - range.location) return;
    if (range.length == 0u || !_backingBuffer || !_backingBuffer.contents) return;
    std::lock_guard<std::mutex> g(_cpuMu);
    uint8_t *base = (uint8_t *)_backingBuffer.contents;
    memset(base + kNMV2IcbHeaderBytes + range.location * kNMV2IcbSlotStride,
           0,
           range.length * kNMV2IcbSlotStride);
    for (NSUInteger i = 0u; i < range.length; ++i) {
        const NSUInteger idx = range.location + i;
        if (_isCompute) {
            if (idx < _cpuComputeRefs.size()) _cpuComputeRefs[idx].reset();
        } else {
            if (idx < _cpuRenderRefs.size()) _cpuRenderRefs[idx].reset();
        }
    }
}

- (id<MTLIndirectRenderCommand>)indirectRenderCommandAtIndex:(NSUInteger)commandIndex {
    if (_isCompute || commandIndex >= _maxCommandCount) return nil;
    return [[NMV2IndirectRenderCommand alloc] initWithICB:self index:commandIndex];
}

- (id<MTLIndirectComputeCommand>)indirectComputeCommandAtIndex:(NSUInteger)commandIndex {
    if (!_isCompute || commandIndex >= _maxCommandCount) return nil;
    return [[NMV2IndirectComputeCommand alloc] initWithICB:self index:commandIndex];
}
@end

// =============================================================================
// Device Creation & PSO Registry
// =============================================================================

id<MTLIndirectCommandBuffer> nmv2_new_indirect_command_buffer(
    id<MTLDevice> device,
    MTLIndirectCommandBufferDescriptor *descriptor,
    NSUInteger maxCommandCount,
    MTLResourceOptions options) {
    if (!device || !descriptor) return nil;
    const MTLIndirectCommandType types = descriptor.commandTypes;
    const MTLIndirectCommandType renderMask =
        MTLIndirectCommandTypeDraw | MTLIndirectCommandTypeDrawIndexed;
    const MTLIndirectCommandType computeMask =
        MTLIndirectCommandTypeConcurrentDispatch | MTLIndirectCommandTypeConcurrentDispatchThreads;
    if (types == 0) return nil;
    const BOOL hasRender = (types & renderMask) != 0;
    const BOOL hasCompute = (types & computeMask) != 0;
    const BOOL hasUnsupported = (types & ~(renderMask | computeMask)) != 0;
    if (hasUnsupported || (hasRender && hasCompute) || (!hasRender && !hasCompute)) return nil;
    if (descriptor.maxVertexBufferBindCount > 31u ||
        descriptor.maxFragmentBufferBindCount > 31u ||
        descriptor.maxKernelBufferBindCount > 31u ||
        descriptor.maxKernelThreadgroupMemoryBindCount > 31u) {
        return nil;
    }
    if (maxCommandCount > (NSUInteger)(256u * 1024u)) return nil; // guard >256 MiB OOM

    const uint64_t slotBytes = (uint64_t)maxCommandCount * (uint64_t)kNMV2IcbSlotStride;
    const uint64_t totalBytes = std::max<uint64_t>(256ULL, (uint64_t)kNMV2IcbHeaderBytes + slotBytes);
    id<MTLBuffer> backing = nmv2_icb_alloc_shared_buffer(device, (NSUInteger)totalBytes);
    if (!backing) return nil;
    NmV2ResourceInfo bres{};
    if (!nmv2_icb_get_buffer_res_info(backing, &bres) || bres.token_id == 0ULL || bres.gpu_va == 0ULL) {
        return nil;
    }
    memset(backing.contents, 0, (size_t)totalBytes);
    NMV2IcbHeader *hdr = (NMV2IcbHeader *)backing.contents;
    hdr->magic = kNMV2IcbMagic;
    hdr->max_commands = (uint32_t)maxCommandCount;
    hdr->command_types = (uint32_t)types;
    hdr->flags = (descriptor.inheritPipelineState ? kNMV2IcbHdrInheritPso : 0u) |
                 (descriptor.inheritBuffers ? kNMV2IcbHdrInheritBufs : 0u) |
                 (hasCompute ? kNMV2IcbHdrIsCompute : 0u) |
                 (descriptor.supportDynamicAttributeStride ? kNMV2IcbHdrDynAttrStride : 0u);
    hdr->max_vbufs = (uint32_t)descriptor.maxVertexBufferBindCount;
    hdr->max_fbufs = (uint32_t)descriptor.maxFragmentBufferBindCount;
    hdr->max_kbufs = (uint32_t)descriptor.maxKernelBufferBindCount;
    hdr->max_ktg = (uint32_t)descriptor.maxKernelThreadgroupMemoryBindCount;
    hdr->slot_stride = kNMV2IcbSlotStride;

    NMV2IndirectCommandBuffer *icb = [[NMV2IndirectCommandBuffer alloc] init];
    icb->_device = device;
    icb->_descriptor = [descriptor copy];
    icb->_maxCommandCount = maxCommandCount;
    icb->_resourceOptions = options;
    icb->_storageMode = (MTLStorageMode)((options & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift);
    icb->_cpuCacheMode = (MTLCPUCacheMode)((options & MTLResourceCPUCacheModeMask) >> MTLResourceCPUCacheModeShift);
    icb->_hazardTrackingMode = (MTLHazardTrackingMode)((options & MTLResourceHazardTrackingModeMask) >> MTLResourceHazardTrackingModeShift);
    icb->_purgeableState = MTLPurgeableStateNonVolatile;
    icb->_isCompute = hasCompute;
    icb->_inheritPipelineState = descriptor.inheritPipelineState;
    icb->_inheritBuffers = descriptor.inheritBuffers;
    icb->_supportDynamicAttributeStride = descriptor.supportDynamicAttributeStride;
    icb->_maxVertexBufferBindCount = descriptor.maxVertexBufferBindCount;
    icb->_maxFragmentBufferBindCount = descriptor.maxFragmentBufferBindCount;
    icb->_maxKernelBufferBindCount = descriptor.maxKernelBufferBindCount;
    icb->_maxKernelThreadgroupMemoryBindCount = descriptor.maxKernelThreadgroupMemoryBindCount;
    icb->_backingBuffer = backing;
    icb->_backingRes = bres;
    // Private ICBs can only be populated on GPU (compute shader or Blit copy).
    icb->_gpuDirty.store(icb->_storageMode == MTLStorageModePrivate, std::memory_order_release);
    if (hasCompute) {
        icb->_cpuComputeRefs.resize(maxCommandCount);
    } else {
        icb->_cpuRenderRefs.resize(maxCommandCount);
    }
    return icb;
}

uint64_t nmv2_icb_register_compute_pso(id<MTLDevice> device,
                                       const NMV2IcbComputePsoMeta *meta) {
    if (!device || !meta) return 0ULL;
    NMV2IcbDeviceContext *ctx = icb_get_dev_ctx(device, YES);
    if (!ctx) return 0ULL;

    NMV2IcbComputePsoRecord rec{};
    rec.magic = kNMV2IcbComputePsoMagic;
    rec.dp_vec4 = meta->dp_vec4;
    rec.subgroup_size = meta->subgroup_size;
    rec.static_shared_bytes = meta->pm4_desc.shared_size_bytes;
    rec.constlen_vec4s = meta->pm4_desc.constlen_vec4s;
    rec.dyn_tg_slot_count = std::min<uint32_t>(meta->dyn_tg_slot_count, 32u);
    memcpy(rec.dyn_tg_slots, meta->dyn_tg_slots, sizeof(rec.dyn_tg_slots));
    NmA830ComputePsoIb2Desc effDesc = meta->pm4_desc;
    if (rec.dyn_tg_slot_count > 0u && effDesc.shared_size_bytes < 32768u) {
        effDesc.shared_size_bytes = 32768u;
    }
    uint32_t wordCount = 0u;
    if (nm_pm4_a830_compile_compute_pso_ib2(
            &effDesc, rec.pm4_words,
            (uint32_t)(sizeof(rec.pm4_words) / sizeof(rec.pm4_words[0])),
            &wordCount) != NM_EMIT_OK || wordCount == 0u) {
        return 0ULL;
    }
    rec.pm4_word_count = wordCount;

    std::lock_guard<std::mutex> g(ctx->mu);
    if (!icb_ensure_pso_arena_locked(device, ctx) || ctx->freeSlots.empty()) return 0ULL;
    const uint32_t slot = ctx->freeSlots.back();
    ctx->freeSlots.pop_back();
    uint8_t *dst = (uint8_t *)ctx->psoArena.contents + (size_t)slot * (size_t)kNMV2IcbPsoSlotBytes;
    memcpy(dst, &rec, sizeof(rec));
    const uint64_t handle = ctx->psoArenaRes.gpu_va + (uint64_t)slot * (uint64_t)kNMV2IcbPsoSlotBytes;
    NMV2IcbRegisteredPso entry{};
    entry.handle = handle;
    entry.slotIndex = slot;
    entry.isCompute = YES;
    if (meta->shader_res.token_id != 0ULL) entry.shaderRes[entry.shaderResCount++] = meta->shader_res;
    if (meta->pvtmem_res.token_id != 0ULL) entry.shaderRes[entry.shaderResCount++] = meta->pvtmem_res;
    ctx->psos[handle] = entry;
    return handle;
}

uint64_t nmv2_icb_register_render_pso(id<MTLDevice> device,
                                      const NMV2IcbRenderPsoMeta *meta) {
    if (!device || !meta) return 0ULL;
    NMV2IcbDeviceContext *ctx = icb_get_dev_ctx(device, YES);
    if (!ctx) return 0ULL;

    NMV2IcbRenderPsoRecord rec{};
    rec.magic = kNMV2IcbRenderPsoMagic;
    rec.vs_dp_offset_vec4 = meta->vs_dp_offset_vec4;
    rec.vs_dp_dwords = meta->vs_dp_dwords;
    rec.flags = meta->flags;
    rec.vfd_binding_count = std::min<uint32_t>(meta->vfd_binding_count, 16u);
    rec.vfd_dynamic_stride_mask = meta->vfd_dynamic_stride_mask;
    memcpy(rec.vfd_metal_slot, meta->vfd_metal_slot, sizeof(rec.vfd_metal_slot));
    memcpy(rec.vfd_default_stride, meta->vfd_default_stride, sizeof(rec.vfd_default_stride));

    uint32_t wordCount = 0u;
    if (!nmv2_icb_compile_render_pso_ib2(
            device, meta, rec.pm4_words,
            (uint32_t)(sizeof(rec.pm4_words) / sizeof(rec.pm4_words[0])),
            &wordCount) || wordCount == 0u) {
        return 0ULL;
    }
    rec.pm4_word_count = wordCount;

    std::lock_guard<std::mutex> g(ctx->mu);
    if (!icb_ensure_pso_arena_locked(device, ctx) || ctx->freeSlots.empty()) return 0ULL;
    const uint32_t slot = ctx->freeSlots.back();
    ctx->freeSlots.pop_back();
    uint8_t *dst = (uint8_t *)ctx->psoArena.contents + (size_t)slot * (size_t)kNMV2IcbPsoSlotBytes;
    memcpy(dst, &rec, sizeof(rec));
    const uint64_t handle = ctx->psoArenaRes.gpu_va + (uint64_t)slot * (uint64_t)kNMV2IcbPsoSlotBytes;
    NMV2IcbRegisteredPso entry{};
    entry.handle = handle;
    entry.slotIndex = slot;
    entry.isCompute = NO;
    if (meta->vs_res.token_id != 0ULL) entry.shaderRes[entry.shaderResCount++] = meta->vs_res;
    if (meta->fs_res.token_id != 0ULL) entry.shaderRes[entry.shaderResCount++] = meta->fs_res;
    if (meta->vs_pvt_res.token_id != 0ULL) entry.shaderRes[entry.shaderResCount++] = meta->vs_pvt_res;
    if (meta->fs_pvt_res.token_id != 0ULL) entry.shaderRes[entry.shaderResCount++] = meta->fs_pvt_res;
    ctx->psos[handle] = entry;
    return handle;
}

void nmv2_icb_unregister_pso(id<MTLDevice> device, uint64_t handle) {
    if (!device || handle == 0ULL) return;
    NMV2IcbDeviceContext *ctx = icb_get_dev_ctx(device, NO);
    if (!ctx) return;
    std::lock_guard<std::mutex> g(ctx->mu);
    auto it = ctx->psos.find(handle);
    if (it == ctx->psos.end()) return;
    const uint32_t slot = it->second.slotIndex;
    if (ctx->psoArena && ctx->psoArena.contents && slot > 0u && slot < kNMV2IcbPsoMaxSlots) {
        uint32_t *hdr = (uint32_t *)((uint8_t *)ctx->psoArena.contents + (size_t)slot * kNMV2IcbPsoSlotBytes);
        hdr[0] = 0u; // invalidate magic
    }
    ctx->psos.erase(it);
    ctx->freeSlots.push_back(slot);
}

void nmv2_icb_device_cleanup(id<MTLDevice> device) {
    if (!device) return;
    void *key = (__bridge void *)device;
    NMV2IcbDeviceContext *ctx = nullptr;
    {
        std::lock_guard<std::mutex> g(g_icbDevMu);
        auto it = g_icbDevMap.find(key);
        if (it == g_icbDevMap.end()) return;
        ctx = it->second;
        g_icbDevMap.erase(it);
    }
    delete ctx;
}

void nmv2_icb_note_argbuf_icb(id<MTLIndirectCommandBuffer> icb) {
    if ([icb isKindOfClass:[NMV2IndirectCommandBuffer class]]) {
        [(NMV2IndirectCommandBuffer *)icb nmv2MarkGpuDirty];
    }
}

// =============================================================================
// Phase A CPU Replay + Phase B/C GPU IB2 Execution
// =============================================================================

static void icb_collect_registered_pso_bos(NMV2IcbDeviceContext *ctx,
                                           BOOL isCompute,
                                           std::vector<NmV2ResourceInfo> &extraRes,
                                           std::vector<uint8_t> &extraWr) {
    if (!ctx) return;
    std::lock_guard<std::mutex> g(ctx->mu);
    if (ctx->psoArenaRes.token_id != 0ULL) {
        append_unique_res(extraRes, extraWr, ctx->psoArenaRes, 0u);
    }
    for (const auto &kv : ctx->psos) {
        if (kv.second.isCompute != isCompute) continue;
        for (uint32_t i = 0u; i < kv.second.shaderResCount; ++i) {
            append_unique_res(extraRes, extraWr, kv.second.shaderRes[i], 0u);
        }
    }
}

static void icb_collect_cpu_slot_bos(NMV2IndirectCommandBuffer *icb,
                                     id<MTLCommandBuffer> cb,
                                     std::vector<NmV2ResourceInfo> &extraRes,
                                     std::vector<uint8_t> &extraWr) {
    std::lock_guard<std::mutex> g(icb->_cpuMu);
    auto addBuf = [&](id<MTLBuffer> b, uint8_t wr) {
        if (!b) return;
        nmv2_icb_cb_retain_object(cb, b);
        NmV2ResourceInfo info{};
        if (nmv2_icb_get_buffer_res_info(b, &info)) {
            append_unique_res(extraRes, extraWr, info, wr);
        }
    };
    if (icb->_isCompute) {
        for (const auto &r : icb->_cpuComputeRefs) {
            if (r.pso) nmv2_icb_cb_retain_object(cb, r.pso);
            for (uint32_t i = 0u; i < 31u; ++i) addBuf(r.kbufs[i], 1u);
        }
    } else {
        for (const auto &r : icb->_cpuRenderRefs) {
            if (r.pso) nmv2_icb_cb_retain_object(cb, r.pso);
            for (uint32_t i = 0u; i < 31u; ++i) {
                addBuf(r.vbufs[i], 1u);
                addBuf(r.fbufs[i], 1u);
            }
            addBuf(r.indexBuf, 0u);
        }
    }
}

static void icb_execute_compute_gpu_ib2(id<MTLComputeCommandEncoder> encoder,
                                        NMV2IndirectCommandBuffer *icb,
                                        NSUInteger rangeLoc,
                                        NSUInteger rangeLen,
                                        id<MTLBuffer> _Nullable indirectRangeBuf,
                                        NSUInteger indirectRangeOff) {
    NMV2IcbComputeEncoderSnapshot snap{};
    if (!nmv2_icb_prepare_compute_encoder_for_ib2(
            encoder, icb->_inheritPipelineState, icb->_inheritBuffers, &snap)) {
        return;
    }
    id<MTLDevice> dev = snap.device ?: icb->_device;
    id<MTLCommandBuffer> cb = snap.cmdBuf;
    if (!dev || !cb || !icb->_backingBuffer) return;

    id<MTLComputePipelineState> compPso = nil;
    if (!icb_ensure_compiler_psos(dev, &compPso, nullptr) || !compPso) return;

    NMV2IcbDeviceContext *ctx = icb_get_dev_ctx(dev, YES);
    NmA830IcbPm4Template tpl{};
    id<MTLBuffer> psoArena = nil;
    NmV2ResourceInfo psoArenaRes{};
    {
        std::lock_guard<std::mutex> g(ctx->mu);
        if (!icb_ensure_pm4_tpl_locked(ctx)) return;
        tpl = ctx->pm4Tpl;
        if (!icb->_inheritPipelineState) {
            (void)icb_ensure_pso_arena_locked(dev, ctx);
        }
        psoArena = ctx->psoArena;
        psoArenaRes = ctx->psoArenaRes;
    }
    if (!psoArena) {
        psoArena = nmv2_icb_alloc_shared_buffer(dev, 64u);
        if (!psoArena) return;
        nmv2_icb_get_buffer_res_info(psoArena, &psoArenaRes);
    }

    const BOOL useIndirect = (indirectRangeBuf != nil);
    const NSUInteger maxSlotBudget = useIndirect ? icb->_maxCommandCount : rangeLen;
    if (maxSlotBudget == 0u) return;

    const uint32_t wordsPerCmd = icb->_inheritPipelineState ? 96u : 1088u;
    const uint64_t rawWords = (uint64_t)maxSlotBudget * (uint64_t)wordsPerCmd + 64ULL;
    const uint32_t ib2Words = (uint32_t)std::min<uint64_t>(rawWords, 0x000FFFFFULL);
    const NSUInteger ib2Bytes = ((NSUInteger)ib2Words * 4u + 63u) & ~(NSUInteger)63u;
    id<MTLBuffer> ib2Buf = nmv2_icb_alloc_shared_buffer(dev, ib2Bytes);
    if (!ib2Buf) return;

    const uint32_t descSlots = std::max<uint32_t>(32u, snap.parentDescSlots);
    const uint32_t descSliceBytes = descSlots * 64u;
    const uint64_t scratchBytes = std::max<uint64_t>(
        64ULL, (uint64_t)maxSlotBudget * (384ULL + (uint64_t)descSliceBytes));
    id<MTLBuffer> scratchBuf = nmv2_icb_alloc_shared_buffer(dev, (NSUInteger)scratchBytes);
    if (!scratchBuf) return;

    id<MTLBuffer> parentDescBuf = snap.parentDescBuf ?: nmv2_icb_alloc_shared_buffer(dev, 64u);
    id<MTLBuffer> dummyRangeBuf = useIndirect ? indirectRangeBuf : nmv2_icb_alloc_shared_buffer(dev, 64u);
    if (!parentDescBuf || !dummyRangeBuf) return;

    NMV2IcbCompileComputeParams params{};
    params.tpl = tpl;
    memcpy(params.parentVaTable, snap.parentVaTable, sizeof(params.parentVaTable));
    memcpy(params.parentTgLens, snap.parentTgLens, sizeof(params.parentTgLens));
    memcpy(params.defaultDynTgSlots, snap.defaultDynTgSlots, sizeof(params.defaultDynTgSlots));
    params.scratchBaseVa = scratchBuf.gpuAddress;
    params.psoArenaBaseVa = psoArenaRes.gpu_va;
    params.psoArenaBytes = (uint32_t)psoArenaRes.size_bytes;
    params.descSliceBytes = descSliceBytes;
    params.parentDescDwords = snap.parentDescBuf ? (snap.parentDescSlots * 16u) : 0u;
    params.ib2TotalWords = ib2Words;
    params.rangeLoc = (uint32_t)rangeLoc;
    params.rangeLen = (uint32_t)rangeLen;
    params.useIndirectRange = useIndirect ? 1u : 0u;
    params.inheritPso = icb->_inheritPipelineState ? 1u : 0u;
    params.inheritBufs = icb->_inheritBuffers ? 1u : 0u;
    params.defaultDpVec4 = snap.defaultDpVec4;
    params.defaultSubgroupSize = snap.defaultSubgroupSize;
    params.defaultStaticSharedBytes = snap.defaultStaticSharedBytes;
    params.defaultConstlenVec4s = snap.defaultConstlenVec4s;
    params.defaultDynTgSlotCount = snap.defaultDynTgSlotCount;
    params.maxCommands = (uint32_t)icb->_maxCommandCount;

    // 1. Dispatch GPU ICB->IB2 translation compute kernel right before CP_INDIRECT_BUFFER.
    id<MTLComputeCommandEncoder> tce = [cb computeCommandEncoder];
    if (!tce) return;
    [tce setComputePipelineState:compPso];
    [tce setBuffer:icb->_backingBuffer offset:0 atIndex:0];
    [tce setBuffer:ib2Buf offset:0 atIndex:1];
    [tce setBuffer:scratchBuf offset:0 atIndex:2];
    [tce setBuffer:parentDescBuf offset:0 atIndex:3];
    [tce setBuffer:dummyRangeBuf offset:(useIndirect ? indirectRangeOff : 0u) atIndex:4];
    [tce setBytes:&params length:sizeof(params) atIndex:5];
    [tce setBuffer:psoArena offset:0 atIndex:6];
    [tce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [tce endEncoding];

    // 1b. Re-bind inherited compute PSO AFTER `tce` (since `tce` switched the active CS PSO to compPso!).
    if (icb->_inheritPipelineState) {
        if (!nmv2_icb_rebind_inherited_compute_pso_for_ib2(
                encoder, icb->_maxKernelThreadgroupMemoryBindCount > 0u)) {
            return;
        }
    }

    // 2. Collect all resident BOs so SMMU pins every VA referenced by the generated IB2.
    std::vector<NmV2ResourceInfo> extraRes;
    std::vector<uint8_t> extraWr;
    extraRes.reserve(64u + snap.extraResCount);
    extraWr.reserve(64u + snap.extraResCount);
    NmV2ResourceInfo scRes{};
    if (nmv2_icb_get_buffer_res_info(scratchBuf, &scRes)) {
        append_unique_res(extraRes, extraWr, scRes, 0u);
    }
    append_unique_res(extraRes, extraWr, icb->_backingRes, 0u);
    for (uint32_t i = 0u; i < snap.extraResCount; ++i) {
        append_unique_res(extraRes, extraWr, snap.extraRes[i], snap.extraIsWrite[i]);
    }
    if (!icb->_inheritPipelineState) {
        icb_collect_registered_pso_bos(ctx, YES, extraRes, extraWr);
    }
    icb_collect_cpu_slot_bos(icb, cb, extraRes, extraWr);

    nmv2_icb_cb_retain_object(cb, icb);
    nmv2_icb_cb_retain_object(cb, ib2Buf);
    nmv2_icb_cb_retain_object(cb, scratchBuf);
    nmv2_icb_cb_retain_object(cb, psoArena);
    if (indirectRangeBuf) nmv2_icb_cb_retain_object(cb, indirectRangeBuf);

    // 3. Emit NM_CMD_EXECUTE_INDIRECT_IB2 (CP_WAIT_FOR_ME + CP_INDIRECT_BUFFER).
    (void)nmv2_icb_cb_execute_indirect_ib2(
        cb, ib2Buf, 0ULL, ib2Words, YES, NO,
        extraRes.empty() ? nullptr : extraRes.data(),
        extraWr.empty() ? nullptr : extraWr.data(),
        (uint32_t)extraRes.size());
    nmv2_icb_finish_compute_encoder_after_ib2(encoder);
}

static void icb_execute_render_gpu_ib2(id<MTLRenderCommandEncoder> encoder,
                                       NMV2IndirectCommandBuffer *icb,
                                       NSUInteger rangeLoc,
                                       NSUInteger rangeLen,
                                       id<MTLBuffer> _Nullable indirectRangeBuf,
                                       NSUInteger indirectRangeOff) {
    NMV2IcbRenderEncoderSnapshot snap{};
    if (!nmv2_icb_prepare_render_encoder_for_ib2(
            encoder, icb->_inheritPipelineState, icb->_inheritBuffers, &snap)) {
        return;
    }
    id<MTLDevice> dev = snap.device ?: icb->_device;
    id<MTLCommandBuffer> cb = snap.cmdBuf;
    if (!dev || !cb || !icb->_backingBuffer) return;

    id<MTLComputePipelineState> gfxCompPso = nil;
    if (!icb_ensure_compiler_psos(dev, nullptr, &gfxCompPso) || !gfxCompPso) return;

    NMV2IcbDeviceContext *ctx = icb_get_dev_ctx(dev, YES);
    NmA830IcbPm4Template tpl{};
    id<MTLBuffer> psoArena = nil;
    NmV2ResourceInfo psoArenaRes{};
    {
        std::lock_guard<std::mutex> g(ctx->mu);
        if (!icb_ensure_pm4_tpl_locked(ctx)) return;
        tpl = ctx->pm4Tpl;
        if (!icb->_inheritPipelineState) {
            (void)icb_ensure_pso_arena_locked(dev, ctx);
        }
        psoArena = ctx->psoArena;
        psoArenaRes = ctx->psoArenaRes;
    }
    if (!psoArena) {
        psoArena = nmv2_icb_alloc_shared_buffer(dev, 64u);
        if (!psoArena) return;
        nmv2_icb_get_buffer_res_info(psoArena, &psoArenaRes);
    }

    const BOOL useIndirect = (indirectRangeBuf != nil);
    const NSUInteger maxSlotBudget = useIndirect ? icb->_maxCommandCount : rangeLen;
    if (maxSlotBudget == 0u) return;

    const uint32_t wordsPerCmd = icb->_inheritPipelineState ? 160u : 1152u;
    const uint64_t rawWords = (uint64_t)maxSlotBudget * (uint64_t)wordsPerCmd + 64ULL;
    const uint32_t ib2Words = (uint32_t)std::min<uint64_t>(rawWords, 0x000FFFFFULL);
    const NSUInteger ib2Bytes = ((NSUInteger)ib2Words * 4u + 63u) & ~(NSUInteger)63u;
    id<MTLBuffer> ib2Buf = nmv2_icb_alloc_shared_buffer(dev, ib2Bytes);
    if (!ib2Buf) return;

    const uint32_t vsDescSlots = std::max<uint32_t>(32u, snap.parentVsDescSlots);
    const uint32_t fsDescSlots = std::max<uint32_t>(32u, snap.parentFsDescSlots);
    const uint32_t vsDescSliceBytes = vsDescSlots * 64u;
    const uint32_t fsDescSliceBytes = fsDescSlots * 64u;
    const uint64_t scratchBytes = std::max<uint64_t>(
        64ULL,
        (uint64_t)maxSlotBudget * (384ULL + (uint64_t)vsDescSliceBytes + 384ULL + (uint64_t)fsDescSliceBytes));
    id<MTLBuffer> scratchBuf = nmv2_icb_alloc_shared_buffer(dev, (NSUInteger)scratchBytes);
    if (!scratchBuf) return;

    id<MTLBuffer> parentVsDescBuf = snap.parentVsDescBuf ?: nmv2_icb_alloc_shared_buffer(dev, 64u);
    id<MTLBuffer> parentFsDescBuf = snap.parentFsDescBuf ?: nmv2_icb_alloc_shared_buffer(dev, 64u);
    id<MTLBuffer> dummyRangeBuf = useIndirect ? indirectRangeBuf : nmv2_icb_alloc_shared_buffer(dev, 64u);
    if (!parentVsDescBuf || !parentFsDescBuf || !dummyRangeBuf) return;

    NMV2IcbCompileRenderParams params{};
    params.tpl = tpl;
    memcpy(params.parentVsVaTable, snap.parentVsVaTable, sizeof(params.parentVsVaTable));
    memcpy(params.parentFsVaTable, snap.parentFsVaTable, sizeof(params.parentFsVaTable));
    memcpy(params.defaultVfdMetalSlot, snap.defaultVfdMetalSlot, sizeof(params.defaultVfdMetalSlot));
    memcpy(params.defaultVfdDefaultStride, snap.defaultVfdDefaultStride, sizeof(params.defaultVfdDefaultStride));
    params.scratchBaseVa = scratchBuf.gpuAddress;
    params.psoArenaBaseVa = psoArenaRes.gpu_va;
    params.psoArenaBytes = (uint32_t)psoArenaRes.size_bytes;
    params.vsDescSliceBytes = vsDescSliceBytes;
    params.fsDescSliceBytes = fsDescSliceBytes;
    params.parentVsDescDwords = snap.parentVsDescBuf ? (snap.parentVsDescSlots * 16u) : 0u;
    params.parentFsDescDwords = snap.parentFsDescBuf ? (snap.parentFsDescSlots * 16u) : 0u;
    params.ib2TotalWords = ib2Words;
    params.rangeLoc = (uint32_t)rangeLoc;
    params.rangeLen = (uint32_t)rangeLen;
    params.useIndirectRange = useIndirect ? 1u : 0u;
    params.inheritPso = icb->_inheritPipelineState ? 1u : 0u;
    params.inheritBufs = icb->_inheritBuffers ? 1u : 0u;
    params.defaultVsDpOffset = snap.defaultVsDpOffset;
    params.defaultVsDpDwords = snap.defaultVsDpDwords;
    params.defaultFlags = snap.defaultFlags;
    params.defaultVfdBindingCount = snap.defaultVfdBindingCount;
    params.maxCommands = (uint32_t)icb->_maxCommandCount;

    // 1. Hoist GPU ICB->IB2 translation compute kernel immediately BEFORE the active BeginPass!
    if (!nmv2_icb_cb_begin_pre_pass_hoist(cb)) return;
    id<MTLComputeCommandEncoder> tce = [cb computeCommandEncoder];
    if (tce) {
        [tce setComputePipelineState:gfxCompPso];
        [tce setBuffer:icb->_backingBuffer offset:0 atIndex:0];
        [tce setBuffer:ib2Buf offset:0 atIndex:1];
        [tce setBuffer:scratchBuf offset:0 atIndex:2];
        [tce setBuffer:parentVsDescBuf offset:0 atIndex:3];
        [tce setBuffer:parentFsDescBuf offset:0 atIndex:4];
        [tce setBuffer:dummyRangeBuf offset:(useIndirect ? indirectRangeOff : 0u) atIndex:5];
        [tce setBytes:&params length:sizeof(params) atIndex:6];
        [tce setBuffer:psoArena offset:0 atIndex:7];
        [tce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [tce endEncoding];
    }
    if (!nmv2_icb_cb_end_pre_pass_hoist(cb)) return;

    // 2. Collect all resident BOs so SMMU pins every VA referenced by the generated IB2.
    std::vector<NmV2ResourceInfo> extraRes;
    std::vector<uint8_t> extraWr;
    extraRes.reserve(64u + snap.extraResCount);
    extraWr.reserve(64u + snap.extraResCount);
    NmV2ResourceInfo scRes{};
    if (nmv2_icb_get_buffer_res_info(scratchBuf, &scRes)) {
        append_unique_res(extraRes, extraWr, scRes, 0u);
    }
    append_unique_res(extraRes, extraWr, icb->_backingRes, 0u);
    for (uint32_t i = 0u; i < snap.extraResCount; ++i) {
        append_unique_res(extraRes, extraWr, snap.extraRes[i], snap.extraIsWrite[i]);
    }
    if (!icb->_inheritPipelineState) {
        icb_collect_registered_pso_bos(ctx, NO, extraRes, extraWr);
    }
    icb_collect_cpu_slot_bos(icb, cb, extraRes, extraWr);

    nmv2_icb_cb_retain_object(cb, icb);
    nmv2_icb_cb_retain_object(cb, ib2Buf);
    nmv2_icb_cb_retain_object(cb, scratchBuf);
    nmv2_icb_cb_retain_object(cb, psoArena);
    if (indirectRangeBuf) nmv2_icb_cb_retain_object(cb, indirectRangeBuf);

    // 3. Emit NM_CMD_EXECUTE_INDIRECT_IB2 inside the render pass (disable SDS if !inheritPso).
    (void)nmv2_icb_cb_execute_indirect_ib2(
        cb, ib2Buf, 0ULL, ib2Words, NO, !icb->_inheritPipelineState,
        extraRes.empty() ? nullptr : extraRes.data(),
        extraWr.empty() ? nullptr : extraWr.data(),
        (uint32_t)extraRes.size());
    nmv2_icb_finish_render_encoder_after_ib2(encoder);
}

void nmv2_render_execute_icb_range(id<MTLRenderCommandEncoder> encoder,
                                   id<MTLIndirectCommandBuffer> icbObj,
                                   NSRange executionRange) {
    if (!encoder || ![icbObj isKindOfClass:[NMV2IndirectCommandBuffer class]]) return;
    NMV2IndirectCommandBuffer *icb = (NMV2IndirectCommandBuffer *)icbObj;
    if (icb->_isCompute || executionRange.length == 0u) return;
    if (executionRange.location > icb->_maxCommandCount ||
        executionRange.length > icb->_maxCommandCount - executionRange.location) {
        return;
    }

    const BOOL needGpuPath = icb->_gpuDirty.load(std::memory_order_acquire) || icb_force_gpu_path();
    if (needGpuPath && nmv2_icb_device_chip_id(icb->_device) == NM_ADRENO830_CHIP_ID) {
        icb_execute_render_gpu_ib2(encoder, icb, executionRange.location, executionRange.length, nil, 0u);
        return;
    }

    // Phase A: CPU-encoded direct replay into the active render command encoder.
    std::vector<NMV2IcbRenderSlot> slots;
    std::vector<NMV2IcbCpuRenderRefs> refs;
    {
        std::lock_guard<std::mutex> g(icb->_cpuMu);
        slots.resize(executionRange.length);
        refs.resize(executionRange.length);
        for (NSUInteger i = 0u; i < executionRange.length; ++i) {
            const NSUInteger idx = executionRange.location + i;
            if (NMV2IcbRenderSlot *s = [icb _renderSlotAtIndex:idx]) slots[i] = *s;
            if (idx < icb->_cpuRenderRefs.size()) refs[i] = icb->_cpuRenderRefs[idx];
        }
    }

    for (NSUInteger i = 0u; i < executionRange.length; ++i) {
        const NMV2IcbRenderSlot &s = slots[i];
        const NMV2IcbCpuRenderRefs &r = refs[i];
        if (s.cmd_kind != kNMV2IcbCmdDraw && s.cmd_kind != kNMV2IcbCmdDrawIndexed) continue;
        if (s.v_or_idx_count == 0u || s.instance_count == 0u) continue;
        if (!icb->_inheritPipelineState) {
            if (!r.pso) continue;
            [encoder setRenderPipelineState:r.pso];
        }
        if (!icb->_inheritBuffers) {
            uint32_t vm = s.vbuf_mask;
            while (vm != 0u) {
                const uint32_t b = (uint32_t)__builtin_ctz(vm);
                vm &= (vm - 1u);
                if (b < 31u && r.vbufs[b]) {
                    if ((r.vstrideMask & (1u << b)) != 0u) {
                        [encoder setVertexBuffer:r.vbufs[b]
                                          offset:(NSUInteger)r.voffs[b]
                                 attributeStride:(NSUInteger)r.vstrides[b]
                                         atIndex:(NSUInteger)b];
                    } else {
                        [encoder setVertexBuffer:r.vbufs[b]
                                          offset:(NSUInteger)r.voffs[b]
                                         atIndex:(NSUInteger)b];
                    }
                }
            }
            uint32_t fm = s.fbuf_mask;
            while (fm != 0u) {
                const uint32_t b = (uint32_t)__builtin_ctz(fm);
                fm &= (fm - 1u);
                if (b < 31u && r.fbufs[b]) {
                    [encoder setFragmentBuffer:r.fbufs[b]
                                        offset:(NSUInteger)r.foffs[b]
                                       atIndex:(NSUInteger)b];
                }
            }
        }
        if ((s.flags & (1u << 1u)) != 0u) [encoder setCullMode:(MTLCullMode)(s.state_packed & 0xFFu)];
        if ((s.flags & (1u << 2u)) != 0u) [encoder setFrontFacingWinding:(MTLWinding)((s.state_packed >> 8u) & 0xFFu)];
        if ((s.flags & (1u << 3u)) != 0u) [encoder setTriangleFillMode:(MTLTriangleFillMode)((s.state_packed >> 16u) & 0xFFu)];
        if ((s.flags & (1u << 4u)) != 0u) [encoder setDepthBias:s.depth_bias slopeScale:s.depth_slope clamp:s.depth_clamp];
        if ((s.flags & (1u << 5u)) != 0u) [encoder setDepthClipMode:(MTLDepthClipMode)((s.state_packed >> 24u) & 0xFFu)];
        if ((s.flags & (1u << 6u)) != 0u && r.dss) [encoder setDepthStencilState:r.dss];

        if (s.cmd_kind == kNMV2IcbCmdDraw) {
            [encoder drawPrimitives:(MTLPrimitiveType)s.prim_type
                        vertexStart:(NSUInteger)s.vstart_or_bvtx
                        vertexCount:(NSUInteger)s.v_or_idx_count
                      instanceCount:(NSUInteger)s.instance_count
                       baseInstance:(NSUInteger)s.base_instance];
        } else if (r.indexBuf) {
            [encoder drawIndexedPrimitives:(MTLPrimitiveType)s.prim_type
                                indexCount:(NSUInteger)s.v_or_idx_count
                                 indexType:(s.index_type ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16)
                               indexBuffer:r.indexBuf
                         indexBufferOffset:(NSUInteger)r.indexOff
                             instanceCount:(NSUInteger)s.instance_count
                                baseVertex:(NSInteger)(int32_t)s.vstart_or_bvtx
                              baseInstance:(NSUInteger)s.base_instance];
        }
    }
}

void nmv2_render_execute_icb_indirect(id<MTLRenderCommandEncoder> encoder,
                                      id<MTLIndirectCommandBuffer> icbObj,
                                      id<MTLBuffer> indirectRangeBuffer,
                                      NSUInteger indirectBufferOffset) {
    if (!encoder || ![icbObj isKindOfClass:[NMV2IndirectCommandBuffer class]] || !indirectRangeBuffer) return;
    NMV2IndirectCommandBuffer *icb = (NMV2IndirectCommandBuffer *)icbObj;
    if (icb->_isCompute || icb->_maxCommandCount == 0u) return;
    if ((indirectBufferOffset & 3u) != 0u ||
        indirectBufferOffset > indirectRangeBuffer.length ||
        sizeof(MTLIndirectCommandBufferExecutionRange) > indirectRangeBuffer.length - indirectBufferOffset) {
        return;
    }
    if (nmv2_icb_device_chip_id(icb->_device) == NM_ADRENO830_CHIP_ID) {
        icb_execute_render_gpu_ib2(encoder, icb, 0u, 0u, indirectRangeBuffer, indirectBufferOffset);
        return;
    }
    // Host-mock fallback (no AIR compiler / non-A830 mock): read range from CPU-accessible buffer.
    if (indirectRangeBuffer.contents) {
        MTLIndirectCommandBufferExecutionRange r{};
        memcpy(&r, (const uint8_t *)indirectRangeBuffer.contents + indirectBufferOffset, sizeof(r));
        if (r.location <= icb->_maxCommandCount) {
            const NSUInteger clamped = std::min<NSUInteger>(r.length, icb->_maxCommandCount - r.location);
            nmv2_render_execute_icb_range(encoder, icbObj, NSMakeRange(r.location, clamped));
        }
    }
}

void nmv2_compute_execute_icb_range(id<MTLComputeCommandEncoder> encoder,
                                    id<MTLIndirectCommandBuffer> icbObj,
                                    NSRange executionRange) {
    if (!encoder || ![icbObj isKindOfClass:[NMV2IndirectCommandBuffer class]]) return;
    NMV2IndirectCommandBuffer *icb = (NMV2IndirectCommandBuffer *)icbObj;
    if (!icb->_isCompute || executionRange.length == 0u) return;
    if (executionRange.location > icb->_maxCommandCount ||
        executionRange.length > icb->_maxCommandCount - executionRange.location) {
        return;
    }

    const BOOL needGpuPath = icb->_gpuDirty.load(std::memory_order_acquire) || icb_force_gpu_path();
    if (needGpuPath && nmv2_icb_device_chip_id(icb->_device) == NM_ADRENO830_CHIP_ID) {
        icb_execute_compute_gpu_ib2(encoder, icb, executionRange.location, executionRange.length, nil, 0u);
        return;
    }

    // Phase A: CPU-encoded direct replay into the active compute command encoder.
    std::vector<NMV2IcbComputeSlot> slots;
    std::vector<NMV2IcbCpuComputeRefs> refs;
    {
        std::lock_guard<std::mutex> g(icb->_cpuMu);
        slots.resize(executionRange.length);
        refs.resize(executionRange.length);
        for (NSUInteger i = 0u; i < executionRange.length; ++i) {
            const NSUInteger idx = executionRange.location + i;
            if (NMV2IcbComputeSlot *s = [icb _computeSlotAtIndex:idx]) slots[i] = *s;
            if (idx < icb->_cpuComputeRefs.size()) refs[i] = icb->_cpuComputeRefs[idx];
        }
    }

    for (NSUInteger i = 0u; i < executionRange.length; ++i) {
        const NMV2IcbComputeSlot &s = slots[i];
        const NMV2IcbCpuComputeRefs &r = refs[i];
        if (s.cmd_kind != kNMV2IcbCmdDispatchThreadgroups && s.cmd_kind != kNMV2IcbCmdDispatchThreads) continue;
        if (s.grid[0] == 0u || s.grid[1] == 0u || s.grid[2] == 0u ||
            s.tg[0] == 0u || s.tg[1] == 0u || s.tg[2] == 0u) continue;
        if ((s.flags & 2u) != 0u) {
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        if (!icb->_inheritPipelineState) {
            if (!r.pso) continue;
            [encoder setComputePipelineState:r.pso];
        }
        if (!icb->_inheritBuffers) {
            uint32_t km = s.kbuf_mask;
            while (km != 0u) {
                const uint32_t b = (uint32_t)__builtin_ctz(km);
                km &= (km - 1u);
                if (b < 31u && r.kbufs[b]) {
                    [encoder setBuffer:r.kbufs[b] offset:(NSUInteger)r.koffs[b] atIndex:(NSUInteger)b];
                }
            }
        }
        uint32_t tm = s.ktg_mask;
        while (tm != 0u) {
            const uint32_t b = (uint32_t)__builtin_ctz(tm);
            tm &= (tm - 1u);
            if (b < 31u) {
                [encoder setThreadgroupMemoryLength:(NSUInteger)s.ktg_len[b] atIndex:(NSUInteger)b];
            }
        }
        if ((s.flags & 4u) != 0u) {
            MTLRegion reg = MTLRegionMake3D(
                s.stage_in_orig[0], s.stage_in_orig[1], s.stage_in_orig[2],
                s.stage_in_size[0], s.stage_in_size[1], s.stage_in_size[2]);
            [encoder setStageInRegion:reg];
        }
        const MTLSize gsz = MTLSizeMake(s.grid[0], s.grid[1], s.grid[2]);
        const MTLSize tsz = MTLSizeMake(s.tg[0], s.tg[1], s.tg[2]);
        if (s.cmd_kind == kNMV2IcbCmdDispatchThreadgroups) {
            [encoder dispatchThreadgroups:gsz threadsPerThreadgroup:tsz];
        } else {
            [encoder dispatchThreads:gsz threadsPerThreadgroup:tsz];
        }
    }
}

void nmv2_compute_execute_icb_indirect(id<MTLComputeCommandEncoder> encoder,
                                       id<MTLIndirectCommandBuffer> icbObj,
                                       id<MTLBuffer> indirectRangeBuffer,
                                       NSUInteger indirectBufferOffset) {
    if (!encoder || ![icbObj isKindOfClass:[NMV2IndirectCommandBuffer class]] || !indirectRangeBuffer) return;
    NMV2IndirectCommandBuffer *icb = (NMV2IndirectCommandBuffer *)icbObj;
    if (!icb->_isCompute || icb->_maxCommandCount == 0u) return;
    if ((indirectBufferOffset & 3u) != 0u ||
        indirectBufferOffset > indirectRangeBuffer.length ||
        sizeof(MTLIndirectCommandBufferExecutionRange) > indirectRangeBuffer.length - indirectBufferOffset) {
        return;
    }
    if (nmv2_icb_device_chip_id(icb->_device) == NM_ADRENO830_CHIP_ID) {
        icb_execute_compute_gpu_ib2(encoder, icb, 0u, 0u, indirectRangeBuffer, indirectBufferOffset);
        return;
    }
    if (indirectRangeBuffer.contents) {
        MTLIndirectCommandBufferExecutionRange r{};
        memcpy(&r, (const uint8_t *)indirectRangeBuffer.contents + indirectBufferOffset, sizeof(r));
        if (r.location <= icb->_maxCommandCount) {
            const NSUInteger clamped = std::min<NSUInteger>(r.length, icb->_maxCommandCount - r.location);
            nmv2_compute_execute_icb_range(encoder, icbObj, NSMakeRange(r.location, clamped));
        }
    }
}

// =============================================================================
// Blit Encoder ICB Operations (reset / copy / optimize)
// =============================================================================

void nmv2_blit_reset_icb(id<MTLBlitCommandEncoder> encoder,
                         id<MTLIndirectCommandBuffer> icbObj,
                         NSRange range) {
    if (!encoder || ![icbObj isKindOfClass:[NMV2IndirectCommandBuffer class]]) return;
    NMV2IndirectCommandBuffer *icb = (NMV2IndirectCommandBuffer *)icbObj;
    if (range.length == 0u || !icb->_backingBuffer) return;
    if (range.location > icb->_maxCommandCount || range.length > icb->_maxCommandCount - range.location) return;
    const NSUInteger byteOff = kNMV2IcbHeaderBytes + range.location * kNMV2IcbSlotStride;
    const NSUInteger byteLen = range.length * kNMV2IcbSlotStride;
    [encoder fillBuffer:icb->_backingBuffer range:NSMakeRange(byteOff, byteLen) value:0];
    // Mark GPU-dirty so any subsequent execute in the same CB observes the GPU fill order!
    icb->_gpuDirty.store(true, std::memory_order_release);
}

void nmv2_blit_copy_icb(id<MTLBlitCommandEncoder> encoder,
                        id<MTLIndirectCommandBuffer> sourceObj,
                        NSRange sourceRange,
                        id<MTLIndirectCommandBuffer> destinationObj,
                        NSUInteger destinationIndex) {
    if (!encoder ||
        ![sourceObj isKindOfClass:[NMV2IndirectCommandBuffer class]] ||
        ![destinationObj isKindOfClass:[NMV2IndirectCommandBuffer class]]) {
        return;
    }
    NMV2IndirectCommandBuffer *src = (NMV2IndirectCommandBuffer *)sourceObj;
    NMV2IndirectCommandBuffer *dst = (NMV2IndirectCommandBuffer *)destinationObj;
    if (src->_isCompute != dst->_isCompute || sourceRange.length == 0u) return;
    if (!src->_backingBuffer || !dst->_backingBuffer) return;
    if (sourceRange.location > src->_maxCommandCount ||
        sourceRange.length > src->_maxCommandCount - sourceRange.location ||
        destinationIndex > dst->_maxCommandCount ||
        sourceRange.length > dst->_maxCommandCount - destinationIndex) {
        return;
    }
    const NSUInteger srcOff = kNMV2IcbHeaderBytes + sourceRange.location * kNMV2IcbSlotStride;
    const NSUInteger dstOff = kNMV2IcbHeaderBytes + destinationIndex * kNMV2IcbSlotStride;
    const NSUInteger byteLen = sourceRange.length * kNMV2IcbSlotStride;
    [encoder copyFromBuffer:src->_backingBuffer
               sourceOffset:srcOff
                   toBuffer:dst->_backingBuffer
          destinationOffset:dstOff
                       size:byteLen];
    // Propagate CPU refs so BO residency and host-mock fallback stay intact across copies.
    {
        std::scoped_lock lk(src->_cpuMu, dst->_cpuMu);
        for (NSUInteger i = 0u; i < sourceRange.length; ++i) {
            const NSUInteger si = sourceRange.location + i;
            const NSUInteger di = destinationIndex + i;
            if (src->_isCompute) {
                if (si < src->_cpuComputeRefs.size() && di < dst->_cpuComputeRefs.size()) {
                    dst->_cpuComputeRefs[di] = src->_cpuComputeRefs[si];
                }
            } else {
                if (si < src->_cpuRenderRefs.size() && di < dst->_cpuRenderRefs.size()) {
                    dst->_cpuRenderRefs[di] = src->_cpuRenderRefs[si];
                }
            }
        }
    }
    // Mark destination GPU-dirty so same-CB execution runs strictly after the GPU copy!
    dst->_gpuDirty.store(true, std::memory_order_release);
}

void nmv2_blit_optimize_icb(id<MTLBlitCommandEncoder> encoder,
                            id<MTLIndirectCommandBuffer> icbObj,
                            NSRange range) {
    (void)encoder; (void)icbObj; (void)range;
    // Slots are already compact fixed-stride GPU records; optimize is a valid no-op.
}
