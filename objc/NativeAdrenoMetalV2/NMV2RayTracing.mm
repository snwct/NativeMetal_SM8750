// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "NMV2RayTracing.h"
#import "NMV2Metal4Bridge.h"
#import "NMV2CounterSampleBuffer.h"
#import "NMV2MeshPipeline.h"

#import <objc/runtime.h>
#import <objc/message.h>
#if __has_include("air_to_nir/le_codec.hpp")
#include "air_to_nir/le_codec.hpp"
#else
#include "../../cpp/air-to-nir/include/air_to_nir/le_codec.hpp"
#endif
#include <algorithm>
#include <cstring>
#include <mutex>
#include <vector>

// Shared binary layout with cpp/air-to-nir/src/air_raytracing.inc:
static constexpr uint32_t kNmRtKindBlas = 1u;
static constexpr uint32_t kNmRtKindTlas = 2u;
static constexpr uint32_t kNmRtHeaderBytes = 80u;
static constexpr uint32_t kNmRtNodeBytes = 32u;
static constexpr uint32_t kNmRtTriBytes = 48u;
static constexpr uint32_t kNmRtInstBytes = 160u;

static inline uint64_t nmv2_rt_align_up(uint64_t v, uint64_t a) {
    return (a > 1ULL) ? ((v + a - 1ULL) & ~(a - 1ULL)) : v;
}

static inline uint32_t nmv2_rt_next_pow2_u32(uint32_t v) {
    if (v <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < v && p < (1u << 30)) p <<= 1u;
    return p;
}

struct NmRtLayout {
    BOOL valid = NO;
    BOOL isTlas = NO;
    BOOL allowRefit = NO;
    uint32_t primCount = 0u;
    uint32_t nodeCount = 0u;
    uint32_t internalCount = 0u;
    uint32_t primStride = 0u;
    uint32_t nodesOffset = kNmRtHeaderBytes;
    uint32_t primsOffset = kNmRtHeaderBytes;
    uint32_t refitOffset = kNmRtHeaderBytes;
    uint32_t refitParentOffset = 0u;
    uint32_t refitChildrenOffset = 0u;
    uint32_t refitOrigToSortedOffset = 0u;
    uint64_t totalAsBytes = 256ULL;
    uint64_t compactedBytes = kNmRtHeaderBytes;

    // Build scratch sub-ranges
    uint32_t paddedCount = 1u;
    uint64_t scBoundsOff = 0ULL;
    uint64_t scTempPrimsOff = 0ULL;
    uint64_t scTempAabbOff = 0ULL;
    uint64_t scSortKeysOff = 0ULL;
    uint64_t scSkipAfterOff = 0ULL;
    uint64_t scRangeHiOff = 0ULL;
    uint64_t scVisitOff = 0ULL;
    uint64_t buildScratchBytes = 256ULL;
    uint64_t refitScratchBytes = 256ULL;
};

static BOOL nmv2_rt_vertex_format_info(MTLAttributeFormat fmt,
                                       uint32_t *outFmtCode,
                                       uint32_t *outDefaultStride) {
    switch (fmt) {
        case MTLAttributeFormatInvalid:
        case MTLAttributeFormatFloat3:
            *outFmtCode = 0u; *outDefaultStride = 12u; return YES;
        case MTLAttributeFormatFloat4:
            *outFmtCode = 1u; *outDefaultStride = 16u; return YES;
        case MTLAttributeFormatFloat2:
            *outFmtCode = 2u; *outDefaultStride = 8u;  return YES;
        case MTLAttributeFormatHalf3:
            *outFmtCode = 3u; *outDefaultStride = 6u;  return YES;
        case MTLAttributeFormatHalf4:
            *outFmtCode = 4u; *outDefaultStride = 8u;  return YES;
        case MTLAttributeFormatHalf2:
            *outFmtCode = 5u; *outDefaultStride = 4u;  return YES;
        default:
            return NO;
    }
}

static NmRtLayout nmv2_rt_compute_layout(MTLAccelerationStructureDescriptor *descriptor) {
    NmRtLayout L{};
    if (!descriptor) return L;

    uint64_t totalPrims = 0ULL;
    if ([descriptor isKindOfClass:[MTLPrimitiveAccelerationStructureDescriptor class]]) {
        MTLPrimitiveAccelerationStructureDescriptor *pd =
            (MTLPrimitiveAccelerationStructureDescriptor *)descriptor;
        L.isTlas = NO;
        L.primStride = kNmRtTriBytes;
        for (MTLAccelerationStructureGeometryDescriptor *gd in (pd.geometryDescriptors ?: @[])) {
            if (![gd isKindOfClass:[MTLAccelerationStructureTriangleGeometryDescriptor class]]) {
                // BoundingBox, Curve, and Motion geometry descriptors are honestly unsupported.
                return NmRtLayout{};
            }
            MTLAccelerationStructureTriangleGeometryDescriptor *td =
                (MTLAccelerationStructureTriangleGeometryDescriptor *)gd;
            uint32_t fcode = 0u, fstride = 0u;
            if (!nmv2_rt_vertex_format_info(td.vertexFormat, &fcode, &fstride)) {
                return NmRtLayout{};
            }
            totalPrims += (uint64_t)td.triangleCount;
        }
    } else if ([descriptor isKindOfClass:[MTLInstanceAccelerationStructureDescriptor class]]) {
        MTLInstanceAccelerationStructureDescriptor *idDesc =
            (MTLInstanceAccelerationStructureDescriptor *)descriptor;
        const MTLAccelerationStructureInstanceDescriptorType dt = idDesc.instanceDescriptorType;
        if (dt != MTLAccelerationStructureInstanceDescriptorTypeDefault &&
            dt != MTLAccelerationStructureInstanceDescriptorTypeUserID) {
            return NmRtLayout{};
        }
        L.isTlas = YES;
        L.primStride = kNmRtInstBytes;
        totalPrims = (uint64_t)idDesc.instanceCount;
    } else {
        return NmRtLayout{};
    }

    if (totalPrims > (1ULL << 24)) {
        return NmRtLayout{};
    }

    L.valid = YES;
    L.allowRefit = ((descriptor.usage & MTLAccelerationStructureUsageRefit) != 0);
    L.primCount = (uint32_t)totalPrims;
    L.nodeCount = (L.primCount == 0u) ? 0u : ((L.primCount == 1u) ? 1u : (2u * L.primCount - 1u));
    L.internalCount = (L.primCount >= 2u) ? (L.primCount - 1u) : 0u;

    const uint64_t nodesBytes = (uint64_t)L.nodeCount * kNmRtNodeBytes;
    const uint64_t primsBytes = (uint64_t)L.primCount * L.primStride;
    const uint64_t parentBytes = (uint64_t)L.nodeCount * 4ULL;
    const uint64_t childrenBytes = (uint64_t)L.internalCount * 8ULL;
    const uint64_t mapBytes = (uint64_t)L.primCount * 4ULL;

    L.nodesOffset = kNmRtHeaderBytes;
    L.primsOffset = (uint32_t)nmv2_rt_align_up((uint64_t)L.nodesOffset + nodesBytes, 16ULL);
    L.refitOffset = (uint32_t)nmv2_rt_align_up((uint64_t)L.primsOffset + primsBytes, 16ULL);
    L.refitParentOffset = L.refitOffset;
    L.refitChildrenOffset = L.refitParentOffset + (uint32_t)parentBytes;
    L.refitOrigToSortedOffset = L.refitChildrenOffset + (uint32_t)childrenBytes;

    const uint64_t refitEnd = (uint64_t)L.refitOrigToSortedOffset + mapBytes;
    L.totalAsBytes = std::max<uint64_t>(256ULL, nmv2_rt_align_up(refitEnd, 256ULL));
    L.compactedBytes = std::max<uint64_t>(
        64ULL,
        nmv2_rt_align_up(L.allowRefit ? refitEnd : (uint64_t)L.refitOffset, 64ULL));

    L.paddedCount = nmv2_rt_next_pow2_u32(std::max<uint32_t>(1u, L.primCount));
    uint64_t sc = 0ULL;
    L.scBoundsOff = sc; sc = nmv2_rt_align_up(sc + 64ULL, 64ULL);
    L.scTempPrimsOff = sc; sc = nmv2_rt_align_up(sc + std::max<uint64_t>(1ULL, L.primCount) * L.primStride, 64ULL);
    L.scTempAabbOff = sc; sc = nmv2_rt_align_up(sc + std::max<uint64_t>(1ULL, L.primCount) * 32ULL, 64ULL);
    L.scSortKeysOff = sc; sc = nmv2_rt_align_up(sc + (uint64_t)L.paddedCount * 8ULL, 64ULL);
    L.scSkipAfterOff = sc; sc = nmv2_rt_align_up(sc + std::max<uint64_t>(1ULL, L.primCount) * 4ULL, 64ULL);
    L.scRangeHiOff = sc; sc = nmv2_rt_align_up(sc + std::max<uint64_t>(1ULL, L.nodeCount) * 4ULL, 64ULL);
    L.scVisitOff = sc; sc = nmv2_rt_align_up(sc + std::max<uint64_t>(1ULL, L.primCount) * 4ULL, 64ULL);
    L.buildScratchBytes = std::max<uint64_t>(256ULL, nmv2_rt_align_up(sc, 256ULL));
    L.refitScratchBytes = std::max<uint64_t>(256ULL, nmv2_rt_align_up(std::max<uint64_t>(1ULL, L.primCount) * 4ULL, 256ULL));
    return L;
}

// ============================================================================
// Host-Side Uniform Parameter Structs (100% matching embedded MSL)
// ============================================================================

struct NmRtInitParams {
    uint32_t kind;
    uint32_t node_count;
    uint32_t prim_count;
    uint32_t nodes_offset;
    uint32_t prims_offset;
    uint32_t refit_offset;
    uint32_t flags;
    uint32_t pad0;
    uint64_t compacted_bytes;
};

struct NmRtBlasGeomParams {
    uint32_t tri_count;
    uint32_t tri_base;
    uint32_t geom_id;
    uint32_t flags;
    uint32_t vertex_stride;
    uint32_t vertex_format;
    uint32_t index_mode;
    uint32_t has_xform;
    uint32_t xform_row_major;
    uint32_t is_refit;
    uint32_t refit_orig_to_sorted_off;
    uint32_t dst_nodes_off;
    uint32_t dst_prims_off;
    uint32_t internal_count;
    uint32_t pad0;
    uint32_t pad1;
};

struct NmRtTlasParams {
    uint32_t inst_count;
    uint32_t inst_stride;
    uint32_t has_user_id;
    uint32_t row_major;
    uint32_t blas_table_count;
    uint32_t is_refit;
    uint32_t refit_orig_to_sorted_off;
    uint32_t dst_nodes_off;
    uint32_t dst_prims_off;
    uint32_t internal_count;
    uint32_t pad0;
    uint32_t pad1;
};

struct NmRtBlasRef {
    uint64_t va;
    uint64_t hdr_ptr;
};

struct NmRtSortParams {
    uint32_t prim_count;
    uint32_t padded_count;
    uint32_t k;
    uint32_t j;
};

struct NmRtBuildParams {
    uint32_t prim_count;
    uint32_t node_count;
    uint32_t internal_count;
    uint32_t prim_dwords;
    uint32_t nodes_offset;
    uint32_t prims_offset;
    uint32_t parent_offset;
    uint32_t children_offset;
    uint32_t orig_to_sorted_offset;
    uint32_t pad0;
};

// ============================================================================
// Embedded Portable MSL LBVH2 Builder / Refitter / Compactor Kernels
// ============================================================================

static NSString * const kNmRtBuilderMslSource = @R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint kNmRtMagic = 0x4E4D5254u;
constant uint kNmRtEndNode = 0xFFFFFFFFu;

struct NmRtAccelHeader {
    uint magic;
    uint kind;
    uint node_count;
    uint prim_count;
    uint nodes_offset;
    uint prims_offset;
    uint refit_offset;
    uint flags;
    ulong compacted_bytes;
    uint root_node_idx;
    uint pad0;
    float4 root_bmin;
    float4 root_bmax;
};

struct NmRtBvhNode {
    float bmin_x;
    float bmin_y;
    float bmin_z;
    uint  hit_or_prim;
    float bmax_x;
    float bmax_y;
    float bmax_z;
    uint  miss_next;
};

struct NmRtTriangle {
    float v0_x, v0_y, v0_z;
    uint  prim_id;
    float e1_x, e1_y, e1_z;
    uint  geom_id;
    float e2_x, e2_y, e2_z;
    uint  flags;
};

struct NmRtInstance {
    ulong blas_va;
    uint  instance_id;
    uint  user_id;
    uint  mask;
    uint  options;
    uint  ift_offset;
    uint  pad0;
    float4 o2w_c0;
    float4 o2w_c1;
    float4 o2w_c2;
    float4 o2w_c3;
    float4 w2o_c0;
    float4 w2o_c1;
    float4 w2o_c2;
    float4 w2o_c3;
};

struct NmRtAabb {
    float4 bmin;
    float4 bmax;
};

struct NmRtInitParams {
    uint kind;
    uint node_count;
    uint prim_count;
    uint nodes_offset;
    uint prims_offset;
    uint refit_offset;
    uint flags;
    uint pad0;
    ulong compacted_bytes;
};

struct NmRtBlasGeomParams {
    uint tri_count;
    uint tri_base;
    uint geom_id;
    uint flags;
    uint vertex_stride;
    uint vertex_format;
    uint index_mode;
    uint has_xform;
    uint xform_row_major;
    uint is_refit;
    uint refit_orig_to_sorted_off;
    uint dst_nodes_off;
    uint dst_prims_off;
    uint internal_count;
    uint pad0;
    uint pad1;
};

struct NmRtTlasParams {
    uint inst_count;
    uint inst_stride;
    uint has_user_id;
    uint row_major;
    uint blas_table_count;
    uint is_refit;
    uint refit_orig_to_sorted_off;
    uint dst_nodes_off;
    uint dst_prims_off;
    uint internal_count;
    uint pad0;
    uint pad1;
};

struct NmRtBlasRef {
    ulong va;
    const device uint4 *hdr;
};

struct NmRtSortParams {
    uint prim_count;
    uint padded_count;
    uint k;
    uint j;
};

struct NmRtBuildParams {
    uint prim_count;
    uint node_count;
    uint internal_count;
    uint prim_dwords;
    uint nodes_offset;
    uint prims_offset;
    uint parent_offset;
    uint children_offset;
    uint orig_to_sorted_offset;
    uint pad0;
};

static inline uint nm_float_to_ordered_u32(float f) {
    uint u = as_type<uint>(f);
    uint mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

static inline float nm_ordered_u32_to_float(uint u) {
    uint mask = (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return as_type<float>(u ^ mask);
}

static inline void nm_atomic_expand_bounds(device atomic_uint *gbounds, float3 c) {
    atomic_fetch_min_explicit(&gbounds[0], nm_float_to_ordered_u32(c.x), memory_order_relaxed);
    atomic_fetch_min_explicit(&gbounds[1], nm_float_to_ordered_u32(c.y), memory_order_relaxed);
    atomic_fetch_min_explicit(&gbounds[2], nm_float_to_ordered_u32(c.z), memory_order_relaxed);
    atomic_fetch_max_explicit(&gbounds[3], nm_float_to_ordered_u32(c.x), memory_order_relaxed);
    atomic_fetch_max_explicit(&gbounds[4], nm_float_to_ordered_u32(c.y), memory_order_relaxed);
    atomic_fetch_max_explicit(&gbounds[5], nm_float_to_ordered_u32(c.z), memory_order_relaxed);
}

static inline uint nm_expand_bits10(uint v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

static inline float3 nm_read_vertex(const device uchar *vb, uint idx, uint stride, uint fmt) {
    const device uchar *p = vb + ulong(idx) * ulong(stride);
    if (fmt == 0u || fmt == 1u) {
        const device float *fp = (const device float *)p;
        return float3(fp[0], fp[1], fp[2]);
    } else if (fmt == 2u) {
        const device float *fp = (const device float *)p;
        return float3(fp[0], fp[1], 0.0f);
    } else if (fmt == 3u || fmt == 4u) {
        const device half *hp = (const device half *)p;
        return float3(float(hp[0]), float(hp[1]), float(hp[2]));
    } else {
        const device half *hp = (const device half *)p;
        return float3(float(hp[0]), float(hp[1]), 0.0f);
    }
}

static inline float3 nm_xform_mat4x3(const device float *xf, uint row_major, float3 v) {
    float3 c0, c1, c2, c3;
    if (row_major != 0u) {
        c0 = float3(xf[0], xf[4], xf[8]);
        c1 = float3(xf[1], xf[5], xf[9]);
        c2 = float3(xf[2], xf[6], xf[10]);
        c3 = float3(xf[3], xf[7], xf[11]);
    } else {
        c0 = float3(xf[0], xf[1], xf[2]);
        c1 = float3(xf[3], xf[4], xf[5]);
        c2 = float3(xf[6], xf[7], xf[8]);
        c3 = float3(xf[9], xf[10], xf[11]);
    }
    return c0 * v.x + c1 * v.y + c2 * v.z + c3;
}

kernel void nm_rt_init_header_and_bounds(
    constant NmRtInitParams &p [[buffer(0)]],
    device NmRtAccelHeader *hdr [[buffer(1)]],
    device uint *gbounds [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    hdr->magic = kNmRtMagic;
    hdr->kind = p.kind;
    hdr->node_count = p.node_count;
    hdr->prim_count = p.prim_count;
    hdr->nodes_offset = p.nodes_offset;
    hdr->prims_offset = p.prims_offset;
    hdr->refit_offset = p.refit_offset;
    hdr->flags = p.flags;
    hdr->compacted_bytes = p.compacted_bytes;
    hdr->root_node_idx = 0u;
    hdr->pad0 = 0u;
    hdr->root_bmin = float4(0.0f);
    hdr->root_bmax = float4(0.0f);
    gbounds[0] = 0xFFFFFFFFu;
    gbounds[1] = 0xFFFFFFFFu;
    gbounds[2] = 0xFFFFFFFFu;
    gbounds[3] = 0x00000000u;
    gbounds[4] = 0x00000000u;
    gbounds[5] = 0x00000000u;
}

kernel void nm_rt_blas_extract_geom(
    constant NmRtBlasGeomParams &p [[buffer(0)]],
    const device uchar *vb [[buffer(1)]],
    const device uchar *ib [[buffer(2)]],
    const device float *xf [[buffer(3)]],
    device uchar *out_prims_buf [[buffer(4)]],
    device uchar *out_aabb_or_as [[buffer(5)]],
    device atomic_uint *gbounds [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.tri_count) return;
    uint i0, i1, i2;
    if (p.index_mode == 1u) {
        const device ushort *ip = (const device ushort *)ib;
        i0 = uint(ip[3u * tid + 0u]);
        i1 = uint(ip[3u * tid + 1u]);
        i2 = uint(ip[3u * tid + 2u]);
    } else if (p.index_mode == 2u) {
        const device uint *ip = (const device uint *)ib;
        i0 = ip[3u * tid + 0u];
        i1 = ip[3u * tid + 1u];
        i2 = ip[3u * tid + 2u];
    } else {
        i0 = 3u * tid + 0u;
        i1 = 3u * tid + 1u;
        i2 = 3u * tid + 2u;
    }

    float3 v0 = nm_read_vertex(vb, i0, p.vertex_stride, p.vertex_format);
    float3 v1 = nm_read_vertex(vb, i1, p.vertex_stride, p.vertex_format);
    float3 v2 = nm_read_vertex(vb, i2, p.vertex_stride, p.vertex_format);
    if (p.has_xform != 0u) {
        v0 = nm_xform_mat4x3(xf, p.xform_row_major, v0);
        v1 = nm_xform_mat4x3(xf, p.xform_row_major, v1);
        v2 = nm_xform_mat4x3(xf, p.xform_row_major, v2);
    }

    float3 e1 = v1 - v0;
    float3 e2 = v2 - v0;
    float3 bmin = min(v0, min(v1, v2));
    float3 bmax = max(v0, max(v1, v2));

    NmRtTriangle tri;
    tri.v0_x = v0.x; tri.v0_y = v0.y; tri.v0_z = v0.z; tri.prim_id = tid;
    tri.e1_x = e1.x; tri.e1_y = e1.y; tri.e1_z = e1.z; tri.geom_id = p.geom_id;
    tri.e2_x = e2.x; tri.e2_y = e2.y; tri.e2_z = e2.z; tri.flags = p.flags;

    uint gidx = p.tri_base + tid;
    if (p.is_refit == 0u) {
        ((device NmRtTriangle *)out_prims_buf)[gidx] = tri;
        device NmRtAabb *aabbs = (device NmRtAabb *)out_aabb_or_as;
        aabbs[gidx].bmin = float4(bmin, 0.0f);
        aabbs[gidx].bmax = float4(bmax, 0.0f);
        nm_atomic_expand_bounds(gbounds, 0.5f * (bmin + bmax));
    } else {
        uint sidx = ((const device uint *)(out_aabb_or_as + p.refit_orig_to_sorted_off))[gidx];
        ((device NmRtTriangle *)(out_aabb_or_as + p.dst_prims_off))[sidx] = tri;
        device NmRtBvhNode *nodes = (device NmRtBvhNode *)(out_aabb_or_as + p.dst_nodes_off);
        uint leaf = p.internal_count + sidx;
        nodes[leaf].bmin_x = bmin.x; nodes[leaf].bmin_y = bmin.y; nodes[leaf].bmin_z = bmin.z;
        nodes[leaf].bmax_x = bmax.x; nodes[leaf].bmax_y = bmax.y; nodes[leaf].bmax_z = bmax.z;
        if (p.internal_count == 0u) {
            device NmRtAccelHeader *hdr = (device NmRtAccelHeader *)out_aabb_or_as;
            hdr->root_bmin = float4(bmin, 0.0f);
            hdr->root_bmax = float4(bmax, 0.0f);
        }
    }
}

kernel void nm_rt_tlas_extract(
    constant NmRtTlasParams &p [[buffer(0)]],
    const device uchar *inst_buf [[buffer(1)]],
    const device NmRtBlasRef *blas_refs [[buffer(2)]],
    device uchar *out_prims_buf [[buffer(3)]],
    device uchar *out_aabb_or_as [[buffer(4)]],
    device atomic_uint *gbounds [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.inst_count) return;
    const device uchar *base = inst_buf + ulong(tid) * ulong(p.inst_stride);
    const device float *fm = (const device float *)base;
    const device uint *um = (const device uint *)(base + 48u);

    float3 c0, c1, c2, c3;
    if (p.row_major != 0u) {
        c0 = float3(fm[0], fm[4], fm[8]);
        c1 = float3(fm[1], fm[5], fm[9]);
        c2 = float3(fm[2], fm[6], fm[10]);
        c3 = float3(fm[3], fm[7], fm[11]);
    } else {
        c0 = float3(fm[0], fm[1], fm[2]);
        c1 = float3(fm[3], fm[4], fm[5]);
        c2 = float3(fm[6], fm[7], fm[8]);
        c3 = float3(fm[9], fm[10], fm[11]);
    }

    uint opts = um[0];
    uint mask = um[1];
    uint ift_off = um[2];
    uint as_idx = um[3];
    uint user_id = (p.has_user_id != 0u) ? um[4] : tid;

    // Exact 3x4 affine inverse via cofactor/adjugate
    float3 r0 = cross(c1, c2);
    float3 r1 = cross(c2, c0);
    float3 r2 = cross(c0, c1);
    float det = dot(c0, r0);

    float3 ic0 = float3(1.0f, 0.0f, 0.0f);
    float3 ic1 = float3(0.0f, 1.0f, 0.0f);
    float3 ic2 = float3(0.0f, 0.0f, 1.0f);
    float3 ic3 = float3(0.0f, 0.0f, 0.0f);
    bool valid_inst = (fabs(det) > 1.0e-20f) && (mask != 0u) && (as_idx < p.blas_table_count);

    ulong blas_va = 0UL;
    float3 bmin = float3(0.0f);
    float3 bmax = float3(0.0f);

    if (valid_inst) {
        float inv_det = 1.0f / det;
        ic0 = float3(r0.x, r1.x, r2.x) * inv_det;
        ic1 = float3(r0.y, r1.y, r2.y) * inv_det;
        ic2 = float3(r0.z, r1.z, r2.z) * inv_det;
        ic3 = -(ic0 * c3.x + ic1 * c3.y + ic2 * c3.z);

        NmRtBlasRef bref = blas_refs[as_idx];
        if (bref.va != 0UL) {
            uint4 h0 = bref.hdr[0];
            if (h0.x == kNmRtMagic && h0.z != 0u) {
                blas_va = bref.va;
                float3 lbmin = as_type<float4>(bref.hdr[3]).xyz;
                float3 lbmax = as_type<float4>(bref.hdr[4]).xyz;
                // Arvo exact transformed AABB + small epsilon for inverse rounding
                float3 xa = c0 * lbmin.x, xb = c0 * lbmax.x;
                float3 ya = c1 * lbmin.y, yb = c1 * lbmax.y;
                float3 za = c2 * lbmin.z, zb = c2 * lbmax.z;
                bmin = c3 + min(xa, xb) + min(ya, yb) + min(za, zb) - float3(1.0e-5f);
                bmax = c3 + max(xa, xb) + max(ya, yb) + max(za, zb) + float3(1.0e-5f);
            }
        }
    }

    NmRtInstance inst;
    inst.blas_va = blas_va;
    inst.instance_id = tid;
    inst.user_id = user_id;
    inst.mask = mask;
    inst.options = opts;
    inst.ift_offset = ift_off;
    inst.pad0 = 0u;
    inst.o2w_c0 = float4(c0, 0.0f);
    inst.o2w_c1 = float4(c1, 0.0f);
    inst.o2w_c2 = float4(c2, 0.0f);
    inst.o2w_c3 = float4(c3, 0.0f);
    inst.w2o_c0 = float4(ic0, 0.0f);
    inst.w2o_c1 = float4(ic1, 0.0f);
    inst.w2o_c2 = float4(ic2, 0.0f);
    inst.w2o_c3 = float4(ic3, 0.0f);

    if (p.is_refit == 0u) {
        ((device NmRtInstance *)out_prims_buf)[tid] = inst;
        device NmRtAabb *aabbs = (device NmRtAabb *)out_aabb_or_as;
        aabbs[tid].bmin = float4(bmin, 0.0f);
        aabbs[tid].bmax = float4(bmax, 0.0f);
        nm_atomic_expand_bounds(gbounds, 0.5f * (bmin + bmax));
    } else {
        uint sidx = ((const device uint *)(out_aabb_or_as + p.refit_orig_to_sorted_off))[tid];
        ((device NmRtInstance *)(out_aabb_or_as + p.dst_prims_off))[sidx] = inst;
        device NmRtBvhNode *nodes = (device NmRtBvhNode *)(out_aabb_or_as + p.dst_nodes_off);
        uint leaf = p.internal_count + sidx;
        nodes[leaf].bmin_x = bmin.x; nodes[leaf].bmin_y = bmin.y; nodes[leaf].bmin_z = bmin.z;
        nodes[leaf].bmax_x = bmax.x; nodes[leaf].bmax_y = bmax.y; nodes[leaf].bmax_z = bmax.z;
        if (p.internal_count == 0u) {
            device NmRtAccelHeader *hdr = (device NmRtAccelHeader *)out_aabb_or_as;
            hdr->root_bmin = float4(bmin, 0.0f);
            hdr->root_bmax = float4(bmax, 0.0f);
        }
    }
}

kernel void nm_rt_morton_keys(
    constant NmRtSortParams &p [[buffer(0)]],
    const device NmRtAabb *aabbs [[buffer(1)]],
    const device uint *gbounds [[buffer(2)]],
    device uint2 *keys [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.padded_count) return;
    if (tid >= p.prim_count) {
        keys[tid] = uint2(0xFFFFFFFFu, 0xFFFFFFFFu);
        return;
    }
    float3 gmin = float3(nm_ordered_u32_to_float(gbounds[0]),
                         nm_ordered_u32_to_float(gbounds[1]),
                         nm_ordered_u32_to_float(gbounds[2]));
    float3 gmax = float3(nm_ordered_u32_to_float(gbounds[3]),
                         nm_ordered_u32_to_float(gbounds[4]),
                         nm_ordered_u32_to_float(gbounds[5]));
    float3 ext = max(gmax - gmin, float3(1.0e-12f));
    float3 c = 0.5f * (aabbs[tid].bmin.xyz + aabbs[tid].bmax.xyz);
    float3 n = clamp((c - gmin) / ext, float3(0.0f), float3(1.0f));
    uint x = min(uint(n.x * 1024.0f), 1023u);
    uint y = min(uint(n.y * 1024.0f), 1023u);
    uint z = min(uint(n.z * 1024.0f), 1023u);
    uint morton = (nm_expand_bits10(x) << 2u) | (nm_expand_bits10(y) << 1u) | nm_expand_bits10(z);
    keys[tid] = uint2(morton, tid);
}

kernel void nm_rt_bitonic_local(
    constant NmRtSortParams &p [[buffer(0)]],
    device uint2 *keys [[buffer(1)]],
    uint lid [[thread_index_in_threadgroup]],
    uint blk [[threadgroup_position_in_grid]])
{
    threadgroup uint2 s_keys[256];
    uint gid = blk * 256u + lid;
    s_keys[lid] = (gid < p.padded_count) ? keys[gid] : uint2(0xFFFFFFFFu, 0xFFFFFFFFu);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool block_asc = (p.padded_count <= 256u) ? true : ((blk & 1u) == 0u);
    for (uint sub_k = 2u; sub_k <= 256u; sub_k <<= 1u) {
        for (uint j = sub_k >> 1u; j >= 1u; j >>= 1u) {
            uint ixj = lid ^ j;
            if (ixj > lid) {
                bool asc = (sub_k == 256u) ? block_asc : ((lid & sub_k) == 0u);
                uint2 a = s_keys[lid];
                uint2 b = s_keys[ixj];
                bool a_gt_b = (a.x > b.x) || (a.x == b.x && a.y > b.y);
                if (asc ? a_gt_b : !a_gt_b) {
                    s_keys[lid] = b;
                    s_keys[ixj] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (gid < p.padded_count) {
        keys[gid] = s_keys[lid];
    }
}

kernel void nm_rt_bitonic_global_step(
    constant NmRtSortParams &p [[buffer(0)]],
    device uint2 *keys [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= (p.padded_count >> 1u)) return;
    uint low_mask = p.j - 1u;
    uint i0 = ((tid & ~low_mask) << 1u) | (tid & low_mask);
    uint i1 = i0 | p.j;
    bool asc = ((i0 & p.k) == 0u);
    uint2 a = keys[i0];
    uint2 b = keys[i1];
    bool a_gt_b = (a.x > b.x) || (a.x == b.x && a.y > b.y);
    if (asc ? a_gt_b : !a_gt_b) {
        keys[i0] = b;
        keys[i1] = a;
    }
}

kernel void nm_rt_bitonic_local_merge(
    constant NmRtSortParams &p [[buffer(0)]],
    device uint2 *keys [[buffer(1)]],
    uint lid [[thread_index_in_threadgroup]],
    uint blk [[threadgroup_position_in_grid]])
{
    threadgroup uint2 s_keys[256];
    uint gid = blk * 256u + lid;
    s_keys[lid] = (gid < p.padded_count) ? keys[gid] : uint2(0xFFFFFFFFu, 0xFFFFFFFFu);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool asc = (((blk * 256u) & p.k) == 0u);
    for (uint j = 128u; j >= 1u; j >>= 1u) {
        uint ixj = lid ^ j;
        if (ixj > lid) {
            uint2 a = s_keys[lid];
            uint2 b = s_keys[ixj];
            bool a_gt_b = (a.x > b.x) || (a.x == b.x && a.y > b.y);
            if (asc ? a_gt_b : !a_gt_b) {
                s_keys[lid] = b;
                s_keys[ixj] = a;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (gid < p.padded_count) {
        keys[gid] = s_keys[lid];
    }
}

kernel void nm_rt_lbvh_build_leaves(
    constant NmRtBuildParams &p [[buffer(0)]],
    const device uint2 *keys [[buffer(1)]],
    const device uint *temp_prims [[buffer(2)]],
    const device NmRtAabb *temp_aabbs [[buffer(3)]],
    device uchar *dst_as [[buffer(4)]],
    device uint *range_hi [[buffer(5)]],
    uint k [[thread_position_in_grid]])
{
    if (k >= p.prim_count) return;
    uint orig = keys[k].y;

    device uint *dst_prims = (device uint *)(dst_as + p.prims_offset);
    uint src_base = orig * p.prim_dwords;
    uint dst_base = k * p.prim_dwords;
    for (uint w = 0u; w < p.prim_dwords; ++w) {
        dst_prims[dst_base + w] = temp_prims[src_base + w];
    }

    device uint *orig_to_sorted = (device uint *)(dst_as + p.orig_to_sorted_offset);
    orig_to_sorted[orig] = k;

    device NmRtBvhNode *nodes = (device NmRtBvhNode *)(dst_as + p.nodes_offset);
    uint leaf = p.internal_count + k;
    float3 bmin = temp_aabbs[orig].bmin.xyz;
    float3 bmax = temp_aabbs[orig].bmax.xyz;
    nodes[leaf].bmin_x = bmin.x; nodes[leaf].bmin_y = bmin.y; nodes[leaf].bmin_z = bmin.z;
    nodes[leaf].hit_or_prim = 0x80000000u | k;
    nodes[leaf].bmax_x = bmax.x; nodes[leaf].bmax_y = bmax.y; nodes[leaf].bmax_z = bmax.z;
    nodes[leaf].miss_next = kNmRtEndNode;
    range_hi[leaf] = k;

    if (p.prim_count == 1u) {
        device uint *parent = (device uint *)(dst_as + p.parent_offset);
        parent[0] = kNmRtEndNode;
        device NmRtAccelHeader *hdr = (device NmRtAccelHeader *)dst_as;
        hdr->root_bmin = float4(bmin, 0.0f);
        hdr->root_bmax = float4(bmax, 0.0f);
    }
}

static inline int nm_karras_delta(const device uint2 *keys, int n, int i, int j) {
    if (j < 0 || j >= n) return -1;
    uint ki = keys[i].x;
    uint kj = keys[j].x;
    if (ki != kj) return int(clz(ki ^ kj));
    return 32 + int(clz(uint(i) ^ uint(j)));
}

kernel void nm_rt_lbvh_build_internal(
    constant NmRtBuildParams &p [[buffer(0)]],
    const device uint2 *keys [[buffer(1)]],
    device uchar *dst_as [[buffer(2)]],
    device uint *skip_after [[buffer(3)]],
    device uint *range_hi [[buffer(4)]],
    device uint *visit [[buffer(5)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.internal_count) return;
    int n = int(p.prim_count);
    int i = int(idx);

    int d = (nm_karras_delta(keys, n, i, i + 1) - nm_karras_delta(keys, n, i, i - 1)) >= 0 ? 1 : -1;
    int dmin = nm_karras_delta(keys, n, i, i - d);

    int lmax = 2;
    while (nm_karras_delta(keys, n, i, i + lmax * d) > dmin) {
        lmax <<= 1;
    }

    int l = 0;
    for (int t = lmax >> 1; t >= 1; t >>= 1) {
        if (nm_karras_delta(keys, n, i, i + (l + t) * d) > dmin) {
            l += t;
        }
    }
    int j = i + l * d;

    int dnode = nm_karras_delta(keys, n, i, j);
    int s = 0;
    int t = l;
    do {
        t = (t + 1) >> 1;
        if ((s + t) < l && nm_karras_delta(keys, n, i, i + (s + t) * d) > dnode) {
            s += t;
        }
    } while (t > 1);
    int gamma = i + s * d + min(d, 0);

    int lo = min(i, j);
    int hi = max(i, j);
    uint left = (lo == gamma) ? (p.internal_count + uint(gamma)) : uint(gamma);
    uint right = (hi == gamma + 1) ? (p.internal_count + uint(gamma + 1)) : uint(gamma + 1);

    device NmRtBvhNode *nodes = (device NmRtBvhNode *)(dst_as + p.nodes_offset);
    device uint *parent = (device uint *)(dst_as + p.parent_offset);
    device uint *children = (device uint *)(dst_as + p.children_offset);

    nodes[idx].hit_or_prim = left;
    children[2u * idx + 0u] = left;
    children[2u * idx + 1u] = right;
    parent[left] = idx;
    parent[right] = idx;
    if (idx == 0u) parent[0] = kNmRtEndNode;
    range_hi[idx] = uint(hi);
    skip_after[gamma] = right;
    visit[idx] = 0u;
}

kernel void nm_rt_lbvh_link_skip(
    constant NmRtBuildParams &p [[buffer(0)]],
    const device uint *skip_after [[buffer(1)]],
    const device uint *range_hi [[buffer(2)]],
    device uchar *dst_as [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.node_count) return;
    uint hi = range_hi[tid];
    device NmRtBvhNode *nodes = (device NmRtBvhNode *)(dst_as + p.nodes_offset);
    nodes[tid].miss_next = (hi + 1u >= p.prim_count) ? kNmRtEndNode : skip_after[hi];
}

kernel void nm_rt_bvh_refit(
    constant NmRtBuildParams &p [[buffer(0)]],
    device uchar *dst_as [[buffer(1)]],
    device atomic_uint *visit [[buffer(2)]],
    uint k [[thread_position_in_grid]])
{
    if (k >= p.prim_count || p.internal_count == 0u) return;
    device atomic_uint *node_words = (device atomic_uint *)(dst_as + p.nodes_offset);
    const device uint *parent = (const device uint *)(dst_as + p.parent_offset);
    const device uint *children = (const device uint *)(dst_as + p.children_offset);

    uint cur = parent[p.internal_count + k];
    while (cur != kNmRtEndNode) {
        uint prev = atomic_fetch_add_explicit(&visit[cur], 1u, memory_order_relaxed);
        if (prev == 0u) break;

        uint lc = children[2u * cur + 0u];
        uint rc = children[2u * cur + 1u];
        uint lb = lc * 8u;
        uint rb = rc * 8u;
        // Hardware atomics bypass per-SP L1 and execute coherently in L2/UCHE in program order,
        // guaranteeing visibility of child AABBs written by sibling waves on other SP cores.
        float3 lmin = float3(as_type<float>(atomic_fetch_or_explicit(&node_words[lb + 0u], 0u, memory_order_relaxed)),
                             as_type<float>(atomic_fetch_or_explicit(&node_words[lb + 1u], 0u, memory_order_relaxed)),
                             as_type<float>(atomic_fetch_or_explicit(&node_words[lb + 2u], 0u, memory_order_relaxed)));
        float3 lmax = float3(as_type<float>(atomic_fetch_or_explicit(&node_words[lb + 4u], 0u, memory_order_relaxed)),
                             as_type<float>(atomic_fetch_or_explicit(&node_words[lb + 5u], 0u, memory_order_relaxed)),
                             as_type<float>(atomic_fetch_or_explicit(&node_words[lb + 6u], 0u, memory_order_relaxed)));
        float3 rmin = float3(as_type<float>(atomic_fetch_or_explicit(&node_words[rb + 0u], 0u, memory_order_relaxed)),
                             as_type<float>(atomic_fetch_or_explicit(&node_words[rb + 1u], 0u, memory_order_relaxed)),
                             as_type<float>(atomic_fetch_or_explicit(&node_words[rb + 2u], 0u, memory_order_relaxed)));
        float3 rmax = float3(as_type<float>(atomic_fetch_or_explicit(&node_words[rb + 4u], 0u, memory_order_relaxed)),
                             as_type<float>(atomic_fetch_or_explicit(&node_words[rb + 5u], 0u, memory_order_relaxed)),
                             as_type<float>(atomic_fetch_or_explicit(&node_words[rb + 6u], 0u, memory_order_relaxed)));
        float3 mn = min(lmin, rmin);
        float3 mx = max(lmax, rmax);
        uint cb = cur * 8u;
        atomic_exchange_explicit(&node_words[cb + 0u], as_type<uint>(mn.x), memory_order_relaxed);
        atomic_exchange_explicit(&node_words[cb + 1u], as_type<uint>(mn.y), memory_order_relaxed);
        atomic_exchange_explicit(&node_words[cb + 2u], as_type<uint>(mn.z), memory_order_relaxed);
        atomic_exchange_explicit(&node_words[cb + 4u], as_type<uint>(mx.x), memory_order_relaxed);
        atomic_exchange_explicit(&node_words[cb + 5u], as_type<uint>(mx.y), memory_order_relaxed);
        atomic_exchange_explicit(&node_words[cb + 6u], as_type<uint>(mx.z), memory_order_relaxed);
        if (cur == 0u) {
            device NmRtAccelHeader *hdr = (device NmRtAccelHeader *)dst_as;
            hdr->root_bmin = float4(mn, 0.0f);
            hdr->root_bmax = float4(mx, 0.0f);
        }
        cur = parent[cur];
    }
}

kernel void nm_rt_compact_copy(
    const device uint4 *src [[buffer(0)]],
    device uint4 *dst [[buffer(1)]],
    constant uint &max_vec4 [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= max_vec4) return;
    ulong comp = ((const device ulong *)src)[4]; // offset 32 = compacted_bytes
    if (ulong(tid) * 16UL < comp) {
        dst[tid] = src[tid];
    }
}
)MSL";

// ============================================================================
// Lazy Per-Device Compute Pipeline Cache (Associated Object on MTLDevice)
// ============================================================================

@interface NMV2RayTracingContext : NSObject {
@public
    std::mutex _mu;
    BOOL _compiled;
    id<MTLComputePipelineState> _psoInit;
    id<MTLComputePipelineState> _psoBlasExtract;
    id<MTLComputePipelineState> _psoTlasExtract;
    id<MTLComputePipelineState> _psoMorton;
    id<MTLComputePipelineState> _psoBitonicLocal;
    id<MTLComputePipelineState> _psoBitonicGlobal;
    id<MTLComputePipelineState> _psoBitonicMerge;
    id<MTLComputePipelineState> _psoBuildLeaves;
    id<MTLComputePipelineState> _psoBuildInternal;
    id<MTLComputePipelineState> _psoLinkSkip;
    id<MTLComputePipelineState> _psoRefit;
    id<MTLComputePipelineState> _psoCompactCopy;
    id<MTLBuffer> _dummyBuf;
    NSString *_compileError;
}
- (BOOL)ensureCompiledForDevice:(id<MTLDevice>)device errorOut:(NSString **)errOut;
@end

@implementation NMV2RayTracingContext
- (BOOL)ensureCompiledForDevice:(id<MTLDevice>)device errorOut:(NSString **)errOut {
    std::lock_guard<std::mutex> g(_mu);
    if (_compiled) {
        if (!_psoInit && errOut) *errOut = _compileError;
        return _psoInit != nil;
    }
    _compiled = YES;
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:kNmRtBuilderMslSource options:nil error:&err];
    if (!lib) {
        _compileError = [NSString stringWithFormat:@"raytracing builder MSL compile failed: %@", err.localizedDescription ?: @"unknown"];
        if (errOut) *errOut = _compileError;
        return NO;
    }
    auto makePso = [&](NSString *name) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) return nil;
        NSError *pe = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&pe];
        if (!pso && !_compileError) {
            _compileError = [NSString stringWithFormat:@"raytracing PSO %@ failed: %@", name, pe.localizedDescription ?: @"unknown"];
        }
        return pso;
    };
    _psoInit = makePso(@"nm_rt_init_header_and_bounds");
    _psoBlasExtract = makePso(@"nm_rt_blas_extract_geom");
    _psoTlasExtract = makePso(@"nm_rt_tlas_extract");
    _psoMorton = makePso(@"nm_rt_morton_keys");
    _psoBitonicLocal = makePso(@"nm_rt_bitonic_local");
    _psoBitonicGlobal = makePso(@"nm_rt_bitonic_global_step");
    _psoBitonicMerge = makePso(@"nm_rt_bitonic_local_merge");
    _psoBuildLeaves = makePso(@"nm_rt_lbvh_build_leaves");
    _psoBuildInternal = makePso(@"nm_rt_lbvh_build_internal");
    _psoLinkSkip = makePso(@"nm_rt_lbvh_link_skip");
    _psoRefit = makePso(@"nm_rt_bvh_refit");
    _psoCompactCopy = makePso(@"nm_rt_compact_copy");
    _dummyBuf = [device newBufferWithLength:64u options:MTLResourceStorageModePrivate];

    if (!_psoInit || !_psoBlasExtract || !_psoTlasExtract || !_psoMorton ||
        !_psoBitonicLocal || !_psoBitonicGlobal || !_psoBitonicMerge ||
        !_psoBuildLeaves || !_psoBuildInternal || !_psoLinkSkip ||
        !_psoRefit || !_psoCompactCopy || !_dummyBuf) {
        _psoInit = nil;
        if (!_compileError) _compileError = @"raytracing builder pipeline creation incomplete";
        if (errOut) *errOut = _compileError;
        return NO;
    }
    return YES;
}
@end

static const void *kNmRtContextAssocKey = &kNmRtContextAssocKey;
static std::mutex gNmRtAssocMu;

static NMV2RayTracingContext *nmv2_rt_context_for_device(id<MTLDevice> device) {
    if (!device) return nil;
    std::lock_guard<std::mutex> g(gNmRtAssocMu);
    NMV2RayTracingContext *ctx = objc_getAssociatedObject(device, kNmRtContextAssocKey);
    if (!ctx) {
        ctx = [[NMV2RayTracingContext alloc] init];
        objc_setAssociatedObject(device, kNmRtContextAssocKey, ctx, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    return ctx;
}

// ============================================================================
// NMV2AccelerationStructure
// ============================================================================

@implementation NMV2AccelerationStructure {
@public
    __weak id<MTLDevice> _device;
    id<MTLBuffer> _backingBuffer;
    NSUInteger _size;
    NSString *_label;
    std::mutex _refMu;
    NSArray<id<MTLAccelerationStructure>> *_referencedBLASes;
}

@synthesize label = _label;

- (id<MTLDevice>)device { return _device; }
- (NSUInteger)size { return _size; }
- (id<MTLBuffer>)nmv2BackingBuffer { return _backingBuffer; }
- (NSArray<id<MTLAccelerationStructure>> *)nmv2ReferencedBLASes {
    std::lock_guard<std::mutex> g(_refMu);
    return _referencedBLASes;
}
- (void)_setReferencedBLASes:(NSArray<id<MTLAccelerationStructure>> *)blases {
    std::lock_guard<std::mutex> g(_refMu);
    _referencedBLASes = blases ? [blases copy] : nil;
}

- (MTLResourceID)gpuResourceID {
    const uint64_t va = _backingBuffer ? _backingBuffer.gpuAddress : 0ULL;
    if (va != 0ULL) nm_v2_m4_register_resource_id(va, self);
    return MTLResourceID{va};
}
- (void)dealloc {
    const uint64_t va = _backingBuffer ? _backingBuffer.gpuAddress : 0ULL;
    if (va != 0ULL) nm_v2_m4_unregister_resource_id(va);
}
- (uint64_t)uniqueIdentifier {
    return _backingBuffer ? _backingBuffer.gpuAddress : 0ULL;
}
- (uint64_t)gpuHandle {
    return _backingBuffer ? _backingBuffer.gpuAddress : 0ULL;
}
- (uint64_t)allocationID {
    return _backingBuffer ? _backingBuffer.gpuAddress : 0ULL;
}
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheModeDefaultCache; }
- (MTLStorageMode)storageMode { return MTLStorageModePrivate; }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeTracked; }
- (MTLResourceOptions)resourceOptions { return MTLResourceStorageModePrivate; }
- (MTLResourceOptions)unfilteredResourceOptions { return MTLResourceStorageModePrivate; }
- (NSUInteger)protectionOptions { return 0; }
- (id<MTLHeap>)heap { return nil; }
- (NSUInteger)heapOffset { return 0; }
- (NSUInteger)allocatedSize { return _backingBuffer ? _backingBuffer.allocatedSize : _size; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    return _backingBuffer ? [_backingBuffer setPurgeableState:state] : MTLPurgeableStateNonVolatile;
}
- (void)makeAliasable {}
- (BOOL)isAliasable { return NO; }
- (int)setOwnerWithIdentity:(uint32_t)identity { (void)identity; return 0; }
@end

// ============================================================================
// NMV2IntersectionFunctionTable (G01: separate function & buffer slot tables +
// explicit little-endian GPU backing buffer via nm::le)
// ----------------------------------------------------------------------------
// Metal's MTLIntersectionFunctionTable has two independent index spaces:
//   1. Function table slots [0 .. functionCount-1]:
//      setFunction:atIndex:, setOpaqueTriangleIntersectionFunctionWithSignature:,
//      setOpaqueCurveIntersectionFunctionWithSignature: (and range overloads).
//   2. Buffer / VFT argument slots [0 .. 30]:
//      setBuffer:offset:atIndex:, setVisibleFunctionTable:atBufferIndex: (and
//      range overloads), independent of functionCount.
//
// The table owns a 64B-aligned shared backing buffer serialized with nm::le:
//   +0   Header (32B): magic ('NMIF'), functionCount, bufferSlotCount (31),
//                      flags (bit0=customFn, bit1=opaqueTri, bit2=opaqueCurve),
//                      fnSlotsOffset (528), reserved[3]
//   +32  Buffer/VFT slots (31 x 16B): {u64 gpuVaOrVftId, u64 (kind<<56)|offset}
//   +528 Function slots (functionCount x 16B): {u64 fnHandleId, u64 (kind<<32)|sig}
//
// gpuResourceID is that backing buffer's GPU VA (registered with the Metal 4
// resource-ID table so MTL4ArgumentTable and MTLArgumentEncoder pass a genuine
// non-zero handle).
//
// HONEST LIMIT: the A830 software LBVH2 ray tracer handles opaque/non-opaque
// triangle queries directly; custom (non-opaque) intersection function shaders
// remain unavailable on the GPU path. newIntersectionFunctionWithDescriptor:
// stays fail-closed (MTLLibraryErrorUnsupported), and registering a non-nil
// function handle via setFunction: is recorded and flagged once.
// ============================================================================

@implementation NMV2IntersectionFunctionTable {
@public
    __weak id<MTLDevice> _device;
    NSUInteger _functionCount;
    NSString *_label;
    std::vector<uint32_t> _fnKinds;
    std::vector<uint64_t> _fnSignatures;
    NSMutableArray<id> *_fnObjects;
    uint32_t _bufKinds[kNMV2IftMaxBufferSlots];
    uint64_t _bufOffsets[kNMV2IftMaxBufferSlots];
    NSMutableArray<id> *_bufObjects;
    id<MTLBuffer> _gpuBuffer;
    uint64_t _gpuResourceID;
    std::mutex _lock;
    BOOL _loggedCustomFunction;
}

- (instancetype)initWithDevice:(id<MTLDevice>)device functionCount:(NSUInteger)functionCount {
    self = [super init];
    if (self) {
        _device = device;
        _functionCount = functionCount;
        _fnKinds.assign(functionCount, kNMV2IftEntryEmpty);
        _fnSignatures.assign(functionCount, 0ULL);
        _fnObjects = [[NSMutableArray alloc] initWithCapacity:functionCount];
        for (NSUInteger i = 0; i < functionCount; ++i) [_fnObjects addObject:[NSNull null]];
        std::memset(_bufKinds, 0, sizeof(_bufKinds));
        std::memset(_bufOffsets, 0, sizeof(_bufOffsets));
        _bufObjects = [[NSMutableArray alloc] initWithCapacity:kNMV2IftMaxBufferSlots];
        for (uint32_t i = 0; i < kNMV2IftMaxBufferSlots; ++i) [_bufObjects addObject:[NSNull null]];
    }
    return self;
}

- (NSString *)label {
    std::lock_guard<std::mutex> guard(_lock);
    return _label;
}

- (void)setLabel:(NSString *)label {
    std::lock_guard<std::mutex> guard(_lock);
    _label = label ? [label copy] : nil;
    if (_gpuBuffer) _gpuBuffer.label = _label;
}

- (void)_nmv2SyncGpuBufferLocked {
    if (!_gpuBuffer || !_gpuBuffer.contents) return;
    const size_t totalBytes =
        (size_t)kNMV2IftFnSlotsOffset + (size_t)_functionCount * (size_t)kNMV2IftSlotBytes;
    if (totalBytes > _gpuBuffer.length) return;

    uint32_t flags = 0u;
    for (NSUInteger i = 0; i < _functionCount; ++i) {
        if (_fnKinds[i] == kNMV2IftEntryFunctionHandle) flags |= (1u << 0u);
        else if (_fnKinds[i] == kNMV2IftEntryOpaqueTriangle) flags |= (1u << 1u);
        else if (_fnKinds[i] == kNMV2IftEntryOpaqueCurve) flags |= (1u << 2u);
    }

    std::vector<uint8_t> wire;
    wire.reserve(totalBytes);
    nm::le::put_u32(wire, kNMV2IftHeaderMagic);
    nm::le::put_u32(wire, (uint32_t)_functionCount);
    nm::le::put_u32(wire, kNMV2IftMaxBufferSlots);
    nm::le::put_u32(wire, flags);
    nm::le::put_u32(wire, kNMV2IftFnSlotsOffset);
    nm::le::put_u32(wire, 0u);
    nm::le::put_u32(wire, 0u);
    nm::le::put_u32(wire, 0u);

    for (uint32_t i = 0; i < kNMV2IftMaxBufferSlots; ++i) {
        const uint32_t kind = _bufKinds[i];
        id obj = _bufObjects[i];
        uint64_t a = 0ULL;
        uint64_t b = 0ULL;
        if (kind == kNMV2IftEntryBuffer && obj != [NSNull null]) {
            if ([obj respondsToSelector:@selector(gpuAddress)]) {
                a = ((uint64_t (*)(id, SEL))objc_msgSend)(obj, @selector(gpuAddress));
            }
            b = ((uint64_t)kind << 56u) | (_bufOffsets[i] & 0x00FFFFFFFFFFFFFFULL);
        } else if (kind == kNMV2IftEntryVisibleFunctionTable && obj != [NSNull null]) {
            if ([obj respondsToSelector:@selector(gpuResourceID)]) {
                a = ((MTLResourceID (*)(id, SEL))objc_msgSend)(obj, @selector(gpuResourceID))._impl;
            }
            b = ((uint64_t)kind << 56u);
        }
        nm::le::put_u64(wire, a);
        nm::le::put_u64(wire, b);
    }

    for (NSUInteger i = 0; i < _functionCount; ++i) {
        const uint32_t kind = _fnKinds[i];
        id obj = _fnObjects[i];
        uint64_t a = 0ULL;
        uint64_t b = 0ULL;
        if (kind == kNMV2IftEntryFunctionHandle && obj != [NSNull null]) {
            if ([obj respondsToSelector:@selector(gpuResourceID)]) {
                a = ((MTLResourceID (*)(id, SEL))objc_msgSend)(obj, @selector(gpuResourceID))._impl;
            }
            b = ((uint64_t)kind << 32u);
        } else if (kind == kNMV2IftEntryOpaqueTriangle || kind == kNMV2IftEntryOpaqueCurve) {
            b = ((uint64_t)kind << 32u) | (_fnSignatures[i] & 0xFFFFFFFFULL);
        }
        nm::le::put_u64(wire, a);
        nm::le::put_u64(wire, b);
    }

    std::memcpy(_gpuBuffer.contents, wire.data(), wire.size());
}

- (void)_nmv2SetFnSlotLocked:(NSUInteger)index kind:(uint32_t)kind object:(id _Nullable)obj signature:(uint64_t)sig {
    if (index >= _functionCount) return;
    if (kind == kNMV2IftEntryFunctionHandle && obj == nil) {
        // Setting nil function clears the slot back to empty (Apple MTLIntersectionFunctionTable contract).
        _fnKinds[index] = kNMV2IftEntryEmpty;
        _fnObjects[index] = [NSNull null];
        _fnSignatures[index] = 0ULL;
        return;
    }
    _fnKinds[index] = kind;
    _fnObjects[index] = obj ?: (id)[NSNull null];
    _fnSignatures[index] = sig;
    if (kind == kNMV2IftEntryFunctionHandle && obj != nil && !_loggedCustomFunction) {
        _loggedCustomFunction = YES;
        fprintf(stderr,
            "nmv2: NMV2IntersectionFunctionTable setFunction: recorded CPU-side only; "
            "custom intersection-function GPU dispatch is unsupported on the A830 software RT path\n");
    }
}

- (void)_nmv2SetBufSlotLocked:(NSUInteger)index kind:(uint32_t)kind object:(id _Nullable)obj offset:(uint64_t)offset {
    if (index >= kNMV2IftMaxBufferSlots) return;
    if (obj == nil) {
        _bufKinds[index] = kNMV2IftEntryEmpty;
        _bufObjects[index] = [NSNull null];
        _bufOffsets[index] = 0ULL;
        return;
    }
    _bufKinds[index] = kind;
    _bufObjects[index] = obj;
    _bufOffsets[index] = (kind == kNMV2IftEntryBuffer) ? offset : 0ULL;
}

- (id<MTLDevice>)device { return _device; }
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheModeDefaultCache; }
- (MTLStorageMode)storageMode { return MTLStorageModeShared; }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeTracked; }
- (MTLResourceOptions)resourceOptions { return MTLResourceStorageModeShared; }
- (MTLResourceOptions)unfilteredResourceOptions { return MTLResourceStorageModeShared; }
- (NSUInteger)protectionOptions { return 0; }
- (id<MTLHeap>)heap { return nil; }
- (NSUInteger)heapOffset { return 0; }
- (NSUInteger)allocatedSize {
    std::lock_guard<std::mutex> guard(_lock);
    const NSUInteger bytes =
        (NSUInteger)nmv2_rt_align_up((uint64_t)kNMV2IftFnSlotsOffset + (uint64_t)_functionCount * kNMV2IftSlotBytes, 64ULL);
    return _gpuBuffer ? _gpuBuffer.allocatedSize : bytes;
}
- (MTLResourceID)gpuResourceID {
    std::lock_guard<std::mutex> guard(_lock);
    if (_gpuResourceID != 0ULL) return MTLResourceID{_gpuResourceID};
    if (_gpuBuffer) return MTLResourceID{_gpuBuffer.gpuAddress};
    return MTLResourceID{0ULL};
}
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { (void)state; return MTLPurgeableStateNonVolatile; }
- (void)makeAliasable {}
- (BOOL)isAliasable { return NO; }
- (int)setOwnerWithIdentity:(uint32_t)identity { (void)identity; return 0; }

- (void)nmv2BindGpuBuffer:(id<MTLBuffer>)buffer {
    std::lock_guard<std::mutex> guard(_lock);
    if (_gpuResourceID != 0ULL) {
        nm_v2_m4_unregister_resource_id(_gpuResourceID);
        _gpuResourceID = 0ULL;
    }
    _gpuBuffer = buffer;
    _gpuResourceID = buffer ? buffer.gpuAddress : 0ULL;
    if (_gpuResourceID != 0ULL) nm_v2_m4_register_resource_id(_gpuResourceID, self);
    [self _nmv2SyncGpuBufferLocked];
}
- (void)dealloc {
    if (_gpuResourceID != 0ULL) nm_v2_m4_unregister_resource_id(_gpuResourceID);
}
- (nullable id<MTLBuffer>)nmv2BackingBuffer {
    std::lock_guard<std::mutex> guard(_lock);
    return _gpuBuffer;
}
- (NSArray<id<MTLResource>> *)nmv2ReferencedResources {
    std::lock_guard<std::mutex> guard(_lock);
    NSMutableArray<id<MTLResource>> *res = [[NSMutableArray alloc] init];
    if (_gpuBuffer) [res addObject:_gpuBuffer];
    for (uint32_t i = 0; i < kNMV2IftMaxBufferSlots; ++i) {
        if ((_bufKinds[i] == kNMV2IftEntryBuffer || _bufKinds[i] == kNMV2IftEntryVisibleFunctionTable) &&
            _bufObjects[i] != [NSNull null] &&
            [_bufObjects[i] conformsToProtocol:@protocol(MTLResource)]) {
            [res addObject:(id<MTLResource>)_bufObjects[i]];
        }
    }
    return res;
}
- (NSUInteger)nmv2FunctionCount {
    std::lock_guard<std::mutex> guard(_lock);
    return _functionCount;
}
- (uint32_t)nmv2FunctionKindAtIndex:(NSUInteger)index {
    std::lock_guard<std::mutex> guard(_lock);
    return (index < _fnKinds.size()) ? _fnKinds[index] : kNMV2IftEntryEmpty;
}
- (uint64_t)nmv2FunctionSignatureAtIndex:(NSUInteger)index {
    std::lock_guard<std::mutex> guard(_lock);
    return (index < _fnSignatures.size()) ? _fnSignatures[index] : 0ULL;
}
- (uint32_t)nmv2BufferSlotKindAtIndex:(NSUInteger)index {
    std::lock_guard<std::mutex> guard(_lock);
    return (index < kNMV2IftMaxBufferSlots) ? _bufKinds[index] : kNMV2IftEntryEmpty;
}
- (uint64_t)nmv2BufferSlotOffsetAtIndex:(NSUInteger)index {
    std::lock_guard<std::mutex> guard(_lock);
    return (index < kNMV2IftMaxBufferSlots) ? _bufOffsets[index] : 0ULL;
}
- (BOOL)nmv2HasCustomFunction {
    std::lock_guard<std::mutex> guard(_lock);
    for (uint32_t k : _fnKinds) {
        if (k == kNMV2IftEntryFunctionHandle) return YES;
    }
    return NO;
}

- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    std::lock_guard<std::mutex> guard(_lock);
    [self _nmv2SetBufSlotLocked:index kind:kNMV2IftEntryBuffer object:buffer offset:(uint64_t)offset];
    [self _nmv2SyncGpuBufferLocked];
}
- (void)setBuffers:(const id<MTLBuffer> __nullable [__nonnull])buffers
           offsets:(const NSUInteger [__nonnull])offsets
         withRange:(NSRange)range {
    if (range.length == 0u || range.location > NSUIntegerMax - range.length) return;
    std::lock_guard<std::mutex> guard(_lock);
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self _nmv2SetBufSlotLocked:(range.location + i)
                               kind:kNMV2IftEntryBuffer
                             object:(buffers ? buffers[i] : nil)
                             offset:(offsets ? (uint64_t)offsets[i] : 0ULL)];
    }
    [self _nmv2SyncGpuBufferLocked];
}
- (void)setFunction:(id<MTLFunctionHandle>)function atIndex:(NSUInteger)index {
    std::lock_guard<std::mutex> guard(_lock);
    [self _nmv2SetFnSlotLocked:index kind:kNMV2IftEntryFunctionHandle object:function signature:0ULL];
    [self _nmv2SyncGpuBufferLocked];
}
- (void)setFunctions:(const id<MTLFunctionHandle> __nullable [__nonnull])functions withRange:(NSRange)range {
    if (range.length == 0u || range.location > NSUIntegerMax - range.length) return;
    std::lock_guard<std::mutex> guard(_lock);
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self _nmv2SetFnSlotLocked:(range.location + i)
                              kind:kNMV2IftEntryFunctionHandle
                            object:(functions ? functions[i] : nil)
                         signature:0ULL];
    }
    [self _nmv2SyncGpuBufferLocked];
}
- (void)setOpaqueTriangleIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)signature
                                                   atIndex:(NSUInteger)index {
    std::lock_guard<std::mutex> guard(_lock);
    [self _nmv2SetFnSlotLocked:index kind:kNMV2IftEntryOpaqueTriangle object:nil signature:(uint64_t)signature];
    [self _nmv2SyncGpuBufferLocked];
}
- (void)setOpaqueTriangleIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)signature
                                                 withRange:(NSRange)range {
    if (range.length == 0u || range.location > NSUIntegerMax - range.length) return;
    std::lock_guard<std::mutex> guard(_lock);
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self _nmv2SetFnSlotLocked:(range.location + i)
                              kind:kNMV2IftEntryOpaqueTriangle
                            object:nil
                         signature:(uint64_t)signature];
    }
    [self _nmv2SyncGpuBufferLocked];
}
- (void)setOpaqueCurveIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)signature
                                                   atIndex:(NSUInteger)index {
    std::lock_guard<std::mutex> guard(_lock);
    [self _nmv2SetFnSlotLocked:index kind:kNMV2IftEntryOpaqueCurve object:nil signature:(uint64_t)signature];
    [self _nmv2SyncGpuBufferLocked];
}
- (void)setOpaqueCurveIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)signature
                                                 withRange:(NSRange)range {
    if (range.length == 0u || range.location > NSUIntegerMax - range.length) return;
    std::lock_guard<std::mutex> guard(_lock);
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self _nmv2SetFnSlotLocked:(range.location + i)
                              kind:kNMV2IftEntryOpaqueCurve
                            object:nil
                         signature:(uint64_t)signature];
    }
    [self _nmv2SyncGpuBufferLocked];
}
- (void)setVisibleFunctionTable:(id<MTLVisibleFunctionTable>)functionTable atBufferIndex:(NSUInteger)bufferIndex {
    std::lock_guard<std::mutex> guard(_lock);
    [self _nmv2SetBufSlotLocked:bufferIndex kind:kNMV2IftEntryVisibleFunctionTable object:functionTable offset:0ULL];
    [self _nmv2SyncGpuBufferLocked];
}
- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __nullable [__nonnull])functionTables
                 withBufferRange:(NSRange)bufferRange {
    if (bufferRange.length == 0u || bufferRange.location > NSUIntegerMax - bufferRange.length) return;
    std::lock_guard<std::mutex> guard(_lock);
    for (NSUInteger i = 0; i < bufferRange.length; ++i) {
        [self _nmv2SetBufSlotLocked:(bufferRange.location + i)
                               kind:kNMV2IftEntryVisibleFunctionTable
                             object:(functionTables ? functionTables[i] : nil)
                             offset:0ULL];
    }
    [self _nmv2SyncGpuBufferLocked];
}
@end

// ============================================================================
// NMV2AccelerationStructureCommandEncoder
// ============================================================================

@implementation NMV2AccelerationStructureCommandEncoder {
@public
    __weak id<MTLDevice> _device;
    id<MTLCommandBuffer> _cmdBuf;
    NSString *_label;
    BOOL _ended;
    NSMutableArray<id<MTLFence>> *_updateFences;
    NSMutableArray *_endCounterSamples;
}

@synthesize label = _label;

- (id<MTLDevice>)device { return _device; }
- (void)insertDebugSignpost:(NSString *)string { (void)string; }
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}
- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages
                   beforeStages:(MTLStages)beforeStages {
    (void)afterQueueStages; (void)beforeStages;
    if (_ended || !_cmdBuf) return;
    nm_v2_cb_emit_indirect_read_barrier(_cmdBuf);
}

- (void)updateFence:(id<MTLFence>)fence {
    if (_ended || !fence) return;
    if (!_updateFences) _updateFences = [[NSMutableArray alloc] init];
    [_updateFences addObject:fence];
}

- (void)waitForFence:(id<MTLFence>)fence {
    if (_ended || !fence || !_cmdBuf) return;
    id<MTLComputeCommandEncoder> ce = [_cmdBuf computeCommandEncoder];
    [ce waitForFence:fence];
    [ce endEncoding];
}

- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {
    (void)resource; (void)usage;
}
- (void)useResources:(const id<MTLResource> __nonnull [__nonnull])resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage {
    (void)resources; (void)count; (void)usage;
}
- (void)useHeap:(id<MTLHeap>)heap { (void)heap; }
- (void)useHeaps:(const id<MTLHeap> __nonnull [__nonnull])heaps count:(NSUInteger)count {
    (void)heaps; (void)count;
}

- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)sampleBuffer
                 atSampleIndex:(NSUInteger)sampleIndex
                   withBarrier:(BOOL)barrier {
    if (_ended || !_cmdBuf) return;
    nmv2_counter_emit_sample(_cmdBuf, sampleBuffer, sampleIndex, barrier);
}

static inline void nmv2_rt_dispatch_1d(id<MTLComputeCommandEncoder> ce,
                                       id<MTLComputePipelineState> pso,
                                       uint32_t count) {
    if (count == 0u) return;
    const NSUInteger tgW = std::min<NSUInteger>(pso.maxTotalThreadsPerThreadgroup, 64u);
    const NSUInteger groups = ((NSUInteger)count + tgW - 1u) / tgW;
    [ce setComputePipelineState:pso];
    [ce dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
       threadsPerThreadgroup:MTLSizeMake(tgW, 1u, 1u)];
}

- (BOOL)_encodeExtractIntoEncoder:(id<MTLComputeCommandEncoder>)ce
                              ctx:(NMV2RayTracingContext *)ctx
                           layout:(const NmRtLayout &)L
                       descriptor:(MTLAccelerationStructureDescriptor *)descriptor
                      targetAccel:(NMV2AccelerationStructure *)targetAs
                    outPrimsBuf:(id<MTLBuffer>)outPrimsBuf
                    outPrimsOff:(NSUInteger)outPrimsOff
                 outAabbOrAsBuf:(id<MTLBuffer>)outAabbOrAsBuf
                 outAabbOrAsOff:(NSUInteger)outAabbOrAsOff
                      boundsBuf:(id<MTLBuffer>)boundsBuf
                      boundsOff:(NSUInteger)boundsOff
                        isRefit:(BOOL)isRefit {
    if (!L.isTlas) {
        MTLPrimitiveAccelerationStructureDescriptor *pd =
            (MTLPrimitiveAccelerationStructureDescriptor *)descriptor;
        uint32_t triBase = 0u;
        uint32_t geomId = 0u;
        for (MTLAccelerationStructureGeometryDescriptor *gd in (pd.geometryDescriptors ?: @[])) {
            MTLAccelerationStructureTriangleGeometryDescriptor *td =
                (MTLAccelerationStructureTriangleGeometryDescriptor *)gd;
            const uint32_t tc = (uint32_t)td.triangleCount;
            if (tc > 0u) {
                if (!td.vertexBuffer) {
                    nm_v2_cb_record_error(_cmdBuf, @"BLAS triangle geometry missing vertexBuffer");
                    return NO;
                }
                uint32_t fmtCode = 0u, defStride = 12u;
                if (!nmv2_rt_vertex_format_info(td.vertexFormat, &fmtCode, &defStride)) {
                    nm_v2_cb_record_error(_cmdBuf, @"BLAS triangle geometry unsupported vertexFormat");
                    return NO;
                }
                const uint32_t vstride = td.vertexStride ? (uint32_t)td.vertexStride : defStride;
                uint32_t idxMode = 0u;
                if (td.indexBuffer) {
                    idxMode = (td.indexType == MTLIndexTypeUInt16) ? 1u : 2u;
                }
                BOOL rowMajor = NO;
                if (td.transformationMatrixBuffer &&
                    [td respondsToSelector:@selector(transformationMatrixLayout)]) {
                    rowMajor = (td.transformationMatrixLayout == MTLMatrixLayoutRowMajor);
                }

                NmRtBlasGeomParams gp{};
                gp.tri_count = tc;
                gp.tri_base = triBase;
                gp.geom_id = geomId;
                gp.flags = td.opaque ? 1u : 0u;
                gp.vertex_stride = vstride;
                gp.vertex_format = fmtCode;
                gp.index_mode = idxMode;
                gp.has_xform = td.transformationMatrixBuffer ? 1u : 0u;
                gp.xform_row_major = rowMajor ? 1u : 0u;
                gp.is_refit = isRefit ? 1u : 0u;
                gp.refit_orig_to_sorted_off = L.refitOrigToSortedOffset;
                gp.dst_nodes_off = L.nodesOffset;
                gp.dst_prims_off = L.primsOffset;
                gp.internal_count = L.internalCount;

                [ce setBytes:&gp length:sizeof(gp) atIndex:0];
                [ce setBuffer:td.vertexBuffer offset:td.vertexBufferOffset atIndex:1];
                if (td.indexBuffer) {
                    [ce setBuffer:td.indexBuffer offset:td.indexBufferOffset atIndex:2];
                } else {
                    [ce setBuffer:ctx->_dummyBuf offset:0 atIndex:2];
                }
                if (td.transformationMatrixBuffer) {
                    [ce setBuffer:td.transformationMatrixBuffer offset:td.transformationMatrixBufferOffset atIndex:3];
                } else {
                    [ce setBuffer:ctx->_dummyBuf offset:0 atIndex:3];
                }
                [ce setBuffer:outPrimsBuf offset:outPrimsOff atIndex:4];
                [ce setBuffer:outAabbOrAsBuf offset:outAabbOrAsOff atIndex:5];
                [ce setBuffer:boundsBuf offset:boundsOff atIndex:6];
                nmv2_rt_dispatch_1d(ce, ctx->_psoBlasExtract, tc);
                triBase += tc;
            }
            ++geomId;
        }
        [targetAs _setReferencedBLASes:nil];
        return YES;
    }

    MTLInstanceAccelerationStructureDescriptor *idDesc =
        (MTLInstanceAccelerationStructureDescriptor *)descriptor;
    if (L.primCount > 0u && !idDesc.instanceDescriptorBuffer) {
        nm_v2_cb_record_error(_cmdBuf, @"TLAS missing instanceDescriptorBuffer");
        return NO;
    }
    NSArray<id<MTLAccelerationStructure>> *blases = idDesc.instancedAccelerationStructures ?: @[];
    [targetAs _setReferencedBLASes:blases];

    const NSUInteger blasCount = blases.count;
    id<MTLBuffer> blasRefBuf = ctx->_dummyBuf;
    if (blasCount > 0u) {
        std::vector<NmRtBlasRef> refs(blasCount);
        for (NSUInteger bi = 0u; bi < blasCount; ++bi) {
            id<MTLAccelerationStructure> b = blases[bi];
            id<MTLBuffer> bb = nmv2_rt_accel_backing_buffer(b);
            const uint64_t va = bb ? bb.gpuAddress : 0ULL;
            refs[bi].va = va;
            refs[bi].hdr_ptr = va;
            if (bb) [ce useResource:bb usage:MTLResourceUsageRead];
        }
        blasRefBuf = [_device newBufferWithBytes:refs.data()
                                          length:refs.size() * sizeof(NmRtBlasRef)
                                         options:MTLResourceStorageModeShared];
        if (!blasRefBuf) {
            nm_v2_cb_record_error(_cmdBuf, @"TLAS failed to allocate BLAS VA table");
            return NO;
        }
    }

    const BOOL hasUserId = (idDesc.instanceDescriptorType == MTLAccelerationStructureInstanceDescriptorTypeUserID);
    const uint32_t defStride = hasUserId
        ? (uint32_t)sizeof(MTLAccelerationStructureUserIDInstanceDescriptor)
        : (uint32_t)sizeof(MTLAccelerationStructureInstanceDescriptor);
    const uint32_t istride = idDesc.instanceDescriptorStride ? (uint32_t)idDesc.instanceDescriptorStride : defStride;
    BOOL rowMajor = NO;
    if ([idDesc respondsToSelector:@selector(instanceTransformationMatrixLayout)]) {
        rowMajor = (idDesc.instanceTransformationMatrixLayout == MTLMatrixLayoutRowMajor);
    }

    NmRtTlasParams tp{};
    tp.inst_count = L.primCount;
    tp.inst_stride = istride;
    tp.has_user_id = hasUserId ? 1u : 0u;
    tp.row_major = rowMajor ? 1u : 0u;
    tp.blas_table_count = (uint32_t)blasCount;
    tp.is_refit = isRefit ? 1u : 0u;
    tp.refit_orig_to_sorted_off = L.refitOrigToSortedOffset;
    tp.dst_nodes_off = L.nodesOffset;
    tp.dst_prims_off = L.primsOffset;
    tp.internal_count = L.internalCount;

    [ce setBytes:&tp length:sizeof(tp) atIndex:0];
    [ce setBuffer:idDesc.instanceDescriptorBuffer offset:idDesc.instanceDescriptorBufferOffset atIndex:1];
    [ce setBuffer:blasRefBuf offset:0 atIndex:2];
    [ce setBuffer:outPrimsBuf offset:outPrimsOff atIndex:3];
    [ce setBuffer:outAabbOrAsBuf offset:outAabbOrAsOff atIndex:4];
    [ce setBuffer:boundsBuf offset:boundsOff atIndex:5];
    nmv2_rt_dispatch_1d(ce, ctx->_psoTlasExtract, L.primCount);
    return YES;
}

- (void)buildAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure
                        descriptor:(MTLAccelerationStructureDescriptor *)descriptor
                     scratchBuffer:(id<MTLBuffer>)scratchBuffer
               scratchBufferOffset:(NSUInteger)scratchBufferOffset {
    if (_ended || !_cmdBuf || !_device) return;
    if (![accelerationStructure isKindOfClass:[NMV2AccelerationStructure class]] ||
        !descriptor || !scratchBuffer) {
        nm_v2_cb_record_error(_cmdBuf, @"buildAccelerationStructure: invalid arguments");
        return;
    }
    NMV2AccelerationStructure *dstAs = (NMV2AccelerationStructure *)accelerationStructure;
    id<MTLBuffer> dstBuf = dstAs->_backingBuffer;
    if (!dstBuf) {
        nm_v2_cb_record_error(_cmdBuf, @"buildAccelerationStructure: missing backing buffer");
        return;
    }

    const NmRtLayout L = nmv2_rt_compute_layout(descriptor);
    if (!L.valid) {
        nm_v2_cb_record_error(_cmdBuf, @"buildAccelerationStructure: unsupported descriptor or geometry type");
        return;
    }
    if ((uint64_t)dstBuf.length < L.totalAsBytes ||
        (uint64_t)scratchBufferOffset + L.buildScratchBytes > (uint64_t)scratchBuffer.length) {
        nm_v2_cb_record_error(_cmdBuf, @"buildAccelerationStructure: destination or scratch buffer too small");
        return;
    }

    NMV2RayTracingContext *ctx = nmv2_rt_context_for_device(_device);
    NSString *compileErr = nil;
    if (!ctx || ![ctx ensureCompiledForDevice:_device errorOut:&compileErr]) {
        nm_v2_cb_record_error(_cmdBuf, compileErr ?: @"raytracing builder unavailable");
        return;
    }

    id<MTLComputeCommandEncoder> ce = [_cmdBuf computeCommandEncoder];
    if (!ce) return;

    // Step 1: Initialize header + atomic global bounds
    NmRtInitParams ip{};
    ip.kind = L.isTlas ? kNmRtKindTlas : kNmRtKindBlas;
    ip.node_count = L.nodeCount;
    ip.prim_count = L.primCount;
    ip.nodes_offset = L.nodesOffset;
    ip.prims_offset = L.primsOffset;
    ip.refit_offset = L.refitOffset;
    ip.flags = L.allowRefit ? 1u : 0u;
    ip.compacted_bytes = L.compactedBytes;
    [ce setBytes:&ip length:sizeof(ip) atIndex:0];
    [ce setBuffer:dstBuf offset:0 atIndex:1];
    [ce setBuffer:scratchBuffer offset:(scratchBufferOffset + L.scBoundsOff) atIndex:2];
    [ce setComputePipelineState:ctx->_psoInit];
    [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

    if (L.primCount == 0u) {
        [dstAs _setReferencedBLASes:nil];
        [ce endEncoding];
        nm_v2_cb_emit_indirect_read_barrier(_cmdBuf);
        return;
    }

    // Step 2: Extract primitives + per-prim AABBs + centroid bounds
    if (![self _encodeExtractIntoEncoder:ce
                                     ctx:ctx
                                  layout:L
                              descriptor:descriptor
                             targetAccel:dstAs
                             outPrimsBuf:scratchBuffer
                             outPrimsOff:(NSUInteger)(scratchBufferOffset + L.scTempPrimsOff)
                          outAabbOrAsBuf:scratchBuffer
                          outAabbOrAsOff:(NSUInteger)(scratchBufferOffset + L.scTempAabbOff)
                               boundsBuf:scratchBuffer
                               boundsOff:(NSUInteger)(scratchBufferOffset + L.scBoundsOff)
                                 isRefit:NO]) {
        [ce endEncoding];
        return;
    }
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Step 3: Compute 30-bit Morton codes + pad to power-of-2
    NmRtSortParams sp{};
    sp.prim_count = L.primCount;
    sp.padded_count = L.paddedCount;
    sp.k = 0u;
    sp.j = 0u;
    [ce setBytes:&sp length:sizeof(sp) atIndex:0];
    [ce setBuffer:scratchBuffer offset:(scratchBufferOffset + L.scTempAabbOff) atIndex:1];
    [ce setBuffer:scratchBuffer offset:(scratchBufferOffset + L.scBoundsOff) atIndex:2];
    [ce setBuffer:scratchBuffer offset:(scratchBufferOffset + L.scSortKeysOff) atIndex:3];
    nmv2_rt_dispatch_1d(ce, ctx->_psoMorton, L.paddedCount);
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Step 4: Bitonic sort (local 256-wide blocks + global merge passes if P > 256)
    if (L.primCount > 1u) {
        const NSUInteger numBlocks = std::max<NSUInteger>(1u, (NSUInteger)(L.paddedCount + 255u) / 256u);
        [ce setBytes:&sp length:sizeof(sp) atIndex:0];
        [ce setBuffer:scratchBuffer offset:(scratchBufferOffset + L.scSortKeysOff) atIndex:1];
        [ce setComputePipelineState:ctx->_psoBitonicLocal];
        [ce dispatchThreadgroups:MTLSizeMake(numBlocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

        if (L.paddedCount > 256u) {
            for (uint32_t k = 512u; k <= L.paddedCount; k <<= 1u) {
                for (uint32_t j = k >> 1u; j >= 256u; j >>= 1u) {
                    sp.k = k;
                    sp.j = j;
                    [ce setBytes:&sp length:sizeof(sp) atIndex:0];
                    [ce setBuffer:scratchBuffer offset:(scratchBufferOffset + L.scSortKeysOff) atIndex:1];
                    nmv2_rt_dispatch_1d(ce, ctx->_psoBitonicGlobal, L.paddedCount >> 1u);
                    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                sp.k = k;
                sp.j = 128u;
                [ce setBytes:&sp length:sizeof(sp) atIndex:0];
                [ce setBuffer:scratchBuffer offset:(scratchBufferOffset + L.scSortKeysOff) atIndex:1];
                [ce setComputePipelineState:ctx->_psoBitonicMerge];
                [ce dispatchThreadgroups:MTLSizeMake(numBlocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }
    }

    // Step 5: Build leaves + permute primitives into Morton-sorted order
    NmRtBuildParams bp{};
    bp.prim_count = L.primCount;
    bp.node_count = L.nodeCount;
    bp.internal_count = L.internalCount;
    bp.prim_dwords = L.primStride / 4u;
    bp.nodes_offset = L.nodesOffset;
    bp.prims_offset = L.primsOffset;
    bp.parent_offset = L.refitParentOffset;
    bp.children_offset = L.refitChildrenOffset;
    bp.orig_to_sorted_offset = L.refitOrigToSortedOffset;

    [ce setBytes:&bp length:sizeof(bp) atIndex:0];
    [ce setBuffer:scratchBuffer offset:(scratchBufferOffset + L.scSortKeysOff) atIndex:1];
    [ce setBuffer:scratchBuffer offset:(scratchBufferOffset + L.scTempPrimsOff) atIndex:2];
    [ce setBuffer:scratchBuffer offset:(scratchBufferOffset + L.scTempAabbOff) atIndex:3];
    [ce setBuffer:dstBuf offset:0 atIndex:4];
    [ce setBuffer:scratchBuffer offset:(scratchBufferOffset + L.scRangeHiOff) atIndex:5];
    nmv2_rt_dispatch_1d(ce, ctx->_psoBuildLeaves, L.primCount);

    if (L.primCount >= 2u) {
        // Step 6: Karras 2012 internal radix tree + skip_after[] + zero visit[]
        [ce setBytes:&bp length:sizeof(bp) atIndex:0];
        [ce setBuffer:scratchBuffer offset:(scratchBufferOffset + L.scSortKeysOff) atIndex:1];
        [ce setBuffer:dstBuf offset:0 atIndex:2];
        [ce setBuffer:scratchBuffer offset:(scratchBufferOffset + L.scSkipAfterOff) atIndex:3];
        [ce setBuffer:scratchBuffer offset:(scratchBufferOffset + L.scRangeHiOff) atIndex:4];
        [ce setBuffer:scratchBuffer offset:(scratchBufferOffset + L.scVisitOff) atIndex:5];
        nmv2_rt_dispatch_1d(ce, ctx->_psoBuildInternal, L.internalCount);
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Step 7: Link threaded miss_next skip pointers for all 2N-1 nodes
        [ce setBytes:&bp length:sizeof(bp) atIndex:0];
        [ce setBuffer:scratchBuffer offset:(scratchBufferOffset + L.scSkipAfterOff) atIndex:1];
        [ce setBuffer:scratchBuffer offset:(scratchBufferOffset + L.scRangeHiOff) atIndex:2];
        [ce setBuffer:dstBuf offset:0 atIndex:3];
        nmv2_rt_dispatch_1d(ce, ctx->_psoLinkSkip, L.nodeCount);
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Step 8: Bottom-up AABB propagation + root_bmin/root_bmax
        [ce setBytes:&bp length:sizeof(bp) atIndex:0];
        [ce setBuffer:dstBuf offset:0 atIndex:1];
        [ce setBuffer:scratchBuffer offset:(scratchBufferOffset + L.scVisitOff) atIndex:2];
        nmv2_rt_dispatch_1d(ce, ctx->_psoRefit, L.primCount);
    }

    [ce endEncoding];
    // Flush UCHE to DDR so subsequent TLAS build / blit compact / compute / fragment passes see coherent BVH.
    nm_v2_cb_emit_indirect_read_barrier(_cmdBuf);
}

- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                        descriptor:(MTLAccelerationStructureDescriptor *)descriptor
                       destination:(id<MTLAccelerationStructure>)destinationAccelerationStructure
                     scratchBuffer:(id<MTLBuffer>)scratchBuffer
               scratchBufferOffset:(NSUInteger)scratchBufferOffset {
    [self refitAccelerationStructure:sourceAccelerationStructure
                          descriptor:descriptor
                         destination:destinationAccelerationStructure
                       scratchBuffer:scratchBuffer
                 scratchBufferOffset:scratchBufferOffset
                             options:(MTLAccelerationStructureRefitOptions)0];
}

- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                        descriptor:(MTLAccelerationStructureDescriptor *)descriptor
                       destination:(id<MTLAccelerationStructure>)destinationAccelerationStructure
                     scratchBuffer:(id<MTLBuffer>)scratchBuffer
               scratchBufferOffset:(NSUInteger)scratchBufferOffset
                           options:(MTLAccelerationStructureRefitOptions)options {
    (void)options;
    if (_ended || !_cmdBuf || !_device) return;
    if (![sourceAccelerationStructure isKindOfClass:[NMV2AccelerationStructure class]] || !descriptor) {
        nm_v2_cb_record_error(_cmdBuf, @"refitAccelerationStructure: invalid source or descriptor");
        return;
    }
    NMV2AccelerationStructure *srcAs = (NMV2AccelerationStructure *)sourceAccelerationStructure;
    NMV2AccelerationStructure *dstAs =
        (destinationAccelerationStructure &&
         [destinationAccelerationStructure isKindOfClass:[NMV2AccelerationStructure class]])
            ? (NMV2AccelerationStructure *)destinationAccelerationStructure
            : srcAs;
    id<MTLBuffer> srcBuf = srcAs->_backingBuffer;
    id<MTLBuffer> dstBuf = dstAs->_backingBuffer;
    if (!srcBuf || !dstBuf) {
        nm_v2_cb_record_error(_cmdBuf, @"refitAccelerationStructure: missing backing buffer");
        return;
    }

    const NmRtLayout L = nmv2_rt_compute_layout(descriptor);
    if (!L.valid) {
        nm_v2_cb_record_error(_cmdBuf, @"refitAccelerationStructure: unsupported descriptor");
        return;
    }
    if (L.primCount == 0u) return;

    NMV2RayTracingContext *ctx = nmv2_rt_context_for_device(_device);
    NSString *compileErr = nil;
    if (!ctx || ![ctx ensureCompiledForDevice:_device errorOut:&compileErr]) {
        nm_v2_cb_record_error(_cmdBuf, compileErr ?: @"raytracing builder unavailable");
        return;
    }

    // Out-of-place refit copies existing topology + refit tables into dst first.
    if (dstAs != srcAs) {
        const NSUInteger copyBytes = std::min<NSUInteger>(srcBuf.length, dstBuf.length);
        id<MTLBlitCommandEncoder> blt = [_cmdBuf blitCommandEncoder];
        [blt copyFromBuffer:srcBuf sourceOffset:0 toBuffer:dstBuf destinationOffset:0 size:copyBytes];
        [blt endEncoding];
        nm_v2_cb_emit_indirect_read_barrier(_cmdBuf);
    }

    id<MTLBuffer> visitBuf = scratchBuffer;
    NSUInteger visitOff = scratchBufferOffset;
    if (!visitBuf || (uint64_t)visitOff + L.refitScratchBytes > (uint64_t)visitBuf.length) {
        visitBuf = [_device newBufferWithLength:(NSUInteger)L.refitScratchBytes
                                        options:MTLResourceStorageModePrivate];
        visitOff = 0u;
    }
    if (L.internalCount > 0u) {
        id<MTLBlitCommandEncoder> blt = [_cmdBuf blitCommandEncoder];
        [blt fillBuffer:visitBuf range:NSMakeRange(visitOff, (NSUInteger)L.internalCount * 4u) value:0];
        [blt endEncoding];
        nm_v2_cb_emit_indirect_read_barrier(_cmdBuf);
    }

    id<MTLComputeCommandEncoder> ce = [_cmdBuf computeCommandEncoder];
    if (!ce) return;
    if (![self _encodeExtractIntoEncoder:ce
                                     ctx:ctx
                                  layout:L
                              descriptor:descriptor
                             targetAccel:dstAs
                             outPrimsBuf:dstBuf
                             outPrimsOff:0u
                          outAabbOrAsBuf:dstBuf
                          outAabbOrAsOff:0u
                               boundsBuf:ctx->_dummyBuf
                               boundsOff:0u
                                 isRefit:YES]) {
        [ce endEncoding];
        return;
    }

    if (L.internalCount > 0u) {
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        NmRtBuildParams bp{};
        bp.prim_count = L.primCount;
        bp.node_count = L.nodeCount;
        bp.internal_count = L.internalCount;
        bp.prim_dwords = L.primStride / 4u;
        bp.nodes_offset = L.nodesOffset;
        bp.prims_offset = L.primsOffset;
        bp.parent_offset = L.refitParentOffset;
        bp.children_offset = L.refitChildrenOffset;
        bp.orig_to_sorted_offset = L.refitOrigToSortedOffset;

        [ce setBytes:&bp length:sizeof(bp) atIndex:0];
        [ce setBuffer:dstBuf offset:0 atIndex:1];
        [ce setBuffer:visitBuf offset:visitOff atIndex:2];
        nmv2_rt_dispatch_1d(ce, ctx->_psoRefit, L.primCount);
    }
    [ce endEncoding];
    nm_v2_cb_emit_indirect_read_barrier(_cmdBuf);
}

- (void)copyAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
          toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    if (_ended || !_cmdBuf) return;
    if (![sourceAccelerationStructure isKindOfClass:[NMV2AccelerationStructure class]] ||
        ![destinationAccelerationStructure isKindOfClass:[NMV2AccelerationStructure class]]) {
        return;
    }
    NMV2AccelerationStructure *srcAs = (NMV2AccelerationStructure *)sourceAccelerationStructure;
    NMV2AccelerationStructure *dstAs = (NMV2AccelerationStructure *)destinationAccelerationStructure;
    if (!srcAs->_backingBuffer || !dstAs->_backingBuffer) return;
    [dstAs _setReferencedBLASes:[srcAs nmv2ReferencedBLASes]];
    const NSUInteger bytes = std::min<NSUInteger>(srcAs->_backingBuffer.length, dstAs->_backingBuffer.length);
    id<MTLBlitCommandEncoder> blt = [_cmdBuf blitCommandEncoder];
    [blt copyFromBuffer:srcAs->_backingBuffer sourceOffset:0 toBuffer:dstAs->_backingBuffer destinationOffset:0 size:bytes];
    [blt endEncoding];
    nm_v2_cb_emit_indirect_read_barrier(_cmdBuf);
}

- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)accelerationStructure
                                       toBuffer:(id<MTLBuffer>)buffer
                                         offset:(NSUInteger)offset {
    [self writeCompactedAccelerationStructureSize:accelerationStructure
                                         toBuffer:buffer
                                           offset:offset
                                     sizeDataType:MTLDataTypeUInt];
}

- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)accelerationStructure
                                       toBuffer:(id<MTLBuffer>)buffer
                                         offset:(NSUInteger)offset
                                   sizeDataType:(MTLDataType)sizeDataType {
    if (_ended || !_cmdBuf || !buffer) return;
    if (![accelerationStructure isKindOfClass:[NMV2AccelerationStructure class]]) return;
    NMV2AccelerationStructure *srcAs = (NMV2AccelerationStructure *)accelerationStructure;
    if (!srcAs->_backingBuffer) return;
    // compacted_bytes is stored as a little-endian uint64_t at byte offset 32 in NmRtAccelHeader.
    const NSUInteger copySize = (sizeDataType == MTLDataTypeULong) ? 8u : 4u;
    if (offset + copySize > buffer.length) return;
    id<MTLBlitCommandEncoder> blt = [_cmdBuf blitCommandEncoder];
    [blt copyFromBuffer:srcAs->_backingBuffer sourceOffset:32u toBuffer:buffer destinationOffset:offset size:copySize];
    [blt endEncoding];
    nm_v2_cb_emit_indirect_read_barrier(_cmdBuf);
}

- (void)copyAndCompactAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                    toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    if (_ended || !_cmdBuf || !_device) return;
    if (![sourceAccelerationStructure isKindOfClass:[NMV2AccelerationStructure class]] ||
        ![destinationAccelerationStructure isKindOfClass:[NMV2AccelerationStructure class]]) {
        return;
    }
    NMV2AccelerationStructure *srcAs = (NMV2AccelerationStructure *)sourceAccelerationStructure;
    NMV2AccelerationStructure *dstAs = (NMV2AccelerationStructure *)destinationAccelerationStructure;
    if (!srcAs->_backingBuffer || !dstAs->_backingBuffer) return;
    [dstAs _setReferencedBLASes:[srcAs nmv2ReferencedBLASes]];

    NMV2RayTracingContext *ctx = nmv2_rt_context_for_device(_device);
    NSString *compileErr = nil;
    if (!ctx || ![ctx ensureCompiledForDevice:_device errorOut:&compileErr]) {
        // Fallback to exact blit copy of min(src, dst) bytes if builder unavailable.
        const NSUInteger bytes = std::min<NSUInteger>(srcAs->_backingBuffer.length, dstAs->_backingBuffer.length);
        id<MTLBlitCommandEncoder> blt = [_cmdBuf blitCommandEncoder];
        [blt copyFromBuffer:srcAs->_backingBuffer sourceOffset:0 toBuffer:dstAs->_backingBuffer destinationOffset:0 size:bytes];
        [blt endEncoding];
        nm_v2_cb_emit_indirect_read_barrier(_cmdBuf);
        return;
    }

    const uint32_t maxVec4 = (uint32_t)(std::min<NSUInteger>(srcAs->_backingBuffer.length, dstAs->_backingBuffer.length) / 16u);
    id<MTLComputeCommandEncoder> ce = [_cmdBuf computeCommandEncoder];
    if (!ce) return;
    [ce setBuffer:srcAs->_backingBuffer offset:0 atIndex:0];
    [ce setBuffer:dstAs->_backingBuffer offset:0 atIndex:1];
    [ce setBytes:&maxVec4 length:sizeof(maxVec4) atIndex:2];
    nmv2_rt_dispatch_1d(ce, ctx->_psoCompactCopy, maxVec4);
    [ce endEncoding];
    nm_v2_cb_emit_indirect_read_barrier(_cmdBuf);
}

- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    if (_cmdBuf && _updateFences.count > 0u) {
        id<MTLComputeCommandEncoder> ce = [_cmdBuf computeCommandEncoder];
        for (id<MTLFence> f in _updateFences) {
            [ce updateFence:f];
        }
        [ce endEncoding];
    }
    if (_cmdBuf && _endCounterSamples.count > 0u) {
        nmv2_counter_emit_end_samples(_cmdBuf, _endCounterSamples);
    }
    _updateFences = nil;
    _endCounterSamples = nil;
}

@end

// ============================================================================
// Public Entry Points Called From NativeAdrenoMetalV2.mm
// ============================================================================

MTLAccelerationStructureSizes nmv2_rt_acceleration_structure_sizes(
    id<MTLDevice> device,
    MTLAccelerationStructureDescriptor *descriptor) {
    (void)device;
    MTLAccelerationStructureSizes out{};
    const NmRtLayout L = nmv2_rt_compute_layout(descriptor);
    if (!L.valid) return out;
    out.accelerationStructureSize = (NSUInteger)L.totalAsBytes;
    out.buildScratchBufferSize = (NSUInteger)L.buildScratchBytes;
    out.refitScratchBufferSize = (NSUInteger)L.refitScratchBytes;
    return out;
}

id<MTLAccelerationStructure> nmv2_rt_new_acceleration_structure_with_size(
    id<MTLDevice> device,
    NSUInteger size) {
    if (!device || size == 0u) return nil;
    const NSUInteger allocSize = (NSUInteger)nmv2_rt_align_up((uint64_t)size, 64ULL);
    id<MTLBuffer> buf = [device newBufferWithLength:allocSize options:MTLResourceStorageModePrivate];
    if (!buf) return nil;
    NMV2AccelerationStructure *as = [[NMV2AccelerationStructure alloc] init];
    as->_device = device;
    as->_backingBuffer = buf;
    as->_size = size;
    return as;
}

id<MTLAccelerationStructure> nmv2_rt_new_acceleration_structure_with_descriptor(
    id<MTLDevice> device,
    MTLAccelerationStructureDescriptor *descriptor) {
    const MTLAccelerationStructureSizes sz = nmv2_rt_acceleration_structure_sizes(device, descriptor);
    if (sz.accelerationStructureSize == 0u) return nil;
    return nmv2_rt_new_acceleration_structure_with_size(device, sz.accelerationStructureSize);
}

id<MTLIntersectionFunctionTable> nmv2_rt_new_intersection_function_table(
    id<MTLDevice> device,
    MTLIntersectionFunctionTableDescriptor *descriptor) {
    if (!device) return nil;
    const NSUInteger fnCount = descriptor ? descriptor.functionCount : 0u;
    if (fnCount > kNMV2IftMaxFunctionCount) return nil;
    const uint64_t bytes = nmv2_rt_align_up(
        (uint64_t)kNMV2IftFnSlotsOffset + (uint64_t)fnCount * (uint64_t)kNMV2IftSlotBytes, 64ULL);
    id<MTLBuffer> gpuBuf = [device newBufferWithLength:(NSUInteger)bytes
                                               options:MTLResourceStorageModeShared];
    if (!gpuBuf || !gpuBuf.contents || gpuBuf.gpuAddress == 0ULL) return nil;
    std::memset(gpuBuf.contents, 0, (size_t)bytes);
    NMV2IntersectionFunctionTable *ift =
        [[NMV2IntersectionFunctionTable alloc] initWithDevice:device functionCount:fnCount];
    if (!ift) return nil;
    [ift nmv2BindGpuBuffer:gpuBuf];
    return ift;
}

id<MTLAccelerationStructureCommandEncoder> nmv2_rt_new_command_encoder(
    id<MTLCommandBuffer> commandBuffer,
    MTLAccelerationStructurePassDescriptor *descriptor) {
    if (!commandBuffer) return nil;
    NMV2AccelerationStructureCommandEncoder *enc = [[NMV2AccelerationStructureCommandEncoder alloc] init];
    enc->_device = commandBuffer.device;
    enc->_cmdBuf = commandBuffer;
    if (descriptor && descriptor.sampleBufferAttachments) {
        NSMutableArray *endSamples = nil;
        for (NSUInteger i = 0u; i < 4u; ++i) {
            MTLAccelerationStructurePassSampleBufferAttachmentDescriptor *att =
                descriptor.sampleBufferAttachments[i];
            if (!att || !att.sampleBuffer) continue;
            if (att.startOfEncoderSampleIndex != MTLCounterDontSample) {
                nmv2_counter_emit_sample(commandBuffer, att.sampleBuffer, att.startOfEncoderSampleIndex, NO);
            }
            if (att.endOfEncoderSampleIndex != MTLCounterDontSample) {
                if (!endSamples) endSamples = [[NSMutableArray alloc] init];
                [endSamples addObject:@[att.sampleBuffer, @(att.endOfEncoderSampleIndex)]];
            }
        }
        enc->_endCounterSamples = endSamples;
    }
    return enc;
}

id<MTLBuffer> nmv2_rt_accel_backing_buffer(id accel) {
    if ([accel isKindOfClass:[NMV2AccelerationStructure class]]) {
        return ((NMV2AccelerationStructure *)accel)->_backingBuffer;
    }
    return nil;
}

NSArray<id<MTLAccelerationStructure>> *nmv2_rt_accel_referenced_blases(id accel) {
    if ([accel isKindOfClass:[NMV2AccelerationStructure class]]) {
        return [(NMV2AccelerationStructure *)accel nmv2ReferencedBLASes];
    }
    return nil;
}

id<MTLBuffer> nmv2_rt_ift_backing_buffer(id ift) {
    if ([ift isKindOfClass:[NMV2IntersectionFunctionTable class]]) {
        return [(NMV2IntersectionFunctionTable *)ift nmv2BackingBuffer];
    }
    return nil;
}

NSArray<id<MTLResource>> *nmv2_rt_ift_referenced_resources(id ift) {
    if ([ift isKindOfClass:[NMV2IntersectionFunctionTable class]]) {
        return [(NMV2IntersectionFunctionTable *)ift nmv2ReferencedResources];
    }
    return nil;
}
