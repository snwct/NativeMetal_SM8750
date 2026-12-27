// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "NMV2MsaaResolve.h"

#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace {

static const char *const kMsaaDsResolveMsl = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct VOut { float4 pos [[position]]; };
struct ResolveParams {
    uint sampleCount;
    uint depthFilter;   // 0 = Sample0, 1 = Min, 2 = Max
    uint stencilFilter; // 0 = Sample0, 1 = DepthResolvedSample
    uint pad;
};
struct FOutD  { float depth [[depth(any)]]; };
struct FOutS  { uint stencil [[stencil]]; };
struct FOutDS { float depth [[depth(any)]]; uint stencil [[stencil]]; };

vertex VOut nm_ds_res_vs(uint vid [[vertex_id]]) {
    const float2 p[3] = { float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f) };
    VOut o;
    o.pos = float4(p[vid], 0.0f, 1.0f);
    return o;
}

static inline float nm_resolve_depth(depth2d_ms<float, access::read> dtex, uint2 pos,
                                     uint sc, uint dfilt, thread uint &outIdx) {
    float best = dtex.read(pos, 0u);
    outIdx = 0u;
    if (dfilt == 0u || sc <= 1u) return best;
    for (uint s = 1u; s < sc; ++s) {
        float v = dtex.read(pos, s);
        if ((dfilt == 1u && v < best) || (dfilt == 2u && v > best)) {
            best = v;
            outIdx = s;
        }
    }
    return best;
}

fragment FOutD nm_ds_res_depth_fs(VOut in [[stage_in]],
                                  depth2d_ms<float, access::read> dtex [[texture(0)]],
                                  constant ResolveParams &p [[buffer(0)]]) {
    uint idx = 0u;
    FOutD o;
    o.depth = nm_resolve_depth(dtex, uint2(in.pos.xy), p.sampleCount, p.depthFilter, idx);
    return o;
}

fragment FOutS nm_ds_res_stencil_s0_fs(VOut in [[stage_in]],
                                       texture2d_ms<uint, access::read> stex [[texture(0)]]) {
    FOutS o;
    o.stencil = stex.read(uint2(in.pos.xy), 0u).x & 0xFFu;
    return o;
}

fragment FOutS nm_ds_res_stencil_dres_fs(VOut in [[stage_in]],
                                         depth2d_ms<float, access::read> dtex [[texture(0)]],
                                         texture2d_ms<uint, access::read> stex [[texture(1)]],
                                         constant ResolveParams &p [[buffer(0)]]) {
    uint2 pos = uint2(in.pos.xy);
    uint idx = 0u;
    (void)nm_resolve_depth(dtex, pos, p.sampleCount, p.depthFilter, idx);
    FOutS o;
    o.stencil = stex.read(pos, idx).x & 0xFFu;
    return o;
}

fragment FOutDS nm_ds_res_combined_fs(VOut in [[stage_in]],
                                      depth2d_ms<float, access::read> dtex [[texture(0)]],
                                      texture2d_ms<uint, access::read> stex [[texture(1)]],
                                      constant ResolveParams &p [[buffer(0)]]) {
    uint2 pos = uint2(in.pos.xy);
    uint idx = 0u;
    FOutDS o;
    o.depth = nm_resolve_depth(dtex, pos, p.sampleCount, p.depthFilter, idx);
    uint sIdx = (p.stencilFilter == 1u) ? idx : 0u;
    o.stencil = stex.read(pos, sIdx).x & 0xFFu;
    return o;
}
)MSL";

enum : uint32_t {
    kResolveKindDepth = 0u,
    kResolveKindStencilS0 = 1u,
    kResolveKindStencilDRes = 2u,
    kResolveKindCombined = 3u,
};

struct ResolveParamsHost {
    uint32_t sampleCount;
    uint32_t depthFilter;
    uint32_t stencilFilter;
    uint32_t pad;
};

struct NMV2MsaaResolveCache {
    id<MTLLibrary> lib = nil;
    BOOL libFailed = NO;
    NSMutableDictionary<NSNumber *, id<MTLRenderPipelineState>> *psos = nil;
    id<MTLDepthStencilState> dssDepthOnly = nil;
    id<MTLDepthStencilState> dssStencilOnly = nil;
    id<MTLDepthStencilState> dssCombined = nil;
};

std::mutex g_msaa_res_mu;
std::unordered_map<uintptr_t, NMV2MsaaResolveCache> g_msaa_res_caches;

static id<MTLLibrary> ensure_lib(uintptr_t key, id<MTLDevice> dev) {
    {
        std::lock_guard<std::mutex> lk(g_msaa_res_mu);
        auto &c = g_msaa_res_caches[key];
        if (c.lib) return c.lib;
        if (c.libFailed) return nil;
    }
    NSError *err = nil;
    NSString *src = [NSString stringWithUTF8String:kMsaaDsResolveMsl];
    id<MTLLibrary> compiled = [dev newLibraryWithSource:src options:nil error:&err];
    std::lock_guard<std::mutex> lk(g_msaa_res_mu);
    auto &c = g_msaa_res_caches[key];
    if (!c.lib && compiled) {
        c.lib = compiled;
    } else if (!c.lib) {
        c.libFailed = YES;
    }
    return c.lib;
}

static id<MTLDepthStencilState> ensure_dss(uintptr_t key, id<MTLDevice> dev, BOOL writeDepth, BOOL writeStencil) {
    {
        std::lock_guard<std::mutex> lk(g_msaa_res_mu);
        auto &c = g_msaa_res_caches[key];
        if (writeDepth && writeStencil && c.dssCombined) return c.dssCombined;
        if (writeDepth && !writeStencil && c.dssDepthOnly) return c.dssDepthOnly;
        if (!writeDepth && writeStencil && c.dssStencilOnly) return c.dssStencilOnly;
    }
    MTLDepthStencilDescriptor *dsd = [[MTLDepthStencilDescriptor alloc] init];
    dsd.depthCompareFunction = MTLCompareFunctionAlways;
    dsd.depthWriteEnabled = writeDepth;
    if (writeStencil) {
        MTLStencilDescriptor *sd = [[MTLStencilDescriptor alloc] init];
        sd.stencilCompareFunction = MTLCompareFunctionAlways;
        sd.stencilFailureOperation = MTLStencilOperationReplace;
        sd.depthFailureOperation = MTLStencilOperationReplace;
        sd.depthStencilPassOperation = MTLStencilOperationReplace;
        sd.readMask = 0xFFu;
        sd.writeMask = 0xFFu;
        dsd.frontFaceStencil = sd;
        dsd.backFaceStencil = sd;
    }
    id<MTLDepthStencilState> dss = [dev newDepthStencilStateWithDescriptor:dsd];
    if (!dss) return nil;
    std::lock_guard<std::mutex> lk(g_msaa_res_mu);
    auto &c = g_msaa_res_caches[key];
    if (writeDepth && writeStencil) {
        if (!c.dssCombined) c.dssCombined = dss;
        return c.dssCombined;
    }
    if (writeDepth) {
        if (!c.dssDepthOnly) c.dssDepthOnly = dss;
        return c.dssDepthOnly;
    }
    if (!c.dssStencilOnly) c.dssStencilOnly = dss;
    return c.dssStencilOnly;
}

static id<MTLRenderPipelineState> ensure_pso(uintptr_t key, id<MTLDevice> dev,
                                             uint32_t kind,
                                             MTLPixelFormat depthFmt,
                                             MTLPixelFormat stencilFmt) {
    const uint64_t psoKeyVal =
        ((uint64_t)kind << 48u) |
        (((uint64_t)depthFmt & 0xFFFFULL) << 16u) |
        ((uint64_t)stencilFmt & 0xFFFFULL);
    NSNumber *psoKey = @(psoKeyVal);
    {
        std::lock_guard<std::mutex> lk(g_msaa_res_mu);
        auto &c = g_msaa_res_caches[key];
        if (c.psos) {
            id<MTLRenderPipelineState> hit = c.psos[psoKey];
            if (hit) return hit;
        }
    }
    id<MTLLibrary> lib = ensure_lib(key, dev);
    if (!lib) return nil;
    NSString *fsName = nil;
    switch (kind) {
        case kResolveKindDepth:       fsName = @"nm_ds_res_depth_fs"; break;
        case kResolveKindStencilS0:   fsName = @"nm_ds_res_stencil_s0_fs"; break;
        case kResolveKindStencilDRes: fsName = @"nm_ds_res_stencil_dres_fs"; break;
        case kResolveKindCombined:    fsName = @"nm_ds_res_combined_fs"; break;
        default: return nil;
    }
    id<MTLFunction> vs = [lib newFunctionWithName:@"nm_ds_res_vs"];
    id<MTLFunction> fs = [lib newFunctionWithName:fsName];
    if (!vs || !fs) return nil;

    MTLRenderPipelineDescriptor *rpd = [[MTLRenderPipelineDescriptor alloc] init];
    rpd.vertexFunction = vs;
    rpd.fragmentFunction = fs;
    rpd.rasterSampleCount = 1;
    rpd.depthAttachmentPixelFormat = depthFmt;
    rpd.stencilAttachmentPixelFormat = stencilFmt;
    NSError *err = nil;
    id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:rpd error:&err];
    if (!pso) return nil;
    std::lock_guard<std::mutex> lk(g_msaa_res_mu);
    auto &c = g_msaa_res_caches[key];
    if (!c.psos) c.psos = [[NSMutableDictionary alloc] init];
    id<MTLRenderPipelineState> existing = c.psos[psoKey];
    if (existing) return existing;
    c.psos[psoKey] = pso;
    return pso;
}

static id<MTLTexture> make_stencil_read_view(id<MTLTexture> tex) {
    if (!tex) return nil;
    if (tex.pixelFormat == MTLPixelFormatDepth32Float_Stencil8) {
        return [tex newTextureViewWithPixelFormat:MTLPixelFormatX32_Stencil8];
    }
    return tex;
}

static id<MTLTexture> make_depth_read_view(id<MTLTexture> tex) {
    if (!tex) return nil;
    if (tex.pixelFormat == MTLPixelFormatDepth32Float_Stencil8) {
        id<MTLTexture> v = [tex newTextureViewWithPixelFormat:MTLPixelFormatDepth32Float];
        return v ? v : tex;
    }
    return tex;
}

static id<MTLTexture> slice_view_if_needed(id<MTLTexture> tex, uint32_t layer, uint32_t totalLayers) {
    if (!tex || totalLayers <= 1u) return tex;
    const MTLTextureType targetType =
        (tex.sampleCount > 1u) ? MTLTextureType2DMultisample : MTLTextureType2D;
    if (tex.textureType == targetType && layer == 0u) return tex;
    return [tex newTextureViewWithPixelFormat:tex.pixelFormat
                                  textureType:targetType
                                       levels:NSMakeRange(0, 1)
                                       slices:NSMakeRange(layer, 1)];
}

} // namespace

extern "C" BOOL nmv2_msaa_execute_depth_stencil_resolve(
    const void * _Nullable ownerKey,
    id<MTLCommandBuffer> _Nonnull cmdBuf,
    const NMV2MsaaDepthStencilResolve * _Nonnull req) {
    if (!cmdBuf || !req) return YES;
    const BOOL doDepth = (req->depthActive && req->depthSrc != nil && req->depthDst != nil);
    const BOOL doStencil = (req->stencilActive && req->stencilSrc != nil && req->stencilDst != nil);
    if (!doDepth && !doStencil) return YES;
    if (req->width == 0u || req->height == 0u) return YES;

    id<MTLDevice> dev = cmdBuf.device;
    if (!dev) return NO;
    const uintptr_t key = ownerKey ? (uintptr_t)ownerKey : (uintptr_t)(__bridge const void *)dev;
    const uint32_t layers = req->layers ? req->layers : 1u;
    const uint32_t sc = (req->sampleCount == 2u || req->sampleCount == 4u) ? req->sampleCount : 4u;
    const ResolveParamsHost params = { sc, req->depthFilter, req->stencilFilter, 0u };

    const BOOL combinedSameTarget =
        (doDepth && doStencil && req->depthDst == req->stencilDst &&
         req->depthDst.pixelFormat == MTLPixelFormatDepth32Float_Stencil8);

    for (uint32_t layer = 0u; layer < layers; ++layer) {
        if (combinedSameTarget) {
            id<MTLTexture> dSrc = make_depth_read_view(slice_view_if_needed(req->depthSrc, layer, layers));
            id<MTLTexture> sSrc = make_stencil_read_view(slice_view_if_needed(req->stencilSrc, layer, layers));
            id<MTLTexture> dst = slice_view_if_needed(req->depthDst, layer, layers);
            if (!dSrc || !sSrc || !dst) return NO;
            id<MTLRenderPipelineState> pso = ensure_pso(
                key, dev, kResolveKindCombined, dst.pixelFormat, dst.pixelFormat);
            id<MTLDepthStencilState> dss = ensure_dss(key, dev, YES, YES);
            if (!pso || !dss) return NO;

            MTLRenderPassDescriptor *rrp = [MTLRenderPassDescriptor renderPassDescriptor];
            rrp.depthAttachment.texture = dst;
            rrp.depthAttachment.loadAction = MTLLoadActionDontCare;
            rrp.depthAttachment.storeAction = MTLStoreActionStore;
            rrp.stencilAttachment.texture = dst;
            rrp.stencilAttachment.loadAction = MTLLoadActionDontCare;
            rrp.stencilAttachment.storeAction = MTLStoreActionStore;

            id<MTLRenderCommandEncoder> re = [cmdBuf renderCommandEncoderWithDescriptor:rrp];
            if (!re) return NO;
            [re setRenderPipelineState:pso];
            [re setDepthStencilState:dss];
            [re setViewport:MTLViewport{0.0, 0.0, (double)req->width, (double)req->height, 0.0, 1.0}];
            [re setScissorRect:MTLScissorRect{0, 0, (NSUInteger)req->width, (NSUInteger)req->height}];
            [re setFragmentTexture:dSrc atIndex:0];
            [re setFragmentTexture:sSrc atIndex:1];
            [re setFragmentBytes:&params length:sizeof(params) atIndex:0];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [re endEncoding];
            continue;
        }

        if (doDepth) {
            id<MTLTexture> dSrc = make_depth_read_view(slice_view_if_needed(req->depthSrc, layer, layers));
            id<MTLTexture> dDst = slice_view_if_needed(req->depthDst, layer, layers);
            if (!dSrc || !dDst) return NO;
            const BOOL dstHasStencil = (dDst.pixelFormat == MTLPixelFormatDepth32Float_Stencil8);
            const MTLPixelFormat sFmt = dstHasStencil ? dDst.pixelFormat : MTLPixelFormatInvalid;
            id<MTLRenderPipelineState> pso = ensure_pso(
                key, dev, kResolveKindDepth, dDst.pixelFormat, sFmt);
            id<MTLDepthStencilState> dss = ensure_dss(key, dev, YES, NO);
            if (!pso || !dss) return NO;

            MTLRenderPassDescriptor *rrp = [MTLRenderPassDescriptor renderPassDescriptor];
            rrp.depthAttachment.texture = dDst;
            rrp.depthAttachment.loadAction = MTLLoadActionDontCare;
            rrp.depthAttachment.storeAction = MTLStoreActionStore;
            if (dstHasStencil) {
                rrp.stencilAttachment.texture = dDst;
                rrp.stencilAttachment.loadAction = MTLLoadActionLoad;
                rrp.stencilAttachment.storeAction = MTLStoreActionStore;
            }
            id<MTLRenderCommandEncoder> re = [cmdBuf renderCommandEncoderWithDescriptor:rrp];
            if (!re) return NO;
            [re setRenderPipelineState:pso];
            [re setDepthStencilState:dss];
            [re setViewport:MTLViewport{0.0, 0.0, (double)req->width, (double)req->height, 0.0, 1.0}];
            [re setScissorRect:MTLScissorRect{0, 0, (NSUInteger)req->width, (NSUInteger)req->height}];
            [re setFragmentTexture:dSrc atIndex:0];
            [re setFragmentBytes:&params length:sizeof(params) atIndex:0];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [re endEncoding];
        }

        if (doStencil) {
            id<MTLTexture> sSrc = make_stencil_read_view(slice_view_if_needed(req->stencilSrc, layer, layers));
            id<MTLTexture> sDst = slice_view_if_needed(req->stencilDst, layer, layers);
            if (!sSrc || !sDst) return NO;
            const BOOL useDepthResolved = (req->stencilFilter == 1u && req->depthSrc != nil);
            id<MTLTexture> dSrc = useDepthResolved
                ? make_depth_read_view(slice_view_if_needed(req->depthSrc, layer, layers))
                : nil;
            const uint32_t kind = (useDepthResolved && dSrc != nil)
                ? kResolveKindStencilDRes
                : kResolveKindStencilS0;
            const BOOL dstHasDepth = (sDst.pixelFormat == MTLPixelFormatDepth32Float_Stencil8);
            const MTLPixelFormat dFmt = dstHasDepth ? sDst.pixelFormat : MTLPixelFormatInvalid;
            id<MTLRenderPipelineState> pso = ensure_pso(
                key, dev, kind, dFmt, sDst.pixelFormat);
            id<MTLDepthStencilState> dss = ensure_dss(key, dev, NO, YES);
            if (!pso || !dss) return NO;

            MTLRenderPassDescriptor *rrp = [MTLRenderPassDescriptor renderPassDescriptor];
            rrp.stencilAttachment.texture = sDst;
            rrp.stencilAttachment.loadAction = MTLLoadActionDontCare;
            rrp.stencilAttachment.storeAction = MTLStoreActionStore;
            if (dstHasDepth) {
                rrp.depthAttachment.texture = sDst;
                rrp.depthAttachment.loadAction = MTLLoadActionLoad;
                rrp.depthAttachment.storeAction = MTLStoreActionStore;
            }
            id<MTLRenderCommandEncoder> re = [cmdBuf renderCommandEncoderWithDescriptor:rrp];
            if (!re) return NO;
            [re setRenderPipelineState:pso];
            [re setDepthStencilState:dss];
            [re setViewport:MTLViewport{0.0, 0.0, (double)req->width, (double)req->height, 0.0, 1.0}];
            [re setScissorRect:MTLScissorRect{0, 0, (NSUInteger)req->width, (NSUInteger)req->height}];
            if (kind == kResolveKindStencilDRes) {
                [re setFragmentTexture:dSrc atIndex:0];
                [re setFragmentTexture:sSrc atIndex:1];
                [re setFragmentBytes:&params length:sizeof(params) atIndex:0];
            } else {
                [re setFragmentTexture:sSrc atIndex:0];
            }
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [re endEncoding];
        }
    }
    return YES;
}

extern "C" void nmv2_msaa_resolve_release_owner(const void * _Nullable ownerKey) {
    if (!ownerKey) return;
    std::lock_guard<std::mutex> lk(g_msaa_res_mu);
    g_msaa_res_caches.erase((uintptr_t)ownerKey);
}
