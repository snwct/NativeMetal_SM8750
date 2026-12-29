// SPDX-License-Identifier: BSD-2-Clause-Patent
// Host ObjC++ runtime tests for NativeAdrenoMetalV2.
//
// Built and run by `tools/run_objc_tests.py`: NativeAdrenoMetalV2.mm is compiled with
// `-DNM_V2_HOST_TEST=1 -DNM_V2_NO_AIR_COMPILER=1` and linked against `native-metal-v2-ffi` built with
// `--features host-mock` (Rust `MockXnuTransport`, NOP-IB submits) plus the pm4-a740 sources, so the
// whole ObjC++ runtime -- device, resources, encoders, command buffers, events -- runs on a host Mac
// without the Adreno kernel extension. Nothing executes on a GPU: tests check API behaviour, object
// state and command-buffer status, not rendered pixels.
// `tools/run_objc_tests.py --mesa-src ... --mesa-build ...` links cpp/air-to-nir instead of defining
// NM_V2_NO_AIR_COMPILER; tests under `#if !defined(NM_V2_NO_AIR_COMPILER)` run only then.
//
// Add a test: write `static void test_<name>(id<MTLDevice> dev)`, abort (assert / std::abort) on failure,
// print one `PASS:` line on success, and add it to main() with NMV2_RUN_TEST.
// `NMV2_OBJC_TEST_FILTER=<substring>` runs only the tests whose function name contains <substring>.

#include <TargetConditionals.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <OSLog/OSLog.h>
#include <os/log.h>
#import <IOSurface/IOSurface.h>
#include <IOKit/IOTypes.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <os/lock.h>
#include <dlfcn.h>
#include <pthread.h>

#include "NativeMetalV2FFI.h"
#import "../NativeMetalColorHelpers.h"
#import "../NMV2CounterSampleBuffer.h"
#import "../NMV2BorderColorTable.h"
#import "../NMV2FunctionLinking.h"
#import "../NMV2StagingPool.h"
#import "../NMV2ResidencySet.h"
#import "../NMV2LogState.h"
#import "../NMV2MeshPipeline.h"
#import "../NMV2IndirectCommandBuffer.h"
#import "../NMV2IndirectGpuEncoder.h"
#import "../NMV2Metal4Tensor.h"
#import "../NMV2Metal4Bridge.h"
#import "../NMV2RayTracing.h"
#import "../NMV2ResourceStateCommandEncoder.h"
#import "../NMV2Metal31Support.h"
#include "pm4_a740/descriptors_a740.h"
#include "pm4_a740/mesa_a740_regs.hpp"
#include "../../../cpp/air-to-nir/include/air_to_nir/air_to_nir_cabi.h"
#include "../../../cpp/air-to-nir/include/air_to_nir/le_codec.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <algorithm>
#include <atomic>
#include <string>
#include <vector>

#ifdef NDEBUG
#error "nmv2_objc_runtime_test relies on assert(); build without -DNDEBUG"
#endif

extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" NSString *nm_v2_host_test_msl_compile_args(MTLCompileOptions *options, NSString *__autoreleasing *outCacheKeyArgs);
extern "C" void nm_v2_host_test_force_purge_volatile(id<MTLDevice> device);
extern "C" BOOL nm_v2_host_test_is_raw_llvm_bitcode(const uint8_t *bytes, size_t len);
extern "C" uint16_t nm_v2_host_test_texture_layout(id<MTLTexture> tex);
extern "C" BOOL nm_v2_host_test_msl_options_supported_inprocess(MTLCompileOptions *options);
extern "C" NSString *nm_v2_host_test_msl_cache_path(NSString *cacheKeyArgs, NSData *sourceUtf8);
extern "C" void nm_v2_host_test_iosurface_idle_stats(id<MTLDevice> device,
                                                     uint64_t *outIdleHits,
                                                     uint64_t *outMisses,
                                                     uint64_t *outIdleCount);
extern "C" uint64_t nm_v2_host_test_texture_iosurface_root_token(id<MTLTexture> tex,
                                                                 uint32_t *outLastSyncedSeed);
extern "C" uint32_t nm_v2_host_test_texture_iosurface_root_access_mask(id<MTLTexture> tex);
extern "C" BOOL nm_v2_host_test_has_air_compiler(id<MTLDevice> device);
extern "C" BOOL nm_v2_host_test_touch_air_compiler(id<MTLDevice> device);
extern "C" void nm_v2_host_test_dispatch_async_compile(dispatch_block_t block);
extern "C" uint32_t nm_v2_host_test_air_compiler_active_count(id<MTLDevice> device);
extern "C" BOOL nm_v2_host_test_with_air_compiler_lease(id<MTLDevice> device, void (^body)(void));
extern "C" uint64_t nm_v2_host_test_owned_tex_pool_count(id<MTLDevice> device);
#include <CommonCrypto/CommonDigest.h>
extern "C" NSData *nm_v2_host_test_wrap_air_bitcode_as_mtlb(const uint8_t *bytes, size_t len,
                                                            NSString *name, MTLFunctionType fnType);
extern "C" id nm_v2_host_test_make_render_pipeline_reflection(NSData *vsPluginRet, NSData *fsPluginRet);
extern "C" id<MTLFunction> nm_v2_host_test_make_glir_function(id<MTLDevice> device,
                                                              NSData *glirData,
                                                              uint8_t bitcodeType,
                                                              NSString *name,
                                                              MTLFunctionType fnType);

extern "C" uint32_t nm_v2_host_test_texture_hw_sample_count(id<MTLTexture> tex);
extern "C" BOOL nm_v2_host_test_sampler_lod_cache_find(id<MTLSamplerState> sampler,
                                                       float lodMin,
                                                       float lodMax,
                                                       float lodBias,
                                                       uint32_t *outDescDiffMask);
extern "C" uint32_t nm_v2_host_test_set_chip_id(id<MTLDevice> device, uint32_t chipId);
extern "C" BOOL nm_v2_host_test_scheduled_present_enabled(id<MTLDevice> device);
extern "C" void nm_v2_host_test_default_gpu_priorities(BOOL isCompositor,
                                                       uint32_t *outFg,
                                                       uint32_t *outBg);
extern "C" uint32_t nm_v2_host_test_air_compile_flags(id<MTLDevice> device,
                                                     BOOL isFragment,
                                                     uint32_t rasterSampleCount);
extern "C" BOOL nm_v2_host_test_texture_pack_a740_desc(id<MTLTexture> tex, uint32_t outDwords[16]);
extern "C" void nm_v2_host_test_owned_pool_stats(id<MTLDevice> device,
                                                 uint64_t *outHits,
                                                 uint64_t *outMisses,
                                                 uint64_t *outStageAllocs,
                                                 uint64_t *outIdleBufCount);
extern "C" NSArray<NSString *> *nm_v2_host_test_collect_linked_function_names(MTLLinkedFunctions *lf,
                                                                             uint32_t *outMissing,
                                                                             uint64_t *outHashXor);
extern "C" NSArray<NSString *> *nm_v2_host_test_collect_linked_function_names_ex(MTLLinkedFunctions *lf,
                                                                                NSArray *preloadedLibraries,
                                                                                uint32_t *outMissing,
                                                                                uint64_t *outHashXor);
extern "C" NSArray<NSString *> *nm_v2_host_test_compute_linked_function_names(id<MTLFunction> fn,
                                                                             MTLComputePipelineDescriptor *desc,
                                                                             uint32_t *outMissing);
extern "C" void nm_v2_host_test_adopt_compile_options(id<MTLLibrary> lib, MTLCompileOptions *options);
extern "C" BOOL nm_v2_host_test_library_spec_cache_roundtrip(id<MTLLibrary> lib, NSString *fnName,
                                                            const uint8_t fcHash[32], uint64_t *outHits,
                                                            uint64_t *outMisses);
extern "C" id<MTLFunction> nm_v2_host_test_clone_compiled_function(id<MTLFunction> fn);
extern "C" BOOL nm_v2_host_test_install_inspected_reflection(id<MTLFunction> fn,
                                                             const NmAirInspectedReflection *refl);
extern "C" void nm_v2_host_test_hold_air_compiler_lock(id<MTLDevice> device, uint32_t holdUs, void (^acquired)(void));
extern "C" uint64_t nm_v2_host_test_buffer_tracking_root_token(id<MTLBuffer> buf);
extern "C" const void *nm_v2_host_test_shared_desc_arena_ptr(id<MTLDevice> device);
extern "C" BOOL nm_v2_host_test_texture_backing_info(id<MTLTexture> tex,
                                                     BOOL *outIsShadow,
                                                     BOOL *outIsGpuReadOnly,
                                                     uint64_t *outRootToken);
extern "C" BOOL nm_v2_host_test_emit_last_batch_pm4(id<MTLDevice> device,
                                                    uint32_t *outWords,
                                                    uint32_t maxWords,
                                                    uint32_t *outWordCount);
extern "C" void nm_v2_binary_archive_diag_stats(uint64_t *outCompileCount,
                                                uint64_t *outArchiveHits,
                                                uint64_t *outArchiveMisses,
                                                uint64_t *outFailOnMissCount);
extern "C" BOOL nm_v2_host_test_vsc_binning_vs_eligible(id<MTLFunction> fullVs, id<MTLFunction> binVs);
extern "C" id<MTLFunction> nm_v2_host_test_make_binning_probe_vs(id<MTLDevice> device,
                                                                 uint32_t ir3Bytes,
                                                                 uint32_t immBytes,
                                                                 uint32_t constantDataSize,
                                                                 int32_t constsUboIdx,
                                                                 uint32_t constlenVec4s,
                                                                 BOOL usesBufferVaTable);
extern "C" BOOL nm_v2_host_test_validate_fc_declared_type(id<MTLDevice> device,
                                                          uint32_t idx,
                                                          MTLDataType declaredType,
                                                          MTLDataType providedType,
                                                          NSError **error);
extern "C" id<MTLFunction> nm_v2_host_test_make_lazy_synthetic_function(id<MTLDevice> device,
                                                                        NSString *name,
                                                                        MTLFunctionType fnType,
                                                                        NSData *sourcePayload,
                                                                        MTLFunctionConstantValues *fcv);
extern "C" BOOL nm_v2_host_test_merge_binary_archives(id<MTLBinaryArchive> arcA,
                                                      id<MTLBinaryArchive> arcB,
                                                      NSURL *outUrl);
extern "C" BOOL nm_v2_host_test_corrupt_archive_stage_blobs(id<MTLBinaryArchive> arcObj);
extern "C" void nm_v2_host_test_set_archive_target(id<MTLBinaryArchive> arcObj,
                                                   uint32_t chipId,
                                                   uint32_t abiVer,
                                                   const char *rev);
extern "C" uint64_t nm_v2_host_test_archive_hit_count(id<MTLBinaryArchive> arcObj);
extern "C" BOOL nm_v2_host_test_mip_table_range_valid(uint32_t descSlot, uint32_t slotCount);
extern "C" uint64_t nm_v2_host_test_queue_pending_completion_count(id<MTLCommandQueue> qObj);
extern "C" BOOL nm_v2_host_test_vft_tpg_spec_and_simd32_width(id<MTLDevice> device);
extern "C" BOOL nm_v2_host_test_qa_r2_compute_cache_key_max_tpg_and_log_table(id<MTLDevice> device);
#if !defined(NM_V2_NO_AIR_COMPILER)
extern "C" BOOL nm_v2_host_test_populate_wrapped_mip_table_rejected(id<MTLDevice> device);
#endif

static bool nmv2_test_selected(const char *name) {
    const char *filter = getenv("NMV2_OBJC_TEST_FILTER");
    return filter == nullptr || filter[0] == '\0' || strstr(name, filter) != nullptr;
}
#define NMV2_RUN_TEST(fn, ...)                        \
    do {                                              \
        if (nmv2_test_selected(#fn)) fn(__VA_ARGS__); \
    } while (0)

// Host micro-benchmarks: `NMV2_OBJC_BENCH=1` makes the tests that have one print timings (median of
// several runs). They never assert on time, only on the results of the calls they time.
static bool nmv2_bench_enabled(void) {
    const char *b = getenv("NMV2_OBJC_BENCH");
    return b != nullptr && b[0] == '1';
}
static uint64_t nmv2_now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
template <typename Body>
static double nmv2_bench_median_ns_per_iter(uint32_t iters, uint32_t reps, Body &&body) {
    std::vector<double> runs;
    for (uint32_t r = 0; r < reps; ++r) {
        const uint64_t t0 = nmv2_now_ns();
        for (uint32_t i = 0; i < iters; ++i) body();
        runs.push_back((double)(nmv2_now_ns() - t0) / (double)iters);
    }
    std::sort(runs.begin(), runs.end());
    return runs[runs.size() / 2];
}

// Build an NMV2Function carrying a one-instruction IR3 program (OPC_END), bypassing the AIR compiler
// (host builds use NM_V2_NO_AIR_COMPILER), so pipeline-state creation can be exercised.
static id<MTLFunction> make_synthetic_ir3_function(id<MTLDevice> dev, NSString *name, MTLFunctionType fnType) {
    Class fnCls = objc_getClass("NMV2Function");
    assert(fnCls != Nil);
    id fn = [[fnCls alloc] init];
    assert(fn != nil);
    auto setIvarId = [&](const char *ivarName, id val) {
        Ivar iv = class_getInstanceVariable(fnCls, ivarName);
        assert(iv != nullptr);
        object_setIvar(fn, iv, val);
    };
    auto setIvarU32 = [&](const char *ivarName, uint32_t val) {
        Ivar iv = class_getInstanceVariable(fnCls, ivarName);
        assert(iv != nullptr);
        memcpy((uint8_t *)(__bridge void *)fn + ivar_getOffset(iv), &val, sizeof(val));
    };
    auto setIvarU64 = [&](const char *ivarName, uint64_t val) {
        Ivar iv = class_getInstanceVariable(fnCls, ivarName);
        assert(iv != nullptr);
        memcpy((uint8_t *)(__bridge void *)fn + ivar_getOffset(iv), &val, sizeof(val));
    };

    setIvarId("_device", dev);
    setIvarId("_name", [name copy]);
    setIvarU64("_functionType", (uint64_t)fnType);
    uint32_t stub[32] = {};
    stub[1] = 0x03000000u; // A740 IR3 OPC_END
    setIvarId("_ir3Bytecode", [NSData dataWithBytes:stub length:sizeof(stub)]);
    setIvarU32("_instrlenBlocks", 1u);
    setIvarU32("_constlenVec4s", 4u);
    Ivar hashIv = class_getInstanceVariable(fnCls, "_bitCodeHash");
    assert(hashIv != nullptr);
    uint8_t *hashBytes = (uint8_t *)(__bridge void *)fn + ivar_getOffset(hashIv);
    const char *utf8 = name.UTF8String ?: "fn";
    for (size_t i = 0; i < 32; ++i) {
        hashBytes[i] = (uint8_t)(utf8[i % strlen(utf8)] ^ (i * 13u + (uint32_t)fnType));
    }
    return (id<MTLFunction>)fn;
}

// Count (and print) every selector of `proto` that `cls` / `instanceOrNil` does not answer. Clients such as
// SecurityAgent (AvatarKit / VFX) call protocol methods without respondsToSelector: checks, so an unanswered
// required selector is an NSInvalidArgumentException in that process.
static unsigned count_missing_protocol_selectors(Class cls, id instanceOrNil, Protocol *proto, BOOL checkOptional,
                                                 const char *label) {
    assert(cls != Nil);
    assert(proto != nullptr);
    unsigned missing = 0;
    for (int req = 1; req >= (checkOptional ? 0 : 1); --req) {
        unsigned count = 0;
        struct objc_method_description *descs =
            protocol_copyMethodDescriptionList(proto, req ? YES : NO, YES, &count);
        for (unsigned i = 0; i < count; ++i) {
            SEL sel = descs[i].name;
            const char *sname = sel_getName(sel);
            if (strcmp(sname, "targetDeviceInfo") == 0) continue;
            const BOOL ok = instanceOrNil ? [instanceOrNil respondsToSelector:sel]
                                          : [cls instancesRespondToSelector:sel];
            if (!ok) {
                fprintf(stderr, "MISSING: -[%s %s] (%s %s types=%s)\n", class_getName(cls), sname, label,
                        req ? "required" : "optional", descs[i].types ? descs[i].types : "?");
                ++missing;
            }
        }
        free(descs);
    }
    return missing;
}

static void test_protocol_selector_coverage(id<MTLDevice> dev) {
    unsigned missing = 0;
    Class devCls = object_getClass(dev);
    missing += count_missing_protocol_selectors(devCls, dev, @protocol(MTLDevice), YES, "MTLDevice");
    if (Protocol *devSpi = objc_getProtocol("MTLDeviceSPI")) {
        missing += count_missing_protocol_selectors(devCls, dev, devSpi, NO, "MTLDeviceSPI");
    }

    struct ClassProtoPair {
        const char *clsName;
        Protocol *proto;
        const char *protoLabel;
    };
    const ClassProtoPair pairs[] = {
        {"NMV2Buffer", @protocol(MTLResource), "MTLResource"},
        {"NMV2Buffer", @protocol(MTLBuffer), "MTLBuffer"},
        {"NMV2Texture", @protocol(MTLResource), "MTLResource"},
        {"NMV2Texture", @protocol(MTLTexture), "MTLTexture"},
        {"NMV2Heap", @protocol(MTLHeap), "MTLHeap"},
        {"NMV2CommandQueue", @protocol(MTLCommandQueue), "MTLCommandQueue"},
        {"NMV2CommandBuffer", @protocol(MTLCommandBuffer), "MTLCommandBuffer"},
        {"NMV2RenderCommandEncoder", @protocol(MTLCommandEncoder), "MTLCommandEncoder"},
        {"NMV2RenderCommandEncoder", @protocol(MTLRenderCommandEncoder), "MTLRenderCommandEncoder"},
        {"NMV2ComputeCommandEncoder", @protocol(MTLCommandEncoder), "MTLCommandEncoder"},
        {"NMV2ComputeCommandEncoder", @protocol(MTLComputeCommandEncoder), "MTLComputeCommandEncoder"},
        {"NMV2BlitCommandEncoder", @protocol(MTLCommandEncoder), "MTLCommandEncoder"},
        {"NMV2BlitCommandEncoder", @protocol(MTLBlitCommandEncoder), "MTLBlitCommandEncoder"},
        {"NMV2Library", @protocol(MTLLibrary), "MTLLibrary"},
        {"NMV2Function", @protocol(MTLFunction), "MTLFunction"},
        {"NMV2RenderPipelineState", @protocol(MTLRenderPipelineState), "MTLRenderPipelineState"},
        {"NMV2ComputePipelineState", @protocol(MTLComputePipelineState), "MTLComputePipelineState"},
        {"NMV2DepthStencilState", @protocol(MTLDepthStencilState), "MTLDepthStencilState"},
        {"NMV2SamplerState", @protocol(MTLSamplerState), "MTLSamplerState"},
        {"NMV2Event", @protocol(MTLEvent), "MTLEvent"},
        {"NMV2SharedEvent", @protocol(MTLSharedEvent), "MTLSharedEvent"},
        {"NMV2Fence", @protocol(MTLFence), "MTLFence"},
        {"NMV2BinaryArchive", @protocol(MTLBinaryArchive), "MTLBinaryArchive"},
        {"NMV2VisibleFunctionTable", @protocol(MTLVisibleFunctionTable), "MTLVisibleFunctionTable"},
        {"NMV2FunctionHandle", @protocol(MTLFunctionHandle), "MTLFunctionHandle"},
        {"NMV2ResidencySet", @protocol(MTLResidencySet), "MTLResidencySet"},
    };
    for (const auto &p : pairs) {
        Class c = objc_getClass(p.clsName);
        if (c == Nil) {
            fprintf(stderr, "MISSING: class %s (%s)\n", p.clsName, p.protoLabel);
            ++missing;
            continue;
        }
        missing += count_missing_protocol_selectors(c, nil, p.proto, NO, p.protoLabel);
    }
    if (missing != 0) {
        fprintf(stderr, "FAIL: %u Metal protocol selectors unanswered\n", missing);
        std::abort();
    }
    printf("PASS: MTLDevice (all) + MTLDeviceSPI (required) + %zu NMV2* class/protocol pairs answer every selector\n",
           sizeof(pairs) / sizeof(pairs[0]));
}

// Capability getters that `_MTLDevice` / `_MTLDeviceFeatureQueries` answer from a generic feature profile
// must report what this driver actually does, and the macOS 27 queries clients call unconditionally must
// return usable values.
static void test_device_capability_answers(id<MTLDevice> dev) {
    unsigned failures = 0;
#define NMV2_CAP_CHECK(cond)                                         \
    do {                                                             \
        if (!(cond)) {                                               \
            fprintf(stderr, "FAIL: capability check `%s`\n", #cond); \
            ++failures;                                              \
        }                                                            \
    } while (0)
    auto getBool = [&](const char *name) -> BOOL {
        SEL sel = sel_registerName(name);
        if (![dev respondsToSelector:sel]) {
            fprintf(stderr, "FAIL: device does not answer -%s\n", name);
            ++failures;
            return NO;
        }
        return ((BOOL (*)(id, SEL))objc_msgSend)(dev, sel);
    };

    // Adreno 740 has no packed D24S8; Metal clients must fall back to Depth32Float_Stencil8.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    NMV2_CAP_CHECK(![dev isDepth24Stencil8PixelFormatSupported]);
#pragma clang diagnostic pop
    NMV2_CAP_CHECK(!getBool("depth24Stencil8PixelFormatSupported"));
    // QuartzCore takes the bufferless client-storage path when this says YES; it is not implemented.
    NMV2_CAP_CHECK(!getBool("supportsBufferlessClientStorageTexture"));
    const char *const unsupported[] = {
        "supportsTessellation", "supportsIndirectTessellation", "supportsRaytracing", "supportsMeshShaders",
        "supportsSparseTextures", "supportsSparseHeaps", "supportsPlacementSparse",
    };
    for (const char *name : unsupported) {
        if (getBool(name)) {
            fprintf(stderr, "FAIL: -%s reports YES\n", name);
            ++failures;
        }
    }

    NMV2_CAP_CHECK([dev queryTimestampFrequency] == 1000000000ULL);
    NMV2_CAP_CHECK(getBool("supportsBinaryArchives"));
    NMV2_CAP_CHECK(getBool("supportsArgumentBuffers"));
    // Metal 3 shader barycentric coordinates and pull-model interpolation are lowered in air-to-nir.
    NMV2_CAP_CHECK(getBool("areRasterOrderGroupsSupported"));
    NMV2_CAP_CHECK(getBool("supportsRasterOrderGroups"));
    NMV2_CAP_CHECK(getBool("supportsDynamicLibraries"));
    NMV2_CAP_CHECK(getBool("supportsRenderDynamicLibraries"));
    NMV2_CAP_CHECK(getBool("supportsFunctionPointers"));
    NMV2_CAP_CHECK(getBool("supportsFunctionPointersFromRender"));
    NMV2_CAP_CHECK(getBool("areBarycentricCoordsSupported"));
    NMV2_CAP_CHECK(getBool("supportsShaderBarycentricCoordinates"));
    NMV2_CAP_CHECK(getBool("supportsPullModelInterpolation"));
    // Render (GFX) and Compute (CMP) ICBs are implemented (Phase A+B+C + G04 subscript encoder).
    NMV2_CAP_CHECK(getBool("supportsGFXIndirectCommandBuffers"));
    NMV2_CAP_CHECK(getBool("supportsCMPIndirectCommandBuffers"));
    NMV2_CAP_CHECK(getBool("supportsIndirectDrawAndDispatch"));
    NMV2_CAP_CHECK(!getBool("supportsExtendedIndirectRenderCommand"));
    NMV2_CAP_CHECK(!getBool("supportsIntersectionFunctionBuffers"));
    NMV2_CAP_CHECK(!getBool("supportsRayTracingTraversalMetrics"));
    NMV2_CAP_CHECK(!getBool("supportsRayTracingPerComponentMotionInterpolation"));
    NMV2_CAP_CHECK(!getBool("supportsRayTracingAccelerationStructureCPUDeserialization"));
    NMV2_CAP_CHECK(getBool("areProgrammableSamplePositionsSupported"));
    NMV2_CAP_CHECK(getBool("supportsProgrammableSamplePositions"));
    NMV2_CAP_CHECK(((NSUInteger (*)(id, SEL))objc_msgSend)(dev, sel_registerName("maxCustomSamplePositions")) == 4);
    NMV2_CAP_CHECK(getBool("supportsVertexAmplification"));
    NMV2_CAP_CHECK([dev supportsVertexAmplificationCount:1]);
    NMV2_CAP_CHECK([dev supportsVertexAmplificationCount:2]);
    NMV2_CAP_CHECK([dev supportsVertexAmplificationCount:4]);
    NMV2_CAP_CHECK(![dev supportsVertexAmplificationCount:5]);
    NMV2_CAP_CHECK(((NSUInteger (*)(id, SEL))objc_msgSend)(dev, sel_registerName("maxVertexAmplificationCount")) == 4);
    NMV2_CAP_CHECK(getBool("supportsDepthBoundsTesting"));
    NMV2_CAP_CHECK([dev maxArgumentBufferSamplerCount] == 2048);
    NMV2_CAP_CHECK(((NSUInteger (*)(id, SEL))objc_msgSend)(dev, sel_registerName("iosurfaceReadOnlyTextureAlignmentBytes")) == 16);
    NMV2_CAP_CHECK(((NSUInteger (*)(id, SEL))objc_msgSend)(dev, sel_registerName("iosurfaceTextureAlignmentBytes")) == 16);
    NMV2_CAP_CHECK([dev argumentBuffersSupport] == MTLArgumentBuffersTier2);
    NMV2_CAP_CHECK(getBool("supportsArgumentBuffersTier2"));
    const MTLSize sparseSz = [dev sparseTileSizeWithTextureType:MTLTextureType2D
                                                    pixelFormat:MTLPixelFormatBGRA8Unorm
                                                    sampleCount:1];
    NMV2_CAP_CHECK(sparseSz.width == 0 && sparseSz.height == 0 && sparseSz.depth == 0);
#undef NMV2_CAP_CHECK
    if (failures != 0) {
        fprintf(stderr, "FAIL: %u device capability answers wrong\n", failures);
        std::abort();
    }
    printf("PASS: device capability getters report Adreno 740 behaviour\n");
}

static void test_residency_set_roundtrip(id<MTLDevice> dev) {
    MTLResidencySetDescriptor *rsDesc = [[MTLResidencySetDescriptor alloc] init];
    rsDesc.label = @"nmv2-test-residency";
    NSError *rsErr = nil;
    id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rsDesc error:&rsErr];
    assert(rs != nil && rsErr == nil);
    assert([rs.label isEqualToString:@"nmv2-test-residency"]);
    assert(rs.device == dev);
    id<MTLBuffer> tmpBuf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    assert(tmpBuf != nil);
    [rs addAllocation:tmpBuf];
    [rs addAllocation:tmpBuf];
    assert(rs.allocationCount == 1);
    assert([rs containsAllocation:tmpBuf]);
    assert(rs.allocatedSize == 0); // only committed allocations count
    [rs commit];
    assert(rs.allocatedSize >= 4096);
    [rs requestResidency];
    [rs endResidency];
    [rs removeAllAllocations];
    [rs commit];
    assert(rs.allocationCount == 0 && rs.allocatedSize == 0);

    // Command queues and command buffers accept residency sets (no-ops: every BO is resident).
    id<MTLCommandQueue> q = [dev newCommandQueue];
    [q addResidencySet:rs];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    [cb useResidencySet:rs];
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted);
    [q removeResidencySet:rs];

    // Concurrent add/commit/remove from several threads must not corrupt the set.
    dispatch_group_t grp = dispatch_group_create();
    dispatch_queue_t conc = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (int t = 0; t < 8; ++t) {
        dispatch_group_async(grp, conc, ^{
            @autoreleasepool {
                for (int i = 0; i < 16; ++i) {
                    id<MTLBuffer> b = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
                    assert(b != nil);
                    [rs addAllocation:b];
                    [rs commit];
                    [rs removeAllocation:b];
                }
            }
        });
    }
    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    [rs commit];
    assert(rs.allocationCount == 0 && rs.allocatedSize == 0);

    // Metal 3.2 atomic snapshot isolation, MTLAllocation conformance, multi-add/remove,
    // requestResidency/endResidency, and batch-segment split replay.
    id<MTLBuffer> bA = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bB = [dev newBufferWithLength:8192 options:MTLResourceStorageModeShared];
    MTLTextureDescriptor *tDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                     width:16
                                                                                    height:16
                                                                                 mipmapped:NO];
    tDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> tA = [dev newTextureWithDescriptor:tDesc];
    MTLHeapDescriptor *hDesc = [[MTLHeapDescriptor alloc] init];
    hDesc.size = 65536;
    hDesc.storageMode = MTLStorageModePrivate;
    id<MTLHeap> hA = [dev newHeapWithDescriptor:hDesc];
    assert(bA != nil && bB != nil && tA != nil && hA != nil);
    assert([bA conformsToProtocol:@protocol(MTLAllocation)] && bA.allocatedSize >= 4096);
    assert([tA conformsToProtocol:@protocol(MTLAllocation)] && tA.allocatedSize > 0);
    assert([hA conformsToProtocol:@protocol(MTLAllocation)] && hA.allocatedSize >= 65536);

    const id<MTLAllocation> batchAdd[3] = {bA, tA, hA};
    [rs addAllocations:batchAdd count:3];
    assert(rs.allocationCount == 3);
    assert([rs containsAllocation:hA]);
    assert(rs.allocatedSize == 0); // uncommitted!
    NMV2ResidencySet *nrs = (NMV2ResidencySet *)rs;
    assert([nrs nmv2CommittedSnapshot].count == 0);
    const uint64_t gen0 = nrs.currentGeneration;
    assert(gen0 >= 3);
    [rs commit];
    assert(nrs.currentGeneration == gen0 + 1);
    const uint64_t committedSz1 = rs.allocatedSize;
    assert(committedSz1 >= bA.allocatedSize + tA.allocatedSize + hA.allocatedSize);
    assert([nrs nmv2CommittedSnapshot].count == 3);

    // Uncommitted add/remove must NOT alter committed snapshot or allocatedSize until next commit.
    [rs addAllocation:bB];
    [rs removeAllocation:bA];
    assert(rs.allocationCount == 3);
    assert([rs containsAllocation:bB] && ![rs containsAllocation:bA]);
    assert(rs.allocatedSize == committedSz1);
    assert([nrs nmv2CommittedSnapshot].count == 3);
    assert([[nrs nmv2CommittedSnapshot] containsObject:bA]);
    assert(![[nrs nmv2CommittedSnapshot] containsObject:bB]);

    [rs requestResidency];
    assert([nrs nmv2IsResident]);
    [rs commit];
    assert(nrs.currentGeneration == gen0 + 2);
    assert([[nrs nmv2CommittedSnapshot] containsObject:bB]);
    assert(![[nrs nmv2CommittedSnapshot] containsObject:bA]);
    assert(rs.allocatedSize >= bB.allocatedSize + tA.allocatedSize + hA.allocatedSize);

    // Queue batch add/remove + CB useResidencySets across split batch segment.
    const id<MTLResidencySet> rsArr[1] = {rs};
    [q addResidencySets:rsArr count:1];
    id<MTLCommandBuffer> cbSplit = [q commandBuffer];
    [cbSplit useResidencySets:rsArr count:1];
    SEL sealSel = sel_registerName("_sealCurrentBatchSegment");
    assert([cbSplit respondsToSelector:sealSel]);
    assert(((BOOL (*)(id, SEL))objc_msgSend)(cbSplit, sealSel)); // Replay residency snapshot onto fresh split segment.
    [cbSplit commit];
    [cbSplit waitUntilCompleted];
    assert(cbSplit.status == MTLCommandBufferStatusCompleted);
    [q removeResidencySets:rsArr count:1];

    const id<MTLAllocation> batchRem[2] = {bB, hA};
    [rs removeAllocations:batchRem count:2];
    [rs removeAllocation:tA];
    [rs commit];
    [rs endResidency];
    assert(![nrs nmv2IsResident]);
    assert(rs.allocationCount == 0 && rs.allocatedSize == 0);

    printf("PASS: MTLResidencySet add/commit/remove (single and 8 threads + atomic snapshot + split replay)\n");
}

@protocol NMV2SyntheticDefenseProto <NSObject>
@required
- (BOOL)syntheticScalarBoolFlag;
- (NSUInteger)syntheticScalarUintMetric;
- (void)syntheticVoidSetter:(NSUInteger)val;
- (id)newSyntheticForbiddenFactoryObject;
- (id)copySyntheticForbiddenObject;
- (MTLSize)syntheticForbiddenStructReturn;
@end

// A future macOS can add protocol selectors the reference IOGPU/_MTL class does not implement either. The
// resolver then falls back to the conformed protocol's encoding, but only for scalar/void methods: object
// factories (`new*` / `copy*`) and struct returns must stay unresolved.
static void test_protocol_fallback_scalar_only() {
    Class baseObj = objc_getClass("NMV2Object");
    assert(baseObj != Nil);
    Class subCls = objc_allocateClassPair(baseObj, "NMV2TestProtocolFallbackObject", 0);
    assert(subCls != Nil);
    class_addProtocol(subCls, @protocol(NMV2SyntheticDefenseProto));
    objc_registerClassPair(subCls);

    id<NMV2SyntheticDefenseProto> obj = [[subCls alloc] init];
    assert(obj != nil);
    assert([obj respondsToSelector:@selector(syntheticScalarBoolFlag)]);
    assert([obj syntheticScalarBoolFlag] == NO);
    assert([obj syntheticScalarUintMetric] == 0u);
    [obj syntheticVoidSetter:42u];

    assert(![obj respondsToSelector:@selector(newSyntheticForbiddenFactoryObject)]);
    assert(![obj respondsToSelector:@selector(copySyntheticForbiddenObject)]);
    assert(![obj respondsToSelector:@selector(syntheticForbiddenStructReturn)]);
    printf("PASS: protocol-encoding fallback resolves scalar/void selectors only\n");
}

static id<MTLTexture> make_private_rgba8_64(id<MTLDevice> dev) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:64
                                                                                 height:64
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModePrivate; // UBWC on A740
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> t = [dev newTextureWithDescriptor:td];
    assert(t != nil);
    return t;
}

static void test_device_buffer_and_empty_command_buffer(id<MTLDevice> dev) {
    assert([dev conformsToProtocol:@protocol(MTLDevice)]);
    assert(dev.name.length > 0);
    id<MTLBuffer> buf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    assert(buf != nil && buf.length == 4096 && buf.contents != nullptr && buf.gpuAddress != 0);
    memset(buf.contents, 0x3C, buf.length);
    assert(((const uint8_t *)buf.contents)[4095] == 0x3C);

    id<MTLCommandQueue> q = [dev newCommandQueue];
    assert(q != nil);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    assert(cb != nil);
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    printf("PASS: host device, shared buffer and empty command buffer\n");
}

// `_MTLDevice`'s own getters read the embedded limits struct that nm_v2_fill_base_limits() fills
// (IconRendering / iconservicesagent call them directly); they must agree with NMV2DeviceMethods.
static void test_base_limits_table(id<MTLDevice> dev) {
    Class baseCls = objc_getClass("_MTLDevice");
    assert(baseCls != Nil);
    assert([dev respondsToSelector:sel_registerName("limits")]);

    auto callBaseUint = [&](const char *selName) -> uint64_t {
        SEL s = sel_registerName(selName);
        Method m = class_getInstanceMethod(baseCls, s);
        assert(m != nullptr);
        const char *enc = method_getTypeEncoding(m);
        assert(enc != nullptr);
        IMP imp = method_getImplementation(m);
        if (enc[0] == 'I' || enc[0] == 'i') {
            return (uint64_t)((uint32_t (*)(id, SEL))imp)(dev, s);
        }
        return ((uint64_t (*)(id, SEL))imp)(dev, s);
    };
    const char *const sels[] = {
        "maxTextureWidth2D", "maxTextureHeight2D", "maxTextureWidth1D", "maxTextureDimensionCube",
        "maxTextureWidth3D", "maxTextureHeight3D", "maxTextureDepth3D", "maxTextureLayers",
    };
    for (const char *name : sels) {
        const uint64_t own = ((NSUInteger (*)(id, SEL))objc_msgSend)(dev, sel_registerName(name));
        const uint64_t base = callBaseUint(name);
        if (own == 0 || base != own) {
            fprintf(stderr, "FAIL: %s: _MTLDevice=%llu NMV2=%llu\n", name, (unsigned long long)base,
                    (unsigned long long)own);
            std::abort();
        }
    }
    assert(callBaseUint("maxTextureWidth2D") == 16384u);

    // Metal.framework may re-run -initLimits; the table must survive it.
    SEL initLimitsSel = sel_registerName("initLimits");
    assert([dev respondsToSelector:initLimitsSel]);
    ((void (*)(id, SEL))objc_msgSend)(dev, initLimitsSel);
    assert(callBaseUint("maxTextureWidth2D") == 16384u);
    printf("PASS: _MTLDevice base limits table matches device getters\n");
}

static void test_framebuffer_read_capability_reported(id<MTLDevice> dev) {
    BOOL (*getBool)(id, SEL) = (BOOL (*)(id, SEL))objc_msgSend;
    assert(getBool(dev, sel_registerName("isFramebufferReadSupported")));
    assert(getBool(dev, sel_registerName("supportsProgrammableBlending")));
    printf("PASS: framebuffer read / programmable blending advertised\n");
}

// Metal 3 dynamic vertex stride (MTLBufferLayoutStrideDynamic + attributeStride:) is implemented, so the
// device reports it.
static void test_dynamic_attribute_stride_advertised(id<MTLDevice> dev) {
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsDynamicAttributeStride")));
    printf("PASS: dynamic attribute stride advertised\n");
}

// Apple's driver accepts any pointer / length for -newBufferWithBytesNoCopy: (unaligned malloc blocks,
// lengths that are not page multiples). The page-rounded import must expose exactly the caller's bytes and
// return the caller's pointer/length to the deallocator.
static void test_bytes_no_copy_unaligned_and_odd_length(id<MTLDevice> dev) {
    void *pages = nullptr;
    assert(posix_memalign(&pages, 16384, 65536) == 0 && pages != nullptr);
    struct Case { const char *name; uint8_t *ptr; NSUInteger len; uint64_t pageOff; };
    const Case cases[] = {
        {"unaligned + odd length", (uint8_t *)pages + 64, 1000, 64},
        {"aligned + non-page-multiple length", (uint8_t *)pages + 16384, 20000, 0},
        {"aligned + page-multiple length", (uint8_t *)pages + 49152, 16384, 0},
    };
    for (const Case &c : cases) {
        __block int calls = 0;
        __block void *gotPtr = nullptr;
        __block NSUInteger gotLen = 0;
        memset(c.ptr, 0x5A, c.len);
        @autoreleasepool {
            id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:c.ptr
                                                     length:c.len
                                                    options:MTLResourceStorageModeShared
                                                deallocator:^(void *p, NSUInteger l) {
                                                    calls += 1; gotPtr = p; gotLen = l;
                                                }];
            if (!b) fprintf(stderr, "bytesNoCopy %s -> nil\n", c.name);
            assert(b != nil);
            assert(b.contents == c.ptr);
            assert(b.length == c.len);
            assert((b.gpuAddress & 4095ULL) == c.pageOff);
            assert(((const uint8_t *)b.contents)[c.len - 1] == 0x5A);
        }
        assert(calls == 1 && gotPtr == c.ptr && gotLen == c.len);
    }
    free(pages);
    printf("PASS: bytesNoCopy accepts unaligned pointers and non-page-multiple lengths\n");
}

// Sub-rect copies between private (UBWC) textures -- glyph/image atlas updates -- must not fail the command
// buffer.
static void test_tiled_subrect_texture_copy(id<MTLDevice> dev) {
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLTexture> a = make_private_rgba8_64(dev);
    id<MTLTexture> b = make_private_rgba8_64(dev);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromTexture:a sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(32, 32, 1) toTexture:b destinationSlice:0 destinationLevel:0
      destinationOrigin:MTLOriginMake(16, 16, 0)];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) fprintf(stderr, "sub-rect copy: %s\n", cb.error.localizedDescription.UTF8String);
    assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    printf("PASS: sub-rect copyFromTexture between UBWC textures\n");
}

// A command buffer that fails must still signal the events it encoded; otherwise waiters (a later
// encodeWaitForEvent:, another client's waitUntilSignaledValue:) block until they time out.
static void test_failed_command_buffer_signals_events(id<MTLDevice> dev) {
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLTexture> a = make_private_rgba8_64(dev);
    id<MTLTexture> b = make_private_rgba8_64(dev);
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    // The region runs past the source, so the command buffer fails at encode time.
    [bl copyFromTexture:a sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(48, 48, 0)
             sourceSize:MTLSizeMake(32, 32, 1) toTexture:b destinationSlice:0 destinationLevel:0
      destinationOrigin:MTLOriginMake(0, 0, 0)];
    [bl endEncoding];
    [cb encodeSignalEvent:ev value:7];
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusError);
    if (ev.signaledValue != 7) fprintf(stderr, "failed CB left event at %llu\n", (unsigned long long)ev.signaledValue);
    assert(ev.signaledValue == 7);
    printf("PASS: failed command buffer still signals its events\n");
}

// Metal accepts a render pipeline with colour attachments and no fragment function (nothing is written to
// colour); RenderBox's stencil-then-cover path rendering uses one for its stencil-only triangle fans.
static void test_fragmentless_pipeline_with_color_attachment(id<MTLDevice> dev) {
    MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
    d.vertexFunction = make_synthetic_ir3_function(dev, @"test_stencil_fan_vs", MTLFunctionTypeVertex);
    d.fragmentFunction = nil;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    d.colorAttachments[0].blendingEnabled = YES;
    d.stencilAttachmentPixelFormat = MTLPixelFormatStencil8;
    NSError *err = nil;
    id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
    if (!p) fprintf(stderr, "fragment-less pipeline: %s\n", err.localizedDescription.UTF8String);
    assert(p != nil && err == nil);
    Ivar iv = class_getInstanceVariable(object_getClass((id)p), "_mrtExt");
    assert(iv != nullptr);
    const NmV2RenderPipelineMrtExt *mrt =
        (const NmV2RenderPipelineMrtExt *)((const uint8_t *)(__bridge const void *)p + ivar_getOffset(iv));
    assert(mrt->mrt_count == 1u);
    assert(mrt->mrts[0].color_write_mask == 0u && mrt->mrts[0].blend_enable == 0u);
    printf("PASS: fragment-less pipeline with colour attachment created, colour writes off\n");
}

// Client-storage linear textures WindowServer creates on macOS 27 (offset, size, bytesPerRow,
// bytesPerImage as observed on hardware). bytesPerImage is the tight footprint
// `(height - 1) * bytesPerRow + width * bpp`, smaller than `bytesPerRow * height`, and the last case
// ends exactly at a page end. Each must work through newBufferWithBytesNoCopy: + newLinearTexture...,
// through a tight newBufferWithLength:, and through newTiledTextureWithBytesNoCopy:.
static void test_windowserver_linear_textures_all_geometries(id<MTLDevice> dev) {
    struct GeomCase {
        NSUInteger offset;
        NSUInteger width;
        NSUInteger height;
        NSUInteger bpr;
        NSUInteger bpi;
        MTLPixelFormat fmt;
        uint32_t bpp;
    };
    const GeomCase cases[] = {
        {0x0000, 256, 1,   2048, 2048,   MTLPixelFormatRGBA16Float, 8},
        {0x0000, 168, 206, 384,  79056,  MTLPixelFormatRG8Unorm,    2},
        {0x0100, 468, 36,  1920, 69072,  MTLPixelFormatBGRA8Unorm,  4},
        {0x0100, 1,   1,   64,   4,      MTLPixelFormatBGRA8Unorm,  4},
        {0x0fc0, 1,   1,   128,  4,      MTLPixelFormatBGRA8Unorm,  4},
    };

    id<MTLCommandQueue> queue = [dev newCommandQueue];
    assert(queue != nil);
    SEL linSel = sel_registerName("newLinearTextureWithDescriptor:offset:bytesPerRow:bytesPerImage:");
    SEL tiledNoCopySel = sel_registerName("newTiledTextureWithBytesNoCopy:length:descriptor:offset:bytesPerRow:");
    SEL packSel = sel_registerName("_packA740Descriptor:");

    for (const auto &c : cases) {
        const NSUInteger pageLen = (c.offset + c.bpi + 4095u) & ~((NSUInteger)4095u);
        void *rawPages = nullptr;
        assert(posix_memalign(&rawPages, 4096, pageLen) == 0 && rawPages != nullptr);
        memset(rawPages, 0xA5, pageLen);
        uint8_t *clientStart = (uint8_t *)rawPages + c.offset;
        const NSUInteger rowBytes = c.width * c.bpp;
        for (NSUInteger y = 0; y < c.height; ++y) {
            for (NSUInteger x = 0; x < rowBytes; ++x) {
                clientStart[y * c.bpr + x] = (uint8_t)((y * 31u + x * 17u + 0x3Cu) & 0xFFu);
            }
        }

        MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:c.fmt
                                                                                        width:c.width
                                                                                       height:c.height
                                                                                    mipmapped:NO];
        desc.usage = MTLTextureUsageShaderRead;

        // Path A: Exact QuartzCore client-storage path (`newBufferWithBytesNoCopy:` + `newLinearTextureWithDescriptor:`)
        __block BOOL deallocCalled = NO;
        @autoreleasepool {
            id<MTLBuffer> noCopyBuf = [dev newBufferWithBytesNoCopy:rawPages
                                                             length:pageLen
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:^(void *ptr, NSUInteger len) {
                                                            assert(ptr == rawPages && len == pageLen);
                                                            deallocCalled = YES;
                                                        }];
            assert(noCopyBuf != nil);
            desc.storageMode = noCopyBuf.storageMode;
            desc.cpuCacheMode = noCopyBuf.cpuCacheMode;

            id<MTLTexture> texA = (id<MTLTexture>)CFBridgingRelease(
                ((CFTypeRef (*)(id, SEL, MTLTextureDescriptor *, NSUInteger, NSUInteger, NSUInteger))objc_msgSend)(
                    noCopyBuf, linSel, desc, c.offset, c.bpr, c.bpi));
            assert(texA != nil);
            assert(texA.buffer == noCopyBuf);
            assert(texA.bufferOffset == c.offset);
            assert(texA.bufferBytesPerRow == c.bpr);

            uint32_t packed[16] = {};
            const BOOL packOk = ((BOOL (*)(id, SEL, uint32_t *))objc_msgSend)(texA, packSel, packed);
            assert(packOk);

            // Verify CPU `getBytes:` reads exact client-storage bytes from imported host pages!
            std::vector<uint8_t> readback(rowBytes * c.height, 0);
            [texA getBytes:readback.data()
               bytesPerRow:rowBytes
                fromRegion:MTLRegionMake2D(0, 0, c.width, c.height)
               mipmapLevel:0];
            for (NSUInteger y = 0; y < c.height; ++y) {
                assert(memcmp(&readback[y * rowBytes], clientStart + y * c.bpr, rowBytes) == 0);
            }

            // Verify GPU/deferred `MTLBlitCommandEncoder` `copyFromTexture:toBuffer:` + commit/wait!
            id<MTLBuffer> dstBuf = [dev newBufferWithLength:(c.height * ((rowBytes + 63u) & ~((NSUInteger)63u)))
                                                    options:MTLResourceStorageModeShared];
            assert(dstBuf != nil);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromTexture:texA
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(c.width, c.height, 1)
                         toBuffer:dstBuf
                destinationOffset:0
           destinationBytesPerRow:((rowBytes + 63u) & ~((NSUInteger)63u))
          destinationBytesPerImage:0];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
        }
        assert(deallocCalled);

        // Path B: Tight `MTLBuffer` of exact `offset + bpi` length (`< offset + bpr * height`!)
        @autoreleasepool {
            id<MTLBuffer> tightBuf = [dev newBufferWithLength:(c.offset + c.bpi)
                                                      options:MTLResourceStorageModeShared];
            assert(tightBuf != nil);
            memcpy((uint8_t *)tightBuf.contents + c.offset, clientStart, c.bpi);
            id<MTLTexture> texB = (id<MTLTexture>)CFBridgingRelease(
                ((CFTypeRef (*)(id, SEL, MTLTextureDescriptor *, NSUInteger, NSUInteger, NSUInteger))objc_msgSend)(
                    tightBuf, linSel, desc, c.offset, c.bpr, c.bpi));
            assert(texB != nil);
            uint32_t packed[16] = {};
            assert(((BOOL (*)(id, SEL, uint32_t *))objc_msgSend)(texB, packSel, packed));

            // Verify `replaceRegion:` + `getBytes:` on tight buffer never writes/reads past `offset + bpi`!
            std::vector<uint8_t> upload(rowBytes * c.height, 0x5Au);
            [texB replaceRegion:MTLRegionMake2D(0, 0, c.width, c.height)
                    mipmapLevel:0
                      withBytes:upload.data()
                    bytesPerRow:rowBytes];
            std::vector<uint8_t> readback(rowBytes * c.height, 0);
            [texB getBytes:readback.data()
               bytesPerRow:rowBytes
                fromRegion:MTLRegionMake2D(0, 0, c.width, c.height)
               mipmapLevel:0];
            assert(readback == upload);
        }

        // Path C: Direct `[device newTiledTextureWithBytesNoCopy:length:descriptor:offset:bytesPerRow:]`
        @autoreleasepool {
            MTLTextureDescriptor *managedDesc = [desc copy];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            managedDesc.storageMode = MTLStorageModeManaged;
#pragma clang diagnostic pop
            id<MTLTexture> texC = (id<MTLTexture>)CFBridgingRelease(
                ((CFTypeRef (*)(id, SEL, void *, NSUInteger, MTLTextureDescriptor *, NSUInteger, NSUInteger))objc_msgSend)(
                    dev, tiledNoCopySel, rawPages, pageLen, managedDesc, c.offset, c.bpr));
            assert(texC != nil);
            assert(texC.storageMode == MTLStorageModeShared);
            uint32_t packed[16] = {};
            assert(((BOOL (*)(id, SEL, uint32_t *))objc_msgSend)(texC, packSel, packed));
        }

        free(rawPages);
    }
    printf("PASS: all 5 client-storage / tight-last-row linear texture geometries green\n");
}

// Shared texture handles (QuartzCore, CoreImage, IconRendering, SkyLight, VideoToolbox use them). _MTLDevice's
// -newSharedTextureWithDescriptor: asks the driver for the IOSurface creation properties
// (-copyIOSurfaceSharedTextureProperties:), which raised NSInvalidArgumentException before; it then wraps the
// surface in Metal's own MTLSharedTextureHandle (the class other processes decode) and imports it through
// -newSharedTextureWithHandle: -> -newTextureWithDescriptor:iosurface:plane:. The handle resolves its device by
// registry ID among the devices Metal enumerates, which the host test device is not, so the test borrows the
// registry ID of the host's own GPU device; on the tablet the ID is this driver's accelerator.
extern "C" void nm_v2_host_test_set_registry_id(id<MTLDevice> device, uint64_t registryID);

static void test_shared_texture_handle_roundtrip(id<MTLDevice> dev) {
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsSharedTextureHandles")));
    id<MTLDevice> hostGpu = MTLCreateSystemDefaultDevice();
    if (!hostGpu) {
        printf("SKIP: shared texture handles (no host Metal device to resolve the handle's registry ID)\n");
        return;
    }
    const uint64_t savedRegistryID = dev.registryID;
    nm_v2_host_test_set_registry_id(dev, hostGpu.registryID);

    MTLTextureDescriptor *sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                   width:96
                                                                                  height:40
                                                                               mipmapped:NO];
    sd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    sd.storageMode = MTLStorageModePrivate;
    id<MTLTexture> tex = nil;
    @try {
        tex = [dev newSharedTextureWithDescriptor:sd];
    } @catch (NSException *e) {
        fprintf(stderr, "newSharedTextureWithDescriptor: raised %s\n", e.reason.UTF8String);
        std::abort();
    }
    assert(tex != nil && [(id)tex isKindOfClass:objc_getClass("NMV2Texture")]);
    assert(tex.isShareable && tex.width == 96 && tex.height == 40 && tex.pixelFormat == MTLPixelFormatBGRA8Unorm);
    assert(tex.iosurface != nullptr && IOSurfaceGetBytesPerRow(tex.iosurface) >= 96u * 4u);
    tex.label = @"shared-tex";

    MTLSharedTextureHandle *handle = [tex newSharedTextureHandle];
    assert(handle != nil && [handle class] == [MTLSharedTextureHandle class]);
    assert([handle.label isEqualToString:@"shared-tex"]);

    id<MTLTexture> imported = [dev newSharedTextureWithHandle:handle];
    assert(imported != nil && [(id)imported isKindOfClass:objc_getClass("NMV2Texture")]);
    assert(imported.width == 96 && imported.height == 40 && imported.pixelFormat == MTLPixelFormatBGRA8Unorm);
    assert(imported.textureType == MTLTextureType2D && imported.iosurface == tex.iosurface);

    // Descriptors the driver cannot place in a linear IOSurface give nil, not an exception.
    MTLTextureDescriptor *mips = [sd copy];
    mips.mipmapLevelCount = 3;
    assert([dev newSharedTextureWithDescriptor:mips] == nil);

    // Textures without an IOSurface have no handle.
    id<MTLTexture> plain = [dev newTextureWithDescriptor:sd];
    assert(plain != nil && !plain.isShareable && [plain newSharedTextureHandle] == nil);

    nm_v2_host_test_set_registry_id(dev, savedRegistryID);
    printf("PASS: shared texture create / handle / import through Metal's MTLSharedTextureHandle\n");
}

// Driver diagnostics go to the unified log under subsystem org.unixnu.nativemetal, where they are readable
// from sandboxed clients too (`log show --predicate 'subsystem == "org.unixnu.nativemetal"'`). Each distinct
// NSError the driver creates and each unimplemented entry point a client reaches is logged once per process.
static NSArray<NSString *> *nmv2_driver_log_messages(NSDate *since) {
    NSError *err = nil;
    OSLogStore *store = [OSLogStore storeWithScope:OSLogStoreCurrentProcessIdentifier error:&err];
    if (!store) {
        fprintf(stderr, "FAIL: OSLogStore unavailable: %s\n", err.localizedDescription.UTF8String ?: "?");
        std::abort();
    }
    OSLogPosition *pos = [store positionWithDate:since];
    NSPredicate *pred = [NSPredicate predicateWithFormat:@"subsystem == %@", @"org.unixnu.nativemetal"];
    OSLogEnumerator *en = [store entriesEnumeratorWithOptions:0 position:pos predicate:pred error:&err];
    assert(en != nil);
    NSMutableArray<NSString *> *out = [NSMutableArray array];
    for (OSLogEntry *e in en) [out addObject:e.composedMessage ?: @""];
    return out;
}

static NSUInteger nmv2_count_containing(NSArray<NSString *> *msgs, NSString *needle) {
    NSUInteger n = 0;
    for (NSString *m in msgs) {
        if ([m containsString:needle]) ++n;
    }
    return n;
}

static void test_unified_log_errors_and_unsupported_notes_once(id<MTLDevice> dev) {
    NSDate *start = [NSDate dateWithTimeIntervalSinceNow:-1.0];
    // Reading the unified log needs access to logd, which some sandboxes deny: check with a canary first.
    os_log(os_log_create("org.unixnu.nativemetal", "test"), "nmv2-objc-test-canary");
    if (nmv2_count_containing(nmv2_driver_log_messages(start), @"nmv2-objc-test-canary") == 0) {
        printf("SKIP: unified log not readable from this process\n");
        return;
    }
    // A nil descriptor is refused with an NSError (called through objc_msgSend: the parameter is _Nonnull).
    SEL rsSel = @selector(newResidencySetWithDescriptor:error:);
    for (int i = 0; i < 3; ++i) {
        NSError *err = nil;
        id rs = ((id (*)(id, SEL, id, NSError **))objc_msgSend)(dev, rsSel, nil, &err);
        assert(rs == nil && err != nil);
    }
    // An entry point the driver does not implement (rasterization rate maps) is noted once.
    SEL rrmSel = sel_registerName("newRasterizationRateMapWithDescriptor:");
    for (int i = 0; i < 3; ++i) assert(((id (*)(id, SEL, id))objc_msgSend)(dev, rrmSel, nil) == nil);

    NSArray<NSString *> *msgs = nmv2_driver_log_messages(start);
    const NSUInteger errLines = nmv2_count_containing(msgs, @"MTLResidencySetDescriptor is nil");
    const NSUInteger noteLines = nmv2_count_containing(msgs, @"newRasterizationRateMapWithDescriptor:");
    if (errLines != 1 || noteLines != 1) {
        fprintf(stderr, "FAIL: org.unixnu.nativemetal: %lu error lines, %lu unsupported notes (want 1 and 1) of %lu\n",
                (unsigned long)errLines, (unsigned long)noteLines, (unsigned long)msgs.count);
        for (NSString *m in msgs) fprintf(stderr, "  log: %s\n", m.UTF8String);
        std::abort();
    }
    printf("PASS: driver errors and unsupported entry points logged once to org.unixnu.nativemetal\n");
}

// MTLLinkedFunctions.groups must be collected like functions / binaryFunctions / privateFunctions, in an
// order that does not depend on NSDictionary iteration, and a function listed twice must count once, so
// linked-function hashes (pipeline cache keys) are stable.
static void test_linked_functions_groups_collection_and_dedup(id<MTLDevice> dev) {
    // Visible functions carrying (never compiled) metallib bytes, as -[MTLLibrary newFunctionWithName:]
    // creates them; host builds have no AIR compiler to load a real metallib.
    auto makeVisibleFunction = [&](NSString *name, uint8_t seed) -> id<MTLFunction> {
        Class fnCls = objc_getClass("NMV2Function");
        id fn = [[fnCls alloc] init];
        assert(fn != nil);
        object_setIvar(fn, class_getInstanceVariable(fnCls, "_device"), dev);
        object_setIvar(fn, class_getInstanceVariable(fnCls, "_name"), [name copy]);
        const uint8_t fakeMetallib[8] = {'M', 'T', 'L', 'B', seed, 0, 0, 0};
        object_setIvar(fn, class_getInstanceVariable(fnCls, "_metallibData"),
                       [NSData dataWithBytes:fakeMetallib length:sizeof(fakeMetallib)]);
        const uint64_t type = (uint64_t)MTLFunctionTypeVisible;
        memcpy((uint8_t *)(__bridge void *)fn + ivar_getOffset(class_getInstanceVariable(fnCls, "_functionType")),
               &type, sizeof(type));
        uint8_t *hash = (uint8_t *)(__bridge void *)fn + ivar_getOffset(class_getInstanceVariable(fnCls, "_bitCodeHash"));
        for (int i = 0; i < 32; ++i) hash[i] = (uint8_t)(seed * 37u + (uint32_t)i);
        return (id<MTLFunction>)fn;
    };
    id<MTLFunction> fColor = makeVisibleFunction(@"ColorConvert_f32", 1);
    id<MTLFunction> fToneA = makeVisibleFunction(@"ToneMap_A", 2);
    id<MTLFunction> fToneB = makeVisibleFunction(@"ToneMap_B", 3);

    // 1. Groups-only MTLLinkedFunctions (Photos' renderer links its functions this way) must collect
    //    every entry, in sorted group-key order ("grp_a" before "grp_z").
    MTLLinkedFunctions *lf1 = [MTLLinkedFunctions linkedFunctions];
    lf1.groups = @{
        @"grp_z": @[fToneB],
        @"grp_a": @[fColor, fToneA],
    };
    uint32_t missing1 = 99u;
    uint64_t hash1 = 0ULL;
    NSArray<NSString *> *names1 = nm_v2_host_test_collect_linked_function_names(lf1, &missing1, &hash1);
    assert(missing1 == 0u);
    assert(names1.count == 3u);
    assert([names1[0] isEqualToString:@"ColorConvert_f32"]);
    assert([names1[1] isEqualToString:@"ToneMap_A"]);
    assert([names1[2] isEqualToString:@"ToneMap_B"]);

    // 2. Different dictionary insertion order produces identical order and hash.
    MTLLinkedFunctions *lf2 = [MTLLinkedFunctions linkedFunctions];
    lf2.groups = @{
        @"grp_a": @[fColor, fToneA],
        @"grp_z": @[fToneB],
    };
    uint32_t missing2 = 99u;
    uint64_t hash2 = 0ULL;
    NSArray<NSString *> *names2 = nm_v2_host_test_collect_linked_function_names(lf2, &missing2, &hash2);
    assert(missing2 == 0u);
    assert([names2 isEqualToArray:names1]);
    assert(hash2 == hash1 && hash1 != 0ULL);

    // 3. Deduplication across functions + privateFunctions + groups.
    MTLLinkedFunctions *lf3 = [MTLLinkedFunctions linkedFunctions];
    lf3.functions = @[fColor];
    lf3.privateFunctions = @[fToneA];
    lf3.groups = @{ @"all": @[fColor, fToneA, fToneB] };
    uint32_t missing3 = 99u;
    uint64_t hash3 = 0ULL;
    NSArray<NSString *> *names3 = nm_v2_host_test_collect_linked_function_names(lf3, &missing3, &hash3);
    assert(missing3 == 0u);
    assert(names3.count == 3u);
    assert([names3 isEqualToArray:names1]);
    assert(hash3 == hash1);
    printf("PASS: MTLLinkedFunctions.groups deterministic collection and deduplication green\n");
}

// Visible functions carrying (never compiled) metallib bytes, grouped in an NMV2Library the way
// newLibraryWithData: builds one; host builds have no AIR compiler to load a real metallib.
static id<MTLLibrary> make_synthetic_visible_library(id<MTLDevice> dev, NSArray<NSString *> *names, uint8_t seed) {
    Class libCls = objc_getClass("NMV2Library");
    Class fnCls = objc_getClass("NMV2Function");
    id lib = [[libCls alloc] init];
    const uint8_t fakeMetallib[8] = {'M', 'T', 'L', 'B', seed, 0, 0, 0};
    NSData *metallib = [NSData dataWithBytes:fakeMetallib length:sizeof(fakeMetallib)];
    NSMutableDictionary *fns = [NSMutableDictionary dictionary];
    uint8_t n = 0;
    for (NSString *name in names) {
        id fn = [[fnCls alloc] init];
        object_setIvar(fn, class_getInstanceVariable(fnCls, "_device"), dev);
        object_setIvar(fn, class_getInstanceVariable(fnCls, "_name"), [name copy]);
        object_setIvar(fn, class_getInstanceVariable(fnCls, "_metallibData"), metallib);
        const uint64_t type = (uint64_t)MTLFunctionTypeVisible;
        memcpy((uint8_t *)(__bridge void *)fn + ivar_getOffset(class_getInstanceVariable(fnCls, "_functionType")),
               &type, sizeof(type));
        uint8_t *hash = (uint8_t *)(__bridge void *)fn + ivar_getOffset(class_getInstanceVariable(fnCls, "_bitCodeHash"));
        for (int i = 0; i < 32; ++i) hash[i] = (uint8_t)(seed * 59u + n * 7u + (uint32_t)i);
        fns[name] = fn;
        ++n;
    }
    object_setIvar(lib, class_getInstanceVariable(libCls, "_device"), dev);
    object_setIvar(lib, class_getInstanceVariable(libCls, "_metallibData"), metallib);
    object_setIvar(lib, class_getInstanceVariable(libCls, "_functions"), fns);
    return (id<MTLLibrary>)lib;
}

// Callees can come from MTLDynamicLibrary objects instead of MTLLinkedFunctions: compute
// preloadedLibraries (insertLibraries is the same property), render vertex/fragmentPreloadedLibraries, and
// the MTLCompileOptions.libraries a source library was compiled against. Their functions must be linked
// (sorted by name, deduplicated) like MTLLinkedFunctions entries.
static void test_preloaded_and_compile_option_libraries_link(id<MTLDevice> dev) {
    id<MTLLibrary> visLib = make_synthetic_visible_library(dev, @[@"ToneMap_B", @"ColorConvert_f32", @"ToneMap_A"], 1);
    NSError *dlErr = nil;
    id<MTLDynamicLibrary> dynLib = [dev newDynamicLibrary:visLib error:&dlErr];
    if (!dynLib) fprintf(stderr, "newDynamicLibrary: %s\n", dlErr.localizedDescription.UTF8String ?: "nil");
    assert(dynLib != nil && dlErr == nil);
    assert(dynLib.device == dev);
    assert(dynLib.installName.length > 0);

    // 1. preloadedLibraries alone: every library function, in name order.
    uint32_t missing = 99u;
    uint64_t hashPl = 0ULL;
    NSArray<NSString *> *names = nm_v2_host_test_collect_linked_function_names_ex(nil, @[dynLib], &missing, &hashPl);
    NSArray<NSString *> *sorted = @[@"ColorConvert_f32", @"ToneMap_A", @"ToneMap_B"];
    assert(missing == 0u && hashPl != 0ULL);
    assert([names isEqualToArray:sorted]);
    // A plain MTLLibrary in the list is accepted too. A function also named in MTLLinkedFunctions counts
    // once, whether it is the same object or another object for the same bitcode function.
    MTLLinkedFunctions *lf = [MTLLinkedFunctions linkedFunctions];
    id<MTLLibrary> visLibCopy = make_synthetic_visible_library(dev, @[@"ToneMap_B", @"ColorConvert_f32", @"ToneMap_A"], 1);
    lf.functions = @[[visLib newFunctionWithName:@"ToneMap_A"], [visLibCopy newFunctionWithName:@"ToneMap_B"]];
    uint64_t hashMixed = 0ULL;
    names = nm_v2_host_test_collect_linked_function_names_ex(lf, @[visLib], &missing, &hashMixed);
    assert(missing == 0u && names.count == 3u && [names[0] isEqualToString:@"ToneMap_A"]);
    assert([names[1] isEqualToString:@"ToneMap_B"] && [names[2] isEqualToString:@"ColorConvert_f32"]);

    // 2. Compute descriptors: every preloaded library is linked.
    id<MTLLibrary> otherLib = make_synthetic_visible_library(dev, @[@"Blend_Over"], 2);
    id<MTLDynamicLibrary> otherDyn = [dev newDynamicLibrary:otherLib error:nil];
    assert(otherDyn != nil);
    id<MTLLibrary> kernLib = make_synthetic_visible_library(dev, @[@"main_kernel"], 3);
    id<MTLFunction> kernel = [kernLib newFunctionWithName:@"main_kernel"];
    assert(kernel != nil);
    MTLComputePipelineDescriptor *cd = [[MTLComputePipelineDescriptor alloc] init];
    cd.computeFunction = kernel;
    cd.preloadedLibraries = @[dynLib, otherDyn];
    names = nm_v2_host_test_compute_linked_function_names(kernel, cd, &missing);
    assert(missing == 0u && names.count == 4u);
    assert([names.lastObject isEqualToString:@"Blend_Over"]);

    // 3. MTLCompileOptions.libraries of a source library are linked for its functions, and the library
    //    reports the type and install name it was compiled with.
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.libraryType = MTLLibraryTypeDynamic;
    opts.installName = @"@executable_path/libEffects.metallib";
    opts.libraries = @[otherDyn];
    id<MTLLibrary> srcLib = make_synthetic_visible_library(dev, @[@"effect_kernel"], 4);
    nm_v2_host_test_adopt_compile_options(srcLib, opts);
    assert(srcLib.type == MTLLibraryTypeDynamic);
    assert([srcLib.installName isEqualToString:@"@executable_path/libEffects.metallib"]);
    id<MTLFunction> effect = [srcLib newFunctionWithName:@"effect_kernel"];
    MTLComputePipelineDescriptor *cd2 = [[MTLComputePipelineDescriptor alloc] init];
    cd2.computeFunction = effect;
    names = nm_v2_host_test_compute_linked_function_names(effect, cd2, &missing);
    assert(missing == 0u && [names isEqualToArray:@[@"Blend_Over"]]);
    printf("PASS: preloaded and compile-option libraries are linked like MTLLinkedFunctions\n");
}

// A library hands out compiled specializations from an in-memory cache keyed by (function name, constant
// values): each call gets its own clone, so a caller's label / specializedName never reaches the cached
// compile or other callers, and the clone carries every compiled field of the original.
static void test_library_specialized_function_cache(id<MTLDevice> dev) {
    id<MTLLibrary> lib = make_synthetic_visible_library(dev, @[@"blur_kernel"], 5);
    uint8_t fcHash[32]{};
    fcHash[0] = 0xABu;
    fcHash[31] = 0xCDu;
    uint64_t hits = 0ULL, misses = 0ULL;
    assert(nm_v2_host_test_library_spec_cache_roundtrip(lib, @"blur_kernel", fcHash, &hits, &misses));
    assert(misses == 1ULL && hits == 2ULL);

    // Fill every ivar of a function with a distinct value and check the clone reproduces each one (an
    // ivar added later but not copied fails here). The lock and the label are per object.
    Class fnCls = objc_getClass("NMV2Function");
    id src = [[fnCls alloc] init];
    unsigned count = 0;
    Ivar *ivars = class_copyIvarList(fnCls, &count);
    std::vector<id> keepAlive;
    for (unsigned i = 0; i < count; ++i) {
        const char *name = ivar_getName(ivars[i]);
        const char *enc = ivar_getTypeEncoding(ivars[i]);
        if (!strcmp(name, "_lock") || !strcmp(name, "_label")) continue;
        if (enc[0] == '@') {
            id v = !strcmp(name, "_device") ? (id)dev : [NSString stringWithFormat:@"value-of-%s", name];
            keepAlive.push_back(v);
            object_setIvar(src, ivars[i], v);
        } else {
            NSUInteger size = 0;
            NSGetSizeAndAlignment(enc, &size, nullptr);
            uint8_t *p = (uint8_t *)(__bridge void *)src + ivar_getOffset(ivars[i]);
            if (enc[0] == 'B' || enc[0] == 'c') {
                p[0] = 1u; // a BOOL holds 0 or 1 only ('B' on arm64, 'c' on x86_64)
            } else {
                for (NSUInteger b = 0; b < size; ++b) p[b] = (uint8_t)(0x40u + i * 3u + b);
            }
        }
    }
    id clone = nm_v2_host_test_clone_compiled_function((id<MTLFunction>)src);
    assert(clone != nil && clone != src);
    unsigned mismatches = 0;
    for (unsigned i = 0; i < count; ++i) {
        const char *name = ivar_getName(ivars[i]);
        const char *enc = ivar_getTypeEncoding(ivars[i]);
        if (!strcmp(name, "_lock") || !strcmp(name, "_label")) continue;
        BOOL same = NO;
        if (enc[0] == '@') {
            id a = object_getIvar(src, ivars[i]);
            id b = object_getIvar(clone, ivars[i]);
            same = (a == b) || [a isEqual:b];
        } else {
            NSUInteger size = 0;
            NSGetSizeAndAlignment(enc, &size, nullptr);
            same = memcmp((const uint8_t *)(__bridge void *)src + ivar_getOffset(ivars[i]),
                          (const uint8_t *)(__bridge void *)clone + ivar_getOffset(ivars[i]), size) == 0;
        }
        if (!same) {
            fprintf(stderr, "FAIL: clone does not copy NMV2Function ivar %s (%s)\n", name, enc);
            ++mismatches;
        }
    }
    free(ivars);
    assert(mismatches == 0u);
    printf("PASS: library specialization cache hands out independent, complete clones\n");
}
static void set_ivar_bytes(id obj, const char *ivarName, const void *val, size_t len) {
    Ivar iv = class_getInstanceVariable(object_getClass(obj), ivarName);
    if (!iv) fprintf(stderr, "missing ivar %s on %s\n", ivarName, class_getName(object_getClass(obj)));
    assert(iv != nullptr);
    memcpy((uint8_t *)(__bridge void *)obj + ivar_getOffset(iv), val, len);
}

// Bytes of the command buffer's descriptor arena handed out so far; each graphics FAST_BINDLESS
// slice the encoder packs advances it by the (page-rounded) slice size.
static uint64_t desc_arena_offset(id<MTLCommandBuffer> cb) {
    Ivar iv = class_getInstanceVariable(object_getClass((id)cb), "_descArenaOffset");
    assert(iv != nullptr);
    uint64_t v = 0;
    memcpy(&v, (const uint8_t *)(__bridge const void *)cb + ivar_getOffset(iv), sizeof(v));
    return v;
}

// A synthetic IR3 function whose binding reflection says the shader reads bindless slots up to `maxSlot`.
static id<MTLFunction> make_reflected_function(id<MTLDevice> dev, NSString *name, MTLFunctionType type,
                                               BOOL hasRefl, uint32_t maxSlot, BOOL descSet1) {
    id<MTLFunction> fn = make_synthetic_ir3_function(dev, name, type);
    const BOOL refl = hasRefl;
    set_ivar_bytes(fn, "_hasBindingReflection", &refl, sizeof(refl));
    set_ivar_bytes(fn, "_maxReflectedBindlessSlot", &maxSlot, sizeof(maxSlot));
    const BOOL ds1 = descSet1;
    set_ivar_bytes(fn, "_usesDescSet1", &ds1, sizeof(ds1));
    return fn;
}

static id<MTLRenderPipelineState> make_reflected_pipeline(id<MTLDevice> dev, id<MTLFunction> vs, id<MTLFunction> fs) {
    MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
    d.vertexFunction = vs;
    d.fragmentFunction = fs;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    NSError *err = nil;
    id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
    if (!p) fprintf(stderr, "reflected pipeline %s: %s\n", fs.name.UTF8String, err.localizedDescription.UTF8String);
    assert(p != nil);
    return p;
}

// Adreno 740 has no bounds register for SP_*_BINDLESS_BASE: a shader that reads a descriptor slot
// nothing is bound to (an optional sampler, a texture the app leaves nil) reads whatever lies at that
// offset. The graphics slice must cover every slot the shader's reflection names, so such a read hits
// the zeroed slice (a null descriptor), not the next draw's slice packed right after it.
static void test_bindless_slice_covers_reflected_slots(id<MTLDevice> dev) {
    const uint64_t kSlot160Bytes = ((uint64_t)(NM_A740_SLOT_SAMPLER_BASE + 1u) * NM_A740_BINDLESS_DESC_BYTES + 63u) &
                                   ~63ULL; // 10,304 B (64B-aligned bindless slice covering slots 0..160)
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLTexture> rt = make_private_rgba8_64(dev);
    id<MTLBuffer> vb = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLFunction> vs = make_reflected_function(dev, @"test_refl_vs", MTLFunctionTypeVertex, YES, 0u, NO);

    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = rt;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;

    // 1. One shared slice (FS on descriptor set 0): only buffer(0) is bound, the FS samples with
    //    sampler(0) (slot 160). Bound masks alone give a 4 KiB slice (slots 0..63).
    {
        id<MTLFunction> fs = make_reflected_function(dev, @"test_refl_fs_samp0", MTLFunctionTypeFragment, YES,
                                                     NM_A740_SLOT_SAMPLER_BASE, NO);
        id<MTLRenderPipelineState> p = make_reflected_pipeline(dev, vs, fs);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:p];
        [enc setVertexBuffer:vb offset:0 atIndex:0];
        const uint64_t before = desc_arena_offset(cb);
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        const uint64_t slice = desc_arena_offset(cb) - before;
        if (slice < kSlot160Bytes) fprintf(stderr, "set-0 slice %llu B < %llu B\n", (unsigned long long)slice,
                                           (unsigned long long)kSlot160Bytes);
        assert(slice >= kSlot160Bytes);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    }

    // 2. Without binding reflection nothing says which slots the shader reads: keep the full table.
    {
        id<MTLFunction> fs = make_reflected_function(dev, @"test_unreflected_fs", MTLFunctionTypeFragment, NO, 0u, NO);
        id<MTLRenderPipelineState> p = make_reflected_pipeline(dev, vs, fs);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:p];
        [enc setVertexBuffer:vb offset:0 atIndex:0];
        const uint64_t before = desc_arena_offset(cb);
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        const uint64_t slice = desc_arena_offset(cb) - before;
        if (slice != NM_A740_BINDLESS_TABLE_BYTES) fprintf(stderr, "unreflected slice %llu B\n", (unsigned long long)slice);
        assert(slice == NM_A740_BINDLESS_TABLE_BYTES);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    }

    // 3. Split VS/FS slices (FS on descriptor set 1). Switching to a pipeline whose FS reads a higher slot,
    //    with the same bindings, must pack a new FS slice; switching back to the lower one may keep it.
    {
        id<MTLFunction> fsLow = make_reflected_function(dev, @"test_refl_fs_tex1", MTLFunctionTypeFragment, YES,
                                                        NM_A740_SLOT_TEXTURE_BASE + 1u, YES);
        id<MTLFunction> fsHigh = make_reflected_function(dev, @"test_refl_fs_samp0_ds1", MTLFunctionTypeFragment, YES,
                                                         NM_A740_SLOT_SAMPLER_BASE, YES);
        id<MTLRenderPipelineState> pLow = make_reflected_pipeline(dev, vs, fsLow);
        id<MTLRenderPipelineState> pHigh = make_reflected_pipeline(dev, vs, fsHigh);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:pLow];
        [enc setVertexBuffer:vb offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        uint64_t before = desc_arena_offset(cb);
        [enc setRenderPipelineState:pHigh];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        const uint64_t highSlice = desc_arena_offset(cb) - before;
        if (highSlice < kSlot160Bytes) fprintf(stderr, "set-1 slice after switch %llu B\n", (unsigned long long)highSlice);
        assert(highSlice >= kSlot160Bytes);
        before = desc_arena_offset(cb);
        [enc setRenderPipelineState:pLow];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        assert(desc_arena_offset(cb) == before);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    }
    printf("PASS: bindless slices cover reflected slots, full table without reflection\n");
}

// Hand-built reflection table in the nm_air_metallib_inspect_reflection layout (the same fragment function
// the air-to-nir inspection test reads from AIR metadata):
//   constant GainMapParams &params [[buffer(0)]]   // { ToneCurve { float gain; float2 headroom; } curve;
//                                                  //   float4x4 colorMatrix; float weights[4]; }  (96 B)
//   texture2d<half> gainTex [[texture(0)]], sampler linearSampler [[sampler(0)]],
//   constant float4 *unusedBuf [[buffer(1)]] (unused), device uint *rwOut [[buffer(2)]] (read_write)
struct ReflectionTable {
    NmAirReflTypeNode types[5];
    NmAirReflStructMember members[5];
    NmAirReflArgument args[5];
    NmAirInspectedReflection refl;
};

static void fill_reflection_table(ReflectionTable &t) {
    memset(&t, 0, sizeof(t));
    const uint32_t kNone = UINT32_MAX;
    for (NmAirReflTypeNode &n : t.types) n.element_type_idx = kNone;
    t.types[0].data_type = MTLDataTypeFloat;
    t.types[1].data_type = MTLDataTypeArray;
    t.types[1].element_type_idx = 0;
    t.types[1].array_length = 4;
    t.types[1].array_stride = 4;
    t.types[2].data_type = MTLDataTypeStruct; // ToneCurve
    t.types[2].member_start = 0;
    t.types[2].member_count = 2;
    t.types[3].data_type = MTLDataTypeStruct; // GainMapParams
    t.types[3].member_start = 2;
    t.types[3].member_count = 3;
    t.types[3].data_size = 96;
    t.types[4].data_type = MTLDataTypePointer;
    t.types[4].element_type_idx = 3;
    t.types[4].alignment = 16;
    t.types[4].data_size = 96;
    auto member = [&](uint32_t i, const char *name, uint32_t off, MTLDataType dt, uint32_t typeIdx) {
        snprintf(t.members[i].name, sizeof(t.members[i].name), "%s", name);
        t.members[i].offset = off;
        t.members[i].data_type = (uint32_t)dt;
        t.members[i].type_idx = typeIdx;
        t.members[i].argument_index = kNone;
    };
    member(0, "gain", 0, MTLDataTypeFloat, kNone);
    member(1, "headroom", 8, MTLDataTypeFloat2, kNone);
    member(2, "curve", 0, MTLDataTypeStruct, 2);
    member(3, "colorMatrix", 16, MTLDataTypeFloat4x4, kNone);
    member(4, "weights", 80, MTLDataTypeArray, 1);
    auto arg = [&](uint32_t i, const char *name, MTLBindingType type, uint32_t index) -> NmAirReflArgument & {
        NmAirReflArgument &a = t.args[i];
        snprintf(a.name, sizeof(a.name), "%s", name);
        a.type = (uint32_t)type;
        a.index = index;
        a.active = 1;
        a.buffer_type_idx = kNone;
        a.pointer_type_idx = kNone;
        return a;
    };
    NmAirReflArgument &params = arg(0, "params", MTLBindingTypeBuffer, 0);
    params.buffer_alignment = 16;
    params.buffer_data_size = 96;
    params.buffer_data_type = MTLDataTypeStruct;
    params.buffer_type_idx = 3;
    params.pointer_type_idx = 4;
    NmAirReflArgument &tex = arg(1, "gainTex", MTLBindingTypeTexture, 0);
    tex.texture_type = MTLTextureType2D;
    tex.texture_data_type = MTLDataTypeHalf;
    arg(2, "linearSampler", MTLBindingTypeSampler, 0);
    NmAirReflArgument &unused = arg(3, "unusedBuf", MTLBindingTypeBuffer, 1);
    unused.active = 0;
    unused.buffer_alignment = 16;
    unused.buffer_data_size = 16;
    unused.buffer_data_type = MTLDataTypeFloat4;
    NmAirReflArgument &rw = arg(4, "rwOut", MTLBindingTypeBuffer, 2);
    rw.access = MTLBindingAccessReadWrite;
    rw.buffer_alignment = 4;
    rw.buffer_data_size = 4;
    rw.buffer_data_type = MTLDataTypeUInt;
    t.refl.stage = NM_AIR_STAGE_FRAGMENT;
    t.refl.arguments = t.args;
    t.refl.argument_count = 5;
    t.refl.types = t.types;
    t.refl.type_count = 5;
    t.refl.members = t.members;
    t.refl.member_count = 5;
}

static void check_gainmap_bindings(NSArray<id<MTLBinding>> *bindings, const char *where) {
    if (bindings.count != 5u) {
        fprintf(stderr, "FAIL: %s: %lu bindings, expected 5\n", where, (unsigned long)bindings.count);
        std::abort();
    }
    id<MTLBufferBinding> params = (id<MTLBufferBinding>)bindings[0];
    assert([params.name isEqualToString:@"params"] && params.type == MTLBindingTypeBuffer && params.index == 0);
    assert(params.used && params.access == MTLBindingAccessReadOnly);
    assert(params.bufferAlignment == 16 && params.bufferDataSize == 96 && params.bufferDataType == MTLDataTypeStruct);
    MTLStructType *gm = params.bufferStructType;
    assert(gm != nil && gm.members.count == 3);
    assert(params.bufferPointerType.elementStructType == gm && params.bufferPointerType.dataSize == 96);
    MTLStructMember *curve = [gm memberByName:@"curve"];
    assert(curve != nil && curve.offset == 0 && curve.dataType == MTLDataTypeStruct);
    assert(curve.structType.members.count == 2);
    assert([curve.structType memberByName:@"headroom"].offset == 8);
    assert([curve.structType memberByName:@"headroom"].dataType == MTLDataTypeFloat2);
    assert([gm memberByName:@"colorMatrix"].dataType == MTLDataTypeFloat4x4);
    MTLArrayType *weights = [gm memberByName:@"weights"].arrayType;
    assert(weights != nil && weights.arrayLength == 4 && weights.stride == 4 && weights.elementType == MTLDataTypeFloat);
    id<MTLTextureBinding> tex = (id<MTLTextureBinding>)bindings[1];
    assert([tex.name isEqualToString:@"gainTex"] && tex.type == MTLBindingTypeTexture);
    assert(tex.textureType == MTLTextureType2D && tex.textureDataType == MTLDataTypeHalf && !tex.depthTexture);
    assert(bindings[2].type == MTLBindingTypeSampler && [bindings[2].name isEqualToString:@"linearSampler"]);
    assert([bindings[3].name isEqualToString:@"unusedBuf"] && bindings[3].index == 1 && !bindings[3].used);
    id<MTLBufferBinding> rw = (id<MTLBufferBinding>)bindings[4];
    assert(rw.index == 2 && rw.access == MTLBindingAccessReadWrite && rw.bufferDataType == MTLDataTypeUInt);
}

// Pipeline creation with a reflection: out-parameter (cache miss and pipeline-cache hit), the async
// variant, -[MTL*PipelineState reflection] and -[MTLFunction reflectionWithOptions:] report the function's
// AIR argument reflection instead of nil.
static void test_pipeline_reflection_reported(id<MTLDevice> dev) {
    static ReflectionTable table;
    fill_reflection_table(table);
    const MTLPipelineOption opts = MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo;

    id<MTLFunction> vs = make_synthetic_ir3_function(dev, @"refl_test_vs", MTLFunctionTypeVertex);
    id<MTLFunction> fs = make_synthetic_ir3_function(dev, @"refl_test_fs", MTLFunctionTypeFragment);
    assert(nm_v2_host_test_install_inspected_reflection(fs, &table.refl));
    MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
    d.vertexFunction = vs;
    d.fragmentFunction = fs;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    NSError *err = nil;
    MTLRenderPipelineReflection *r1 = nil;
    id<MTLRenderPipelineState> p1 = [dev newRenderPipelineStateWithDescriptor:d options:opts reflection:&r1 error:&err];
    if (!p1) fprintf(stderr, "render pipeline: %s\n", err.localizedDescription.UTF8String);
    assert(p1 != nil);
    if (!r1) {
        fprintf(stderr, "FAIL: render pipeline reflection: out-parameter is nil\n");
        std::abort();
    }
    assert([r1 isKindOfClass:[MTLRenderPipelineReflection class]]);
    assert(r1.vertexBindings.count == 0);
    check_gainmap_bindings(r1.fragmentBindings, "render reflection (miss)");
    MTLRenderPipelineReflection *r2 = nil;
    id<MTLRenderPipelineState> p2 = [dev newRenderPipelineStateWithDescriptor:d options:opts reflection:&r2 error:&err];
    assert(p2 == p1); // served from the pipeline cache
    assert(r2 != nil);
    check_gainmap_bindings(r2.fragmentBindings, "render reflection (cache hit)");
    check_gainmap_bindings(p1.reflection.fragmentBindings, "render pipeline .reflection");

    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block MTLRenderPipelineReflection *asyncRefl = nil;
    [dev newRenderPipelineStateWithDescriptor:d
                                      options:opts
                            completionHandler:^(id<MTLRenderPipelineState> pso, MTLRenderPipelineReflection *r, NSError *e) {
                                (void)e;
                                if (pso) asyncRefl = r;
                                dispatch_semaphore_signal(done);
                            }];
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    assert(asyncRefl != nil);
    check_gainmap_bindings(asyncRefl.fragmentBindings, "render reflection (async)");

    id<MTLFunction> cs = make_synthetic_ir3_function(dev, @"refl_test_cs", MTLFunctionTypeKernel);
    assert(nm_v2_host_test_install_inspected_reflection(cs, &table.refl));
    MTLComputePipelineReflection *c1 = nil;
    id<MTLComputePipelineState> cp1 = [dev newComputePipelineStateWithFunction:cs options:opts reflection:&c1 error:&err];
    if (!cp1) fprintf(stderr, "compute pipeline: %s\n", err.localizedDescription.UTF8String);
    assert(cp1 != nil && c1 != nil && [c1 isKindOfClass:[MTLComputePipelineReflection class]]);
    check_gainmap_bindings(c1.bindings, "compute reflection (function)");
    MTLComputePipelineDescriptor *cd = [[MTLComputePipelineDescriptor alloc] init];
    cd.computeFunction = cs;
    MTLComputePipelineReflection *c2 = nil;
    id<MTLComputePipelineState> cp2 = [dev newComputePipelineStateWithDescriptor:cd options:opts reflection:&c2 error:&err];
    assert(cp2 != nil && c2 != nil);
    check_gainmap_bindings(c2.bindings, "compute reflection (descriptor)");
    check_gainmap_bindings(cp1.reflection.bindings, "compute pipeline .reflection");

    id fnRefl = ((id (*)(id, SEL, MTLPipelineOption))objc_msgSend)(fs, sel_registerName("reflectionWithOptions:"), opts);
    assert([fnRefl isKindOfClass:[MTLFunctionReflection class]]);
    check_gainmap_bindings(((MTLFunctionReflection *)fnRefl).bindings, "function reflectionWithOptions:");
    printf("PASS: pipeline and function reflection report AIR argument bindings (miss, cache hit, async)\n");
}
// SkyLight and IconRendering build CoreImage filter kernels with
// -newComputePipelineStateWithImageFilterFunctionsSPI:imageFilterFunctionInfo:error:. _MTLDevice's own
// implementation links through its private library builder and hands the resulting Apple MTLFunction to
// -newComputePipelineStateWithFunction:error:, which accepts only this driver's functions. The device must
// link through its own -newLibraryWithImageFilterFunctionsSPI:... and build `ciKernelMain` from that library.
// The library SPI is replaced here by one returning a library with a synthetic `ciKernelMain`, because the
// host build has no AIR compiler and cannot load the CoreImage metallibs.
static id gImageFilterStubLibrary = nil;
static int gImageFilterStubCalls = 0;
static NSArray *gImageFilterStubFunctions = nil;
static const void *gImageFilterStubInfo = nullptr;
static id image_filter_library_stub(id, SEL, NSArray *functions, const void *info, NSError **error)
    __attribute__((ns_returns_retained));
static id image_filter_library_stub(id, SEL, NSArray *functions, const void *info, NSError **error) {
    gImageFilterStubCalls += 1;
    gImageFilterStubFunctions = functions;
    gImageFilterStubInfo = info;
    if (error) *error = nil;
    return gImageFilterStubLibrary;
}

static void test_imagefilter_compute_pipeline_links_through_driver_library(id<MTLDevice> dev) {
    Class libCls = objc_getClass("NMV2Library");
    assert(libCls != Nil);
    id lib = [[libCls alloc] init];
    Ivar devIv = class_getInstanceVariable(libCls, "_device");
    Ivar fnsIv = class_getInstanceVariable(libCls, "_functions");
    assert(devIv != nullptr && fnsIv != nullptr);
    object_setIvar(lib, devIv, dev);
    NSMutableDictionary *fns = [NSMutableDictionary dictionary];
    fns[@"ciKernelMain"] = make_synthetic_ir3_function(dev, @"ciKernelMain", MTLFunctionTypeKernel);
    object_setIvar(lib, fnsIv, fns);

    SEL libSel = sel_registerName("newLibraryWithImageFilterFunctionsSPI:imageFilterFunctionInfo:error:");
    SEL psoSel = sel_registerName("newComputePipelineStateWithImageFilterFunctionsSPI:imageFilterFunctionInfo:error:");
    Method libMethod = class_getInstanceMethod(object_getClass(dev), libSel);
    assert(libMethod != nullptr && [dev respondsToSelector:psoSel]);
    IMP savedImp = method_setImplementation(libMethod, (IMP)image_filter_library_stub);

    id<MTLFunction> input = make_synthetic_ir3_function(dev, @"filter_input", MTLFunctionTypeVisible);
    NSArray *inputs = @[input];
    const uint64_t info[3] = {0, 0, 0};
    gImageFilterStubLibrary = lib;
    gImageFilterStubCalls = 0;
    NSError *err = nil;
    id pso = CFBridgingRelease(((CFTypeRef (*)(id, SEL, NSArray *, const void *, NSError **))objc_msgSend)(
        dev, psoSel, inputs, info, &err));
    const int linkCalls = gImageFilterStubCalls;
    const BOOL sameInputs = (gImageFilterStubFunctions == inputs) && (gImageFilterStubInfo == info);

    // A linked library without ciKernelMain is an error, not some other function.
    [fns removeAllObjects];
    fns[@"not_the_kernel"] = make_synthetic_ir3_function(dev, @"not_the_kernel", MTLFunctionTypeKernel);
    NSError *missingErr = nil;
    id missingPso = CFBridgingRelease(((CFTypeRef (*)(id, SEL, NSArray *, const void *, NSError **))objc_msgSend)(
        dev, psoSel, inputs, info, &missingErr));

    method_setImplementation(libMethod, savedImp);
    gImageFilterStubLibrary = nil;
    gImageFilterStubFunctions = nil;

    if (!pso) {
        fprintf(stderr, "image filter pipeline: nil (library SPI calls=%d) err=%s\n", linkCalls,
                err.localizedDescription.UTF8String ?: "-");
    }
    assert(linkCalls >= 1 && sameInputs);
    assert(pso != nil && err == nil);
    assert([pso conformsToProtocol:@protocol(MTLComputePipelineState)]);
    assert(missingPso == nil && missingErr != nil);
    printf("PASS: image-filter compute pipeline links through the driver's image-filter library\n");
}

// The image filter info array CoreImage passes (MTLImageFilterFunctionInfoSPI: early-out flag, argument count,
// arguments of {type, operand, operand}).
struct TestImageFilterArgument {
    uint64_t type;
    uint64_t operands[2];
};
struct TestImageFilterFunctionInfo {
    bool earlyOut;
    uint64_t argumentCount;
    const TestImageFilterArgument *arguments;
};

// _MTLDevice's image-filter linking reads Apple _MTLFunction internals and raised NSInvalidArgumentException
// (-[NMV2Function bitCodeOffset]) for this driver's functions, taking the client process down. Functions the
// driver cannot link must come back as nil + NSError.
static void test_imagefilter_library_spi_fails_cleanly(id<MTLDevice> dev) {
    id<MTLFunction> a = make_synthetic_ir3_function(dev, @"filter_a", MTLFunctionTypeVisible);
    id<MTLFunction> b = make_synthetic_ir3_function(dev, @"filter_b", MTLFunctionTypeVisible);
    const TestImageFilterArgument argsA[] = {{3, {0, 0}}};
    const TestImageFilterArgument argsB[] = {{5, {0, 0}}, {3, {1, 0}}};
    const TestImageFilterFunctionInfo infos[2] = {{false, 1, argsA}, {false, 2, argsB}};
    const char *const sels[] = {
        "newLibraryWithImageFilterFunctionsSPI:imageFilterFunctionInfo:error:",
        "newLibraryWithCIFilters:imageFilterFunctionInfo:error:",
        "newComputePipelineStateWithImageFilterFunctionsSPI:imageFilterFunctionInfo:error:",
    };
    for (const char *selName : sels) {
        NSError *err = nil;
        id out = CFBridgingRelease(((CFTypeRef (*)(id, SEL, NSArray *, const void *, NSError **))objc_msgSend)(
            dev, sel_registerName(selName), @[a, b], infos, &err));
        if (out || !err) fprintf(stderr, "%s: out=%p err=%p\n", selName, (__bridge void *)out, (__bridge void *)err);
        assert(out == nil && err != nil);
    }
    printf("PASS: image-filter linking of functions without AIR bitcode fails with an NSError\n");
}

#if !defined(NM_V2_NO_AIR_COMPILER)
// Request 5 end to end (needs the air-to-nir build and the host's MTLCompiler service): two stitchable functions
// compiled from source are linked into ciKernelMain, as CoreImage's legacy filter graphs are.
static void test_imagefilter_request5_links_ci_kernel_main(id<MTLDevice> dev) {
    NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                    @"[[stitchable]] float4 nm_ci_invert(float4 c) { return float4(1.0f - c.rgb, c.a); }\n"
                    @"[[stitchable]] float4 nm_ci_gain(float4 c, float g) { return float4(c.rgb * g, c.a); }\n";
    NSError *err = nil;
    id<MTLLibrary> srcLib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!srcLib) {
        printf("SKIP: image-filter request 5 (no MSL compiler: %s)\n", err.localizedDescription.UTF8String ?: "-");
        return;
    }
    id<MTLFunction> invert = [srcLib newFunctionWithName:@"nm_ci_invert"];
    id<MTLFunction> gain = [srcLib newFunctionWithName:@"nm_ci_gain"];
    assert(invert != nil && gain != nil);
    // invert(constant 0) feeds gain(previous output, constant 1).
    const TestImageFilterArgument argsInvert[] = {{3, {0, 0}}};
    const TestImageFilterArgument argsGain[] = {{5, {0, 0}}, {3, {1, 0}}};
    const TestImageFilterFunctionInfo infos[2] = {{false, 1, argsInvert}, {false, 2, argsGain}};
    NSError *linkErr = nil;
    id<MTLLibrary> linked = (id<MTLLibrary>)CFBridgingRelease(
        ((CFTypeRef (*)(id, SEL, NSArray *, const void *, NSError **))objc_msgSend)(
            dev, sel_registerName("newLibraryWithImageFilterFunctionsSPI:imageFilterFunctionInfo:error:"),
            @[invert, gain], infos, &linkErr));
    if (!linked) fprintf(stderr, "request 5 link: %s\n", linkErr.localizedDescription.UTF8String ?: "-");
    assert(linked != nil && linkErr == nil);
    assert([(id)linked isKindOfClass:objc_getClass("NMV2Library")]);
    id<MTLFunction> kernel = [linked newFunctionWithName:@"ciKernelMain"];
    assert(kernel != nil && kernel.functionType == MTLFunctionTypeKernel);
    printf("PASS: image-filter request 5 links ciKernelMain from this driver's functions\n");
}

// Photos.app full-screen HDR GainMap Live Photo rendering fuses >255-byte CoreImage DAG kernel names
// (e.g. 361-char ci_affine_..._headroomToneMap_..._hdr_volume_clip). Verify MTLCompiler request 14
// stitching, NMV2Library function listing/lookup, and AIR->NIR->IR3 compute pipeline compilation
// all preserve >255-byte names without truncation, AND exercise real CoreImage CIToneMapHeadroom DAG
// compilation directly against NativeAdrenoMetalDevice.
static void test_stitched_long_function_name_and_coreimage_hdr_dag(id<MTLDevice> dev) {
    NSString *src =
        @"#include <metal_stdlib>\nusing namespace metal;\n"
        @"[[stitchable]] void nm_ci_long_write(uint2 gid, texture2d<float, access::write> outTex, float v) {\n"
        @"    outTex.write(float4(v, v, v, 1.0f), gid);\n"
        @"}\n";
    NSError *err = nil;
    id<MTLLibrary> srcLib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!srcLib) {
        printf("SKIP: long-name stitch test (no MSL compiler: %s)\n", err.localizedDescription.UTF8String ?: "-");
        return;
    }
    id<MTLFunction> callee = [srcLib newFunctionWithName:@"nm_ci_long_write"];
    assert(callee != nil);

    NSString *longName =
        @"ci_affine_clampRect_clamp_to_alpha_linear_to_srgb_swizzle_rgb1_colormatrix_"
        @"ipt_from_hue_chroma_hdr_luma_hue_chroma_scale_by_ratio_ipt_to_hue_chroma_"
        @"colormatrix_premul_headroomToneMap_unpremul_colormatrix_hdr_volume_clip_"
        @"hdr_luma_hue_chroma_ratio_ipt_to_hue_chroma_colormatrix_ipt_to_hue_chroma_"
        @"colormatrix_premul_headroomToneMap_unpremul_colormatrix_hdr_volume_clip";
    assert(longName.length == 365u);

    NSString *dag = [NSString stringWithFormat:
        @"DAGS {\n%@ {\n"
        @"KERNEL;\n"
        @"NODE(node_0) : FUNCTION(nm_ci_long_write), BUILTIN(THREAD_POSITION_IN_GRID), TEXTURE(0), *BUFFER_ADDR(BUFFER(CONSTANT, 0), 0);\n"
        @"}\n}\n", longName];
    SEL dagSel = sel_registerName("newLibraryWithDAG:functions:error:");
    assert([dev respondsToSelector:dagSel]);
    NSError *dagErr = nil;
    id<MTLLibrary> stitchedLib = (id<MTLLibrary>)CFBridgingRelease(
        ((CFTypeRef (*)(id, SEL, NSString *, NSArray *, NSError **))objc_msgSend)(
            dev, dagSel, dag, @[callee], &dagErr));
    if (!stitchedLib) {
        fprintf(stderr, "long-name newLibraryWithDAG failed: %s\n", dagErr.localizedDescription.UTF8String ?: "-");
    }
    assert(stitchedLib != nil && dagErr == nil);
    assert([stitchedLib.functionNames containsObject:longName]);

    id<MTLFunction> stitchedFn = [stitchedLib newFunctionWithName:longName];
    assert(stitchedFn != nil);
    assert([stitchedFn.name isEqualToString:longName]);
    assert(stitchedFn.functionType == MTLFunctionTypeKernel);

    NSError *psoErr = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:stitchedFn error:&psoErr];
    if (!pso) {
        fprintf(stderr, "long-name stitched PSO compile failed: %s\n", psoErr.localizedDescription.UTF8String ?: "-");
    }
    assert(pso != nil && psoErr == nil);

    // Part 2: Drive real Apple CoreImage (if loadable on macOS host) directly against NativeAdrenoMetalDevice
    // with a chained CIToneMapHeadroom + CIColorControls HDR->SDR graph whose stitched DAG name exceeds 300 bytes.
    if (void *ciHandle = dlopen("/System/Library/Frameworks/CoreImage.framework/CoreImage", RTLD_LAZY)) {
        Class ciCtxCls = NSClassFromString(@"CIContext");
        Class ciImgCls = NSClassFromString(@"CIImage");
        auto *symWorkingFmt = (NSString *__unsafe_unretained *)dlsym(ciHandle, "kCIContextWorkingFormat");
        auto *symCacheInt = (NSString *__unsafe_unretained *)dlsym(ciHandle, "kCIContextCacheIntermediates");
        auto *symFmtRGBAh = (const int *)dlsym(ciHandle, "kCIFormatRGBAh");
        auto *symFmtRGBAf = (const int *)dlsym(ciHandle, "kCIFormatRGBAf");
        auto *symFmtRGBA8 = (const int *)dlsym(ciHandle, "kCIFormatRGBA8");
        if (ciCtxCls && ciImgCls && symWorkingFmt && symCacheInt && symFmtRGBAh && symFmtRGBAf && symFmtRGBA8) {
            id ctx = ((id (*)(id, SEL, id, id))objc_msgSend)(
                ciCtxCls, sel_registerName("contextWithMTLDevice:options:"),
                dev, @{ *symWorkingFmt: @(*symFmtRGBAh), *symCacheInt: @NO });
            assert(ctx != nil);

            void *cgHandle = dlopen("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics", RTLD_LAZY);
            using CgCsByNameFn = void *(*)(CFStringRef);
            using CgCsRelFn = void (*)(void *);
            auto csByName = cgHandle ? (CgCsByNameFn)dlsym(cgHandle, "CGColorSpaceCreateWithName") : nullptr;
            auto csRel = cgHandle ? (CgCsRelFn)dlsym(cgHandle, "CGColorSpaceRelease") : nullptr;
            auto *symExtP3 = cgHandle ? (CFStringRef *)dlsym(cgHandle, "kCGColorSpaceExtendedLinearDisplayP3") : nullptr;
            auto *symSrgb = cgHandle ? (CFStringRef *)dlsym(cgHandle, "kCGColorSpaceSRGB") : nullptr;
            if (csByName && csRel && symExtP3 && symSrgb) {
                void *extP3 = csByName(*symExtP3);
                void *srgb = csByName(*symSrgb);
                std::vector<float> pix(64u * 64u * 4u, 2.0f);
                NSData *pixData = [NSData dataWithBytes:pix.data() length:pix.size() * sizeof(float)];
                id img = ((id (*)(id, SEL, id, NSInteger, CGSize, int, void *))objc_msgSend)(
                    ciImgCls,
                    sel_registerName("imageWithBitmapData:bytesPerRow:size:format:colorSpace:"),
                    pixData, (NSInteger)(64 * 16), CGSizeMake(64, 64), *symFmtRGBAf, extP3);
                for (int i = 0; i < 6 && img; ++i) {
                    img = ((id (*)(id, SEL, id, id))objc_msgSend)(
                        img, sel_registerName("imageByApplyingFilter:withInputParameters:"),
                        @"CIToneMapHeadroom", @{ @"inputSourceHeadroom": @(8.0 - i), @"inputTargetHeadroom": @(7.0 - i) });
                    img = ((id (*)(id, SEL, id, id))objc_msgSend)(
                        img, sel_registerName("imageByApplyingFilter:withInputParameters:"),
                        @"CIColorControls", @{ @"inputSaturation": @1.05, @"inputBrightness": @0.01, @"inputContrast": @1.02 });
                }
                if (img) {
                    // Track every >255-byte function lookup on NMV2Library and every compute PSO compile on dev!
                    __block int longLookups = 0;
                    __block int longHits = 0;
                    __block id<MTLFunction> capturedLongFn = nil;
                    Class nvLibCls = objc_getClass("NMV2Library");
                    Method mNewFn = class_getInstanceMethod(nvLibCls, @selector(newFunctionWithName:));
                    IMP origImp = method_getImplementation(mNewFn);
                    IMP probeImp = imp_implementationWithBlock(^id(id libSelf, NSString *fnName) {
                        id r = ((id (*)(id, SEL, id))origImp)(libSelf, @selector(newFunctionWithName:), fnName);
                        if (fnName.length > 255u) {
                            longLookups += 1;
                            if (r != nil) {
                                longHits += 1;
                                capturedLongFn = r;
                            }
                        }
                        return r;
                    });
                    method_setImplementation(mNewFn, probeImp);

                    std::vector<uint8_t> outBuf(64u * 64u * 4u, 0u);
                    ((void (*)(id, SEL, id, void *, NSInteger, CGRect, int, void *))objc_msgSend)(
                        ctx, sel_registerName("render:toBitmap:rowBytes:bounds:format:colorSpace:"),
                        img, outBuf.data(), (NSInteger)(64 * 4), CGRectMake(0, 0, 64, 64), *symFmtRGBA8, srgb);

                    method_setImplementation(mNewFn, origImp);
                    imp_removeBlock(probeImp);
                    assert(longLookups > 0 && longHits == longLookups && capturedLongFn != nil);
                    NSError *ciPsoErr = nil;
                    id<MTLComputePipelineState> ciPso =
                        [dev newComputePipelineStateWithFunction:capturedLongFn error:&ciPsoErr];
                    if (!ciPso) {
                        fprintf(stderr, "real CoreImage HDR DAG PSO compile failed: %s\n",
                                ciPsoErr.localizedDescription.UTF8String ?: "-");
                    }
                    assert(ciPso != nil && ciPsoErr == nil);
                    printf("PASS: real CoreImage >255-byte HDR tone-map DAG (%lu chars) stitched & compiled to A740 IR3 (lookups=%d hits=%d)\n",
                           (unsigned long)capturedLongFn.name.length, longLookups, longHits);
                }
                if (extP3) csRel(extP3);
                if (srgb) csRel(srgb);
            }
        }
    }

    printf("PASS: stitched >255-byte CoreImage HDR DAG name (%lu chars) preserved end-to-end through MTLCompiler + air-to-nir IR3\n",
           (unsigned long)longName.length);
}
#endif


// CPU access to a bytesNoCopy-backed texture (getBytes:, replaceRegion:, ...) scans the device's live
// bytesNoCopy buffers for aliases of the accessed range. WindowServer keeps hundreds of them alive; the
// ones that cannot overlap must not cost more than the range check (no weak-owner load, no retain, no
// deferred-release dispatch per call), and their deallocators must still run once the client drops them.
static void test_direct_lease_scan_with_unrelated_host_imports(id<MTLDevice> dev) {
    const size_t kPage = 16384;
    const size_t kOthers = 256;
    void *region = nullptr;
    assert(posix_memalign(&region, kPage, kPage * (kOthers + 1)) == 0 && region != nullptr);
    uint8_t *bytes = (uint8_t *)region;
    for (size_t i = 0; i < kPage * (kOthers + 1); ++i) bytes[i] = (uint8_t)(i * 7u + 3u);

    __block int targetDeallocs = 0;
    __block int otherDeallocs = 0;
    double nsAlone = 0.0, nsWithOthers = 0.0;
    @autoreleasepool {
        id<MTLBuffer> target = [dev newBufferWithBytesNoCopy:bytes
                                                      length:kPage
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:^(void *, NSUInteger) { targetDeallocs += 1; }];
        assert(target != nil);
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                      width:64
                                                                                     height:64
                                                                                  mipmapped:NO];
        td.storageMode = MTLStorageModeShared;
        td.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> tex = [target newTextureWithDescriptor:td offset:0 bytesPerRow:256];
        assert(tex != nil);

        // Reads pixel (5, 9) and checks it against the backing bytes.
        auto readPixel = [&]() {
            uint32_t px = 0;
            [tex getBytes:&px bytesPerRow:4 fromRegion:MTLRegionMake2D(5, 9, 1, 1) mipmapLevel:0];
            uint32_t want = 0;
            memcpy(&want, bytes + 9 * 256 + 5 * 4, 4);
            assert(px == want);
        };
        readPixel();
        const bool bench = nmv2_bench_enabled();
        if (bench) nsAlone = nmv2_bench_median_ns_per_iter(20000, 7, readPixel);

        NSMutableArray<id<MTLBuffer>> *others = [NSMutableArray array];
        for (size_t i = 1; i <= kOthers; ++i) {
            id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:bytes + i * kPage
                                                     length:kPage
                                                    options:MTLResourceStorageModeShared
                                                deallocator:^(void *, NSUInteger) { otherDeallocs += 1; }];
            assert(b != nil);
            [others addObject:b];
        }
        readPixel();
        if (bench) nsWithOthers = nmv2_bench_median_ns_per_iter(20000, 7, readPixel);
        others = nil;
    }
    // Every deallocator runs once its buffer is gone (possibly on the deferred-release queue).
    for (int spin = 0; spin < 1000 && (otherDeallocs != (int)kOthers || targetDeallocs != 1); ++spin) {
        usleep(1000);
    }
    assert(otherDeallocs == (int)kOthers && targetDeallocs == 1);
    free(region);
    if (nmv2_bench_enabled()) {
        printf("BENCH: getBytes 1px on bytesNoCopy texture: %.0f ns alone, %.0f ns with %zu unrelated bytesNoCopy "
               "buffers (%.1f ns per unrelated buffer)\n",
               nsAlone, nsWithOthers, kOthers, (nsWithOthers - nsAlone) / (double)kOthers);
    }
    printf("PASS: CPU access with %zu unrelated live bytesNoCopy buffers\n", kOthers);
}


// A cold AIR -> IR3 compile takes tens to hundreds of milliseconds. While one runs on a background thread
// (newRenderPipelineStateWithDescriptor:completionHandler:, a GCD compile in WindowServer, ...), other
// threads of the process must keep submitting command buffers and hitting the pipeline cache.
static void test_submit_and_pipeline_cache_not_blocked_by_shader_compile(id<MTLDevice> dev) {
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLBuffer> buf = [dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = make_synthetic_ir3_function(dev, @"test_compile_lock_vs", MTLFunctionTypeVertex);
    pd.fragmentFunction = make_synthetic_ir3_function(dev, @"test_compile_lock_fs", MTLFunctionTypeFragment);
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    NSError *err = nil;
    id<MTLRenderPipelineState> first = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
    assert(first != nil && err == nil);

    // Runs `body` on this thread while another thread holds the compiler for 400 ms; returns its time in ms.
    const uint32_t kHoldUs = 400000;
    auto msWhileCompiling = [&](void (^body)(void)) -> double {
        dispatch_semaphore_t held = dispatch_semaphore_create(0);
        dispatch_semaphore_t released = dispatch_semaphore_create(0);
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
            nm_v2_host_test_hold_air_compiler_lock(dev, kHoldUs, ^{ dispatch_semaphore_signal(held); });
            dispatch_semaphore_signal(released);
        });
        dispatch_semaphore_wait(held, DISPATCH_TIME_FOREVER);
        const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        body();
        const uint64_t t1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        dispatch_semaphore_wait(released, DISPATCH_TIME_FOREVER);
        return (double)(t1 - t0) / 1e6;
    };

    __block id<MTLCommandBuffer> cb = nil;
    const double submitMs = msWhileCompiling(^{
        cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl fillBuffer:buf range:NSMakeRange(0, 256) value:7];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    });
    assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    __block id<MTLRenderPipelineState> again = nil;
    const double cacheMs = msWhileCompiling(^{
        NSError *e = nil;
        again = [dev newRenderPipelineStateWithDescriptor:pd error:&e];
    });
    assert(again == first);
    printf("while a %u ms compile holds the compiler: submit + wait %.3f ms, pipeline cache hit %.3f ms\n",
           kHoldUs / 1000u, submitMs, cacheMs);
    // Waiting for the compile would take ~400 ms.
    assert(submitMs < 100.0 && cacheMs < 100.0);
    printf("PASS: submits and pipeline-cache hits do not wait for a shader compile\n");
}


// Async library / function / pipeline creation (…completionHandler:) compiles at the caller's QoS, capped at
// USER_INITIATED, as Metal does when it forwards the request to the compiler service: a background or utility
// caller's compiles must not be raised to USER_INITIATED, where they compete with foreground work.
static void test_async_compile_runs_at_caller_qos(id<MTLDevice> dev) {
    struct QosCase { qos_class_t caller; qos_class_t expected; };
    const QosCase cases[] = {
        {QOS_CLASS_BACKGROUND, QOS_CLASS_BACKGROUND},
        {QOS_CLASS_UTILITY, QOS_CLASS_UTILITY},
        {QOS_CLASS_DEFAULT, QOS_CLASS_DEFAULT},
        {QOS_CLASS_USER_INITIATED, QOS_CLASS_USER_INITIATED},
        {QOS_CLASS_USER_INTERACTIVE, QOS_CLASS_USER_INITIATED},
    };
    dispatch_queue_t callerQueue = dispatch_queue_create("nmv2.test.async-compile-caller", DISPATCH_QUEUE_SERIAL);
    for (const QosCase &c : cases) {
        __block qos_class_t callerRan = QOS_CLASS_UNSPECIFIED;
        __block qos_class_t compileRan = QOS_CLASS_UNSPECIFIED;
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        // Enforce the caller's QoS: a block submitted from this (main) thread would otherwise inherit its QoS.
        dispatch_block_t caller = dispatch_block_create_with_qos_class(DISPATCH_BLOCK_ENFORCE_QOS_CLASS, c.caller, 0, ^{
            callerRan = qos_class_self();
            // Host builds have no AIR compiler, so the library fails; the handler still runs where the compile ran.
            [dev newLibraryWithSource:@"kernel void k() {}"
                              options:nil
                    completionHandler:^(id<MTLLibrary>, NSError *) {
                        compileRan = qos_class_self();
                        dispatch_semaphore_signal(done);
                    }];
        });
        dispatch_async(callerQueue, caller);
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
        assert(callerRan == c.caller);
        if (compileRan != c.expected) {
            fprintf(stderr, "FAIL: caller QoS 0x%x: async compile ran at 0x%x, expected 0x%x\n", (unsigned)c.caller,
                    (unsigned)compileRan, (unsigned)c.expected);
            std::abort();
        }
        // Asynchronous function reflection follows the same rule.
        __block qos_class_t reflRan = QOS_CLASS_UNSPECIFIED;
        id<MTLFunction> fn = make_synthetic_ir3_function(dev, @"qos_refl_vs", MTLFunctionTypeVertex);
        dispatch_block_t reflCaller = dispatch_block_create_with_qos_class(DISPATCH_BLOCK_ENFORCE_QOS_CLASS, c.caller, 0, ^{
            ((void (*)(id, SEL, MTLPipelineOption, void (^)(id)))objc_msgSend)(
                fn, sel_registerName("reflectionWithOptions:completionHandler:"), MTLPipelineOptionNone, ^(id) {
                    reflRan = qos_class_self();
                    dispatch_semaphore_signal(done);
                });
        });
        dispatch_async(callerQueue, reflCaller);
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
        if (reflRan != c.expected) {
            fprintf(stderr, "FAIL: caller QoS 0x%x: async reflection ran at 0x%x, expected 0x%x\n",
                    (unsigned)c.caller, (unsigned)reflRan, (unsigned)c.expected);
            std::abort();
        }
    }
    printf("PASS: async compiles and reflection run at the caller's QoS, capped at USER_INITIATED\n");
}

// Asynchronous shader/PSO compilation dispatches directly onto GCD without an ad-hoc semaphore cap,
// so concurrent compiles scale naturally across active CPU cores (aligned with Apple Metal).
static void test_async_compile_runs_concurrently_without_hardcoded_cap(id<MTLDevice> dev) {
    (void)dev;
    const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    const uint32_t workers = (ncpu >= 6) ? 6u : (ncpu >= 4 ? 4u : 2u);
    struct AsyncBarrier {
        std::mutex mu;
        std::condition_variable cv;
        uint32_t arrived = 0u;
        uint32_t peak = 0u;
        bool timedOut = false;
    };
    auto state = std::make_shared<AsyncBarrier>();
    dispatch_group_t grp = dispatch_group_create();
    for (uint32_t i = 0; i < workers; ++i) {
        dispatch_group_enter(grp);
        nm_v2_host_test_dispatch_async_compile(^{
            {
                std::unique_lock<std::mutex> lk(state->mu);
                state->arrived += 1u;
                if (state->arrived > state->peak) state->peak = state->arrived;
                if (state->arrived == workers) {
                    state->cv.notify_all();
                } else {
                    if (!state->cv.wait_for(lk, std::chrono::seconds(5), [&]() { return state->arrived == workers; })) {
                        state->timedOut = true;
                    }
                }
            }
            dispatch_group_leave(grp);
        });
    }
    const long waitRc = dispatch_group_wait(grp, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(10ULL * NSEC_PER_SEC)));
    assert(waitRc == 0);
    assert(!state->timedOut);
    assert(state->peak == workers);
    printf("PASS: async compiles execute concurrently across %u workers (ncpu=%ld)\n", workers, ncpu);
}


// A device whose submit, completion and handler work runs on real-time executor threads, as in WindowServer.
static id<MTLDevice> realtime_executor_device(void) {
    static id<MTLDevice> sDev = nil;
    if (!sDev) {
        const char *prev = getenv("NM_V2_REALTIME_EXECUTORS");
        std::string saved = prev ? prev : "";
        setenv("NM_V2_REALTIME_EXECUTORS", "1", 1);
        sDev = nm_v2_create_host_test_device();
        if (prev) setenv("NM_V2_REALTIME_EXECUTORS", saved.c_str(), 1); else unsetenv("NM_V2_REALTIME_EXECUTORS");
        assert(sDev != nil);
    }
    return sDev;
}

static id<MTLCommandBuffer> commit_one_fill(id<MTLCommandQueue> q, id<MTLBuffer> buf) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl fillBuffer:buf range:NSMakeRange(0, 256) value:7];
    [bl endEncoding];
    [cb commit];
    return cb;
}

// With real-time executors the queue's submit drain, the device's completion work and the queue's handler
// delivery run on dedicated threads instead of dispatch queues; ordering and waits must not change.
static void test_realtime_executors_keep_queue_semantics(id<MTLDevice>) {
    id<MTLDevice> dev = realtime_executor_device();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLBuffer> buf = [dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
    assert(q != nil && buf != nil);

    // Scheduled handlers run before completed handlers, both in commit order.
    __block os_unfair_lock orderLock = OS_UNFAIR_LOCK_INIT;
    __block std::vector<int> scheduledOrder, completedOrder;
    id<MTLCommandBuffer> last = nil;
    for (int i = 0; i < 64; ++i) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl fillBuffer:buf range:NSMakeRange(0, 256) value:(uint8_t)i];
        [bl endEncoding];
        [cb addScheduledHandler:^(id<MTLCommandBuffer>) {
            os_unfair_lock_lock(&orderLock);
            scheduledOrder.push_back(i);
            os_unfair_lock_unlock(&orderLock);
        }];
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            assert(done.status == MTLCommandBufferStatusCompleted);
            char name[64] = {};
            pthread_getname_np(pthread_self(), name, sizeof(name));
            assert(strstr(name, "rt-callback") != nullptr);
            os_unfair_lock_lock(&orderLock);
            assert(scheduledOrder.size() > completedOrder.size());
            completedOrder.push_back(i);
            os_unfair_lock_unlock(&orderLock);
        }];
        [cb commit];
        last = cb;
    }
    [last waitUntilCompleted];
    os_unfair_lock_lock(&orderLock);
    assert(scheduledOrder.size() == 64 && completedOrder.size() == 64);
    for (int i = 0; i < 64; ++i) assert(scheduledOrder[(size_t)i] == i && completedOrder[(size_t)i] == i);
    os_unfair_lock_unlock(&orderLock);

    // A command buffer that waits on an event is submitted by the queue's submit executor, not inline;
    // the one committed behind it stays behind it.
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    id<MTLCommandBuffer> waiting = [q commandBuffer];
    [waiting encodeWaitForEvent:ev value:1];
    id<MTLBlitCommandEncoder> wbl = [waiting blitCommandEncoder];
    [wbl fillBuffer:buf range:NSMakeRange(0, 256) value:1];
    [wbl endEncoding];
    [waiting commit];
    id<MTLCommandBuffer> behind = commit_one_fill(q, buf);
    __block BOOL scheduledFromOtherThread = NO;
    dispatch_semaphore_t otherDone = dispatch_semaphore_create(0);
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
        [behind waitUntilScheduled];
        scheduledFromOtherThread = YES;
        dispatch_semaphore_signal(otherDone);
    });
    usleep(20000);
    assert(waiting.status == MTLCommandBufferStatusCommitted && behind.status == MTLCommandBufferStatusCommitted);
    assert(!scheduledFromOtherThread);
    ev.signaledValue = 1;
    [behind waitUntilCompleted];
    dispatch_semaphore_wait(otherDone, DISPATCH_TIME_FOREVER);
    assert(waiting.status == MTLCommandBufferStatusCompleted && behind.status == MTLCommandBufferStatusCompleted);

    // Queues come and go; their executor threads exit with them.
    for (int i = 0; i < 32; ++i) {
        @autoreleasepool {
            id<MTLCommandQueue> tmp = [dev newCommandQueue];
            [commit_one_fill(tmp, buf) waitUntilCompleted];
        }
    }
    printf("PASS: real-time executors keep submit, handler and completion ordering and waits\n");
}

// Root-token tracking must resolve shared backing roots for both bytesNoCopy views and small-slab
// suballocated buffers so command-buffer write tracking / CPU cache coherence matches the root BO.
static void test_buffer_tracking_root_token_nocopy_and_small_slab(id<MTLDevice> dev) {
    auto readResToken = [](id obj) -> uint64_t {
        Ivar iv = class_getInstanceVariable(object_getClass(obj), "_res");
        assert(iv != nullptr);
        NmV2ResourceInfo info{};
        memcpy(&info, (const uint8_t *)(__bridge const void *)obj + ivar_getOffset(iv), sizeof(info));
        return info.token_id;
    };

    // 1. bytesNoCopy views sharing a single host-import root BO page (works on 4 KiB x86_64 & 16 KiB arm64).
    const size_t hostPg = (size_t)vm_page_size;
    const size_t halfPg = hostPg / 2u;
    void *pages = nullptr;
    assert(posix_memalign(&pages, hostPg, hostPg) == 0 && pages != nullptr);
    @autoreleasepool {
        id<MTLBuffer> b1 = [dev newBufferWithBytesNoCopy:pages
                                                  length:halfPg
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
        id<MTLBuffer> b2 = [dev newBufferWithBytesNoCopy:(uint8_t *)pages + halfPg
                                                  length:halfPg
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
        assert(b1 != nil && b2 != nil);
        Ivar ncIv = class_getInstanceVariable(object_getClass((id)b1), "_noCopyRoot");
        assert(ncIv != nullptr);
        id ncRoot1 = object_getIvar(b1, ncIv);
        id ncRoot2 = object_getIvar(b2, ncIv);
        assert(ncRoot1 != nil && ncRoot1 == ncRoot2);
        const uint64_t expectedNcRootTok = readResToken(ncRoot1);
        assert(expectedNcRootTok != 0ULL);
        assert(nm_v2_host_test_buffer_tracking_root_token(b1) == expectedNcRootTok);
        assert(nm_v2_host_test_buffer_tracking_root_token(b2) == expectedNcRootTok);
        assert(expectedNcRootTok != readResToken(b1));
        assert(expectedNcRootTok != readResToken(b2));
    }
    free(pages);

    // 2. 256-byte small-slab suballocated buffers sharing a small-buffer slab root BO.
    @autoreleasepool {
        id<MTLBuffer> s1 = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        id<MTLBuffer> s2 = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        assert(s1 != nil && s2 != nil);
        Ivar slabIv = class_getInstanceVariable(object_getClass((id)s1), "_smallSlab");
        assert(slabIv != nullptr);
        id slab1 = object_getIvar(s1, slabIv);
        id slab2 = object_getIvar(s2, slabIv);
        assert(slab1 != nil && slab1 == slab2);
        const uint64_t expectedSlabTok = readResToken(slab1);
        assert(expectedSlabTok != 0ULL);
        assert(nm_v2_host_test_buffer_tracking_root_token(s1) == expectedSlabTok);
        assert(nm_v2_host_test_buffer_tracking_root_token(s2) == expectedSlabTok);
        assert(expectedSlabTok != readResToken(s1));
        assert(expectedSlabTok != readResToken(s2));
    }
    printf("PASS: buffer tracking root token resolves shared root for bytesNoCopy views and 256B small-slab buffers\n");
}

// Non-uniform dispatchThreads:threadsPerThreadgroup: emits exact SP_CS_NDRANGE_1/3/5 and
// SP_CS_NDRANGE_7 last workgroup size, while uniform dispatchThreadgroups: emits full local size;
// compute pipelines with barriers cap maxTotalThreadsPerThreadgroup to max_waves * threadExecutionWidth.
// BC1-BC7: every format creates, the 4080x240 BC7 atlas Photos allocates (Shared and Managed) round-trips
// through replaceRegion:/getBytes: in 4x4 blocks, a BC7 sRGB view is allowed, a non-multiple-of-4 mip chain
// round-trips, a write at a misaligned block origin is ignored, and buffer/texture blits (GPU path and the
// unaligned deferred CPU path, including a sub-rect texture copy) move whole blocks. Regions whose size is
// not whole blocks (Photos' aspect-fit sprites) cover the blocks they touch, as on an Apple GPU
// (scripts/nm-ca-harness/bc_partial_region.js in the workspace repo).
static void test_bc1_to_bc7_textures_uploads_and_blits(id<MTLDevice> dev) {
    assert([dev supportsBCTextureCompression]);
    const MTLPixelFormat allBc[14] = {
        MTLPixelFormatBC1_RGBA, MTLPixelFormatBC1_RGBA_sRGB, MTLPixelFormatBC2_RGBA, MTLPixelFormatBC2_RGBA_sRGB,
        MTLPixelFormatBC3_RGBA, MTLPixelFormatBC3_RGBA_sRGB, MTLPixelFormatBC4_RUnorm, MTLPixelFormatBC4_RSnorm,
        MTLPixelFormatBC5_RGUnorm, MTLPixelFormatBC5_RGSnorm, MTLPixelFormatBC6H_RGBFloat, MTLPixelFormatBC6H_RGBUfloat,
        MTLPixelFormatBC7_RGBAUnorm, MTLPixelFormatBC7_RGBAUnorm_sRGB,
    };
    for (size_t i = 0; i < 14; ++i) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:allBc[i]
                                                                                     width:32 height:16 mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModeShared;
        id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
        assert(tex != nil);
    }

    // Photos' thumbnail atlas: 4080x240 BC7 = 1020x60 blocks of 16 B (16,320 B per block row).
    const NSUInteger bc7Bpr = 1020u * 16u, bc7Rows = 60u;
    const size_t bc7Total = (size_t)bc7Bpr * (size_t)bc7Rows;
    std::vector<uint8_t> srcBytes(bc7Total);
    for (size_t i = 0; i < bc7Total; ++i) srcBytes[i] = (uint8_t)((i * 131u + 17u) & 0xFFu);
    for (MTLStorageMode mode : {MTLStorageModeShared, MTLStorageModeManaged}) {
        MTLTextureDescriptor *bd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBC7_RGBAUnorm
                                                                                     width:4080 height:240 mipmapped:NO];
        bd.storageMode = mode;
        bd.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> atlas = [dev newTextureWithDescriptor:bd];
        assert(atlas != nil);
        [atlas replaceRegion:MTLRegionMake2D(0, 0, 4080, 240) mipmapLevel:0 withBytes:srcBytes.data() bytesPerRow:bc7Bpr];
        std::vector<uint8_t> out(bc7Total, 0u);
        [atlas getBytes:out.data() bytesPerRow:bc7Bpr fromRegion:MTLRegionMake2D(0, 0, 4080, 240) mipmapLevel:0];
        assert(memcmp(srcBytes.data(), out.data(), bc7Total) == 0);
        // One 240x240 sprite slot (60x60 blocks) at x = 480, as the atlas fills its slots.
        std::vector<uint8_t> slot((size_t)60u * 16u * 60u, 0x5Au);
        [atlas replaceRegion:MTLRegionMake2D(480, 0, 240, 240) mipmapLevel:0 withBytes:slot.data() bytesPerRow:60u * 16u];
        std::vector<uint8_t> slotOut(slot.size(), 0u);
        [atlas getBytes:slotOut.data() bytesPerRow:60u * 16u fromRegion:MTLRegionMake2D(480, 0, 240, 240) mipmapLevel:0];
        assert(memcmp(slot.data(), slotOut.data(), slot.size()) == 0);
        // Photos' aspect-fit sprites (format 4532: long side 240, short side follows the photo): 240x150 at
        // x = 720 covers 60x38 blocks; 150x240 at x = 960 covers 38x60. The block rows below stay untouched.
        std::vector<uint8_t> wide((size_t)60u * 16u * 38u, 0xC3u), tall((size_t)38u * 16u * 60u, 0x3Cu);
        [atlas replaceRegion:MTLRegionMake2D(720, 0, 240, 150) mipmapLevel:0 withBytes:wide.data() bytesPerRow:60u * 16u];
        [atlas replaceRegion:MTLRegionMake2D(960, 0, 150, 240) mipmapLevel:0 withBytes:tall.data() bytesPerRow:38u * 16u];
        std::vector<uint8_t> wideOut(wide.size(), 0u), tallOut(tall.size(), 0u), below((size_t)60u * 16u, 0u);
        [atlas getBytes:wideOut.data() bytesPerRow:60u * 16u fromRegion:MTLRegionMake2D(720, 0, 240, 150) mipmapLevel:0];
        [atlas getBytes:tallOut.data() bytesPerRow:38u * 16u fromRegion:MTLRegionMake2D(960, 0, 150, 240) mipmapLevel:0];
        [atlas getBytes:below.data() bytesPerRow:60u * 16u fromRegion:MTLRegionMake2D(720, 152, 240, 4) mipmapLevel:0];
        assert(memcmp(wide.data(), wideOut.data(), wide.size()) == 0);
        assert(memcmp(tall.data(), tallOut.data(), tall.size()) == 0);
        assert(memcmp(below.data(), srcBytes.data() + 38u * bc7Bpr + 180u * 16u, below.size()) == 0);
        if (mode == MTLStorageModeShared) {
            id<MTLTexture> srgbView = [atlas newTextureViewWithPixelFormat:MTLPixelFormatBC7_RGBAUnorm_sRGB];
            assert(srgbView != nil);
            assert([atlas newTextureViewWithPixelFormat:MTLPixelFormatRGBA32Uint] == nil);  // 1x1 vs 4x4 blocks
        }
    }

    // Non-multiple-of-4 BC1 (8 B per block) mip chain 10x10 -> 5x5 -> 2x2 -> 1x1.
    MTLTextureDescriptor *md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBC1_RGBA
                                                                                 width:10 height:10 mipmapped:YES];
    md.storageMode = MTLStorageModeShared;
    id<MTLTexture> mip = [dev newTextureWithDescriptor:md];
    assert(mip != nil && mip.mipmapLevelCount == 4);
    const NSUInteger mipW[4] = {10, 5, 2, 1};
    for (NSUInteger lvl = 0; lvl < 4; ++lvl) {
        const NSUInteger blocks = (mipW[lvl] + 3u) / 4u, bpr = blocks * 8u;
        std::vector<uint8_t> in((size_t)(bpr * blocks), (uint8_t)(0xA0u + lvl)), back(in.size(), 0u);
        [mip replaceRegion:MTLRegionMake2D(0, 0, mipW[lvl], mipW[lvl]) mipmapLevel:lvl withBytes:in.data() bytesPerRow:bpr];
        [mip getBytes:back.data() bytesPerRow:bpr fromRegion:MTLRegionMake2D(0, 0, mipW[lvl], mipW[lvl]) mipmapLevel:lvl];
        assert(memcmp(in.data(), back.data(), in.size()) == 0);
    }
    uint8_t poison[16];
    memset(poison, 0xEE, sizeof(poison));
    [mip replaceRegion:MTLRegionMake2D(2, 0, 4, 4) mipmapLevel:0 withBytes:poison bytesPerRow:8];  // not on a block edge
    std::vector<uint8_t> level0(24u * 3u, 0u);
    [mip getBytes:level0.data() bytesPerRow:24 fromRegion:MTLRegionMake2D(0, 0, 10, 10) mipmapLevel:0];
    for (uint8_t b : level0) assert(b == 0xA0u);

    // Blits on BC7 32x16 (8x4 blocks, 128 B per block row, 512 B in all).
    id<MTLCommandQueue> q = [dev newCommandQueue];
    MTLTextureDescriptor *bt = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBC7_RGBAUnorm
                                                                                 width:32 height:16 mipmapped:NO];
    bt.storageMode = MTLStorageModeShared;
    id<MTLTexture> tA = [dev newTextureWithDescriptor:bt];
    id<MTLTexture> tB = [dev newTextureWithDescriptor:bt];
    id<MTLBuffer> gpuBuf = [dev newBufferWithLength:512 options:MTLResourceStorageModeShared];
    assert(tA != nil && tB != nil && gpuBuf != nil);
    {
        // 64-byte aligned: GPU A2D path (batch builder and emitter convert to block coordinates).
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:gpuBuf sourceOffset:0 sourceBytesPerRow:128 sourceBytesPerImage:512
                sourceSize:MTLSizeMake(32, 16, 1) toTexture:tA destinationSlice:0 destinationLevel:0
         destinationOrigin:MTLOriginMake(0, 0, 0)];
        [bl copyFromTexture:tA sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(32, 16, 1) toTexture:tB destinationSlice:0 destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
        [bl copyFromTexture:tB sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(32, 16, 1) toBuffer:gpuBuf destinationOffset:0
     destinationBytesPerRow:128 destinationBytesPerImage:512];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    }
    {
        // Offset 1 with <=512 block rows: v229 promotes unaligned linear buffer<->texture copies
        // to pure-GPU 1-byte blit_copy_buffer (zero CPU drain); host-mock encodes PM4 without
        // executing on hardware, so verify clean command-buffer acceptance here.
        id<MTLBuffer> up = [dev newBufferWithLength:1 + 512 options:MTLResourceStorageModeShared];
        id<MTLBuffer> down = [dev newBufferWithLength:1 + 512 options:MTLResourceStorageModeShared];
        uint8_t *upPtr = (uint8_t *)up.contents + 1;
        for (size_t i = 0; i < 512; ++i) upPtr[i] = (uint8_t)((i * 7u + 3u) & 0xFFu);
        memset(down.contents, 0, 1 + 512);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:up sourceOffset:1 sourceBytesPerRow:128 sourceBytesPerImage:512
                sourceSize:MTLSizeMake(32, 16, 1) toTexture:tA destinationSlice:0 destinationLevel:0
         destinationOrigin:MTLOriginMake(0, 0, 0)];
        [bl copyFromTexture:tA sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(4, 4, 0)
                 sourceSize:MTLSizeMake(16, 8, 1) toTexture:tB destinationSlice:0 destinationLevel:0
          destinationOrigin:MTLOriginMake(8, 4, 0)];
        [bl copyFromTexture:tA sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(32, 16, 1) toBuffer:down destinationOffset:1
     destinationBytesPerRow:128 destinationBytesPerImage:512];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    }

    {
        // Deferred CPU BC7 path (>512 block rows with effBpr != texPitch and unaligned offset 1):
        // verify bit-exact block-row upload + readback data on CPU.
        MTLTextureDescriptor *tallBc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBC7_RGBAUnorm
                                                               width:32 height:2064 mipmapped:NO];
        tallBc.storageMode = MTLStorageModeShared;
        id<MTLTexture> tTall = [dev newTextureWithDescriptor:tallBc];
        assert(tTall != nil);
        const NSUInteger blkRows = 2064 / 4; // 516 > 512
        const NSUInteger srcBpr = 144;       // != 128B rowBytes
        const NSUInteger totalBuf = 1 + srcBpr * blkRows;
        id<MTLBuffer> up = [dev newBufferWithLength:totalBuf options:MTLResourceStorageModeShared];
        id<MTLBuffer> down = [dev newBufferWithLength:totalBuf options:MTLResourceStorageModeShared];
        assert(up != nil && down != nil);
        uint8_t *upPtr = (uint8_t *)up.contents + 1;
        for (NSUInteger r = 0; r < blkRows; ++r) {
            for (NSUInteger x = 0; x < 128; ++x) {
                upPtr[r * srcBpr + x] = (uint8_t)(((r * 13u + x * 5u + 7u) & 0xFFu));
            }
        }
        memset(down.contents, 0, totalBuf);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:up sourceOffset:1 sourceBytesPerRow:srcBpr sourceBytesPerImage:srcBpr * blkRows
                sourceSize:MTLSizeMake(32, 2064, 1) toTexture:tTall destinationSlice:0 destinationLevel:0
         destinationOrigin:MTLOriginMake(0, 0, 0)];
        [bl copyFromTexture:tTall sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(32, 2064, 1) toBuffer:down destinationOffset:1
     destinationBytesPerRow:srcBpr destinationBytesPerImage:srcBpr * blkRows];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
        const uint8_t *downPtr = (const uint8_t *)down.contents + 1;
        for (NSUInteger r = 0; r < blkRows; ++r) {
            assert(memcmp(downPtr + r * srcBpr, upPtr + r * srcBpr, 128) == 0);
        }
    }

    // Blits whose size is not whole blocks: 10x6 at (8, 4) covers blocks (2,1)..(4,2), 3x2 blocks of 16 B.
    // Both offset 0 (A2D GPU path) and offset 1 (v229 GPU 1-byte blit_copy_buffer path) encode cleanly
    // on host-mock without failing the command buffer.
    for (NSUInteger off : {(NSUInteger)0u, (NSUInteger)1u}) {
        id<MTLTexture> tC = [dev newTextureWithDescriptor:bt];
        id<MTLTexture> tD = [dev newTextureWithDescriptor:bt];
        std::vector<uint8_t> zero(512, 0u);
        [tC replaceRegion:MTLRegionMake2D(0, 0, 32, 16) mipmapLevel:0 withBytes:zero.data() bytesPerRow:128];
        [tD replaceRegion:MTLRegionMake2D(0, 0, 32, 16) mipmapLevel:0 withBytes:zero.data() bytesPerRow:128];
        id<MTLBuffer> up = [dev newBufferWithLength:off + 128 options:MTLResourceStorageModeShared];
        id<MTLBuffer> down = [dev newBufferWithLength:off + 128 options:MTLResourceStorageModeShared];
        uint8_t *upPtr = (uint8_t *)up.contents + off;
        for (size_t i = 0; i < 128; ++i) upPtr[i] = (uint8_t)((i * 11u + 5u + off) & 0xFFu);
        memset(down.contents, 0, off + 128);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:up sourceOffset:off sourceBytesPerRow:64 sourceBytesPerImage:128
                sourceSize:MTLSizeMake(10, 6, 1) toTexture:tC destinationSlice:0 destinationLevel:0
         destinationOrigin:MTLOriginMake(8, 4, 0)];
        [bl copyFromTexture:tC sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(8, 4, 0)
                 sourceSize:MTLSizeMake(10, 6, 1) toTexture:tD destinationSlice:0 destinationLevel:0
          destinationOrigin:MTLOriginMake(16, 8, 0)];
        [bl copyFromTexture:tC sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(8, 4, 0)
                 sourceSize:MTLSizeMake(10, 6, 1) toBuffer:down destinationOffset:off
     destinationBytesPerRow:64 destinationBytesPerImage:128];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    }

    // Heap size query and heap placement agree for a BC7 texture.
    MTLTextureDescriptor *hd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBC7_RGBAUnorm
                                                                                 width:4080 height:240 mipmapped:NO];
    hd.storageMode = MTLStorageModePrivate;
    const MTLSizeAndAlign sa = [dev heapTextureSizeAndAlignWithDescriptor:hd];
    assert(sa.size >= bc7Total);
    MTLHeapDescriptor *heapDesc = [[MTLHeapDescriptor alloc] init];
    heapDesc.size = sa.size;
    heapDesc.storageMode = MTLStorageModePrivate;
    id<MTLHeap> heap = [dev newHeapWithDescriptor:heapDesc];
    if (heap) assert([heap newTextureWithDescriptor:hd] != nil);
    printf("PASS: BC1-BC7 textures, 4080x240 BC7 atlas uploads, views, mips and block blits\n");
}

static void test_nonuniform_dispatch_threads_pm4_and_barrier_occupancy(id<MTLDevice> dev) {
    id<MTLFunction> fnDefault = make_synthetic_ir3_function(dev, @"test_nonuniform_cs", MTLFunctionTypeKernel);
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fnDefault error:&err];
    assert(pso != nil && err == nil);
    assert(pso.maxTotalThreadsPerThreadgroup == 1024u);

    // Barrier occupancy cap: max_waves * threadExecutionWidth (clamped to [64, 1024]).
    {
        id<MTLFunction> fnBar64 = make_synthetic_ir3_function(dev, @"test_bar_occ_64_cs", MTLFunctionTypeKernel);
        const uint32_t fullRegs = 24u; // THREAD64 (width=64)
        const uint32_t maxWaves = 6u;
        const BOOL hasBar = YES;
        set_ivar_bytes(fnBar64, "_fullRegs", &fullRegs, sizeof(fullRegs));
        set_ivar_bytes(fnBar64, "_csMaxWaves", &maxWaves, sizeof(maxWaves));
        set_ivar_bytes(fnBar64, "_csHasBarrier", &hasBar, sizeof(hasBar));
        id<MTLComputePipelineState> psoBar64 = [dev newComputePipelineStateWithFunction:fnBar64 error:&err];
        assert(psoBar64 != nil && err == nil);
        assert(psoBar64.threadExecutionWidth == 64u);
        assert(psoBar64.maxTotalThreadsPerThreadgroup == 384u);

        id<MTLFunction> fnBar128 = make_synthetic_ir3_function(dev, @"test_bar_occ_128_cs", MTLFunctionTypeKernel);
        const uint32_t flags128 = 1u << 1; // THREAD128 (width=128)
        const uint32_t maxWaves4 = 4u;
        set_ivar_bytes(fnBar128, "_shaderFlags", &flags128, sizeof(flags128));
        set_ivar_bytes(fnBar128, "_csMaxWaves", &maxWaves4, sizeof(maxWaves4));
        set_ivar_bytes(fnBar128, "_csHasBarrier", &hasBar, sizeof(hasBar));
        id<MTLComputePipelineState> psoBar128 = [dev newComputePipelineStateWithFunction:fnBar128 error:&err];
        assert(psoBar128 != nil && err == nil);
        assert(psoBar128.threadExecutionWidth == 128u);
        assert(psoBar128.maxTotalThreadsPerThreadgroup == 512u);
    }

    auto extractNdRange = [&](const uint32_t *words, uint32_t count,
                              uint32_t &nd1, uint32_t &nd3, uint32_t &nd5, uint32_t &nd7) {
        const uint32_t nd0Reg = SP_CS_NDRANGE_0(A7XX, .dword = 0u).reg;
        const uint32_t nd7Reg = SP_CS_NDRANGE_7(A7XX, .dword = 0u).reg;
        uint32_t seen = 0u;
        for (uint32_t i = 0; i < count;) {
            const uint32_t hdr = words[i];
            const uint32_t type = hdr >> 28u;
            if (type == 4u) {
                const uint32_t reg = (hdr >> 8u) & 0x3FFFFu;
                const uint32_t cnt = hdr & 0x7Fu;
                assert(i + 1u + cnt <= count);
                for (uint32_t k = 0; k < cnt; ++k) {
                    const uint32_t r = reg + k;
                    const uint32_t v = words[i + 1u + k];
                    if (r == nd0Reg + 1u) { nd1 = v; seen |= 1u << 0; }
                    else if (r == nd0Reg + 3u) { nd3 = v; seen |= 1u << 1; }
                    else if (r == nd0Reg + 5u) { nd5 = v; seen |= 1u << 2; }
                    else if (r == nd7Reg) { nd7 = v; seen |= 1u << 3; }
                }
                i += 1u + cnt;
            } else if (type == 7u) {
                const uint32_t cnt = hdr & 0x7FFFu;
                assert(i + 1u + cnt <= count);
                i += 1u + cnt;
            } else {
                assert(false && "unexpected PM4 packet type");
            }
        }
        assert(seen == 0xFu);
    };

    id<MTLCommandQueue> q = [dev newCommandQueue];
    assert(q != nil);
    std::vector<uint32_t> pm4Words(4096u, 0u);

    // 1. Non-uniform dispatchThreads:(60, 15, 1) threadsPerThreadgroup:(16, 8, 1)
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc dispatchThreads:MTLSizeMake(60, 15, 1) threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);

        uint32_t wc = 0u;
        assert(nm_v2_host_test_emit_last_batch_pm4(dev, pm4Words.data(), (uint32_t)pm4Words.size(), &wc));
        uint32_t nd1 = 0, nd3 = 0, nd5 = 0, nd7 = 0;
        extractNdRange(pm4Words.data(), wc, nd1, nd3, nd5, nd7);
        const uint32_t expNd7 = static_cast<uint32_t>(SP_CS_NDRANGE_7(
            A7XX, .localsizex = 11, .localsizey = 6, .localsizez = 0).value);
        assert(nd1 == 60u && nd3 == 15u && nd5 == 1u && nd7 == expNd7);
    }

    // 2. Uniform dispatchThreadgroups:(4, 2, 1) threadsPerThreadgroup:(16, 8, 1)
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc dispatchThreadgroups:MTLSizeMake(4, 2, 1) threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);

        uint32_t wc = 0u;
        assert(nm_v2_host_test_emit_last_batch_pm4(dev, pm4Words.data(), (uint32_t)pm4Words.size(), &wc));
        uint32_t nd1 = 0, nd3 = 0, nd5 = 0, nd7 = 0;
        extractNdRange(pm4Words.data(), wc, nd1, nd3, nd5, nd7);
        const uint32_t expNd7 = static_cast<uint32_t>(SP_CS_NDRANGE_7(
            A7XX, .localsizex = 15, .localsizey = 7, .localsizez = 0).value);
        assert(nd1 == 64u && nd3 == 16u && nd5 == 1u && nd7 == expNd7);
    }
    printf("PASS: non-uniform dispatchThreads PM4 SP_CS_NDRANGE_1/3/5/7 and barrier-aware maxTotalThreadsPerThreadgroup\n");
}

// Run on a thread with a Mach time-constraint policy (like WindowServer's compositor), with twice as many
// QOS_CLASS_USER_INTERACTIVE threads as CPUs spinning: time from commit to waitUntilCompleted returning, and
// from commit to the completed handler running, on the default (dispatch) device and the real-time one.
static void bench_realtime_waiter_under_cpu_contention(id<MTLDevice> dispatchDev) {
    if (!nmv2_bench_enabled()) return;
    struct Stats { double p50, p99, max; };
    auto stats = [](std::vector<double> v) -> Stats {
        std::sort(v.begin(), v.end());
        return {v[v.size() / 2], v[(v.size() * 99) / 100], v.back()};
    };
    struct Ctx {
        id<MTLDevice> dev;
        std::vector<double> waitUs, handlerUs;
    };
    auto runMeasured = [](Ctx *ctx) {
        pthread_t th;
        pthread_create(&th, nullptr, [](void *arg) -> void * {
            Ctx *c = (Ctx *)arg;
            mach_timebase_info_data_t tb;
            mach_timebase_info(&tb);
            auto absFromNs = [&](uint64_t ns) { return (uint32_t)(ns * tb.denom / tb.numer); };
            thread_time_constraint_policy_data_t tc{};
            tc.period = absFromNs(16666667);
            tc.computation = absFromNs(2000000);
            tc.constraint = absFromNs(16666667);
            tc.preemptible = TRUE;
            const kern_return_t kr = thread_policy_set(pthread_mach_thread_np(pthread_self()), THREAD_TIME_CONSTRAINT_POLICY,
                                                       (thread_policy_t)&tc, THREAD_TIME_CONSTRAINT_POLICY_COUNT);
            assert(kr == KERN_SUCCESS);
            id<MTLCommandQueue> q = [c->dev newCommandQueue];
            id<MTLBuffer> buf = [c->dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
            for (int i = 0; i < 330; ++i) {
                @autoreleasepool {
                    __block std::atomic<uint64_t> handlerAt{0};
                    std::atomic<uint64_t> *handlerAtPtr = &handlerAt;
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl fillBuffer:buf range:NSMakeRange(0, 256) value:7];
                    [bl endEncoding];
                    [cb addCompletedHandler:^(id<MTLCommandBuffer>) { handlerAtPtr->store(nmv2_now_ns()); }];
                    const uint64_t t0 = nmv2_now_ns();
                    [cb commit];
                    [cb waitUntilCompleted];
                    const uint64_t t1 = nmv2_now_ns();
                    assert(cb.status == MTLCommandBufferStatusCompleted);
                    if (i >= 30) {
                        c->waitUs.push_back((double)(t1 - t0) / 1000.0);
                        c->handlerUs.push_back((double)(handlerAt.load() - t0) / 1000.0);
                    }
                }
                usleep(2000);
            }
            return nullptr;
        }, ctx);
        pthread_join(th, nullptr);
    };

    static std::atomic<bool> spin{false};
    const int nSpinners = 2 * (int)[[NSProcessInfo processInfo] activeProcessorCount];
    std::vector<pthread_t> spinners((size_t)nSpinners);
    auto startSpinners = [&]() {
        spin.store(true);
        for (auto &t : spinners) {
            pthread_attr_t attr;
            pthread_attr_init(&attr);
            pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
            pthread_create(&t, &attr, [](void *) -> void * {
                volatile uint64_t x = 0;
                while (spin.load(std::memory_order_relaxed)) x = x + 1;
                return nullptr;
            }, nullptr);
            pthread_attr_destroy(&attr);
        }
    };
    auto stopSpinners = [&]() {
        spin.store(false);
        for (auto &t : spinners) pthread_join(t, nullptr);
    };

    const char *names[2] = {"dispatch queues", "real-time executors"};
    id<MTLDevice> devs[2] = {dispatchDev, realtime_executor_device()};
    for (int round = 0; round < 2; ++round) {
        for (int d = 0; d < 2; ++d) {
            Ctx ctx{devs[d], {}, {}};
            startSpinners();
            runMeasured(&ctx);
            stopSpinners();
            const Stats w = stats(ctx.waitUs), h = stats(ctx.handlerUs);
            printf("BENCH: %-19s %d UI-QoS spinners: commit->waitUntilCompleted p50 %.0f us p99 %.0f us max %.0f us; "
                   "commit->completed handler p50 %.0f us p99 %.0f us max %.0f us\n",
                   names[d], nSpinners, w.p50, w.p99, w.max, h.p50, h.p99, h.max);
        }
    }
}



static void test_cpu_error_preserves_shared_desc_arena(id<MTLDevice> dev) {
    id<MTLCommandQueue> q = [dev newCommandQueue];
    // Warm up the shared 1 MiB descriptor arena via a valid draw with a bound texture/buffer.
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:64
                                                                                 height:64
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> rt = [dev newTextureWithDescriptor:td];
    id<MTLBuffer> ubo = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    id<MTLFunction> vs = make_synthetic_ir3_function(dev, @"r1c_arena_vs", MTLFunctionTypeVertex);
    id<MTLFunction> fs = make_synthetic_ir3_function(dev, @"r1c_arena_fs", MTLFunctionTypeFragment);
    MTLRenderPipelineDescriptor *rpd = [[MTLRenderPipelineDescriptor alloc] init];
    rpd.vertexFunction = vs;
    rpd.fragmentFunction = fs;
    rpd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    NSError *err = nil;
    id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:rpd error:&err];
    assert(pso != nil && err == nil);
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:pso];
        [enc setVertexBuffer:ubo offset:0 atIndex:0];
        [enc setFragmentTexture:rt atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);
    }
    const void *arenaBefore = nm_v2_host_test_shared_desc_arena_ptr(dev);
    assert(arenaBefore != nullptr);

    // Now trigger a CPU-side pre-submit error (NM_V2_ERR_UNSUPPORTED, fenceRetired == YES).
    id<MTLTexture> a = make_private_rgba8_64(dev);
    id<MTLTexture> b = make_private_rgba8_64(dev);
    {
        id<MTLCommandBuffer> badCb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [badCb blitCommandEncoder];
        [bl copyFromTexture:a sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(48, 48, 0)
                 sourceSize:MTLSizeMake(32, 32, 1) toTexture:b destinationSlice:0 destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
        [bl endEncoding];
        [badCb commit];
        [badCb waitUntilCompleted];
        assert(badCb.status == MTLCommandBufferStatusError);
    }
    const void *arenaAfter = nm_v2_host_test_shared_desc_arena_ptr(dev);
    assert(arenaAfter == arenaBefore &&
           "CPU-side command-buffer error must not purge shared 1 MiB descriptor arena");
    printf("PASS: CPU-side command-buffer error preserves shared descriptor arena\n");
}

static void test_r4_purgeable_memory_chrome_and_gl_apis(id<MTLDevice> dev) {
    // 1. PR #69 advertises Metal3 + Mac2, shared texture handles + GL caps.
    assert([dev supportsFamily:MTLGPUFamilyMetal3]);
    assert([dev supportsFamily:MTLGPUFamilyMac2]);
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsSharedTextureHandles")));
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsPrimitiveRestartOverride")));
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsMirrorClampToEdgeSamplerMode")));
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supports32bpcMSAATextures")));
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsUnalignedVertexFetch")));
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsTexture2DMultisampleArray")));
    {
        MTLTextureDescriptor *msad = [[MTLTextureDescriptor alloc] init];
        msad.textureType = MTLTextureType2DMultisampleArray;
        msad.pixelFormat = MTLPixelFormatRGBA8Unorm;
        msad.width = 16; msad.height = 16; msad.arrayLength = 3; msad.sampleCount = 4;
        msad.storageMode = MTLStorageModePrivate;
        msad.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> msArr = [dev newTextureWithDescriptor:msad];
        assert(msArr != nil && msArr.arrayLength == 3 && msArr.sampleCount == 4);
        id<MTLTexture> msSlice1 = [msArr newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           textureType:MTLTextureType2DMultisample
                                                                levels:NSMakeRange(0, 1)
                                                                slices:NSMakeRange(1, 1)];
        assert(msSlice1 != nil && msSlice1.sampleCount == 4);
    }
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsCustomBorderColor")));
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("isCustomBorderColorSupported")));
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsMSAADepthResolve")));
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsMSAADepthResolveFilter")));
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsMSAAStencilResolve")));
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsMSAAStencilResolveFilter")));
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsRenderPassWithoutRenderTarget")));
    {
        MTLSamplerDescriptor *csd = [[MTLSamplerDescriptor alloc] init];
        csd.sAddressMode = MTLSamplerAddressModeClampToBorderColor;
        csd.tAddressMode = MTLSamplerAddressModeClampToBorderColor;
        ((void (*)(id, SEL, NSUInteger))objc_msgSend)(csd, sel_registerName("setBorderColorSPI:"), 3u);
        ((void (*)(id, SEL, uint32_t))objc_msgSend)(csd, sel_registerName("setCustomBorderColorValue_0:"), 0x3F000000u);
        ((void (*)(id, SEL, uint32_t))objc_msgSend)(csd, sel_registerName("setCustomBorderColorValue_1:"), 0x3F800000u);
        id<MTLSamplerState> cs1 = [dev newSamplerStateWithDescriptor:csd];
        id<MTLSamplerState> cs2 = [dev newSamplerStateWithDescriptor:csd];
        assert(cs1 != nil && cs2 != nil);
    }

    // 2. Working set cap is bounded <= 5.5 GiB on <=16 GiB systems, or <= 12 GiB on 20+ GiB xlarge UMA macOS.
    const uint64_t ws = [dev recommendedMaxWorkingSetSize];
    const uint64_t wsCeiling =
        (NSProcessInfo.processInfo.physicalMemory >= 20ULL * 1024ULL * 1024ULL * 1024ULL)
            ? (12288ULL * 1024ULL * 1024ULL)
            : (5632ULL * 1024ULL * 1024ULL);
    assert(ws > 0ULL && ws <= wsCeiling);

    // 3. In-process MSL compiler argument formatting (macOS Metal 2.4 + Metal 3.1 + sorted macros).
    MTLCompileOptions *opt24 = [[MTLCompileOptions alloc] init];
    opt24.languageVersion = MTLLanguageVersion2_4;
    opt24.preserveInvariance = YES;
    opt24.preprocessorMacros = @{@"Z_KEY": @2, @"A_KEY": @"hello world"};
    NSString *ck24 = nil;
    NSString *args24 = nm_v2_host_test_msl_compile_args(opt24, &ck24);
    assert([args24 containsString:@"-std=macos-metal2.4"]);
    assert([args24 containsString:@"-fpreserve-invariance"]);
    assert([args24 containsString:@"-fmodules-cache-path="]);
    assert(![ck24 containsString:@"-fmodules-cache-path="]);
    const NSRange rA = [ck24 rangeOfString:@"-DA_KEY=hello world"];
    const NSRange rZ = [ck24 rangeOfString:@"-DZ_KEY=2"];
    assert(rA.location != NSNotFound && rZ.location != NSNotFound && rA.location < rZ.location);

    MTLCompileOptions *opt31 = [[MTLCompileOptions alloc] init];
    opt31.languageVersion = MTLLanguageVersion3_1;
    NSString *args31 = nm_v2_host_test_msl_compile_args(opt31, nil);
    assert([args31 containsString:@"-std=metal3.1"]);

    // 4. Real setPurgeableState: on standalone owned Buffer (> 64 KiB so not slab-allocated).
    id<MTLBuffer> buf = [dev newBufferWithLength:256 * 1024 options:MTLResourceStorageModeShared];
    assert(buf != nil && buf.gpuAddress != 0ULL);
    assert([buf setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateNonVolatile);
    assert([buf setPurgeableState:MTLPurgeableStateEmpty] == MTLPurgeableStateNonVolatile);
    assert(buf.gpuAddress == 0ULL && buf.allocatedSize == 0);
    assert([buf setPurgeableState:MTLPurgeableStateNonVolatile] == MTLPurgeableStateEmpty);
    assert(buf.gpuAddress != 0ULL && buf.allocatedSize >= 256 * 1024);
    // Volatile -> forced memory pressure purge -> NonVolatile returns Empty and recreates BO.
    assert([buf setPurgeableState:MTLPurgeableStateVolatile] == MTLPurgeableStateNonVolatile);
    nm_v2_host_test_force_purge_volatile(dev);
    assert([buf setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateEmpty);
    assert(buf.gpuAddress == 0ULL);
    assert([buf setPurgeableState:MTLPurgeableStateNonVolatile] == MTLPurgeableStateEmpty);
    assert(buf.gpuAddress != 0ULL);

    // 5. Real setPurgeableState: on standalone owned Texture (>64 KiB so not slab-allocated) + child-view protection.
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:256 height:256 mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    assert(tex != nil && tex.allocatedSize > 0);
    assert([tex setPurgeableState:MTLPurgeableStateVolatile] == MTLPurgeableStateNonVolatile);
    nm_v2_host_test_force_purge_volatile(dev);
    assert([tex setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateEmpty);
    assert(tex.allocatedSize == 0);
    assert([tex setPurgeableState:MTLPurgeableStateNonVolatile] == MTLPurgeableStateEmpty);
    assert(tex.allocatedSize > 0);
    id<MTLTexture> childView = [tex newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm];
    assert(childView != nil);
    assert([tex setPurgeableState:MTLPurgeableStateEmpty] == MTLPurgeableStateNonVolatile);
    assert(tex.allocatedSize > 0); // Parent with child view must NOT discard backing!

    // 6. Real setPurgeableState: on empty vs non-empty Heap.
    MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
    hd.size = 512 * 1024;
    hd.storageMode = MTLStorageModePrivate;
    id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];
    assert(heap != nil);
    assert([heap setPurgeableState:MTLPurgeableStateEmpty] == MTLPurgeableStateNonVolatile);
    assert([heap setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateEmpty);
    assert([heap newBufferWithLength:4096 options:MTLResourceStorageModePrivate] == nil); // Empty heap refuses alloc
    assert([heap setPurgeableState:MTLPurgeableStateNonVolatile] == MTLPurgeableStateEmpty);
    id<MTLBuffer> hbuf = [heap newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
    assert(hbuf != nil);
    assert([heap setPurgeableState:MTLPurgeableStateEmpty] == MTLPurgeableStateNonVolatile);
    assert([heap setPurgeableState:MTLPurgeableStateKeepCurrent] != MTLPurgeableStateEmpty); // Live suballoc protects heap

    // 7. OpenGL queue SPI + D32S8 plane MTLBlitOptions + TILED_6_3 replaceRegion.
    id<MTLCommandQueue> q = [dev newCommandQueue];
    assert(q != nil);
    ((void (*)(id, SEL, BOOL))objc_msgSend)(q, sel_registerName("setIsOpenGLQueue:"), YES);
    assert(((BOOL (*)(id, SEL))objc_msgSend)(q, sel_registerName("isOpenGLQueue")));
    ((void (*)(id, SEL, BOOL))objc_msgSend)(q, sel_registerName("setOpenGLModeEnabled:"), YES);
    assert(((BOOL (*)(id, SEL))objc_msgSend)(q, sel_registerName("openGLModeEnabled")));

    MTLTextureDescriptor *dsDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8
                                                                                      width:64 height:64 mipmapped:NO];
    dsDesc.storageMode = MTLStorageModePrivate;
    dsDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> dsA = [dev newTextureWithDescriptor:dsDesc];
    id<MTLTexture> dsB = [dev newTextureWithDescriptor:dsDesc];
    assert(dsA != nil && dsB != nil);
    id<MTLBuffer> dBuf = [dev newBufferWithLength:64 * 64 * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> sBuf = [dev newBufferWithLength:64 * 64 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:dBuf sourceOffset:0 sourceBytesPerRow:256 sourceBytesPerImage:16384
              sourceSize:MTLSizeMake(64, 64, 1) toTexture:dsA destinationSlice:0 destinationLevel:0
       destinationOrigin:MTLOriginMake(0, 0, 0) options:MTLBlitOptionDepthFromDepthStencil];
    [blit copyFromBuffer:sBuf sourceOffset:0 sourceBytesPerRow:64 sourceBytesPerImage:4096
              sourceSize:MTLSizeMake(64, 64, 1) toTexture:dsA destinationSlice:0 destinationLevel:0
       destinationOrigin:MTLOriginMake(0, 0, 0) options:MTLBlitOptionStencilFromDepthStencil];
    [blit copyFromTexture:dsA sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(64, 64, 1) toTexture:dsB destinationSlice:0 destinationLevel:0
        destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit copyFromTexture:dsB sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(64, 64, 1) toBuffer:dBuf destinationOffset:0
       destinationBytesPerRow:256 destinationBytesPerImage:16384 options:MTLBlitOptionDepthFromDepthStencil];
    [blit copyFromTexture:dsB sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(64, 64, 1) toBuffer:sBuf destinationOffset:0
       destinationBytesPerRow:64 destinationBytesPerImage:4096 options:MTLBlitOptionStencilFromDepthStencil];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);

    // Verify D32S8 sentinel upload/copy/readback emits valid PM4 words cleanly.
    {
        float *dp = (float *)dBuf.contents;
        uint8_t *sp = (uint8_t *)sBuf.contents;
        for (size_t i = 0; i < 64 * 64; ++i) { dp[i] = 0.375f; sp[i] = 0xA5u; }
        id<MTLBuffer> dOut = [dev newBufferWithLength:64 * 64 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> sOut = [dev newBufferWithLength:64 * 64 options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb2 = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl2 = [cb2 blitCommandEncoder];
        [bl2 copyFromBuffer:dBuf sourceOffset:0 sourceBytesPerRow:256 sourceBytesPerImage:16384
                 sourceSize:MTLSizeMake(64, 64, 1) toTexture:dsA destinationSlice:0 destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0) options:MTLBlitOptionDepthFromDepthStencil];
        [bl2 copyFromBuffer:sBuf sourceOffset:0 sourceBytesPerRow:64 sourceBytesPerImage:4096
                 sourceSize:MTLSizeMake(64, 64, 1) toTexture:dsA destinationSlice:0 destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0) options:MTLBlitOptionStencilFromDepthStencil];
        [bl2 copyFromTexture:dsA sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                  sourceSize:MTLSizeMake(64, 64, 1) toTexture:dsB destinationSlice:0 destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0)];
        [bl2 copyFromTexture:dsB sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                  sourceSize:MTLSizeMake(64, 64, 1) toBuffer:dOut destinationOffset:0
          destinationBytesPerRow:256 destinationBytesPerImage:16384 options:MTLBlitOptionDepthFromDepthStencil];
        [bl2 copyFromTexture:dsB sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                  sourceSize:MTLSizeMake(64, 64, 1) toBuffer:sOut destinationOffset:0
          destinationBytesPerRow:64 destinationBytesPerImage:4096 options:MTLBlitOptionStencilFromDepthStencil];
        [bl2 endEncoding];
        [cb2 commit];
        [cb2 waitUntilCompleted];
        assert(cb2.status == MTLCommandBufferStatusCompleted && cb2.error == nil);
        std::vector<uint32_t> pm4(4096, 0u);
        uint32_t wordCount = 0u;
        assert(nm_v2_host_test_emit_last_batch_pm4(dev, pm4.data(), (uint32_t)pm4.size(), &wordCount));
        assert(wordCount > 16u);
    }

    MTLTextureDescriptor *dSharedDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                           width:32 height:32 mipmapped:NO];
    dSharedDesc.storageMode = MTLStorageModeShared;
    dSharedDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> dShared = [dev newTextureWithDescriptor:dSharedDesc];
    assert(dShared != nil);
    std::vector<float> depthPixels(32 * 32, 0.5f);
    [dShared replaceRegion:MTLRegionMake2D(0, 0, 32, 32) mipmapLevel:0 withBytes:depthPixels.data() bytesPerRow:32 * 4];
    // Tiled replaceRegion OOB and undersized bytesPerRow must reject cleanly without crashing.
    [dShared replaceRegion:MTLRegionMake2D(20, 0, 16, 16) mipmapLevel:0 withBytes:depthPixels.data() bytesPerRow:16 * 4];
    [dShared replaceRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0 withBytes:depthPixels.data() bytesPerRow:4];

    // 8. r4-fix1 MUST-FIX #5: UBWC 4.0 Private texture (>64 KiB so standalone UBWC4) purge/restore preserves NM_LAYOUT_UBWC_4 (2) & 0x1F flags.
    {
        MTLTextureDescriptor *uDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:256 height:256 mipmapped:NO];
        uDesc.storageMode = MTLStorageModePrivate;
        uDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> uTex = [dev newTextureWithDescriptor:uDesc];
        assert(uTex != nil && uTex.allocatedSize > 0);
        assert(nm_v2_host_test_texture_layout(uTex) == NM_LAYOUT_UBWC_4);
        assert([uTex setPurgeableState:MTLPurgeableStateEmpty] == MTLPurgeableStateNonVolatile);
        assert([uTex setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateEmpty);
        SEL gaSel = sel_registerName("gpuAddress");
        assert(uTex.allocatedSize == 0 && ((uint64_t (*)(id, SEL))objc_msgSend)(uTex, gaSel) == 0ULL);
        assert([uTex setPurgeableState:MTLPurgeableStateNonVolatile] == MTLPurgeableStateEmpty);
        assert([uTex setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateNonVolatile);
        assert(uTex.allocatedSize > 0 && ((uint64_t (*)(id, SEL))objc_msgSend)(uTex, gaSel) != 0ULL);
        assert(nm_v2_host_test_texture_layout(uTex) == NM_LAYOUT_UBWC_4);
    }

    // 9. r4-fix1 MUST-FIX #6: Buffer child-texture pin blocks purge until child texture deallocates, then re-tracks Volatile.
    {
        id<MTLBuffer> pBuf = [dev newBufferWithLength:256 * 1024 options:MTLResourceStorageModeShared];
        assert(pBuf != nil && pBuf.allocatedSize >= 256 * 1024);
        @autoreleasepool {
            MTLTextureDescriptor *btd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                           width:32 height:32 mipmapped:NO];
            btd.storageMode = MTLStorageModeShared;
            id<MTLTexture> bTex = [pBuf newTextureWithDescriptor:btd offset:0 bytesPerRow:256];
            assert(bTex != nil);
            assert([pBuf setPurgeableState:MTLPurgeableStateVolatile] == MTLPurgeableStateNonVolatile);
            nm_v2_host_test_force_purge_volatile(dev);
            assert(pBuf.allocatedSize > 0 && pBuf.gpuAddress != 0ULL); // Pinned by child texture!
            bTex = nil;
        }
        // After child texture deallocates, Volatile parent buffer re-tracked and is now purgeable.
        nm_v2_host_test_force_purge_volatile(dev);
        assert([pBuf setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateEmpty);
        assert(pBuf.allocatedSize == 0 && pBuf.contents == nullptr);
    }

    // 10. r4-fix1 SHOULD-FIX: Heap marked Volatile while non-empty re-tracks and purges once last suballoc frees.
    {
        MTLHeapDescriptor *hd2 = [[MTLHeapDescriptor alloc] init];
        hd2.size = 512 * 1024;
        hd2.storageMode = MTLStorageModePrivate;
        id<MTLHeap> heap2 = [dev newHeapWithDescriptor:hd2];
        assert(heap2 != nil);
        @autoreleasepool {
            id<MTLBuffer> hb = [heap2 newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
            assert(hb != nil);
            assert([heap2 setPurgeableState:MTLPurgeableStateVolatile] == MTLPurgeableStateNonVolatile);
            nm_v2_host_test_force_purge_volatile(dev);
            assert([heap2 setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateVolatile);
            hb = nil;
        }
        nm_v2_host_test_force_purge_volatile(dev);
        assert([heap2 setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateEmpty);
    }

    // 11. r4-fix1 MUST-FIX #7: FAT32 (0xCAFEBABE) and MTLB stay on metallib_bytes; only LLVM bitcode goes to bitcode_bytes.
    {
        const uint8_t bcRaw[4]  = {'B', 'C', 0xC0u, 0xDEu};
        const uint8_t bcWrap[4] = {0xDEu, 0xC0u, 0x17u, 0x0Bu};
        const uint8_t mtlb[4]   = {'M', 'T', 'L', 'B'};
        const uint8_t fat32[4]  = {0xCAu, 0xFEu, 0xBAu, 0xBEu};
        assert(nm_v2_host_test_is_raw_llvm_bitcode(bcRaw, 4));
        assert(nm_v2_host_test_is_raw_llvm_bitcode(bcWrap, 4));
        assert(!nm_v2_host_test_is_raw_llvm_bitcode(mtlb, 4));
        assert(!nm_v2_host_test_is_raw_llvm_bitcode(fat32, 4));
    }

    // 12. r4-fix1 MUST-FIX #8: newFunctionWithPluginData: clones all ivars for nil, returns nil for unsupported non-nil.
    {
        id<MTLFunction> synth = make_synthetic_ir3_function(dev, @"r4_plugin_fn", MTLFunctionTypeFragment);
        synth.label = @"plugin_lbl";
        SEL pSel = sel_registerName("newFunctionWithPluginData:bitcodeType:");
        id<MTLFunction> cloned = ((id<MTLFunction> (*)(id, SEL, id, uint8_t))objc_msgSend)(synth, pSel, nil, 0u);
        assert(cloned != nil && cloned != synth);
        assert([cloned.name isEqualToString:@"r4_plugin_fn"]);
        assert([cloned.label isEqualToString:@"plugin_lbl"]);
        assert(cloned.functionType == MTLFunctionTypeFragment);
        NSData *fakePlugin = [NSData dataWithBytes:"plug" length:4];
        id<MTLFunction> rejected = ((id<MTLFunction> (*)(id, SEL, id, uint8_t))objc_msgSend)(synth, pSel, fakePlugin, 1u);
        assert(rejected == nil);
    }

    // 13. r4-fix1 MUST-FIX #10: In-process req-13 options gate & kern.osversion cache path.
    {
        MTLCompileOptions *okOpt = [[MTLCompileOptions alloc] init];
        assert(nm_v2_host_test_msl_options_supported_inprocess(nil));
        assert(nm_v2_host_test_msl_options_supported_inprocess(okOpt));
        MTLCompileOptions *dynOpt = [[MTLCompileOptions alloc] init];
        dynOpt.libraryType = MTLLibraryTypeDynamic;
        assert(!nm_v2_host_test_msl_options_supported_inprocess(dynOpt));
        MTLCompileOptions *instOpt = [[MTLCompileOptions alloc] init];
        instOpt.installName = @"@rpath/test.metallib";
        assert(!nm_v2_host_test_msl_options_supported_inprocess(instOpt));
        NSData *src = [@"kernel void k(){}" dataUsingEncoding:NSUTF8StringEncoding];
        NSString *p1 = nm_v2_host_test_msl_cache_path(@"-std=macos-metal2.4", src);
        NSString *p2 = nm_v2_host_test_msl_cache_path(@"-std=macos-metal2.4", src);
        assert(p1.length > 0 && [p1 hasSuffix:@".mtlb"] && [p1 isEqualToString:p2]);
    }

    printf("PASS: test_r4_purgeable_memory_chrome_and_gl_apis\n");
}

static void test_r5_unload_shader_caches_and_iosurface_lru(id<MTLDevice> dev) {
    // 1. -[unloadShaderCaches] must be implemented and safe to invoke repeatedly.
    SEL unloadSel = NSSelectorFromString(@"unloadShaderCaches");
    assert([dev respondsToSelector:unloadSel]);
    ((void (*)(id, SEL))objc_msgSend)(dev, unloadSel);
    ((void (*)(id, SEL))objc_msgSend)(dev, unloadSel);

    // 2. RW + RO IOSurface idle LRU reuse (incl. NM_COHERENCY_HOST_IMPORT_EXPLICIT_MAINT):
    //    Prove actual _diagIoSurfaceIdleHits increments, identical root token reuse,
    //    external CPU write seed sync, RO-hits-RW, and dead-surface non-retention!
    NSDictionary *props = @{
        (id)kIOSurfaceWidth: @(64),
        (id)kIOSurfaceHeight: @(64),
        (id)kIOSurfaceBytesPerElement: @(4),
        (id)kIOSurfaceBytesPerRow: @(256),
        (id)kIOSurfacePixelFormat: @((uint32_t)'BGRA'),
        (id)kIOSurfaceIsGlobal: @YES,
    };
    IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    assert(surf != nullptr);
    assert(IOSurfaceGetID(surf) != 0u);
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:64
                                                                                 height:64
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;

    uint64_t hits0 = 0, misses0 = 0, idle0 = 0;
    nm_v2_host_test_iosurface_idle_stats(dev, &hits0, &misses0, &idle0);
    uint64_t tok1 = 0, tok2 = 0, tok3 = 0, tok4 = 0;
    uint32_t seed1 = 0, seed3 = 0;
    @autoreleasepool {
        id<MTLTexture> t1 = [dev newTextureWithDescriptor:td iosurface:surf plane:0];
        assert(t1 != nil);
        assert(t1.iosurface == surf);
        tok1 = nm_v2_host_test_texture_iosurface_root_token(t1, &seed1);
        assert(tok1 != 0ULL);
    }
    uint64_t hits1 = 0, misses1 = 0, idle1 = 0;
    nm_v2_host_test_iosurface_idle_stats(dev, &hits1, &misses1, &idle1);
    assert(misses1 == misses0 + 1);
    assert(idle1 == idle0 + 1); // RW root MUST enter idle LRU!

    // 2a. Re-acquire RW texture -> MUST hit idle LRU with identical root token & zero new miss!
    @autoreleasepool {
        id<MTLTexture> t2 = [dev newTextureWithDescriptor:td iosurface:surf plane:0];
        assert(t2 != nil);
        assert(t2.iosurface == surf);
        tok2 = nm_v2_host_test_texture_iosurface_root_token(t2, nullptr);
        assert(tok2 == tok1);
    }
    uint64_t hits2 = 0, misses2 = 0, idle2 = 0;
    nm_v2_host_test_iosurface_idle_stats(dev, &hits2, &misses2, &idle2);
    assert(hits2 == hits1 + 1);
    assert(misses2 == misses1);
    assert(idle2 == idle1);

    // 2b. External CPU write bumps IOSurfaceGetSeed -> re-acquire MUST still hit idle LRU
    //     AND refresh _lastSyncedSeed via nm_v2_resource_mark_cpu_written!
    assert(IOSurfaceLock(surf, 0, nullptr) == kIOReturnSuccess);
    memset(IOSurfaceGetBaseAddress(surf), 0x5A, 256);
    assert(IOSurfaceUnlock(surf, 0, nullptr) == kIOReturnSuccess);
    const uint32_t bumpedSeed = IOSurfaceGetSeed(surf);
    assert(bumpedSeed != seed1);
    @autoreleasepool {
        id<MTLTexture> t3 = [dev newTextureWithDescriptor:td iosurface:surf plane:0];
        assert(t3 != nil);
        tok3 = nm_v2_host_test_texture_iosurface_root_token(t3, &seed3);
        assert(tok3 == tok1);
        assert(seed3 == bumpedSeed);
    }
    uint64_t hits3 = 0, misses3 = 0, idle3 = 0;
    nm_v2_host_test_iosurface_idle_stats(dev, &hits3, &misses3, &idle3);
    assert(hits3 == hits2 + 1);
    assert(misses3 == misses2);

    // 2c. RO texture hits cached RW surface cleanly (same root token, +1 idle hit, 0 miss).
    MTLTextureDescriptor *roTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                    width:64
                                                                                   height:64
                                                                                mipmapped:NO];
    roTd.usage = MTLTextureUsageShaderRead;
    @autoreleasepool {
        id<MTLTexture> tRo = [dev newTextureWithDescriptor:roTd iosurface:surf plane:0];
        assert(tRo != nil);
        tok4 = nm_v2_host_test_texture_iosurface_root_token(tRo, nullptr);
        assert(tok4 == tok1);
    }
    uint64_t hits4 = 0, misses4 = 0, idle4 = 0;
    nm_v2_host_test_iosurface_idle_stats(dev, &hits4, &misses4, &idle4);
    assert(hits4 == hits3 + 1);
    assert(misses4 == misses3);

    // 2d. Caller releases IOSurface before texture dies -> dealloc MUST NOT retain dead surface in LRU!
    @autoreleasepool {
        IOSurfaceRef surf2 = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        assert(surf2 != nullptr);
        id<MTLTexture> tDead = [dev newTextureWithDescriptor:td iosurface:surf2 plane:0];
        assert(tDead != nil);
        CFRelease(surf2);
        tDead = nil;
    }
    uint64_t hits5 = 0, misses5 = 0, idle5 = 0;
    nm_v2_host_test_iosurface_idle_stats(dev, &hits5, &misses5, &idle5);
    assert(idle5 == idle4);

    // 2e. R8: Cross-process client-owned IOSurface (useCount > 0 while local CFGetRetainCount == 1)
    //     MUST enter idle LRU on texture dealloc and serve next-frame lookup (even sRGB view!) as an idle hit!
    IOSurfaceID xprocId = 0u;
    uint64_t xprocTok1 = 0ULL, xprocTok2 = 0ULL;
    {
        IOSurfaceRef xproc = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        assert(xproc != nullptr);
        xprocId = IOSurfaceGetID(xproc);
        assert(xprocId != 0u);
        IOSurfaceIncrementUseCount(xproc);
        MTLTextureDescriptor *roTd2 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:64 height:64 mipmapped:NO];
        roTd2.usage = MTLTextureUsageShaderRead;
        @autoreleasepool {
            id<MTLTexture> tX1 = [dev newTextureWithDescriptor:roTd2 iosurface:xproc plane:0];
            assert(tX1 != nil);
            // R9: With O(pages) kernel preflight, RO IOSurface imports as coherent RO (gpuAccessMask == 1u) by default.
            assert(nm_v2_host_test_texture_iosurface_root_access_mask(tX1) == 1u);
            xprocTok1 = nm_v2_host_test_texture_iosurface_root_token(tX1, nullptr);
            CFRelease(xproc); // local CFGetRetainCount is now 1 (root only) while useCount == 1!
            xproc = nullptr;
        }
    }
    uint64_t hits6 = 0, misses6 = 0, idle6 = 0;
    nm_v2_host_test_iosurface_idle_stats(dev, &hits6, &misses6, &idle6);
    assert(idle6 == idle5 + 1);
    {
        IOSurfaceRef localRef2 = IOSurfaceLookup(xprocId);
        assert(localRef2 != nullptr);
        MTLTextureDescriptor *roTdSrgb = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB
                                                                                            width:64 height:64 mipmapped:NO];
        roTdSrgb.usage = MTLTextureUsageShaderRead;
        @autoreleasepool {
            id<MTLTexture> tX2 = [dev newTextureWithDescriptor:roTdSrgb iosurface:localRef2 plane:0];
            assert(tX2 != nil);
            xprocTok2 = nm_v2_host_test_texture_iosurface_root_token(tX2, nullptr);
        }
        IOSurfaceDecrementUseCount(localRef2);
        CFRelease(localRef2);
    }
    uint64_t hits7 = 0, misses7 = 0, idle7 = 0;
    nm_v2_host_test_iosurface_idle_stats(dev, &hits7, &misses7, &idle7);
    assert(xprocTok2 == xprocTok1 && hits7 == hits6 + 1 && misses7 == misses6);
    CFRelease(surf);

    // 2c. R9 default path (ALLOW_RO unset): same IOSurface RO -> idle LRU -> RW (evicts idle RO,
    //     imports RW token) -> concurrent RO while RW is active (reuses active RW token).
    {
        unsetenv("NATIVE_METAL_IOSURFACE_ALLOW_RO");
        IOSurfaceRef transSurf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        assert(transSurf != nullptr);
        IOSurfaceIncrementUseCount(transSurf);
        MTLTextureDescriptor *tRoTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:64 height:64 mipmapped:NO];
        tRoTd.usage = MTLTextureUsageShaderRead;
        MTLTextureDescriptor *tRwTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:64 height:64 mipmapped:NO];
        tRwTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        uint64_t roTok = 0ULL;
        @autoreleasepool {
            id<MTLTexture> tRo = [dev newTextureWithDescriptor:tRoTd iosurface:transSurf plane:0];
            assert(tRo != nil);
            assert(nm_v2_host_test_texture_iosurface_root_access_mask(tRo) == 1u);
            roTok = nm_v2_host_test_texture_iosurface_root_token(tRo, nullptr);
            assert(roTok != 0ULL);
        }
        // Released RO root now sits in idle LRU; acquiring RW on the same surface MUST synchronously
        // evict the idle RO root and import a new RW root (gpuAccessMask == 3u).
        @autoreleasepool {
            id<MTLTexture> tRw = [dev newTextureWithDescriptor:tRwTd iosurface:transSurf plane:0];
            assert(tRw != nil);
            assert(nm_v2_host_test_texture_iosurface_root_access_mask(tRw) == 3u);
            const uint64_t rwTok = nm_v2_host_test_texture_iosurface_root_token(tRw, nullptr);
            assert(rwTok != 0ULL && rwTok != roTok);
            // Concurrent RO on the same surface while RW is active MUST reuse the active RW root.
            id<MTLTexture> tRoWhileRw = [dev newTextureWithDescriptor:tRoTd iosurface:transSurf plane:0];
            assert(tRoWhileRw != nil);
            assert(nm_v2_host_test_texture_iosurface_root_access_mask(tRoWhileRw) == 3u);
            assert(nm_v2_host_test_texture_iosurface_root_token(tRoWhileRw, nullptr) == rwTok);
        }
        IOSurfaceDecrementUseCount(transSurf);
        CFRelease(transSurf);
    }

    // 2d. R9 kill-switch: NATIVE_METAL_IOSURFACE_ALLOW_RO=0 forces uniform RW (gpuAccessMask == 3u).
    {
        setenv("NATIVE_METAL_IOSURFACE_ALLOW_RO", "0", 1);
        IOSurfaceRef ksSurf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        assert(ksSurf != nullptr);
        MTLTextureDescriptor *ksTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                        width:64 height:64 mipmapped:NO];
        ksTd.usage = MTLTextureUsageShaderRead;
        @autoreleasepool {
            id<MTLTexture> ksTex = [dev newTextureWithDescriptor:ksTd iosurface:ksSurf plane:0];
            assert(ksTex != nil);
            assert(nm_v2_host_test_texture_iosurface_root_access_mask(ksTex) == 3u);
        }
        CFRelease(ksSurf);
        unsetenv("NATIVE_METAL_IOSURFACE_ALLOW_RO");
    }

    // 3. Owned tex pool (R9: 32 MiB single / 32 MiB total cap with 1.0s idle TTL):
    //    6 MiB RT AND 20 MiB Chrome-sized RT both pool without evicting each other, while a
    //    40 MiB (>32 MiB single-RT cap) RT MUST NOT enter or evict existing pooled RTs!
    MTLTextureDescriptor *medTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                     width:1536
                                                                                    height:1024
                                                                                 mipmapped:NO];
    medTd.storageMode = MTLStorageModePrivate;
    medTd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    @autoreleasepool {
        id<MTLTexture> m1 = [dev newTextureWithDescriptor:medTd];
        assert(m1 != nil);
        m1 = nil;
    }
    const uint64_t poolCountAfterMed = nm_v2_host_test_owned_tex_pool_count(dev);
    assert(poolCountAfterMed >= 1);

    MTLTextureDescriptor *chromeRtTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                          width:2560
                                                                                         height:2048
                                                                                      mipmapped:NO];
    chromeRtTd.storageMode = MTLStorageModePrivate;
    chromeRtTd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    @autoreleasepool {
        id<MTLTexture> c1 = [dev newTextureWithDescriptor:chromeRtTd];
        assert(c1 != nil);
        c1 = nil;
    }
    const uint64_t poolCountAfterChromeRt = nm_v2_host_test_owned_tex_pool_count(dev);
    assert(poolCountAfterChromeRt == poolCountAfterMed + 1);

    MTLTextureDescriptor *hugeTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:3200
                                                                                     height:3200
                                                                                  mipmapped:NO];
    hugeTd.storageMode = MTLStorageModePrivate;
    hugeTd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    @autoreleasepool {
        id<MTLTexture> h1 = [dev newTextureWithDescriptor:hugeTd];
        assert(h1 != nil);
        h1 = nil;
    }
    assert(nm_v2_host_test_owned_tex_pool_count(dev) == poolCountAfterChromeRt);

    ((void (*)(id, SEL))objc_msgSend)(dev, unloadSel);
    assert(nm_v2_host_test_owned_tex_pool_count(dev) == 0);
    printf("PASS: test_r5_unload_shader_caches_and_iosurface_lru\n");
}

static void test_r7_single_sample_and_staging_pool(id<MTLDevice> dev) {
    const char *origEnv = getenv("NATIVE_METAL_SINGLE_SAMPLE");
    std::string savedEnv = origEnv ? std::string(origEnv) : std::string();
    const bool hadOrigEnv = (origEnv != nullptr);
    auto restoreEnv = [&]() {
        if (hadOrigEnv) setenv("NATIVE_METAL_SINGLE_SAMPLE", savedEnv.c_str(), 1);
        else unsetenv("NATIVE_METAL_SINGLE_SAMPLE");
    };

    id<MTLCommandQueue> q = [dev newCommandQueue];
    assert(q != nil);

    // --- Part A: NATIVE_METAL_SINGLE_SAMPLE=1 (default) ---
    unsetenv("NATIVE_METAL_SINGLE_SAMPLE");
    assert([dev supportsTextureSampleCount:1]);
    assert([dev supportsTextureSampleCount:2]);
    assert([dev supportsTextureSampleCount:4]);
    assert(![dev supportsTextureSampleCount:8]);

    MTLTextureDescriptor *msDesc = [[MTLTextureDescriptor alloc] init];
    msDesc.textureType = MTLTextureType2DMultisample;
    msDesc.pixelFormat = MTLPixelFormatBGRA8Unorm;
    msDesc.width = 256;
    msDesc.height = 256;
    msDesc.sampleCount = 4;
    msDesc.storageMode = MTLStorageModePrivate;
    msDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;

    MTLTextureDescriptor *resDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                       width:256
                                                                                      height:256
                                                                                   mipmapped:NO];
    resDesc.storageMode = MTLStorageModePrivate;
    resDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;

    id<MTLTexture> msTex = [dev newTextureWithDescriptor:msDesc];
    id<MTLTexture> resTex = [dev newTextureWithDescriptor:resDesc];
    assert(msTex != nil && resTex != nil);
    // Guardrail 1: Honest API metadata while backing is 1x UBWC_4!
    assert(msTex.sampleCount == 4);
    assert(msTex.textureType == MTLTextureType2DMultisample);
    assert(nm_v2_host_test_texture_hw_sample_count(msTex) == 1u);
    assert(nm_v2_host_test_texture_layout(msTex) == NM_LAYOUT_UBWC_4);
    assert(msTex.allocatedSize == resTex.allocatedSize);
    // Guardrail 3: Packed A740 descriptor encodes MSAA_ONE & A6XX_TEX_2D identically to resTex (aside from VA).
    uint32_t msDw[16]{}, resDw[16]{};
    assert(nm_v2_host_test_texture_pack_a740_desc(msTex, msDw));
    assert(nm_v2_host_test_texture_pack_a740_desc(resTex, resDw));
    assert(msDw[0] == resDw[0] && msDw[1] == resDw[1] && msDw[2] == resDw[2]);

    // Guardrail 2a: Direct-render Clear + MultisampleResolve (no deferred blit needed, 0 msaa_gmem).
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = msTex;
        rp.colorAttachments[0].resolveTexture = resTex;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.2, 0.4, 0.6, 1.0);
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        assert(enc != nil);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.error == nil);
    }

    // Guardrail 2b: Small-slab (<= 64 KiB) 4x MSAA Stencil8 + >64 KiB 4x MSAA BGRA8 color (Steam chrome bars).
    // Small linear textures hitting the <= 64 KiB small-slab path MUST propagate lowered _hwSampleCount = 1u
    // so render pass sampleCount validation matches the >64 KiB color attachment.
    {
        MTLTextureDescriptor *barColorDesc = [[MTLTextureDescriptor alloc] init];
        barColorDesc.textureType = MTLTextureType2DMultisample;
        barColorDesc.pixelFormat = MTLPixelFormatBGRA8Unorm;
        barColorDesc.width = 1280;
        barColorDesc.height = 48;
        barColorDesc.sampleCount = 4;
        barColorDesc.storageMode = MTLStorageModePrivate;
        barColorDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;

        MTLTextureDescriptor *barStencilDesc = [[MTLTextureDescriptor alloc] init];
        barStencilDesc.textureType = MTLTextureType2DMultisample;
        barStencilDesc.pixelFormat = MTLPixelFormatStencil8;
        barStencilDesc.width = 1280;
        barStencilDesc.height = 48; // 1280 * 48 * 1 B = 61,440 B <= 64 KiB small-slab fast path!
        barStencilDesc.sampleCount = 4;
        barStencilDesc.storageMode = MTLStorageModePrivate;
        barStencilDesc.usage = MTLTextureUsageRenderTarget;

        id<MTLTexture> barColor = [dev newTextureWithDescriptor:barColorDesc];
        id<MTLTexture> barStencil = [dev newTextureWithDescriptor:barStencilDesc];
        assert(barColor != nil && barStencil != nil);
        assert(barColor.sampleCount == 4 && barStencil.sampleCount == 4);
        assert(nm_v2_host_test_texture_hw_sample_count(barColor) == 1u);
        assert(nm_v2_host_test_texture_hw_sample_count(barStencil) == 1u);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = barColor;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.stencilAttachment.texture = barStencil;
        rp.stencilAttachment.loadAction = MTLLoadActionClear;
        rp.stencilAttachment.storeAction = MTLStoreActionDontCare;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        assert(enc != nil);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.error == nil);
    }

    // Guardrail 2b: Load + MultisampleResolve, StoreAndMultisampleResolve, Unknown -> setColorStoreAction(Resolve/DontCare).
    for (int mode = 0; mode < 4; ++mode) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = msTex;
        rp.colorAttachments[0].resolveTexture = resTex;
        rp.colorAttachments[0].loadAction = (mode == 0) ? MTLLoadActionLoad : MTLLoadActionClear;
        rp.colorAttachments[0].storeAction =
            (mode == 0) ? MTLStoreActionMultisampleResolve :
            (mode == 1) ? MTLStoreActionStoreAndMultisampleResolve : MTLStoreActionUnknown;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        assert(enc != nil);
        if (mode == 2) [enc setColorStoreAction:MTLStoreActionMultisampleResolve atIndex:0];
        if (mode == 3) [enc setColorStoreAction:MTLStoreActionDontCare atIndex:0];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.error == nil);
    }

    // Guardrail 2c: Depth + combined Depth32Float_Stencil8 MSAA resolve under single-sample=1.
    MTLTextureDescriptor *dsMsDesc = [[MTLTextureDescriptor alloc] init];
    dsMsDesc.textureType = MTLTextureType2DMultisample;
    dsMsDesc.pixelFormat = MTLPixelFormatDepth32Float_Stencil8;
    dsMsDesc.width = 128;
    dsMsDesc.height = 128;
    dsMsDesc.sampleCount = 4;
    dsMsDesc.storageMode = MTLStorageModePrivate;
    dsMsDesc.usage = MTLTextureUsageRenderTarget;
    MTLTextureDescriptor *ds1xDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8
                                                                                        width:128
                                                                                       height:128
                                                                                    mipmapped:NO];
    ds1xDesc.storageMode = MTLStorageModePrivate;
    ds1xDesc.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> dsMs = [dev newTextureWithDescriptor:dsMsDesc];
    id<MTLTexture> ds1x = [dev newTextureWithDescriptor:ds1xDesc];
    assert(dsMs != nil && ds1x != nil);
    assert(dsMs.sampleCount == 4 && nm_v2_host_test_texture_hw_sample_count(dsMs) == 1u);
    for (int dmode = 0; dmode < 2; ++dmode) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.depthAttachment.texture = dsMs;
        rp.depthAttachment.resolveTexture = ds1x;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = (dmode == 0) ? MTLStoreActionMultisampleResolve : MTLStoreActionStoreAndMultisampleResolve;
        rp.stencilAttachment.texture = dsMs;
        rp.stencilAttachment.resolveTexture = ds1x;
        rp.stencilAttachment.loadAction = MTLLoadActionClear;
        rp.stencilAttachment.storeAction = (dmode == 0) ? MTLStoreActionMultisampleResolve : MTLStoreActionStoreAndMultisampleResolve;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        assert(enc != nil);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.error == nil);
    }

    // Guardrail 2d (MUST-FIX #1 & #3a/b): Non-zero resolveSlice on 2-slice D32S8 array (ARC strong holder
    // keeps sub-view alive through endEncoding!) AND single-aspect D32S8 resolve (depth-only / stencil-only
    // copies ONLY the requested tiled plane) AND resolveDepthPlane > 0 honest rejection.
    {
        MTLTextureDescriptor *dsArrDesc = [[MTLTextureDescriptor alloc] init];
        dsArrDesc.textureType = MTLTextureType2DArray;
        dsArrDesc.pixelFormat = MTLPixelFormatDepth32Float_Stencil8;
        dsArrDesc.width = 128;
        dsArrDesc.height = 128;
        dsArrDesc.arrayLength = 2;
        dsArrDesc.storageMode = MTLStorageModePrivate;
        dsArrDesc.usage = MTLTextureUsageRenderTarget;
        id<MTLTexture> dsArr = [dev newTextureWithDescriptor:dsArrDesc];
        assert(dsArr != nil);

        // Depth-only deferred resolve into resolveSlice=1 (ARC must retain subDR until endEncoding!).
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.depthAttachment.texture = dsMs;
            rp.depthAttachment.resolveTexture = dsArr;
            rp.depthAttachment.resolveSlice = 1;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.storeAction = MTLStoreActionStoreAndMultisampleResolve;
            rp.stencilAttachment.texture = dsMs;
            rp.stencilAttachment.loadAction = MTLLoadActionClear;
            rp.stencilAttachment.storeAction = MTLStoreActionDontCare;
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            assert(enc != nil);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.error == nil);
        }
        // Stencil-only deferred resolve into resolveSlice=1 (single-plane S8 copy!).
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.depthAttachment.texture = dsMs;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.storeAction = MTLStoreActionDontCare;
            rp.stencilAttachment.texture = dsMs;
            rp.stencilAttachment.resolveTexture = dsArr;
            rp.stencilAttachment.resolveSlice = 1;
            rp.stencilAttachment.loadAction = MTLLoadActionClear;
            rp.stencilAttachment.storeAction = MTLStoreActionStoreAndMultisampleResolve;
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            assert(enc != nil);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.error == nil);
        }
        // resolveDepthPlane > 0 MUST fail closed instead of silently writing z=0.
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = msTex;
            rp.colorAttachments[0].resolveTexture = resTex;
            rp.colorAttachments[0].resolveDepthPlane = 1;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            assert(enc == nil);
            assert(cb.error != nil);
        }
    }

    // --- Part B: NATIVE_METAL_SINGLE_SAMPLE=0 preserves real 4x MSAA path ---
    setenv("NATIVE_METAL_SINGLE_SAMPLE", "0", 1);
    id<MTLTexture> trueMsTex = [dev newTextureWithDescriptor:msDesc];
    assert(trueMsTex != nil);
    assert(trueMsTex.sampleCount == 4);
    assert(nm_v2_host_test_texture_hw_sample_count(trueMsTex) == 4u);
    assert(nm_v2_host_test_texture_layout(trueMsTex) != NM_LAYOUT_UBWC_4);
    assert(trueMsTex.allocatedSize >= resTex.allocatedSize * 3);
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = trueMsTex;
        rp.colorAttachments[0].resolveTexture = resTex;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        assert(enc != nil);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.error == nil);
    }
    restoreEnv();

    // --- Part C: Fix 2 pooled staging BO reuse + Shared vs Private RT zeroing ---
    MTLTextureDescriptor *ubwcTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:256
                                                                                     height:256
                                                                                  mipmapped:NO];
    ubwcTd.storageMode = MTLStorageModePrivate;
    ubwcTd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> srcUbwc = [dev newTextureWithDescriptor:ubwcTd];
    id<MTLTexture> dstUbwc = [dev newTextureWithDescriptor:ubwcTd];
    assert(srcUbwc != nil && dstUbwc != nil);
    const NSUInteger unalignedBpr = 256 * 4 + 4; // non-64B pitch forces staged buffer->UBWC pack (site 20609)
    id<MTLBuffer> uploadBuf = [dev newBufferWithLength:(unalignedBpr * 256) options:MTLResourceStorageModeShared];
    assert(uploadBuf != nil);

    // Warm-up CB allocates staging BOs (unaligned buffer->UBWC + UBWC sub-rect) and recycles them on drain.
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:uploadBuf sourceOffset:0 sourceBytesPerRow:unalignedBpr sourceBytesPerImage:0
                  sourceSize:MTLSizeMake(256, 256, 1) toTexture:srcUbwc destinationSlice:0 destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit copyFromTexture:srcUbwc sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(16, 16, 0)
                   sourceSize:MTLSizeMake(128, 128, 1) toTexture:dstUbwc destinationSlice:0 destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.error == nil);
    }
    uint64_t hits0 = 0, misses0 = 0, stageA0 = 0, idleBuf0 = 0;
    nm_v2_host_test_owned_pool_stats(dev, &hits0, &misses0, &stageA0, &idleBuf0);
    assert(idleBuf0 >= 2);

    // Second CB with identical staging dimensions MUST reuse both pooled BOs (zero new cold stage allocs!).
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:uploadBuf sourceOffset:0 sourceBytesPerRow:unalignedBpr sourceBytesPerImage:0
                  sourceSize:MTLSizeMake(256, 256, 1) toTexture:srcUbwc destinationSlice:0 destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit copyFromTexture:srcUbwc sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(16, 16, 0)
                   sourceSize:MTLSizeMake(128, 128, 1) toTexture:dstUbwc destinationSlice:0 destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.error == nil);
    }
    uint64_t hits1 = 0, misses1 = 0, stageA1 = 0, idleBuf1 = 0;
    nm_v2_host_test_owned_pool_stats(dev, &hits1, &misses1, &stageA1, &idleBuf1);
    assert(hits1 >= hits0 + 2);
    assert(stageA1 == stageA0);

    // Shared linear texture pool hit MUST still zero previous owner's pixels!
    MTLTextureDescriptor *sharedTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                        width:128
                                                                                       height:128
                                                                                    mipmapped:NO];
    sharedTd.storageMode = MTLStorageModeShared;
    sharedTd.usage = MTLTextureUsageShaderRead;
    std::vector<uint8_t> fillA5(128 * 128 * 4, 0xA5);
    @autoreleasepool {
        id<MTLTexture> s1 = [dev newTextureWithDescriptor:sharedTd];
        assert(s1 != nil);
        [s1 replaceRegion:MTLRegionMake2D(0, 0, 128, 128) mipmapLevel:0 withBytes:fillA5.data() bytesPerRow:(128 * 4)];
        s1 = nil;
    }
    @autoreleasepool {
        id<MTLTexture> s2 = [dev newTextureWithDescriptor:sharedTd];
        assert(s2 != nil);
        std::vector<uint8_t> readBack(128 * 128 * 4, 0xFF);
        [s2 getBytes:readBack.data() bytesPerRow:(128 * 4) fromRegion:MTLRegionMake2D(0, 0, 128, 128) mipmapLevel:0];
        for (uint8_t b : readBack) {
            assert(b == 0);
        }
    }

    printf("PASS: test_r7_single_sample_and_staging_pool\n");
}

static void test_chip_aware_single_sample_and_air_flags(id<MTLDevice> dev) {
    const char *origSS = getenv("NATIVE_METAL_SINGLE_SAMPLE");
    const bool hadOrigSS = (origSS != nullptr);
    const std::string savedSS = origSS ? std::string(origSS) : std::string();
    const char *origT2 = getenv("NATIVE_METAL_TIER2_ARGBUF");
    const bool hadOrigT2 = (origT2 != nullptr);
    const std::string savedT2 = origT2 ? std::string(origT2) : std::string();
    const uint32_t origChipId = nm_v2_host_test_set_chip_id(dev, NM_AIR_CHIP_ADRENO_740);
    auto restoreAll = [&]() {
        (void)nm_v2_host_test_set_chip_id(dev, origChipId);
        if (hadOrigSS) setenv("NATIVE_METAL_SINGLE_SAMPLE", savedSS.c_str(), 1);
        else unsetenv("NATIVE_METAL_SINGLE_SAMPLE");
        if (hadOrigT2) setenv("NATIVE_METAL_TIER2_ARGBUF", savedT2.c_str(), 1);
        else unsetenv("NATIVE_METAL_TIER2_ARGBUF");
    };

    const uint32_t kBaseFlags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
    const uint32_t kA740VsDefault = kBaseFlags | NM_AIR_FLAG_SINGLE_SAMPLE | NM_AIR_FLAG_TIER2_ARGBUF;
    const uint32_t kA740FsDefault = kA740VsDefault | NM_AIR_FLAG_FS_DESC_SET_1;
    const uint32_t kA750VsDefault = kBaseFlags | NM_AIR_FLAG_TIER2_ARGBUF;
    const uint32_t kA750FsDefault = kA750VsDefault | NM_AIR_FLAG_FS_DESC_SET_1;

    MTLTextureDescriptor *msDesc = [[MTLTextureDescriptor alloc] init];
    msDesc.textureType = MTLTextureType2DMultisample;
    msDesc.pixelFormat = MTLPixelFormatBGRA8Unorm;
    msDesc.width = 128;
    msDesc.height = 128;
    msDesc.sampleCount = 4;
    msDesc.storageMode = MTLStorageModePrivate;
    msDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;

    MTLTextureDescriptor *ssDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:128
                                                                                     height:128
                                                                                  mipmapped:NO];
    ssDesc.storageMode = MTLStorageModePrivate;
    ssDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;

    SEL reqBprSel = sel_registerName("requiredLinearTextureBytesPerRowForDescriptor:");
    auto reqBpr = [&](MTLTextureDescriptor *d) -> NSUInteger {
        return ((NSUInteger (*)(id, SEL, MTLTextureDescriptor *))objc_msgSend)(dev, reqBprSel, d);
    };

    MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
    hd.size = 4 * 1024 * 1024;
    hd.storageMode = MTLStorageModePrivate;
    id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];
    assert(heap != nil);

    // 1. Adreno 740 (0x43050a01): default SINGLE_SAMPLE=YES, TIER2_ARGBUF=YES.
    unsetenv("NATIVE_METAL_SINGLE_SAMPLE");
    unsetenv("NATIVE_METAL_TIER2_ARGBUF");
    (void)nm_v2_host_test_set_chip_id(dev, NM_AIR_CHIP_ADRENO_740);
    assert(nm_v2_host_test_air_compile_flags(dev, NO, 1u) == kA740VsDefault);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 1u) == kA740FsDefault);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 2u) == kA740FsDefault);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 4u) == kA740FsDefault);

    // Empty env strings must fall back to chip default (A740 -> single-sample ON, tier2 ON).
    setenv("NATIVE_METAL_SINGLE_SAMPLE", "", 1);
    setenv("NATIVE_METAL_TIER2_ARGBUF", "", 1);
    assert(nm_v2_host_test_air_compile_flags(dev, NO, 1u) == kA740VsDefault);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 4u) == kA740FsDefault);
    unsetenv("NATIVE_METAL_SINGLE_SAMPLE");
    unsetenv("NATIVE_METAL_TIER2_ARGBUF");

    const MTLSizeAndAlign a740SsHeap = [dev heapTextureSizeAndAlignWithDescriptor:ssDesc];
    const MTLSizeAndAlign a740MsHeap = [dev heapTextureSizeAndAlignWithDescriptor:msDesc];
    assert(a740MsHeap.size == a740SsHeap.size);
    assert(reqBpr(msDesc) == reqBpr(ssDesc));
    id<MTLTexture> a740DevMs = [dev newTextureWithDescriptor:msDesc];
    id<MTLTexture> a740HeapMs = [heap newTextureWithDescriptor:msDesc];
    assert(a740DevMs != nil && a740HeapMs != nil);
    assert(nm_v2_host_test_texture_hw_sample_count(a740DevMs) == 1u);
    assert(nm_v2_host_test_texture_hw_sample_count(a740HeapMs) == 1u);

    // Explicit env overrides on A740.
    setenv("NATIVE_METAL_SINGLE_SAMPLE", "0", 1);
    assert(nm_v2_host_test_air_compile_flags(dev, NO, 1u) == kA750VsDefault);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 1u) == kA750FsDefault);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 2u) == (kA750FsDefault | NM_AIR_FLAG_RASTER_SAMPLES_2));
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 4u) == (kA750FsDefault | NM_AIR_FLAG_RASTER_SAMPLES_4));
    id<MTLTexture> a740OverrideMs = [heap newTextureWithDescriptor:msDesc];
    assert(a740OverrideMs != nil && nm_v2_host_test_texture_hw_sample_count(a740OverrideMs) == 4u);
    unsetenv("NATIVE_METAL_SINGLE_SAMPLE");

    setenv("NATIVE_METAL_TIER2_ARGBUF", "0", 1);
    assert(nm_v2_host_test_air_compile_flags(dev, NO, 1u) == (kBaseFlags | NM_AIR_FLAG_SINGLE_SAMPLE));
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 1u) ==
           (kBaseFlags | NM_AIR_FLAG_SINGLE_SAMPLE | NM_AIR_FLAG_FS_DESC_SET_1));
    setenv("NATIVE_METAL_TIER2_ARGBUF", "1", 1);
    assert(nm_v2_host_test_air_compile_flags(dev, NO, 1u) == kA740VsDefault);
    unsetenv("NATIVE_METAL_TIER2_ARGBUF");

    // 2. Adreno 750 (0x43051401): default SINGLE_SAMPLE=NO, TIER2_ARGBUF=YES.
    (void)nm_v2_host_test_set_chip_id(dev, NM_AIR_CHIP_ADRENO_750);
    assert(nm_v2_host_test_air_compile_flags(dev, NO, 1u) == kA750VsDefault);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 1u) == kA750FsDefault);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 2u) == (kA750FsDefault | NM_AIR_FLAG_RASTER_SAMPLES_2));
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 4u) == (kA750FsDefault | NM_AIR_FLAG_RASTER_SAMPLES_4));

    setenv("NATIVE_METAL_SINGLE_SAMPLE", "", 1);
    assert(nm_v2_host_test_air_compile_flags(dev, NO, 1u) == kA750VsDefault);
    unsetenv("NATIVE_METAL_SINGLE_SAMPLE");

    const MTLSizeAndAlign a750SsHeap = [dev heapTextureSizeAndAlignWithDescriptor:ssDesc];
    const MTLSizeAndAlign a750MsHeap = [dev heapTextureSizeAndAlignWithDescriptor:msDesc];
    assert(a750MsHeap.size >= a750SsHeap.size * 3);
    assert(reqBpr(msDesc) > reqBpr(ssDesc));
    id<MTLTexture> a750DevMs = [dev newTextureWithDescriptor:msDesc];
    id<MTLTexture> a750HeapMs = [heap newTextureWithDescriptor:msDesc];
    assert(a750DevMs != nil && a750HeapMs != nil);
    assert(nm_v2_host_test_texture_hw_sample_count(a750DevMs) == 4u);
    assert(nm_v2_host_test_texture_hw_sample_count(a750HeapMs) == 4u);
    assert(nm_v2_host_test_texture_layout(a750DevMs) != NM_LAYOUT_UBWC_4);

    // Explicit env overrides on A750.
    setenv("NATIVE_METAL_SINGLE_SAMPLE", "1", 1);
    assert(nm_v2_host_test_air_compile_flags(dev, NO, 1u) == kA740VsDefault);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 4u) == kA740FsDefault);
    id<MTLTexture> a750OverrideSs = [dev newTextureWithDescriptor:msDesc];
    id<MTLTexture> a750OverrideHeapSs = [heap newTextureWithDescriptor:msDesc];
    assert(a750OverrideSs != nil && nm_v2_host_test_texture_hw_sample_count(a750OverrideSs) == 1u);
    assert(a750OverrideHeapSs != nil && nm_v2_host_test_texture_hw_sample_count(a750OverrideHeapSs) == 1u);
    unsetenv("NATIVE_METAL_SINGLE_SAMPLE");

    setenv("NATIVE_METAL_TIER2_ARGBUF", "0", 1);
    assert(nm_v2_host_test_air_compile_flags(dev, NO, 1u) == kBaseFlags);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 1u) == (kBaseFlags | NM_AIR_FLAG_FS_DESC_SET_1));
    unsetenv("NATIVE_METAL_TIER2_ARGBUF");

    // 3. Unknown/zero chip_id falls back to Adreno 740 default (SINGLE_SAMPLE=YES, TIER2_ARGBUF=YES).
    (void)nm_v2_host_test_set_chip_id(dev, 0u);
    assert(nm_v2_host_test_air_compile_flags(dev, NO, 1u) == kA740VsDefault);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 1u) == kA740FsDefault);

    restoreAll();
    printf("PASS: test_chip_aware_single_sample_and_air_flags\n");
}

#if !defined(NM_V2_NO_AIR_COMPILER)
static void test_r9_air_compiler_idle_teardown(void) {
    const char *origEnv = getenv("NATIVE_METAL_AIR_COMPILER_IDLE_MS");
    std::string savedEnv = origEnv ? std::string(origEnv) : std::string();
    const bool hadOrigEnv = (origEnv != nullptr);
    setenv("NATIVE_METAL_AIR_COMPILER_IDLE_MS", "40", 1);
    @autoreleasepool {
        // Run on a dedicated fresh device so no prior test timer can interfere.
        id<MTLDevice> isoDev = nm_v2_create_host_test_device();
        assert(isoDev != nil);
        assert(!nm_v2_host_test_has_air_compiler(isoDev));
        assert(nm_v2_host_test_touch_air_compiler(isoDev));
        assert(nm_v2_host_test_has_air_compiler(isoDev));
        BOOL tornDown = NO;
        for (int i = 0; i < 40; ++i) {
            usleep(20000);
            if (!nm_v2_host_test_has_air_compiler(isoDev)) {
                tornDown = YES;
                break;
            }
        }
        assert(tornDown);
        // Verify clean lazy re-creation + second idle teardown cycle.
        assert(nm_v2_host_test_touch_air_compiler(isoDev));
        assert(nm_v2_host_test_has_air_compiler(isoDev));
        tornDown = NO;
        for (int i = 0; i < 40; ++i) {
            usleep(20000);
            if (!nm_v2_host_test_has_air_compiler(isoDev)) {
                tornDown = YES;
                break;
            }
        }
        assert(tornDown);
    }
    if (hadOrigEnv) setenv("NATIVE_METAL_AIR_COMPILER_IDLE_MS", savedEnv.c_str(), 1);
    else unsetenv("NATIVE_METAL_AIR_COMPILER_IDLE_MS");
    printf("PASS: test_r9_air_compiler_idle_teardown\n");
}

static void test_concurrent_air_compiler_leases_and_teardown_deferral(void) {
    const char *origEnv = getenv("NATIVE_METAL_AIR_COMPILER_IDLE_MS");
    std::string savedEnv = origEnv ? std::string(origEnv) : std::string();
    const bool hadOrigEnv = (origEnv != nullptr);
    setenv("NATIVE_METAL_AIR_COMPILER_IDLE_MS", "40", 1);
    @autoreleasepool {
        id<MTLDevice> isoDev = nm_v2_create_host_test_device();
        assert(isoDev != nil);
        constexpr uint32_t kWorkers = 6u;
        struct LeaseBarrier {
            std::mutex mu;
            std::condition_variable cv;
            uint32_t inLease = 0u;
            bool releaseNow = false;
            bool timedOut = false;
        };
        auto state = std::make_shared<LeaseBarrier>();
        dispatch_group_t grp = dispatch_group_create();
        for (uint32_t i = 0; i < kWorkers; ++i) {
            dispatch_group_enter(grp);
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                const BOOL ok = nm_v2_host_test_with_air_compiler_lease(isoDev, ^{
                    std::unique_lock<std::mutex> lk(state->mu);
                    state->inLease += 1u;
                    if (state->inLease == kWorkers) state->cv.notify_all();
                    if (!state->cv.wait_for(lk, std::chrono::seconds(5), [&]() { return state->releaseNow; })) {
                        state->timedOut = true;
                    }
                });
                assert(ok);
                dispatch_group_leave(grp);
            });
        }
        // Wait until all 6 worker threads concurrently hold compiler leases (zero serialization).
        {
            std::unique_lock<std::mutex> lk(state->mu);
            const bool allEntered = state->cv.wait_for(lk, std::chrono::seconds(5), [&]() { return state->inLease == kWorkers; });
            assert(allEntered);
        }
        assert(nm_v2_host_test_air_compiler_active_count(isoDev) == kWorkers);
        // Arm the 40 ms idle teardown timer via a quick 7th acquire+release while 6 leases remain active.
        assert(nm_v2_host_test_touch_air_compiler(isoDev));
        // Hold active leases for 120 ms (> 3x idle timeout); teardown must defer and keep compiler alive.
        usleep(120000);
        assert(nm_v2_host_test_has_air_compiler(isoDev));
        assert(nm_v2_host_test_air_compiler_active_count(isoDev) == kWorkers);
        {
            std::lock_guard<std::mutex> lk(state->mu);
            state->releaseNow = true;
        }
        state->cv.notify_all();
        assert(dispatch_group_wait(grp, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(10ULL * NSEC_PER_SEC))) == 0);
        assert(!state->timedOut);
        assert(nm_v2_host_test_air_compiler_active_count(isoDev) == 0u);
        // Once all active leases drain, idle teardown must reclaim the compiler cleanly.
        BOOL tornDown = NO;
        for (int i = 0; i < 40; ++i) {
            usleep(20000);
            if (!nm_v2_host_test_has_air_compiler(isoDev)) {
                tornDown = YES;
                break;
            }
        }
        assert(tornDown);
    }
    if (hadOrigEnv) setenv("NATIVE_METAL_AIR_COMPILER_IDLE_MS", savedEnv.c_str(), 1);
    else unsetenv("NATIVE_METAL_AIR_COMPILER_IDLE_MS");
    printf("PASS: test_concurrent_air_compiler_leases_and_teardown_deferral\n");
}
#endif


static void test_depth_stencil_buffer_texture_copies(id<MTLDevice> dev) {
    id<MTLCommandQueue> q = [dev newCommandQueue];
    assert(q != nil);

    auto makeDsTex = [&](MTLPixelFormat fmt, NSUInteger w, NSUInteger h) -> id<MTLTexture> {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                      width:w
                                                                                     height:h
                                                                                  mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        id<MTLTexture> t = [dev newTextureWithDescriptor:td];
        assert(t != nil);
        return t;
    };

    // 1. Single-plane Depth32Float, Depth16Unorm, Stencil8 (aligned + unaligned B2T & T2B).
    struct Case {
        MTLPixelFormat fmt;
        NSUInteger bpp;
        MTLBlitOption altOpt;
        MTLBlitOption badOpt;
    };
    const Case cases[] = {
        {MTLPixelFormatDepth32Float, 4, MTLBlitOptionDepthFromDepthStencil, MTLBlitOptionStencilFromDepthStencil},
        {MTLPixelFormatDepth16Unorm, 2, MTLBlitOptionDepthFromDepthStencil, MTLBlitOptionStencilFromDepthStencil},
        {MTLPixelFormatStencil8,     1, MTLBlitOptionStencilFromDepthStencil, MTLBlitOptionDepthFromDepthStencil},
    };
    for (const Case &c : cases) {
        id<MTLTexture> tex = makeDsTex(c.fmt, 64, 32);
        const NSUInteger alignedBpr = ((64 * c.bpp) + 63) & ~63;
        const NSUInteger unalignedBpr = 64 * c.bpp + (c.bpp < 64 ? c.bpp : 4);
        id<MTLBuffer> src = [dev newBufferWithLength:unalignedBpr * 32 + 256 options:MTLResourceStorageModeShared];
        id<MTLBuffer> dst = [dev newBufferWithLength:unalignedBpr * 32 + 256 options:MTLResourceStorageModeShared];
        assert(src != nil && dst != nil);
        memset([src contents], 0x5A, src.length);

        // Aligned B2T + T2B with MTLBlitOptionNone
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:src sourceOffset:0 sourceBytesPerRow:alignedBpr sourceBytesPerImage:alignedBpr * 32
                    sourceSize:MTLSizeMake(64, 32, 1) toTexture:tex
              destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)
                       options:MTLBlitOptionNone];
            [bl copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                     sourceSize:MTLSizeMake(64, 32, 1) toBuffer:dst destinationOffset:0
         destinationBytesPerRow:alignedBpr destinationBytesPerImage:alignedBpr * 32
                        options:MTLBlitOptionNone];
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
        }
        // Unaligned staged B2T + T2B with explicit matching Depth/Stencil option
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:src sourceOffset:4 sourceBytesPerRow:unalignedBpr sourceBytesPerImage:unalignedBpr * 32
                    sourceSize:MTLSizeMake(64, 32, 1) toTexture:tex
              destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)
                       options:c.altOpt];
            [bl copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                     sourceSize:MTLSizeMake(64, 32, 1) toBuffer:dst destinationOffset:4
         destinationBytesPerRow:unalignedBpr destinationBytesPerImage:unalignedBpr * 32
                        options:c.altOpt];
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
        }
        // Mismatched option still fails honestly
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:src sourceOffset:0 sourceBytesPerRow:alignedBpr sourceBytesPerImage:alignedBpr * 32
                    sourceSize:MTLSizeMake(64, 32, 1) toTexture:tex
              destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)
                       options:c.badOpt];
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusError && cb.error != nil);
        }
    }

    // 2. Combined Depth32Float_Stencil8: per-plane Depth and Stencil B2T + T2B succeed; None fails honestly.
    {
        id<MTLTexture> ds = makeDsTex(MTLPixelFormatDepth32Float_Stencil8, 64, 32);
        id<MTLBuffer> dBuf = [dev newBufferWithLength:256 * 32 options:MTLResourceStorageModeShared];
        id<MTLBuffer> sBuf = [dev newBufferWithLength:64 * 32 options:MTLResourceStorageModeShared];
        assert(dBuf != nil && sBuf != nil);
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:dBuf sourceOffset:0 sourceBytesPerRow:256 sourceBytesPerImage:256 * 32
                    sourceSize:MTLSizeMake(64, 32, 1) toTexture:ds
              destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)
                       options:MTLBlitOptionDepthFromDepthStencil];
            [bl copyFromBuffer:sBuf sourceOffset:0 sourceBytesPerRow:64 sourceBytesPerImage:64 * 32
                    sourceSize:MTLSizeMake(64, 32, 1) toTexture:ds
              destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)
                       options:MTLBlitOptionStencilFromDepthStencil];
            [bl copyFromTexture:ds sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                     sourceSize:MTLSizeMake(64, 32, 1) toBuffer:dBuf destinationOffset:0
         destinationBytesPerRow:256 destinationBytesPerImage:256 * 32
                        options:MTLBlitOptionDepthFromDepthStencil];
            [bl copyFromTexture:ds sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                     sourceSize:MTLSizeMake(64, 32, 1) toBuffer:sBuf destinationOffset:0
         destinationBytesPerRow:64 destinationBytesPerImage:64 * 32
                        options:MTLBlitOptionStencilFromDepthStencil];
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
        }
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:dBuf sourceOffset:0 sourceBytesPerRow:256 sourceBytesPerImage:256 * 32
                    sourceSize:MTLSizeMake(64, 32, 1) toTexture:ds
              destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)
                       options:MTLBlitOptionNone];
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusError && cb.error != nil);
        }
    }
    printf("PASS: depth/stencil buffer-texture copies green\n");
}

static void test_argument_encoder_tier2_encoding(id<MTLDevice> dev) {
    MTLArgumentDescriptor *dBuf = [MTLArgumentDescriptor argumentDescriptor];
    dBuf.dataType = MTLDataTypePointer;
    dBuf.index = 0;
    MTLArgumentDescriptor *dTex = [MTLArgumentDescriptor argumentDescriptor];
    dTex.dataType = MTLDataTypeTexture;
    dTex.index = 1;
    MTLArgumentDescriptor *dSmp = [MTLArgumentDescriptor argumentDescriptor];
    dSmp.dataType = MTLDataTypeSampler;
    dSmp.index = 2;
    MTLArgumentDescriptor *dConst = [MTLArgumentDescriptor argumentDescriptor];
    dConst.dataType = MTLDataTypeUInt4;
    dConst.index = 3;

    id<MTLArgumentEncoder> enc = [dev newArgumentEncoderWithArguments:@[dBuf, dTex, dSmp, dConst]];
    assert(enc != nil);
    assert(enc.alignment == 16);
    assert(enc.encodedLength == 48); // 0:ptr(8), 8:tex(8), 16:smp(8), 32:uint4(16) -> 48

    id<MTLBuffer> argBuf = [dev newBufferWithLength:enc.encodedLength * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> dataBuf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:16 height:16 mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
    id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];
    assert(argBuf && dataBuf && tex && smp);

    [enc setArgumentBuffer:argBuf startOffset:0 arrayElement:1];
    [enc setBuffer:dataBuf offset:32 atIndex:0];
    [enc setTexture:tex atIndex:1];
    [enc setSamplerState:smp atIndex:2];
    uint32_t *cptr = (uint32_t *)[enc constantDataAtIndex:3];
    assert(cptr != nullptr);
    cptr[0] = 0x11223344u;
    cptr[1] = 0x55667788u;
    cptr[2] = 0x99AABBCCu;
    cptr[3] = 0xDDEEFF00u;

    const uint8_t *base = (const uint8_t *)argBuf.contents + enc.encodedLength;
    uint64_t wBuf = 0, wTex = 0, wSmp = 0;
    memcpy(&wBuf, base + 0, 8);
    memcpy(&wTex, base + 8, 8);
    memcpy(&wSmp, base + 16, 8);
    assert(wBuf == dataBuf.gpuAddress + 32ULL);
    assert(wTex == tex.gpuResourceID._impl && wTex != 0ULL);
    assert(wSmp == smp.gpuResourceID._impl && wSmp != 0ULL);
    uint32_t cvals[4] = {};
    memcpy(cvals, base + 32, 16);
    assert(cvals[0] == 0x11223344u && cvals[3] == 0xDDEEFF00u);
    assert([enc constantDataAtIndex:99] == nullptr);
    printf("PASS: Tier-2 MTLArgumentEncoder layout and handle/constant encoding green\n");
}

// Regression test for VFX.framework / Metal 3 Tier-2 argument-buffer encoding via
// -[MTLDevice newArgumentEncoderWithBufferBinding:], -newIndirectArgumentBufferLayoutWithStructType:,
// -newIndirectArgumentEncoderWithLayout:, -newArgumentEncoderWithLayout:,
// -newArgumentEncoderWithArguments:structType:, and -[NMV2StructType isIndirectArgumentBuffer].
static void test_argument_encoder_from_buffer_binding_and_layout(id<MTLDevice> dev) {
    // 1. Plain constant reflection struct (GainMapParams) must NOT report isIndirectArgumentBuffer == YES.
    static ReflectionTable plainTbl;
    fill_reflection_table(plainTbl);
    id<MTLFunction> plainFs = make_synthetic_ir3_function(dev, @"plain_iab_fs", MTLFunctionTypeFragment);
    assert(nm_v2_host_test_install_inspected_reflection(plainFs, &plainTbl.refl));
    MTLRenderPipelineDescriptor *plainDesc = [[MTLRenderPipelineDescriptor alloc] init];
    plainDesc.vertexFunction = make_synthetic_ir3_function(dev, @"plain_iab_vs", MTLFunctionTypeVertex);
    plainDesc.fragmentFunction = plainFs;
    plainDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    MTLRenderPipelineReflection *plainRefl = nil;
    NSError *err = nil;
    id<MTLRenderPipelineState> plainPso =
        [dev newRenderPipelineStateWithDescriptor:plainDesc
                                          options:(MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo)
                                       reflection:&plainRefl
                                            error:&err];
    assert(plainPso != nil && plainRefl != nil);
    id<MTLBufferBinding> plainParam = (id<MTLBufferBinding>)plainRefl.fragmentBindings[0];
    assert(plainParam.bufferStructType != nil);
    assert(!((BOOL(*)(id, SEL))objc_msgSend)(plainParam.bufferStructType, sel_registerName("isIndirectArgumentBuffer")));

    // 2. VFX-style material argument buffer:
    //   struct NestedTex { texture2d<float> storage [[id(0)]]; };
    //   struct NestedChild { uint tag [[id(0)]]; texture2d<float> extra [[id(1)]]; };
    //   struct MaterialArgs {
    //       float opacity [[id(0)]];                        // off 0,  4 B
    //       sampler texSampler [[id(1)]];                   // off 8,  8 B
    //       NestedTex texture [[id(2)]];                    // off 16, 8 B (nested struct -> id 2)
    //       texture2d<float> prebaked[2] [[id(3)]];         // off 24, 16 B (ids 3, 4)
    //       constant NestedChild *child [[id(5)]];          // off 40, 8 B (nested argument buffer!)
    //       packed_float3 tint [[id(6)]];                   // off 48, 12 B (trailing packed vec3, total 60 B)
    //   };
    const uint32_t kNone = UINT32_MAX;
    NmAirReflTypeNode types[10]{};
    for (auto &n : types) n.element_type_idx = kNone;
    NmAirReflStructMember members[9]{};
    auto setM = [&](uint32_t i, const char *name, uint32_t off, MTLDataType dt, uint32_t tIdx, uint32_t argIdx) {
        snprintf(members[i].name, sizeof(members[i].name), "%s", name);
        members[i].offset = off;
        members[i].data_type = (uint32_t)dt;
        members[i].type_idx = tIdx;
        members[i].argument_index = argIdx;
    };
    // type 0: texture2d<float>
    types[0].data_type = MTLDataTypeTexture;
    types[0].texture_type = MTLTextureType2D;
    types[0].texture_data_type = MTLDataTypeFloat;
    types[0].access = MTLBindingAccessReadOnly;
    // type 1: NestedTex { texture2d storage [[id(0)]] }
    setM(0, "storage", 0, MTLDataTypeTexture, 0, 0);
    types[1].data_type = MTLDataTypeStruct;
    types[1].member_start = 0;
    types[1].member_count = 1;
    types[1].data_size = 8;
    // type 2: texture2d[2]
    types[2].data_type = MTLDataTypeArray;
    types[2].element_type_idx = 0;
    types[2].array_length = 2;
    types[2].array_stride = 8;
    types[2].arg_index_stride = 1;
    types[2].data_size = 16;
    // type 3: NestedChild { uint tag [[id(0)]]; texture2d extra [[id(1)]]; }
    setM(1, "tag", 0, MTLDataTypeUInt, kNone, 0);
    setM(2, "extra", 8, MTLDataTypeTexture, 0, 1);
    types[3].data_type = MTLDataTypeStruct;
    types[3].member_start = 1;
    types[3].member_count = 2;
    types[3].data_size = 16;
    // type 4: pointer to NestedChild (elementIsArgumentBuffer = 1)
    types[4].data_type = MTLDataTypePointer;
    types[4].element_type_idx = 3;
    types[4].alignment = 8;
    types[4].data_size = 16;
    types[4].access = MTLBindingAccessReadOnly;
    types[4].is_argument_buffer = 1;
    // type 5: MaterialArgs (60 B with trailing packed_float3)
    setM(3, "opacity", 0, MTLDataTypeFloat, kNone, 0);
    setM(4, "texSampler", 8, MTLDataTypeSampler, kNone, 1);
    setM(5, "texture", 16, MTLDataTypeStruct, 1, 2);
    setM(6, "prebaked", 24, MTLDataTypeArray, 2, 3);
    setM(7, "child", 40, MTLDataTypePointer, 4, 5);
    setM(8, "tint", 48, MTLDataTypeFloat3, kNone, 6);
    types[5].data_type = MTLDataTypeStruct;
    types[5].member_start = 3;
    types[5].member_count = 6;
    types[5].data_size = 60;
    // type 6: root pointer to MaterialArgs (elementIsArgumentBuffer = 1)
    types[6].data_type = MTLDataTypePointer;
    types[6].element_type_idx = 5;
    types[6].alignment = 8;
    types[6].data_size = 60;
    types[6].access = MTLBindingAccessReadOnly;
    types[6].is_argument_buffer = 1;

    NmAirReflArgument arg{};
    snprintf(arg.name, sizeof(arg.name), "material");
    arg.type = MTLBindingTypeBuffer;
    arg.access = MTLBindingAccessReadOnly;
    arg.index = 2;
    arg.active = 1;
    arg.array_length = 1;
    arg.buffer_alignment = 8;
    arg.buffer_data_size = 60;
    arg.buffer_data_type = MTLDataTypeStruct;
    arg.buffer_type_idx = 5;
    arg.pointer_type_idx = 6;

    NmAirInspectedReflection vfxRefl{};
    vfxRefl.stage = NM_AIR_STAGE_FRAGMENT;
    vfxRefl.arguments = &arg;
    vfxRefl.argument_count = 1;
    vfxRefl.types = types;
    vfxRefl.type_count = 7;
    vfxRefl.members = members;
    vfxRefl.member_count = 9;

    id<MTLFunction> vfxFs = make_synthetic_ir3_function(dev, @"vfx_mat_fs", MTLFunctionTypeFragment);
    assert(nm_v2_host_test_install_inspected_reflection(vfxFs, &vfxRefl));
    MTLRenderPipelineDescriptor *vfxDesc = [[MTLRenderPipelineDescriptor alloc] init];
    vfxDesc.vertexFunction = make_synthetic_ir3_function(dev, @"vfx_mat_vs", MTLFunctionTypeVertex);
    vfxDesc.fragmentFunction = vfxFs;
    vfxDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    MTLRenderPipelineReflection *vfxPipeRefl = nil;
    id<MTLRenderPipelineState> vfxPso =
        [dev newRenderPipelineStateWithDescriptor:vfxDesc
                                          options:(MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo)
                                       reflection:&vfxPipeRefl
                                            error:&err];
    assert(vfxPso != nil && vfxPipeRefl != nil && vfxPipeRefl.fragmentBindings.count == 1);
    id<MTLBufferBinding> matBinding = (id<MTLBufferBinding>)vfxPipeRefl.fragmentBindings[0];
    assert(matBinding.bufferStructType != nil);
    assert(((BOOL(*)(id, SEL))objc_msgSend)(matBinding.bufferStructType, sel_registerName("isIndirectArgumentBuffer")));

    // 3. Test -[MTLDevice newArgumentEncoderWithBufferBinding:]
    id<MTLArgumentEncoder> enc = [dev newArgumentEncoderWithBufferBinding:matBinding];
    assert(enc != nil);
    assert(enc.encodedLength == 64); // 60 rounded up to alignment 8 -> 64
    assert(enc.alignment == 8);

    id<MTLBuffer> matBuf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    id<MTLBuffer> childBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:8 height:8 mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex0 = [dev newTextureWithDescriptor:td];
    id<MTLTexture> tex1 = [dev newTextureWithDescriptor:td];
    id<MTLTexture> tex2 = [dev newTextureWithDescriptor:td];
    id<MTLTexture> texChild = [dev newTextureWithDescriptor:td];
    id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:[[MTLSamplerDescriptor alloc] init]];
    assert(matBuf && childBuf && tex0 && tex1 && tex2 && texChild && smp);

    [enc setArgumentBuffer:matBuf offset:16];
    float *opPtr = (float *)[enc constantDataAtIndex:0];
    assert(opPtr != nullptr);
    *opPtr = 0.75f;
    [enc setSamplerState:smp atIndex:1];
    [enc setTexture:tex0 atIndex:2];
    id<MTLTexture> pair[2] = { tex1, tex2 };
    [enc setTextures:pair withRange:NSMakeRange(3, 2)];
    [enc setBuffer:childBuf offset:8 atIndex:5];
    float *tintPtr = (float *)[enc constantDataAtIndex:6];
    assert(tintPtr != nullptr); // packed_float3 at offset 48 must succeed!
    tintPtr[0] = 0.25f; tintPtr[1] = 0.5f; tintPtr[2] = 1.0f;

    // Nested argument encoder via newArgumentEncoderForBufferAtIndex:
    id<MTLArgumentEncoder> childEnc = [enc newArgumentEncoderForBufferAtIndex:5];
    assert(childEnc != nil && childEnc.encodedLength == 16 && childEnc.alignment == 8);
    [childEnc setArgumentBuffer:childBuf offset:8];
    uint32_t *tagPtr = (uint32_t *)[childEnc constantDataAtIndex:0];
    assert(tagPtr != nullptr);
    *tagPtr = 0xCAFEBABEu;
    [childEnc setTexture:texChild atIndex:1];

    // 4. Test SPI layout & encoder entry points + readback helpers
    id layout = ((id(*)(id, SEL, id))objc_msgSend)(
        dev, sel_registerName("newIndirectArgumentBufferLayoutWithStructType:"), matBinding.bufferStructType);
    assert(layout != nil);
    ((void(*)(id, SEL, id, id))objc_msgSend)(
        layout, sel_registerName("setStructType:withDevice:"), matBinding.bufferStructType, dev);
    assert(((BOOL(*)(id, SEL))objc_msgSend)(layout, sel_registerName("bufferLayoutMatchesFrontEndLayout")));
    assert(((NSUInteger(*)(id, SEL, NSUInteger))objc_msgSend)(layout, sel_registerName("constantOffsetAtIndex:"), 0) == 0);
    assert(((NSUInteger(*)(id, SEL, NSUInteger))objc_msgSend)(layout, sel_registerName("constantOffsetAtIndex:"), 6) == 48);
    assert(((NSUInteger(*)(id, SEL, NSUInteger))objc_msgSend)(layout, sel_registerName("constantOffsetAtIndex:"), 1) == NSNotFound);
    assert(((uint64_t(*)(id, SEL, NSUInteger, id, NSUInteger))objc_msgSend)(
               layout, sel_registerName("uniqueIdentifierForSamplerAtIndex:inIndirectArgumentBuffer:atOffset:"),
               1, matBuf, 16) == smp.gpuResourceID._impl);
    assert(((uint64_t(*)(id, SEL, NSUInteger, id, NSUInteger))objc_msgSend)(
               layout, sel_registerName("uniqueIdentifierForTextureAtIndex:inIndirectArgumentBuffer:atOffset:"),
               2, matBuf, 16) == tex0.gpuResourceID._impl);
    assert(((uint64_t(*)(id, SEL, NSUInteger, id, NSUInteger))objc_msgSend)(
               layout, sel_registerName("uniqueIdentifierForTextureAtIndex:inIndirectArgumentBuffer:atOffset:"),
               3, matBuf, 16) == tex1.gpuResourceID._impl);
    assert(((uint64_t(*)(id, SEL, NSUInteger, id, NSUInteger))objc_msgSend)(
               layout, sel_registerName("uniqueIdentifierForTextureAtIndex:inIndirectArgumentBuffer:atOffset:"),
               4, matBuf, 16) == tex2.gpuResourceID._impl);
    assert((uint64_t)(uintptr_t)((void *(*)(id, SEL, NSUInteger, id, NSUInteger))objc_msgSend)(
               layout, sel_registerName("virtualAddressForBufferAtIndex:inIndirectArgumentBuffer:atOffset:"),
               5, matBuf, 16) == childBuf.gpuAddress + 8ULL);
    id childLayout = ((id(*)(id, SEL, NSUInteger))objc_msgSend)(
        layout, sel_registerName("bufferLayoutForResourceAtIndex:"), 5);
    assert(childLayout != nil);
    assert(((uint64_t(*)(id, SEL, NSUInteger, id, NSUInteger))objc_msgSend)(
               childLayout, sel_registerName("uniqueIdentifierForTextureAtIndex:inIndirectArgumentBuffer:atOffset:"),
               1, childBuf, 8) == texChild.gpuResourceID._impl);

    id<MTLArgumentEncoder> encFromIndirect = ((id<MTLArgumentEncoder>(*)(id, SEL, id))objc_msgSend)(
        dev, sel_registerName("newIndirectArgumentEncoderWithLayout:"), layout);
    id<MTLArgumentEncoder> encFromLayout = ((id<MTLArgumentEncoder>(*)(id, SEL, id))objc_msgSend)(
        dev, sel_registerName("newArgumentEncoderWithLayout:"), layout);
    assert(encFromIndirect != nil && encFromLayout != nil);
    assert(encFromIndirect.encodedLength == encFromLayout.encodedLength);

    // 5. Test _MTLDevice -newArgumentEncoderWithArguments:structType: (uses Apple MTLStructTypeInternal!)
    MTLArgumentDescriptor *ad0 = [MTLArgumentDescriptor argumentDescriptor];
    ad0.dataType = MTLDataTypePointer; ad0.index = 0;
    MTLArgumentDescriptor *ad1 = [MTLArgumentDescriptor argumentDescriptor];
    ad1.dataType = MTLDataTypeTexture; ad1.index = 1; ad1.arrayLength = 2;
    MTLArgumentDescriptor *ad2 = [MTLArgumentDescriptor argumentDescriptor];
    ad2.dataType = MTLDataTypeFloat3; ad2.index = 10;
    MTLStructType *outStruct = nil;
    id<MTLArgumentEncoder> encWithSt = ((id<MTLArgumentEncoder>(*)(id, SEL, id, MTLStructType **))objc_msgSend)(
        dev, sel_registerName("newArgumentEncoderWithArguments:structType:"), @[ad0, ad1, ad2], &outStruct);
    assert(encWithSt != nil && outStruct != nil);
    assert(encWithSt.encodedLength == 48 && encWithSt.alignment == 16);
    id<MTLBuffer> stBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    [encWithSt setArgumentBuffer:stBuf offset:0];
    [encWithSt setTexture:tex0 atIndex:1];
    [encWithSt setTexture:tex1 atIndex:2];
    uint64_t r1 = 0, r2 = 0;
    memcpy(&r1, (const uint8_t *)stBuf.contents + 8, 8);
    memcpy(&r2, (const uint8_t *)stBuf.contents + 16, 8);
    assert(r1 == tex0.gpuResourceID._impl && r2 == tex1.gpuResourceID._impl);

    printf("PASS: Tier-2 argument encoder from buffer binding, layout SPIs, and structType green\n");
}


static void test_r11_gl_drawable_vendor_and_spi_surface(id<MTLDevice> dev) {
    @autoreleasepool {
        // 1. vendorName must include NVIDIA so AppleMetalOpenGLRenderer selects the safe 0x140 cap table
        // without hitting MTLReleaseAssertionFailure, while public name stays honest Qualcomm Adreno 740.
        NSString *vendor = ((NSString *(*)(id, SEL))objc_msgSend)(dev, sel_registerName("vendorName"));
        assert(vendor != nil && [vendor rangeOfString:@"Qualcomm"].location != NSNotFound);
        assert([vendor rangeOfString:@"NVIDIA"].location != NSNotFound);
        assert([dev.name rangeOfString:@"Qualcomm Adreno 740"].location != NSNotFound);
        assert(![dev supportsFamily:MTLGPUFamilyApple5]);
        assert(![dev supportsFamily:MTLGPUFamilyApple7]);

        // 2. Device & CommandQueue & Encoder GL-over-Metal SPI selectors.
        assert([dev respondsToSelector:sel_registerName("newGLDrawable")]);
        assert([dev respondsToSelector:sel_registerName("getSurfaceMode:width:height:forId:")]);
        assert([dev respondsToSelector:sel_registerName("setCommandDataCorruptModeSPI:")]);
        assert([dev respondsToSelector:sel_registerName("setQosLevel:")]);
        ((void (*)(id, SEL, NSUInteger))objc_msgSend)(dev, sel_registerName("setCommandDataCorruptModeSPI:"), 0);
        ((void (*)(id, SEL, NSUInteger))objc_msgSend)(dev, sel_registerName("setQosLevel:"), 1);

        id<MTLCommandQueue> q = [dev newCommandQueue];
        assert(q != nil);
        assert([q respondsToSelector:sel_registerName("setCommandDataCorruptModeSPI:")]);
        assert([q respondsToSelector:sel_registerName("setQosLevel:")]);
        ((void (*)(id, SEL, NSUInteger))objc_msgSend)(q, sel_registerName("setCommandDataCorruptModeSPI:"), 0);
        ((void (*)(id, SEL, NSUInteger))objc_msgSend)(q, sel_registerName("setQosLevel:"), 1);

        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:64 height:64 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
        assert(tex != nil);
        assert(![tex respondsToSelector:sel_registerName("generateMipmapLevel:slice:")]);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = tex;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> rce = [cb renderCommandEncoderWithDescriptor:rpd];
        assert(rce != nil);
        const char *rceRequiredSels[] = {
            "setCommandDataCorruptModeSPI:",
            "setColorResolveTexture:slice:depthPlane:level:atIndex:",
            "setDepthResolveTexture:slice:depthPlane:level:",
            "setStencilResolveTexture:slice:depthPlane:level:",
            "setSampleCoverage:",
            "setSampleCoverageInvert:",
            "setSampleCoverage:invert:",
            "setSampleMask:",
            "setSamplePositions:count:",
            "setDepthStencilWriteDisabled:",
        };
        for (const char *s : rceRequiredSels) {
            assert([rce respondsToSelector:sel_registerName(s)]);
        }
        // Must NOT advertise yInvert resolve SPIs so AppleMetalOpenGLRenderer keeps its shader blit fallback.
        const char *rceForbiddenSels[] = {
            "setColorResolveTexture:slice:depthPlane:level:yInvert:atIndex:",
            "setDepthResolveTexture:slice:depthPlane:level:yInvert:",
            "setStencilResolveTexture:slice:depthPlane:level:yInvert:",
        };
        for (const char *s : rceForbiddenSels) {
            assert(![rce respondsToSelector:sel_registerName(s)]);
        }
        ((void (*)(id, SEL, NSUInteger))objc_msgSend)(rce, sel_registerName("setCommandDataCorruptModeSPI:"), 0);
        ((void (*)(id, SEL, float))objc_msgSend)(rce, sel_registerName("setSampleCoverage:"), 1.0f);
        ((void (*)(id, SEL, BOOL))objc_msgSend)(rce, sel_registerName("setDepthStencilWriteDisabled:"), NO);
        ((void (*)(id, SEL, BOOL))objc_msgSend)(rce, sel_registerName("setViewportTransformEnabled:"), NO);
        ((void (*)(id, SEL, BOOL))objc_msgSend)(rce, sel_registerName("setViewportTransformEnabled:"), YES);
        ((void (*)(id, SEL, float))objc_msgSend)(rce, sel_registerName("setAlphaTestReferenceValue:"), 0.5f);
        assert(((NSUInteger (*)(id, SEL))objc_msgSend)(dev, sel_registerName("maxFramebufferStorageBits")) == 512);
        [rce endEncoding];

        id<MTLBlitCommandEncoder> bce = [cb blitCommandEncoder];
        assert(bce != nil);
        assert(![bce respondsToSelector:sel_registerName("generateMipmapLevel:slice:")]);
        [bce endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);

        // 3. NMV2GLDrawable lifecycle, 256B-aligned BGRA & RGhA IOSurfaces, +1 CF retain, reuse, mode change, clamp, clear.
        id drawable = ((id (*)(id, SEL))objc_msgSend)(dev, sel_registerName("newGLDrawable"));
        assert(drawable != nil);
        SEL setSurfSel = sel_registerName(
            "setDrawableSurface:mode:colorDepthMode:face:level:volatile:fixedSource:scaleOptions:scaledWidth:scaledHeight:");
        typedef int (*SetSurfFn)(id, SEL, uint32_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
        int rc = ((SetSurfFn)objc_msgSend)(drawable, setSurfSel, 42u, 0x24ULL, 0x0au, 0u, 0u, 0u, 1u, 0u, 300u, 200u);
        assert(rc == 0);
        assert(((uint32_t (*)(id, SEL))objc_msgSend)(drawable, sel_registerName("width")) == 300u);
        assert(((uint32_t (*)(id, SEL))objc_msgSend)(drawable, sel_registerName("height")) == 200u);
        assert(((uint64_t (*)(id, SEL))objc_msgSend)(drawable, sel_registerName("windowMode")) == 0x24ULL);

        typedef IOSurfaceRef (*LookupFn)(id, SEL, uint64_t);
        IOSurfaceRef s0 = ((LookupFn)objc_msgSend)(drawable, sel_registerName("lookupIOSurfaceAtIndex:"), 0ULL);
        IOSurfaceRef s1 = ((LookupFn)objc_msgSend)(drawable, sel_registerName("lookupIOSurfaceAtIndex:"), 1ULL);
        IOSurfaceRef s2 = ((LookupFn)objc_msgSend)(drawable, sel_registerName("lookupIOSurfaceAtIndex:"), 2ULL);
        assert(s0 != nullptr && s1 != nullptr && s2 == nullptr && s0 != s1);
        assert(IOSurfaceGetWidth(s0) == 300u && IOSurfaceGetHeight(s0) == 200u);
        assert((IOSurfaceGetBytesPerRow(s0) % 256u) == 0u);
        assert(IOSurfaceGetPixelFormat(s0) == 'BGRA');
        assert(!IOSurfaceIsInUse(s0) && !IOSurfaceIsInUse(s1));
        assert(IOSurfaceGetUseCount(s0) == 0 && IOSurfaceGetUseCount(s1) == 0);

        // Same geometry & mode reuses existing IOSurface without reallocating.
        rc = ((SetSurfFn)objc_msgSend)(drawable, setSurfSel, 42u, 0x24ULL, 0x0au, 0u, 0u, 0u, 1u, 0u, 300u, 200u);
        assert(rc == 0);
        IOSurfaceRef s0Same = ((LookupFn)objc_msgSend)(drawable, sel_registerName("lookupIOSurfaceAtIndex:"), 0ULL);
        assert(s0Same == s0);
        CFRelease(s0Same);

        // Mode change must NOT hit fast-reuse; updates windowMode and replaces surfaces atomically.
        rc = ((SetSurfFn)objc_msgSend)(drawable, setSurfSel, 42u, 0x4024ULL, 0x0au, 0u, 0u, 0u, 1u, 0u, 300u, 200u);
        assert(rc == 0);
        assert(((uint64_t (*)(id, SEL))objc_msgSend)(drawable, sel_registerName("windowMode")) == 0x4024ULL);
        IOSurfaceRef s0Mode = ((LookupFn)objc_msgSend)(drawable, sel_registerName("lookupIOSurfaceAtIndex:"), 0ULL);
        assert(s0Mode != nullptr && s0Mode != s0);
        CFRelease(s0Mode);
        CFRelease(s0);
        CFRelease(s1);

        // Resize + 16-bit float color depth ('RGhA', 8 Bpp).
        rc = ((SetSurfFn)objc_msgSend)(drawable, setSurfSel, 42u, 0x24ULL, 0x0bu, 0u, 0u, 0u, 1u, 0u, 513u, 257u);
        assert(rc == 0);
        IOSurfaceRef s0F16 = ((LookupFn)objc_msgSend)(drawable, sel_registerName("lookupIOSurfaceAtIndex:"), 0ULL);
        assert(s0F16 != nullptr);
        assert(IOSurfaceGetWidth(s0F16) == 513u && IOSurfaceGetHeight(s0F16) == 257u);
        assert((IOSurfaceGetBytesPerRow(s0F16) % 256u) == 0u);
        assert(IOSurfaceGetBytesPerElement(s0F16) == 8u);
        assert(IOSurfaceGetPixelFormat(s0F16) == 'RGhA');
        CFRelease(s0F16);

        // Dimension clamp to 16384 max (16385x1 -> 16384x1, 64 KiB allocation).
        rc = ((SetSurfFn)objc_msgSend)(drawable, setSurfSel, 43u, 0x24ULL, 0x0au, 0u, 0u, 0u, 1u, 0u, 16385u, 1u);
        assert(rc == 0);
        assert(((uint32_t (*)(id, SEL))objc_msgSend)(drawable, sel_registerName("width")) == 16384u);
        assert(((uint32_t (*)(id, SEL))objc_msgSend)(drawable, sel_registerName("height")) == 1u);

        // Swap rect, swap interval, shared event signaling, clearDrawable.
        assert(((int (*)(id, SEL, uint32_t, uint32_t, uint32_t, uint32_t))objc_msgSend)(
            drawable, sel_registerName("setSwapRectX:y:w:h:"), 0u, 0u, 513u, 257u) == 0);
        assert(((int (*)(id, SEL, int32_t, int32_t))objc_msgSend)(
            drawable, sel_registerName("setSwapInterval:limit:"), 0, 1) == 0);
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        assert(ev != nil);
        assert(((int (*)(id, SEL, id, uint64_t, uint64_t))objc_msgSend)(
            drawable, sel_registerName("signalSharedEvent:value:operation:"), ev, 77ULL, 0ULL) == 0);
        assert(ev.signaledValue == 77ULL);
        assert(((int (*)(id, SEL))objc_msgSend)(drawable, sel_registerName("clearDrawable")) == 0);
        assert(((LookupFn)objc_msgSend)(drawable, sel_registerName("lookupIOSurfaceAtIndex:"), 0ULL) == nullptr);
        assert(((uint32_t (*)(id, SEL))objc_msgSend)(drawable, sel_registerName("width")) == 0u);
    }
}


static void test_r11b_mtlb_wrap_reflection_and_glir_path(id<MTLDevice> dev) {
    @autoreleasepool {
        // 1. Verify MTLB container wrapper layout + SHA-256 + bounds match mtlb_parser.cpp.
        const uint8_t fakeBc[16] = { 'B', 'C', 0xC0, 0xDE, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
        NSData *mtlb = nm_v2_host_test_wrap_air_bitcode_as_mtlb(fakeBc, sizeof(fakeBc), @"__main", MTLFunctionTypeFragment);
        assert(mtlb != nil && mtlb.length >= 88u + 4u + sizeof(fakeBc));
        const uint8_t *b = (const uint8_t *)mtlb.bytes;
        assert(b[0] == 'M' && b[1] == 'T' && b[2] == 'L' && b[3] == 'B');
        uint64_t declaredSz = 0, fnOff = 0, fnLen = 0, bcOff = 0, bcLen = 0;
        memcpy(&declaredSz, b + 16, 8);
        memcpy(&fnOff, b + 24, 8);
        memcpy(&fnLen, b + 32, 8);
        memcpy(&bcOff, b + 72, 8);
        memcpy(&bcLen, b + 80, 8);
        assert(declaredSz == mtlb.length);
        assert(fnOff == 88ULL);
        assert(bcOff == 88ULL + 4ULL + fnLen);
        assert(bcLen == sizeof(fakeBc));
        uint32_t fnCount = 0;
        memcpy(&fnCount, b + fnOff, 4);
        assert(fnCount == 1u);
        assert(memcmp(b + bcOff, fakeBc, sizeof(fakeBc)) == 0);
        // Verify HASH tag inside function record matches CC_SHA256(fakeBc).
        uint8_t wantSha[32] = {};
        CC_SHA256(fakeBc, (CC_LONG)sizeof(fakeBc), wantSha);
        const uint8_t *hashTag = (const uint8_t *)memmem(b + fnOff + 4, (size_t)fnLen, "HASH", 4);
        assert(hashTag != nullptr);
        uint16_t hashLen = 0;
        memcpy(&hashLen, hashTag + 4, 2);
        assert(hashLen == 32u && memcmp(hashTag + 6, wantSha, 32u) == 0);
        // Reject non-LLVM-bitcode, truncated 0x0B17C0DE wrapper, and unknown MTLFunctionType cleanly.
        const uint8_t bogus[8] = { 3, 0, 0, 0, 0x58, 0, 0, 0 };
        assert(nm_v2_host_test_wrap_air_bitcode_as_mtlb(bogus, sizeof(bogus), @"__main", MTLFunctionTypeVertex) == nil);
        const uint8_t badWrap[20] = { 0xDE, 0xC0, 0x17, 0x0B, 0, 0, 0, 0, 20, 0, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0 };
        assert(nm_v2_host_test_wrap_air_bitcode_as_mtlb(badWrap, sizeof(badWrap), @"__main", MTLFunctionTypeVertex) == nil);
        assert(nm_v2_host_test_wrap_air_bitcode_as_mtlb(fakeBc, sizeof(fakeBc), @"__main", (MTLFunctionType)99) == nil);

        // 2. Verify NMV2RenderPipelineReflection pluginReturnData + usageFlags SPIs.
        NSData *vsRet = [@"vs-bplist" dataUsingEncoding:NSUTF8StringEncoding];
        NSData *fsRet = [@"fs-bplist" dataUsingEncoding:NSUTF8StringEncoding];
        id refl = nm_v2_host_test_make_render_pipeline_reflection(vsRet, fsRet);
        assert(refl != nil);
        assert([refl respondsToSelector:sel_registerName("vertexPluginReturnData")]);
        assert([refl respondsToSelector:sel_registerName("fragmentPluginReturnData")]);
        assert([refl respondsToSelector:sel_registerName("usageFlags")]);
        NSData *gotVs = ((NSData *(*)(id, SEL))objc_msgSend)(refl, sel_registerName("vertexPluginReturnData"));
        NSData *gotFs = ((NSData *(*)(id, SEL))objc_msgSend)(refl, sel_registerName("fragmentPluginReturnData"));
        uint64_t gotFlags = ((uint64_t (*)(id, SEL))objc_msgSend)(refl, sel_registerName("usageFlags"));
        assert([gotVs isEqualToData:vsRet] && [gotFs isEqualToData:fsRet] && gotFlags == 0ULL);

        // 3. Verify GLIR function wrapper rejects nil/truncated pluginData on valid-framed 28B kind=3 header
        //    without crashing libGLDPlugin, and rejects invalid bitcodeType cleanly.
        const uint32_t validKind3[7] = { 3u, 1u, 1u, 1u, 1u, 0u, 0u };
        NSData *glir28 = [NSData dataWithBytes:validKind3 length:sizeof(validKind3)];
        id<MTLFunction> glFn = nm_v2_host_test_make_glir_function(dev, glir28, 1u, @"__main", MTLFunctionTypeVertex);
        assert(glFn != nil && [glFn.name isEqualToString:@"__main"]);
        id<MTLFunction> specNil = ((id<MTLFunction> (*)(id, SEL, id, uint8_t))objc_msgSend)(
            glFn, sel_registerName("newFunctionWithPluginData:bitcodeType:"), nil, 1u);
        assert(specNil == nil);
        const uint8_t shortPlug[32] = {};
        id<MTLFunction> specShort = ((id<MTLFunction> (*)(id, SEL, id, uint8_t))objc_msgSend)(
            glFn, sel_registerName("newFunctionWithPluginData:bitcodeType:"),
            [NSData dataWithBytes:shortPlug length:sizeof(shortPlug)], 1u);
        assert(specShort == nil);
        id<MTLFunction> specBadType = ((id<MTLFunction> (*)(id, SEL, id, uint8_t))objc_msgSend)(
            glFn, sel_registerName("newFunctionWithPluginData:bitcodeType:"),
            [NSData dataWithBytes:shortPlug length:sizeof(shortPlug)], 9u);
        assert(specBadType == nil);
    }
}


static void test_r11c_gl_plugin_data_thresholds_and_yflip_viewport_scissor(id<MTLDevice> dev) {
    @autoreleasepool {
        // 1. Verify per-stage pluginData size floors match libGLDPlugin32023 constructors
        //    (VS >= 0x7c, FS >= 0x6c, Compute >= 0x18). Use invalid GLIR kind=99 so passing
        //    the pluginData length gate fails cleanly at header validation without calling libGLDPlugin.
        const uint32_t badKind[7] = { 99u, 1u, 1u, 1u, 1u, 0u, 0u };
        NSData *glirBad = [NSData dataWithBytes:badKind length:sizeof(badKind)];
        id<MTLFunction> vsFn = nm_v2_host_test_make_glir_function(dev, glirBad, 1u, @"__vs", MTLFunctionTypeVertex);
        id<MTLFunction> fsFn = nm_v2_host_test_make_glir_function(dev, glirBad, 1u, @"__fs", MTLFunctionTypeFragment);
        assert(vsFn != nil && fsFn != nil);

        uint8_t plugBuf[132] = {};
        // Below-threshold sizes (123B VS, 107B FS) and real Apple sizes (128B VS, 116B FS) must not crash.
        id<MTLFunction> vs123 = ((id<MTLFunction> (*)(id, SEL, id, uint8_t))objc_msgSend)(
            vsFn, sel_registerName("newFunctionWithPluginData:bitcodeType:"),
            [NSData dataWithBytes:plugBuf length:123u], 1u);
        id<MTLFunction> vs128 = ((id<MTLFunction> (*)(id, SEL, id, uint8_t))objc_msgSend)(
            vsFn, sel_registerName("newFunctionWithPluginData:bitcodeType:"),
            [NSData dataWithBytes:plugBuf length:128u], 1u);
        id<MTLFunction> fs107 = ((id<MTLFunction> (*)(id, SEL, id, uint8_t))objc_msgSend)(
            fsFn, sel_registerName("newFunctionWithPluginData:bitcodeType:"),
            [NSData dataWithBytes:plugBuf length:107u], 1u);
        id<MTLFunction> fs116 = ((id<MTLFunction> (*)(id, SEL, id, uint8_t))objc_msgSend)(
            fsFn, sel_registerName("newFunctionWithPluginData:bitcodeType:"),
            [NSData dataWithBytes:plugBuf length:116u], 1u);
        assert(vs123 == nil && vs128 == nil && fs107 == nil && fs116 == nil);

        // 2. Verify AppleMetalOpenGLRenderer blit pattern: 16 viewports (slot 0 Y-flip height=-64,
        //    slots 1..15 zeroed 0x0) + oversized GL default scissor {0,0,16384,16384} + out-of-bounds
        //    scissor {100,100,50,50} on a 64x64 render target commits cleanly with zero error!
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:64
                                                                                     height:64
                                                                                  mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> rt = [dev newTextureWithDescriptor:td];
        assert(rt != nil);

        id<MTLCommandQueue> q = [dev newCommandQueue];
        assert(q != nil);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        assert(cb != nil);

        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = rt;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.25, 0.75, 0.5, 1.0);

        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
        assert(enc != nil);

        MTLViewport vps[16] = {};
        vps[0] = (MTLViewport){ 0.0, 64.0, 64.0, -64.0, 0.0, 1.0 };
        [enc setViewports:vps count:16];
        [enc setScissorRect:(MTLScissorRect){ 0, 0, 16384, 16384 }];
        ((void (*)(id, SEL))objc_msgSend)(enc, sel_registerName("_flushViewportsAndScissors"));
        // Force a second flush with an out-of-bounds scissor (clamps to empty 0x0)
        [enc setScissorRect:(MTLScissorRect){ 100, 100, 50, 50 }];
        ((void (*)(id, SEL))objc_msgSend)(enc, sel_registerName("_flushViewportsAndScissors"));
        [enc endEncoding];

        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);
        assert(cb.error == nil);
    }
}


static void test_r12_vfd_bindless_skip_and_draw_bundle_scissor_clamp(id<MTLDevice> dev) {
    @autoreleasepool {
        // 1. Verify updating a VFD-only vertex buffer slot (not in reflected _vsUsedBufSlotMask)
        //    between draws does NOT allocate a second bindless descriptor slice, while draw-bundle
        //    scissor clamping safely handles GL 16384x16384 scissors + Y-flip viewports.
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLTexture> rt = make_private_rgba8_64(dev);
        id<MTLBuffer> vb0 = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        id<MTLBuffer> vb1 = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        assert(q && rt && vb0 && vb1);

        // make_reflected_function builds a reflected VS with _usedBufSlotMask == 0 (pure [[stage_in]]).
        id<MTLFunction> vs = make_reflected_function(dev, @"test_r12_vfd_vs", MTLFunctionTypeVertex, YES, 0u, NO);
        id<MTLFunction> fs = make_reflected_function(dev, @"test_r12_vfd_fs", MTLFunctionTypeFragment, YES,
                                                     NM_A740_SLOT_SAMPLER_BASE, YES);
        id<MTLRenderPipelineState> p = make_reflected_pipeline(dev, vs, fs);
        assert(p != nil);

        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:p];
        [enc setViewport:(MTLViewport){ 0.0, 64.0, 64.0, -64.0, 0.0, 1.0 }];
        [enc setScissorRect:(MTLScissorRect){ 0, 0, 16384, 16384 }];
        [enc setVertexBuffer:vb0 offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

        const uint64_t afterDraw1 = desc_arena_offset(cb);
        for (NSUInteger i = 0; i < 8; ++i) {
            [enc setVertexBuffer:(i & 1) ? vb1 : vb0 offset:(i * 64) atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        const uint64_t afterDraw9 = desc_arena_offset(cb);
        assert(afterDraw9 == afterDraw1);

        // 2. Switch to a wider PSO whose reflected VS _usedBufSlotMask includes slot 0:
        //    the deferred slot 0 update MUST now trigger a bindless table emission.
        id<MTLFunction> vsWithBuf0 = make_reflected_function(dev, @"test_r12_buf0_vs", MTLFunctionTypeVertex, YES, 0u, NO);
        const uint32_t mask1 = 1u;
        // Leave _uboSlotMask == 0 so this specifically tests _usedBufSlotMask-only PSO-switch dirtying.
        set_ivar_bytes(vsWithBuf0, "_usedBufSlotMask", &mask1, sizeof(mask1));
        id<MTLRenderPipelineState> pBuf0 = make_reflected_pipeline(dev, vsWithBuf0, fs);
        assert(pBuf0 != nil);
        [enc setRenderPipelineState:pBuf0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        const uint64_t afterSwitch = desc_arena_offset(cb);
        assert(afterSwitch > afterDraw9);

        // 2b. Clean-dirty-bit PSO switch back (pBuf0 -> p -> pBuf0 with no buffer rebind) exercises
        //     _lastVsBindlessPso->_vsUsedBufSlotMask != pso->_vsUsedBufSlotMask directly (#697).
        [enc setRenderPipelineState:p];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        const uint64_t afterBackToNarrow = desc_arena_offset(cb);
        assert(afterBackToNarrow > afterSwitch);
        [enc setRenderPipelineState:pBuf0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        const uint64_t afterBackToWide = desc_arena_offset(cb);
        assert(afterBackToWide > afterBackToNarrow);

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);

        // 3. Verify height % 4 != 0 single-plane IOSurface with align4(h) allocSize preserves
        //    gmemPaddedBytes in the created texture's NmV2ResourceInfo.size_bytes for A740 GMEM approval.
        const size_t padW = 64u, padH = 62u, padBpr = 256u;
        const size_t padAlloc = padBpr * ((padH + 3u) & ~(size_t)3u); // 256 * 64 = 16384
        NSDictionary *surfProps = @{
            (__bridge NSString *)kIOSurfaceWidth: @(padW),
            (__bridge NSString *)kIOSurfaceHeight: @(padH),
            (__bridge NSString *)kIOSurfaceBytesPerElement: @(4u),
            (__bridge NSString *)kIOSurfaceBytesPerRow: @(padBpr),
            (__bridge NSString *)kIOSurfaceAllocSize: @(padAlloc),
            (__bridge NSString *)kIOSurfacePixelFormat: @((uint32_t)'BGRA'),
        };
        IOSurfaceRef padSurf = IOSurfaceCreate((__bridge CFDictionaryRef)surfProps);
        assert(padSurf != nullptr);
        MTLTextureDescriptor *padTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:padW
                                                                                        height:padH
                                                                                     mipmapped:NO];
        padTd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> padTex = [dev newTextureWithDescriptor:padTd iosurface:padSurf plane:0];
        assert(padTex != nil);
        Ivar resIv = class_getInstanceVariable([padTex class], "_res");
        assert(resIv != nullptr);
        NmV2ResourceInfo padRes{};
        memcpy(&padRes, (const uint8_t *)(__bridge const void *)padTex + ivar_getOffset(resIv), sizeof(padRes));
        assert(padRes.size_bytes >= (uint64_t)padAlloc);
        CFRelease(padSurf);

        printf("PASS: test_r12_vfd_bindless_skip_and_draw_bundle_scissor_clamp\n");
    }
}


static void test_r13_compute_bindless_skip_and_async_gl_commit(id<MTLDevice> dev) {
    @autoreleasepool {
        id<MTLCommandQueue> q = [dev newCommandQueue];
        assert(q != nil);
        SEL setGlSel = NSSelectorFromString(@"setIsOpenGLQueue:");
        if ([q respondsToSelector:setGlSel]) {
            ((void (*)(id, SEL, BOOL))objc_msgSend)(q, setGlSel, YES);
        }
        id<MTLBuffer> buf0 = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf1 = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        assert(buf0 && buf1);

        // 1. Reflected compute kernel using only buffer slot 0 -> 4 KiB bindless slice (not 16 KiB!).
        id<MTLFunction> csFn = make_reflected_function(dev, @"test_r13_cs", MTLFunctionTypeKernel, YES, 0u, NO);
        const uint32_t used0 = 1u;
        set_ivar_bytes(csFn, "_usedBufSlotMask", &used0, sizeof(used0));
        set_ivar_bytes(csFn, "_uboSlotMask", &used0, sizeof(used0));
        NSError *err = nil;
        id<MTLComputePipelineState> cps = [dev newComputePipelineStateWithFunction:csFn error:&err];
        assert(cps != nil && err == nil);
        const uint32_t dpConstId = 0u;
        const uint32_t dpConstLen = 4u;
        set_ivar_bytes(cps, "_wgoffsetConstid", &dpConstId, sizeof(dpConstId));
        set_ivar_bytes(cps, "_constlenVec4s", &dpConstLen, sizeof(dpConstLen));

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:cps];
        [enc setBuffer:buf0 offset:0 atIndex:0];
        [enc setBuffer:buf1 offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        const uint64_t afterDisp1 = desc_arena_offset(cb);
        assert(afterDisp1 > 0ULL && afterDisp1 <= 256ULL && (afterDisp1 & 63ULL) == 0ULL);

        for (NSUInteger i = 0; i < 8; ++i) {
            [enc setComputePipelineState:cps];
            [enc setBuffer:buf0 offset:0 atIndex:0];
            [enc setBuffer:buf1 offset:(i * 64) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        const uint64_t afterDisp9 = desc_arena_offset(cb);
        assert(afterDisp9 == afterDisp1);

        [enc setBuffer:buf0 offset:64 atIndex:0];
        [enc dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        const uint64_t afterDisp10 = desc_arena_offset(cb);
        assert(afterDisp10 == afterDisp9 + afterDisp1);

        [enc endEncoding];
        [cb commit]; // Async OpenGL submit via _submitQueue

        // 2. Indirect -> direct dispatch must invalidate _hasLastDpWords (SS6_INDIRECT clobbers c[dpVec4]).
        id<MTLBuffer> indBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        assert(indBuf != nil);
        uint32_t *indW = (uint32_t *)indBuf.contents;
        indW[0] = 1u; indW[1] = 1u; indW[2] = 1u;
        id<MTLCommandBuffer> cbInd = [q commandBuffer];
        id<MTLComputeCommandEncoder> encInd = [cbInd computeCommandEncoder];
        [encInd setComputePipelineState:cps];
        [encInd setBuffer:buf0 offset:0 atIndex:0];
        [encInd dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        Ivar dpIv = class_getInstanceVariable([encInd class], "_hasLastDpWords");
        assert(dpIv != nullptr);
        BOOL hasDpAfterDirect = NO;
        memcpy(&hasDpAfterDirect, (const uint8_t *)(__bridge const void *)encInd + ivar_getOffset(dpIv), sizeof(hasDpAfterDirect));
        assert(hasDpAfterDirect == YES);
        [encInd dispatchThreadgroupsWithIndirectBuffer:indBuf indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        BOOL hasDpAfterInd = YES;
        memcpy(&hasDpAfterInd, (const uint8_t *)(__bridge const void *)encInd + ivar_getOffset(dpIv), sizeof(hasDpAfterInd));
        assert(hasDpAfterInd == NO);
        [encInd dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [encInd endEncoding];
        [cbInd commit];

        // 3. Managed NoCopy roots: overlapping Shared view AND partial-overlap two Managed roots
        //    must both demote _allViewsManaged to NO!
        const size_t pg = (size_t)getpagesize();
        void *mem = nullptr;
        assert(posix_memalign(&mem, pg, pg * 3u) == 0 && mem != nullptr);
        memset(mem, 0x5A, pg * 3u);
        id<MTLBuffer> mBufA = [dev newBufferWithBytesNoCopy:mem length:pg * 2u
                                                    options:MTLResourceStorageModeManaged deallocator:nil];
        assert(mBufA != nil);
        Ivar ncRootIv = class_getInstanceVariable([mBufA class], "_noCopyRoot");
        assert(ncRootIv != nullptr);
        id rootA = object_getIvar(mBufA, ncRootIv);
        assert(rootA != nil);
        Ivar managedIv = class_getInstanceVariable([rootA class], "_allViewsManaged");
        assert(managedIv != nullptr);
        BOOL mA = NO;
        memcpy(&mA, (const uint8_t *)(__bridge const void *)rootA + ivar_getOffset(managedIv), sizeof(mA));
        assert(mA == YES);

        id<MTLCommandBuffer> cb2 = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
        [enc2 setComputePipelineState:cps];
        [enc2 setBuffer:mBufA offset:0 atIndex:0];
        [enc2 dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc2 endEncoding];
        [cb2 commit];

        // Partial-overlap second Managed root [pg .. 3*pg) overlapping [0 .. 2*pg) -> BOTH demoted to NO!
        id<MTLBuffer> mBufB = [dev newBufferWithBytesNoCopy:(uint8_t *)mem + pg length:pg * 2u
                                                    options:MTLResourceStorageModeManaged deallocator:nil];
        assert(mBufB != nil);
        id rootB = object_getIvar(mBufB, ncRootIv);
        assert(rootB != nil);
        BOOL mA2 = YES, mB = YES;
        memcpy(&mA2, (const uint8_t *)(__bridge const void *)rootA + ivar_getOffset(managedIv), sizeof(mA2));
        memcpy(&mB, (const uint8_t *)(__bridge const void *)rootB + ivar_getOffset(managedIv), sizeof(mB));
        assert(mA2 == NO && mB == NO);

        [cb waitUntilCompleted];
        [cbInd waitUntilCompleted];
        [cb2 waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
        assert(cbInd.status == MTLCommandBufferStatusCompleted && cbInd.error == nil);
        assert(cb2.status == MTLCommandBufferStatusCompleted && cb2.error == nil);
        mBufB = nil;
        mBufA = nil;

        // 3b. Managed + overlapping Shared view on the SAME page must demote _allViewsManaged YES -> NO!
        void *memS = nullptr;
        assert(posix_memalign(&memS, pg, pg) == 0 && memS != nullptr);
        memset(memS, 0x3C, pg);
        id<MTLBuffer> mBufS = [dev newBufferWithBytesNoCopy:memS length:pg
                                                    options:MTLResourceStorageModeManaged deallocator:nil];
        assert(mBufS != nil);
        id rootS = object_getIvar(mBufS, ncRootIv);
        assert(rootS != nil);
        BOOL mS1 = NO;
        memcpy(&mS1, (const uint8_t *)(__bridge const void *)rootS + ivar_getOffset(managedIv), sizeof(mS1));
        assert(mS1 == YES);
        id<MTLBuffer> shBuf = [dev newBufferWithBytesNoCopy:memS length:pg
                                                    options:MTLResourceStorageModeShared deallocator:nil];
        assert(shBuf != nil);
        BOOL mS2 = YES;
        memcpy(&mS2, (const uint8_t *)(__bridge const void *)rootS + ivar_getOffset(managedIv), sizeof(mS2));
        assert(mS2 == NO);
        shBuf = nil;
        mBufS = nil;
        free(memS);
        free(mem);
        printf("PASS: test_r13_compute_bindless_skip_and_async_gl_commit\n");
    }
}


static void get_ivar_bytes(id obj, const char *ivarName, void *outVal, size_t len) {
    Ivar iv = class_getInstanceVariable(object_getClass(obj), ivarName);
    assert(iv != nullptr);
    memcpy(outVal, (const uint8_t *)(__bridge const void *)obj + ivar_getOffset(iv), len);
}

extern "C" int32_t nm_v2_host_test_copy_last_frozen_batch(
    NmV2Device *dev, uint8_t *out_buf, size_t buf_cap, size_t *out_len, uint64_t *out_as_gen);

static void test_r14_batched_indexed_draws_did_modify_and_async_gl_flush(id<MTLDevice> dev) {
    @autoreleasepool {
        // 1. Batched pure indexed draws (> 64 consecutive draws on same NoCopy Managed IB):
        //    must flush cleanly at 64 + remainder on endEncoding, coalesce read accesses into 1
        //    entry, and preserve exact DrawIndexedPrimitives count in the frozen batch.
        void *ibPages = nullptr;
        assert(posix_memalign(&ibPages, 16384, 32768) == 0 && ibPages != nullptr);
        memset(ibPages, 0, 32768);
        id<MTLBuffer> ib = [dev newBufferWithBytesNoCopy:ibPages
                                                  length:32768
                                                 options:MTLResourceStorageModeManaged
                                             deallocator:^(void *ptr, NSUInteger len) {
                                                 (void)len;
                                                 free(ptr);
                                             }];
        assert(ib != nil);

        // Verify R14-3 `didModifyRange:` fast-path preconditions on fresh Managed NoCopy buffer.
        Ivar ncIvar = class_getInstanceVariable(object_getClass(ib), "_noCopyRoot");
        assert(ncIvar != nullptr);
        id rootObj = object_getIvar(ib, ncIvar);
        assert(rootObj != nil);
        bool managedAtomic = false;
        bool everWritten = true;
        get_ivar_bytes(rootObj, "_allViewsManagedAtomic", &managedAtomic, sizeof(managedAtomic));
        get_ivar_bytes(rootObj, "_everGpuWritten", &everWritten, sizeof(everWritten));
        assert(managedAtomic == true);
        assert(everWritten == false);
        [ib didModifyRange:NSMakeRange(0, 4096)];

        id<MTLCommandQueue> q = [dev newCommandQueue];
        assert(q != nil);
        BOOL glFlag = YES;
        set_ivar_bytes(q, "_isOpenGLQueue", &glFlag, sizeof(glFlag));

        id<MTLTexture> rt = make_private_rgba8_64(dev);
        id<MTLFunction> vs = make_reflected_function(dev, @"test_r14_vs", MTLFunctionTypeVertex, YES, 0u, NO);
        id<MTLFunction> fs = make_reflected_function(dev, @"test_r14_fs", MTLFunctionTypeFragment, YES,
                                                     NM_A740_SLOT_SAMPLER_BASE, YES);
        id<MTLRenderPipelineState> p = make_reflected_pipeline(dev, vs, fs);
        assert(rt && p);

        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;

        // Encode 70 consecutive pure indexed draws (1 initial + 64 batch flush + 5 remainder on endEncoding).
        id<MTLCommandBuffer> cb1 = [q commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb1 renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:p];
        [enc setViewport:(MTLViewport){ 0.0, 0.0, 64.0, 64.0, 0.0, 1.0 }];
        for (NSUInteger i = 0; i < 70; ++i) {
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                            indexCount:6
                             indexType:MTLIndexTypeUInt16
                           indexBuffer:ib
                     indexBufferOffset:(i * 12)
                         instanceCount:1
                            baseVertex:(NSInteger)(i * 4)
                          baseInstance:0];
        }
        [enc endEncoding];

        // Verify R14-2: exact 70 NM_CMD_DRAW_INDEXED_PRIMITIVES records landed in frozen batch
        // AND all 70 IB subrange reads coalesced to a single direct-access record!
        SEL commitWaitSel = sel_registerName("commitAndWaitUntilSubmitted");
        assert(((BOOL (*)(id, SEL))objc_msgSend)(cb1, commitWaitSel) == YES);
        [cb1 waitUntilCompleted];
        assert([cb1 status] == MTLCommandBufferStatusCompleted);
        {
            NmV2Device *rawDev = nullptr;
            Ivar bbIvar = class_getInstanceVariable(object_getClass(ib), "_backendBox");
            assert(bbIvar != nullptr);
            id bbObj = object_getIvar(ib, bbIvar);
            assert(bbObj != nil);
            get_ivar_bytes(bbObj, "_dev", &rawDev, sizeof(rawDev));
            assert(rawDev != nullptr);
            std::vector<uint8_t> batchBuf(262144);
            size_t batchLen = 0;
            uint64_t batchGen = 0;
            assert(nm_v2_host_test_copy_last_frozen_batch(
                       rawDev, batchBuf.data(), batchBuf.size(), &batchLen, &batchGen) == NM_V2_OK);
            assert(batchLen >= sizeof(NmCommandBatchHeader));
            const auto *hdr = reinterpret_cast<const NmCommandBatchHeader *>(batchBuf.data());
            const auto *cmds = reinterpret_cast<const NmCommandRecord *>(batchBuf.data() + hdr->commands_offset);
            uint32_t indexedDraws = 0u;
            for (uint32_t ci = 0; ci < hdr->command_count; ++ci) {
                if (cmds[ci].opcode == NM_CMD_DRAW_INDEXED_PRIMITIVES) ++indexedDraws;
            }
            assert(indexedDraws == 70u);
        }

        // Verify R14-2 gap safety: on an IOSurface-marked IB, non-adjacent draws [0,12) and [24,36)
        // must NOT widen `_lastRecordedReadIb` across the unrecorded [12,24) gap!
        {
            id<MTLBuffer> gapIb = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
            assert(gapIb != nil);
            // Populate synthetic IOSurface _physRange so gap-coalescing is disabled just like real IOSurface IB.
            struct FakePhysRange {
                uint32_t iosurfaceId;
                uint64_t fallbackSurfPtr;
                uint64_t cpuBaseAddr;
                uint64_t relOffset;
                uint64_t byteExtent;
                uint64_t vmObjectId;
                uint64_t vmObjectOffset;
            } pr{};
            pr.iosurfaceId = 0x1234u;
            pr.relOffset = 0ULL;
            pr.byteExtent = 4096ULL;
            set_ivar_bytes(gapIb, "_physRange", &pr, sizeof(pr));

            id<MTLCommandBuffer> cbGap = [q commandBuffer];
            id<MTLRenderCommandEncoder> encGap = [cbGap renderCommandEncoderWithDescriptor:rp];
            [encGap setRenderPipelineState:p];
            [encGap drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16
                              indexBuffer:gapIb indexBufferOffset:0 instanceCount:1 baseVertex:0 baseInstance:0];
            [encGap drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16
                              indexBuffer:gapIb indexBufferOffset:24 instanceCount:1 baseVertex:0 baseInstance:0];
            uint64_t cachedOff = 999ULL, cachedEnd = 999ULL;
            get_ivar_bytes(encGap, "_lastRecordedReadIbOff", &cachedOff, sizeof(cachedOff));
            get_ivar_bytes(encGap, "_lastRecordedReadIbEnd", &cachedEnd, sizeof(cachedEnd));
            // Must replace with [24, 36), NOT widen to [0, 36)!
            assert(cachedOff == 24ULL && cachedEnd == 36ULL);
            [encGap drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16
                              indexBuffer:gapIb indexBufferOffset:12 instanceCount:1 baseVertex:0 baseInstance:0];
            get_ivar_bytes(encGap, "_lastRecordedReadIbOff", &cachedOff, sizeof(cachedOff));
            get_ivar_bytes(encGap, "_lastRecordedReadIbEnd", &cachedEnd, sizeof(cachedEnd));
            // [12, 24) is contiguous with [24, 36) -> cleanly merges to [12, 36).
            assert(cachedOff == 12ULL && cachedEnd == 36ULL);
            [encGap endEncoding];
            // Clear synthetic _physRange before teardown so mock registry sees clean owned buffer.
            FakePhysRange zeroPr{};
            set_ivar_bytes(gapIb, "_physRange", &zeroPr, sizeof(zeroPr));
            assert(((BOOL (*)(id, SEL))objc_msgSend)(cbGap, commitWaitSel) == YES);
            [cbGap waitUntilCompleted];
            assert([cbGap status] == MTLCommandBufferStatusCompleted);
        }

        // Verify R14-2 gap safety on a real non-IOSurface NoCopy buffer after a write to [0,12):
        // Draw 1 reads [0,12) (matches write entry), Draw 2 reads [24,36) (must NOT widen over [12,24)!).
        {
            void *wPages = nullptr;
            assert(posix_memalign(&wPages, 16384, 16384) == 0 && wPages != nullptr);
            memset(wPages, 0, 16384);
            id<MTLBuffer> wIb = [dev newBufferWithBytesNoCopy:wPages
                                                       length:16384
                                                      options:MTLResourceStorageModeManaged
                                                  deallocator:^(void *ptr, NSUInteger len) {
                                                      (void)len;
                                                      free(ptr);
                                                  }];
            assert(wIb != nil);
            id<MTLCommandBuffer> cbW2 = [q commandBuffer];
            id<MTLBlitCommandEncoder> bl2 = [cbW2 blitCommandEncoder];
            [bl2 fillBuffer:wIb range:NSMakeRange(0, 12) value:0x11];
            [bl2 endEncoding];
            id<MTLRenderCommandEncoder> encW2 = [cbW2 renderCommandEncoderWithDescriptor:rp];
            [encW2 setRenderPipelineState:p];
            [encW2 drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16
                             indexBuffer:wIb indexBufferOffset:0 instanceCount:1 baseVertex:0 baseInstance:0];
            [encW2 drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16
                             indexBuffer:wIb indexBufferOffset:24 instanceCount:1 baseVertex:0 baseInstance:0];
            uint64_t off2 = 999ULL, end2 = 999ULL;
            get_ivar_bytes(encW2, "_lastRecordedReadIbOff", &off2, sizeof(off2));
            get_ivar_bytes(encW2, "_lastRecordedReadIbEnd", &end2, sizeof(end2));
            assert(off2 == 24ULL && end2 == 36ULL);
            [encW2 drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16
                             indexBuffer:wIb indexBufferOffset:12 instanceCount:1 baseVertex:0 baseInstance:0];
            get_ivar_bytes(encW2, "_lastRecordedReadIbOff", &off2, sizeof(off2));
            get_ivar_bytes(encW2, "_lastRecordedReadIbEnd", &end2, sizeof(end2));
            assert(off2 == 12ULL && end2 == 36ULL);
            [encW2 endEncoding];
            assert(((BOOL (*)(id, SEL))objc_msgSend)(cbW2, commitWaitSel) == YES);
            [cbW2 waitUntilCompleted];
            assert([cbW2 status] == MTLCommandBufferStatusCompleted);
        }

        // Verify R14-3: `useResidencySet:` conservatively latches `_everGpuWritten = true` on Managed NoCopy buffers!
        {
            void *rsPages = nullptr;
            assert(posix_memalign(&rsPages, 16384, 16384) == 0 && rsPages != nullptr);
            memset(rsPages, 0, 16384);
            id<MTLBuffer> rsBuf = [dev newBufferWithBytesNoCopy:rsPages
                                                         length:16384
                                                        options:MTLResourceStorageModeManaged
                                                    deallocator:^(void *ptr, NSUInteger len) {
                                                        (void)len;
                                                        free(ptr);
                                                    }];
            assert(rsBuf != nil);
            id rsRoot = object_getIvar(rsBuf, ncIvar);
            assert(rsRoot != nil);
            bool rsEverWritten = true;
            get_ivar_bytes(rsRoot, "_everGpuWritten", &rsEverWritten, sizeof(rsEverWritten));
            assert(rsEverWritten == false);
            MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
            rsd.initialCapacity = 4;
            NSError *rsErr = nil;
            id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&rsErr];
            assert(rset != nil && rsErr == nil);
            [rset addAllocation:rsBuf];
            [rset commit];
            id<MTLCommandBuffer> cbRs = [q commandBuffer];
            [cbRs useResidencySet:rset];
            get_ivar_bytes(rsRoot, "_everGpuWritten", &rsEverWritten, sizeof(rsEverWritten));
            assert(rsEverWritten == true);
            [cbRs commit];
            [cbRs waitUntilCompleted];
            assert([cbRs status] == MTLCommandBufferStatusCompleted);
        }

        // 2. Verify GPU write to Managed NoCopy buffer latches `_everGpuWritten = true` so
        //    subsequent `didModifyRange:` drops cleanly to the full slow path.
        id<MTLCommandBuffer> cbW = [q commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cbW blitCommandEncoder];
        [blit fillBuffer:ib range:NSMakeRange(0, 64) value:0x5A];
        [blit endEncoding];
        get_ivar_bytes(rootObj, "_everGpuWritten", &everWritten, sizeof(everWritten));
        assert(everWritten == true);
        [cbW commit];
        [cbW waitUntilCompleted];
        assert([cbW status] == MTLCommandBufferStatusCompleted);
        [ib didModifyRange:NSMakeRange(0, 64)];

        // 3. Verify `newLinearTextureWithDescriptor:` on a fresh Managed NoCopy buffer also
        //    conservatively latches `_everGpuWritten = true`.
        void *linPages = nullptr;
        assert(posix_memalign(&linPages, 16384, 16384) == 0 && linPages != nullptr);
        memset(linPages, 0, 16384);
        id<MTLBuffer> linBuf = [dev newBufferWithBytesNoCopy:linPages
                                                      length:16384
                                                     options:MTLResourceStorageModeManaged
                                                 deallocator:^(void *ptr, NSUInteger len) {
                                                     (void)len;
                                                     free(ptr);
                                                 }];
        assert(linBuf != nil);
        id linRoot = object_getIvar(linBuf, ncIvar);
        assert(linRoot != nil);
        everWritten = true;
        get_ivar_bytes(linRoot, "_everGpuWritten", &everWritten, sizeof(everWritten));
        assert(everWritten == false);
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                      width:16
                                                                                     height:16
                                                                                  mipmapped:NO];
        td.storageMode = MTLStorageModeManaged;
        id<MTLTexture> linTex = [linBuf newTextureWithDescriptor:td offset:0 bytesPerRow:64];
        assert(linTex != nil);
        get_ivar_bytes(linRoot, "_everGpuWritten", &everWritten, sizeof(everWritten));
        assert(everWritten == true);

        printf("PASS: test_r14_batched_indexed_draws_did_modify_and_async_gl_flush\n");
    }
}

static void test_r15_64b_bindless_local_arena_and_compute_bundle(id<MTLDevice> dev) {
    @autoreleasepool {
        id<MTLCommandQueue> q = [dev newCommandQueue];
        assert(q != nil);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        assert(cb != nil);

        // 1. Verify 64B bindless descriptor arena slicing + adaptive local sub-bump refill (4 KiB -> 16 KiB).
        SEL descSel = NSSelectorFromString(@"_allocDescArenaSliceBytes:outOffset:");
        assert([cb respondsToSelector:descSel]);
        auto allocDesc = (id (*)(id, SEL, size_t, uint64_t *))objc_msgSend;
        uint64_t off0 = 123, off1 = 123, off2 = 123;
        id chunk0 = allocDesc(cb, descSel, 192u, &off0);
        id chunk1 = allocDesc(cb, descSel, 192u, &off1);
        id chunk2 = allocDesc(cb, descSel, 256u, &off2);
        assert(chunk0 != nil && chunk1 == chunk0 && chunk2 == chunk0);
        assert((off0 & 63ULL) == 0ULL);
        assert(off1 == off0 + 192ULL);
        assert(off2 == off1 + 192ULL);

        // Push past the initial 4 KiB local block to verify seamless refill into the 16 KiB block.
        uint64_t prevOff = off2;
        for (int i = 0; i < 40; ++i) {
            uint64_t curOff = 0ULL;
            id c = allocDesc(cb, descSel, 256u, &curOff);
            assert(c != nil);
            assert((curOff & 63ULL) == 0ULL);
            if (c == chunk0) {
                assert(curOff >= prevOff + 256ULL);
            }
            prevOff = curOff;
        }

        // 2. Verify data arena local sub-bump preserves distinct payloads across 100 rapid 64B slices.
        SEL dataSel = NSSelectorFromString(@"_allocDataArenaSlice:byteLen:allocBytes:outOffset:");
        assert([cb respondsToSelector:dataSel]);
        auto allocData = (id (*)(id, SEL, const void *, size_t, size_t, uint64_t *))objc_msgSend;
        uint64_t dOffPrev = 0ULL;
        id dChunkPrev = nil;
        for (uint32_t i = 0; i < 100; ++i) {
            uint32_t pat[4] = {0xCAFE0000u | i, i * 3u, i ^ 0x55AAu, ~i};
            uint64_t dOff = 0ULL;
            id dc = allocData(cb, dataSel, pat, sizeof(pat), 64u, &dOff);
            assert(dc != nil);
            assert((dOff & 63ULL) == 0ULL);
            if (dChunkPrev && dc == dChunkPrev) {
                assert(dOff >= dOffPrev + 64ULL);
            }
            dChunkPrev = dc;
            dOffPrev = dOff;
        }

        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);

        // 3. Verify Managed NoCopy buffer root commits cleanly with reserved=1 flag (no hang/error).
        void *mem = nullptr;
        assert(posix_memalign(&mem, 4096, 8192) == 0 && mem != nullptr);
        memset(mem, 0x33, 8192);
        id<MTLBuffer> mbuf = [dev newBufferWithBytesNoCopy:mem
                                                    length:8192
                                                   options:MTLResourceStorageModeManaged
                                               deallocator:^(void *ptr, NSUInteger len) {
            (void)len;
            free(ptr);
        }];
        assert(mbuf != nil);
        id<MTLCommandBuffer> cb2 = [q commandBuffer];
        [cb2 commit];
        [cb2 waitUntilCompleted];
        assert(cb2.status == MTLCommandBufferStatusCompleted);

        printf("PASS: test_r15_64b_bindless_local_arena_and_compute_bundle\n");
    }
}

static void test_occlusion_query_validation_dedup_batching_and_lazy_scratch(id<MTLDevice> dev) {
    @autoreleasepool {
        id<MTLCommandQueue> q = [dev newCommandQueue];
        assert(q != nil);
        id<MTLTexture> rt = make_private_rgba8_64(dev);
        id<MTLFunction> vs = make_reflected_function(dev, @"test_oq_vs", MTLFunctionTypeVertex, YES, 0u, NO);
        id<MTLFunction> fs = make_reflected_function(dev, @"test_oq_fs", MTLFunctionTypeFragment, YES,
                                                     NM_A740_SLOT_SAMPLER_BASE, YES);
        id<MTLRenderPipelineState> p = make_reflected_pipeline(dev, vs, fs);
        assert(rt && p);

        void *ibPages = nullptr;
        assert(posix_memalign(&ibPages, 16384, 4096) == 0 && ibPages != nullptr);
        memset(ibPages, 0, 4096);
        id<MTLBuffer> ib = [dev newBufferWithBytesNoCopy:ibPages
                                                  length:4096
                                                 options:MTLResourceStorageModeShared
                                             deallocator:^(void *ptr, NSUInteger len) {
                                                 (void)len;
                                                 free(ptr);
                                             }];
        assert(ib != nil);

        NmV2Device *rawDev = nullptr;
        {
            Ivar bbIvar = class_getInstanceVariable(object_getClass(ib), "_backendBox");
            assert(bbIvar != nullptr);
            id bbObj = object_getIvar(ib, bbIvar);
            assert(bbObj != nil);
            get_ivar_bytes(bbObj, "_dev", &rawDev, sizeof(rawDev));
            assert(rawDev != nullptr);
        }

        auto checkBatchOq = [&](uint32_t expectedVisCmds,
                                const uint64_t expectedModes[],
                                const uint64_t expectedOffsets[],
                                uint32_t expectedDraws,
                                BOOL expectNonZeroVisVa,
                                BOOL expectAccumFlag) {
            std::vector<uint8_t> batchBuf(262144);
            size_t batchLen = 0;
            uint64_t batchGen = 0;
            assert(nm_v2_host_test_copy_last_frozen_batch(
                       rawDev, batchBuf.data(), batchBuf.size(), &batchLen, &batchGen) == NM_V2_OK);
            assert(batchLen >= sizeof(NmCommandBatchHeader));
            const auto *hdr = reinterpret_cast<const NmCommandBatchHeader *>(batchBuf.data());
            const auto *cmds = reinterpret_cast<const NmCommandRecord *>(batchBuf.data() + hdr->commands_offset);
            uint32_t visCount = 0u;
            uint32_t drawCount = 0u;
            bool sawBeginPass = false;
            for (uint32_t ci = 0; ci < hdr->command_count; ++ci) {
                if (cmds[ci].opcode == NM_CMD_BEGIN_PASS) {
                    sawBeginPass = true;
                    if (expectNonZeroVisVa) {
                        assert(cmds[ci].inline_args[3] != 0ULL);
                        assert(cmds[ci].inline_args[4] >= 8ULL);
                    } else {
                        assert(cmds[ci].inline_args[3] == 0ULL);
                        assert(cmds[ci].inline_args[4] == 0ULL);
                    }
                    const BOOL hasAccum = (cmds[ci].inline_args[2] & NM_BEGIN_PASS_FLAG_VISIBILITY_ACCUMULATE) != 0ULL;
                    assert(hasAccum == expectAccumFlag);
                } else if (cmds[ci].opcode == NM_CMD_SET_VISIBILITY_RESULT) {
                    assert(visCount < expectedVisCmds);
                    assert(cmds[ci].inline_args[0] == expectedModes[visCount]);
                    assert(cmds[ci].inline_args[1] == expectedOffsets[visCount]);
                    ++visCount;
                } else if (cmds[ci].opcode == NM_CMD_DRAW_INDEXED_PRIMITIVES) {
                    ++drawCount;
                }
            }
            assert(sawBeginPass);
            assert(visCount == expectedVisCmds);
            assert(drawCount == expectedDraws);
        };

        // 1. Zero-overhead baseline: pass without visibilityResultBuffer leaves _oqScratchBo nil and emits 0 OQ cmds.
        {
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = rt;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            assert(enc != nil);
            [enc setRenderPipelineState:p];
            [enc setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:123];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16
                           indexBuffer:ib indexBufferOffset:0 instanceCount:1 baseVertex:0 baseInstance:0];
            [enc endEncoding];

            Ivar oqIvar = class_getInstanceVariable(object_getClass(cb), "_oqScratchBo");
            assert(oqIvar != nullptr);
            assert(object_getIvar(cb, oqIvar) == nil);

            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted);
            checkBatchOq(0u, nullptr, nullptr, 1u, NO, NO);
        }

        // 2. Reject invalid visibilityResultBuffer (< 8 bytes).
        {
            id<MTLBuffer> tinyBuf = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
            assert(tinyBuf != nil);
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = rt;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            rp.visibilityResultBuffer = tinyBuf;

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            assert(enc == nil);
            assert(cb.error != nil);
        }

        // 3. Reject invalid mode/offset calls (missing buffer, unaligned offset, OOB offset).
        {
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = rt;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLCommandBuffer> cbNoBuf = [q commandBuffer];
            id<MTLRenderCommandEncoder> encNoBuf = [cbNoBuf renderCommandEncoderWithDescriptor:rp];
            [encNoBuf setVisibilityResultMode:MTLVisibilityResultModeBoolean offset:0];
            [encNoBuf endEncoding];
            assert(cbNoBuf.error != nil);

            id<MTLBuffer> visBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
            rp.visibilityResultBuffer = visBuf;

            id<MTLCommandBuffer> cbUnaligned = [q commandBuffer];
            id<MTLRenderCommandEncoder> encUnaligned = [cbUnaligned renderCommandEncoderWithDescriptor:rp];
            [encUnaligned setVisibilityResultMode:MTLVisibilityResultModeCounting offset:4];
            [encUnaligned endEncoding];
            assert(cbUnaligned.error != nil);

            id<MTLCommandBuffer> cbOob = [q commandBuffer];
            id<MTLRenderCommandEncoder> encOob = [cbOob renderCommandEncoderWithDescriptor:rp];
            [encOob setVisibilityResultMode:MTLVisibilityResultModeBoolean offset:64];
            [encOob endEncoding];
            assert(cbOob.error != nil);
        }

        // 4. Deduplication, _pendingIndexedDraws batching, lazy scratch reuse across passes, and endEncoding auto-close.
        {
            id<MTLBuffer> visBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
            assert(visBuf != nil);
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = rt;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            rp.visibilityResultBuffer = visBuf;

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLRenderCommandEncoder> enc1 = [cb renderCommandEncoderWithDescriptor:rp];
            assert(enc1 != nil);
            Ivar oqIvar = class_getInstanceVariable(object_getClass(cb), "_oqScratchBo");
            assert(oqIvar != nullptr);
            id scratch1 = object_getIvar(cb, oqIvar);
            assert(scratch1 != nil);

            [enc1 setRenderPipelineState:p];
            [enc1 setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0];
            [enc1 setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0]; // deduped!
            for (NSUInteger i = 0; i < 3; ++i) {
                [enc1 drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16
                                indexBuffer:ib indexBufferOffset:(i * 8) instanceCount:1 baseVertex:0 baseInstance:0];
            }
            [enc1 setVisibilityResultMode:MTLVisibilityResultModeBoolean offset:8];
            [enc1 drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16
                            indexBuffer:ib indexBufferOffset:24 instanceCount:1 baseVertex:0 baseInstance:0];
            [enc1 endEncoding]; // auto-closes Boolean -> Disabled!

            // Second pass on same CB reuses the same lazy _oqScratchBo.
            id<MTLRenderCommandEncoder> enc2 = [cb renderCommandEncoderWithDescriptor:rp];
            assert(enc2 != nil);
            assert(object_getIvar(cb, oqIvar) == scratch1);
            [enc2 setRenderPipelineState:p];
            [enc2 setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0]; // deduped!
            [enc2 endEncoding];

            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted);

            // Note: checkBatchOq checks the last BEGIN_PASS in the frozen batch (pass 2) and total cmds;
            // let's also verify pass 1's 3 OQ commands via a single-pass CB below.
        }

        {
            id<MTLBuffer> visBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = rt;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            rp.visibilityResultBuffer = visBuf;

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            [enc setRenderPipelineState:p];
            [enc setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0];
            [enc setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0];
            for (NSUInteger i = 0; i < 3; ++i) {
                [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16
                               indexBuffer:ib indexBufferOffset:(i * 8) instanceCount:1 baseVertex:0 baseInstance:0];
            }
            [enc setVisibilityResultMode:MTLVisibilityResultModeBoolean offset:8];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16
                           indexBuffer:ib indexBufferOffset:24 instanceCount:1 baseVertex:0 baseInstance:0];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted);

            const uint64_t modes[3] = {NM_VISIBILITY_RESULT_COUNTING, NM_VISIBILITY_RESULT_BOOLEAN, NM_VISIBILITY_RESULT_DISABLED};
            const uint64_t offs[3] = {0ULL, 8ULL, 0ULL};
            checkBatchOq(3u, modes, offs, 4u, YES, NO);
        }

        // 5. Parallel render encoder sub-encoder reset (_resetSubEncoderState) + Accumulate visibilityResultType.
        {
            id<MTLBuffer> visBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = rt;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            rp.visibilityResultBuffer = visBuf;
            BOOL expectedAccum = NO;
            SEL setVisTypeSel = sel_registerName("setVisibilityResultType:");
            if ([rp respondsToSelector:setVisTypeSel]) {
                ((void (*)(id, SEL, NSUInteger))objc_msgSend)(rp, setVisTypeSel, 1u);
                expectedAccum = YES;
            }

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLParallelRenderCommandEncoder> penc = [cb parallelRenderCommandEncoderWithDescriptor:rp];
            assert(penc != nil);
            id<MTLRenderCommandEncoder> sub1 = [penc renderCommandEncoder];
            [sub1 setRenderPipelineState:p];
            [sub1 setVisibilityResultMode:MTLVisibilityResultModeCounting offset:16];
            [sub1 drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16
                            indexBuffer:ib indexBufferOffset:0 instanceCount:1 baseVertex:0 baseInstance:0];
            [sub1 endEncoding];

            id<MTLRenderCommandEncoder> sub2 = [penc renderCommandEncoder];
            [sub2 setRenderPipelineState:p];
            [sub2 setVisibilityResultMode:MTLVisibilityResultModeBoolean offset:24];
            [sub2 drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16
                            indexBuffer:ib indexBufferOffset:0 instanceCount:1 baseVertex:0 baseInstance:0];
            [sub2 endEncoding];
            [penc endEncoding];

            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted);

            const uint64_t modes[4] = {
                NM_VISIBILITY_RESULT_COUNTING, NM_VISIBILITY_RESULT_DISABLED,
                NM_VISIBILITY_RESULT_BOOLEAN, NM_VISIBILITY_RESULT_DISABLED
            };
            const uint64_t offs[4] = {16ULL, 0ULL, 24ULL, 0ULL};
            checkBatchOq(4u, modes, offs, 2u, YES, expectedAccum);
        }

        printf("PASS: test_occlusion_query_validation_dedup_batching_and_lazy_scratch\n");
    }
}

// Regression test for WindowServer AirPlay virtual display SIGABRT:
// When a 64B-aligned IOSurface is first imported with strict RO usage (ShaderRead = 0x1, mapped
// coherent WB-IS in the process VM) and while that RO texture is still active a second caller
// imports the SAME IOSurface with RW usage (ShaderRead | RenderTarget = 0x5, requiring NC-OS),
// the kernel VM forbids conflicting aliasClass mappings (BO_MAP kIOReturnBadArgument).
// NativeAdrenoMetalV2 must transparently fall back to owned RW shadow backing (never nil) while
// the active RO root lives, mark the IOSurfaceID RW-seen so the RO root destroys immediately on
// release (skipping the 5s idle LRU), and promote subsequent RO+RW pairs to zero-copy direct RW.
static void test_iosurface_active_ro_then_rw_shadow_fallback(id<MTLDevice> dev) {
    const NSUInteger w = 256;
    const NSUInteger h = 64;
    const NSUInteger bpr = w * 4; // 1024 B (64B-aligned, like WindowServer 2252x1440 stride=9216)
    NSDictionary *props = @{
        (id)kIOSurfaceWidth: @(w),
        (id)kIOSurfaceHeight: @(h),
        (id)kIOSurfaceBytesPerElement: @(4),
        (id)kIOSurfaceBytesPerRow: @(bpr),
        (id)kIOSurfaceAllocSize: @(bpr * h),
        (id)kIOSurfacePixelFormat: @((uint32_t)'BGRA'),
        (id)kIOSurfaceIsGlobal: @YES,
    };
    IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    assert(surf != nullptr);

    MTLTextureDescriptor *roDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:w
                                                                                     height:h
                                                                                  mipmapped:NO];
    roDesc.usage = MTLTextureUsageShaderRead;
    roDesc.storageMode = MTLStorageModeShared;

    MTLTextureDescriptor *rwDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:w
                                                                                     height:h
                                                                                  mipmapped:NO];
    rwDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    rwDesc.storageMode = MTLStorageModeShared;

    id<MTLCommandQueue> q = [dev newCommandQueue];
    assert(q != nil);

    @autoreleasepool {
        // 1. Active RO import first (direct WB-IS).
        id<MTLTexture> roTex = [dev newTextureWithDescriptor:roDesc iosurface:surf plane:0];
        assert(roTex != nil);
        BOOL isShadow = YES, isRo = NO;
        uint64_t roTok = 0;
        assert(nm_v2_host_test_texture_backing_info(roTex, &isShadow, &isRo, &roTok));
        assert(!isShadow && isRo && roTok != 0);

        // 2. Concurrent RW import on the exact same IOSurface while roTex is still live!
        //    Must succeed via owned RW shadow fallback instead of returning nil (WindowServer SIGABRT).
        id<MTLTexture> rwTex = [dev newTextureWithDescriptor:rwDesc iosurface:surf plane:0];
        assert(rwTex != nil);
        assert(rwTex.iosurface == surf);
        assert(rwTex.width == w && rwTex.height == h);
        uint64_t rwTok = 0;
        assert(nm_v2_host_test_texture_backing_info(rwTex, &isShadow, &isRo, &rwTok));
        assert(isShadow && !isRo && rwTok != 0 && rwTok != roTok);

        // 2b. While roTex is STILL live (and surf's IOSurfaceID is now in _rwSeenIoSurfaceIds),
        //     another RO import must keep compatible RO access (never self-conflict into nil).
        id<MTLTexture> roTexMid = [dev newTextureWithDescriptor:roDesc iosurface:surf plane:0];
        assert(roTexMid != nil);
        uint64_t midTok = 0;
        assert(nm_v2_host_test_texture_backing_info(roTexMid, &isShadow, &isRo, &midTok));
        assert(!isShadow && isRo && midTok == roTok);

        // 3. Submit a render pass clearing rwTex + verify command buffer completes cleanly.
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rwTex;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        assert(enc != nil);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);

        roTexMid = nil;
        roTex = nil;
        rwTex = nil;
    }

    // 4. After all release, the surface is in _rwSeenIoSurfaceIds: a fresh RO import must map
    //    RW directly so a concurrent RW import reuses the exact same zero-copy direct RW root.
    @autoreleasepool {
        id<MTLTexture> roTex2 = [dev newTextureWithDescriptor:roDesc iosurface:surf plane:0];
        assert(roTex2 != nil);
        BOOL isShadow2 = YES, isRo2 = YES;
        uint64_t tok2 = 0;
        assert(nm_v2_host_test_texture_backing_info(roTex2, &isShadow2, &isRo2, &tok2));
        assert(!isShadow2 && !isRo2 && tok2 != 0);

        id<MTLTexture> rwTex2 = [dev newTextureWithDescriptor:rwDesc iosurface:surf plane:0];
        assert(rwTex2 != nil);
        BOOL isShadow3 = YES, isRo3 = YES;
        uint64_t tok3 = 0;
        assert(nm_v2_host_test_texture_backing_info(rwTex2, &isShadow3, &isRo3, &tok3));
        assert(!isShadow3 && !isRo3 && tok3 == tok2);
        roTex2 = nil;
        rwTex2 = nil;
    }

    CFRelease(surf);

    // 5. SkyLight UtilityDisplayController::clear_to_black + WS::Displays::CASurface::metal_texture
    //    combinations: WSIOSurfaceCreateWithFormatDisplayable omits explicit kIOSurfaceBytesPerRow
    //    and CASurface::metal_texture always passes usage = ShaderRead | RenderTarget (5), mipmapped=NO.
    //    Verify all SkyLight-displayable Metal formats including AirPlay 2252x1440 & 1x1 blanking surfaces.
    struct {
        const char *name;
        uint32_t fourcc;
        NSUInteger bpe;
        MTLPixelFormat mtlFmt;
    } wsCases[] = {
        {"BGRA", 'BGRA', 4, MTLPixelFormatBGRA8Unorm},
        {"l10r", 'l10r', 4, MTLPixelFormatBGR10A2Unorm},
        {"R10k", 'R10k', 4, MTLPixelFormatRGB10A2Unorm},
        {"l64r", 'l64r', 8, MTLPixelFormatRGBA16Unorm},
        {"RGhA", 'RGhA', 8, MTLPixelFormatRGBA16Float},
    };
    const NSUInteger dims[][2] = {{2252, 1440}, {1, 1}};
    for (const auto &c : wsCases) {
        for (const auto &dim : dims) {
            NSDictionary *wsProps = @{
                (id)kIOSurfaceWidth: @(dim[0]),
                (id)kIOSurfaceHeight: @(dim[1]),
                (id)kIOSurfaceBytesPerElement: @(c.bpe),
                (id)kIOSurfacePixelFormat: @(c.fourcc),
                (id)kIOSurfaceIsGlobal: @YES,
            };
            IOSurfaceRef srcSurf = IOSurfaceCreate((__bridge CFDictionaryRef)wsProps);
            IOSurfaceRef dstSurf = IOSurfaceCreate((__bridge CFDictionaryRef)wsProps);
            assert(srcSurf != nullptr && dstSurf != nullptr);

            MTLTextureDescriptor *caDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:c.mtlFmt
                                                                                              width:dim[0]
                                                                                             height:dim[1]
                                                                                          mipmapped:NO];
            caDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget; // exact CASurface usage=5

            MTLTextureDescriptor *compRoDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:c.mtlFmt
                                                                                                  width:dim[0]
                                                                                                 height:dim[1]
                                                                                              mipmapped:NO];
            compRoDesc.usage = MTLTextureUsageShaderRead;

            @autoreleasepool {
                // Hold an Active RO compositor texture on dstSurf while present_iosurface builds
                // both src_texture and dst_texture via CASurface::metal_texture (usage=5).
                id<MTLTexture> compRo = [dev newTextureWithDescriptor:compRoDesc iosurface:dstSurf plane:0];
                assert(compRo != nil);

                id<MTLTexture> srcTex = [dev newTextureWithDescriptor:caDesc iosurface:srcSurf plane:0];
                id<MTLTexture> dstTex = [dev newTextureWithDescriptor:caDesc iosurface:dstSurf plane:0];
                assert(srcTex != nil && dstTex != nil);
                assert(srcTex.width == dim[0] && srcTex.height == dim[1]);
                assert(dstTex.width == dim[0] && dstTex.height == dim[1]);

                BOOL dstShadow = NO, dstRo = YES;
                assert(nm_v2_host_test_texture_backing_info(dstTex, &dstShadow, &dstRo, nullptr));
                assert(dstShadow && !dstRo);

                compRo = nil;
                srcTex = nil;
                dstTex = nil;
            }
            CFRelease(srcSurf);
            CFRelease(dstSurf);
        }
    }

    // 6. Bi-planar '420v' IOSurface with CASurface::metal_texture private YCbCr format (500) + Active RO -> RW.
    {
        const NSUInteger yw = 256, yh = 128;
        const NSUInteger uvw = yw / 2, uvh = yh / 2;
        NSArray *planes = @[
            @{
                (id)kIOSurfacePlaneWidth: @(yw),
                (id)kIOSurfacePlaneHeight: @(yh),
                (id)kIOSurfacePlaneBytesPerRow: @(yw),
                (id)kIOSurfacePlaneBytesPerElement: @(1),
                (id)kIOSurfacePlaneOffset: @(0),
                (id)kIOSurfacePlaneSize: @(yw * yh),
            },
            @{
                (id)kIOSurfacePlaneWidth: @(uvw),
                (id)kIOSurfacePlaneHeight: @(uvh),
                (id)kIOSurfacePlaneBytesPerRow: @(yw),
                (id)kIOSurfacePlaneBytesPerElement: @(2),
                (id)kIOSurfacePlaneOffset: @(yw * yh),
                (id)kIOSurfacePlaneSize: @(yw * uvh),
            },
        ];
        NSDictionary *yProps = @{
            (id)kIOSurfaceWidth: @(yw),
            (id)kIOSurfaceHeight: @(yh),
            (id)kIOSurfacePixelFormat: @((uint32_t)'420v'),
            (id)kIOSurfacePlaneInfo: planes,
            (id)kIOSurfaceAllocSize: @(yw * yh + yw * uvh),
        };
        IOSurfaceRef ySurf = IOSurfaceCreate((__bridge CFDictionaryRef)yProps);
        assert(ySurf != nullptr);
        MTLTextureDescriptor *yRo = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)500
                                                                                       width:yw
                                                                                      height:yh
                                                                                   mipmapped:NO];
        yRo.usage = MTLTextureUsageShaderRead;
        MTLTextureDescriptor *yRw = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)500
                                                                                       width:yw
                                                                                      height:yh
                                                                                   mipmapped:NO];
        yRw.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        @autoreleasepool {
            id<MTLTexture> tRo = [dev newTextureWithDescriptor:yRo iosurface:ySurf plane:0];
            assert(tRo != nil);
            id<MTLTexture> tRw = [dev newTextureWithDescriptor:yRw iosurface:ySurf plane:0];
            assert(tRw != nil);
            BOOL yShadow = NO, yRoFlag = YES;
            assert(nm_v2_host_test_texture_backing_info(tRw, &yShadow, &yRoFlag, nullptr));
            assert(yShadow && !yRoFlag);
            tRo = nil;
            tRw = nil;
        }
        CFRelease(ySurf);
    }

    printf("PASS: IOSurface active RO -> concurrent RW shadow fallback, RW-seen promotion, and SkyLight CASurface formats\n");
}

static void test_a740_shared_rt_ubwc_gate_small_slab_and_wc_iosurface(id<MTLDevice> dev) {
    const char *origSharedUbwc = getenv("NATIVE_METAL_DISABLE_SHARED_RT_UBWC");
    const bool hadOrigSharedUbwc = (origSharedUbwc != nullptr);
    const std::string savedSharedUbwc = origSharedUbwc ? std::string(origSharedUbwc) : std::string();
    const uint32_t origChipId = nm_v2_host_test_set_chip_id(dev, NM_AIR_CHIP_ADRENO_740);
    auto restoreAll = [&]() {
        (void)nm_v2_host_test_set_chip_id(dev, origChipId);
        if (hadOrigSharedUbwc) setenv("NATIVE_METAL_DISABLE_SHARED_RT_UBWC", savedSharedUbwc.c_str(), 1);
        else unsetenv("NATIVE_METAL_DISABLE_SHARED_RT_UBWC");
    };
    unsetenv("NATIVE_METAL_DISABLE_SHARED_RT_UBWC");

    // 1. A740 default: Shared RT (standalone & MTLHeap) is LINEAR (zero cross-queue UBWC replaceRegion hazard),
    //    while Private RT (standalone & MTLHeap) keeps UBWC 4.0 ON!
    {
        MTLTextureDescriptor *sharedRtDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                                width:256
                                                                                               height:256
                                                                                            mipmapped:NO];
        sharedRtDesc.storageMode = MTLStorageModeShared;
        sharedRtDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> sharedRt = [dev newTextureWithDescriptor:sharedRtDesc];
        assert(sharedRt != nil);
        assert(nm_v2_host_test_texture_layout(sharedRt) == NM_LAYOUT_LINEAR);

        MTLTextureDescriptor *privRtDesc = [sharedRtDesc copy];
        privRtDesc.storageMode = MTLStorageModePrivate;
        id<MTLTexture> privRt = [dev newTextureWithDescriptor:privRtDesc];
        assert(privRt != nil);
        assert(nm_v2_host_test_texture_layout(privRt) == NM_LAYOUT_UBWC_4);

        MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
        hd.size = 2 * 1024 * 1024;
        hd.storageMode = MTLStorageModeShared;
        id<MTLHeap> sharedHeap = [dev newHeapWithDescriptor:hd];
        assert(sharedHeap != nil);
        id<MTLTexture> heapSharedRt = [sharedHeap newTextureWithDescriptor:sharedRtDesc];
        assert(heapSharedRt != nil);
        assert(nm_v2_host_test_texture_layout(heapSharedRt) == NM_LAYOUT_LINEAR);

        MTLHeapDescriptor *phd = [[MTLHeapDescriptor alloc] init];
        phd.size = 2 * 1024 * 1024;
        phd.storageMode = MTLStorageModePrivate;
        id<MTLHeap> privHeap = [dev newHeapWithDescriptor:phd];
        assert(privHeap != nil);
        id<MTLTexture> heapPrivRt = [privHeap newTextureWithDescriptor:privRtDesc];
        assert(heapPrivRt != nil);
        assert(nm_v2_host_test_texture_layout(heapPrivRt) == NM_LAYOUT_UBWC_4);
    }

    // 2. Opt-in env override NATIVE_METAL_DISABLE_SHARED_RT_UBWC=0 enables Shared-RT UBWC on A740;
    //    and on A750 default (unset) Shared-RT UBWC stays ON.
    {
        MTLTextureDescriptor *sharedRtDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                                width:256
                                                                                               height:256
                                                                                            mipmapped:NO];
        sharedRtDesc.storageMode = MTLStorageModeShared;
        sharedRtDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;

        setenv("NATIVE_METAL_DISABLE_SHARED_RT_UBWC", "0", 1);
        id<MTLTexture> optInSharedRt = [dev newTextureWithDescriptor:sharedRtDesc];
        assert(optInSharedRt != nil);
        assert(nm_v2_host_test_texture_layout(optInSharedRt) == NM_LAYOUT_UBWC_4);

        // Shared RT with MTLTextureUsagePixelFormatView must NOT be promoted to UBWC_4 because
        // cross-format/cross-channel views (e.g. RGBA8 -> R32Uint / BGRA8) are UBWC-incompatible.
        MTLTextureDescriptor *sharedViewRtDesc = [sharedRtDesc copy];
        sharedViewRtDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
        id<MTLTexture> sharedViewRt = [dev newTextureWithDescriptor:sharedViewRtDesc];
        assert(sharedViewRt != nil);
        assert(nm_v2_host_test_texture_layout(sharedViewRt) == NM_LAYOUT_LINEAR);

        MTLHeapDescriptor *shd = [[MTLHeapDescriptor alloc] init];
        shd.size = 2 * 1024 * 1024;
        shd.storageMode = MTLStorageModeShared;
        id<MTLHeap> optInSharedHeap = [dev newHeapWithDescriptor:shd];
        assert(optInSharedHeap != nil);
        id<MTLTexture> heapSharedViewRt = [optInSharedHeap newTextureWithDescriptor:sharedViewRtDesc];
        assert(heapSharedViewRt != nil);
        assert(nm_v2_host_test_texture_layout(heapSharedViewRt) == NM_LAYOUT_LINEAR);

        unsetenv("NATIVE_METAL_DISABLE_SHARED_RT_UBWC");
        (void)nm_v2_host_test_set_chip_id(dev, NM_AIR_CHIP_ADRENO_750);
        id<MTLTexture> a750SharedRt = [dev newTextureWithDescriptor:sharedRtDesc];
        assert(a750SharedRt != nil);
        assert(nm_v2_host_test_texture_layout(a750SharedRt) == NM_LAYOUT_UBWC_4);
        id<MTLTexture> a750SharedViewRt = [dev newTextureWithDescriptor:sharedViewRtDesc];
        assert(a750SharedViewRt != nil);
        assert(nm_v2_host_test_texture_layout(a750SharedViewRt) != NM_LAYOUT_UBWC_4);

        // Wave-1 P3: A830 default (unset) enables Shared-RT UBWC (NM_GPU_FEAT_SHARED_RT_UBWC_DEFAULT),
        // excludes PixelFormatView, and honors NATIVE_METAL_DISABLE_SHARED_RT_UBWC=1 emergency opt-out.
        (void)nm_v2_host_test_set_chip_id(dev, NM_AIR_CHIP_ADRENO_830);
        id<MTLTexture> a830SharedRt = [dev newTextureWithDescriptor:sharedRtDesc];
        assert(a830SharedRt != nil);
        assert(nm_v2_host_test_texture_layout(a830SharedRt) == NM_LAYOUT_UBWC_4);
        id<MTLTexture> a830SharedViewRt = [dev newTextureWithDescriptor:sharedViewRtDesc];
        assert(a830SharedViewRt != nil);
        assert(nm_v2_host_test_texture_layout(a830SharedViewRt) != NM_LAYOUT_UBWC_4);
        setenv("NATIVE_METAL_DISABLE_SHARED_RT_UBWC", "1", 1);
        id<MTLTexture> a830OptOutSharedRt = [dev newTextureWithDescriptor:sharedRtDesc];
        assert(a830OptOutSharedRt != nil);
        assert(nm_v2_host_test_texture_layout(a830OptOutSharedRt) == NM_LAYOUT_LINEAR);
        unsetenv("NATIVE_METAL_DISABLE_SHARED_RT_UBWC");

        (void)nm_v2_host_test_set_chip_id(dev, NM_AIR_CHIP_ADRENO_740);
    }

    // 3. fca69623 >= 16384 px color UBWC gate + small-texture slab + !_smallSlab purge guard:
    //    64x64 (4096 px < 16384) Private BGRA8 routes to linear slab (zero BO_ALLOC, _hwSampleCount == 1,
    //    purgeable Empty does NOT drop slab slice); 128x128 (16384 px) stays UBWC 4.0.
    {
        MTLTextureDescriptor *smallPriv = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                             width:64
                                                                                            height:64
                                                                                         mipmapped:NO];
        smallPriv.storageMode = MTLStorageModePrivate;
        smallPriv.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> t64 = [dev newTextureWithDescriptor:smallPriv];
        assert(t64 != nil);
        assert(nm_v2_host_test_texture_layout(t64) == NM_LAYOUT_LINEAR);
        assert(nm_v2_host_test_texture_hw_sample_count(t64) == 1u);
        assert(t64.allocatedSize > 0);
        // Slab texture must not be purged to allocatedSize==0 by setPurgeableState:Empty.
        (void)[t64 setPurgeableState:MTLPurgeableStateEmpty];
        assert(t64.allocatedSize > 0);

        MTLTextureDescriptor *medPriv = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                           width:128
                                                                                          height:128
                                                                                       mipmapped:NO];
        medPriv.storageMode = MTLStorageModePrivate;
        medPriv.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> t128 = [dev newTextureWithDescriptor:medPriv];
        assert(t128 != nil);
        assert(nm_v2_host_test_texture_layout(t128) == NM_LAYOUT_UBWC_4);
    }

    // 4. fca69623 WC shared RT IOSurfaces: copyIOSurfaceSharedTextureProperties: sets
    //    kIOSurfaceCacheMode = kIOMapWriteCombineCache for >= 262144 px RT surfaces only.
    {
        SEL copyPropsSel = sel_registerName("copyIOSurfaceSharedTextureProperties:");
        MTLTextureDescriptor *bigRt = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:512
                                                                                        height:512
                                                                                     mipmapped:NO];
        bigRt.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        NSMutableDictionary *bigProps = ((NSMutableDictionary * (*)(id, SEL, id))objc_msgSend)(dev, copyPropsSel, bigRt);
        assert(bigProps != nil);
        assert([bigProps[(id)kIOSurfaceCacheMode] integerValue] == (NSInteger)kIOMapWriteCombineCache);

        MTLTextureDescriptor *smallRt = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                           width:256
                                                                                          height:256
                                                                                       mipmapped:NO];
        smallRt.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        NSMutableDictionary *smallProps = ((NSMutableDictionary * (*)(id, SEL, id))objc_msgSend)(dev, copyPropsSel, smallRt);
        assert(smallProps != nil);
        assert(smallProps[(id)kIOSurfaceCacheMode] == nil);

        MTLTextureDescriptor *bigRo = [bigRt copy];
        bigRo.usage = MTLTextureUsageShaderRead;
        NSMutableDictionary *roProps = ((NSMutableDictionary * (*)(id, SEL, id))objc_msgSend)(dev, copyPropsSel, bigRo);
        assert(roProps != nil);
        assert(roProps[(id)kIOSurfaceCacheMode] == nil);
    }

    restoreAll();
    printf("PASS: A740 Shared-RT UBWC gate, >=16384px small-tex slab + purge guard, and WC shared RT IOSurfaces\n");
}

@interface NMV2HostTestDrawable : NSObject <MTLDrawable> {
@public
    id<MTLTexture> _texture;
    uint32_t _seq;
    std::vector<uint32_t> *_orderLog;
    dispatch_semaphore_t _sem;
    os_unfair_lock *_logLock;
}
- (id<MTLTexture>)texture;
@end

@implementation NMV2HostTestDrawable
- (id<MTLTexture>)texture { return _texture; }
- (CFTimeInterval)presentedTime { return 0.0; }
- (NSUInteger)drawableID { return (NSUInteger)_seq; }
- (void)addPresentedHandler:(MTLDrawablePresentedHandler)block { (void)block; }
- (void)present {
    if (_logLock && _orderLog) {
        os_unfair_lock_lock(_logLock);
        _orderLog->push_back(_seq);
        os_unfair_lock_unlock(_logLock);
    }
    if (_sem) dispatch_semaphore_signal(_sem);
}
- (void)presentAtTime:(CFTimeInterval)presentationTime {
    (void)presentationTime;
    [self present];
}
- (void)presentAfterMinimumDuration:(CFTimeInterval)duration {
    (void)duration;
    [self present];
}
@end

static void test_a740_scheduled_present_and_ios_feature_sets(id<MTLDevice> dev) {
    auto saveEnv = [](const char *k) -> std::pair<bool, std::string> {
        const char *v = getenv(k);
        return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string());
    };
    auto restoreEnv = [](const char *k, const std::pair<bool, std::string> &sv) {
        if (sv.first) setenv(k, sv.second.c_str(), 1);
        else unsetenv(k);
    };
    const auto origSp = saveEnv("NATIVE_METAL_SCHEDULED_PRESENT");
    const auto origPost = saveEnv("NATIVE_METAL_POST_COMPLETE_PRESENT");
    const auto origSync = saveEnv("NATIVE_METAL_PRESENT_CPU_SYNC");
    const auto origIosFs = saveEnv("NATIVE_METAL_DISABLE_IOS_FEATURE_SETS");
    const uint32_t origChipId = nm_v2_host_test_set_chip_id(dev, NM_AIR_CHIP_ADRENO_740);
    auto restoreAll = [&]() {
        (void)nm_v2_host_test_set_chip_id(dev, origChipId);
        restoreEnv("NATIVE_METAL_SCHEDULED_PRESENT", origSp);
        restoreEnv("NATIVE_METAL_POST_COMPLETE_PRESENT", origPost);
        restoreEnv("NATIVE_METAL_PRESENT_CPU_SYNC", origSync);
        restoreEnv("NATIVE_METAL_DISABLE_IOS_FEATURE_SETS", origIosFs);
    };

    unsetenv("NATIVE_METAL_SCHEDULED_PRESENT");
    unsetenv("NATIVE_METAL_POST_COMPLETE_PRESENT");
    unsetenv("NATIVE_METAL_PRESENT_CPU_SYNC");
    unsetenv("NATIVE_METAL_DISABLE_IOS_FEATURE_SETS");

    // 1. cd88bi: scheduledPresent defaults OFF on dual-ring A740 (0x43050a01 / unknown) to prevent
    //    Ring 0 preemption tearing on Ring 1 clients, defaults ON on single-ring A750 (0x43051401),
    //    and honors explicit NATIVE_METAL_SCHEDULED_PRESENT=1/0, POST_COMPLETE_PRESENT=1, CPU_SYNC=1.
    assert(nm_v2_host_test_scheduled_present_enabled(dev) == NO);
    (void)nm_v2_host_test_set_chip_id(dev, 0u);
    assert(nm_v2_host_test_scheduled_present_enabled(dev) == NO);
    (void)nm_v2_host_test_set_chip_id(dev, NM_AIR_CHIP_ADRENO_750);
    assert(nm_v2_host_test_scheduled_present_enabled(dev) == YES);

    setenv("NATIVE_METAL_SCHEDULED_PRESENT", "0", 1);
    assert(nm_v2_host_test_scheduled_present_enabled(dev) == NO);
    unsetenv("NATIVE_METAL_SCHEDULED_PRESENT");

    setenv("NATIVE_METAL_POST_COMPLETE_PRESENT", "1", 1);
    assert(nm_v2_host_test_scheduled_present_enabled(dev) == NO);
    unsetenv("NATIVE_METAL_POST_COMPLETE_PRESENT");

    setenv("NATIVE_METAL_PRESENT_CPU_SYNC", "1", 1);
    assert(nm_v2_host_test_scheduled_present_enabled(dev) == NO);
    unsetenv("NATIVE_METAL_PRESENT_CPU_SYNC");

    (void)nm_v2_host_test_set_chip_id(dev, NM_AIR_CHIP_ADRENO_740);
    setenv("NATIVE_METAL_SCHEDULED_PRESENT", "1", 1);
    assert(nm_v2_host_test_scheduled_present_enabled(dev) == YES);
    setenv("NATIVE_METAL_POST_COMPLETE_PRESENT", "1", 1);
    assert(nm_v2_host_test_scheduled_present_enabled(dev) == NO);
    unsetenv("NATIVE_METAL_POST_COMPLETE_PRESENT");
    setenv("NATIVE_METAL_PRESENT_CPU_SYNC", "1", 1);
    assert(nm_v2_host_test_scheduled_present_enabled(dev) == NO);
    unsetenv("NATIVE_METAL_PRESENT_CPU_SYNC");
    unsetenv("NATIVE_METAL_SCHEDULED_PRESENT");

    // 1b. cd88bi: GPU priority defaults use MTLGPUPriority numbering (0=High, 1=Normal, 2=Low, 3=Disabled):
    //     compositor -> (0, 0) Ring 0; foreground client apps -> (1, 3) so gpu-preempt=1 shares Ring 0 FIFO
    //     while gpu-preempt=2 rollback and background roles still route to Ring 1.
    uint32_t fgPrio = 99u, bgPrio = 99u;
    nm_v2_host_test_default_gpu_priorities(YES, &fgPrio, &bgPrio);
    assert(fgPrio == 0u && bgPrio == 0u);
    nm_v2_host_test_default_gpu_priorities(NO, &fgPrio, &bgPrio);
    assert(fgPrio == 1u && bgPrio == 3u);

    // 2. Live FIFO presentDrawable: delivery across 3 consecutive CBs on A740 under BOTH default
    //    (post-completion, scheduledPresent=NO) and opt-in NATIVE_METAL_SCHEDULED_PRESENT=1
    //    (zero UAF / out-of-order / deadlock), plus default command queue priority check (1, 3).
    id<MTLCommandQueue> q = [dev newCommandQueue];
    assert(q != nil);
    SEL getPrioSel = sel_registerName("getGPUPriority");
    SEL getBgPrioSel = sel_registerName("getBackgroundGPUPriority");
    assert(((NSUInteger (*)(id, SEL))objc_msgSend)(q, getPrioSel) == 1u);
    assert(((NSUInteger (*)(id, SEL))objc_msgSend)(q, getBgPrioSel) == 3u);
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:64
                                                                                 height:64
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> linTex = [dev newTextureWithDescriptor:td];
    assert(linTex != nil && nm_v2_host_test_texture_layout(linTex) == NM_LAYOUT_LINEAR);

    for (int mode = 0; mode < 2; ++mode) {
        if (mode == 0) unsetenv("NATIVE_METAL_SCHEDULED_PRESENT");
        else setenv("NATIVE_METAL_SCHEDULED_PRESENT", "1", 1);
        std::vector<uint32_t> order;
        os_unfair_lock logLock = OS_UNFAIR_LOCK_INIT;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        std::vector<id<MTLCommandBuffer>> cbs;
        for (uint32_t s = 1u; s <= 3u; ++s) {
            NMV2HostTestDrawable *drw = [[NMV2HostTestDrawable alloc] init];
            drw->_texture = linTex;
            drw->_seq = s;
            drw->_orderLog = &order;
            drw->_sem = sem;
            drw->_logLock = &logLock;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            assert(cb != nil);
            [cb presentDrawable:drw];
            [cb commit];
            cbs.push_back(cb);
        }
        for (int i = 0; i < 3; ++i) {
            const long w = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC));
            assert(w == 0);
        }
        for (id<MTLCommandBuffer> cb : cbs) {
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
        }
        assert(order.size() == 3u && order[0] == 1u && order[1] == 2u && order[2] == 3u);
    }
    unsetenv("NATIVE_METAL_SCHEDULED_PRESENT");

    // 3. cd88bh Rank #3: On macOS (!TARGET_OS_IOS), supportsFeatureSet: returns YES for macOS
    //    10000..10005, NO by default for iOS GPUFamily 1..3 (0..14), YES for 0..10 & 12..14 under
    //    explicit NATIVE_METAL_DISABLE_IOS_FEATURE_SETS=0 opt-in (11/15/16 remain NO), while
    //    supportsASTCTextureCompression remains YES independently.
    SEL fsSel = sel_registerName("supportsFeatureSet:");
    auto checkFs = [&](NSUInteger fs) -> BOOL {
        return ((BOOL (*)(id, SEL, NSUInteger))objc_msgSend)(dev, fsSel, fs);
    };
    assert(checkFs(10000) == YES && checkFs(10005) == YES);
    assert(checkFs(0) == NO && checkFs(4) == NO && checkFs(10) == NO && checkFs(14) == NO);
    assert(checkFs(11) == NO && checkFs(15) == NO && checkFs(16) == NO);

    setenv("NATIVE_METAL_DISABLE_IOS_FEATURE_SETS", "0", 1);
    assert(checkFs(0) == YES && checkFs(4) == YES && checkFs(10) == YES && checkFs(12) == YES && checkFs(14) == YES);
    assert(checkFs(11) == NO && checkFs(15) == NO && checkFs(16) == NO);

    setenv("NATIVE_METAL_DISABLE_IOS_FEATURE_SETS", "1", 1);
    assert(checkFs(0) == NO && checkFs(4) == NO && checkFs(14) == NO);
    assert(checkFs(10000) == YES && checkFs(10005) == YES);

    SEL astcSel = sel_registerName("supportsASTCTextureCompression");
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, astcSel) == YES);

    restoreAll();
    printf("PASS: A740 priority=1 default + scheduledPresent default OFF (A750 ON / A740 =1 opt-in) + FIFO + macOS supportsFeatureSet\n");
}

static void test_tier2_null_desc_gpu_handle_and_heap_cs_only_tiled63(id<MTLDevice> dev) {
    // 1. NMV2Texture::gpuHandle MUST equal gpuResourceID._impl (Tier-2 bindless slot), never raw GPU VA.
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:32
                                                                                 height:32
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    assert(tex != nil);
    const uint64_t rid = tex.gpuResourceID._impl;
    const uint64_t handle = ((uint64_t (*)(id, SEL))objc_msgSend)(tex, sel_registerName("gpuHandle"));
    const uint64_t addr = ((uint64_t (*)(id, SEL))objc_msgSend)(tex, sel_registerName("gpuAddress"));
    assert(rid != 0ULL && rid < 65536ULL);
    assert(handle == rid);
    assert(addr != 0ULL && addr != handle);

    MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
    id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];
    assert(smp != nil);
    const uint64_t srid = smp.gpuResourceID._impl;
    const uint64_t shandle = ((uint64_t (*)(id, SEL))objc_msgSend)(smp, sel_registerName("gpuHandle"));
    assert(srid != 0ULL && srid < 4096ULL && shandle == srid);

    // 2. Compute-only (!RenderTarget && ShaderWrite) MTLHeap texture defaults to TILED_6_3
    //    (preventing UBWC flag-plane corruption across makeAliasable MPS blur intermediates),
    //    while RT heap textures keep UBWC_4 and NATIVE_METAL_DISABLE_HEAP_CS_ONLY_UBWC=0 opts back in.
    MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
    hd.size = 16u * 1024u * 1024u;
    hd.storageMode = MTLStorageModePrivate;
    hd.type = MTLHeapTypeAutomatic;
    id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];
    assert(heap != nil);

    MTLTextureDescriptor *csDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                      width:512
                                                                                     height:512
                                                                                  mipmapped:NO];
    csDesc.storageMode = MTLStorageModePrivate;
    csDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;

    unsetenv("NATIVE_METAL_DISABLE_HEAP_CS_ONLY_UBWC");
    id<MTLTexture> csTexDefault = [heap newTextureWithDescriptor:csDesc];
    assert(csTexDefault != nil);
    assert(nm_v2_host_test_texture_layout(csTexDefault) == NM_LAYOUT_TILED_6_3);

    MTLTextureDescriptor *rtDesc = [csDesc copy];
    rtDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> rtTex = [heap newTextureWithDescriptor:rtDesc];
    assert(rtTex != nil);
    assert(nm_v2_host_test_texture_layout(rtTex) == NM_LAYOUT_UBWC_4);

    setenv("NATIVE_METAL_DISABLE_HEAP_CS_ONLY_UBWC", "0", 1);
    id<MTLTexture> csTexOptIn = [heap newTextureWithDescriptor:csDesc];
    assert(csTexOptIn != nil);
    assert(nm_v2_host_test_texture_layout(csTexOptIn) == NM_LAYOUT_UBWC_4);
    unsetenv("NATIVE_METAL_DISABLE_HEAP_CS_ONLY_UBWC");

    printf("PASS: NMV2Texture::gpuHandle == gpuResourceID._impl + compute-only MTLHeap defaults to TILED_6_3\n");
}

static void test_phase0_adreno830_gpu_profile_and_device_metadata(id<MTLDevice> dev) {
    // 1. Verify Rust FFI nm_v2_gpu_profile_for_chip bridge returns exact frozen A740/A750/A830 tables.
    NmGpuProfile p740{}, p750{}, p830{}, pBad{};
    assert(nm_v2_gpu_profile_for_chip(NM_ADRENO740_CHIP_ID, &p740) == NM_V2_OK);
    assert(nm_v2_gpu_profile_for_chip(NM_ADRENO750_CHIP_ID, &p750) == NM_V2_OK);
    assert(nm_v2_gpu_profile_for_chip(NM_ADRENO830_CHIP_ID, &p830) == NM_V2_OK);
    assert(nm_v2_gpu_profile_for_chip(0xDEADBEEFu, &pBad) == NM_V2_ERR_UNSUPPORTED);
    assert(p740.gpu_gen == NM_GPU_GEN_A7XX && p740.gmem_usable_bytes == NM_ADRENO740_GMEM_USABLE_BYTES);
    assert(p750.gpu_gen == NM_GPU_GEN_A7XX && p750.gmem_usable_bytes == NM_ADRENO750_GMEM_USABLE_BYTES);
    assert(p830.chip_id == NM_ADRENO830_CHIP_ID && p830.gpu_gen == NM_GPU_GEN_A8XX);
    assert(p830.gmem_base == NM_ADRENO830_GMEM_BASE && p830.gmem_total_bytes == NM_ADRENO830_GMEM_BYTES);
    assert(p830.gmem_usable_bytes == NM_ADRENO830_GMEM_USABLE_BYTES);
    assert(p830.ubwc_version == 5u && p830.highest_bank_bit == 16u && p830.num_slices == 3u && p830.num_ccu == 6u);
    assert(p830.scanout_width == NM_ADRENO830_SCANOUT_WIDTH && p830.scanout_height == NM_ADRENO830_SCANOUT_HEIGHT);
    assert(p830.support_flags ==
           (NM_GPU_SUPPORT_PROFILE_KNOWN | NM_GPU_SUPPORT_AIR_IR3 |
            NM_GPU_SUPPORT_PM4_EMIT | NM_GPU_SUPPORT_PM4_COMPUTE_BLIT |
            NM_GPU_SUPPORT_XNU_SUBMIT | NM_GPU_SUPPORT_GMEM_PLAN |
            NM_GPU_SUPPORT_UBWC_DIRECT));
    assert(nm_gpu_profile_supports(&p830, NM_GPU_SUPPORT_AIR_IR3));
    assert(nm_gpu_profile_supports(&p830, NM_GPU_SUPPORT_PM4_COMPUTE_BLIT));
    assert(nm_gpu_profile_supports(&p830, NM_GPU_SUPPORT_XNU_SUBMIT));
    assert(nm_gpu_profile_supports(&p830, NM_GPU_SUPPORT_PM4_EMIT));
    assert(nm_gpu_profile_supports(&p830, NM_GPU_SUPPORT_GMEM_PLAN));
    assert(nm_gpu_profile_supports(&p830, NM_GPU_SUPPORT_UBWC_DIRECT));
    assert(nm_gpu_profile_supports(&p830, NM_GPU_SUPPORT_EXECUTION_READY));

    // 2. Verify ObjC device metadata & profile-driven feature flags for Adreno 830 without affecting A740/A750.
    const char *origSS = getenv("NATIVE_METAL_SINGLE_SAMPLE");
    const std::string savedSS = origSS ? std::string(origSS) : std::string();
    const bool hadSS = (origSS != nullptr);
    const char *origSP = getenv("NATIVE_METAL_SCHEDULED_PRESENT");
    const std::string savedSP = origSP ? std::string(origSP) : std::string();
    const bool hadSP = (origSP != nullptr);
    const uint32_t origChip = nm_v2_host_test_set_chip_id(dev, NM_ADRENO830_CHIP_ID);
    unsetenv("NATIVE_METAL_SINGLE_SAMPLE");
    unsetenv("NATIVE_METAL_SCHEDULED_PRESENT");

    SEL prodSel = sel_registerName("productName");
    SEL famSel = sel_registerName("familyName");
    NSString *prod = ((NSString *(*)(id, SEL))objc_msgSend)(dev, prodSel);
    NSString *fam = ((NSString *(*)(id, SEL))objc_msgSend)(dev, famSel);
    assert([dev.name isEqualToString:@"Qualcomm Adreno 830 (NativeMetal V2)"]);
    assert([prod isEqualToString:@"Qualcomm Adreno 830"]);
    assert([fam isEqualToString:@"Adreno830"]);
    assert(nm_v2_host_test_scheduled_present_enabled(dev) == YES);
    const uint32_t a830VsFlags = nm_v2_host_test_air_compile_flags(dev, NO, 1u);
    assert((a830VsFlags & NM_AIR_FLAG_SINGLE_SAMPLE) == 0u);
    assert((a830VsFlags & NM_AIR_FLAG_ALLOW_FP16) != 0u);
    SEL coreSel = sel_registerName("gpuCoreCount");
    const NSUInteger a830Cores = ((NSUInteger (*)(id, SEL))objc_msgSend)(dev, coreSel);
    assert(a830Cores == 12u);
    assert([dev areBarycentricCoordsSupported] == YES);
    assert([dev supportsShaderBarycentricCoordinates] == YES);
    assert([dev supportsPullModelInterpolation] == YES);

    // 3. Verify Phase 5 Adreno 830 descriptor packing, UBWC 5.0 SNORM private RT allocation,
    //    and chip-dispatched pipeline cache key digests.
    MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
    sd.minFilter = MTLSamplerMinMagFilterLinear;
    sd.magFilter = MTLSamplerMinMagFilterLinear;
    sd.mipFilter = MTLSamplerMipFilterLinear;
    sd.sAddressMode = MTLSamplerAddressModeRepeat;
    sd.tAddressMode = MTLSamplerAddressModeMirrorRepeat;
    sd.maxAnisotropy = 4;
    id<MTLSamplerState> a830Smp = [dev newSamplerStateWithDescriptor:sd];
    assert(a830Smp != nil);

    MTLTextureDescriptor *snormDesc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Snorm
                                                           width:128
                                                          height:128
                                                       mipmapped:NO];
    snormDesc.storageMode = MTLStorageModePrivate;
    snormDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> a830SnormTex = [dev newTextureWithDescriptor:snormDesc];
    assert(a830SnormTex != nil);

    uint8_t h0[32] = {1}, h1[32] = {2}, h2[32] = {3}, h3[32] = {4};
    uint8_t dig740[16]{}, dig830[16]{};
    assert(nm_v2_pipeline_cache_key_digest_ex("rev1", 2u, h0, h1, nullptr, 0u, 1u,
                                              nullptr, 0u, h2, h3,
                                              (uint64_t)NM_ADRENO740_CHIP_ID | (1ULL << 32), 0u,
                                              dig740) == NM_V2_OK);
    assert(nm_v2_pipeline_cache_key_digest_ex("rev1", 2u, h0, h1, nullptr, 0u, 1u,
                                              nullptr, 0u, h2, h3,
                                              (uint64_t)NM_ADRENO830_CHIP_ID | (1ULL << 32), 0u,
                                              dig830) == NM_V2_OK);
    assert(memcmp(dig740, dig830, 16u) != 0);

    // Restore original chip_id & env vars so subsequent tests observe default A740 state.
    (void)nm_v2_host_test_set_chip_id(dev, origChip);
    if (hadSS) setenv("NATIVE_METAL_SINGLE_SAMPLE", savedSS.c_str(), 1);
    else unsetenv("NATIVE_METAL_SINGLE_SAMPLE");
    if (hadSP) setenv("NATIVE_METAL_SCHEDULED_PRESENT", savedSP.c_str(), 1);
    else unsetenv("NATIVE_METAL_SCHEDULED_PRESENT");
    printf("PASS: Phase 0 Adreno 830 FFI profile bridge + ObjC device metadata and profile flags\n");
}

static void test_binary_archives_arc01_to_arc06(id<MTLDevice> dev) {
    NSString *tmpRoot = [NSTemporaryDirectory()
        stringByAppendingPathComponent:[NSString stringWithFormat:@"nmv2-arc-test-%d-%llu",
                                                                  (int)getpid(),
                                                                  (unsigned long long)nmv2_now_ns()]];
    NSFileManager *fm = [NSFileManager defaultManager];
    assert([fm createDirectoryAtPath:tmpRoot withIntermediateDirectories:YES attributes:nil error:nil]);

    auto makeFc = [](uint32_t val) -> MTLFunctionConstantValues * {
        MTLFunctionConstantValues *cv = [[MTLFunctionConstantValues alloc] init];
        [cv setConstantValue:&val type:MTLDataTypeUInt atIndex:0];
        return cv;
    };
    auto readDiag = [](uint64_t &c, uint64_t &h, uint64_t &m, uint64_t &f) {
        nm_v2_binary_archive_diag_stats(&c, &h, &m, &f);
    };

    // Capability & unsupported protocol methods return explicit MTLBinaryArchiveDomain NSError.
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsBinaryArchives")) == YES);
    MTLBinaryArchiveDescriptor *emptyDesc = [[MTLBinaryArchiveDescriptor alloc] init];
    NSError *err = nil;
    id<MTLBinaryArchive> arc = [dev newBinaryArchiveWithDescriptor:emptyDesc error:&err];
    assert(arc != nil && err == nil);
    assert(arc.device == dev);
    arc.label = @"arc-unit-test";
    assert([arc.label isEqualToString:@"arc-unit-test"]);
    {
        NSError *uErr = nil;
        MTLTileRenderPipelineDescriptor *tileDesc = [[MTLTileRenderPipelineDescriptor alloc] init];
        assert(![arc addTileRenderPipelineFunctionsWithDescriptor:tileDesc error:&uErr]);
        assert(uErr != nil && [uErr.domain isEqualToString:MTLBinaryArchiveDomain]);
        uErr = nil;
        MTLFunctionDescriptor *fnDesc = [MTLFunctionDescriptor functionDescriptor];
        fnDesc.name = @"unsupported_fn";
        id<MTLLibrary> dummyLib = (id<MTLLibrary>)[[objc_getClass("NMV2Library") alloc] init];
        assert(![arc addFunctionWithDescriptor:fnDesc library:dummyLib error:&uErr]);
        assert(uErr != nil && [uErr.domain isEqualToString:MTLBinaryArchiveDomain]);
    }

    // Audit F-01: Adreno 750 VSC BinningVS eligibility enforces all 5 safety constraints (both no-Mesa & Mesa builds).
    {
        id<MTLFunction> fullVs = nm_v2_host_test_make_binning_probe_vs(dev, 128u, 0u, 0u, -1, 16u, YES);
        id<MTLFunction> goodBin = nm_v2_host_test_make_binning_probe_vs(dev, 64u, 0u, 0u, -1, 16u, YES);
        assert(nm_v2_host_test_vsc_binning_vs_eligible(fullVs, goodBin) == YES);
        id<MTLFunction> badImm = nm_v2_host_test_make_binning_probe_vs(dev, 64u, 16u, 0u, -1, 16u, YES);
        assert(nm_v2_host_test_vsc_binning_vs_eligible(fullVs, badImm) == NO);
        id<MTLFunction> badCdata = nm_v2_host_test_make_binning_probe_vs(dev, 64u, 0u, 32u, -1, 16u, YES);
        assert(nm_v2_host_test_vsc_binning_vs_eligible(fullVs, badCdata) == NO);
        id<MTLFunction> badCubo = nm_v2_host_test_make_binning_probe_vs(dev, 64u, 0u, 0u, 0, 16u, YES);
        assert(nm_v2_host_test_vsc_binning_vs_eligible(fullVs, badCubo) == NO);
        id<MTLFunction> badConstlen = nm_v2_host_test_make_binning_probe_vs(dev, 64u, 0u, 0u, -1, 20u, YES);
        assert(nm_v2_host_test_vsc_binning_vs_eligible(fullVs, badConstlen) == NO);
        id<MTLFunction> badVaTbl = nm_v2_host_test_make_binning_probe_vs(dev, 64u, 0u, 0u, -1, 16u, NO);
        assert(nm_v2_host_test_vsc_binning_vs_eligible(fullVs, badVaTbl) == NO);
    }

    // Audit F-04: Function Constant declared type validation rejects mismatched MTLDataType.
    {
        NSError *fcErr = nil;
        assert(nm_v2_host_test_validate_fc_declared_type(dev, 0u, MTLDataTypeBool, MTLDataTypeBool, &fcErr) == YES);
        assert(fcErr == nil);
        assert(nm_v2_host_test_validate_fc_declared_type(dev, 0u, MTLDataTypeBool, MTLDataTypeFloat, &fcErr) == NO);
        assert(fcErr != nil && [fcErr.domain isEqualToString:MTLLibraryErrorDomain]);
        assert(fcErr.code == MTLLibraryErrorCompileFailure);
    }

#if defined(NM_V2_NO_AIR_COMPILER)
    auto makeSrc = [](const char *tag) -> NSData * {
        return [NSData dataWithBytes:tag length:strlen(tag)];
    };
    auto makeVertexDesc = [](MTLVertexFormat fmt, NSUInteger offset, NSUInteger stride,
                             MTLVertexStepFunction stepFn) -> MTLVertexDescriptor * {
        MTLVertexDescriptor *vd = [MTLVertexDescriptor vertexDescriptor];
        vd.attributes[0].format = fmt;
        vd.attributes[0].offset = offset;
        vd.attributes[0].bufferIndex = 0;
        vd.layouts[0].stride = stride;
        vd.layouts[0].stepFunction = stepFn;
        vd.layouts[0].stepRate = (stepFn == MTLVertexStepFunctionConstant) ? 0 : 1;
        return vd;
    };

    // ARC-01: Cold compile + addRenderPipelineFunctions + addComputePipelineFunctions + serializeToURL.
    NSData *vsSrc = makeSrc("nmba-vs-shader-v1");
    NSData *fsSrc = makeSrc("nmba-fs-shader-v1");
    NSData *csSrc = makeSrc("nmba-cs-shader-v1");
    id<MTLFunction> vs1 = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_vs", MTLFunctionTypeVertex, vsSrc, makeFc(1u));
    id<MTLFunction> fs1 = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_fs", MTLFunctionTypeFragment, fsSrc, makeFc(7u));
    id<MTLFunction> cs1 = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_cs", MTLFunctionTypeKernel, csSrc, makeFc(3u));

    MTLRenderPipelineDescriptor *rpd = [[MTLRenderPipelineDescriptor alloc] init];
    rpd.label = @"arc01-render";
    rpd.vertexFunction = vs1;
    rpd.fragmentFunction = fs1;
    rpd.vertexDescriptor = makeVertexDesc(MTLVertexFormatFloat4, 0, 16, MTLVertexStepFunctionPerVertex);
    rpd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    rpd.rasterSampleCount = 1;

    MTLRenderPipelineDescriptor *rpdDepthOnly = [[MTLRenderPipelineDescriptor alloc] init];
    rpdDepthOnly.vertexFunction = vs1;
    rpdDepthOnly.fragmentFunction = nil;
    rpdDepthOnly.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;

    MTLComputePipelineDescriptor *cpd = [[MTLComputePipelineDescriptor alloc] init];
    cpd.label = @"arc01-compute";
    cpd.computeFunction = cs1;

    uint64_t c0 = 0, h0 = 0, m0 = 0, f0 = 0;
    uint64_t c1 = 0, h1 = 0, m1 = 0, f1 = 0;
    readDiag(c0, h0, m0, f0);
    assert([arc addRenderPipelineFunctionsWithDescriptor:rpd error:&err] && err == nil);
    assert([arc addRenderPipelineFunctionsWithDescriptor:rpdDepthOnly error:&err] && err == nil);
    assert([arc addComputePipelineFunctionsWithDescriptor:cpd error:&err] && err == nil);
    readDiag(c1, h1, m1, f1);
    assert(c1 > c0); // cold compiles occurred
    // Duplicate insertion is silently accepted with 0 additional compiles.
    assert([arc addRenderPipelineFunctionsWithDescriptor:rpd error:&err] && err == nil);
    assert([arc addComputePipelineFunctionsWithDescriptor:cpd error:&err] && err == nil);
    uint64_t cDup = 0, hDup = 0, mDup = 0, fDup = 0;
    readDiag(cDup, hDup, mDup, fDup);
    assert(cDup == c1);

    NSURL *arcUrl = [NSURL fileURLWithPath:[tmpRoot stringByAppendingPathComponent:@"arc01.nmba"]];
    assert([arc serializeToURL:arcUrl error:&err] && err == nil);
    assert([fm fileExistsAtPath:arcUrl.path]);
    for (NSString *entry in [fm contentsOfDirectoryAtPath:tmpRoot error:nil]) {
        assert(![entry hasSuffix:@".tmp"]);
    }

    // ARC-02: Reload archive from URL, build fresh uncompiled functions, assert hit with 0 compiles.
    MTLBinaryArchiveDescriptor *loadDesc = [[MTLBinaryArchiveDescriptor alloc] init];
    loadDesc.url = arcUrl;
    id<MTLBinaryArchive> loadedArc = [dev newBinaryArchiveWithDescriptor:loadDesc error:&err];
    assert(loadedArc != nil && err == nil);

    MTLRenderPipelineDescriptor *rpdWarm = [rpd copy];
    rpdWarm.vertexFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_vs", MTLFunctionTypeVertex, vsSrc, makeFc(1u));
    rpdWarm.fragmentFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_fs", MTLFunctionTypeFragment, fsSrc, makeFc(7u));
    rpdWarm.binaryArchives = @[loadedArc];

    MTLComputePipelineDescriptor *cpdWarm = [cpd copy];
    cpdWarm.computeFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_cs", MTLFunctionTypeKernel, csSrc, makeFc(3u));
    cpdWarm.binaryArchives = @[loadedArc];

    readDiag(c0, h0, m0, f0);
    id<MTLRenderPipelineState> rpso = [dev newRenderPipelineStateWithDescriptor:rpdWarm
                                                                        options:MTLPipelineOptionNone
                                                                     reflection:nil
                                                                          error:&err];
    assert(rpso != nil && err == nil);
    id<MTLComputePipelineState> cpso = [dev newComputePipelineStateWithDescriptor:cpdWarm
                                                                          options:MTLPipelineOptionNone
                                                                       reflection:nil
                                                                            error:&err];
    assert(cpso != nil && err == nil);
    readDiag(c1, h1, m1, f1);
    assert(c1 == c0);
    assert(h1 == h0 + 2u);

    // ARC-03: MTLPipelineOptionFailOnBinaryArchiveMiss strict miss vs hit.
    id<MTLBinaryArchive> emptyArc = [dev newBinaryArchiveWithDescriptor:emptyDesc error:&err];
    assert(emptyArc != nil && err == nil);
    MTLRenderPipelineDescriptor *rpdMiss = [rpdWarm copy];
    rpdMiss.binaryArchives = @[emptyArc];
    MTLComputePipelineDescriptor *cpdMiss = [cpdWarm copy];
    cpdMiss.binaryArchives = @[emptyArc];

    readDiag(c0, h0, m0, f0);
    err = nil;
    assert([dev newRenderPipelineStateWithDescriptor:rpdMiss
                                             options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                          reflection:nil
                                               error:&err] == nil);
    assert(err != nil && [err.domain isEqualToString:MTLBinaryArchiveDomain]);
    err = nil;
    assert([dev newComputePipelineStateWithDescriptor:cpdMiss
                                              options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                           reflection:nil
                                                error:&err] == nil);
    assert(err != nil && [err.domain isEqualToString:MTLBinaryArchiveDomain]);
    err = nil;
    assert([dev newComputePipelineStateWithFunction:cpdMiss.computeFunction
                                            options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                         reflection:nil
                                              error:&err] == nil);
    assert(err != nil && [err.domain isEqualToString:MTLBinaryArchiveDomain]);
    readDiag(c1, h1, m1, f1);
    assert(c1 == c0);
    assert(f1 == f0 + 3u);

    // Hit with MTLPipelineOptionFailOnBinaryArchiveMiss succeeds with 0 compiles (including depth-only!).
    MTLRenderPipelineDescriptor *rpdDepthWarm = [rpdDepthOnly copy];
    rpdDepthWarm.vertexFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_vs", MTLFunctionTypeVertex, vsSrc, makeFc(1u));
    rpdDepthWarm.binaryArchives = @[loadedArc];
    readDiag(c0, h0, m0, f0);
    err = nil;
    assert([dev newRenderPipelineStateWithDescriptor:rpdWarm
                                             options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                          reflection:nil
                                               error:&err] != nil && err == nil);
    assert([dev newRenderPipelineStateWithDescriptor:rpdDepthWarm
                                             options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                          reflection:nil
                                               error:&err] != nil && err == nil);
    assert([dev newComputePipelineStateWithDescriptor:cpdWarm
                                              options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                           reflection:nil
                                                error:&err] != nil && err == nil);
    readDiag(c1, h1, m1, f1);
    assert(c1 == c0);
    assert(h1 == h0 + 3u);

    // ARC-04: Corrupt / truncated / Apple MTLB / wrong ABI / cross-chip rejection + multi-chip isolation.
    // (Low-level byte-aliasing F-02, NMSB0001 fnType F-05, and 240B long-name F-06 are covered in nmv2_binary_archive_codec_test.)
    NSData *goodBytes = [NSData dataWithContentsOfURL:arcUrl];
    assert(goodBytes.length >= 64u);
    auto assertRejectFile = [&](NSData *badData, NSString *fname) {
        NSURL *u = [NSURL fileURLWithPath:[tmpRoot stringByAppendingPathComponent:fname]];
        assert([badData writeToURL:u atomically:YES]);
        MTLBinaryArchiveDescriptor *bd = [[MTLBinaryArchiveDescriptor alloc] init];
        bd.url = u;
        NSError *bErr = nil;
        id<MTLBinaryArchive> badArc = [dev newBinaryArchiveWithDescriptor:bd error:&bErr];
        assert(badArc == nil && bErr != nil && [bErr.domain isEqualToString:MTLBinaryArchiveDomain]);
        assert(bErr.code == MTLBinaryArchiveErrorInvalidFile);
    };
    assertRejectFile([goodBytes subdataWithRange:NSMakeRange(0, 32)], @"trunc32.nmba");
    assertRejectFile([goodBytes subdataWithRange:NSMakeRange(0, goodBytes.length - 1)], @"trunc_last.nmba");
    assertRejectFile(makeSrc("MTLB\x01\x00\x00\x00not-a-nativemetal-binary-archive-payload-padding-0000000000000000"), @"apple_mtlb.nmba");
    assertRejectFile(makeSrc("random-garbage-bytes"), @"garbage.nmba");
    {
        NSMutableData *flipped = [goodBytes mutableCopy];
        ((uint8_t *)flipped.mutableBytes)[flipped.length - 5] ^= 0x5Au;
        assertRejectFile(flipped, @"bitflip.nmba");
    }
    {
        NSMutableData *badVer = [goodBytes mutableCopy];
        uint32_t v99 = 99u;
        memcpy((uint8_t *)badVer.mutableBytes + 8, &v99, 4);
        assertRejectFile(badVer, @"badver.nmba");
    }
    {
        NSMutableData *badAbi = [goodBytes mutableCopy];
        uint8_t *raw = (uint8_t *)badAbi.mutableBytes;
        const uint32_t fakeAbi = 0xDEADBEEFu;
        memcpy(raw + 20, &fakeAbi, 4);
        uint32_t entryCnt = 0u, metaBytes = 0u;
        memcpy(&entryCnt, raw + 24, 4);
        memcpy(&metaBytes, raw + 28, 4);
        const size_t idxStart = 64u + metaBytes;
        for (uint32_t ei = 0u; ei < entryCnt; ++ei) {
            memcpy(raw + idxStart + ei * 96u + 36u, &fakeAbi, 4);
        }
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        CC_SHA256_Update(&ctx, raw, 32);
        CC_SHA256_Update(&ctx, raw + 64, (CC_LONG)(badAbi.length - 64));
        CC_SHA256_Final(raw + 32, &ctx);
        assertRejectFile(badAbi, @"badabi.nmba");
    }
    const uint32_t origChip = nm_v2_host_test_set_chip_id(dev, NM_ADRENO750_CHIP_ID);
    {
        NSError *cErr = nil;
        assert([dev newBinaryArchiveWithDescriptor:loadDesc error:&cErr] == nil);
        assert(cErr != nil && [cErr.domain isEqualToString:MTLBinaryArchiveDomain]);
    }
    nm_v2_host_test_set_chip_id(dev, 0x44050001u /* Adreno 830 */);
    {
        NSError *cErr = nil;
        assert([dev newBinaryArchiveWithDescriptor:loadDesc error:&cErr] == nil);
        assert(cErr != nil && [cErr.domain isEqualToString:MTLBinaryArchiveDomain]);
    }
    nm_v2_host_test_set_chip_id(dev, NM_ADRENO750_CHIP_ID);
    id<MTLBinaryArchive> arc750 = [dev newBinaryArchiveWithDescriptor:emptyDesc error:&err];
    assert(arc750 != nil && err == nil);
    NSData *cs750Src = makeSrc("nmba-cs-a750-only-v1");
    MTLComputePipelineDescriptor *cpd750 = [[MTLComputePipelineDescriptor alloc] init];
    cpd750.computeFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_cs_750", MTLFunctionTypeKernel, cs750Src, nil);
    assert([arc750 addComputePipelineFunctionsWithDescriptor:cpd750 error:&err] && err == nil);

    NSURL *multiUrl = [NSURL fileURLWithPath:[tmpRoot stringByAppendingPathComponent:@"multi_740_750.nmba"]];
    assert(nm_v2_host_test_merge_binary_archives(arc, arc750, multiUrl));

    MTLBinaryArchiveDescriptor *multiDesc = [[MTLBinaryArchiveDescriptor alloc] init];
    multiDesc.url = multiUrl;
    id<MTLBinaryArchive> multiOn750 = [dev newBinaryArchiveWithDescriptor:multiDesc error:&err];
    assert(multiOn750 != nil && err == nil);
    MTLComputePipelineDescriptor *cpd750Warm = [[MTLComputePipelineDescriptor alloc] init];
    cpd750Warm.computeFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_cs_750", MTLFunctionTypeKernel, cs750Src, nil);
    cpd750Warm.binaryArchives = @[multiOn750];
    readDiag(c0, h0, m0, f0);
    assert([dev newComputePipelineStateWithDescriptor:cpd750Warm
                                              options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                           reflection:nil
                                                error:&err] != nil && err == nil);
    readDiag(c1, h1, m1, f1);
    assert(c1 == c0 && h1 == h0 + 1u);
    MTLComputePipelineDescriptor *cpd740On750 = [cpdWarm copy];
    cpd740On750.binaryArchives = @[multiOn750];
    err = nil;
    assert([dev newComputePipelineStateWithDescriptor:cpd740On750
                                              options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                           reflection:nil
                                                error:&err] == nil && err != nil);
    nm_v2_host_test_set_chip_id(dev, 0x44050001u);
    err = nil;
    assert([dev newBinaryArchiveWithDescriptor:multiDesc error:&err] == nil && err != nil);
    nm_v2_host_test_set_chip_id(dev, origChip);

    // ARC-05: Key sensitivity — FC, VertexDescriptor, PixelFormat, SampleCount each produce distinct keys;
    // changing label only still hits!
    {
        MTLRenderPipelineDescriptor *sameLabelDiff = [rpdWarm copy];
        sameLabelDiff.label = @"different-debug-label-still-hits";
        readDiag(c0, h0, m0, f0);
        err = nil;
        assert([dev newRenderPipelineStateWithDescriptor:sameLabelDiff
                                                 options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                              reflection:nil
                                                   error:&err] != nil && err == nil);
        readDiag(c1, h1, m1, f1);
        assert(c1 == c0 && h1 == h0 + 1u);
    }
    auto assertMissRender = [&](MTLRenderPipelineDescriptor *d) {
        NSError *mErr = nil;
        uint64_t bc = 0, bh = 0, bm = 0, bf = 0;
        uint64_t ac = 0, ah = 0, am = 0, af = 0;
        readDiag(bc, bh, bm, bf);
        id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d
                                                                         options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                                      reflection:nil
                                                                           error:&mErr];
        readDiag(ac, ah, am, af);
        assert(p == nil && mErr != nil && ac == bc && af == bf + 1u);
    };
    {
        MTLRenderPipelineDescriptor *d = [rpdWarm copy];
        d.fragmentFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_fs", MTLFunctionTypeFragment, fsSrc, makeFc(99u));
        assertMissRender(d);
    }
    {
        MTLRenderPipelineDescriptor *d = [rpdWarm copy];
        d.vertexDescriptor = makeVertexDesc(MTLVertexFormatFloat2, 0, 8, MTLVertexStepFunctionPerVertex);
        assertMissRender(d);
        MTLRenderPipelineDescriptor *d2 = [rpdWarm copy];
        d2.vertexDescriptor = makeVertexDesc(MTLVertexFormatFloat4, 0, 16, MTLVertexStepFunctionPerInstance);
        assertMissRender(d2);
    }
    {
        MTLRenderPipelineDescriptor *d = [rpdWarm copy];
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
        assertMissRender(d);
        MTLRenderPipelineDescriptor *d2 = [rpdWarm copy];
        d2.colorAttachments[0].blendingEnabled = YES;
        assertMissRender(d2);
        MTLRenderPipelineDescriptor *d3 = [rpdWarm copy];
        d3.depthAttachmentPixelFormat = MTLPixelFormatInvalid;
        assertMissRender(d3);
    }
    {
        MTLRenderPipelineDescriptor *d = [rpdWarm copy];
        d.rasterSampleCount = 4;
        assertMissRender(d);
    }

    // ARC-06: Multi-threaded concurrent add* + serializeToURL: + concurrent reload/lookup (ASan/UBSan clean).
    id<MTLBinaryArchive> concArc = [dev newBinaryArchiveWithDescriptor:emptyDesc error:&err];
    assert(concArc != nil && err == nil);
    NSURL *concUrl = [NSURL fileURLWithPath:[tmpRoot stringByAppendingPathComponent:@"concurrent.nmba"]];
    assert([concArc addComputePipelineFunctionsWithDescriptor:cpd error:&err] && err == nil);
    assert([concArc serializeToURL:concUrl error:&err] && err == nil);

    dispatch_group_t grp = dispatch_group_create();
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    std::atomic<uint32_t> concFailures{0};
    std::atomic<uint32_t> *concFailuresPtr = &concFailures;
    for (int t = 0; t < 8; ++t) {
        dispatch_group_async(grp, q, ^{
            @autoreleasepool {
                for (int i = 0; i < 6; ++i) {
                    NSString *cname = [NSString stringWithFormat:@"conc_cs_t%d_i%d", t, i];
                    NSData *csrc = makeSrc(cname.UTF8String);
                    MTLComputePipelineDescriptor *cd = [[MTLComputePipelineDescriptor alloc] init];
                    cd.computeFunction = nm_v2_host_test_make_lazy_synthetic_function(
                        dev, cname, MTLFunctionTypeKernel, csrc, makeFc((uint32_t)(t * 100 + i)));
                    NSError *tErr = nil;
                    if (![concArc addComputePipelineFunctionsWithDescriptor:cd error:&tErr]) {
                        concFailuresPtr->fetch_add(1u, std::memory_order_relaxed);
                        continue;
                    }
                    if (![concArc serializeToURL:concUrl error:&tErr]) {
                        concFailuresPtr->fetch_add(1u, std::memory_order_relaxed);
                        continue;
                    }
                    MTLBinaryArchiveDescriptor *rd = [[MTLBinaryArchiveDescriptor alloc] init];
                    rd.url = concUrl;
                    id<MTLBinaryArchive> reloaded = [dev newBinaryArchiveWithDescriptor:rd error:&tErr];
                    if (!reloaded) {
                        concFailuresPtr->fetch_add(1u, std::memory_order_relaxed);
                        continue;
                    }
                    MTLComputePipelineDescriptor *seedCheck = [cpdWarm copy];
                    seedCheck.binaryArchives = @[reloaded];
                    if (![dev newComputePipelineStateWithDescriptor:seedCheck
                                                            options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                         reflection:nil
                                                              error:&tErr]) {
                        concFailuresPtr->fetch_add(1u, std::memory_order_relaxed);
                    }
                }
            }
        });
    }
    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    assert(concFailures.load() == 0u);
    for (NSString *entry in [fm contentsOfDirectoryAtPath:tmpRoot error:nil]) {
        assert(![entry hasSuffix:@".tmp"]);
    }

    // Multi-archive fallback matrix (6 cases x Render & Compute = 12 checks):
    // Verify Archive A failure/mismatch continues scanning Archive B with accurate hit/miss counts.
    {
        auto reloadArc = [&]() -> id<MTLBinaryArchive> {
            NSError *lErr = nil;
            id<MTLBinaryArchive> a = [dev newBinaryArchiveWithDescriptor:loadDesc error:&lErr];
            assert(a != nil && lErr == nil);
            return a;
        };
        auto makeFreshRenderDesc = [&](NSArray<id<MTLBinaryArchive>> *arcs, NSData *vsB, NSData *fsB) {
            MTLRenderPipelineDescriptor *d = [rpd copy];
            d.vertexFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_vs", MTLFunctionTypeVertex, vsB, makeFc(1u));
            d.fragmentFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_fs", MTLFunctionTypeFragment, fsB, makeFc(7u));
            d.binaryArchives = arcs;
            return d;
        };
        auto makeFreshComputeDesc = [&](NSArray<id<MTLBinaryArchive>> *arcs, NSData *csB) {
            MTLComputePipelineDescriptor *d = [cpd copy];
            d.computeFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_cs", MTLFunctionTypeKernel, csB, makeFc(3u));
            d.binaryArchives = arcs;
            return d;
        };

        // 1. Archive A valid + Archive B valid -> hit A (0 compiles, B untouched).
        {
            id<MTLBinaryArchive> arcA = reloadArc();
            id<MTLBinaryArchive> arcB = reloadArc();
            readDiag(c0, h0, m0, f0);
            err = nil;
            assert([dev newRenderPipelineStateWithDescriptor:makeFreshRenderDesc(@[arcA, arcB], vsSrc, fsSrc)
                                                     options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                  reflection:nil error:&err] != nil && err == nil);
            assert([dev newComputePipelineStateWithDescriptor:makeFreshComputeDesc(@[arcA, arcB], csSrc)
                                                      options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                   reflection:nil error:&err] != nil && err == nil);
            readDiag(c1, h1, m1, f1);
            assert(c1 == c0 && h1 == h0 + 2u && m1 == m0 && f1 == f0);
            assert(nm_v2_host_test_archive_hit_count(arcA) == 2u);
            assert(nm_v2_host_test_archive_hit_count(arcB) == 0u);
        }

        // 2. Archive A key miss + Archive B valid -> hit B (0 compiles).
        {
            id<MTLBinaryArchive> arcMiss = [dev newBinaryArchiveWithDescriptor:emptyDesc error:&err];
            assert(arcMiss != nil && err == nil);
            MTLComputePipelineDescriptor *otherCpd = [[MTLComputePipelineDescriptor alloc] init];
            otherCpd.computeFunction = nm_v2_host_test_make_lazy_synthetic_function(
                dev, @"other_cs", MTLFunctionTypeKernel, makeSrc("nmba-other-cs"), makeFc(55u));
            assert([arcMiss addComputePipelineFunctionsWithDescriptor:otherCpd error:&err] && err == nil);
            id<MTLBinaryArchive> arcB = reloadArc();
            readDiag(c0, h0, m0, f0);
            err = nil;
            assert([dev newRenderPipelineStateWithDescriptor:makeFreshRenderDesc(@[arcMiss, arcB], vsSrc, fsSrc)
                                                     options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                  reflection:nil error:&err] != nil && err == nil);
            assert([dev newComputePipelineStateWithDescriptor:makeFreshComputeDesc(@[arcMiss, arcB], csSrc)
                                                      options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                   reflection:nil error:&err] != nil && err == nil);
            readDiag(c1, h1, m1, f1);
            assert(c1 == c0 && h1 == h0 + 2u && m1 == m0 && f1 == f0);
            assert(nm_v2_host_test_archive_hit_count(arcMiss) == 0u);
            assert(nm_v2_host_test_archive_hit_count(arcB) == 2u);
        }

        // 3. Archive A key match but stage decode fails + Archive B valid -> continue and hit B (0 compiles).
        {
            id<MTLBinaryArchive> arcCorrupt = reloadArc();
            assert(nm_v2_host_test_corrupt_archive_stage_blobs(arcCorrupt));
            id<MTLBinaryArchive> arcB = reloadArc();
            readDiag(c0, h0, m0, f0);
            err = nil;
            assert([dev newRenderPipelineStateWithDescriptor:makeFreshRenderDesc(@[arcCorrupt, arcB], vsSrc, fsSrc)
                                                     options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                  reflection:nil error:&err] != nil && err == nil);
            assert([dev newComputePipelineStateWithDescriptor:makeFreshComputeDesc(@[arcCorrupt, arcB], csSrc)
                                                      options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                   reflection:nil error:&err] != nil && err == nil);
            readDiag(c1, h1, m1, f1);
            assert(c1 == c0 && h1 == h0 + 2u && m1 == m0 && f1 == f0);
            assert(nm_v2_host_test_archive_hit_count(arcCorrupt) == 0u);
            assert(nm_v2_host_test_archive_hit_count(arcB) == 2u);
        }

        // 4. Archive A incompatible (wrong chip / ABI / compiler rev) + Archive B valid -> hit B (0 compiles).
        {
            id<MTLBinaryArchive> arcWrongChip = reloadArc();
            nm_v2_host_test_set_archive_target(arcWrongChip, NM_ADRENO750_CHIP_ID, 0u, nullptr);
            id<MTLBinaryArchive> arcWrongAbi = reloadArc();
            nm_v2_host_test_set_archive_target(arcWrongAbi, 0u, 0xDEADBEEFu, nullptr);
            id<MTLBinaryArchive> arcWrongRev = reloadArc();
            nm_v2_host_test_set_archive_target(arcWrongRev, 0u, 0u, "stale-compiler-rev");
            id<MTLBinaryArchive> arcB = reloadArc();
            NSArray<id<MTLBinaryArchive>> *chain = @[arcWrongChip, arcWrongAbi, arcWrongRev, arcB];
            readDiag(c0, h0, m0, f0);
            err = nil;
            assert([dev newRenderPipelineStateWithDescriptor:makeFreshRenderDesc(chain, vsSrc, fsSrc)
                                                     options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                  reflection:nil error:&err] != nil && err == nil);
            assert([dev newComputePipelineStateWithDescriptor:makeFreshComputeDesc(chain, csSrc)
                                                      options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                   reflection:nil error:&err] != nil && err == nil);
            readDiag(c1, h1, m1, f1);
            assert(c1 == c0 && h1 == h0 + 2u && m1 == m0 && f1 == f0);
            assert(nm_v2_host_test_archive_hit_count(arcWrongChip) == 0u);
            assert(nm_v2_host_test_archive_hit_count(arcWrongAbi) == 0u);
            assert(nm_v2_host_test_archive_hit_count(arcWrongRev) == 0u);
            assert(nm_v2_host_test_archive_hit_count(arcB) == 2u);
        }

        // 5. Archive A/B both invalid + FailOnBinaryArchiveMiss -> fail cleanly (0 compiles, +2 misses/failOnMiss).
        {
            id<MTLBinaryArchive> arcCorrupt = reloadArc();
            assert(nm_v2_host_test_corrupt_archive_stage_blobs(arcCorrupt));
            id<MTLBinaryArchive> arcWrongChip = reloadArc();
            nm_v2_host_test_set_archive_target(arcWrongChip, NM_ADRENO750_CHIP_ID, 0u, nullptr);
            NSArray<id<MTLBinaryArchive>> *badChain = @[arcCorrupt, arcWrongChip];
            readDiag(c0, h0, m0, f0);
            err = nil;
            assert([dev newRenderPipelineStateWithDescriptor:makeFreshRenderDesc(badChain, vsSrc, fsSrc)
                                                     options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                  reflection:nil error:&err] == nil);
            assert(err != nil && [err.domain isEqualToString:MTLBinaryArchiveDomain]);
            err = nil;
            assert([dev newComputePipelineStateWithDescriptor:makeFreshComputeDesc(badChain, csSrc)
                                                      options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                   reflection:nil error:&err] == nil);
            assert(err != nil && [err.domain isEqualToString:MTLBinaryArchiveDomain]);
            readDiag(c1, h1, m1, f1);
            assert(c1 == c0 && h1 == h0 && m1 == m0 + 2u && f1 == f0 + 2u);
        }

        // 6. Archive A/B both invalid + without FailOnBinaryArchiveMiss -> fallback compile succeeds (+2 misses).
        {
            id<MTLBinaryArchive> arcCorrupt = reloadArc();
            assert(nm_v2_host_test_corrupt_archive_stage_blobs(arcCorrupt));
            id<MTLBinaryArchive> arcWrongChip = reloadArc();
            nm_v2_host_test_set_archive_target(arcWrongChip, NM_ADRENO750_CHIP_ID, 0u, nullptr);
            NSArray<id<MTLBinaryArchive>> *badChain = @[arcCorrupt, arcWrongChip];
            readDiag(c0, h0, m0, f0);
            err = nil;
            assert([dev newRenderPipelineStateWithDescriptor:makeFreshRenderDesc(badChain, vsSrc, fsSrc)
                                                     options:MTLPipelineOptionNone
                                                  reflection:nil error:&err] != nil && err == nil);
            err = nil;
            assert([dev newComputePipelineStateWithDescriptor:makeFreshComputeDesc(badChain, csSrc)
                                                      options:MTLPipelineOptionNone
                                                   reflection:nil error:&err] != nil && err == nil);
            readDiag(c1, h1, m1, f1);
            assert(c1 >= c0 + 3u && h1 == h0 && m1 == m0 + 2u && f1 == f0);
        }
    }
#else
    // Real AIR/NMAC end-to-end MTLBinaryArchive test (active when built with --mesa-src/--mesa-build).
    NSString *msl =
        @"#include <metal_stdlib>\nusing namespace metal;\n"
        @"constant uint kScale [[function_constant(0)]];\n"
        @"struct VOut { float4 pos [[position]]; float4 col; };\n"
        @"vertex VOut nmba_vs(uint vid [[vertex_id]]) {\n"
        @"  const float2 p[3] = { {-1,-1}, {3,-1}, {-1,3} };\n"
        @"  return { float4(p[vid], 0.0f, 1.0f), float4(0.25f, 0.5f, 0.75f, 1.0f) };\n"
        @"}\n"
        @"fragment float4 nmba_fs(VOut in [[stage_in]]) {\n"
        @"  return in.col * float(kScale);\n"
        @"}\n"
        @"kernel void nmba_cs(device uint *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {\n"
        @"  out[tid] = tid * kScale + 1u;\n"
        @"}\n";
    id<MTLLibrary> lib1 = [dev newLibraryWithSource:msl options:nil error:&err];
    if (!lib1) {
        printf("SKIP: real AIR MTLBinaryArchive end-to-end (no MSL compiler: %s)\n",
               err.localizedDescription.UTF8String ?: "-");
    } else {
        // Real Audit F-04: wrong FC MTLDataType rejected at specialization time.
        {
            MTLFunctionConstantValues *badCv = [[MTLFunctionConstantValues alloc] init];
            float fval = 1.5f;
            [badCv setConstantValue:&fval type:MTLDataTypeFloat atIndex:0];
            NSError *fcErr = nil;
            assert([lib1 newFunctionWithName:@"nmba_fs" constantValues:badCv error:&fcErr] == nil);
            assert(fcErr != nil && [fcErr.domain isEqualToString:MTLLibraryErrorDomain]);
        }

        id<MTLFunction> vs1 = [lib1 newFunctionWithName:@"nmba_vs"];
        id<MTLFunction> fs1 = [lib1 newFunctionWithName:@"nmba_fs" constantValues:makeFc(2u) error:&err];
        id<MTLFunction> cs1 = [lib1 newFunctionWithName:@"nmba_cs" constantValues:makeFc(3u) error:&err];
        assert(vs1 != nil && fs1 != nil && cs1 != nil && err == nil);

        MTLRenderPipelineDescriptor *rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = vs1;
        rpd.fragmentFunction = fs1;
        rpd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;

        MTLComputePipelineDescriptor *cpd = [[MTLComputePipelineDescriptor alloc] init];
        cpd.computeFunction = cs1;

        assert([arc addRenderPipelineFunctionsWithDescriptor:rpd error:&err] && err == nil);
        assert([arc addComputePipelineFunctionsWithDescriptor:cpd error:&err] && err == nil);
        NSURL *arcUrl = [NSURL fileURLWithPath:[tmpRoot stringByAppendingPathComponent:@"real_air.nmba"]];
        assert([arc serializeToURL:arcUrl error:&err] && err == nil);

        // Reload archive and build PSOs from a fresh uncompiled library with FailOnBinaryArchiveMiss (0 compiles!).
        MTLBinaryArchiveDescriptor *ld = [[MTLBinaryArchiveDescriptor alloc] init];
        ld.url = arcUrl;
        id<MTLBinaryArchive> loadedArc = [dev newBinaryArchiveWithDescriptor:ld error:&err];
        assert(loadedArc != nil && err == nil);

        id<MTLLibrary> lib2 = [dev newLibraryWithSource:msl options:nil error:&err];
        assert(lib2 != nil && err == nil);
        MTLRenderPipelineDescriptor *rpdWarm = [rpd copy];
        rpdWarm.vertexFunction = [lib2 newFunctionWithName:@"nmba_vs"];
        rpdWarm.fragmentFunction = [lib2 newFunctionWithName:@"nmba_fs" constantValues:makeFc(2u) error:&err];
        rpdWarm.binaryArchives = @[loadedArc];
        MTLComputePipelineDescriptor *cpdWarm = [cpd copy];
        cpdWarm.computeFunction = [lib2 newFunctionWithName:@"nmba_cs" constantValues:makeFc(3u) error:&err];
        cpdWarm.binaryArchives = @[loadedArc];

        uint64_t c0 = 0, h0 = 0, m0 = 0, f0 = 0, c1 = 0, h1 = 0, m1 = 0, f1 = 0;
        readDiag(c0, h0, m0, f0);
        assert([dev newRenderPipelineStateWithDescriptor:rpdWarm
                                                 options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                              reflection:nil
                                                   error:&err] != nil && err == nil);
        assert([dev newComputePipelineStateWithDescriptor:cpdWarm
                                                  options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                               reflection:nil
                                                    error:&err] != nil && err == nil);
        readDiag(c1, h1, m1, f1);
        assert(c1 == c0 && h1 == h0 + 2u);

        // Miss with mismatched FC or pixel format strictly fails with 0 compiles.
        MTLRenderPipelineDescriptor *rpdMiss = [rpdWarm copy];
        rpdMiss.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
        readDiag(c0, h0, m0, f0);
        err = nil;
        assert([dev newRenderPipelineStateWithDescriptor:rpdMiss
                                                 options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                              reflection:nil
                                                   error:&err] == nil && err != nil);
        readDiag(c1, h1, m1, f1);
        assert(c1 == c0 && f1 == f0 + 1u);

        // Real Audit F-03: non-archive specialization populates library specialized-function cache.
        err = nil;
        id<MTLFunction> fsSpecA = [lib2 newFunctionWithName:@"nmba_fs" constantValues:makeFc(42u) error:&err];
        assert(fsSpecA != nil && err == nil);
        MTLRenderPipelineDescriptor *rpdSpec = [[MTLRenderPipelineDescriptor alloc] init];
        rpdSpec.vertexFunction = [lib2 newFunctionWithName:@"nmba_vs"];
        rpdSpec.fragmentFunction = fsSpecA;
        rpdSpec.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        err = nil;
        assert([dev newRenderPipelineStateWithDescriptor:rpdSpec error:&err] != nil && err == nil);
        err = nil;
        id<MTLFunction> fsSpecB = [lib2 newFunctionWithName:@"nmba_fs" constantValues:makeFc(42u) error:&err];
        assert(fsSpecB != nil && fsSpecB != fsSpecA && err == nil);

        // Regression: wrapped NM_AIR_BIND_TEX_MIP_TABLE range (desc_slot=1, buffer_size=UINT32_MAX)
        // must be rejected without entering a 2^32 loop.
        assert(nm_v2_host_test_populate_wrapped_mip_table_rejected(dev));
    }
#endif

    // Cross-mode regression: non-wrapping NM_AIR_BIND_TEX_MIP_TABLE bounds check.
    assert(!nm_v2_host_test_mip_table_range_valid(1u, UINT32_MAX));
    assert(!nm_v2_host_test_mip_table_range_valid(248u, 1u));
    assert(!nm_v2_host_test_mip_table_range_valid(240u, 9u));
    assert(!nm_v2_host_test_mip_table_range_valid(240u, 0u));
    assert(nm_v2_host_test_mip_table_range_valid(232u, 16u));

    [fm removeItemAtPath:tmpRoot error:nil];
    printf("PASS: MTLBinaryArchive ARC-01..ARC-06 + Audit F-01/F-03/F-04 (roundtrip, 0-compile hit, FailOnBinaryArchiveMiss, cross-chip/multi-chip, VSC BinningVS gate, FC type check)\n");
}

static void test_xr10_formats_and_color_helpers(id<MTLDevice> dev) {
    // 1. All 4 Extended XR10 formats allocate cleanly (Private & Shared), keep logical pixelFormat,
    //    support same-family views, and round-trip negative + super-white EDR values via replaceRegion/getBytes.
    const MTLPixelFormat fmts[4] = {
        MTLPixelFormatBGRA10_XR,
        MTLPixelFormatBGRA10_XR_sRGB,
        MTLPixelFormatBGR10_XR,
        MTLPixelFormatBGR10_XR_sRGB,
    };
    for (int i = 0; i < 4; ++i) {
        MTLTextureDescriptor *pd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmts[i]
                                                                                      width:32
                                                                                     height:16
                                                                                  mipmapped:NO];
        pd.storageMode = MTLStorageModePrivate;
        pd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
        id<MTLTexture> pt = [dev newTextureWithDescriptor:pd];
        assert(pt != nil);
        assert(pt.pixelFormat == fmts[i]);
        MTLPixelFormat twin = (i == 0) ? MTLPixelFormatBGRA10_XR_sRGB
                            : (i == 1) ? MTLPixelFormatBGRA10_XR
                            : (i == 2) ? MTLPixelFormatBGR10_XR_sRGB
                                       : MTLPixelFormatBGR10_XR;
        id<MTLTexture> view = [pt newTextureViewWithPixelFormat:twin];
        assert(view != nil && view.pixelFormat == twin);

        MTLTextureDescriptor *sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmts[i]
                                                                                      width:4
                                                                                     height:2
                                                                                  mipmapped:NO];
        sd.storageMode = MTLStorageModeShared;
        sd.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> st = [dev newTextureWithDescriptor:sd];
        assert(st != nil && st.pixelFormat == fmts[i]);
        const bool opaque = (i >= 2);
        const uint32_t bpp = opaque ? 4u : 8u;
        std::vector<uint8_t> inBuf(4 * 2 * bpp, 0u);
        std::vector<uint8_t> outBuf(4 * 2 * bpp, 0u);
        // Encode biased-10-bit test codes: R=129 (-0.5), G=639 (+0.5), B=996 (+1.2), A=894 (+1.0)
        const uint32_t rC = 129u, gC = 639u, bC = 996u, aC = 894u;
        for (int p = 0; p < 8; ++p) {
            if (opaque) {
                uint32_t w = (bC & 0x3FFu) | ((gC & 0x3FFu) << 10u) | ((rC & 0x3FFu) << 20u);
                memcpy(inBuf.data() + p * 4, &w, 4);
            } else {
                uint16_t lanes[4] = {(uint16_t)(bC << 6u), (uint16_t)(gC << 6u),
                                     (uint16_t)(rC << 6u), (uint16_t)(aC << 6u)};
                memcpy(inBuf.data() + p * 8, lanes, 8);
            }
        }
        [st replaceRegion:MTLRegionMake2D(0, 0, 4, 2) mipmapLevel:0 withBytes:inBuf.data() bytesPerRow:4 * bpp];
        [st getBytes:outBuf.data() bytesPerRow:4 * bpp fromRegion:MTLRegionMake2D(0, 0, 4, 2) mipmapLevel:0];
        if (opaque) {
            uint32_t w = 0u;
            memcpy(&w, outBuf.data(), 4);
            assert(std::abs((int)(w & 0x3FFu) - (int)bC) <= 2);
            assert(std::abs((int)((w >> 10u) & 0x3FFu) - (int)gC) <= 2);
            assert(std::abs((int)((w >> 20u) & 0x3FFu) - (int)rC) <= 2);
        } else {
            uint16_t lanes[4] = {};
            memcpy(lanes, outBuf.data(), 8);
            assert(std::abs((int)(lanes[0] >> 6u) - (int)bC) <= 2);
            assert(std::abs((int)(lanes[1] >> 6u) - (int)gC) <= 2);
            assert(std::abs((int)(lanes[2] >> 6u) - (int)rC) <= 2);
            assert(std::abs((int)(lanes[3] >> 6u) - (int)aC) <= 2);
        }
        assert([dev minimumLinearTextureAlignmentForPixelFormat:fmts[i]] >= 64u);
    }
    printf("PASS: test_xr10_formats_and_color_helpers (all 4 XR10 formats, views, negative/EDR & extended-sRGB codec)\n");
}

static void test_ycbcr_color_helpers_and_raw_swizzle(id<MTLDevice> dev) {
    // 1. Format classifier covers Apple private formats 500..545.
    assert(nm_v2_color::classifyAppleYcbcrFormat(500u) == nm_v2_color::YcbcrMode::ConvertedRgb8);
    assert(nm_v2_color::classifyAppleYcbcrFormat(520u) == nm_v2_color::YcbcrMode::ConvertedSrgb8);
    assert(nm_v2_color::classifyAppleYcbcrFormat(505u) == nm_v2_color::YcbcrMode::ConvertedRgb10);
    assert(nm_v2_color::classifyAppleYcbcrFormat(540u) == nm_v2_color::YcbcrMode::RawCodes8);
    assert(nm_v2_color::classifyAppleYcbcrFormat(543u) == nm_v2_color::YcbcrMode::RawCodes10);
    assert(nm_v2_color::classifyAppleYcbcrFormat((uint64_t)MTLPixelFormatBGRA8Unorm) == nm_v2_color::YcbcrMode::None);

    // 2. BT.709 video-range & full-range 8-bit and 10-bit P010 matrix math.
    auto evalMat = [](const nm_v2_color::YcbcrMatrixUniform &m, float y, float cb, float cr, float out[3]) {
        out[0] = m.row0[0] * y + m.row0[1] * cb + m.row0[2] * cr + m.row0[3];
        out[1] = m.row1[0] * y + m.row1[1] * cb + m.row1[2] * cr + m.row1[3];
        out[2] = m.row2[0] * y + m.row2[1] * cb + m.row2[2] * cr + m.row2[3];
    };
    nm_v2_color::YcbcrMatrixUniform m709v{};
    nm_v2_color::buildYcbcrToRgbMatrix(nm_v2_color::YcbcrStandard::BT709, false, 8u, 64u, 64u, m709v);
    float rgb[3] = {};
    evalMat(m709v, 63.0f / 255.0f, 102.0f / 255.0f, 240.0f / 255.0f, rgb);
    assert(std::fabs(rgb[0] - 1.0f) < 0.01f && std::fabs(rgb[1]) < 0.01f && std::fabs(rgb[2]) < 0.01f);
    evalMat(m709v, 235.0f / 255.0f, 128.0f / 255.0f, 128.0f / 255.0f, rgb);
    assert(std::fabs(rgb[0] - 1.0f) < 1e-4f && std::fabs(rgb[1] - 1.0f) < 1e-4f && std::fabs(rgb[2] - 1.0f) < 1e-4f);
    evalMat(m709v, 16.0f / 255.0f, 128.0f / 255.0f, 128.0f / 255.0f, rgb);
    assert(std::fabs(rgb[0]) < 1e-4f && std::fabs(rgb[1]) < 1e-4f && std::fabs(rgb[2]) < 1e-4f);

    nm_v2_color::YcbcrMatrixUniform m709f{};
    nm_v2_color::buildYcbcrToRgbMatrix(nm_v2_color::YcbcrStandard::BT709, true, 8u, 64u, 64u, m709f);
    evalMat(m709f, 63.0f / 255.0f, 102.0f / 255.0f, 240.0f / 255.0f, rgb);
    assert(std::fabs(rgb[0] - 0.939f) < 0.01f && std::fabs(rgb[1] - 0.061f) < 0.01f && std::fabs(rgb[2] - 0.058f) < 0.01f);

    nm_v2_color::YcbcrMatrixUniform m709p10{};
    nm_v2_color::buildYcbcrToRgbMatrix(nm_v2_color::YcbcrStandard::BT709, false, 10u, 64u, 64u, m709p10);
    evalMat(m709p10, (float)(250u << 6) / 65535.0f, (float)(409u << 6) / 65535.0f, (float)(960u << 6) / 65535.0f, rgb);
    assert(std::fabs(rgb[0] - 1.0f) < 0.01f && std::fabs(rgb[1]) < 0.01f && std::fabs(rgb[2]) < 0.01f);

    // 3. Raw YCbCr format 540 ('420v') remaps Adreno (Y, Cb, Cr) -> Metal (Cr, Y, Cb, 1.0).
    NSDictionary *p0 = @{
        (id)kIOSurfacePlaneWidth: @(64),
        (id)kIOSurfacePlaneHeight: @(64),
        (id)kIOSurfacePlaneBytesPerElement: @(1),
        (id)kIOSurfacePlaneBytesPerRow: @(64),
        (id)kIOSurfacePlaneOffset: @(0),
        (id)kIOSurfacePlaneSize: @(64 * 64),
    };
    NSDictionary *p1 = @{
        (id)kIOSurfacePlaneWidth: @(32),
        (id)kIOSurfacePlaneHeight: @(32),
        (id)kIOSurfacePlaneBytesPerElement: @(2),
        (id)kIOSurfacePlaneBytesPerRow: @(64),
        (id)kIOSurfacePlaneOffset: @(64 * 64),
        (id)kIOSurfacePlaneSize: @(64 * 32),
    };
    IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth: @(64),
        (id)kIOSurfaceHeight: @(64),
        (id)kIOSurfacePixelFormat: @((uint32_t)0x34323076u), // '420v'
        (id)kIOSurfacePlaneInfo: @[p0, p1],
    });
    assert(surf != nullptr);
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)540
                                                                                  width:64
                                                                                 height:64
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> t540 = [dev newTextureWithDescriptor:td iosurface:surf plane:0];
    assert(t540 != nil);
    MTLTextureSwizzleChannels sw = t540.swizzle;
    assert(sw.red == MTLTextureSwizzleBlue);
    assert(sw.green == MTLTextureSwizzleRed);
    assert(sw.blue == MTLTextureSwizzleGreen);
    assert(sw.alpha == MTLTextureSwizzleOne);
    CFRelease(surf);
    printf("PASS: test_ycbcr_color_helpers_and_raw_swizzle (500..545 classifier, BT.709/P010 matrix, 540 CrYCb swizzle)\n");
}

static void test_counter_sample_buffer_and_timestamps(id<MTLDevice> dev) {
    // 1. Verify tick-to-ns arithmetic (19.2 MHz = 625/12 ns/tick) including overflow safety & sentinels.
    assert(nmv2_counter_ticks_to_ns(0ULL, 1000000ULL) == 0ULL);
    assert(nmv2_counter_ticks_to_ns(MTLCounterErrorValue, 1000000ULL) == MTLCounterErrorValue);
    assert(nmv2_counter_ticks_to_ns(19200000ULL, 0ULL) == 1000000000ULL);
    assert(nmv2_counter_ticks_to_ns(12ULL, 5000ULL) == 5625ULL);
    const uint64_t ticks100y = 19200000ULL * 86400ULL * 365ULL * 100ULL;
    const uint64_t expectedNs100y = 1000000000ULL * 86400ULL * 365ULL * 100ULL;
    assert(nmv2_counter_ticks_to_ns(ticks100y, 12345ULL) == expectedNs100y + 12345ULL);
    // Negative two's-complement clockZeroNs (when CP_ALWAYS_ON_COUNTER started before mach_absolute_time).
    const uint64_t negZeroNs = (uint64_t)(-5000000000LL);
    assert(nmv2_counter_ticks_to_ns(19200000ULL * 105ULL, negZeroNs) == 100000000000ULL);

    // 2. Device counterSets and supportsCounterSampling:
    NSArray<id<MTLCounterSet>> *sets = dev.counterSets;
    assert(sets != nil && sets.count == 1u);
    id<MTLCounterSet> tsSet = sets[0];
    assert([tsSet.name isEqualToString:MTLCommonCounterSetTimestamp]);
    assert(tsSet.counters.count == 1u);
    assert([tsSet.counters[0].name isEqualToString:MTLCommonCounterTimestamp]);
    assert([dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary] == YES);
    assert([dev supportsCounterSampling:MTLCounterSamplingPointAtDrawBoundary] == YES);
    assert([dev supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary] == YES);
    assert([dev supportsCounterSampling:MTLCounterSamplingPointAtBlitBoundary] == YES);
    assert([dev supportsCounterSampling:MTLCounterSamplingPointAtTileDispatchBoundary] == NO);

    // 3. sampleTimestamps:gpuTimestamp: monotonic non-zero values.
    MTLTimestamp cpu0 = 0, gpu0 = 0, cpu1 = 0, gpu1 = 0;
    [dev sampleTimestamps:&cpu0 gpuTimestamp:&gpu0];
    [dev sampleTimestamps:&cpu1 gpuTimestamp:&gpu1];
    assert(cpu0 > 0 && gpu0 > 0);
    assert(cpu1 >= cpu0 && gpu1 >= gpu0);

    // 4. Validation errors on newCounterSampleBufferWithDescriptor:error:
    NSError *err = nil;
    MTLCounterSampleBufferDescriptor *nilDesc = nil;
    assert([dev newCounterSampleBufferWithDescriptor:nilDesc error:&err] == nil && err != nil);
    MTLCounterSampleBufferDescriptor *badDesc = [[MTLCounterSampleBufferDescriptor alloc] init];
    badDesc.counterSet = tsSet;
    badDesc.storageMode = MTLStorageModeShared;
    badDesc.sampleCount = 0;
    err = nil;
    assert([dev newCounterSampleBufferWithDescriptor:badDesc error:&err] == nil && err != nil);
    badDesc.sampleCount = 4;
    badDesc.counterSet = nil;
    err = nil;
    assert([dev newCounterSampleBufferWithDescriptor:badDesc error:&err] == nil && err != nil);

    // 5. Create Shared & Private CSBs and test resolveCounterRange: semantics.
    MTLCounterSampleBufferDescriptor *desc = [[MTLCounterSampleBufferDescriptor alloc] init];
    desc.counterSet = tsSet;
    desc.storageMode = MTLStorageModeShared;
    desc.sampleCount = 8;
    desc.label = @"host-ts-shared";
    err = nil;
    id<MTLCounterSampleBuffer> csbShared = [dev newCounterSampleBufferWithDescriptor:desc error:&err];
    assert(csbShared != nil && err == nil);
    assert(csbShared.sampleCount == 8u);
    assert([csbShared.label isEqualToString:@"host-ts-shared"]);

    NSData *unsampled = [csbShared resolveCounterRange:NSMakeRange(0, 4)];
    assert(unsampled != nil && unsampled.length == 4u * sizeof(MTLCounterResultTimestamp));
    const MTLCounterResultTimestamp *uv = (const MTLCounterResultTimestamp *)unsampled.bytes;
    for (int i = 0; i < 4; ++i) assert(uv[i].timestamp == 0ULL);
    assert([csbShared resolveCounterRange:NSMakeRange(6, 4)] == nil);
    assert([csbShared resolveCounterRange:NSMakeRange(0, 0)].length == 0u);

    NMV2CounterSampleBuffer *rawCsb = (NMV2CounterSampleBuffer *)csbShared;
    uint64_t *rawSlots = (uint64_t *)rawCsb.backingBuffer.contents;
    assert(rawSlots != nullptr);
    rawSlots[1] = 19200000ULL;
    rawSlots[2] = 38400000ULL;
    rawSlots[3] = MTLCounterErrorValue;
    NSData *resolved = [csbShared resolveCounterRange:NSMakeRange(0, 4)];
    const MTLCounterResultTimestamp *rv = (const MTLCounterResultTimestamp *)resolved.bytes;
    assert(rv[0].timestamp == 0ULL);
    assert(rv[2].timestamp - rv[1].timestamp == 1000000000ULL);
    assert(rv[3].timestamp == MTLCounterErrorValue);

    desc.storageMode = MTLStorageModePrivate;
    desc.label = @"host-ts-private";
    err = nil;
    id<MTLCounterSampleBuffer> csbPrivate = [dev newCounterSampleBufferWithDescriptor:desc error:&err];
    assert(csbPrivate != nil && err == nil);
    assert([csbPrivate resolveCounterRange:NSMakeRange(0, 4)] == nil);

    // 6. Exercise Blit, Compute, Render pass descriptors + explicit sampleCountersInBuffer + resolveCounters:
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBuffer> dstBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    assert(q && cb && dstBuf);

    MTLBlitPassDescriptor *bp = [MTLBlitPassDescriptor blitPassDescriptor];
    bp.sampleBufferAttachments[0].sampleBuffer = csbShared;
    bp.sampleBufferAttachments[0].startOfEncoderSampleIndex = 0;
    bp.sampleBufferAttachments[0].endOfEncoderSampleIndex = 1;
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoderWithDescriptor:bp];
    [be sampleCountersInBuffer:csbShared atSampleIndex:2 withBarrier:YES];
    [be fillBuffer:dstBuf range:NSMakeRange(0, 32) value:0x11];
    [be resolveCounters:csbPrivate inRange:NSMakeRange(0, 4) destinationBuffer:dstBuf destinationOffset:0];
    [be endEncoding];

    MTLComputePassDescriptor *cp = [MTLComputePassDescriptor computePassDescriptor];
    cp.sampleBufferAttachments[0].sampleBuffer = csbShared;
    cp.sampleBufferAttachments[0].startOfEncoderSampleIndex = 3;
    cp.sampleBufferAttachments[0].endOfEncoderSampleIndex = 4;
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDescriptor:cp];
    [ce sampleCountersInBuffer:csbShared atSampleIndex:5 withBarrier:YES];
    [ce endEncoding];

    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:32 height:32 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> rt = [dev newTextureWithDescriptor:td];
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = rt;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.sampleBufferAttachments[0].sampleBuffer = csbShared;
    rp.sampleBufferAttachments[0].startOfVertexSampleIndex = 6;
    rp.sampleBufferAttachments[0].endOfFragmentSampleIndex = 7;
    id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
    [re sampleCountersInBuffer:csbPrivate atSampleIndex:1 withBarrier:YES];
    [re endEncoding];

    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    printf("PASS: test_counter_sample_buffer_and_timestamps\n");
}

@interface NMV2TestIOScratch : NSObject <MTLIOScratchBuffer> {
@public
    id<MTLBuffer> _buffer;
}
@property(readonly) id<MTLBuffer> buffer;
@end
@implementation NMV2TestIOScratch
- (id<MTLBuffer>)buffer { return _buffer; }
@end

@interface NMV2TestIOScratchAllocator : NSObject <MTLIOScratchBufferAllocator> {
@public
    id<MTLDevice> _dev;
    BOOL _deny;
    std::atomic<uint32_t> _calls;
}
@end
@implementation NMV2TestIOScratchAllocator
- (id<MTLIOScratchBuffer>)newScratchBufferWithMinimumSize:(NSUInteger)minimumSize {
    _calls.fetch_add(1u, std::memory_order_relaxed);
    if (_deny) return nil;
    NMV2TestIOScratch *sb = [[NMV2TestIOScratch alloc] init];
    sb->_buffer = [_dev newBufferWithLength:minimumSize options:MTLResourceStorageModeShared];
    return sb;
}
@end

static void test_metal3_io_command_queue_and_compression(id<MTLDevice> dev) {
    NSError *err = nil;
    // 1. Negative validation: missing file returns MTLIOErrorURLInvalid.
    NSURL *missingUrl = [NSURL fileURLWithPath:@"/tmp/nmv2_nonexistent_io_test_file.bin"];
    id<MTLIOFileHandle> badH = [dev newIOFileHandleWithURL:missingUrl error:&err];
    assert(badH == nil && err != nil && [err.domain isEqualToString:MTLIOErrorDomain] &&
           err.code == MTLIOErrorURLInvalid);

    // 2. Create deterministic 12 KiB test file on disk.
    char rawPath[] = "/tmp/nmv2_io_raw_XXXXXX";
    int fd = mkstemp(rawPath);
    assert(fd >= 0);
    std::vector<uint8_t> expected(12288);
    for (size_t i = 0; i < expected.size(); ++i) {
        expected[i] = static_cast<uint8_t>((i * 73u + (i >> 5) + 17u) & 0xFFu);
    }
    assert(write(fd, expected.data(), expected.size()) == static_cast<ssize_t>(expected.size()));
    close(fd);

    NSURL *rawUrl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:rawPath]];
    err = nil;
    id<MTLIOFileHandle> rawHandle = [dev newIOFileHandleWithURL:rawUrl error:&err];
    assert(rawHandle != nil && err == nil);
    rawHandle.label = @"raw-test";
    assert([rawHandle.label isEqualToString:@"raw-test"]);

    // 3. Create serial IO queue with custom scratch allocator.
    NMV2TestIOScratchAllocator *alloc = [[NMV2TestIOScratchAllocator alloc] init];
    alloc->_dev = dev;
    alloc->_deny = NO;
    alloc->_calls.store(0u, std::memory_order_relaxed);

    MTLIOCommandQueueDescriptor *qd = [[MTLIOCommandQueueDescriptor alloc] init];
    qd.type = MTLIOCommandQueueTypeSerial;
    qd.priority = MTLIOPriorityHigh;
    qd.maxCommandBufferCount = 16;
    qd.scratchBufferAllocator = alloc;
    err = nil;
    id<MTLIOCommandQueue> iq = [dev newIOCommandQueueWithDescriptor:qd error:&err];
    assert(iq != nil && err == nil);
    iq.label = @"io-serial";

    // 4. Test loadBytes, loadBuffer (Shared + Private), loadTexture, events, copyStatusToBuffer, handler.
    std::vector<uint8_t> bytesOut(2048, 0);
    id<MTLBuffer> sharedBuf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLBuffer> privBuf = [dev newBufferWithLength:1024 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> statusBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    memset(statusBuf.contents, 0xCC, 64);

    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:32 height:32 mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];

    id<MTLSharedEvent> evWait = [dev newSharedEvent];
    id<MTLSharedEvent> evSig = [dev newSharedEvent];
    assert(evWait && evSig);

    std::atomic<bool> handlerRan{false};
    std::atomic<bool> *handlerRanPtr = &handlerRan;
    id<MTLIOCommandBuffer> cb = [iq commandBuffer];
    [cb waitForEvent:evWait value:1];
    [cb loadBytes:bytesOut.data() size:2048 sourceHandle:rawHandle sourceHandleOffset:333];
    [cb loadBuffer:sharedBuf offset:128 size:3000 sourceHandle:rawHandle sourceHandleOffset:4096];
    [cb loadBuffer:privBuf offset:0 size:1024 sourceHandle:rawHandle sourceHandleOffset:512];
    [cb loadTexture:tex slice:0 level:0 size:MTLSizeMake(32, 32, 1)
      sourceBytesPerRow:128 sourceBytesPerImage:4096 destinationOrigin:MTLOriginMake(0, 0, 0)
           sourceHandle:rawHandle sourceHandleOffset:2048];
    [cb addBarrier];
    [cb signalEvent:evSig value:7];
    [cb copyStatusToBuffer:statusBuf offset:8];
    [cb addCompletedHandler:^(id<MTLIOCommandBuffer> doneCb) {
        assert(doneCb.status == MTLIOStatusComplete);
        handlerRanPtr->store(true, std::memory_order_release);
    }];
    [cb commit];
    evWait.signaledValue = 1;
    [cb waitUntilCompleted];

    assert(cb.status == MTLIOStatusComplete && cb.error == nil);
    assert(evSig.signaledValue == 7u);
    assert(handlerRan.load(std::memory_order_acquire));
    assert(alloc->_calls.load(std::memory_order_relaxed) >= 2u); // privBuf + tex
    assert(memcmp(bytesOut.data(), expected.data() + 333, 2048) == 0);
    assert(memcmp(static_cast<const uint8_t *>(sharedBuf.contents) + 128, expected.data() + 4096, 3000) == 0);
    int64_t writtenStatus = -1;
    memcpy(&writtenStatus, static_cast<const uint8_t *>(statusBuf.contents) + 8, sizeof(writtenStatus));
    assert(writtenStatus == static_cast<int64_t>(MTLIOStatusComplete));

    // 5. Test all 5 MTLIOCompressionMethod codecs with unaligned cross-chunk reads.
    const MTLIOCompressionMethod methods[] = {
        MTLIOCompressionMethodZlib,
        MTLIOCompressionMethodLZFSE,
        MTLIOCompressionMethodLZ4,
        MTLIOCompressionMethodLZMA,
        MTLIOCompressionMethodLZBitmap,
    };
    for (MTLIOCompressionMethod m : methods) {
        char compPath[] = "/tmp/nmv2_io_comp_XXXXXX";
        int cfd = mkstemp(compPath);
        assert(cfd >= 0);
        close(cfd);
        MTLIOCompressionContext ctx = MTLIOCreateCompressionContext(compPath, m, 4096);
        assert(ctx != nullptr);
        MTLIOCompressionContextAppendData(ctx, expected.data(), expected.size());
        assert(MTLIOFlushAndDestroyCompressionContext(ctx) == MTLIOCompressionStatusComplete);

        NSURL *cUrl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:compPath]];
        err = nil;
        id<MTLIOFileHandle> ch = [dev newIOFileHandleWithURL:cUrl compressionMethod:m error:&err];
        assert(ch != nil && err == nil);

        std::vector<uint8_t> decOut(5555, 0);
        id<MTLIOCommandBuffer> ccb = [iq commandBuffer];
        [ccb loadBytes:decOut.data() size:decOut.size() sourceHandle:ch sourceHandleOffset:3000];
        [ccb commit];
        [ccb waitUntilCompleted];
        assert(ccb.status == MTLIOStatusComplete && ccb.error == nil);
        assert(memcmp(decOut.data(), expected.data() + 3000, decOut.size()) == 0);
        unlink(compPath);
    }

    // 6. Test out-of-bounds read -> MTLIOStatusError, and denied scratch allocator -> MTLIOStatusCancelled.
    id<MTLIOCommandBuffer> errCb = [iq commandBuffer];
    [errCb loadBytes:bytesOut.data() size:2048 sourceHandle:rawHandle sourceHandleOffset:12000];
    [errCb commit];
    [errCb waitUntilCompleted];
    assert(errCb.status == MTLIOStatusError && errCb.error != nil);

    alloc->_deny = YES;
    id<MTLIOCommandBuffer> cancelCb = [iq commandBuffer];
    [cancelCb loadBuffer:privBuf offset:0 size:1024 sourceHandle:rawHandle sourceHandleOffset:0];
    [cancelCb commit];
    [cancelCb waitUntilCompleted];
    assert(cancelCb.status == MTLIOStatusCancelled);

    unlink(rawPath);
    printf("PASS: test_metal3_io_command_queue_and_compression\n");
}

static void test_metal3_function_linking_and_vft(id<MTLDevice> dev) {
    @autoreleasepool {
        assert([dev supportsDynamicLibraries] == YES);
        assert([dev supportsRenderDynamicLibraries] == YES);
        assert([dev supportsFunctionPointers] == YES);
        assert([dev supportsFunctionPointersFromRender] == YES);

        // 1. VFT cache key determinism & argument buffer VFT side-table.
        MTLVisibleFunctionTableDescriptor *vd = [[MTLVisibleFunctionTableDescriptor alloc] init];
        vd.functionCount = 2;
        id<MTLVisibleFunctionTable> vft =
            ((id<MTLVisibleFunctionTable> (*)(id, SEL, id))objc_msgSend)(
                dev, @selector(newVisibleFunctionTableWithDescriptor:), vd);
        assert(vft != nil);
        NMV2VftBindingList b1;
        nm_v2_vft_merge_slot(3u, vft, b1);
        NSString *kEmpty = nm_v2_vft_compute_cache_key(b1);
        assert(kEmpty != nil && kEmpty.length == 64u);

        id<MTLBuffer> ab = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        assert(ab != nil);
        nm_v2_argbuf_vft_record(ab, 0ULL, 0u, vft);
        NMV2VftBindingList collected;
        nm_v2_argbuf_vft_collect(ab, 0ULL, collected);
        assert(collected.size() == 1u && collected[0].locationIndex == 0u && collected[0].vft == vft);
        nm_v2_argbuf_vft_record(ab, 0ULL, 0u, nil);
        collected.clear();
        nm_v2_argbuf_vft_collect(ab, 0ULL, collected);
        assert(collected.empty());

        // 2. BinaryArchive Metal 3 standalone function key determinism.
        uint8_t bcH[32]{};
        uint8_t fcH[32]{};
        bcH[0] = 0xAAu;
        fcH[0] = 0x55u;
        uint8_t kA[32]{}, kB[32]{};
        nmba_compute_standalone_function_key(NM_ADRENO830_CHIP_ID, 1u, "rev1", @"fnA", @"fnA_spec", 3u, bcH, fcH, kA);
        nmba_compute_standalone_function_key(NM_ADRENO830_CHIP_ID, 1u, "rev1", @"fnB", @"fnB_spec", 3u, bcH, fcH, kB);
        assert(memcmp(kA, kB, 32u) != 0);

        printf("PASS: test_metal3_function_linking_and_vft\n");
    }
}

static void test_metal3_indirect_command_buffers(id<MTLDevice> dev) {
    @autoreleasepool {
        // 1. Descriptor validation: nil, commandTypes==0, mixed render+compute -> nil; maxCount==0 -> valid empty ICB.
        MTLIndirectCommandBufferDescriptor *nilDesc = nil;
        assert([dev newIndirectCommandBufferWithDescriptor:nilDesc maxCommandCount:4 options:MTLResourceStorageModeShared] == nil);
        MTLIndirectCommandBufferDescriptor *badDesc = [[MTLIndirectCommandBufferDescriptor alloc] init];
        badDesc.commandTypes = 0;
        assert([dev newIndirectCommandBufferWithDescriptor:badDesc maxCommandCount:4 options:MTLResourceStorageModeShared] == nil);
        badDesc.commandTypes = MTLIndirectCommandTypeDraw | MTLIndirectCommandTypeConcurrentDispatch;
        assert([dev newIndirectCommandBufferWithDescriptor:badDesc maxCommandCount:4 options:MTLResourceStorageModeShared] == nil);

        MTLIndirectCommandBufferDescriptor *zeroDesc = [[MTLIndirectCommandBufferDescriptor alloc] init];
        zeroDesc.commandTypes = MTLIndirectCommandTypeDraw;
        id<MTLIndirectCommandBuffer> zeroIcb =
            [dev newIndirectCommandBufferWithDescriptor:zeroDesc maxCommandCount:0 options:MTLResourceStorageModeShared];
        assert(zeroIcb != nil);
        assert(zeroIcb.size == 0);
        assert(zeroIcb.gpuResourceID._impl != 0ULL);

        // 2. Render ICB creation, CPU encoding, resetWithRange:, ArgBuf handle encoding, and Blit copy/reset/optimize.
        MTLIndirectCommandBufferDescriptor *rdesc = [[MTLIndirectCommandBufferDescriptor alloc] init];
        rdesc.commandTypes = MTLIndirectCommandTypeDraw | MTLIndirectCommandTypeDrawIndexed;
        rdesc.inheritPipelineState = YES;
        rdesc.inheritBuffers = NO;
        rdesc.maxVertexBufferBindCount = 4;
        rdesc.maxFragmentBufferBindCount = 4;
        id<MTLIndirectCommandBuffer> ricb =
            [dev newIndirectCommandBufferWithDescriptor:rdesc maxCommandCount:4 options:MTLResourceStorageModeShared];
        assert(ricb != nil && ricb.size == 4 && ricb.gpuResourceID._impl != 0ULL);
        id<MTLIndirectCommandBuffer> ricbDst =
            [dev newIndirectCommandBufferWithDescriptor:rdesc maxCommandCount:4 options:MTLResourceStorageModeShared];
        assert(ricbDst != nil);

        id<MTLBuffer> vbuf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        id<MTLBuffer> ibuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        assert(vbuf != nil && ibuf != nil);

        id<MTLIndirectRenderCommand> r0 = [ricb indirectRenderCommandAtIndex:0];
        assert(r0 != nil);
        [r0 setVertexBuffer:vbuf offset:16 atIndex:0];
        [r0 setFragmentBuffer:vbuf offset:32 atIndex:1];
        [r0 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:1 baseInstance:0];

        id<MTLIndirectRenderCommand> r1 = [ricb indirectRenderCommandAtIndex:1];
        assert(r1 != nil);
        [r1 setVertexBuffer:vbuf offset:0 atIndex:0];
        [r1 drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                       indexCount:3
                        indexType:MTLIndexTypeUInt16
                      indexBuffer:ibuf
                indexBufferOffset:0
                    instanceCount:1
                       baseVertex:0
                     baseInstance:0];

        // Verify canonical backing slot layout written by CPU encoder.
        NMV2IndirectCommandBuffer *nricb = (NMV2IndirectCommandBuffer *)ricb;
        const uint8_t *rbytes = (const uint8_t *)nricb.backingBuffer.contents;
        assert(rbytes != nullptr);
        NMV2IcbHeader rhdr{};
        memcpy(&rhdr, rbytes, sizeof(rhdr));
        assert(rhdr.magic == kNMV2IcbMagic && rhdr.max_commands == 4u && (rhdr.flags & kNMV2IcbHdrIsCompute) == 0u);
        NMV2IcbRenderSlot rs0{}, rs1{};
        memcpy(&rs0, rbytes + kNMV2IcbHeaderBytes, sizeof(rs0));
        memcpy(&rs1, rbytes + kNMV2IcbHeaderBytes + kNMV2IcbSlotStride, sizeof(rs1));
        assert(rs0.cmd_kind == kNMV2IcbCmdDraw && rs0.v_or_idx_count == 3u && rs0.vbuf_va[0] == vbuf.gpuAddress + 16u);
        assert(rs1.cmd_kind == kNMV2IcbCmdDrawIndexed && rs1.index_buffer_va == ibuf.gpuAddress);

        [ricb resetWithRange:NSMakeRange(1, 1)];
        memcpy(&rs1, rbytes + kNMV2IcbHeaderBytes + kNMV2IcbSlotStride, sizeof(rs1));
        assert(rs1.cmd_kind == kNMV2IcbCmdEmpty);

        // 3. Compute ICB creation, CPU encoding, barrier/threadgroupMemoryLength, and ArgumentEncoder slot encoding.
        MTLIndirectCommandBufferDescriptor *cdesc = [[MTLIndirectCommandBufferDescriptor alloc] init];
        cdesc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch | MTLIndirectCommandTypeConcurrentDispatchThreads;
        cdesc.inheritPipelineState = YES;
        cdesc.inheritBuffers = NO;
        cdesc.maxKernelBufferBindCount = 4;
        cdesc.maxKernelThreadgroupMemoryBindCount = 2;
        id<MTLIndirectCommandBuffer> cicb =
            [dev newIndirectCommandBufferWithDescriptor:cdesc maxCommandCount:4 options:MTLResourceStorageModeShared];
        assert(cicb != nil && cicb.size == 4 && cicb.gpuResourceID._impl != 0ULL);

        id<MTLIndirectComputeCommand> c0 = [cicb indirectComputeCommandAtIndex:0];
        assert(c0 != nil);
        [c0 setKernelBuffer:vbuf offset:64 atIndex:0];
        [c0 setThreadgroupMemoryLength:256 atIndex:0];
        [c0 setBarrier];
        [c0 concurrentDispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        NMV2IndirectCommandBuffer *ncicb = (NMV2IndirectCommandBuffer *)cicb;
        const uint8_t *cbytes = (const uint8_t *)ncicb.backingBuffer.contents;
        NMV2IcbComputeSlot cs0{};
        memcpy(&cs0, cbytes + kNMV2IcbHeaderBytes, sizeof(cs0));
        assert(cs0.cmd_kind == kNMV2IcbCmdDispatchThreadgroups && (cs0.flags & 2u) != 0u);
        assert(cs0.kbuf_va[0] == vbuf.gpuAddress + 64u && cs0.ktg_len[0] == 256u);

        // 4. ArgumentEncoder encodes real ICB gpuResourceID (not 0).
        MTLArgumentDescriptor *ad = [MTLArgumentDescriptor argumentDescriptor];
        ad.dataType = MTLDataTypeIndirectCommandBuffer;
        ad.index = 0;
        ad.access = MTLBindingAccessReadWrite;
        id<MTLArgumentEncoder> ae = [dev newArgumentEncoderWithArguments:@[ad]];
        assert(ae != nil && ae.encodedLength >= 8);
        id<MTLBuffer> abuf = [dev newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];
        [ae setArgumentBuffer:abuf offset:0];
        [ae setIndirectCommandBuffer:cicb atIndex:0];
        uint64_t encodedHandle = 0ULL;
        memcpy(&encodedHandle, abuf.contents, sizeof(encodedHandle));
        assert(encodedHandle == cicb.gpuResourceID._impl && encodedHandle != 0ULL);

        // 5. Blit encoder reset / copy / optimize ICB + empty-range compute/render execution submit cleanly.
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyIndirectCommandBuffer:ricb sourceRange:NSMakeRange(0, 2) destination:ricbDst destinationIndex:0];
        [blit optimizeIndirectCommandBuffer:ricbDst withRange:NSMakeRange(0, 2)];
        [blit resetCommandsInBuffer:ricbDst withRange:NSMakeRange(1, 1)];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);

        printf("PASS: test_metal3_indirect_command_buffers\n");
    }
}

static void test_metal3_sparse_textures_buffers_and_resource_state_encoder(id<MTLDevice> legacyDev) {
    @autoreleasepool {
        // 1. Legacy (non-v3) mock transport must honestly report sparse unsupported.
        assert(legacyDev.sparseTileSizeInBytes == 0);
        MTLSize legTile = [legacyDev sparseTileSizeWithTextureType:MTLTextureType2D
                                                       pixelFormat:MTLPixelFormatRGBA8Unorm
                                                       sampleCount:1];
        assert(legTile.width == 0 && legTile.height == 0 && legTile.depth == 0);
        MTLHeapDescriptor *legHd = [[MTLHeapDescriptor alloc] init];
        legHd.type = MTLHeapTypeSparse;
        legHd.storageMode = MTLStorageModePrivate;
        legHd.size = 256 * 1024;
        assert([legacyDev newHeapWithDescriptor:legHd] == nil);

        // 2. Sm8750Gpu v3 mock transport advertises GPU_INFO_SPARSE | GPU_INFO_SPARSE_PRR.
        setenv("NM_V2_HOST_MOCK_V3", "1", 1);
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        unsetenv("NM_V2_HOST_MOCK_V3");
        assert(dev != nil);
        assert(dev.sparseTileSizeInBytes == 16384);
        assert([dev sparseTileSizeInBytesForSparsePageSize:MTLSparsePageSize16] == 16384);
        assert([dev sparseTileSizeInBytesForSparsePageSize:MTLSparsePageSize64] == 65536);
        assert([dev sparseTileSizeInBytesForSparsePageSize:MTLSparsePageSize256] == 262144);

        // Exact Apple M4 tile geometry parity across formats, MSAA, 3D, and page sizes.
        auto checkTile = [&](MTLTextureType tt, MTLPixelFormat pf, NSUInteger sc, MTLSparsePageSize ps,
                             NSUInteger ew, NSUInteger eh, NSUInteger ed) {
            MTLSize s = [dev sparseTileSizeWithTextureType:tt pixelFormat:pf sampleCount:sc sparsePageSize:ps];
            assert(s.width == ew && s.height == eh && s.depth == ed);
        };
        checkTile(MTLTextureType2D, MTLPixelFormatR8Unorm, 1, MTLSparsePageSize16, 128, 128, 1);
        checkTile(MTLTextureType2D, MTLPixelFormatRG8Unorm, 1, MTLSparsePageSize16, 128, 64, 1);
        checkTile(MTLTextureType2D, MTLPixelFormatR16Float, 1, MTLSparsePageSize16, 128, 64, 1);
        checkTile(MTLTextureType2D, MTLPixelFormatRGBA8Unorm, 1, MTLSparsePageSize16, 64, 64, 1);
        checkTile(MTLTextureType2D, MTLPixelFormatRGBA8Unorm, 1, MTLSparsePageSize64, 128, 128, 1);
        checkTile(MTLTextureType2D, MTLPixelFormatRGBA8Unorm, 1, MTLSparsePageSize256, 256, 256, 1);
        checkTile(MTLTextureType2D, MTLPixelFormatRGBA16Float, 1, MTLSparsePageSize16, 64, 32, 1);
        checkTile(MTLTextureType2D, MTLPixelFormatRGBA32Float, 1, MTLSparsePageSize16, 32, 32, 1);
        checkTile(MTLTextureType2D, MTLPixelFormatDepth32Float, 1, MTLSparsePageSize16, 64, 64, 1);
        checkTile(MTLTextureType2D, MTLPixelFormatBC1_RGBA, 1, MTLSparsePageSize16, 256, 128, 1);
        checkTile(MTLTextureType2D, MTLPixelFormatBC7_RGBAUnorm, 1, MTLSparsePageSize16, 128, 128, 1);
        checkTile(MTLTextureType2D, MTLPixelFormatASTC_4x4_LDR, 1, MTLSparsePageSize16, 128, 128, 1);
        checkTile(MTLTextureType2DMultisample, MTLPixelFormatRGBA8Unorm, 4, MTLSparsePageSize16, 32, 32, 1);
        checkTile(MTLTextureType3D, MTLPixelFormatRGBA8Unorm, 1, MTLSparsePageSize16, 64, 64, 1);

        // Region conversions (Outward, Inward, Tile->Pixel).
        MTLRegion px[2] = { MTLRegionMake2D(10, 10, 100, 100), MTLRegionMake2D(64, 64, 64, 64) };
        MTLRegion tOut[2] = {}, tIn[2] = {}, pBack[2] = {};
        const MTLSize ts = MTLSizeMake(64, 64, 1);
        [dev convertSparsePixelRegions:px toTileRegions:tOut withTileSize:ts
                         alignmentMode:MTLSparseTextureRegionAlignmentModeOutward numRegions:2];
        [dev convertSparsePixelRegions:px toTileRegions:tIn withTileSize:ts
                         alignmentMode:MTLSparseTextureRegionAlignmentModeInward numRegions:2];
        [dev convertSparseTileRegions:tOut toPixelRegions:pBack withTileSize:ts numRegions:2];
        assert(tOut[0].origin.x == 0 && tOut[0].origin.y == 0 && tOut[0].size.width == 2 && tOut[0].size.height == 2);
        assert(tIn[0].origin.x == 1 && tIn[0].origin.y == 1 && tIn[0].size.width == 0 && tIn[0].size.height == 0);
        assert(tIn[1].origin.x == 1 && tIn[1].origin.y == 1 && tIn[1].size.width == 1 && tIn[1].size.height == 1);
        assert(pBack[0].size.width == 128 && pBack[0].size.height == 128);

        // 3. Bank-swizzle bijection proof across bank_mask=0 (256x256), 1 (1024x1024), 3 (2048x2048).
        const uint32_t dims[3] = { 256u, 1024u, 2048u };
        for (uint32_t d : dims) {
            NmV2LinearMipLayout ml{};
            assert(nm_v2_compute_tiled63_mip_layout(d, d, NM_FMT_RGBA8_UNORM, 1u, 1u, &ml) == NM_V2_OK);
            const uint32_t tiles = d / 64u;
            std::vector<uint8_t> seen((size_t)(ml.level_size[0] / 4096u), 0u);
            for (uint32_t ty = 0; ty < tiles; ++ty) {
                for (uint32_t tx = 0; tx < tiles; ++tx) {
                    std::vector<NmV2SparseMacrotileRef> refs;
                    nmv2_sparse_collect_tile_macrotiles(
                        NM_FMT_RGBA8_UNORM, d, d, 1u, 1u, NO, ml, 0u, 0u,
                        MTLSizeMake(64, 64, 1), tx, ty, 0u, 16u, 6u, refs);
                    assert(refs.size() == 4u);
                    for (const auto &r : refs) {
                        assert((r.dstOffset & 4095ULL) == 0ULL);
                        const size_t pg = (size_t)(r.dstOffset / 4096ULL);
                        assert(pg < seen.size() && seen[pg] == 0u);
                        seen[pg] = 1u;
                    }
                }
            }
            for (uint8_t v : seen) assert(v == 1u);
        }

        // 4. Sparse heap + sparse textures + ResourceStateCommandEncoder (Map, Unmap, Tail, Indirect, Move, Fence).
        MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
        hd.type = MTLHeapTypeSparse;
        hd.storageMode = MTLStorageModePrivate;
        hd.sparsePageSize = MTLSparsePageSize16;
        hd.size = 1024 * 1024;
        id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];
        assert(heap != nil && heap.type == MTLHeapTypeSparse && heap.usedSize == 0);
        assert([heap newBufferWithLength:4096 options:MTLResourceStorageModePrivate] == nil);

        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                      width:256 height:256 mipmapped:YES];
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
        id<MTLTexture> texA = nil;
        id<MTLTexture> texB = nil;
        @autoreleasepool {
            texA = [heap newTextureWithDescriptor:td];
            texB = [heap newTextureWithDescriptor:td];
            assert(texA != nil && texB != nil);
            assert(texA.isSparse == YES && texA.sparseTextureTier == MTLTextureSparseTier1);
            assert(texA.firstMipmapInTail == 3 && texA.tailSizeInBytes >= 16384);
            assert(heap.usedSize == 0);

            id<MTLCommandQueue> q = [dev newCommandQueue];
            id<MTLFence> fence = [dev newFence];
            assert(q != nil && fence != nil);

            // Map 2 tiles on texA.
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLResourceStateCommandEncoder> rse = [cb resourceStateCommandEncoder];
            assert(rse != nil);
            [rse waitForFence:fence];
            [rse updateTextureMapping:texA mode:MTLSparseTextureMappingModeMap
                               region:MTLRegionMake2D(0, 0, 2, 1) mipLevel:0 slice:0];
            [rse updateFence:fence];
            [rse endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
            assert(heap.usedSize == 32768);
            assert([heap maxAvailableSizeWithAlignment:16384] == heap.size - 32768);

            // Map tail + unmap 1 tile.
            cb = [q commandBuffer];
            rse = [cb resourceStateCommandEncoder];
            [rse updateTextureMapping:texA mode:MTLSparseTextureMappingModeMap
                               region:MTLRegionMake2D(0, 0, 1, 1) mipLevel:texA.firstMipmapInTail slice:0];
            [rse updateTextureMapping:texA mode:MTLSparseTextureMappingModeUnmap
                               region:MTLRegionMake2D(0, 0, 1, 1) mipLevel:0 slice:0];
            [rse endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
            assert(heap.usedSize == 16384 + texA.tailSizeInBytes);

            // Indirect mapping buffer (Shared) maps 2 tiles on texA.
            struct { uint32_t num; MTLMapIndirectArguments args[2]; } ind{};
            ind.num = 2u;
            ind.args[0] = { 2, 0, 0, 1, 1, 1, 0, 0 };
            ind.args[1] = { 3, 0, 0, 1, 1, 1, 0, 0 };
            id<MTLBuffer> indBuf = [dev newBufferWithBytes:&ind length:sizeof(ind) options:MTLResourceStorageModeShared];
            cb = [q commandBuffer];
            rse = [cb resourceStateCommandEncoder];
            [rse updateTextureMapping:texA mode:MTLSparseTextureMappingModeMap
                       indirectBuffer:indBuf indirectBufferOffset:0];
            [rse endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
            assert(heap.usedSize == 49152 + texA.tailSizeInBytes);

            // Move 2 tiles from texA to texB (heap usedSize must remain unchanged!).
            const NSUInteger usedBeforeMove = heap.usedSize;
            cb = [q commandBuffer];
            rse = [cb resourceStateCommandEncoder];
            [rse moveTextureMappingsFromTexture:texA sourceSlice:0 sourceLevel:0
                                   sourceOrigin:MTLOriginMake(2, 0, 0) sourceSize:MTLSizeMake(2, 1, 1)
                                      toTexture:texB destinationSlice:0 destinationLevel:0
                              destinationOrigin:MTLOriginMake(0, 0, 0)];
            [rse endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
            assert(heap.usedSize == usedBeforeMove);

            texA = nil;
            texB = nil;
        }
        assert(heap.usedSize == 0);

        // 5. Sparse buffer allocation + direct bind/unbind helper.
        id<MTLBuffer> sbuf = [dev newBufferWithLength:65536
                                              options:MTLResourceStorageModePrivate
                              placementSparsePageSize:MTLSparsePageSize16];
        id<MTLBuffer> backing = [dev newBufferWithLength:32768 options:MTLResourceStorageModePrivate];
        assert(sbuf != nil && backing != nil);
        assert(sbuf.sparseBufferTier == MTLBufferSparseTier1);
        assert(nmv2_sparse_bind_buffer(dev, sbuf, 0, 16384, backing, 0) == YES);
        assert(nmv2_sparse_bind_buffer(dev, sbuf, 0, 16384, nil, 0) == YES);

        printf("PASS: test_metal3_sparse_textures_buffers_and_resource_state_encoder\n");
    }
}

static void test_metal3_mesh_pipeline_and_encoder_state(id<MTLDevice> dev) {
    @autoreleasepool {
        // 1. Device query selectors exist and report honest emulation metadata (NO in NM_V2_NO_AIR_COMPILER host build).
        assert([dev respondsToSelector:sel_registerName("supportsMeshShaders")]);
        assert([dev respondsToSelector:sel_registerName("requiresMeshShaderEmulation")]);
        const BOOL sup = ((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsMeshShaders"));
        const BOOL emu = ((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("requiresMeshShaderEmulation"));
        assert(sup == NO && emu == NO);

        // 2. Descriptor validation rejects nil and missing meshFunction with NSError cleanly.
        NSError *err = nil;
        SEL meshPsoSel = @selector(newRenderPipelineStateWithMeshDescriptor:options:reflection:error:);
        id<MTLRenderPipelineState> p0 = CFBridgingRelease(
            ((CFTypeRef (*)(id, SEL, id, MTLPipelineOption, id *, NSError **))objc_msgSend)(
                dev, meshPsoSel, nil, MTLPipelineOptionNone, nullptr, &err));
        assert(p0 == nil && err != nil);
        err = nil;
        MTLMeshRenderPipelineDescriptor *md = [[MTLMeshRenderPipelineDescriptor alloc] init];
        md.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        id<MTLRenderPipelineState> p1 = [dev newRenderPipelineStateWithMeshDescriptor:md
                                                                              options:MTLPipelineOptionNone
                                                                           reflection:nil
                                                                                error:&err];
        assert(p1 == nil && err != nil);

        // 3. Render encoder accepts all Object & Mesh stage bindings and safely handles drawMesh* calls.
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLTexture> rt = make_private_rgba8_64(dev);
        id<MTLBuffer> b0 = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b1 = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
        id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];
        assert(q && rt && b0 && b1 && smp);

        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        const uint32_t payload[4] = {1u, 2u, 3u, 4u};
        const id<MTLBuffer> bufs[2] = {b0, b1};
        const NSUInteger offs[2] = {0u, 16u};
        const id<MTLTexture> texs[1] = {rt};
        const id<MTLSamplerState> smps[1] = {smp};
        const float lodMin[1] = {0.0f}, lodMax[1] = {4.0f};
        [enc setObjectBytes:payload length:sizeof(payload) atIndex:0];
        [enc setObjectBuffers:bufs offsets:offs withRange:NSMakeRange(1, 2)];
        [enc setObjectBufferOffset:32 atIndex:1];
        [enc setObjectTextures:texs withRange:NSMakeRange(0, 1)];
        [enc setObjectSamplerStates:smps lodMinClamps:lodMin lodMaxClamps:lodMax withRange:NSMakeRange(0, 1)];
        [enc setObjectThreadgroupMemoryLength:64 atIndex:0];
        [enc setMeshBytes:payload length:sizeof(payload) atIndex:0];
        [enc setMeshBuffers:bufs offsets:offs withRange:NSMakeRange(1, 2)];
        [enc setMeshBufferOffset:64 atIndex:1];
        [enc setMeshTextures:texs withRange:NSMakeRange(0, 1)];
        [enc setMeshSamplerStates:smps lodMinClamps:lodMin lodMaxClamps:lodMax withRange:NSMakeRange(0, 1)];
        [enc drawMeshThreadgroups:MTLSizeMake(1, 1, 1)
      threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
        threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc drawMeshThreads:MTLSizeMake(4, 1, 1)
 threadsPerObjectThreadgroup:MTLSizeMake(2, 1, 1)
   threadsPerMeshThreadgroup:MTLSizeMake(2, 1, 1)];
        [enc drawMeshThreadgroupsWithIndirectBuffer:b0
                               indirectBufferOffset:0
                        threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                          threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);

        printf("PASS: test_metal3_mesh_pipeline_and_encoder_state\n");
    }
}

static void test_metal3_raytracing_accel_and_encoder(id<MTLDevice> dev) {
    @autoreleasepool {
#if defined(NM_V2_NO_AIR_COMPILER)
        assert(dev.supportsRaytracing == NO);
        assert(dev.supportsRaytracingFromRender == NO);
#else
        assert(dev.supportsRaytracing == YES);
        assert(dev.supportsRaytracingFromRender == YES);
#endif
        // Unsupported RT sub-features & memoryless RT permanent red line MUST stay NO
        assert(dev.supportsPrimitiveMotionBlur == NO);
        assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsMemorylessRenderTargets")) == NO);

        // 1. Triangle BLAS sizes & allocation
        id<MTLBuffer> vbuf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        assert(vbuf != nil);
        MTLAccelerationStructureTriangleGeometryDescriptor *tri =
            [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        tri.vertexBuffer = vbuf;
        tri.vertexStride = 12;
        tri.triangleCount = 8;
        tri.opaque = YES;
        MTLPrimitiveAccelerationStructureDescriptor *blasDesc =
            [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        blasDesc.geometryDescriptors = @[tri];
        blasDesc.usage = MTLAccelerationStructureUsageRefit;

        MTLAccelerationStructureSizes blasSz = [dev accelerationStructureSizesWithDescriptor:blasDesc];
        assert(blasSz.accelerationStructureSize >= 256u);
        assert(blasSz.buildScratchBufferSize >= 256u);
        assert(blasSz.refitScratchBufferSize >= 256u);

        id<MTLAccelerationStructure> blas = [dev newAccelerationStructureWithDescriptor:blasDesc];
        assert(blas != nil);
        assert(blas.size == blasSz.accelerationStructureSize);
        assert(blas.gpuResourceID._impl != 0ULL);

        // 2. TLAS sizes (Default & UserID) + allocation
        MTLInstanceAccelerationStructureDescriptor *tlasDesc =
            [MTLInstanceAccelerationStructureDescriptor descriptor];
        tlasDesc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
        tlasDesc.instanceCount = 4;
        tlasDesc.instancedAccelerationStructures = @[blas];
        MTLAccelerationStructureSizes tlasSz = [dev accelerationStructureSizesWithDescriptor:tlasDesc];
        assert(tlasSz.accelerationStructureSize >= 256u);
        assert(tlasSz.buildScratchBufferSize >= 256u);

        id<MTLAccelerationStructure> tlas = [dev newAccelerationStructureWithSize:tlasSz.accelerationStructureSize];
        assert(tlas != nil && tlas.size == tlasSz.accelerationStructureSize && tlas.gpuResourceID._impl != 0ULL);

        // 3. Unsupported geometry types (BoundingBox / Curve / Motion) rejected cleanly
        MTLAccelerationStructureBoundingBoxGeometryDescriptor *bb =
            [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
        bb.boundingBoxCount = 2;
        MTLPrimitiveAccelerationStructureDescriptor *badDesc =
            [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        badDesc.geometryDescriptors = @[bb];
        MTLAccelerationStructureSizes badSz = [dev accelerationStructureSizesWithDescriptor:badDesc];
        assert(badSz.accelerationStructureSize == 0u);
        assert([dev newAccelerationStructureWithDescriptor:badDesc] == nil);

        // 4. ArgumentEncoder writes exact accel gpuResourceID handle
        MTLArgumentDescriptor *ad0 = [MTLArgumentDescriptor argumentDescriptor];
        ad0.index = 0;
        ad0.dataType = MTLDataTypeInstanceAccelerationStructure;
        ad0.access = MTLArgumentAccessReadOnly;
        MTLArgumentDescriptor *ad1 = [MTLArgumentDescriptor argumentDescriptor];
        ad1.index = 1;
        ad1.dataType = MTLDataTypePrimitiveAccelerationStructure;
        ad1.access = MTLArgumentAccessReadOnly;
        id<MTLArgumentEncoder> argEnc = [dev newArgumentEncoderWithArguments:@[ad0, ad1]];
        assert(argEnc != nil && argEnc.encodedLength >= 16u);
        id<MTLBuffer> argBuf = [dev newBufferWithLength:argEnc.encodedLength options:MTLResourceStorageModeShared];
        [argEnc setArgumentBuffer:argBuf offset:0];
        [argEnc setAccelerationStructure:tlas atIndex:0];
        [argEnc setAccelerationStructure:blas atIndex:1];
        const uint64_t *handles = (const uint64_t *)argBuf.contents;
        assert(handles[0] == tlas.gpuResourceID._impl);
        assert(handles[1] == blas.gpuResourceID._impl);

        // 5. Encoder creation, copy, writeCompactedSize (u32 & u64), fence sync, and IFT container
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLAccelerationStructure> blasCopy = [dev newAccelerationStructureWithSize:blas.size];
        id<MTLBuffer> szBuf = [dev newBufferWithLength:32 options:MTLResourceStorageModeShared];
        id<MTLFence> fence = [dev newFence];
        id<MTLAccelerationStructureCommandEncoder> asEnc = [cb accelerationStructureCommandEncoder];
        assert(asEnc != nil);
        [asEnc copyAccelerationStructure:blas toAccelerationStructure:blasCopy];
        [asEnc writeCompactedAccelerationStructureSize:blas toBuffer:szBuf offset:0];
        [asEnc writeCompactedAccelerationStructureSize:blas toBuffer:szBuf offset:8 sizeDataType:MTLDataTypeULong];
        [asEnc updateFence:fence];
        [asEnc endEncoding];

        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce waitForFence:fence];
        [ce setAccelerationStructure:tlas atBufferIndex:0];
        [ce useResource:blas usage:MTLResourceUsageRead];
        [ce endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);

        MTLIntersectionFunctionTableDescriptor *iftDesc = [MTLIntersectionFunctionTableDescriptor intersectionFunctionTableDescriptor];
        iftDesc.functionCount = 2;
        id<MTLIntersectionFunctionTable> ift = [(id)dev newIntersectionFunctionTableWithDescriptor:iftDesc];
        assert(ift != nil);

        printf("PASS: test_metal3_raytracing_accel_and_encoder\n");
    }
}

static void test_metal31_arch_compute_stride_and_atomic_texture(id<MTLDevice> dev) {
    @autoreleasepool {
        // 1. MTLArchitecture reporting for A740 / A750 / A830 / X1-85.
        const uint32_t origChip = nm_v2_host_test_set_chip_id(dev, NM_ADRENO830_CHIP_ID);
        MTLArchitecture *a830 = dev.architecture;
        assert(a830 != nil);
        assert([a830 isKindOfClass:[MTLArchitecture class]]);
        assert([a830.name isEqualToString:@"adreno_a830"]);
        MTLArchitecture *a830Copy = [a830 copy];
        assert([a830Copy isEqual:a830]);
        assert(a830Copy.hash == a830.hash);
        assert(dev.architecture == a830); // cached

        (void)nm_v2_host_test_set_chip_id(dev, 0x43051401u);
        assert([dev.architecture.name isEqualToString:@"adreno_a750"]);
        (void)nm_v2_host_test_set_chip_id(dev, 0x43050A01u);
        assert([dev.architecture.name isEqualToString:@"adreno_a740"]);
        (void)nm_v2_host_test_set_chip_id(dev, 0x43050C01u);
        assert([dev.architecture.name isEqualToString:@"adreno_x1_85"]);
        (void)nm_v2_host_test_set_chip_id(dev, origChip);

        // 2. Honest Metal 3.1 capability flags.
        assert(((BOOL(*)(id, SEL))objc_msgSend)(dev, @selector(supportsAtomicFloat)) == YES);
        assert(((BOOL(*)(id, SEL))objc_msgSend)(dev, @selector(supportsDynamicAttributeStride)) == YES);
        assert(((BOOL(*)(id, SEL))objc_msgSend)(dev, @selector(requiresBFloat16Emulation)) == YES);
        assert(((BOOL(*)(id, SEL))objc_msgSend)(dev, @selector(supportsMemorylessRenderTargets)) == NO);

        // 3. ComputeCommandEncoder Metal 3.1 attributeStride: methods bind cleanly (no SPI stub drop).
        id<MTLCommandQueue> q = [dev newCommandQueue];
        assert(q != nil);
        id<MTLBuffer> b0 = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b1 = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        assert(b0 && b1);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        assert(ce != nil);
        assert([ce respondsToSelector:@selector(setBuffer:offset:attributeStride:atIndex:)]);
        assert([ce respondsToSelector:@selector(setBufferOffset:attributeStride:atIndex:)]);
        assert([ce respondsToSelector:@selector(setBuffers:offsets:attributeStrides:withRange:)]);
        assert([ce respondsToSelector:@selector(setBytes:length:attributeStride:atIndex:)]);
        [ce setBuffer:b0 offset:16 attributeStride:MTLAttributeStrideStatic atIndex:0];
        [ce setBufferOffset:32 attributeStride:64 atIndex:0];
        id<MTLBuffer> bufs[2] = {b0, b1};
        NSUInteger offs[2] = {0, 16};
        NSUInteger strides[2] = {32, MTLAttributeStrideStatic};
        [ce setBuffers:bufs offsets:offs attributeStrides:strides withRange:NSMakeRange(1, 2)];
        const uint32_t inlineWord = 0x12345678u;
        [ce setBytes:&inlineWord length:sizeof(inlineWord) attributeStride:4 atIndex:3];
        [ce endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);

        // 4. MTLTextureUsageShaderAtomic disables UBWC on large 1024x1024 Private R32Uint textures.
        const uint32_t savedChip = nm_v2_host_test_set_chip_id(dev, NM_ADRENO830_CHIP_ID);
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                                      width:1024
                                                                                     height:1024
                                                                                  mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageShaderRead | kNMV2TextureUsageShaderAtomic;
        id<MTLTexture> atomicTex = [dev newTextureWithDescriptor:td];
        assert(atomicTex != nil);
        const uint16_t atomicLayout = nm_v2_host_test_texture_layout(atomicTex);
        assert(atomicLayout != NM_LAYOUT_UBWC_4);
        (void)nm_v2_host_test_set_chip_id(dev, savedChip);

        // 5. Tier-2 direct VFT gpuResourceID scan (Metal 3.1 Object/Mesh/Compute/Render Tier-2 argbuf).
        MTLVisibleFunctionTableDescriptor *vd = [[MTLVisibleFunctionTableDescriptor alloc] init];
        vd.functionCount = 2;
        id<MTLVisibleFunctionTable> vft =
            ((id<MTLVisibleFunctionTable> (*)(id, SEL, id))objc_msgSend)(
                dev, @selector(newVisibleFunctionTableWithDescriptor:), vd);
        assert(vft != nil);
        const uint64_t vftId = vft.gpuResourceID._impl;
        assert((vftId >> 32) == 0x56465431ULL);
        uint64_t rawArgBuf[4] = { 0ULL, vftId, 0xDEADBEEFULL, 0ULL };
        NMV2VftBindingList scanned;
        nm_v2_argbuf_vft_scan_tier2(rawArgBuf, sizeof(rawArgBuf), scanned);
        assert(scanned.size() == 1u && scanned[0].locationIndex == 1u && scanned[0].vft == vft);

        printf("PASS: test_metal31_arch_compute_stride_and_atomic_texture\n");
    }
}

static void test_metal32_log_state_shader_logging_and_binary_archive(id<MTLDevice> dev) {
    @autoreleasepool {
        // 1. MTLLogStateDescriptor validation & defaults (matches Apple M4 empirical behavior).
        NSError *err = nil;
        MTLLogStateDescriptor *nilDesc = nil;
        id<MTLLogState> nilLs = [dev newLogStateWithDescriptor:nilDesc error:&err];
        assert(nilLs == nil && err != nil);
        assert([err.domain isEqualToString:MTLLogStateErrorDomain]);
        assert(err.code == (NSInteger)MTLLogStateErrorInvalid);

        MTLLogStateDescriptor *smallDesc = [[MTLLogStateDescriptor alloc] init];
        smallDesc.bufferSize = 512;
        err = nil;
        id<MTLLogState> smallLs = [dev newLogStateWithDescriptor:smallDesc error:&err];
        assert(smallLs == nil && err != nil);
        assert([err.domain isEqualToString:MTLLogStateErrorDomain]);
        assert(err.code == (NSInteger)MTLLogStateErrorInvalidSize);

        MTLLogStateDescriptor *lsDesc = [[MTLLogStateDescriptor alloc] init];
        assert(lsDesc.level == MTLLogLevelDebug);
        assert(lsDesc.bufferSize == 1048576);
        err = nil;
        id<MTLLogState> ls = [dev newLogStateWithDescriptor:lsDesc error:&err];
        assert(ls != nil && err == nil && [ls isKindOfClass:[NMV2LogState class]]);
        NMV2LogState *nmLs = (NMV2LogState *)ls;

        NSMutableArray<NSString *> *h1Msgs = [NSMutableArray array];
        __block int h2Count = 0;
        [ls addLogHandler:^(NSString *sub, NSString *cat, MTLLogLevel lvl, NSString *msg) {
            [h1Msgs addObject:[NSString stringWithFormat:@"%@|%@|%ld|%@",
                                                         sub ?: @"<nil>", cat ?: @"<nil>",
                                                         (long)lvl, msg ?: @""]];
        }];
        [ls addLogHandler:^(NSString *sub, NSString *cat, MTLLogLevel lvl, NSString *msg) {
            (void)sub; (void)cat; (void)lvl; (void)msg;
            h2Count += 1;
        }];
        assert(nmLs.nmv2HandlerCount == 2u);

        // 2. Wire-format NMLT v1 table + GPU log buffer decoder (scalar, signed i8, i64/u64, %v2hlf, %p, disabled).
        std::vector<uint8_t> table;
        auto put_u8 = [&](uint8_t v) { table.push_back(v); };
        auto put_u16 = [&](uint16_t v) { table.push_back(v & 0xFFu); table.push_back((v >> 8u) & 0xFFu); };
        auto put_u32 = [&](uint32_t v) {
            for (int k = 0; k < 4; ++k) table.push_back((v >> (k * 8)) & 0xFFu);
        };
        auto put_str = [&](const char *s) {
            const uint16_t n = (uint16_t)strlen(s);
            put_u16(n);
            table.insert(table.end(), s, s + n);
        };
        put_u32(NM_AIR_LOG_TABLE_MAGIC);
        put_u32(NM_AIR_LOG_TABLE_VERSION);
        put_u32(4u); // 4 sites
        // Site 0: os_log_default, Debug, "dbg val=%d c=%d"
        put_u8(0u); put_u8(1u); put_u16(2u);
        put_str(""); put_str(""); put_str("dbg val=%d c=%d");
        put_u8(NM_AIR_LOG_ARG_I32); put_u8(1u); put_u8(4u); put_u8(1u);
        put_u8(NM_AIR_LOG_ARG_I32); put_u8(1u); put_u8(1u); put_u8(1u);
        // Site 1: custom sub/cat, Error, "err i64=%ld u64=%lu"
        put_u8(NM_AIR_LOG_SITE_HAS_SUBSYSTEM | NM_AIR_LOG_SITE_HAS_CATEGORY); put_u8(4u); put_u16(2u);
        put_str("com.nm.sub"); put_str("cat_compute"); put_str("err i64=%ld u64=%lu");
        put_u8(NM_AIR_LOG_ARG_I64); put_u8(1u); put_u8(8u); put_u8(2u);
        put_u8(NM_AIR_LOG_ARG_I64); put_u8(1u); put_u8(8u); put_u8(2u);
        // Site 2: custom sub/cat, Fault, "fault v=%v2hlf p=%p"
        put_u8(NM_AIR_LOG_SITE_HAS_SUBSYSTEM | NM_AIR_LOG_SITE_HAS_CATEGORY); put_u8(5u); put_u16(2u);
        put_str("com.nm.sub"); put_str("cat_compute"); put_str("fault v=%v2hlf p=%p");
        put_u8(NM_AIR_LOG_ARG_F32); put_u8(2u); put_u8(4u); put_u8(2u);
        put_u8(NM_AIR_LOG_ARG_PTR); put_u8(1u); put_u8(8u); put_u8(2u);
        // Site 3: disabled
        put_u8(NM_AIR_LOG_SITE_DISABLED); put_u8(5u); put_u16(1u);
        put_str(""); put_str(""); put_str("disabled %d");
        put_u8(NM_AIR_LOG_ARG_I32); put_u8(1u); put_u8(4u); put_u8(1u);

        NSData *tableData = [NSData dataWithBytes:table.data() length:table.size()];
        std::vector<uint8_t> gpuBuf(1024u, 0u);
        size_t off = NM_AIR_LOG_BUF_HEADER_BYTES;
        auto append_rec = [&](uint32_t sid, uint32_t lvl, uint32_t site, const std::vector<uint32_t> &words) {
            NmAirLogRecordHeader rh{};
            rh.magic = NM_AIR_LOG_RECORD_MAGIC;
            rh.record_bytes = NM_AIR_LOG_RECORD_HDR_BYTES + (uint32_t)(words.size() * 4u);
            rh.shader_log_id = sid;
            rh.level_and_site = (lvl << 16u) | (site & 0xFFFFu);
            memcpy(gpuBuf.data() + off, &rh, sizeof(rh));
            off += sizeof(rh);
            if (!words.empty()) {
                memcpy(gpuBuf.data() + off, words.data(), words.size() * 4u);
                off += words.size() * 4u;
            }
        };
        append_rec(1u, 1u, 0u, {42u, (uint32_t)(uint8_t)(int8_t)-7});
        const uint64_t neg64 = (uint64_t)(int64_t)-9876543210LL;
        const uint64_t pos64 = 12345678901ULL;
        append_rec(1u, 4u, 1u, {(uint32_t)neg64, (uint32_t)(neg64 >> 32), (uint32_t)pos64, (uint32_t)(pos64 >> 32)});
        float f1 = 1.5f, f2 = 2.5f;
        uint32_t u1 = 0u, u2 = 0u;
        memcpy(&u1, &f1, 4u);
        memcpy(&u2, &f2, 4u);
        const uint64_t ptrVal = 0x1000003c500ULL;
        append_rec(1u, 5u, 2u, {u1, u2, (uint32_t)ptrVal, (uint32_t)(ptrVal >> 32)});
        append_rec(1u, 5u, 3u, {999u});

        NmAirLogBufferHeader bh{};
        bh.write_offset = (uint32_t)off;
        bh.capacity_bytes = (uint32_t)gpuBuf.size();
        bh.min_log_level = 1u;
        bh.dropped_count = 0u;
        memcpy(gpuBuf.data(), &bh, sizeof(bh));

        const NSUInteger nDecoded = nmv2_log_state_decode_buffer(
            gpuBuf.data(), gpuBuf.size(), @{@(1u): tableData}, nmLs);
        assert(nDecoded == 3u && h1Msgs.count == 3u && h2Count == 3);
        assert([h1Msgs[0] isEqualToString:@"<nil>|<nil>|1|dbg val=42 c=-7"]);
        assert([h1Msgs[1] isEqualToString:@"com.nm.sub|cat_compute|4|err i64=-9876543210 u64=12345678901"]);
        assert([h1Msgs[2] isEqualToString:@"com.nm.sub|cat_compute|5|fault v=1.500000,2.500000 p=0x1000003c500"]);

        // Re-decode with min_log_level = Error (4): only Error + Fault pass.
        bh.min_log_level = 4u;
        memcpy(gpuBuf.data(), &bh, sizeof(bh));
        [h1Msgs removeAllObjects];
        const NSUInteger nErrOnly = nmv2_log_state_decode_buffer(
            gpuBuf.data(), gpuBuf.size(), @{@(1u): tableData}, nmLs);
        assert(nErrOnly == 2u && h1Msgs.count == 2u);

        // 3. MTLCommandQueueDescriptor.logState + MTLCommandBufferDescriptor.logState override.
        MTLCommandQueueDescriptor *qd = [[MTLCommandQueueDescriptor alloc] init];
        qd.maxCommandBufferCount = 16;
        qd.logState = ls;
        id<MTLCommandQueue> q = [dev newCommandQueueWithDescriptor:qd];
        assert(q != nil);

        MTLLogStateDescriptor *cbLsDesc = [[MTLLogStateDescriptor alloc] init];
        cbLsDesc.level = MTLLogLevelError;
        cbLsDesc.bufferSize = 4096;
        id<MTLLogState> cbLs = [dev newLogStateWithDescriptor:cbLsDesc error:&err];
        assert(cbLs != nil);
        MTLCommandBufferDescriptor *cbd = [[MTLCommandBufferDescriptor alloc] init];
        cbd.logState = cbLs;
        id<MTLCommandBuffer> cb = [q commandBufferWithDescriptor:cbd];
        assert(cb != nil);
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);

        // 4. MTLCompileOptions 3.2 default version (nil options), explicit 3_2, enableLogging,
        //    maxTotalThreadsPerThreadgroup, mathMode.
        NSString *defaultArgs = nm_v2_host_test_msl_compile_args(nil, nil);
        assert([defaultArgs containsString:@"-std=metal3.2"]);
        MTLCompileOptions *opt32 = [[MTLCompileOptions alloc] init];
        opt32.languageVersion = MTLLanguageVersion3_2;
        opt32.enableLogging = YES;
        opt32.maxTotalThreadsPerThreadgroup = 128;
        opt32.mathMode = MTLMathModeRelaxed;
        opt32.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        assert(nm_v2_host_test_msl_options_supported_inprocess(opt32) == YES);
        NSString *ck32 = nil;
        NSString *args32 = nm_v2_host_test_msl_compile_args(opt32, &ck32);
        assert([args32 containsString:@"-std=metal3.2"]);
        assert([args32 containsString:@"-fmetal-enable-logging"]);
        assert([args32 containsString:@"-fmax-total-threads-per-threadgroup=128"]);
        assert([args32 containsString:@"-fmetal-math-mode=relaxed"]);
        assert([args32 containsString:@"-fmetal-math-fp32-functions=precise"]);

        // 5. MTLBinaryArchive Metal 3.2: Mesh pipeline roundtrip + FailOnBinaryArchiveMiss.
        MTLBinaryArchiveDescriptor *bad = [[MTLBinaryArchiveDescriptor alloc] init];
        id<MTLBinaryArchive> arc = [dev newBinaryArchiveWithDescriptor:bad error:&err];
        assert(arc != nil && err == nil);
        id<MTLFunction> objFn = make_synthetic_ir3_function(dev, @"m32_obj", MTLFunctionTypeObject);
        id<MTLFunction> meshFn = make_synthetic_ir3_function(dev, @"m32_mesh", MTLFunctionTypeMesh);
        id<MTLFunction> fragFn = make_synthetic_ir3_function(dev, @"m32_frag", MTLFunctionTypeFragment);
        assert(objFn && meshFn && fragFn);
        MTLMeshRenderPipelineDescriptor *mpd = [[MTLMeshRenderPipelineDescriptor alloc] init];
        mpd.objectFunction = objFn;
        mpd.meshFunction = meshFn;
        mpd.fragmentFunction = fragFn;
        mpd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        mpd.binaryArchives = @[arc];
        // Miss with FailOnBinaryArchiveMiss MUST fail closed.
        id<MTLFunction> ioObj = objFn, ioMesh = meshFn, ioFrag = fragFn;
        err = nil;
        assert(!nm_v2_mesh_lookup_binary_archive(dev, mpd, YES, &ioObj, &ioMesh, &ioFrag, &err));
        assert(err != nil);
        // Add mesh pipeline to archive, serialize, reload, and verify hit!
        err = nil;
        assert([arc addMeshRenderPipelineFunctionsWithDescriptor:mpd error:&err]);
        assert(err == nil);
        NSString *tmpPath = [NSTemporaryDirectory() stringByAppendingPathComponent:
            [NSString stringWithFormat:@"nmv2_m32_mesh_arc_%d.nmba", getpid()]];
        NSURL *tmpUrl = [NSURL fileURLWithPath:tmpPath];
        err = nil;
        assert([arc serializeToURL:tmpUrl error:&err]);
        MTLBinaryArchiveDescriptor *reloadDesc = [[MTLBinaryArchiveDescriptor alloc] init];
        reloadDesc.url = tmpUrl;
        id<MTLBinaryArchive> reloaded = [dev newBinaryArchiveWithDescriptor:reloadDesc error:&err];
        [[NSFileManager defaultManager] removeItemAtURL:tmpUrl error:nil];
        assert(reloaded != nil && err == nil);
        mpd.binaryArchives = @[reloaded];
        ioObj = objFn; ioMesh = meshFn; ioFrag = fragFn;
        err = nil;
        assert(nm_v2_mesh_lookup_binary_archive(dev, mpd, YES, &ioObj, &ioMesh, &ioFrag, &err));
        assert(ioObj != nil && ioMesh != nil && ioFrag != nil);

        // 6. MTLShaderValidation honest Disabled state (matching Apple M4 without validation layer)
        //    + permanent supportsMemorylessRenderTargets == NO redline.
        MTLComputePipelineDescriptor *cpd = [[MTLComputePipelineDescriptor alloc] init];
        cpd.computeFunction = make_synthetic_ir3_function(dev, @"m32_cs", MTLFunctionTypeKernel);
        cpd.maxTotalThreadsPerThreadgroup = 128;
        cpd.shaderValidation = MTLShaderValidationEnabled;
        id<MTLComputePipelineState> cpso = [dev newComputePipelineStateWithDescriptor:cpd options:0 reflection:nil error:&err];
        assert(cpso != nil);
        assert(cpso.maxTotalThreadsPerThreadgroup == 128u);
        assert(cpso.shaderValidation == MTLShaderValidationDisabled);
        assert([dev respondsToSelector:@selector(supportsMemorylessRenderTargets)] == NO ||
               ((BOOL (*)(id, SEL))objc_msgSend)(dev, @selector(supportsMemorylessRenderTargets)) == NO);

        printf("PASS: test_metal32_log_state_shader_logging_and_binary_archive\n");
    }
}

static void test_qa_fifo_completion_and_vft_tpg_spec_guards(id<MTLDevice> dev) {
    @autoreleasepool {
        // 1. Bug #3 regression: multi-CB same-queue FIFO completion visibility.
        //    Waiting ONLY on the last CB (including trailing empty CB and mixed
        //    handlers/blits) MUST guarantee every earlier CB on the same queue has
        //    already published status == MTLCommandBufferStatusCompleted (4) and
        //    never leaves an earlier CB stuck at Scheduled (3).
        id<MTLCommandQueue> q = [dev newCommandQueue];
        assert(q != nil);
        id<MTLBuffer> src = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        id<MTLBuffer> dst = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        assert(src != nil && dst != nil);

        for (int iter = 0; iter < 40; ++iter) {
            NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:8];
            std::atomic<uint32_t> handlerCount{0u};
            std::atomic<uint32_t> *pHandlerCount = &handlerCount;
            for (int i = 0; i < 6; ++i) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                assert(cb != nil);
                if (i != 5) {
                    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
                    [be copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:256];
                    [be endEncoding];
                }
                if ((i & 1) == 0) {
                    [cb addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull c) {
                        assert(c.status == MTLCommandBufferStatusCompleted);
                        pHandlerCount->fetch_add(1u, std::memory_order_release);
                    }];
                }
                [cb commit];
                [cbs addObject:cb];
            }
            // Wait ONLY on the trailing empty CB (iter even) or trailing work CB (iter odd).
            id<MTLCommandBuffer> tail = [q commandBuffer];
            assert(tail != nil);
            if ((iter & 1) == 1) {
                id<MTLBlitCommandEncoder> be = [tail blitCommandEncoder];
                [be copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:256];
                [be endEncoding];
            }
            [tail commit];
            [cbs addObject:tail];

            [tail waitUntilCompleted];
            // Immediately upon [tail waitUntilCompleted] returning, EVERY earlier CB on
            // the same queue MUST ALREADY report MTLCommandBufferStatusCompleted (4)!
            for (NSUInteger idx = 0; idx < cbs.count; ++idx) {
                assert(cbs[idx].status == MTLCommandBufferStatusCompleted);
            }
            // Drain earlier callback-queue handlers before checking handlerCount & queue counter.
            for (NSUInteger idx = 0; idx < cbs.count; ++idx) {
                [cbs[idx] waitUntilCompleted];
            }
            assert(handlerCount.load(std::memory_order_acquire) == 3u);
            assert(nm_v2_host_test_queue_pending_completion_count(q) == 0ULL);
        }

        // Simultaneous direct-wait on cb0 + async cb1 + trailing empty cb2 on same queue.
        for (int iter = 0; iter < 25; ++iter) {
            id<MTLCommandBuffer> cb0 = [q commandBuffer];
            id<MTLBlitCommandEncoder> b0 = [cb0 blitCommandEncoder];
            [b0 copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:512];
            [b0 endEncoding];
            [cb0 commit];

            id<MTLCommandBuffer> cb1 = [q commandBuffer];
            id<MTLBlitCommandEncoder> b1 = [cb1 blitCommandEncoder];
            [b1 copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:512];
            [b1 endEncoding];
            [cb1 commit];

            id<MTLCommandBuffer> cb2 = [q commandBuffer];
            [cb2 commit];

            dispatch_group_t grp = dispatch_group_create();
            dispatch_group_async(grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                [cb0 waitUntilCompleted];
                assert(cb0.status == MTLCommandBufferStatusCompleted);
            });
            [cb2 waitUntilCompleted];
            assert(cb0.status == MTLCommandBufferStatusCompleted);
            assert(cb1.status == MTLCommandBufferStatusCompleted);
            assert(cb2.status == MTLCommandBufferStatusCompleted);
            dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
            assert(nm_v2_host_test_queue_pending_completion_count(q) == 0ULL);
        }

        // 2. Bug #5 + Bug #2 regression: VFT-specialized PSO never enters CS-TPG-SPEC
        //    and subgroup Compute PSO reports threadExecutionWidth == 32.
        assert(nm_v2_host_test_vft_tpg_spec_and_simd32_width(dev) == YES);

        // 3. QA Round-2 Bug #R2-3 regression: identical IR3 / _bitCodeHash with different
        //    maxTotalThreadsPerThreadgroup (128 vs 0) or _logTableData MUST NOT alias in _pipelineCache.
        assert(nm_v2_host_test_qa_r2_compute_cache_key_max_tpg_and_log_table(dev) == YES);

        printf("PASS: test_qa_fifo_completion_and_vft_tpg_spec_guards\n");
    }
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"
static void test_metal4_core_execution_and_unified_encoders(id<MTLDevice> dev) {
    @autoreleasepool {
        NSError *err = nil;

        // 1. MTL4CommandQueue + descriptor + custom feedbackQueue + residency sets + events
        dispatch_queue_t fbQueue = dispatch_queue_create("nmv2.test.m4.fb", DISPATCH_QUEUE_SERIAL);
        MTL4CommandQueueDescriptor *qDesc = [[MTL4CommandQueueDescriptor alloc] init];
        qDesc.label = @"m4_test_queue";
        qDesc.feedbackQueue = fbQueue;
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:qDesc error:&err];
        // Work around Apple macOS 27.3 Metal.framework bug where MTL4CommandQueueDescriptor's
        // `assign` feedbackQueue property calls dispatch_release in -dealloc without retaining
        // in -setFeedbackQueue: (reproduces identically on Apple M4 AGX).
        qDesc.feedbackQueue = nil;
        assert(q4 != nil && err == nil);
        assert([q4.label isEqualToString:@"m4_test_queue"]);
        assert(q4.device == dev);

        id<MTL4CommandQueue> q4Default = [dev newMTL4CommandQueue];
        assert(q4Default != nil);

        MTLResidencySetDescriptor *rsDesc = [[MTLResidencySetDescriptor alloc] init];
        rsDesc.initialCapacity = 8;
        id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rsDesc error:&err];
        assert(rs != nil && err == nil);
        id<MTLBuffer> bufA = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        assert(bufA != nil && bufB != nil && bufA.gpuAddress != 0ULL && bufB.gpuAddress != 0ULL);
        [rs addAllocation:bufA];
        [rs addAllocation:bufB];
        [rs commit];
        [q4 addResidencySet:rs];

        // 2. MTL4ArgumentTable validation + address/stride/texture/sampler/resource bindings
        MTL4ArgumentTableDescriptor *badAtDesc = [[MTL4ArgumentTableDescriptor alloc] init];
        badAtDesc.maxBufferBindCount = 999;
        id<MTL4ArgumentTable> badAt = [dev newArgumentTableWithDescriptor:badAtDesc error:&err];
        assert(badAt == nil && err != nil);
        err = nil;

        MTL4ArgumentTableDescriptor *atDesc = [[MTL4ArgumentTableDescriptor alloc] init];
        atDesc.label = @"m4_arg_table";
        atDesc.maxBufferBindCount = 8;
        atDesc.maxTextureBindCount = 8;
        atDesc.maxSamplerStateBindCount = 4;
        atDesc.supportAttributeStrides = YES;
        atDesc.initializeBindings = YES;
        id<MTL4ArgumentTable> argTable = [dev newArgumentTableWithDescriptor:atDesc error:&err];
        assert(argTable != nil && err == nil);
        assert([argTable.label isEqualToString:@"m4_arg_table"]);
        assert(argTable.device == dev);

        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                      width:16
                                                                                     height:16
                                                                                  mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
        id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
        assert(tex != nil);
        MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
        id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];
        assert(smp != nil);

        [argTable setAddress:bufA.gpuAddress atIndex:0];
        [argTable setAddress:(bufB.gpuAddress + 256ULL) attributeStride:16 atIndex:1];
        [argTable setTexture:tex.gpuResourceID atIndex:0];
        [argTable setSamplerState:smp.gpuResourceID atIndex:0];

        // 3. MTLTextureViewPool roundtrip
        MTLResourceViewPoolDescriptor *vpDesc = [[MTLResourceViewPoolDescriptor alloc] init];
        vpDesc.label = @"m4_view_pool";
        vpDesc.resourceViewCount = 8;
        id<MTLTextureViewPool> poolA = [dev newTextureViewPoolWithDescriptor:vpDesc error:&err];
        id<MTLTextureViewPool> poolB = [dev newTextureViewPoolWithDescriptor:vpDesc error:&err];
        assert(poolA != nil && poolB != nil && err == nil);
        assert(poolA.resourceViewCount == 8u);
        assert(poolA.baseResourceID._impl != 0ULL);
        MTLResourceID v0 = [poolA setTextureView:tex atIndex:0];
        assert(v0._impl == poolA.baseResourceID._impl);
        MTLResourceID v1 = [poolA setTextureViewFromBuffer:bufA descriptor:td offset:0 bytesPerRow:64 atIndex:1];
        assert(v1._impl == poolA.baseResourceID._impl + 1ULL);
        MTLResourceID copied = [poolB copyResourceViewsFromPool:poolA sourceRange:NSMakeRange(0, 2) destinationIndex:2];
        assert(copied._impl == poolB.baseResourceID._impl + 2ULL);
        [argTable setTexture:copied atIndex:1];

        // 4. MTL4CommandAllocator + MTL4CommandBuffer + Unified Compute/Blit + Feedback
        MTL4CommandAllocatorDescriptor *allocDesc = [[MTL4CommandAllocatorDescriptor alloc] init];
        allocDesc.label = @"m4_alloc";
        id<MTL4CommandAllocator> allocator = [dev newCommandAllocatorWithDescriptor:allocDesc error:&err];
        assert(allocator != nil && err == nil);
        assert([allocator.label isEqualToString:@"m4_alloc"]);
        assert(allocator.allocatedSize >= 16384ULL);

        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        assert(cb4 != nil);
        cb4.label = @"m4_cb0";
        assert([cb4.label isEqualToString:@"m4_cb0"]);

        // Cannot create encoders before beginCommandBufferWithAllocator:
        assert([cb4 computeCommandEncoder] == nil);

        [cb4 beginCommandBufferWithAllocator:allocator];
        [cb4 useResidencySet:rs];
        [cb4 pushDebugGroup:@"m4_unified_pass"];

        id<MTL4ComputeCommandEncoder> ce = [cb4 computeCommandEncoder];
        assert(ce != nil);
        ce.label = @"m4_ce";
        [ce setArgumentTable:argTable];
        [ce fillBuffer:bufA range:NSMakeRange(0, 256) value:0x5A];
        [ce barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
        [ce copyFromBuffer:bufA sourceOffset:0 toBuffer:bufB destinationOffset:0 size:256];
        [ce setThreadgroupMemoryLength:1024 atIndex:0];
        [ce endEncoding];

        // Render pass with Suspending + Resuming options
        MTL4RenderPassDescriptor *rpd4 = [[MTL4RenderPassDescriptor alloc] init];
        rpd4.colorAttachments[0].texture = tex;
        rpd4.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd4.colorAttachments[0].storeAction = MTLStoreActionStore;
        rpd4.colorAttachments[0].clearColor = MTLClearColorMake(0.25, 0.5, 0.75, 1.0);
        id<MTL4RenderCommandEncoder> re1 = [cb4 renderCommandEncoderWithDescriptor:rpd4 options:MTL4RenderEncoderOptionSuspending];
        assert(re1 != nil);
        [re1 setArgumentTable:argTable atStages:(MTLRenderStageVertex | MTLRenderStageFragment)];
        [re1 setViewport:(MTLViewport){0, 0, 16, 16, 0, 1}];
        [re1 setScissorRect:(MTLScissorRect){0, 0, 16, 16}];
        [re1 barrierAfterEncoderStages:MTLStageVertex beforeEncoderStages:MTLStageFragment visibilityOptions:MTL4VisibilityOptionNone];
        [re1 endEncoding];

        id<MTL4RenderCommandEncoder> re2 = [cb4 renderCommandEncoderWithDescriptor:rpd4 options:MTL4RenderEncoderOptionResuming];
        assert(re2 != nil);
        [re2 endEncoding];

        [cb4 popDebugGroup];
        [cb4 endCommandBuffer];

        // Commit with MTL4CommitOptions feedback handler + shared event sync
        dispatch_semaphore_t fbSem = dispatch_semaphore_create(0);
        __block BOOL fbCalled = NO;
        __block NSError *fbErr = nil;
        MTL4CommitOptions *cOpts = [[MTL4CommitOptions alloc] init];
        [cOpts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
            fbErr = feedback.error;
            fbCalled = YES;
            dispatch_semaphore_signal(fbSem);
        }];
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        assert(ev != nil);
        id<MTL4CommandBuffer> cbs[1] = { cb4 };
        [q4 commit:cbs count:1 options:cOpts];
        [q4 signalEvent:ev value:1ULL];
        assert(dispatch_semaphore_wait(fbSem, dispatch_time(DISPATCH_TIME_NOW, 10LL * NSEC_PER_SEC)) == 0);
        assert(fbCalled && fbErr == nil);

        // 5. MTL4AccelerationStructureDescriptor sizes query via Metal 4 triangle geometry
        MTL4AccelerationStructureTriangleGeometryDescriptor *tri4 =
            [[MTL4AccelerationStructureTriangleGeometryDescriptor alloc] init];
        tri4.vertexBuffer = MTL4BufferRangeMake(bufA.gpuAddress, 256);
        tri4.vertexFormat = MTLAttributeFormatFloat3;
        tri4.vertexStride = 12;
        tri4.triangleCount = 2;
        MTL4PrimitiveAccelerationStructureDescriptor *prim4 =
            [[MTL4PrimitiveAccelerationStructureDescriptor alloc] init];
        prim4.geometryDescriptors = @[tri4];
        MTLAccelerationStructureSizes asSizes = [dev accelerationStructureSizesWithDescriptor:prim4];
        assert(asSizes.accelerationStructureSize > 0u);

        // 6. Allocator reset invalidates previously recorded CB; re-committing reports error cleanly
        [allocator reset];
        dispatch_semaphore_t errSem = dispatch_semaphore_create(0);
        __block NSError *resetErr = nil;
        MTL4CommitOptions *errOpts = [[MTL4CommitOptions alloc] init];
        [errOpts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
            resetErr = feedback.error;
            dispatch_semaphore_signal(errSem);
        }];
        [q4 commit:cbs count:1 options:errOpts];
        assert(dispatch_semaphore_wait(errSem, dispatch_time(DISPATCH_TIME_NOW, 10LL * NSEC_PER_SEC)) == 0);
        assert(resetErr != nil);

        [q4 removeResidencySet:rs];
        printf("PASS: test_metal4_core_execution_and_unified_encoders\n");
    }
}

static void test_metal4_compiler_archive_and_counter_heap(id<MTLDevice> dev) {
    @autoreleasepool {
        NSError *err = nil;

        // 1. MTL4CounterHeap creation, sizeOfCounterHeapEntry, queryTimestampFrequency,
        //    GPU writeTimestampIntoHeap + resolveCounterHeap + CPU resolve/invalidate.
        assert([dev queryTimestampFrequency] == 1000000000ULL);
        assert([dev sizeOfCounterHeapEntry:MTL4CounterHeapTypeTimestamp] == sizeof(MTL4TimestampHeapEntry));
        assert([dev sizeOfCounterHeapEntry:MTL4CounterHeapTypeInvalid] == 0u);

        MTL4CounterHeapDescriptor *badChd = [[MTL4CounterHeapDescriptor alloc] init];
        badChd.type = MTL4CounterHeapTypeInvalid;
        badChd.count = 4;
        assert([dev newCounterHeapWithDescriptor:badChd error:&err] == nil && err != nil);
        err = nil;

        MTL4CounterHeapDescriptor *chd = [[MTL4CounterHeapDescriptor alloc] init];
        chd.type = MTL4CounterHeapTypeTimestamp;
        chd.count = 8;
        id<MTL4CounterHeap> ch = [dev newCounterHeapWithDescriptor:chd error:&err];
        assert(ch != nil && err == nil);
        ch.label = @"m4_ts_heap";
        assert([ch.label isEqualToString:@"m4_ts_heap"]);
        assert(ch.count == 8u && ch.type == MTL4CounterHeapTypeTimestamp);

        id<MTLBuffer> resolvedBuf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        assert(resolvedBuf != nil && resolvedBuf.gpuAddress != 0ULL);
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        [cb4 beginCommandBufferWithAllocator:alloc];
        [cb4 writeTimestampIntoHeap:ch atIndex:0];
        id<MTL4ComputeCommandEncoder> ce = [cb4 computeCommandEncoder];
        [ce writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:ch atIndex:1];
        [ce endEncoding];
        [cb4 resolveCounterHeap:ch
                      withRange:NSMakeRange(0, 2)
                     intoBuffer:MTL4BufferRangeMake(resolvedBuf.gpuAddress, 64)
                      waitFence:nil
                    updateFence:nil];
        [cb4 endCommandBuffer];

        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block NSError *commitErr = nil;
        MTL4CommitOptions *opts = [[MTL4CommitOptions alloc] init];
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
            commitErr = feedback.error;
            dispatch_semaphore_signal(sem);
        }];
        id<MTL4CommandBuffer> cbs[1] = { cb4 };
        [q4 commit:cbs count:1 options:opts];
        assert(dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 10LL * NSEC_PER_SEC)) == 0);
        assert(commitErr == nil);

        NSData *tsData = [ch resolveCounterRange:NSMakeRange(0, 2)];
        assert(tsData != nil && tsData.length == 2u * sizeof(MTL4TimestampHeapEntry));
        [ch invalidateCounterRange:NSMakeRange(0, 2)];
        NSData *cleared = [ch resolveCounterRange:NSMakeRange(0, 2)];
        assert(cleared != nil && cleared.length == 16u);
        const uint64_t *zvals = (const uint64_t *)cleared.bytes;
        assert(zvals[0] == 0ULL && zvals[1] == 0ULL);
        assert([ch resolveCounterRange:NSMakeRange(7, 4)] == nil); // OOB rejected

        // 2. MTL4PipelineDataSetSerializer + MTL4Compiler + honest ML rejection + MTL4Archive
        MTL4PipelineDataSetSerializerDescriptor *serDesc =
            [[MTL4PipelineDataSetSerializerDescriptor alloc] init];
        serDesc.configuration =
            MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors |
            MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
        id<MTL4PipelineDataSetSerializer> serializer =
            [dev newPipelineDataSetSerializerWithDescriptor:serDesc];
        assert(serializer != nil);

        MTL4CompilerDescriptor *cDesc = [[MTL4CompilerDescriptor alloc] init];
        cDesc.label = @"m4_compiler";
        cDesc.pipelineDataSetSerializer = serializer;
        id<MTL4Compiler> compiler = [dev newCompilerWithDescriptor:cDesc error:&err];
        assert(compiler != nil && err == nil);
        assert(compiler.device == dev);
        assert([compiler.label isEqualToString:@"m4_compiler"]);
        assert(compiler.pipelineDataSetSerializer == serializer);

        // Async task & honest fail-closed ML pipeline
        MTL4MachineLearningPipelineDescriptor *mlDesc =
            [[MTL4MachineLearningPipelineDescriptor alloc] init];
        assert([compiler newMachineLearningPipelineStateWithDescriptor:mlDesc error:&err] == nil && err != nil);
        err = nil;

        __block BOOL mlCbRan = NO;
        __block NSError *mlCbErr = nil;
        id<MTL4CompilerTask> mlTask =
            [compiler newMachineLearningPipelineStateWithDescriptor:mlDesc
                                                  completionHandler:^(id<MTL4MachineLearningPipelineState> pso, NSError *e) {
                assert(pso == nil);
                mlCbErr = e;
                mlCbRan = YES;
            }];
        assert(mlTask != nil && mlTask.compiler == compiler);
        [mlTask waitUntilCompleted];
        assert(mlTask.status == MTL4CompilerTaskStatusFinished && mlCbRan && mlCbErr != nil);

        // Pipeline script JSON + archive serialize/reload via MTL4Archive
        NSData *script = [serializer serializeAsPipelinesScriptWithError:&err];
        assert(script != nil && err == nil);
        id parsed = [NSJSONSerialization JSONObjectWithData:script options:0 error:&err];
        assert([parsed isKindOfClass:[NSDictionary class]] && err == nil);

        NSURL *tmpUrl = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:
            [NSString stringWithFormat:@"nmv2_m4_arch_%d.nmba", getpid()]]];
        assert([serializer serializeAsArchiveAndFlushToURL:tmpUrl error:&err] == YES && err == nil);
        id<MTL4Archive> arch = [dev newArchiveWithURL:tmpUrl error:&err];
        assert(arch != nil && err == nil);
        arch.label = @"m4_reloaded_archive";
        assert([arch.label isEqualToString:@"m4_reloaded_archive"]);
        [[NSFileManager defaultManager] removeItemAtURL:tmpUrl error:nil];

        // 3. Bug #R3-1 regression: MTL4Compiler / MTL4Archive / MTL4AccelerationStructure /
        //    MTL4CounterHeap / MTLTensor must never forward nil label to Apple descriptors or
        //    backing objects (macOS 27.3 MTL{Compute,Render}PipelineDescriptorInternal assert
        //    `label must not be nil.` and SIGABRT).
        {
            Class libCls = objc_getClass("NMV2Library");
            assert(libCls != Nil);
            id<MTLLibrary> synthLib = [[libCls alloc] init];
            Ivar devIv = class_getInstanceVariable(libCls, "_device");
            Ivar fnsIv = class_getInstanceVariable(libCls, "_functions");
            assert(devIv != nullptr && fnsIv != nullptr);
            object_setIvar(synthLib, devIv, dev);
            NSMutableDictionary *fns = [NSMutableDictionary dictionary];
            fns[@"m4_nil_cs"] = make_synthetic_ir3_function(dev, @"m4_nil_cs", MTLFunctionTypeKernel);
            fns[@"m4_nil_vs"] = make_synthetic_ir3_function(dev, @"m4_nil_vs", MTLFunctionTypeVertex);
            fns[@"m4_nil_fs"] = make_synthetic_ir3_function(dev, @"m4_nil_fs", MTLFunctionTypeFragment);
            fns[@"m4_nil_obj"] = make_synthetic_ir3_function(dev, @"m4_nil_obj", MTLFunctionTypeObject);
            fns[@"m4_nil_mesh"] = make_synthetic_ir3_function(dev, @"m4_nil_mesh", MTLFunctionTypeMesh);
            object_setIvar(synthLib, fnsIv, fns);

            MTL4CompilerDescriptor *nilCompDesc = [[MTL4CompilerDescriptor alloc] init];
            nilCompDesc.label = nil;
            nilCompDesc.pipelineDataSetSerializer = serializer;
            err = nil;
            id<MTL4Compiler> nilComp = [dev newCompilerWithDescriptor:nilCompDesc error:&err];
            assert(nilComp != nil && err == nil && nilComp.label == nil);

            // Compute pipeline with nil label (direct + specialized descriptor with nil specializedName)
            MTL4LibraryFunctionDescriptor *csFd = [[MTL4LibraryFunctionDescriptor alloc] init];
            csFd.library = synthLib;
            csFd.name = @"m4_nil_cs";
            MTL4ComputePipelineDescriptor *csDesc4 = [[MTL4ComputePipelineDescriptor alloc] init];
            csDesc4.label = nil;
            csDesc4.computeFunctionDescriptor = csFd;
            err = nil;
            id<MTLComputePipelineState> csPso =
                [nilComp newComputePipelineStateWithDescriptor:csDesc4 compilerTaskOptions:nil error:&err];
            assert(csPso != nil && err == nil);

            MTL4SpecializedFunctionDescriptor *specCsFd = [[MTL4SpecializedFunctionDescriptor alloc] init];
            specCsFd.functionDescriptor = csFd;
            specCsFd.specializedName = nil;
            specCsFd.constantValues = nil;
            MTL4ComputePipelineDescriptor *specCsDesc4 = [[MTL4ComputePipelineDescriptor alloc] init];
            specCsDesc4.label = nil;
            specCsDesc4.computeFunctionDescriptor = specCsFd;
            err = nil;
            id<MTLComputePipelineState> specCsPso =
                [nilComp newComputePipelineStateWithDescriptor:specCsDesc4 compilerTaskOptions:nil error:&err];
            assert(specCsPso != nil && err == nil);

            // Render pipeline with nil label + specialization with nil label
            MTL4LibraryFunctionDescriptor *vsFd = [[MTL4LibraryFunctionDescriptor alloc] init];
            vsFd.library = synthLib;
            vsFd.name = @"m4_nil_vs";
            MTL4LibraryFunctionDescriptor *fsFd = [[MTL4LibraryFunctionDescriptor alloc] init];
            fsFd.library = synthLib;
            fsFd.name = @"m4_nil_fs";
            MTL4RenderPipelineDescriptor *rpDesc4 = [[MTL4RenderPipelineDescriptor alloc] init];
            rpDesc4.label = nil;
            rpDesc4.vertexFunctionDescriptor = vsFd;
            rpDesc4.fragmentFunctionDescriptor = fsFd;
            rpDesc4.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
            err = nil;
            id<MTLRenderPipelineState> rpPso =
                [nilComp newRenderPipelineStateWithDescriptor:rpDesc4 compilerTaskOptions:nil error:&err];
            assert(rpPso != nil && err == nil);

            MTL4RenderPipelineDescriptor *rpSpec4 = [[MTL4RenderPipelineDescriptor alloc] init];
            rpSpec4.label = nil;
            rpSpec4.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            err = nil;
            id<MTLRenderPipelineState> rpSpecPso =
                [nilComp newRenderPipelineStateBySpecializationWithDescriptor:rpSpec4 pipeline:rpPso error:&err];
            assert(rpSpecPso != nil && err == nil);

            // Mesh render pipeline with nil label
            MTL4LibraryFunctionDescriptor *objFd = [[MTL4LibraryFunctionDescriptor alloc] init];
            objFd.library = synthLib;
            objFd.name = @"m4_nil_obj";
            MTL4LibraryFunctionDescriptor *meshFd = [[MTL4LibraryFunctionDescriptor alloc] init];
            meshFd.library = synthLib;
            meshFd.name = @"m4_nil_mesh";
            MTL4MeshRenderPipelineDescriptor *mpDesc4 = [[MTL4MeshRenderPipelineDescriptor alloc] init];
            mpDesc4.label = nil;
            mpDesc4.objectFunctionDescriptor = objFd;
            mpDesc4.meshFunctionDescriptor = meshFd;
            mpDesc4.fragmentFunctionDescriptor = fsFd;
            mpDesc4.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
            err = nil;
            id<MTLRenderPipelineState> mpPso =
                [nilComp newRenderPipelineStateWithDescriptor:mpDesc4 compilerTaskOptions:nil error:&err];
            // Translation of MTL4MeshRenderPipelineDescriptor with label=nil MUST NOT SIGABRT;
            // in NM_V2_NO_AIR_COMPILER host builds, synthetic IR3 functions lack AIR [[mesh]] metadata
            // and fail cleanly inside nmv2_mesh_new_render_pipeline_state.
            assert(mpPso != nil || (err != nil && [err.localizedDescription containsString:@"[[mesh]] AIR metadata"]));

            // Archive / CounterHeap / Tensor / Accel geometry descriptors with nil label
            arch.label = nil;
            assert(arch.label == nil);
            ch.label = nil;
            assert(ch.label == nil);
            {
                const NSInteger d1[1] = {16};
                MTLTensorDescriptor *nilTd = [[MTLTensorDescriptor alloc] init];
                nilTd.dataType = MTLTensorDataTypeFloat32;
                nilTd.dimensions = [[MTLTensorExtents alloc] initWithRank:1 values:d1];
                err = nil;
                id<MTLTensor> nilTensor = [dev newTensorWithDescriptor:nilTd error:&err];
                assert(nilTensor != nil && err == nil);
                nilTensor.label = nil;
                assert(nilTensor.label == nil);
            }
            {
                MTL4AccelerationStructureTriangleGeometryDescriptor *triNil =
                    [[MTL4AccelerationStructureTriangleGeometryDescriptor alloc] init];
                triNil.label = nil;
                triNil.vertexBuffer = MTL4BufferRangeMake(resolvedBuf.gpuAddress, 256);
                triNil.vertexFormat = MTLAttributeFormatFloat3;
                triNil.vertexStride = 12;
                triNil.triangleCount = 1;
                MTL4AccelerationStructureBoundingBoxGeometryDescriptor *bbNil =
                    [[MTL4AccelerationStructureBoundingBoxGeometryDescriptor alloc] init];
                bbNil.label = nil;
                bbNil.boundingBoxBuffer = MTL4BufferRangeMake(resolvedBuf.gpuAddress, 256);
                bbNil.boundingBoxStride = 24;
                bbNil.boundingBoxCount = 1;
                MTL4PrimitiveAccelerationStructureDescriptor *primTriNil =
                    [[MTL4PrimitiveAccelerationStructureDescriptor alloc] init];
                primTriNil.geometryDescriptors = @[triNil];
                MTLAccelerationStructureSizes szTri = [dev accelerationStructureSizesWithDescriptor:primTriNil];
                assert(szTri.accelerationStructureSize > 0u);
                MTL4PrimitiveAccelerationStructureDescriptor *primBbNil =
                    [[MTL4PrimitiveAccelerationStructureDescriptor alloc] init];
                primBbNil.geometryDescriptors = @[bbNil];
                MTLAccelerationStructureSizes szBb = [dev accelerationStructureSizesWithDescriptor:primBbNil];
                (void)szBb; // Bounding-box translation with label=nil completes without SIGABRT.
            }
        }

        printf("PASS: test_metal4_compiler_archive_and_counter_heap\n");
    }
}

static void test_metal4_tensors_and_gpu_copy(id<MTLDevice> dev) {
    @autoreleasepool {
        NSError *err = nil;

        // 1. Standalone 3D Float32 tensor + tensorSizeAndAlignWithDescriptor + CPU strided slice I/O
        const NSInteger d3[3] = {4, 3, 2}; // 4x3x2 = 24 floats = 96B -> aligned 128B
        MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
        td.dataType = MTLTensorDataTypeFloat32;
        td.dimensions = [[MTLTensorExtents alloc] initWithRank:3 values:d3];
        td.usage = MTLTensorUsageCompute | MTLTensorUsageRender;
        td.storageMode = MTLStorageModeShared;

        MTLSizeAndAlign sa = [dev tensorSizeAndAlignWithDescriptor:td];
        assert(sa.size == 128u && sa.align == 64u);

        id<MTLTensor> tA = [dev newTensorWithDescriptor:td error:&err];
        assert(tA != nil && err == nil);
        assert(tA.buffer == nil && tA.strides == nil);
        assert(tA.gpuResourceID._impl != 0ULL);
        assert(tA.dataType == MTLTensorDataTypeFloat32);
        assert(tA.dimensions.rank == 3u && [tA.dimensions extentAtDimensionIndex:0] == 4);

        float srcVals[24];
        for (int i = 0; i < 24; ++i) srcVals[i] = (float)(i + 1) * 1.5f;
        const NSInteger zero3[3] = {0, 0, 0};
        const NSInteger packed3[3] = {1, 4, 12};
        MTLTensorExtents *eZero = [[MTLTensorExtents alloc] initWithRank:3 values:zero3];
        MTLTensorExtents *eFull = [[MTLTensorExtents alloc] initWithRank:3 values:d3];
        MTLTensorExtents *ePacked = [[MTLTensorExtents alloc] initWithRank:3 values:packed3];
        [tA replaceSliceOrigin:eZero sliceDimensions:eFull withBytes:srcVals strides:ePacked];

        // Read back a 2x2x2 sub-slice starting at origin (1, 1, 0)
        const NSInteger subOrig[3] = {1, 1, 0};
        const NSInteger subDims[3] = {2, 2, 2};
        const NSInteger subStr[3]  = {1, 2, 4};
        float subOut[8] = {};
        [tA getBytes:subOut
             strides:[[MTLTensorExtents alloc] initWithRank:3 values:subStr]
     fromSliceOrigin:[[MTLTensorExtents alloc] initWithRank:3 values:subOrig]
     sliceDimensions:[[MTLTensorExtents alloc] initWithRank:3 values:subDims]];
        // Expected: (1,1,0)=idx 5, (2,1,0)=idx 6, (1,2,0)=idx 9, (2,2,0)=idx 10, (1,1,1)=idx 17, ...
        assert(subOut[0] == srcVals[5] && subOut[1] == srcVals[6]);
        assert(subOut[2] == srcVals[9] && subOut[3] == srcVals[10]);
        assert(subOut[4] == srcVals[17] && subOut[7] == srcVals[22]);

        // 2. Buffer-backed strided 2D BFloat16/Float16/Int8/UInt16/Int32 tensors + GPU copyFromTensor
        const NSInteger d2[2] = {4, 3};
        const NSInteger str2[2] = {1, 8}; // padded row stride of 8 elements (vs width 4)
        MTLTensorDescriptor *tdStrided = [[MTLTensorDescriptor alloc] init];
        tdStrided.dataType = MTLTensorDataTypeFloat32;
        tdStrided.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:d2];
        tdStrided.strides = [[MTLTensorExtents alloc] initWithRank:2 values:str2];
        tdStrided.usage = MTLTensorUsageCompute;

        id<MTLBuffer> backing = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        assert(backing != nil);
        id<MTLTensor> tB = [backing newTensorWithDescriptor:tdStrided offset:64 error:&err];
        assert(tB != nil && err == nil);
        assert(tB.buffer == backing && tB.bufferOffset == 64u && tB.strides != nil);
        assert([tB.strides extentAtDimensionIndex:1] == 8);

        // Bind both tensors into MTL4ArgumentTable via setResource:atBufferIndex: AND encode GPU copyFromTensor
        MTL4ArgumentTableDescriptor *atd = [[MTL4ArgumentTableDescriptor alloc] init];
        atd.maxBufferBindCount = 4;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
        assert(at != nil && err == nil);
        [at setResource:tA.gpuResourceID atBufferIndex:0];
        [at setResource:tB.gpuResourceID atBufferIndex:1];

        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        [cb4 beginCommandBufferWithAllocator:alloc];
        id<MTL4ComputeCommandEncoder> ce = [cb4 computeCommandEncoder];
        [ce setArgumentTable:at];
        // Copy slice [4, 3, 1] from tA (3D) into tB (2D strided [4, 3] with stride [1, 8])!
        const NSInteger sOrig3[3] = {0, 0, 1};
        const NSInteger sDims3[3] = {4, 3, 1};
        const NSInteger dOrig2[2] = {0, 0};
        [ce copyFromTensor:tA
              sourceOrigin:[[MTLTensorExtents alloc] initWithRank:3 values:sOrig3]
          sourceDimensions:[[MTLTensorExtents alloc] initWithRank:3 values:sDims3]
                  toTensor:tB
         destinationOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:dOrig2]
     destinationDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:d2]];
        [ce endEncoding];
        [cb4 endCommandBuffer];

        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block NSError *cErr = nil;
        MTL4CommitOptions *opts = [[MTL4CommitOptions alloc] init];
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
            cErr = feedback.error;
            dispatch_semaphore_signal(sem);
        }];
        id<MTL4CommandBuffer> cbs[1] = { cb4 };
        [q4 commit:cbs count:1 options:opts];
        assert(dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 10LL * NSEC_PER_SEC)) == 0);
        assert(cErr == nil);

        // 3. Verify all supported data types + invalid descriptor rejection
        const MTLTensorDataType supportedTypes[] = {
            MTLTensorDataTypeFloat32, MTLTensorDataTypeFloat16, MTLTensorDataTypeBFloat16,
            MTLTensorDataTypeInt8, MTLTensorDataTypeUInt8,
            MTLTensorDataTypeInt16, MTLTensorDataTypeUInt16,
            MTLTensorDataTypeInt32, MTLTensorDataTypeUInt32,
        };
        const NSInteger d1[1] = {8};
        for (MTLTensorDataType dt : supportedTypes) {
            MTLTensorDescriptor *dtDesc = [[MTLTensorDescriptor alloc] init];
            dtDesc.dataType = dt;
            dtDesc.dimensions = [[MTLTensorExtents alloc] initWithRank:1 values:d1];
            id<MTLTensor> t = [dev newTensorWithDescriptor:dtDesc error:&err];
            assert(t != nil && err == nil && t.dataType == dt);
        }
        MTLTensorDescriptor *badDesc = [[MTLTensorDescriptor alloc] init];
        badDesc.dataType = MTLTensorDataTypeNone;
        assert([dev newTensorWithDescriptor:badDesc error:&err] == nil && err != nil);

        printf("PASS: test_metal4_tensors_and_gpu_copy\n");
    }
}

// G03: parallel (deferred) render encoder must forward all lodMinClamp/lodMaxClamp/lodBias
// single & array overloads (vertex/fragment/object/mesh/tile) to the core encoder without
// dropping arguments. Each fresh base sampler is passed ONLY through the parallel sub-encoder,
// and after deferred replay we verify the exact (lodMin, lodMax, lodBias) clones exist in the
// sampler's LOD cache and differ in their packed Adreno hardware descriptor words.
static void test_g03_parallel_encoder_lodbias_forwarding(id<MTLDevice> dev) {
    @autoreleasepool {
        id<MTLCommandQueue> q = [dev newCommandQueue];
        assert(q != nil);

        auto makeBaseSampler = ^id<MTLSamplerState>() {
            MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
            sd.minFilter = MTLSamplerMinMagFilterLinear;
            sd.magFilter = MTLSamplerMinMagFilterLinear;
            sd.mipFilter = MTLSamplerMipFilterLinear;
            sd.lodMinClamp = 0.0f;
            sd.lodMaxClamp = 1000.0f;
            sd.lodBias = 0.0f;
            id<MTLSamplerState> s = [dev newSamplerStateWithDescriptor:sd];
            assert(s != nil && s.gpuResourceID._impl != 0ULL);
            return s;
        };

        id<MTLSamplerState> sVertSingle = makeBaseSampler();
        id<MTLSamplerState> sFragSingle = makeBaseSampler();
        id<MTLSamplerState> sVertArr0 = makeBaseSampler();
        id<MTLSamplerState> sVertArr1 = makeBaseSampler();
        id<MTLSamplerState> sFragArr0 = makeBaseSampler();
        id<MTLSamplerState> sFragArr1 = makeBaseSampler();
        id<MTLSamplerState> sObjMesh = makeBaseSampler();

        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:16 height:16 mipmapped:YES];
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModeShared;
        id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
        assert(tex != nil);
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = tex;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLParallelRenderCommandEncoder> penc = [cb parallelRenderCommandEncoderWithDescriptor:rp];
        assert(penc != nil);
        id<MTLRenderCommandEncoder> sub = [penc renderCommandEncoder];
        assert(sub != nil);

        // Single vertex + fragment clamp & lodBias overloads
        [sub setVertexSamplerState:sVertSingle lodMinClamp:1.0f lodMaxClamp:5.0f atIndex:0];
        ((void (*)(id, SEL, id, float, float, float, NSUInteger))objc_msgSend)(
            sub, sel_registerName("setVertexSamplerState:lodMinClamp:lodMaxClamp:lodBias:atIndex:"),
            sVertSingle, 0.5f, 4.0f, 1.25f, (NSUInteger)1);
        [sub setFragmentSamplerState:sFragSingle lodMinClamp:0.5f lodMaxClamp:6.0f atIndex:0];
        ((void (*)(id, SEL, id, float, float, float, NSUInteger))objc_msgSend)(
            sub, sel_registerName("setFragmentSamplerState:lodMinClamp:lodMaxClamp:lodBias:atIndex:"),
            sFragSingle, 0.25f, 3.0f, -0.75f, (NSUInteger)1);

        // Range array overloads (including a nil hole in the middle)
        const id<MTLSamplerState> vArr[3] = { sVertArr0, nil, sVertArr1 };
        const float vMins[3] = { 0.5f, 0.0f, 1.5f };
        const float vMaxs[3] = { 3.5f, 1.0f, 7.0f };
        [sub setVertexSamplerStates:vArr lodMinClamps:vMins lodMaxClamps:vMaxs withRange:NSMakeRange(2, 3)];

        const id<MTLSamplerState> fArr[3] = { sFragArr0, nil, sFragArr1 };
        const float fMins[3] = { 0.75f, 0.0f, 2.0f };
        const float fMaxs[3] = { 4.5f, 1.0f, 8.0f };
        [sub setFragmentSamplerStates:fArr lodMinClamps:fMins lodMaxClamps:fMaxs withRange:NSMakeRange(2, 3)];

        // Object / Mesh / Tile overloads on deferred sub-encoder
        const id<MTLSamplerState> omArr[2] = { sObjMesh, nil };
        const float omMins[2] = { 0.25f, 0.0f };
        const float omMaxs[2] = { 2.5f, 1.0f };
        [sub setObjectSamplerState:sObjMesh lodMinClamp:0.25f lodMaxClamp:2.5f atIndex:0];
        [sub setObjectSamplerStates:omArr lodMinClamps:omMins lodMaxClamps:omMaxs withRange:NSMakeRange(1, 2)];
        [sub setMeshSamplerState:sObjMesh lodMinClamp:0.5f lodMaxClamp:3.5f atIndex:0];
        [sub setMeshSamplerStates:omArr lodMinClamps:omMins lodMaxClamps:omMaxs withRange:NSMakeRange(1, 2)];
        [sub setTileSamplerState:sObjMesh lodMinClamp:0.5f lodMaxClamp:3.5f atIndex:0];
        [sub setTileSamplerStates:omArr lodMinClamps:omMins lodMaxClamps:omMaxs withRange:NSMakeRange(1, 2)];

        // Before replay (penc endEncoding), LOD clones must NOT yet be materialized on base samplers.
        assert(!nm_v2_host_test_sampler_lod_cache_find(sVertSingle, 0.5f, 4.0f, 1.25f, nullptr));

        [sub endEncoding];
        [penc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);

        // Prove every vertex/fragment LOD clamp & lodBias overload replayed into real hardware descriptors!
        uint32_t diffMask = 0u;
        assert(nm_v2_host_test_sampler_lod_cache_find(sVertSingle, 1.0f, 5.0f, 0.0f, &diffMask) && diffMask != 0u);
        assert(nm_v2_host_test_sampler_lod_cache_find(sVertSingle, 0.5f, 4.0f, 1.25f, &diffMask) && diffMask != 0u);
        assert(nm_v2_host_test_sampler_lod_cache_find(sFragSingle, 0.5f, 6.0f, 0.0f, &diffMask) && diffMask != 0u);
        assert(nm_v2_host_test_sampler_lod_cache_find(sFragSingle, 0.25f, 3.0f, -0.75f, &diffMask) && diffMask != 0u);
        assert(nm_v2_host_test_sampler_lod_cache_find(sVertArr0, 0.5f, 3.5f, 0.0f, &diffMask) && diffMask != 0u);
        assert(nm_v2_host_test_sampler_lod_cache_find(sVertArr1, 1.5f, 7.0f, 0.0f, &diffMask) && diffMask != 0u);
        assert(nm_v2_host_test_sampler_lod_cache_find(sFragArr0, 0.75f, 4.5f, 0.0f, &diffMask) && diffMask != 0u);
        assert(nm_v2_host_test_sampler_lod_cache_find(sFragArr1, 2.0f, 8.0f, 0.0f, &diffMask) && diffMask != 0u);

        printf("PASS: test_g03_parallel_encoder_lodbias_forwarding\n");
    }
}

// G01: IFT maintains separate function [0..functionCount-1] and buffer/VFT [0..30]
// slot spaces, serializes explicit nm::le GPU backing memory, exposes real non-zero
// gpuResourceID to ArgumentEncoder & MTL4ArgumentTable, clears slots on nil, and
// keeps newIntersectionFunctionWithDescriptor: fail-closed (MTLLibraryErrorUnsupported).
static void test_g01_intersection_function_table_registrations(id<MTLDevice> dev) {
    @autoreleasepool {
        // Oversized functionCount fails closed.
        MTLIntersectionFunctionTableDescriptor *hugeDesc = [MTLIntersectionFunctionTableDescriptor intersectionFunctionTableDescriptor];
        hugeDesc.functionCount = kNMV2IftMaxFunctionCount + 1u;
        assert([(id)dev newIntersectionFunctionTableWithDescriptor:hugeDesc] == nil);

        MTLIntersectionFunctionTableDescriptor *iftDesc = [MTLIntersectionFunctionTableDescriptor intersectionFunctionTableDescriptor];
        iftDesc.functionCount = 2;
        id<MTLIntersectionFunctionTable> ift = [(id)dev newIntersectionFunctionTableWithDescriptor:iftDesc];
        assert(ift != nil);
        assert(ift.gpuResourceID._impl != 0ULL);
        assert(nm_v2_m4_lookup_resource_for_id(ift.gpuResourceID._impl) == ift);

        NMV2IntersectionFunctionTable *nift = (NMV2IntersectionFunctionTable *)ift;
        assert([nift nmv2FunctionCount] == 2u);
        id<MTLBuffer> backing = [nift nmv2BackingBuffer];
        assert(backing != nil && backing.gpuAddress == ift.gpuResourceID._impl);

        // Register opaque triangle & curve signatures into function slots 0 and 1.
        [ift setOpaqueTriangleIntersectionFunctionWithSignature:MTLIntersectionFunctionSignatureTriangleData atIndex:0];
        [ift setOpaqueCurveIntersectionFunctionWithSignature:MTLIntersectionFunctionSignatureCurveData atIndex:1];

        // Register buffers at buffer index 0 (must NOT overwrite function slot 0!) and index 5 (> functionCount!),
        // plus a VFT at buffer index 2.
        id<MTLBuffer> buf0 = [dev newBufferWithLength:128 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf5 = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        MTLVisibleFunctionTableDescriptor *vftDesc = [[MTLVisibleFunctionTableDescriptor alloc] init];
        vftDesc.functionCount = 1;
        void *vftPtr = ((void *(*)(id, SEL, id))objc_msgSend)(
            dev, sel_registerName("newVisibleFunctionTableWithDescriptor:"), vftDesc);
        id<MTLVisibleFunctionTable> vft = vftPtr ? (__bridge_transfer id<MTLVisibleFunctionTable>)vftPtr : nil;
        assert(buf0 != nil && buf5 != nil && vft != nil);

        [ift setBuffer:buf0 offset:16 atIndex:0];
        [ift setBuffer:buf5 offset:64 atIndex:5];
        [ift setVisibleFunctionTable:vft atBufferIndex:2];

        // Verify independent function vs buffer slot spaces.
        assert([nift nmv2FunctionKindAtIndex:0] == kNMV2IftEntryOpaqueTriangle);
        assert([nift nmv2FunctionSignatureAtIndex:0] == (uint64_t)MTLIntersectionFunctionSignatureTriangleData);
        assert([nift nmv2FunctionKindAtIndex:1] == kNMV2IftEntryOpaqueCurve);
        assert([nift nmv2FunctionSignatureAtIndex:1] == (uint64_t)MTLIntersectionFunctionSignatureCurveData);
        assert([nift nmv2BufferSlotKindAtIndex:0] == kNMV2IftEntryBuffer);
        assert([nift nmv2BufferSlotOffsetAtIndex:0] == 16ULL);
        assert([nift nmv2BufferSlotKindAtIndex:2] == kNMV2IftEntryVisibleFunctionTable);
        assert([nift nmv2BufferSlotKindAtIndex:5] == kNMV2IftEntryBuffer);
        assert([nift nmv2BufferSlotOffsetAtIndex:5] == 64ULL);
        assert(![nift nmv2HasCustomFunction]);

        // Verify nm::le backing buffer header + buffer slots + function slots bit-exact!
        {
            nm::le::Reader rd{(const uint8_t *)backing.contents, backing.length, 0u};
            uint32_t magic = 0, fnCnt = 0, bufCnt = 0, flags = 0, fnOff = 0;
            assert(rd.get_u32(magic) && magic == kNMV2IftHeaderMagic);
            assert(rd.get_u32(fnCnt) && fnCnt == 2u);
            assert(rd.get_u32(bufCnt) && bufCnt == kNMV2IftMaxBufferSlots);
            assert(rd.get_u32(flags) && (flags & ((1u << 1) | (1u << 2))) == ((1u << 1) | (1u << 2)));
            assert(rd.get_u32(fnOff) && fnOff == kNMV2IftFnSlotsOffset);

            // Buffer slot 0 at offset 32
            nm::le::Reader b0{(const uint8_t *)backing.contents + kNMV2IftHeaderBytes, 16u, 0u};
            uint64_t b0a = 0, b0b = 0;
            assert(b0.get_u64(b0a) && b0.get_u64(b0b));
            assert(b0a == buf0.gpuAddress);
            assert((b0b >> 56) == kNMV2IftEntryBuffer && (b0b & 0x00FFFFFFFFFFFFFFULL) == 16ULL);

            // Buffer slot 5 at offset 32 + 5 * 16
            nm::le::Reader b5{(const uint8_t *)backing.contents + kNMV2IftHeaderBytes + 5u * 16u, 16u, 0u};
            uint64_t b5a = 0, b5b = 0;
            assert(b5.get_u64(b5a) && b5.get_u64(b5b));
            assert(b5a == buf5.gpuAddress);
            assert((b5b >> 56) == kNMV2IftEntryBuffer && (b5b & 0x00FFFFFFFFFFFFFFULL) == 64ULL);

            // Function slot 0 at fnOff
            nm::le::Reader f0{(const uint8_t *)backing.contents + fnOff, 16u, 0u};
            uint64_t f0a = 0, f0b = 0;
            assert(f0.get_u64(f0a) && f0.get_u64(f0b));
            assert(f0a == 0ULL);
            assert((f0b >> 32) == kNMV2IftEntryOpaqueTriangle);
            assert((f0b & 0xFFFFFFFFULL) == (uint64_t)MTLIntersectionFunctionSignatureTriangleData);
        }

        // Clearing function slot 0 with nil resets both kind and GPU slot bytes (no stale signature).
        [ift setFunction:nil atIndex:0];
        assert([nift nmv2FunctionKindAtIndex:0] == kNMV2IftEntryEmpty);
        assert([nift nmv2FunctionSignatureAtIndex:0] == 0ULL);
        {
            nm::le::Reader f0{(const uint8_t *)backing.contents + kNMV2IftFnSlotsOffset, 16u, 0u};
            uint64_t f0a = 1, f0b = 1;
            assert(f0.get_u64(f0a) && f0.get_u64(f0b));
            assert(f0a == 0ULL && f0b == 0ULL);
        }

        // Clearing buffer slot 0 with nil clears it cleanly without affecting function slot 1.
        [ift setBuffer:nil offset:0 atIndex:0];
        assert([nift nmv2BufferSlotKindAtIndex:0] == kNMV2IftEntryEmpty);
        assert([nift nmv2FunctionKindAtIndex:1] == kNMV2IftEntryOpaqueCurve);

        // OOB writes are safely ignored without crashing or corrupting valid slots.
        [ift setOpaqueTriangleIntersectionFunctionWithSignature:MTLIntersectionFunctionSignatureInstancing atIndex:99];
        [ift setBuffer:buf0 offset:0 atIndex:99];
        assert([nift nmv2FunctionKindAtIndex:1] == kNMV2IftEntryOpaqueCurve);

        // ArgumentEncoder writes real IFT gpuResourceID (not 0).
        MTLArgumentDescriptor *ad = [MTLArgumentDescriptor argumentDescriptor];
        ad.index = 0;
        ad.dataType = MTLDataTypeIntersectionFunctionTable;
        ad.access = MTLBindingAccessReadOnly;
        id<MTLArgumentEncoder> ae = [dev newArgumentEncoderWithArguments:@[ad]];
        assert(ae != nil && ae.encodedLength >= 8u);
        id<MTLBuffer> abuf = [dev newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];
        [ae setArgumentBuffer:abuf offset:0];
        [ae setIntersectionFunctionTable:ift atIndex:0];
        uint64_t encodedHandle = 0ULL;
        std::memcpy(&encodedHandle, abuf.contents, sizeof(encodedHandle));
        assert(encodedHandle == ift.gpuResourceID._impl && encodedHandle != 0ULL);

        // Compute & render encoders bind IFT and retain its referenced resources cleanly.
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setIntersectionFunctionTable:ift atBufferIndex:0];
        [ce endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);

        // Library custom intersection function creation remains honest fail-closed (MTLLibraryErrorUnsupported).
        {
            Class libCls = objc_getClass("NMV2Library");
            assert(libCls != nil);
            id<MTLLibrary> fakeLib = [[libCls alloc] init];
            MTLIntersectionFunctionDescriptor *ifd = [[MTLIntersectionFunctionDescriptor alloc] init];
            ifd.name = @"custom_isect";
            NSError *ifErr = nil;
            assert([fakeLib newIntersectionFunctionWithDescriptor:ifd error:&ifErr] == nil);
            assert(ifErr != nil && ifErr.code == MTLLibraryErrorUnsupported);
        }

        printf("PASS: test_g01_intersection_function_table_registrations\n");
    }
}

// G04: newIndirectRender/ComputeCommandEncoderWithBuffer: return real subscriptable
// encoders backed by matching Render/Compute MTLIndirectCommandBuffers (matching
// Apple M4 semantics), and fail closed (nil) for nil, plain MTLBuffer, mismatched
// ICB kind, OOB subscript, or post-endEncoding subscript.
static void test_g04_gpu_icb_encoder_fail_closed(id<MTLDevice> dev) {
    @autoreleasepool {
        id<MTLBuffer> plainBuf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        id<MTLBuffer> vbuf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        assert(plainBuf != nil && vbuf != nil);

        MTLIndirectCommandBufferDescriptor *rdesc = [[MTLIndirectCommandBufferDescriptor alloc] init];
        rdesc.commandTypes = MTLIndirectCommandTypeDraw;
        rdesc.inheritPipelineState = YES;
        rdesc.inheritBuffers = NO;
        rdesc.maxVertexBufferBindCount = 4;
        id<MTLIndirectCommandBuffer> ricb =
            [dev newIndirectCommandBufferWithDescriptor:rdesc maxCommandCount:4 options:MTLResourceStorageModeShared];
        assert(ricb != nil);

        MTLIndirectCommandBufferDescriptor *cdesc = [[MTLIndirectCommandBufferDescriptor alloc] init];
        cdesc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
        cdesc.inheritPipelineState = YES;
        cdesc.inheritBuffers = NO;
        cdesc.maxKernelBufferBindCount = 4;
        id<MTLIndirectCommandBuffer> cicb =
            [dev newIndirectCommandBufferWithDescriptor:cdesc maxCommandCount:4 options:MTLResourceStorageModeShared];
        assert(cicb != nil);

        SEL newRencSel = sel_registerName("newIndirectRenderCommandEncoderWithBuffer:");
        SEL newCencSel = sel_registerName("newIndirectComputeCommandEncoderWithBuffer:");
        auto callNew = [&](SEL sel, id arg) -> id {
            void *p = ((void *(*)(id, SEL, id))objc_msgSend)(dev, sel, arg);
            return p ? (__bridge_transfer id)p : nil;
        };

        // Fail closed for nil, plain MTLBuffer, and mismatched render/compute ICB kind.
        assert(callNew(newRencSel, nil) == nil);
        assert(callNew(newCencSel, nil) == nil);
        assert(callNew(newRencSel, plainBuf) == nil);
        assert(callNew(newCencSel, plainBuf) == nil);
        assert(callNew(newRencSel, cicb) == nil);
        assert(callNew(newCencSel, ricb) == nil);

        // Render ICB encoder encodes real draw commands via subscript.
        NMV2IndirectRenderGpuEncoder *renc = callNew(newRencSel, ricb);
        assert(renc != nil && renc.indirectCommandBuffer == ricb && renc.commandCount == 4u);
        id<MTLIndirectRenderCommand> rcmd0 = renc[0];
        assert(rcmd0 != nil && [rcmd0 conformsToProtocol:@protocol(MTLIndirectRenderCommand)]);
        assert([renc objectAtIndexSubscript:0] != nil);
        assert(renc[4] == nil); // OOB fail-closed
        [rcmd0 setVertexBuffer:vbuf offset:32 atIndex:0];
        [rcmd0 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:1 baseInstance:0];
        [renc endEncoding];
        assert(renc[0] == nil); // post-endEncoding fail-closed

        NMV2IndirectCommandBuffer *nricb = (NMV2IndirectCommandBuffer *)ricb;
        NMV2IcbRenderSlot rslot{};
        std::memcpy(&rslot, (const uint8_t *)nricb.backingBuffer.contents + kNMV2IcbHeaderBytes, sizeof(rslot));
        assert(rslot.cmd_kind == kNMV2IcbCmdDraw && rslot.v_or_idx_count == 6u);
        assert(rslot.vbuf_va[0] == vbuf.gpuAddress + 32u);

        // Compute ICB encoder encodes real compute dispatches via subscript.
        NMV2IndirectComputeGpuEncoder *cenc = callNew(newCencSel, cicb);
        assert(cenc != nil && cenc.indirectCommandBuffer == cicb && cenc.commandCount == 4u);
        id<MTLIndirectComputeCommand> ccmd1 = cenc[1];
        assert(ccmd1 != nil && [ccmd1 conformsToProtocol:@protocol(MTLIndirectComputeCommand)]);
        assert(cenc[4] == nil); // OOB fail-closed
        [ccmd1 setKernelBuffer:vbuf offset:64 atIndex:0];
        [ccmd1 concurrentDispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [cenc endEncoding];
        assert(cenc[1] == nil);

        NMV2IndirectCommandBuffer *ncicb = (NMV2IndirectCommandBuffer *)cicb;
        NMV2IcbComputeSlot cslot{};
        std::memcpy(&cslot, (const uint8_t *)ncicb.backingBuffer.contents + kNMV2IcbHeaderBytes + kNMV2IcbSlotStride, sizeof(cslot));
        assert(cslot.cmd_kind == kNMV2IcbCmdDispatchThreadgroups && cslot.grid[0] == 4u);
        assert(cslot.kbuf_va[0] == vbuf.gpuAddress + 64u);

        printf("PASS: test_g04_gpu_icb_encoder_fail_closed\n");
    }
}

// G05/G06: sub-byte (Int4/UInt4/Float4E2M1/Int2/UInt2) & FP8 (E5M2/E4M3) tensor types
// allocate with packed/128B-aligned storage + CPU & GPU blit slice round-trips;
// Scales auxiliary plane validates Apple M4 rules, separates standalone vs buffer-backed
// attachments storage, and routes CPU & GPU blit plane copies; invalid descriptors
// (including UE8M0 on data plane & Bool=53) fail closed with NSError.
static void test_g05_g06_tensor_scales_and_subbyte(id<MTLDevice> dev) {
    @autoreleasepool {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"
        // --- G06: 2D UInt4 [32, 2] packed round-trip + partial byte-aligned sub-slice + zero-dim safety ---
        {
            NSError *err = nil;
            MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
            td.dataType = (MTLTensorDataType)144; // MTLTensorDataTypeUInt4
            const NSInteger dims[2] = {32, 2};
            td.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:dims];
            td.usage = MTLTensorUsageCompute;
            td.storageMode = MTLStorageModeShared;
            MTLSizeAndAlign sa = [dev tensorSizeAndAlignWithDescriptor:td];
            assert(sa.align == 128u && sa.size >= 128u);

            id<MTLTensor> t = [dev newTensorWithDescriptor:td error:&err];
            assert(t != nil && err == nil && t.dataType == (MTLTensorDataType)144);
            assert([(NMV2Metal4Tensor *)t nmv2ElementBits] == 4u);
            id<MTLTensor> resolvedTensor = ((id<MTLTensor> (*)(id, SEL, MTLResourceID))objc_msgSend)(
                dev, sel_registerName("mtlTensorFromGpuResourceID:"), t.gpuResourceID);
            assert(resolvedTensor == t);

            // Verify nm::le GPU descriptor layout (288B)
            id<MTLBuffer> descBuf = [(NMV2Metal4Tensor *)t nmv2DescriptorBuffer];
            nm::le::Reader rd{(const uint8_t *)descBuf.contents, 288u, 0u};
            uint64_t dataVa = 0, byteLen = 0, ext0 = 0, ext1 = 0;
            uint32_t rank = 0, dt = 0, eb = 0, res0 = 0;
            assert(rd.get_u64(dataVa) && dataVa == [(NMV2Metal4Tensor *)t nmv2DataBuffer].gpuAddress);
            assert(rd.get_u32(rank) && rank == 2u);
            assert(rd.get_u32(dt) && dt == 144u);
            assert(rd.get_u32(eb) && eb == 1u);
            assert(rd.get_u32(res0) && res0 == 0u);
            assert(rd.get_u64(byteLen) && byteLen >= 32ULL);
            assert(rd.get_u64(ext0) && ext0 == 32ULL);
            assert(rd.get_u64(ext1) && ext1 == 2ULL);

            uint8_t inBytes[32];
            for (int i = 0; i < 32; ++i) inBytes[i] = (uint8_t)(0xA0 + i);
            const NSInteger z[2] = {0, 0}, full[2] = {32, 2}, str[2] = {1, 32};
            [t replaceSliceOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:z]
                  sliceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:full]
                        withBytes:inBytes
                          strides:[[MTLTensorExtents alloc] initWithRank:2 values:str]];
            uint8_t outBytes[32] = {};
            [t getBytes:outBytes
                strides:[[MTLTensorExtents alloc] initWithRank:2 values:str]
        fromSliceOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:z]
        sliceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:full]];
            assert(std::memcmp(inBytes, outBytes, 32) == 0);

            // Partial byte-aligned slice: origin={2, 1}, dims={4, 1} -> matches Apple M4 {0xB1, 0xB2}
            uint8_t subOut[2] = {};
            const NSInteger so[2] = {2, 1}, sd2[2] = {4, 1}, sstr[2] = {1, 4};
            [t getBytes:subOut
                strides:[[MTLTensorExtents alloc] initWithRank:2 values:sstr]
        fromSliceOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:so]
        sliceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:sd2]];
            assert(subOut[0] == inBytes[16 + 1] && subOut[1] == inBytes[16 + 2]);

            // Zero-dimension slice must be a safe no-op (never access memory or hang).
            uint8_t sentinel[2] = {0x5A, 0xA5};
            const NSInteger zd[2] = {0, 2};
            [t getBytes:sentinel
                strides:[[MTLTensorExtents alloc] initWithRank:2 values:str]
        fromSliceOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:z]
        sliceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:zd]];
            assert(sentinel[0] == 0x5A && sentinel[1] == 0xA5);

            // GPU blit copy of byte-aligned UInt4 tensor succeeds; misaligned nibble copy fails closed!
            id<MTLTensor> tDst = [dev newTensorWithDescriptor:td error:&err];
            assert(tDst != nil && err == nil);
            id<MTLCommandQueue> q = [dev newCommandQueue];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            [be copyFromTensor:t
                  sourceOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:z]
              sourceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:full]
                      toTensor:tDst
             destinationOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:z]
         destinationDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:full]];
            [be endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);

            // Odd nibble origin (1) in GPU blit copy fails closed with command-buffer error.
            id<MTLCommandBuffer> badCb = [q commandBuffer];
            id<MTLBlitCommandEncoder> badBe = [badCb blitCommandEncoder];
            const NSInteger oddO[2] = {1, 0}, oddD[2] = {2, 1};
            [badBe copyFromTensor:t
                     sourceOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:oddO]
                 sourceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:oddD]
                         toTensor:tDst
                destinationOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:z]
            destinationDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:oddD]];
            [badBe endEncoding];
            [badCb commit];
            [badCb waitUntilCompleted];
            assert(badCb.status == MTLCommandBufferStatusError && badCb.error != nil);
        }

        // --- G06: All remaining format types (Int4/FP4E2M1/Int2/UInt2/FP8E5M2/FP8E4M3) + strict rejections ---
        {
            const NSInteger validFormatTypes[] = {141, 142, 143, 148, 149, 150};
            for (NSInteger dt : validFormatTypes) {
                NSError *err = nil;
                MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
                td.dataType = (MTLTensorDataType)dt;
                const NSInteger d32[1] = {32};
                td.dimensions = [[MTLTensorExtents alloc] initWithRank:1 values:d32];
                td.usage = MTLTensorUsageCompute;
                td.storageMode = MTLStorageModeShared;
                id<MTLTensor> t = [dev newTensorWithDescriptor:td error:&err];
                assert(t != nil && err == nil);

                // Int2 (150) 2-bit packed round-trip (32 elems = 8 bytes).
                if (dt == 150) {
                    uint8_t in8[8] = {0x1B, 0xE4, 0x2D, 0x78, 0x90, 0xAB, 0xCD, 0xEF};
                    uint8_t out8[8] = {};
                    const NSInteger z[1] = {0}, one[1] = {1};
                    [t replaceSliceOrigin:[[MTLTensorExtents alloc] initWithRank:1 values:z]
                          sliceDimensions:[[MTLTensorExtents alloc] initWithRank:1 values:d32]
                                withBytes:in8
                                  strides:[[MTLTensorExtents alloc] initWithRank:1 values:one]];
                    [t getBytes:out8
                        strides:[[MTLTensorExtents alloc] initWithRank:1 values:one]
                fromSliceOrigin:[[MTLTensorExtents alloc] initWithRank:1 values:z]
                sliceDimensions:[[MTLTensorExtents alloc] initWithRank:1 values:d32]];
                    assert(std::memcmp(in8, out8, 8) == 0);
                }

                // Non-multiple-of-32 dim0 rejected for ALL format types (including FP8!).
                NSError *badErr = nil;
                MTLTensorDescriptor *bad = [[MTLTensorDescriptor alloc] init];
                bad.dataType = (MTLTensorDataType)dt;
                const NSInteger d30[1] = {30};
                bad.dimensions = [[MTLTensorExtents alloc] initWithRank:1 values:d30];
                assert([dev newTensorWithDescriptor:bad error:&badErr] == nil && badErr != nil);
            }

            // UE8M0 (145) is scales-only (rejected on data plane) and Bool (53) is invalid per Apple M4.
            const NSInteger rejectedDataTypes[] = {145, 53};
            for (NSInteger dt : rejectedDataTypes) {
                NSError *err = nil;
                MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
                td.dataType = (MTLTensorDataType)dt;
                const NSInteger d32[1] = {32};
                td.dimensions = [[MTLTensorExtents alloc] initWithRank:1 values:d32];
                assert([dev newTensorWithDescriptor:td error:&err] == nil && err != nil);
            }
        }

        // --- G05: Scales auxiliary plane (standalone + buffer-backed attachments + GPU blit copy + validation) ---
#if defined(__MAC_27_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_27_0
        if ([MTLTensorDescriptor instancesRespondToSelector:@selector(setAuxiliaryPlanes:)]) {
            auto makeScalesDesc = ^(MTLTensorDataType dt, NSUInteger rank, const NSInteger *dims,
                                    const NSInteger *bfs, MTLTensorDataType scalesDT, MTLTensorUsage usage) {
                MTLTensorDescriptor *td = [[MTLTensorDescriptor alloc] init];
                td.dataType = dt;
                td.dimensions = [[MTLTensorExtents alloc] initWithRank:rank values:dims];
                td.usage = usage;
                td.storageMode = MTLStorageModeShared;
                MTLTensorAuxiliaryPlaneDescriptor *sd = [[MTLTensorAuxiliaryPlaneDescriptor alloc] init];
                sd.dataType = scalesDT;
                if (bfs) sd.blockFactors = [[MTLTensorExtents alloc] initWithRank:rank values:bfs];
                MTLTensorAuxiliaryPlaneDescriptorMap *map = [[MTLTensorAuxiliaryPlaneDescriptorMap alloc] init];
                [map setDescriptor:sd forPlane:MTLTensorPlaneTypeScales];
                td.auxiliaryPlanes = map;
                return td;
            };

            // (1) Standalone 2D Int4 [64, 2] with Scales UE8M0 [32, 1]: auxPlane.buffer == nil, bufferOffset == 0
            NSError *err = nil;
            const NSInteger dims2d[2] = {64, 2};
            const NSInteger bf2d[2] = {32, 1};
            MTLTensorDescriptor *td2d = makeScalesDesc(MTLTensorDataTypeInt4, 2, dims2d, bf2d,
                                                       MTLTensorDataTypeMetalFloat8UE8M0, MTLTensorUsageCompute);
            id<MTLTensor> t1 = [dev newTensorWithDescriptor:td2d error:&err];
            assert(t1 != nil && err == nil);
            assert(t1.auxiliaryPlanes.count == 1u);
            id<MTLTensorAuxiliaryPlane> aux = t1.auxiliaryPlanes[0];
            assert(aux.planeType == MTLTensorPlaneTypeScales);
            assert(aux.dataType == MTLTensorDataTypeMetalFloat8UE8M0);
            assert(aux.buffer == nil && aux.bufferOffset == 0u); // standalone contract matching Apple M4!

            // Write & read Scales plane (shape [2, 2] = 4 UE8M0 bytes) without touching Data plane.
            uint8_t sIn[4] = {0x7e, 0x7f, 0x80, 0x81};
            uint8_t sOut[4] = {};
            const NSInteger z2[2] = {0, 0}, sd2[2] = {2, 2}, ss2[2] = {1, 2};
            [t1 replaceSliceOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:z2]
                   sliceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:sd2]
                             plane:MTLTensorPlaneTypeScales
                         withBytes:sIn
                           strides:[[MTLTensorExtents alloc] initWithRank:2 values:ss2]];
            [t1 getBytes:sOut
                 strides:[[MTLTensorExtents alloc] initWithRank:2 values:ss2]
         fromSliceOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:z2]
         sliceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:sd2]
                   plane:MTLTensorPlaneTypeScales];
            assert(std::memcmp(sIn, sOut, 4) == 0);

            // GPU blit copy of Scales plane on MTLBlitCommandEncoder + MTL4ComputeCommandEncoder + cross-plane fail-closed!
            id<MTLTensor> t2 = [dev newTensorWithDescriptor:td2d error:&err];
            assert(t2 != nil && err == nil);
            id<MTLCommandQueue> q = [dev newCommandQueue];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            [be copyFromTensor:t1
                  sourceOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:z2]
              sourceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:sd2]
                   sourcePlane:MTLTensorPlaneTypeScales
                      toTensor:t2
             destinationOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:z2]
         destinationDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:sd2]
              destinationPlane:MTLTensorPlaneTypeScales];
            [be endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);

            // Also verify MTL4ComputeCommandEncoder copyFromTensor:sourcePlane:Scales...destinationPlane:Scales!
            {
                NSError *m4Err = nil;
                id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
                id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
                id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
                assert(q4 != nil && alloc4 != nil && cb4 != nil);
                [cb4 beginCommandBufferWithAllocator:alloc4];
                id<MTL4ComputeCommandEncoder> ce4 = [cb4 computeCommandEncoder];
                assert(ce4 != nil);
                [ce4 copyFromTensor:t1
                       sourceOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:z2]
                   sourceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:sd2]
                        sourcePlane:MTLTensorPlaneTypeScales
                           toTensor:t2
                  destinationOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:z2]
              destinationDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:sd2]
                   destinationPlane:MTLTensorPlaneTypeScales];
                [ce4 endEncoding];
                [cb4 endCommandBuffer];
                __block BOOL gotFeedback = NO;
                __block NSError *fbErr = nil;
                MTL4CommitOptions *co = [[MTL4CommitOptions alloc] init];
                [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                    fbErr = fb.error;
                    gotFeedback = YES;
                }];
                id<MTL4CommandBuffer> cbs[1] = { cb4 };
                [q4 commit:cbs count:1 options:co];
                id<MTLSharedEvent> ev = [dev newSharedEvent];
                [q4 signalEvent:ev value:1];
                while (ev.signaledValue < 1 && !gotFeedback) usleep(1000);
                assert(fbErr == nil);
                (void)m4Err;
            }

            // Cross-plane copy (Data -> Scales) fails closed with CB error.
            id<MTLCommandBuffer> badCross = [q commandBuffer];
            id<MTLBlitCommandEncoder> badBe = [badCross blitCommandEncoder];
            [badBe copyFromTensor:t1
                     sourceOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:z2]
                 sourceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:sd2]
                      sourcePlane:MTLTensorPlaneTypeData
                         toTensor:t2
                destinationOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:z2]
            destinationDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:sd2]
                 destinationPlane:MTLTensorPlaneTypeScales];
            [badBe endEncoding];
            [badCross commit];
            [badCross waitUntilCompleted];
            assert(badCross.status == MTLCommandBufferStatusError && badCross.error != nil);

            // (2) Buffer-backed multi-plane via newTensorWithDescriptor:attachments:error:
            id<MTLBuffer> db = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
            id<MTLBuffer> sb = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
            const NSInteger validStr[2] = {1, 256}; // 128B aligned for 4-bit
            td2d.strides = [[MTLTensorExtents alloc] initWithRank:2 values:validStr];
            MTLTensorBufferAttachments *att = [[MTLTensorBufferAttachments alloc] init];
            [att setBuffer:db offset:0 forPlane:MTLTensorPlaneTypeData];
            [att setBuffer:sb offset:128 forPlane:MTLTensorPlaneTypeScales];
            err = nil;
            id<MTLTensor> tb = [dev newTensorWithDescriptor:td2d attachments:att error:&err];
            assert(tb != nil && err == nil);
            assert(tb.buffer == db && tb.bufferOffset == 0u);
            assert(tb.auxiliaryPlanes.count == 1u);
            assert(tb.auxiliaryPlanes[0].buffer == sb && tb.auxiliaryPlanes[0].bufferOffset == 128u);

            // Writing Scales plane updates sb.contents + 128 directly!
            [tb replaceSliceOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:z2]
                   sliceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:sd2]
                             plane:MTLTensorPlaneTypeScales
                         withBytes:sIn
                           strides:[[MTLTensorExtents alloc] initWithRank:2 values:ss2]];
            assert(std::memcmp((const uint8_t *)sb.contents + 128, sIn, 4) == 0);

            // Buffer-backed rejections: bad stride (64 elems = 32B != 128B), bad scales offset (64 != 128B),
            // missing scales attachment, and MTLBuffer newTensorWithDescriptor:offset: with Scales.
            const NSInteger badStr[2] = {1, 64};
            td2d.strides = [[MTLTensorExtents alloc] initWithRank:2 values:badStr];
            err = nil;
            assert([dev newTensorWithDescriptor:td2d attachments:att error:&err] == nil && err != nil);
            td2d.strides = [[MTLTensorExtents alloc] initWithRank:2 values:validStr];
            [att setBuffer:sb offset:64 forPlane:MTLTensorPlaneTypeScales];
            err = nil;
            assert([dev newTensorWithDescriptor:td2d attachments:att error:&err] == nil && err != nil);
            MTLTensorBufferAttachments *missingScales = [[MTLTensorBufferAttachments alloc] init];
            [missingScales setBuffer:db offset:0 forPlane:MTLTensorPlaneTypeData];
            err = nil;
            assert([dev newTensorWithDescriptor:td2d attachments:missingScales error:&err] == nil && err != nil);
            err = nil;
            assert([db newTensorWithDescriptor:td2d offset:0 error:&err] == nil && err != nil);

            // (3) Invalid Scales descriptors rejected: wrong scales dtype, data > 1B, ML usage, bad blockFactors.
            const NSInteger d64[1] = {64}, bf32[1] = {32}, bf16[1] = {16}, bfBad2[2] = {32, 2};
            err = nil;
            assert([dev newTensorWithDescriptor:makeScalesDesc(MTLTensorDataTypeUInt8, 1, d64, bf32, MTLTensorDataTypeFloat32, MTLTensorUsageCompute) error:&err] == nil && err != nil);
            err = nil;
            assert([dev newTensorWithDescriptor:makeScalesDesc(MTLTensorDataTypeFloat32, 1, d64, bf32, MTLTensorDataTypeMetalFloat8UE8M0, MTLTensorUsageCompute) error:&err] == nil && err != nil);
            err = nil;
            assert([dev newTensorWithDescriptor:makeScalesDesc(MTLTensorDataTypeUInt8, 1, d64, bf32, MTLTensorDataTypeMetalFloat8UE8M0, MTLTensorUsageMachineLearning) error:&err] == nil && err != nil);
            err = nil;
            assert([dev newTensorWithDescriptor:makeScalesDesc(MTLTensorDataTypeUInt8, 1, d64, bf16, MTLTensorDataTypeMetalFloat8UE8M0, MTLTensorUsageCompute) error:&err] == nil && err != nil);
            err = nil;
            assert([dev newTensorWithDescriptor:makeScalesDesc(MTLTensorDataTypeInt4, 2, dims2d, bfBad2, MTLTensorDataTypeMetalFloat8UE8M0, MTLTensorUsageCompute) error:&err] == nil && err != nil);
        }
#endif
#pragma clang diagnostic pop
        printf("PASS: test_g05_g06_tensor_scales_and_subbyte\n");
    }
}

static void test_metal4_capabilities_and_sampler_reduction_mode(id<MTLDevice> dev) {
    @autoreleasepool {
        // G07: Honest fail-closed Metal 4 capability facade + permanent red lines
        assert([dev supportsFamily:MTLGPUFamilyMetal4]);
        assert([dev supportsFamily:MTLGPUFamilyMetal3]);
        assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsMTL4CommandQueue")));
        assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsMTL4CommandAllocator")));
        assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsMTL4Compiler")));
        assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsMTL4ComputeCommandEncoder")));
        assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsMTL4RenderCommandEncoder")));
        assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsMTL4Counters")));
        assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsMTL4PSOSpecialization")));
        assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsTensors")));
        // Real macOS 27 MTLDeviceSPI fail-closed capabilities (must NOT over-claim or inherit YES):
        assert(!((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsMemorylessRenderTargets")));
        assert(!((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsPlacementSparse")));
        assert(!((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsMTL4PlacementSparse")));
        assert(!((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsMachineLearningCommandEncoders")));
        assert(!((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsMTL4LateBoundRenderTargets")));
        assert(!((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsMultiPlaneTensors")));
        assert(!((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsIntersectionFunctionBuffers")));
        assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsGFXIndirectCommandBuffers")));
        assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsCMPIndirectCommandBuffers")));

        // MTLSamplerDescriptor.lodBias + reductionMode packed cleanly into Adreno sampler descriptors
        MTLSamplerDescriptor *sAvg = [[MTLSamplerDescriptor alloc] init];
        sAvg.minFilter = MTLSamplerMinMagFilterLinear;
        sAvg.magFilter = MTLSamplerMinMagFilterLinear;
        sAvg.mipFilter = MTLSamplerMipFilterLinear;
        sAvg.lodBias = 0.0f;
        sAvg.reductionMode = MTLSamplerReductionModeWeightedAverage;
        id<MTLSamplerState> sampAvg = [dev newSamplerStateWithDescriptor:sAvg];

        MTLSamplerDescriptor *sMax = [[MTLSamplerDescriptor alloc] init];
        sMax.minFilter = MTLSamplerMinMagFilterLinear;
        sMax.magFilter = MTLSamplerMinMagFilterLinear;
        sMax.mipFilter = MTLSamplerMipFilterLinear;
        sMax.lodBias = -1.5f;
        sMax.reductionMode = MTLSamplerReductionModeMaximum;
        id<MTLSamplerState> sampMax = [dev newSamplerStateWithDescriptor:sMax];
        assert(sampAvg != nil && sampMax != nil);
        assert(sampAvg.gpuResourceID._impl != 0 && sampMax.gpuResourceID._impl != 0);

        // MTLDepthStencilState.gpuResourceID
        MTLDepthStencilDescriptor *dsd = [[MTLDepthStencilDescriptor alloc] init];
        dsd.depthCompareFunction = MTLCompareFunctionLess;
        dsd.depthWriteEnabled = YES;
        id<MTLDepthStencilState> dss = [dev newDepthStencilStateWithDescriptor:dsd];
        assert(dss != nil && dss.gpuResourceID._impl != 0);

        // MTLLanguageVersion4_0 + MPP framework flag in nm_v2_msl_compile_args
        MTLCompileOptions *opt4 = [[MTLCompileOptions alloc] init];
        opt4.languageVersion = MTLLanguageVersion4_0;
        NSString *ck4 = nil;
        NSString *args4 = nm_v2_host_test_msl_compile_args(opt4, &ck4);
        assert([args4 containsString:@"-std=metal4.0"]);
        assert([args4 containsString:@"-F/System/Library/Frameworks"]);

        printf("PASS: test_metal4_capabilities_and_sampler_reduction_mode\n");
    }
}

static void test_staging_pool_and_a830_shared_rt_ubwc_upload(id<MTLDevice> dev) {
    const uint32_t savedChip = nm_v2_host_test_set_chip_id(dev, NM_ADRENO830_CHIP_ID);
    const char *origDisPool = getenv("NATIVE_METAL_DISABLE_STAGING_POOL");
    const bool hadOrigDisPool = (origDisPool != nullptr);
    const std::string savedDisPool = origDisPool ? std::string(origDisPool) : std::string();
    unsetenv("NATIVE_METAL_DISABLE_STAGING_POOL");

    int ownerTag = 0;
    const void *owner = &ownerTag;
    nmv2_staging_pool_drain_owner(owner);

    // 1. Acquire/release reuse exact same MTLBuffer + bucket rounding + concurrent distinct buffers.
    id<MTLBuffer> b1 = nmv2_staging_pool_acquire(owner, dev, 1024u * 1024u);
    assert(b1 != nil && b1.length == 1024u * 1024u);
    id<MTLBuffer> b2 = nmv2_staging_pool_acquire(owner, dev, 1024u * 1024u);
    assert(b2 != nil && b2 != b1);
    nmv2_staging_pool_release_buffer(owner, b1);
    nmv2_staging_pool_release_buffer(owner, b1); // duplicate return is a safe no-op
    uint32_t idleCnt = 0u;
    uint64_t idleBytes = 0ULL;
    nmv2_staging_pool_idle_stats(owner, &idleCnt, &idleBytes);
    assert(idleCnt == 1u && idleBytes == 1024ULL * 1024ULL);

    id<MTLBuffer> b1Reuse = nmv2_staging_pool_acquire(owner, dev, 900u * 1024u);
    assert(b1Reuse == b1);
    nmv2_staging_pool_release_buffer(owner, b1Reuse);
    nmv2_staging_pool_release_buffer(owner, b2);
    nmv2_staging_pool_idle_stats(owner, &idleCnt, &idleBytes);
    assert(idleCnt == 2u && idleBytes == 2ULL * 1024ULL * 1024ULL);

    // 2. Total byte cap (48 MiB) LRU eviction + oversized (>32 MiB) non-pooling.
    id<MTLBuffer> m1 = nmv2_staging_pool_acquire(owner, dev, 16ULL * 1024ULL * 1024ULL);
    id<MTLBuffer> m2 = nmv2_staging_pool_acquire(owner, dev, 16ULL * 1024ULL * 1024ULL);
    id<MTLBuffer> m3 = nmv2_staging_pool_acquire(owner, dev, 16ULL * 1024ULL * 1024ULL);
    id<MTLBuffer> m4 = nmv2_staging_pool_acquire(owner, dev, 16ULL * 1024ULL * 1024ULL);
    assert(m1 && m2 && m3 && m4);
    assert(m1.length == 16ULL * 1024ULL * 1024ULL);
    nmv2_staging_pool_release_buffer(owner, m1);
    nmv2_staging_pool_release_buffer(owner, m2);
    nmv2_staging_pool_release_buffer(owner, m3);
    nmv2_staging_pool_release_buffer(owner, m4);
    nmv2_staging_pool_idle_stats(owner, &idleCnt, &idleBytes);
    assert(idleCnt <= 4u && idleBytes <= 48ULL * 1024ULL * 1024ULL);

    id<MTLBuffer> huge = nmv2_staging_pool_acquire(owner, dev, 36ULL * 1024ULL * 1024ULL);
    assert(huge != nil && huge.length >= 36ULL * 1024ULL * 1024ULL);
    const uint64_t bytesBeforeHuge = idleBytes;
    nmv2_staging_pool_release_buffer(owner, huge);
    nmv2_staging_pool_idle_stats(owner, &idleCnt, &idleBytes);
    assert(idleBytes == bytesBeforeHuge);

    // 3. Drain releases all idle buffers back to zero.
    nmv2_staging_pool_drain_owner(owner);
    nmv2_staging_pool_idle_stats(owner, &idleCnt, &idleBytes);
    assert(idleCnt == 0u && idleBytes == 0ULL);

    // 4. Pitched & contiguous 2D/3D copy helper byte-exact verification.
    {
        std::vector<uint8_t> src(64u * 8u, 0u);
        for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);
        std::vector<uint8_t> dstContig(src.size(), 0xAAu);
        nmv2_staging_copy_2d_slices(dstContig.data(), 64u, 256u, src.data(), 64u, 256u, 64u, 4u, 2u);
        assert(dstContig == src);

        // Pitched copy: copy 12 bytes/row out of 16-byte src stride into 32-byte dst stride, 3 rows x 2 slices.
        std::vector<uint8_t> srcP(16u * 3u * 2u, 0u);
        for (size_t i = 0; i < srcP.size(); ++i) srcP[i] = (uint8_t)((i * 19u + 7u) & 0xFFu);
        std::vector<uint8_t> dstP(32u * 3u * 2u, 0x5Au);
        nmv2_staging_copy_2d_slices(dstP.data(), 32u, 96u, srcP.data(), 16u, 48u, 12u, 3u, 2u);
        for (uint64_t z = 0; z < 2; ++z) {
            for (uint64_t y = 0; y < 3; ++y) {
                for (uint64_t x = 0; x < 12; ++x) {
                    assert(dstP[z * 96u + y * 32u + x] == srcP[z * 48u + y * 16u + x]);
                }
                for (uint64_t x = 12; x < 32; ++x) {
                    assert(dstP[z * 96u + y * 32u + x] == 0x5Au);
                }
            }
        }
    }

    // 5. A830 Shared RT UBWC replaceRegion: + getBytes: exercises pooled staging path without crash.
    {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:137
                                                                                     height:93
                                                                                  mipmapped:NO];
        td.storageMode = MTLStorageModeShared;
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
        assert(tex != nil && nm_v2_host_test_texture_layout(tex) == NM_LAYOUT_UBWC_4);
        std::vector<uint8_t> pixels(137u * 93u * 4u, 0x3Cu);
        std::vector<uint8_t> outPixels(137u * 93u * 4u, 0u);
        [tex replaceRegion:MTLRegionMake2D(0, 0, 137, 93) mipmapLevel:0 withBytes:pixels.data() bytesPerRow:137u * 4u];
        [tex replaceRegion:MTLRegionMake2D(0, 0, 137, 93) mipmapLevel:0 withBytes:pixels.data() bytesPerRow:137u * 4u];
        [tex getBytes:outPixels.data() bytesPerRow:137u * 4u fromRegion:MTLRegionMake2D(0, 0, 137, 93) mipmapLevel:0];
    }

    if (hadOrigDisPool) setenv("NATIVE_METAL_DISABLE_STAGING_POOL", savedDisPool.c_str(), 1);
    else unsetenv("NATIVE_METAL_DISABLE_STAGING_POOL");
    (void)nm_v2_host_test_set_chip_id(dev, savedChip);
    printf("PASS: NMV2StagingPool reuse/LRU-cap/drain/pitched-copy and A830 Shared-RT UBWC upload\n");
}

static void test_p5b_batched_direct_draws_and_setvertexbytes(id<MTLDevice> dev) {
    @autoreleasepool {
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLTexture> rt = make_private_rgba8_64(dev);
        id<MTLBuffer> ib = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        assert(q && rt && ib);

        // Configure a zero-bindless VS with 1 direct UBO at buffer(0) -> uboIdx 0, plus zero-bindless FS.
        id<MTLFunction> vs = make_reflected_function(dev, @"test_p5b_vs", MTLFunctionTypeVertex, YES, 0u, NO);
        id<MTLFunction> fs = make_reflected_function(dev, @"test_p5b_fs", MTLFunctionTypeFragment, YES, 0u, YES);
        struct DirectUboSlotMirror {
            uint8_t bufIndex;
            uint8_t uboIdx;
            uint8_t isArgbufPtr;
            uint8_t dynBufIndex;
            uint32_t fieldOff;
            uint32_t dynFieldOff;
            uint32_t maxBytes;
        } slot{};
        slot.bufIndex = 0u;
        slot.uboIdx = 0u;
        slot.maxBytes = 64u;
        uint32_t one = 1u;
        uint32_t mask0 = 1u;
        uint32_t zero = 0u;
        uint64_t zeroSlots[4] = {0, 0, 0, 0};
        BOOL yesVal = YES;
        set_ivar_bytes(vs, "_hasReflectedSlotMask", &yesVal, sizeof(yesVal));
        set_ivar_bytes(vs, "_reflectedSlotMask", zeroSlots, sizeof(zeroSlots));
        set_ivar_bytes(vs, "_usedBufSlotMask", &zero, sizeof(zero));
        set_ivar_bytes(vs, "_directUboCount", &one, sizeof(one));
        set_ivar_bytes(vs, "_directUboRefBufMask", &mask0, sizeof(mask0));
        set_ivar_bytes(vs, "_directUbos", &slot, sizeof(slot));
        set_ivar_bytes(fs, "_hasReflectedSlotMask", &yesVal, sizeof(yesVal));
        set_ivar_bytes(fs, "_reflectedSlotMask", zeroSlots, sizeof(zeroSlots));
        set_ivar_bytes(fs, "_usedBufSlotMask", &zero, sizeof(zero));

        id<MTLRenderPipelineState> pso = make_reflected_pipeline(dev, vs, fs);
        assert(pso != nil);
        BOOL vsZero = NO, fsZero = NO;
        get_ivar_bytes(pso, "_vsZeroBindlessFast", &vsZero, sizeof(vsZero));
        get_ivar_bytes(pso, "_fsZeroBindlessFast", &fsZero, sizeof(fsZero));
        assert(vsZero == YES && fsZero == YES);

        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;

        NmV2Device *rawDev = nullptr;
        Ivar bbIvar = class_getInstanceVariable(object_getClass(ib), "_backendBox");
        assert(bbIvar != nullptr);
        id bbObj = object_getIvar(ib, bbIvar);
        assert(bbObj != nil);
        get_ivar_bytes(bbObj, "_dev", &rawDev, sizeof(rawDev));
        assert(rawDev != nullptr);

        auto runAndInspect = [&](void (^encode)(id<MTLRenderCommandEncoder> enc),
                                 uint32_t &outDirect, uint32_t &outIndexed, uint32_t &outUbo,
                                 std::vector<uint32_t> *outSeq = nullptr) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            [enc setRenderPipelineState:pso];
            encode(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert([cb status] == MTLCommandBufferStatusCompleted);
            std::vector<uint8_t> batchBuf(262144);
            size_t batchLen = 0;
            uint64_t batchGen = 0;
            assert(nm_v2_host_test_copy_last_frozen_batch(
                       rawDev, batchBuf.data(), batchBuf.size(), &batchLen, &batchGen) == NM_V2_OK);
            const auto *hdr = reinterpret_cast<const NmCommandBatchHeader *>(batchBuf.data());
            const auto *cmds = reinterpret_cast<const NmCommandRecord *>(batchBuf.data() + hdr->commands_offset);
            outDirect = outIndexed = outUbo = 0u;
            for (uint32_t ci = 0; ci < hdr->command_count; ++ci) {
                const uint32_t op = cmds[ci].opcode;
                if (op == NM_CMD_DRAW_PRIMITIVES) ++outDirect;
                else if (op == NM_CMD_DRAW_INDEXED_PRIMITIVES) ++outIndexed;
                else if (op == NM_CMD_SET_SHADER_UBO) ++outUbo;
                if (outSeq && (op == NM_CMD_DRAW_PRIMITIVES || op == NM_CMD_DRAW_INDEXED_PRIMITIVES ||
                               op == NM_CMD_SET_VIEWPORT_SCISSOR)) {
                    outSeq->push_back(op);
                }
            }
        };

        // 1. 70 consecutive pure drawPrimitives (1 initial + 64 batch flush + 5 remainder on endEncoding).
        uint32_t nDir = 0, nIdx = 0, nUbo = 0;
        runAndInspect(^(id<MTLRenderCommandEncoder> enc) {
            for (NSUInteger i = 0; i < 70; ++i) {
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:(i * 3) vertexCount:3];
            }
        }, nDir, nIdx, nUbo);
        assert(nDir == 70u && nIdx == 0u);

        // 2. 70 consecutive setVertexBytes (32B changing payloads) + drawPrimitives -> batched transient UBO slices!
        runAndInspect(^(id<MTLRenderCommandEncoder> enc) {
            for (uint32_t i = 0; i < 70; ++i) {
                uint32_t payload[8] = {i, i + 1u, i + 2u, i + 3u, 0x1111u, 0x2222u, 0x3333u, 0x4444u};
                [enc setVertexBytes:payload length:sizeof(payload) atIndex:0];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
        }, nDir, nIdx, nUbo);
        assert(nDir == 70u && nIdx == 0u && nUbo == 70u);

        // 3. Interleaved direct -> indexed -> viewport -> direct preserves strict command order.
        std::vector<uint32_t> seq;
        runAndInspect(^(id<MTLRenderCommandEncoder> enc) {
            uint32_t p0[8] = {1, 2, 3, 4, 5, 6, 7, 8};
            uint32_t p1[8] = {9, 10, 11, 12, 13, 14, 15, 16};
            [enc setVertexBytes:p0 length:sizeof(p0) atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc setVertexBytes:p1 length:sizeof(p1) atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:3 vertexCount:3];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16
                           indexBuffer:ib indexBufferOffset:0];
            [enc setViewport:(MTLViewport){ 0.0, 0.0, 32.0, 32.0, 0.0, 1.0 }];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:6 vertexCount:3];
        }, nDir, nIdx, nUbo, &seq);
        assert(nDir == 3u && nIdx == 1u);
        // After initial viewport + draw0, draw1 -> indexed -> viewport -> draw2 must stay in order.
        assert(seq.size() >= 5u);
        assert(seq[seq.size() - 5] == NM_CMD_DRAW_PRIMITIVES);
        assert(seq[seq.size() - 4] == NM_CMD_DRAW_PRIMITIVES);
        assert(seq[seq.size() - 3] == NM_CMD_DRAW_INDEXED_PRIMITIVES);
        assert(seq[seq.size() - 2] == NM_CMD_SET_VIEWPORT_SCISSOR);
        assert(seq[seq.size() - 1] == NM_CMD_DRAW_PRIMITIVES);

        printf("PASS: test_p5b_batched_direct_draws_and_setvertexbytes\n");
    }
}

@interface NMV2TestCustomBorderSamplerDesc : NSObject
@property (nonatomic) MTLPixelFormat pixelFormat;
@property (nonatomic) uint32_t v0;
@property (nonatomic) uint32_t v1;
@property (nonatomic) uint32_t v2;
@property (nonatomic) uint32_t v3;
- (MTLSamplerBorderColor)borderColor;
- (NSUInteger)borderColorSPI;
- (uint32_t)customBorderColorValue_0;
- (uint32_t)customBorderColorValue_1;
- (uint32_t)customBorderColorValue_2;
- (uint32_t)customBorderColorValue_3;
@end

@implementation NMV2TestCustomBorderSamplerDesc
- (MTLSamplerBorderColor)borderColor { return MTLSamplerBorderColorTransparentBlack; }
- (NSUInteger)borderColorSPI { return 3u; } // MTLSamplerBorderColorCustom
- (uint32_t)customBorderColorValue_0 { return _v0; }
- (uint32_t)customBorderColorValue_1 { return _v1; }
- (uint32_t)customBorderColorValue_2 { return _v2; }
- (uint32_t)customBorderColorValue_3 { return _v3; }
@end

@interface NMV2TestBarrierSpyRenderEncoder : NSObject
@property (nonatomic, copy) NSString *label;
@property (nonatomic) uint32_t barrierCount;
@property (nonatomic) MTLBarrierScope lastScope;
@property (nonatomic) MTLRenderStages lastAfter;
@property (nonatomic) MTLRenderStages lastBefore;
@property (nonatomic) BOOL ended;
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope
                   afterStages:(MTLRenderStages)after
                  beforeStages:(MTLRenderStages)before;
- (void)endEncoding;
@end

@implementation NMV2TestBarrierSpyRenderEncoder
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope
                   afterStages:(MTLRenderStages)after
                  beforeStages:(MTLRenderStages)before {
    _barrierCount++;
    _lastScope = scope;
    _lastAfter = after;
    _lastBefore = before;
}
- (void)endEncoding { _ended = YES; }
@end

@interface NMV2TestBarrierSpyCommandBuffer : NSObject
@property (nonatomic, strong) NMV2TestBarrierSpyRenderEncoder *spyEncoder;
- (id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)desc;
@end

@implementation NMV2TestBarrierSpyCommandBuffer
- (id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)desc {
    (void)desc;
    return (id)_spyEncoder;
}
@end

static void test_ios_border_color_stencil_and_m4_rt_barrier(id<MTLDevice> dev) {
    @autoreleasepool {
        // 1. Border color integer classification for stencil formats (all platforms + macOS X24_Stencil8).
        uint64_t ownerSentinel = 0xB0C057E1ULL;
        NMV2TestCustomBorderSamplerDesc *mockDesc = [[NMV2TestCustomBorderSamplerDesc alloc] init];
        // Small raw uint values: as IEEE-754 float they are subnormals (~1e-44) whose unorm16/unorm8
        // encodings are 0, while integer packing preserves raw channel bits in ui16 (+16) and ui8 (+48).
        mockDesc.v0 = 7u;
        mockDesc.v1 = 11u;
        mockDesc.v2 = 13u;
        mockDesc.v3 = 17u;

        const uint64_t expectedIntUi16 =
            (uint64_t)7u | ((uint64_t)11u << 16u) | ((uint64_t)13u << 32u) | ((uint64_t)17u << 48u);
        const uint32_t expectedIntUi8 =
            7u | (11u << 8u) | (13u << 16u) | (17u << 24u);

        NmA740SamplerDescParams pStencil8{};
        mockDesc.pixelFormat = MTLPixelFormatStencil8;
        id<MTLBuffer> bBuf = nmv2_border_color_configure_sampler(
            &ownerSentinel, dev, (MTLSamplerDescriptor *)(id)mockDesc, &pStencil8);
        assert(bBuf != nil && bBuf.contents != nullptr);
        assert(pStencil8.border_color == NM_A740_BORDER_CUSTOM);
        const uint8_t *slot0Bytes =
            static_cast<const uint8_t *>(bBuf.contents) + (size_t)pStencil8.border_color_slot * 128u;
        uint64_t packedUi16 = 0u;
        uint32_t packedUi8 = 0u;
        std::memcpy(&packedUi16, slot0Bytes + 16u, sizeof(packedUi16));
        std::memcpy(&packedUi8, slot0Bytes + 48u, sizeof(packedUi8));
        assert(packedUi16 == expectedIntUi16);
        assert(packedUi8 == expectedIntUi8);

        NmA740SamplerDescParams pX32{};
        mockDesc.pixelFormat = MTLPixelFormatX32_Stencil8;
        id<MTLBuffer> bBufX32 = nmv2_border_color_configure_sampler(
            &ownerSentinel, dev, (MTLSamplerDescriptor *)(id)mockDesc, &pX32);
        assert(bBufX32 == bBuf);
        assert(pX32.border_color == NM_A740_BORDER_CUSTOM);
        assert(pX32.border_color_slot == pStencil8.border_color_slot);

#if TARGET_OS_OSX || TARGET_OS_MACCATALYST
        NmA740SamplerDescParams pX24{};
        mockDesc.pixelFormat = MTLPixelFormatX24_Stencil8;
        id<MTLBuffer> bBufX24 = nmv2_border_color_configure_sampler(
            &ownerSentinel, dev, (MTLSamplerDescriptor *)(id)mockDesc, &pX24);
        assert(bBufX24 == bBuf);
        assert(pX24.border_color == NM_A740_BORDER_CUSTOM);
        assert(pX24.border_color_slot == pStencil8.border_color_slot);
#endif

        // Control: non-integer format with identical raw bits gets isInt=0 and a distinct slot.
        NmA740SamplerDescParams pUnorm{};
        mockDesc.pixelFormat = MTLPixelFormatRGBA8Unorm;
        id<MTLBuffer> bBufUnorm = nmv2_border_color_configure_sampler(
            &ownerSentinel, dev, (MTLSamplerDescriptor *)(id)mockDesc, &pUnorm);
        assert(bBufUnorm == bBuf);
        assert(pUnorm.border_color == NM_A740_BORDER_CUSTOM);
        assert(pUnorm.border_color_slot != pStencil8.border_color_slot);
        const uint8_t *slotUnormBytes =
            static_cast<const uint8_t *>(bBuf.contents) + (size_t)pUnorm.border_color_slot * 128u;
        uint64_t unormUi16 = 0xDEADBEEFULL;
        uint32_t unormUi8 = 0xDEADBEEFu;
        std::memcpy(&unormUi16, slotUnormBytes + 16u, sizeof(unormUi16));
        std::memcpy(&unormUi8, slotUnormBytes + 48u, sizeof(unormUi8));
        assert(unormUi16 == 0u && unormUi8 == 0u);

        nmv2_border_color_release_owner(&ownerSentinel);
        assert(nmv2_border_color_get_buffer(&ownerSentinel) == nil);

        // 2. Metal 4 render encoder barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:
        //    must forward kNMV2BarrierScopeRenderTargets and take the full render-target barrier path.
        assert(kNMV2BarrierScopeRenderTargets == (MTLBarrierScope)(1UL << 2));

        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:16
                                                                                     height:16
                                                                                  mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> rt = [dev newTextureWithDescriptor:td];
        assert(rt != nil);

        NSError *err = nil;
        MTL4CommandAllocatorDescriptor *allocDesc = [[MTL4CommandAllocatorDescriptor alloc] init];
        id<MTL4CommandAllocator> allocator = [dev newCommandAllocatorWithDescriptor:allocDesc error:&err];
        assert(allocator != nil && err == nil);
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        assert(cb4 != nil);

        [cb4 beginCommandBufferWithAllocator:allocator];
        MTL4RenderPassDescriptor *rpd4 = [[MTL4RenderPassDescriptor alloc] init];
        rpd4.colorAttachments[0].texture = rt;
        rpd4.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd4.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTL4RenderCommandEncoder> re4 =
            [cb4 renderCommandEncoderWithDescriptor:rpd4 options:(MTL4RenderEncoderOptions)0];
        assert(re4 != nil);
        [re4 barrierAfterEncoderStages:MTLStageVertex
                   beforeEncoderStages:MTLStageFragment
                     visibilityOptions:MTL4VisibilityOptionNone];
        [re4 endEncoding];
        [cb4 endCommandBuffer];

        // 2a. Spy replay verifies exact forwarded scope includes kNMV2BarrierScopeRenderTargets.
        NMV2TestBarrierSpyRenderEncoder *spyRe = [[NMV2TestBarrierSpyRenderEncoder alloc] init];
        NMV2TestBarrierSpyCommandBuffer *spyCb = [[NMV2TestBarrierSpyCommandBuffer alloc] init];
        spyCb.spyEncoder = spyRe;
        BOOL ok = nm_v2_m4_replay_command_buffers(dev, (id)spyCb, @[cb4], &err);
        assert(ok && err == nil);
        assert(spyRe.ended == YES);
        assert(spyRe.barrierCount == 1u);
        assert((spyRe.lastScope & kNMV2BarrierScopeRenderTargets) != 0);
        assert(spyRe.lastScope == (MTLBarrierScopeBuffers | MTLBarrierScopeTextures | kNMV2BarrierScopeRenderTargets));
        assert(spyRe.lastAfter == (MTLRenderStageVertex | MTLRenderStageFragment));
        assert(spyRe.lastBefore == (MTLRenderStageVertex | MTLRenderStageFragment));

        // 2b. Real NMV2RenderCommandEncoder replay verifies full nm_v2_batch_barrier(batch, 1, 1)
        //     (inline_args == [0, 0, 0, 0, 0]) instead of degraded nm_v2_batch_barrier_scoped.
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> probeBuf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        assert(q != nil && probeBuf != nil);
        id<MTLCommandBuffer> realCb = [q commandBuffer];
        ok = nm_v2_m4_replay_command_buffers(dev, realCb, @[cb4], &err);
        assert(ok && err == nil);
        [realCb commit];
        [realCb waitUntilCompleted];
        assert(realCb.status == MTLCommandBufferStatusCompleted);

        NmV2Device *rawDev = nullptr;
        Ivar bbIvar = class_getInstanceVariable(object_getClass(probeBuf), "_backendBox");
        assert(bbIvar != nullptr);
        id bbObj = object_getIvar(probeBuf, bbIvar);
        assert(bbObj != nil);
        get_ivar_bytes(bbObj, "_dev", &rawDev, sizeof(rawDev));
        assert(rawDev != nullptr);

        std::vector<uint8_t> batchBuf(262144);
        size_t batchLen = 0;
        uint64_t batchGen = 0;
        assert(nm_v2_host_test_copy_last_frozen_batch(
                   rawDev, batchBuf.data(), batchBuf.size(), &batchLen, &batchGen) == NM_V2_OK);
        const auto *hdr = reinterpret_cast<const NmCommandBatchHeader *>(batchBuf.data());
        const auto *cmds = reinterpret_cast<const NmCommandRecord *>(batchBuf.data() + hdr->commands_offset);
        uint32_t fullRtBarriers = 0u;
        for (uint32_t ci = 0; ci < hdr->command_count; ++ci) {
            if (cmds[ci].opcode == NM_CMD_BARRIER && cmds[ci].pass_id != 0u) {
                assert((cmds[ci].flags & (NM_CMD_FLAG_REQUIRES_CACHE_FLUSH | NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE)) ==
                       (NM_CMD_FLAG_REQUIRES_CACHE_FLUSH | NM_CMD_FLAG_REQUIRES_CACHE_INVALIDATE));
                assert(cmds[ci].inline_args[0] == 0ULL &&
                       cmds[ci].inline_args[1] == 0ULL &&
                       cmds[ci].inline_args[2] == 0ULL);
                ++fullRtBarriers;
            }
        }
        assert(fullRtBarriers == 1u);

        printf("PASS: test_ios_border_color_stencil_and_m4_rt_barrier\n");
    }
}
#pragma clang diagnostic pop

int main() {
    // Enable opt-in volatile backing purge for host purgeable-state tests unless caller overrides.
    setenv("NATIVE_METAL_ENABLE_VOLATILE_PURGE", "1", 0);
    // Keep PASS lines that precede a failing assert(): stdout is a pipe under run_objc_tests.py.
    setvbuf(stdout, nullptr, _IOLBF, 0);
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        assert(dev != nil);
        NMV2_RUN_TEST(test_device_buffer_and_empty_command_buffer, dev);
        NMV2_RUN_TEST(test_base_limits_table, dev);
        NMV2_RUN_TEST(test_framebuffer_read_capability_reported, dev);
        NMV2_RUN_TEST(test_dynamic_attribute_stride_advertised, dev);
        NMV2_RUN_TEST(test_bytes_no_copy_unaligned_and_odd_length, dev);
        NMV2_RUN_TEST(test_tiled_subrect_texture_copy, dev);
        NMV2_RUN_TEST(test_failed_command_buffer_signals_events, dev);
        NMV2_RUN_TEST(test_fragmentless_pipeline_with_color_attachment, dev);
        NMV2_RUN_TEST(test_windowserver_linear_textures_all_geometries, dev);
        NMV2_RUN_TEST(test_protocol_selector_coverage, dev);
        NMV2_RUN_TEST(test_device_capability_answers, dev);
        NMV2_RUN_TEST(test_phase0_adreno830_gpu_profile_and_device_metadata, dev);
        NMV2_RUN_TEST(test_residency_set_roundtrip, dev);
        NMV2_RUN_TEST(test_protocol_fallback_scalar_only);
        NMV2_RUN_TEST(test_unified_log_errors_and_unsupported_notes_once, dev);
        NMV2_RUN_TEST(test_linked_functions_groups_collection_and_dedup, dev);
        NMV2_RUN_TEST(test_preloaded_and_compile_option_libraries_link, dev);
        NMV2_RUN_TEST(test_library_specialized_function_cache, dev);
        NMV2_RUN_TEST(test_shared_texture_handle_roundtrip, dev);
        NMV2_RUN_TEST(test_bindless_slice_covers_reflected_slots, dev);
        NMV2_RUN_TEST(test_pipeline_reflection_reported, dev);
        NMV2_RUN_TEST(test_imagefilter_compute_pipeline_links_through_driver_library, dev);
        NMV2_RUN_TEST(test_imagefilter_library_spi_fails_cleanly, dev);
#if !defined(NM_V2_NO_AIR_COMPILER)
        NMV2_RUN_TEST(test_imagefilter_request5_links_ci_kernel_main, dev);
        NMV2_RUN_TEST(test_stitched_long_function_name_and_coreimage_hdr_dag, dev);
#endif
        NMV2_RUN_TEST(test_direct_lease_scan_with_unrelated_host_imports, dev);
        NMV2_RUN_TEST(test_submit_and_pipeline_cache_not_blocked_by_shader_compile, dev);
        NMV2_RUN_TEST(test_async_compile_runs_at_caller_qos, dev);
        NMV2_RUN_TEST(test_async_compile_runs_concurrently_without_hardcoded_cap, dev);
        NMV2_RUN_TEST(test_realtime_executors_keep_queue_semantics, dev);
        NMV2_RUN_TEST(test_buffer_tracking_root_token_nocopy_and_small_slab, dev);
        NMV2_RUN_TEST(test_nonuniform_dispatch_threads_pm4_and_barrier_occupancy, dev);
        NMV2_RUN_TEST(test_bc1_to_bc7_textures_uploads_and_blits, dev);
        NMV2_RUN_TEST(test_cpu_error_preserves_shared_desc_arena, dev);
        NMV2_RUN_TEST(test_r4_purgeable_memory_chrome_and_gl_apis, dev);
        NMV2_RUN_TEST(test_r5_unload_shader_caches_and_iosurface_lru, dev);
        NMV2_RUN_TEST(test_r7_single_sample_and_staging_pool, dev);
        NMV2_RUN_TEST(test_chip_aware_single_sample_and_air_flags, dev);
#if !defined(NM_V2_NO_AIR_COMPILER)
        NMV2_RUN_TEST(test_r9_air_compiler_idle_teardown);
        NMV2_RUN_TEST(test_concurrent_air_compiler_leases_and_teardown_deferral);
#endif
        NMV2_RUN_TEST(test_depth_stencil_buffer_texture_copies, dev);
        NMV2_RUN_TEST(test_argument_encoder_tier2_encoding, dev);
        NMV2_RUN_TEST(test_argument_encoder_from_buffer_binding_and_layout, dev);
        NMV2_RUN_TEST(test_r11_gl_drawable_vendor_and_spi_surface, dev);
        NMV2_RUN_TEST(test_r11b_mtlb_wrap_reflection_and_glir_path, dev);
        NMV2_RUN_TEST(test_r11c_gl_plugin_data_thresholds_and_yflip_viewport_scissor, dev);
        NMV2_RUN_TEST(test_r12_vfd_bindless_skip_and_draw_bundle_scissor_clamp, dev);
        NMV2_RUN_TEST(test_r13_compute_bindless_skip_and_async_gl_commit, dev);
        NMV2_RUN_TEST(test_r14_batched_indexed_draws_did_modify_and_async_gl_flush, dev);
        NMV2_RUN_TEST(test_r15_64b_bindless_local_arena_and_compute_bundle, dev);
        NMV2_RUN_TEST(test_occlusion_query_validation_dedup_batching_and_lazy_scratch, dev);
        NMV2_RUN_TEST(test_iosurface_active_ro_then_rw_shadow_fallback, dev);
        NMV2_RUN_TEST(test_a740_shared_rt_ubwc_gate_small_slab_and_wc_iosurface, dev);
        NMV2_RUN_TEST(test_a740_scheduled_present_and_ios_feature_sets, dev);
        NMV2_RUN_TEST(test_tier2_null_desc_gpu_handle_and_heap_cs_only_tiled63, dev);
        NMV2_RUN_TEST(test_binary_archives_arc01_to_arc06, dev);
        NMV2_RUN_TEST(test_xr10_formats_and_color_helpers, dev);
        NMV2_RUN_TEST(test_ycbcr_color_helpers_and_raw_swizzle, dev);
        NMV2_RUN_TEST(test_counter_sample_buffer_and_timestamps, dev);
        NMV2_RUN_TEST(test_metal3_io_command_queue_and_compression, dev);
        NMV2_RUN_TEST(test_metal3_function_linking_and_vft, dev);
        NMV2_RUN_TEST(test_metal3_indirect_command_buffers, dev);
        NMV2_RUN_TEST(test_metal3_sparse_textures_buffers_and_resource_state_encoder, dev);
        NMV2_RUN_TEST(test_metal3_mesh_pipeline_and_encoder_state, dev);
        NMV2_RUN_TEST(test_metal3_raytracing_accel_and_encoder, dev);
        NMV2_RUN_TEST(test_metal31_arch_compute_stride_and_atomic_texture, dev);
        NMV2_RUN_TEST(test_metal32_log_state_shader_logging_and_binary_archive, dev);
        NMV2_RUN_TEST(test_qa_fifo_completion_and_vft_tpg_spec_guards, dev);
        NMV2_RUN_TEST(test_metal4_core_execution_and_unified_encoders, dev);
        NMV2_RUN_TEST(test_metal4_compiler_archive_and_counter_heap, dev);
        NMV2_RUN_TEST(test_metal4_tensors_and_gpu_copy, dev);
        NMV2_RUN_TEST(test_g03_parallel_encoder_lodbias_forwarding, dev);
        NMV2_RUN_TEST(test_g01_intersection_function_table_registrations, dev);
        NMV2_RUN_TEST(test_g04_gpu_icb_encoder_fail_closed, dev);
        NMV2_RUN_TEST(test_g05_g06_tensor_scales_and_subbyte, dev);
        NMV2_RUN_TEST(test_metal4_capabilities_and_sampler_reduction_mode, dev);
        NMV2_RUN_TEST(test_staging_pool_and_a830_shared_rt_ubwc_upload, dev);
        NMV2_RUN_TEST(test_p5b_batched_direct_draws_and_setvertexbytes, dev);
        NMV2_RUN_TEST(test_ios_border_color_stencil_and_m4_rt_barrier, dev);
        NMV2_RUN_TEST(bench_realtime_waiter_under_cpu_contention, dev);
    }
    printf("ALL NMV2 OBJC++ HOST RUNTIME TESTS PASSED\n");
    return 0;
}
