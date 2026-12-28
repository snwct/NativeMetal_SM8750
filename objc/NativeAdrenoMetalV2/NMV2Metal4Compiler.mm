// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "NMV2Metal4Compiler.h"
#import "NMV2Metal4Bridge.h"

#import <objc/message.h>
#import <objc/runtime.h>
#include <atomic>
#include <mutex>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

namespace {

static char kNMV2M4BaseRenderDescAssocKey = 0;

static NSError *nmv2_m4_compiler_error(NSInteger code, NSString *msg) {
    return [NSError errorWithDomain:@"org.unixnu.nativemetal.metal4.compiler"
                               code:code
                           userInfo:@{NSLocalizedDescriptionKey: msg ?: @"MTL4Compiler error"}];
}

static dispatch_queue_t nmv2_m4_compile_queue() {
    static dispatch_queue_t q = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        q = dispatch_queue_create("org.unixnu.nativemetal.mtl4.compiler", DISPATCH_QUEUE_CONCURRENT);
    });
    return q;
}

static MTLPipelineOption nmv2_m4_pipeline_options(MTL4PipelineOptions * _Nullable opts,
                                                  BOOL failOnArchiveMiss) {
    MTLPipelineOption out = MTLPipelineOptionNone;
    if (opts) {
        if ((opts.shaderReflection & MTL4ShaderReflectionBindingInfo) != 0u) {
            out |= MTLPipelineOptionArgumentInfo;
        }
        if ((opts.shaderReflection & MTL4ShaderReflectionBufferTypeInfo) != 0u) {
            out |= MTLPipelineOptionBufferTypeInfo;
        }
    }
    if (failOnArchiveMiss) {
        out |= MTLPipelineOptionFailOnBinaryArchiveMiss;
    }
    return out;
}

static NSArray<id<MTLBinaryArchive>> * _Nullable nmv2_m4_extract_binary_archives(
    MTL4CompilerTaskOptions * _Nullable taskOpts,
    id<MTLBinaryArchive> _Nullable extraArchive) {
    NSMutableArray<id<MTLBinaryArchive>> *arr = nil;
    if (extraArchive) {
        arr = [[NSMutableArray alloc] initWithObjects:extraArchive, nil];
    }
    if (taskOpts && taskOpts.lookupArchives.count > 0u) {
        if (!arr) arr = [[NSMutableArray alloc] initWithCapacity:taskOpts.lookupArchives.count];
        for (id<MTL4Archive> a in taskOpts.lookupArchives) {
            if ([(id)a isKindOfClass:[NMV2Metal4Archive class]]) {
                id<MTLBinaryArchive> ba = [(NMV2Metal4Archive *)a nmv2BinaryArchive];
                if (ba) [arr addObject:ba];
            }
        }
    }
    return arr;
}

// Resolves any MTL4FunctionDescriptor hierarchy (Library, Specialized, Stitched) to an id<MTLFunction>.
static id<MTLFunction> _Nullable nmv2_m4_resolve_function(
    id<MTLDevice> device,
    MTL4FunctionDescriptor * _Nullable desc,
    NSError * _Nullable * _Nullable error) {
    if (!desc) return nil;

    if ([desc isKindOfClass:[MTL4LibraryFunctionDescriptor class]]) {
        MTL4LibraryFunctionDescriptor *ld = (MTL4LibraryFunctionDescriptor *)desc;
        if (!ld.library || ld.name.length == 0u) {
            if (error) *error = nmv2_m4_compiler_error(1, @"MTL4LibraryFunctionDescriptor missing library or name");
            return nil;
        }
        id<MTLFunction> fn = [ld.library newFunctionWithName:ld.name];
        if (!fn && error) {
            *error = nmv2_m4_compiler_error(2, [NSString stringWithFormat:
                @"function '%@' not found in MTLLibrary", ld.name]);
        }
        return fn;
    }

    if ([desc isKindOfClass:[MTL4SpecializedFunctionDescriptor class]]) {
        MTL4SpecializedFunctionDescriptor *sd = (MTL4SpecializedFunctionDescriptor *)desc;
        if (!sd.functionDescriptor) {
            if (error) *error = nmv2_m4_compiler_error(1, @"MTL4SpecializedFunctionDescriptor missing base functionDescriptor");
            return nil;
        }
        if ([sd.functionDescriptor isKindOfClass:[MTL4LibraryFunctionDescriptor class]]) {
            MTL4LibraryFunctionDescriptor *base = (MTL4LibraryFunctionDescriptor *)sd.functionDescriptor;
            if (!base.library || base.name.length == 0u) {
                if (error) *error = nmv2_m4_compiler_error(1, @"specialized base descriptor missing library or name");
                return nil;
            }
            MTLFunctionDescriptor *fdesc = [MTLFunctionDescriptor functionDescriptor];
            fdesc.name = base.name;
            if (sd.specializedName) fdesc.specializedName = sd.specializedName;
            if (sd.constantValues) fdesc.constantValues = sd.constantValues;
            if ([base.library respondsToSelector:@selector(newFunctionWithDescriptor:error:)]) {
                return [base.library newFunctionWithDescriptor:fdesc error:error];
            }
            if (sd.constantValues) {
                return [base.library newFunctionWithName:base.name
                                          constantValues:sd.constantValues
                                                   error:error];
            }
            return [base.library newFunctionWithName:base.name];
        }
        // Fallback: resolve nested descriptor directly.
        return nmv2_m4_resolve_function(device, sd.functionDescriptor, error);
    }

    if ([desc isKindOfClass:[MTL4StitchedFunctionDescriptor class]]) {
        MTL4StitchedFunctionDescriptor *st = (MTL4StitchedFunctionDescriptor *)desc;
        if (!st.functionGraph) {
            if (error) *error = nmv2_m4_compiler_error(1, @"MTL4StitchedFunctionDescriptor missing functionGraph");
            return nil;
        }
        NSMutableArray<id<MTLFunction>> *fns =
            [[NSMutableArray alloc] initWithCapacity:st.functionDescriptors.count];
        for (MTL4FunctionDescriptor *sub in st.functionDescriptors) {
            id<MTLFunction> f = nmv2_m4_resolve_function(device, sub, error);
            if (!f) return nil;
            [fns addObject:f];
        }
        MTLStitchedLibraryDescriptor *sld = [[MTLStitchedLibraryDescriptor alloc] init];
        sld.functionGraphs = @[st.functionGraph];
        sld.functions = fns;
        id<MTLLibrary> stitchedLib = [device newLibraryWithStitchedDescriptor:sld error:error];
        if (!stitchedLib) return nil;
        NSString *gName = st.functionGraph.functionName;
        if (gName.length == 0u) gName = stitchedLib.functionNames.firstObject;
        if (gName.length == 0u) {
            if (error) *error = nmv2_m4_compiler_error(2, @"stitched library produced no entry function");
            return nil;
        }
        return [stitchedLib newFunctionWithName:gName];
    }

    if (error) {
        *error = nmv2_m4_compiler_error(1, [NSString stringWithFormat:
            @"unsupported MTL4FunctionDescriptor subclass: %@", NSStringFromClass([desc class])]);
    }
    return nil;
}

static MTLLinkedFunctions * _Nullable nmv2_m4_build_linked_functions(
    id<MTLDevice> device,
    MTL4StaticLinkingDescriptor * _Nullable staticDesc,
    MTL4PipelineStageDynamicLinkingDescriptor * _Nullable dynDesc,
    NSError * _Nullable * _Nullable error) {
    const BOOL hasStatic = (staticDesc != nil) &&
        (staticDesc.functionDescriptors.count > 0u ||
         staticDesc.privateFunctionDescriptors.count > 0u ||
         staticDesc.groups.count > 0u);
    const BOOL hasDyn = (dynDesc != nil) && (dynDesc.binaryLinkedFunctions.count > 0u);
    if (!hasStatic && !hasDyn) return nil;

    MTLLinkedFunctions *lf = [MTLLinkedFunctions linkedFunctions];
    if (staticDesc.functionDescriptors.count > 0u) {
        NSMutableArray<id<MTLFunction>> *arr =
            [[NSMutableArray alloc] initWithCapacity:staticDesc.functionDescriptors.count];
        for (MTL4FunctionDescriptor *fd in staticDesc.functionDescriptors) {
            id<MTLFunction> f = nmv2_m4_resolve_function(device, fd, error);
            if (!f) return nil;
            [arr addObject:f];
        }
        lf.functions = arr;
    }
    if (staticDesc.privateFunctionDescriptors.count > 0u) {
        NSMutableArray<id<MTLFunction>> *arr =
            [[NSMutableArray alloc] initWithCapacity:staticDesc.privateFunctionDescriptors.count];
        for (MTL4FunctionDescriptor *fd in staticDesc.privateFunctionDescriptors) {
            id<MTLFunction> f = nmv2_m4_resolve_function(device, fd, error);
            if (!f) return nil;
            [arr addObject:f];
        }
        lf.privateFunctions = arr;
    }
    if (staticDesc.groups.count > 0u) {
        NSMutableDictionary<NSString *, NSArray<id<MTLFunction>> *> *groups =
            [[NSMutableDictionary alloc] initWithCapacity:staticDesc.groups.count];
        for (NSString *k in staticDesc.groups) {
            NSArray<MTL4FunctionDescriptor *> *fds = staticDesc.groups[k];
            NSMutableArray<id<MTLFunction>> *arr = [[NSMutableArray alloc] initWithCapacity:fds.count];
            for (MTL4FunctionDescriptor *fd in fds) {
                id<MTLFunction> f = nmv2_m4_resolve_function(device, fd, error);
                if (!f) return nil;
                [arr addObject:f];
            }
            groups[k] = arr;
        }
        lf.groups = groups;
    }
    if (dynDesc && dynDesc.binaryLinkedFunctions.count > 0u) {
        NSMutableArray<id<MTLFunction>> *bins =
            [[NSMutableArray alloc] initWithCapacity:dynDesc.binaryLinkedFunctions.count];
        for (id<MTL4BinaryFunction> bf in dynDesc.binaryLinkedFunctions) {
            if ([(id)bf isKindOfClass:[NMV2Metal4BinaryFunction class]]) {
                id<MTLFunction> f = [(NMV2Metal4BinaryFunction *)bf nmv2UnderlyingFunction];
                if (f) [bins addObject:f];
            }
        }
        if (bins.count > 0u) {
            lf.binaryFunctions = bins;
        }
    }
    return lf;
}

static MTLComputePipelineDescriptor * _Nullable nmv2_m4_translate_compute_desc(
    id<MTLDevice> device,
    MTL4ComputePipelineDescriptor *desc4,
    MTL4PipelineStageDynamicLinkingDescriptor * _Nullable dynDesc,
    MTL4CompilerTaskOptions * _Nullable taskOpts,
    id<MTLBinaryArchive> _Nullable extraArchive,
    NSError * _Nullable * _Nullable error) {
    if (!desc4 || !desc4.computeFunctionDescriptor) {
        if (error) *error = nmv2_m4_compiler_error(1, @"MTL4ComputePipelineDescriptor missing computeFunctionDescriptor");
        return nil;
    }
    id<MTLFunction> fn = nmv2_m4_resolve_function(device, desc4.computeFunctionDescriptor, error);
    if (!fn) return nil;

    MTLComputePipelineDescriptor *d = [[MTLComputePipelineDescriptor alloc] init];
    d.computeFunction = fn;
    if (desc4.label) d.label = desc4.label;
    d.threadGroupSizeIsMultipleOfThreadExecutionWidth = desc4.threadGroupSizeIsMultipleOfThreadExecutionWidth;
    d.maxTotalThreadsPerThreadgroup = desc4.maxTotalThreadsPerThreadgroup;
    d.supportIndirectCommandBuffers =
        (desc4.supportIndirectCommandBuffers == MTL4IndirectCommandBufferSupportStateEnabled);
    if (dynDesc) {
        if (dynDesc.maxCallStackDepth > 0u) {
            d.maxCallStackDepth = dynDesc.maxCallStackDepth;
        }
        if (dynDesc.preloadedLibraries.count > 0u) {
            d.preloadedLibraries = dynDesc.preloadedLibraries;
        }
    }
    NSError *linkErr = nil;
    MTLLinkedFunctions *lf = nmv2_m4_build_linked_functions(
        device, desc4.staticLinkingDescriptor, dynDesc, &linkErr);
    if (linkErr) {
        if (error) *error = linkErr;
        return nil;
    }
    if (lf) d.linkedFunctions = lf;

    NSArray<id<MTLBinaryArchive>> *archives = nmv2_m4_extract_binary_archives(taskOpts, extraArchive);
    if (archives.count > 0u) d.binaryArchives = archives;

    if (desc4.options && [d respondsToSelector:@selector(setShaderValidation:)]) {
        d.shaderValidation = desc4.options.shaderValidation;
    }
    return d;
}

static void nmv2_m4_copy_color_attachments(
    MTL4RenderPipelineColorAttachmentDescriptorArray *srcArr,
    MTLRenderPipelineColorAttachmentDescriptorArray *dstArr) {
    if (!srcArr || !dstArr) return;
    for (NSUInteger i = 0; i < 8u; ++i) {
        MTL4RenderPipelineColorAttachmentDescriptor *src = srcArr[i];
        if (!src) continue;
        MTLRenderPipelineColorAttachmentDescriptor *dst = dstArr[i];
        dst.pixelFormat = src.pixelFormat;
        dst.blendingEnabled = (src.blendingState == MTL4BlendStateEnabled);
        dst.sourceRGBBlendFactor = src.sourceRGBBlendFactor;
        dst.destinationRGBBlendFactor = src.destinationRGBBlendFactor;
        dst.rgbBlendOperation = src.rgbBlendOperation;
        dst.sourceAlphaBlendFactor = src.sourceAlphaBlendFactor;
        dst.destinationAlphaBlendFactor = src.destinationAlphaBlendFactor;
        dst.alphaBlendOperation = src.alphaBlendOperation;
        dst.writeMask = src.writeMask;
    }
}

static MTLRenderPipelineDescriptor * _Nullable nmv2_m4_translate_render_desc(
    id<MTLDevice> device,
    MTL4RenderPipelineDescriptor *desc4,
    MTL4RenderPipelineDynamicLinkingDescriptor * _Nullable dynDesc,
    MTL4CompilerTaskOptions * _Nullable taskOpts,
    id<MTLBinaryArchive> _Nullable extraArchive,
    NSError * _Nullable * _Nullable error) {
    if (!desc4 || !desc4.vertexFunctionDescriptor) {
        if (error) *error = nmv2_m4_compiler_error(1, @"MTL4RenderPipelineDescriptor missing vertexFunctionDescriptor");
        return nil;
    }
    id<MTLFunction> vs = nmv2_m4_resolve_function(device, desc4.vertexFunctionDescriptor, error);
    if (!vs) return nil;
    id<MTLFunction> fs = nil;
    if (desc4.fragmentFunctionDescriptor) {
        fs = nmv2_m4_resolve_function(device, desc4.fragmentFunctionDescriptor, error);
        if (!fs) return nil;
    }

    MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
    if (desc4.label) d.label = desc4.label;
    d.vertexFunction = vs;
    d.fragmentFunction = fs;
    d.vertexDescriptor = desc4.vertexDescriptor;
    d.rasterSampleCount = desc4.rasterSampleCount ? desc4.rasterSampleCount : 1u;
    d.alphaToCoverageEnabled = (desc4.alphaToCoverageState == MTL4AlphaToCoverageStateEnabled);
    d.alphaToOneEnabled = (desc4.alphaToOneState == MTL4AlphaToOneStateEnabled);
    d.rasterizationEnabled = desc4.isRasterizationEnabled;
    d.maxVertexAmplificationCount = desc4.maxVertexAmplificationCount ? desc4.maxVertexAmplificationCount : 1u;
    d.inputPrimitiveTopology = desc4.inputPrimitiveTopology;
    d.supportIndirectCommandBuffers =
        (desc4.supportIndirectCommandBuffers == MTL4IndirectCommandBufferSupportStateEnabled);
    nmv2_m4_copy_color_attachments(desc4.colorAttachments, d.colorAttachments);

    NSError *linkErr = nil;
    MTLLinkedFunctions *vlf = nmv2_m4_build_linked_functions(
        device, desc4.vertexStaticLinkingDescriptor, dynDesc ? dynDesc.vertexLinkingDescriptor : nil, &linkErr);
    if (linkErr) { if (error) *error = linkErr; return nil; }
    if (vlf) d.vertexLinkedFunctions = vlf;

    MTLLinkedFunctions *flf = nmv2_m4_build_linked_functions(
        device, desc4.fragmentStaticLinkingDescriptor, dynDesc ? dynDesc.fragmentLinkingDescriptor : nil, &linkErr);
    if (linkErr) { if (error) *error = linkErr; return nil; }
    if (flf) d.fragmentLinkedFunctions = flf;

    if (dynDesc) {
        if (dynDesc.vertexLinkingDescriptor.preloadedLibraries.count > 0u) {
            d.vertexPreloadedLibraries = dynDesc.vertexLinkingDescriptor.preloadedLibraries;
        }
        if (dynDesc.fragmentLinkingDescriptor.preloadedLibraries.count > 0u) {
            d.fragmentPreloadedLibraries = dynDesc.fragmentLinkingDescriptor.preloadedLibraries;
        }
        if (dynDesc.vertexLinkingDescriptor.maxCallStackDepth > 0u) {
            d.maxVertexCallStackDepth = dynDesc.vertexLinkingDescriptor.maxCallStackDepth;
        }
        if (dynDesc.fragmentLinkingDescriptor.maxCallStackDepth > 0u) {
            d.maxFragmentCallStackDepth = dynDesc.fragmentLinkingDescriptor.maxCallStackDepth;
        }
    }

    NSArray<id<MTLBinaryArchive>> *archives = nmv2_m4_extract_binary_archives(taskOpts, extraArchive);
    if (archives.count > 0u) d.binaryArchives = archives;
    if (desc4.options && [d respondsToSelector:@selector(setShaderValidation:)]) {
        d.shaderValidation = desc4.options.shaderValidation;
    }
    return d;
}

static MTLMeshRenderPipelineDescriptor * _Nullable nmv2_m4_translate_mesh_desc(
    id<MTLDevice> device,
    MTL4MeshRenderPipelineDescriptor *desc4,
    MTL4RenderPipelineDynamicLinkingDescriptor * _Nullable dynDesc,
    MTL4CompilerTaskOptions * _Nullable taskOpts,
    id<MTLBinaryArchive> _Nullable extraArchive,
    NSError * _Nullable * _Nullable error) {
    if (!desc4 || !desc4.meshFunctionDescriptor) {
        if (error) *error = nmv2_m4_compiler_error(1, @"MTL4MeshRenderPipelineDescriptor missing meshFunctionDescriptor");
        return nil;
    }
    id<MTLFunction> objFn = nil;
    if (desc4.objectFunctionDescriptor) {
        objFn = nmv2_m4_resolve_function(device, desc4.objectFunctionDescriptor, error);
        if (!objFn) return nil;
    }
    id<MTLFunction> meshFn = nmv2_m4_resolve_function(device, desc4.meshFunctionDescriptor, error);
    if (!meshFn) return nil;
    id<MTLFunction> fragFn = nil;
    if (desc4.fragmentFunctionDescriptor) {
        fragFn = nmv2_m4_resolve_function(device, desc4.fragmentFunctionDescriptor, error);
        if (!fragFn) return nil;
    }

    MTLMeshRenderPipelineDescriptor *d = [[MTLMeshRenderPipelineDescriptor alloc] init];
    if (desc4.label) d.label = desc4.label;
    d.objectFunction = objFn;
    d.meshFunction = meshFn;
    d.fragmentFunction = fragFn;
    d.maxTotalThreadsPerObjectThreadgroup = desc4.maxTotalThreadsPerObjectThreadgroup;
    d.maxTotalThreadsPerMeshThreadgroup = desc4.maxTotalThreadsPerMeshThreadgroup;
    d.objectThreadgroupSizeIsMultipleOfThreadExecutionWidth =
        desc4.objectThreadgroupSizeIsMultipleOfThreadExecutionWidth;
    d.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth =
        desc4.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth;
    d.payloadMemoryLength = desc4.payloadMemoryLength;
    d.maxTotalThreadgroupsPerMeshGrid = desc4.maxTotalThreadgroupsPerMeshGrid;
    d.rasterSampleCount = desc4.rasterSampleCount ? desc4.rasterSampleCount : 1u;
    d.alphaToCoverageEnabled = (desc4.alphaToCoverageState == MTL4AlphaToCoverageStateEnabled);
    d.alphaToOneEnabled = (desc4.alphaToOneState == MTL4AlphaToOneStateEnabled);
    d.rasterizationEnabled = desc4.isRasterizationEnabled;
    d.maxVertexAmplificationCount = desc4.maxVertexAmplificationCount ? desc4.maxVertexAmplificationCount : 1u;
    nmv2_m4_copy_color_attachments(desc4.colorAttachments, d.colorAttachments);

    NSError *linkErr = nil;
    MTLLinkedFunctions *flf = nmv2_m4_build_linked_functions(
        device, desc4.fragmentStaticLinkingDescriptor, dynDesc ? dynDesc.fragmentLinkingDescriptor : nil, &linkErr);
    if (linkErr) { if (error) *error = linkErr; return nil; }
    if (flf) d.fragmentLinkedFunctions = flf;

    NSArray<id<MTLBinaryArchive>> *archives = nmv2_m4_extract_binary_archives(taskOpts, extraArchive);
    if (archives.count > 0u) d.binaryArchives = archives;
    return d;
}

} // namespace

// ============================================================================
// NMV2Metal4CompilerTask (<MTL4CompilerTask>)
// ============================================================================

@interface NMV2Metal4CompilerTask : NSObject <MTL4CompilerTask>
- (instancetype)initWithCompiler:(id<MTL4Compiler>)compiler;
- (void)nmv2MarkCompiling;
- (void)nmv2MarkFinished;
@end

@implementation NMV2Metal4CompilerTask {
@private
    __weak id<MTL4Compiler> _compiler;
    std::atomic<NSInteger> _status;
    dispatch_semaphore_t _doneSem;
}

- (instancetype)initWithCompiler:(id<MTL4Compiler>)compiler {
    self = [super init];
    if (!self) return nil;
    _compiler = compiler;
    _status.store((NSInteger)MTL4CompilerTaskStatusScheduled, std::memory_order_release);
    _doneSem = dispatch_semaphore_create(0);
    return self;
}

- (id<MTL4Compiler>)compiler {
    return _compiler;
}

- (MTL4CompilerTaskStatus)status {
    return (MTL4CompilerTaskStatus)_status.load(std::memory_order_acquire);
}

- (void)nmv2MarkCompiling {
    _status.store((NSInteger)MTL4CompilerTaskStatusCompiling, std::memory_order_release);
}

- (void)nmv2MarkFinished {
    _status.store((NSInteger)MTL4CompilerTaskStatusFinished, std::memory_order_release);
    dispatch_semaphore_signal(_doneSem);
}

- (void)waitUntilCompleted {
    if (_status.load(std::memory_order_acquire) == (NSInteger)MTL4CompilerTaskStatusFinished) {
        return;
    }
    dispatch_semaphore_wait(_doneSem, DISPATCH_TIME_FOREVER);
    // Re-signal so multiple waiters or repeated waitUntilCompleted calls never block.
    dispatch_semaphore_signal(_doneSem);
}

@end

// ============================================================================
// NMV2Metal4BinaryFunction (<MTL4BinaryFunction>)
// ============================================================================

@implementation NMV2Metal4BinaryFunction {
@private
    id<MTLFunction> _function;
    NSString *_name;
    MTL4BinaryFunctionOptions _options;
}

- (instancetype)initWithFunction:(id<MTLFunction>)function
                            name:(nullable NSString *)name
                         options:(MTL4BinaryFunctionOptions)options {
    self = [super init];
    if (!self) return nil;
    _function = function;
    _name = (name.length > 0u) ? [name copy] : [function.name copy];
    _options = options;
    return self;
}

- (NSString *)name {
    return _name;
}

- (MTLFunctionType)functionType {
    return _function ? _function.functionType : MTLFunctionTypeKernel;
}

- (id<MTLFunction>)nmv2UnderlyingFunction {
    return _function;
}

- (MTL4BinaryFunctionOptions)nmv2Options {
    return _options;
}

@end

// ============================================================================
// NMV2Metal4Archive (<MTL4Archive>) — Reuses NMV2BinaryArchive (NMBA0001)
// ============================================================================

@implementation NMV2Metal4Archive {
@private
    std::mutex _mu;
    __weak id<MTLDevice> _device;
    id<MTLBinaryArchive> _binaryArchive;
    NSString *_label;
}

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                                    url:(NSURL *)url
                                  error:(NSError * _Nullable * _Nullable)error {
    if (!device || !url) {
        if (error) *error = nmv2_m4_compiler_error(1, @"newArchiveWithURL: device or URL is nil");
        return nil;
    }
    MTLBinaryArchiveDescriptor *bd = [[MTLBinaryArchiveDescriptor alloc] init];
    bd.url = url;
    id<MTLBinaryArchive> ba = [device newBinaryArchiveWithDescriptor:bd error:error];
    if (!ba) return nil;
    self = [super init];
    if (!self) return nil;
    _device = device;
    _binaryArchive = ba;
    _label = url.lastPathComponent ? [url.lastPathComponent copy] : nil;
    return self;
}

- (NSString *)label {
    std::lock_guard<std::mutex> lock(_mu);
    return _label;
}

- (void)setLabel:(NSString *)label {
    std::lock_guard<std::mutex> lock(_mu);
    _label = label ? [label copy] : nil;
    if (_label) _binaryArchive.label = _label;
}

- (id<MTLBinaryArchive>)nmv2BinaryArchive {
    return _binaryArchive;
}

- (nullable id<MTLComputePipelineState>)_newComputePipelineWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                                 dynamicLinkingDescriptor:(nullable MTL4PipelineStageDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                                                    error:(NSError **)error {
    id<MTLDevice> dev = _device;
    if (!dev || !_binaryArchive) {
        if (error) *error = nmv2_m4_compiler_error(3, @"MTL4Archive device unavailable");
        return nil;
    }
    MTLComputePipelineDescriptor *d = nmv2_m4_translate_compute_desc(
        dev, descriptor, dynamicLinkingDescriptor, nil, _binaryArchive, error);
    if (!d) return nil;
    const MTLPipelineOption opts = nmv2_m4_pipeline_options(descriptor.options, YES);
    return [dev newComputePipelineStateWithDescriptor:d options:opts reflection:nil error:error];
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                                                        error:(NSError **)error {
    return [self _newComputePipelineWithDescriptor:descriptor dynamicLinkingDescriptor:nil error:error];
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                                     dynamicLinkingDescriptor:(MTL4PipelineStageDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                                                        error:(NSError **)error {
    return [self _newComputePipelineWithDescriptor:descriptor
                          dynamicLinkingDescriptor:dynamicLinkingDescriptor
                                             error:error];
}

- (nullable id<MTLRenderPipelineState>)_newRenderPipelineWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                               dynamicLinkingDescriptor:(nullable MTL4RenderPipelineDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                                                  error:(NSError **)error {
    id<MTLDevice> dev = _device;
    if (!dev || !_binaryArchive) {
        if (error) *error = nmv2_m4_compiler_error(3, @"MTL4Archive device unavailable");
        return nil;
    }
    const MTLPipelineOption opts = nmv2_m4_pipeline_options(descriptor.options, YES);
    if ([descriptor isKindOfClass:[MTL4RenderPipelineDescriptor class]]) {
        MTLRenderPipelineDescriptor *d = nmv2_m4_translate_render_desc(
            dev, (MTL4RenderPipelineDescriptor *)descriptor, dynamicLinkingDescriptor, nil, _binaryArchive, error);
        if (!d) return nil;
        return [dev newRenderPipelineStateWithDescriptor:d options:opts reflection:nil error:error];
    }
    if ([descriptor isKindOfClass:[MTL4MeshRenderPipelineDescriptor class]]) {
        MTLMeshRenderPipelineDescriptor *d = nmv2_m4_translate_mesh_desc(
            dev, (MTL4MeshRenderPipelineDescriptor *)descriptor, dynamicLinkingDescriptor, nil, _binaryArchive, error);
        if (!d) return nil;
        return [dev newRenderPipelineStateWithMeshDescriptor:d options:opts reflection:nil error:error];
    }
    if (error) {
        *error = nmv2_m4_compiler_error(1, @"unsupported MTL4PipelineDescriptor subclass for MTL4Archive");
    }
    return nil;
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                                      error:(NSError **)error {
    return [self _newRenderPipelineWithDescriptor:descriptor dynamicLinkingDescriptor:nil error:error];
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                   dynamicLinkingDescriptor:(MTL4RenderPipelineDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                                                      error:(NSError **)error {
    return [self _newRenderPipelineWithDescriptor:descriptor
                         dynamicLinkingDescriptor:dynamicLinkingDescriptor
                                            error:error];
}

- (nullable id<MTL4BinaryFunction>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor *)descriptor
                                                             error:(NSError **)error {
    id<MTLDevice> dev = _device;
    if (!dev || !descriptor || !descriptor.functionDescriptor) {
        if (error) *error = nmv2_m4_compiler_error(1, @"invalid MTL4BinaryFunctionDescriptor");
        return nil;
    }
    id<MTLFunction> fn = nmv2_m4_resolve_function(dev, descriptor.functionDescriptor, error);
    if (!fn) return nil;
    return [[NMV2Metal4BinaryFunction alloc] initWithFunction:fn name:descriptor.name options:descriptor.options];
}

@end

// ============================================================================
// NMV2Metal4PipelineDataSetSerializer (<MTL4PipelineDataSetSerializer>)
// ============================================================================

@implementation NMV2Metal4PipelineDataSetSerializer {
@private
    std::mutex _mu;
    __weak id<MTLDevice> _device;
    MTL4PipelineDataSetSerializerConfiguration _configuration;
    id<MTLBinaryArchive> _binaryArchive;
    NSMutableArray<NSDictionary *> *_scriptEntries;
}

- (instancetype)initWithDevice:(id<MTLDevice>)device
                    descriptor:(MTL4PipelineDataSetSerializerDescriptor *)descriptor {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _configuration = descriptor ? descriptor.configuration
                                : MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors;
    _scriptEntries = [[NSMutableArray alloc] init];
    if ((_configuration & MTL4PipelineDataSetSerializerConfigurationCaptureBinaries) != 0u && device) {
        MTLBinaryArchiveDescriptor *bd = [[MTLBinaryArchiveDescriptor alloc] init];
        _binaryArchive = [device newBinaryArchiveWithDescriptor:bd error:nil];
    }
    return self;
}

- (void)nmv2RecordComputeDescriptor:(MTLComputePipelineDescriptor *)descriptor
                              label:(nullable NSString *)label {
    if (!descriptor) return;
    std::lock_guard<std::mutex> lock(_mu);
    if ((_configuration & MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors) != 0u) {
        [_scriptEntries addObject:@{
            @"kind": @"compute",
            @"label": label ?: (descriptor.label ?: @""),
            @"function": descriptor.computeFunction.name ?: @"",
            @"maxTpg": @(descriptor.maxTotalThreadsPerThreadgroup),
        }];
    }
    if (_binaryArchive && (_configuration & MTL4PipelineDataSetSerializerConfigurationCaptureBinaries) != 0u) {
        [_binaryArchive addComputePipelineFunctionsWithDescriptor:descriptor error:nil];
    }
}

- (void)nmv2RecordRenderDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                             label:(nullable NSString *)label {
    if (!descriptor) return;
    std::lock_guard<std::mutex> lock(_mu);
    if ((_configuration & MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors) != 0u) {
        [_scriptEntries addObject:@{
            @"kind": @"render",
            @"label": label ?: (descriptor.label ?: @""),
            @"vertex": descriptor.vertexFunction.name ?: @"",
            @"fragment": descriptor.fragmentFunction.name ?: @"",
            @"rasterSampleCount": @(descriptor.rasterSampleCount),
        }];
    }
    if (_binaryArchive && (_configuration & MTL4PipelineDataSetSerializerConfigurationCaptureBinaries) != 0u) {
        [_binaryArchive addRenderPipelineFunctionsWithDescriptor:descriptor error:nil];
    }
}

- (void)nmv2RecordMeshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                           label:(nullable NSString *)label {
    if (!descriptor) return;
    std::lock_guard<std::mutex> lock(_mu);
    if ((_configuration & MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors) != 0u) {
        [_scriptEntries addObject:@{
            @"kind": @"mesh",
            @"label": label ?: (descriptor.label ?: @""),
            @"object": descriptor.objectFunction.name ?: @"",
            @"mesh": descriptor.meshFunction.name ?: @"",
            @"fragment": descriptor.fragmentFunction.name ?: @"",
        }];
    }
    if (_binaryArchive && (_configuration & MTL4PipelineDataSetSerializerConfigurationCaptureBinaries) != 0u) {
        if ([_binaryArchive respondsToSelector:@selector(addMeshRenderPipelineFunctionsWithDescriptor:error:)]) {
            [_binaryArchive addMeshRenderPipelineFunctionsWithDescriptor:descriptor error:nil];
        }
    }
}

- (BOOL)serializeAsArchiveAndFlushToURL:(NSURL *)url error:(NSError **)error {
    if ((_configuration & MTL4PipelineDataSetSerializerConfigurationCaptureBinaries) == 0u) {
        if (error) {
            *error = nmv2_m4_compiler_error(
                1, @"pipelineDataSetSerializer not configured with CaptureBinaries");
        }
        return NO;
    }
    if (!url) {
        if (error) *error = nmv2_m4_compiler_error(1, @"serializeAsArchiveAndFlushToURL: URL is nil");
        return NO;
    }
    std::lock_guard<std::mutex> lock(_mu);
    if (!_binaryArchive) {
        if (error) *error = nmv2_m4_compiler_error(3, @"backing MTLBinaryArchive unavailable");
        return NO;
    }
    return [_binaryArchive serializeToURL:url error:error];
}

- (nullable NSData *)serializeAsPipelinesScriptWithError:(NSError **)error {
    if ((_configuration & MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors) == 0u) {
        if (error) {
            *error = nmv2_m4_compiler_error(
                1, @"pipelineDataSetSerializer not configured with CaptureDescriptors");
        }
        return nil;
    }
    NSArray<NSDictionary *> *snapshot = nil;
    {
        std::lock_guard<std::mutex> lock(_mu);
        snapshot = [_scriptEntries copy];
    }
    NSDictionary *payload = @{
        @"format": @"NativeAdrenoMetal.MTL4PipelineScript.v1",
        @"pipelines": snapshot ?: @[],
    };
    return [NSJSONSerialization dataWithJSONObject:payload options:0 error:error];
}

@end

// ============================================================================
// NMV2Metal4Compiler (<MTL4Compiler>)
// ============================================================================

@implementation NMV2Metal4Compiler {
@private
    __weak id<MTLDevice> _device;
    NSString *_label;
    id<MTL4PipelineDataSetSerializer> _serializer;
}

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             descriptor:(MTL4CompilerDescriptor *)descriptor
                                  error:(NSError * _Nullable * _Nullable)error {
    if (!device) {
        if (error) *error = nmv2_m4_compiler_error(1, @"MTL4Compiler device is nil");
        return nil;
    }
    self = [super init];
    if (!self) return nil;
    _device = device;
    _label = descriptor.label ? [descriptor.label copy] : nil;
    _serializer = descriptor.pipelineDataSetSerializer;
    return self;
}

- (id<MTLDevice>)device {
    return _device;
}

- (NSString *)label {
    return _label;
}

- (id<MTL4PipelineDataSetSerializer>)pipelineDataSetSerializer {
    return _serializer;
}

// --- Synchronous Compilation ---

- (nullable id<MTLLibrary>)newLibraryWithDescriptor:(MTL4LibraryDescriptor *)descriptor
                                              error:(NSError **)error {
    id<MTLDevice> dev = _device;
    if (!dev || !descriptor) {
        if (error) *error = nmv2_m4_compiler_error(1, @"MTL4LibraryDescriptor is nil");
        return nil;
    }
    if (descriptor.source.length == 0u) {
        if (error) *error = nmv2_m4_compiler_error(1, @"MTL4LibraryDescriptor source is empty");
        return nil;
    }
    id<MTLLibrary> lib = [dev newLibraryWithSource:descriptor.source
                                           options:descriptor.options
                                             error:error];
    if (lib && descriptor.name.length > 0u) {
        lib.label = descriptor.name;
    }
    return lib;
}

- (nullable id<MTLDynamicLibrary>)newDynamicLibrary:(id<MTLLibrary>)library
                                              error:(NSError **)error {
    id<MTLDevice> dev = _device;
    if (!dev) {
        if (error) *error = nmv2_m4_compiler_error(3, @"MTL4Compiler device unavailable");
        return nil;
    }
    return [dev newDynamicLibrary:library error:error];
}

- (nullable id<MTLDynamicLibrary>)newDynamicLibraryWithURL:(NSURL *)url
                                                     error:(NSError **)error {
    id<MTLDevice> dev = _device;
    if (!dev) {
        if (error) *error = nmv2_m4_compiler_error(3, @"MTL4Compiler device unavailable");
        return nil;
    }
    return [dev newDynamicLibraryWithURL:url error:error];
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                                          compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                                                        error:(NSError **)error {
    return [self newComputePipelineStateWithDescriptor:descriptor
                              dynamicLinkingDescriptor:nil
                                   compilerTaskOptions:compilerTaskOptions
                                                 error:error];
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                                     dynamicLinkingDescriptor:(nullable MTL4PipelineStageDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                                          compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                                                        error:(NSError **)error {
    id<MTLDevice> dev = _device;
    if (!dev) {
        if (error) *error = nmv2_m4_compiler_error(3, @"MTL4Compiler device unavailable");
        return nil;
    }
    MTLComputePipelineDescriptor *d = nmv2_m4_translate_compute_desc(
        dev, descriptor, dynamicLinkingDescriptor, compilerTaskOptions, nil, error);
    if (!d) return nil;
    const MTLPipelineOption opts = nmv2_m4_pipeline_options(descriptor.options, NO);
    MTLComputePipelineReflection *refl = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:d
                                                                         options:opts
                                                                      reflection:&refl
                                                                           error:error];
    if (pso && [(id)_serializer isKindOfClass:[NMV2Metal4PipelineDataSetSerializer class]]) {
        [(NMV2Metal4PipelineDataSetSerializer *)_serializer nmv2RecordComputeDescriptor:d
                                                                                  label:descriptor.label];
    }
    return pso;
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                        compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                                                      error:(NSError **)error {
    return [self newRenderPipelineStateWithDescriptor:descriptor
                             dynamicLinkingDescriptor:nil
                                  compilerTaskOptions:compilerTaskOptions
                                                error:error];
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                   dynamicLinkingDescriptor:(nullable MTL4RenderPipelineDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                                        compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                                                      error:(NSError **)error {
    id<MTLDevice> dev = _device;
    if (!dev || !descriptor) {
        if (error) *error = nmv2_m4_compiler_error(1, @"MTL4PipelineDescriptor is nil");
        return nil;
    }
    const MTLPipelineOption opts = nmv2_m4_pipeline_options(descriptor.options, NO);

    if ([descriptor isKindOfClass:[MTL4RenderPipelineDescriptor class]]) {
        MTL4RenderPipelineDescriptor *r4 = (MTL4RenderPipelineDescriptor *)descriptor;
        MTLRenderPipelineDescriptor *d = nmv2_m4_translate_render_desc(
            dev, r4, dynamicLinkingDescriptor, compilerTaskOptions, nil, error);
        if (!d) return nil;
        MTLRenderPipelineReflection *refl = nil;
        id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:d
                                                                           options:opts
                                                                        reflection:&refl
                                                                             error:error];
        if (pso) {
            objc_setAssociatedObject(pso, &kNMV2M4BaseRenderDescAssocKey, [r4 copy],
                                     OBJC_ASSOCIATION_RETAIN_NONATOMIC);
            if ([(id)_serializer isKindOfClass:[NMV2Metal4PipelineDataSetSerializer class]]) {
                [(NMV2Metal4PipelineDataSetSerializer *)_serializer nmv2RecordRenderDescriptor:d
                                                                                         label:r4.label];
            }
        }
        return pso;
    }

    if ([descriptor isKindOfClass:[MTL4MeshRenderPipelineDescriptor class]]) {
        MTL4MeshRenderPipelineDescriptor *m4 = (MTL4MeshRenderPipelineDescriptor *)descriptor;
        MTLMeshRenderPipelineDescriptor *d = nmv2_m4_translate_mesh_desc(
            dev, m4, dynamicLinkingDescriptor, compilerTaskOptions, nil, error);
        if (!d) return nil;
        MTLRenderPipelineReflection *refl = nil;
        id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithMeshDescriptor:d
                                                                               options:opts
                                                                            reflection:&refl
                                                                                 error:error];
        if (pso) {
            objc_setAssociatedObject(pso, &kNMV2M4BaseRenderDescAssocKey, [m4 copy],
                                     OBJC_ASSOCIATION_RETAIN_NONATOMIC);
            if ([(id)_serializer isKindOfClass:[NMV2Metal4PipelineDataSetSerializer class]]) {
                [(NMV2Metal4PipelineDataSetSerializer *)_serializer nmv2RecordMeshDescriptor:d
                                                                                       label:m4.label];
            }
        }
        return pso;
    }

    if ([descriptor isKindOfClass:[MTL4TileRenderPipelineDescriptor class]]) {
        if (error) {
            *error = nmv2_m4_compiler_error(
                4, @"MTL4TileRenderPipelineDescriptor is not supported on Adreno GPUs");
        }
        return nil;
    }

    if (error) {
        *error = nmv2_m4_compiler_error(1, [NSString stringWithFormat:
            @"unsupported MTL4PipelineDescriptor subclass: %@", NSStringFromClass([descriptor class])]);
    }
    return nil;
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateBySpecializationWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                                                   pipeline:(id<MTLRenderPipelineState>)pipeline
                                                                                      error:(NSError **)error {
    if (!descriptor || !pipeline) {
        if (error) *error = nmv2_m4_compiler_error(1, @"specialization requires descriptor and base pipeline");
        return nil;
    }
    id baseDescObj = objc_getAssociatedObject(pipeline, &kNMV2M4BaseRenderDescAssocKey);
    if ([descriptor isKindOfClass:[MTL4RenderPipelineDescriptor class]] &&
        [baseDescObj isKindOfClass:[MTL4RenderPipelineDescriptor class]]) {
        MTL4RenderPipelineDescriptor *merged = [(MTL4RenderPipelineDescriptor *)baseDescObj copy];
        MTL4RenderPipelineDescriptor *spec = (MTL4RenderPipelineDescriptor *)descriptor;
        if (spec.label.length > 0u) merged.label = spec.label;
        if (spec.options) merged.options = spec.options;
        if (spec.vertexFunctionDescriptor) merged.vertexFunctionDescriptor = spec.vertexFunctionDescriptor;
        if (spec.fragmentFunctionDescriptor) merged.fragmentFunctionDescriptor = spec.fragmentFunctionDescriptor;
        if (spec.vertexDescriptor) merged.vertexDescriptor = spec.vertexDescriptor;
        if (spec.rasterSampleCount > 0u) merged.rasterSampleCount = spec.rasterSampleCount;
        merged.alphaToCoverageState = spec.alphaToCoverageState;
        merged.alphaToOneState = spec.alphaToOneState;
        merged.rasterizationEnabled = spec.isRasterizationEnabled;
        if (spec.maxVertexAmplificationCount > 0u) {
            merged.maxVertexAmplificationCount = spec.maxVertexAmplificationCount;
        }
        for (NSUInteger i = 0; i < 8u; ++i) {
            MTL4RenderPipelineColorAttachmentDescriptor *sa = spec.colorAttachments[i];
            if (!sa) continue;
            MTL4RenderPipelineColorAttachmentDescriptor *da = merged.colorAttachments[i];
            if (sa.pixelFormat != MTLPixelFormatInvalid) da.pixelFormat = sa.pixelFormat;
            if (sa.blendingState != MTL4BlendStateUnspecialized) {
                da.blendingState = sa.blendingState;
                da.sourceRGBBlendFactor = sa.sourceRGBBlendFactor;
                da.destinationRGBBlendFactor = sa.destinationRGBBlendFactor;
                da.rgbBlendOperation = sa.rgbBlendOperation;
                da.sourceAlphaBlendFactor = sa.sourceAlphaBlendFactor;
                da.destinationAlphaBlendFactor = sa.destinationAlphaBlendFactor;
                da.alphaBlendOperation = sa.alphaBlendOperation;
            }
            da.writeMask = sa.writeMask;
        }
        return [self newRenderPipelineStateWithDescriptor:merged compilerTaskOptions:nil error:error];
    }
    return [self newRenderPipelineStateWithDescriptor:descriptor compilerTaskOptions:nil error:error];
}

- (nullable id<MTL4BinaryFunction>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor *)descriptor
                                               compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                                             error:(NSError **)error {
    (void)compilerTaskOptions;
    id<MTLDevice> dev = _device;
    if (!dev || !descriptor || !descriptor.functionDescriptor) {
        if (error) *error = nmv2_m4_compiler_error(1, @"invalid MTL4BinaryFunctionDescriptor");
        return nil;
    }
    id<MTLFunction> fn = nmv2_m4_resolve_function(dev, descriptor.functionDescriptor, error);
    if (!fn) return nil;
    return [[NMV2Metal4BinaryFunction alloc] initWithFunction:fn
                                                         name:descriptor.name
                                                      options:descriptor.options];
}

- (nullable id<MTL4MachineLearningPipelineState>)newMachineLearningPipelineStateWithDescriptor:(MTL4MachineLearningPipelineDescriptor *)descriptor
                                                                                         error:(NSError **)error {
    (void)descriptor;
    // Honest fail-closed: CoreML .mlpackage / MIL graphs require Apple's private MLIR/CoreML runtime
    // and have no open-source A830 IR3 compiler backend. Tensor compute runs via MTLTensor +
    // MSL 4.0 metal::tensor / mpp::tensor_ops::matmul2d on MTL4ComputeCommandEncoder.
    if (error) {
        *error = nmv2_m4_compiler_error(
            5, @"MTL4MachineLearningPipelineState (CoreML MIL graphs) is not supported on NativeAdrenoMetal; "
               @"use MTLTensor + MSL 4.0 tensor compute kernels on MTL4ComputeCommandEncoder");
    }
    return nil;
}

// --- Asynchronous Compilation (MTL4CompilerTask) ---

- (id<MTL4CompilerTask>)newLibraryWithDescriptor:(MTL4LibraryDescriptor *)descriptor
                               completionHandler:(MTLNewLibraryCompletionHandler)completionHandler {
    NMV2Metal4CompilerTask *task = [[NMV2Metal4CompilerTask alloc] initWithCompiler:self];
    MTL4LibraryDescriptor *descCopy = [descriptor copy];
    dispatch_async(nmv2_m4_compile_queue(), ^{
        [task nmv2MarkCompiling];
        NSError *err = nil;
        id<MTLLibrary> lib = [self newLibraryWithDescriptor:descCopy error:&err];
        [task nmv2MarkFinished];
        if (completionHandler) completionHandler(lib, err);
    });
    return task;
}

- (id<MTL4CompilerTask>)newDynamicLibrary:(id<MTLLibrary>)library
                        completionHandler:(MTLNewDynamicLibraryCompletionHandler)completionHandler {
    NMV2Metal4CompilerTask *task = [[NMV2Metal4CompilerTask alloc] initWithCompiler:self];
    dispatch_async(nmv2_m4_compile_queue(), ^{
        [task nmv2MarkCompiling];
        NSError *err = nil;
        id<MTLDynamicLibrary> dl = [self newDynamicLibrary:library error:&err];
        [task nmv2MarkFinished];
        if (completionHandler) completionHandler(dl, err);
    });
    return task;
}

- (id<MTL4CompilerTask>)newDynamicLibraryWithURL:(NSURL *)url
                               completionHandler:(MTLNewDynamicLibraryCompletionHandler)completionHandler {
    NMV2Metal4CompilerTask *task = [[NMV2Metal4CompilerTask alloc] initWithCompiler:self];
    NSURL *urlCopy = [url copy];
    dispatch_async(nmv2_m4_compile_queue(), ^{
        [task nmv2MarkCompiling];
        NSError *err = nil;
        id<MTLDynamicLibrary> dl = [self newDynamicLibraryWithURL:urlCopy error:&err];
        [task nmv2MarkFinished];
        if (completionHandler) completionHandler(dl, err);
    });
    return task;
}

- (id<MTL4CompilerTask>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                          compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    return [self newComputePipelineStateWithDescriptor:descriptor
                              dynamicLinkingDescriptor:nil
                                   compilerTaskOptions:compilerTaskOptions
                                     completionHandler:completionHandler];
}

- (id<MTL4CompilerTask>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                     dynamicLinkingDescriptor:(nullable MTL4PipelineStageDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                          compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    NMV2Metal4CompilerTask *task = [[NMV2Metal4CompilerTask alloc] initWithCompiler:self];
    MTL4ComputePipelineDescriptor *descCopy = [descriptor copy];
    MTL4PipelineStageDynamicLinkingDescriptor *dynCopy = [dynamicLinkingDescriptor copy];
    MTL4CompilerTaskOptions *optsCopy = [compilerTaskOptions copy];
    dispatch_async(nmv2_m4_compile_queue(), ^{
        [task nmv2MarkCompiling];
        NSError *err = nil;
        id<MTLComputePipelineState> pso = [self newComputePipelineStateWithDescriptor:descCopy
                                                             dynamicLinkingDescriptor:dynCopy
                                                                  compilerTaskOptions:optsCopy
                                                                                error:&err];
        [task nmv2MarkFinished];
        if (completionHandler) completionHandler(pso, err);
    });
    return task;
}

- (id<MTL4CompilerTask>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                         compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    return [self newRenderPipelineStateWithDescriptor:descriptor
                             dynamicLinkingDescriptor:nil
                                  compilerTaskOptions:compilerTaskOptions
                                    completionHandler:completionHandler];
}

- (id<MTL4CompilerTask>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                    dynamicLinkingDescriptor:(nullable MTL4RenderPipelineDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                         compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    NMV2Metal4CompilerTask *task = [[NMV2Metal4CompilerTask alloc] initWithCompiler:self];
    MTL4PipelineDescriptor *descCopy = [descriptor copy];
    MTL4RenderPipelineDynamicLinkingDescriptor *dynCopy = [dynamicLinkingDescriptor copy];
    MTL4CompilerTaskOptions *optsCopy = [compilerTaskOptions copy];
    dispatch_async(nmv2_m4_compile_queue(), ^{
        [task nmv2MarkCompiling];
        NSError *err = nil;
        id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descCopy
                                                           dynamicLinkingDescriptor:dynCopy
                                                                compilerTaskOptions:optsCopy
                                                                              error:&err];
        [task nmv2MarkFinished];
        if (completionHandler) completionHandler(pso, err);
    });
    return task;
}

- (id<MTL4CompilerTask>)newRenderPipelineStateBySpecializationWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                                    pipeline:(id<MTLRenderPipelineState>)pipeline
                                                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    NMV2Metal4CompilerTask *task = [[NMV2Metal4CompilerTask alloc] initWithCompiler:self];
    MTL4PipelineDescriptor *descCopy = [descriptor copy];
    dispatch_async(nmv2_m4_compile_queue(), ^{
        [task nmv2MarkCompiling];
        NSError *err = nil;
        id<MTLRenderPipelineState> pso = [self newRenderPipelineStateBySpecializationWithDescriptor:descCopy
                                                                                           pipeline:pipeline
                                                                                              error:&err];
        [task nmv2MarkFinished];
        if (completionHandler) completionHandler(pso, err);
    });
    return task;
}

- (id<MTL4CompilerTask>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor *)descriptor
                                    compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                      completionHandler:(MTL4NewBinaryFunctionCompletionHandler)completionHandler {
    NMV2Metal4CompilerTask *task = [[NMV2Metal4CompilerTask alloc] initWithCompiler:self];
    MTL4BinaryFunctionDescriptor *descCopy = [descriptor copy];
    MTL4CompilerTaskOptions *optsCopy = [compilerTaskOptions copy];
    dispatch_async(nmv2_m4_compile_queue(), ^{
        [task nmv2MarkCompiling];
        NSError *err = nil;
        id<MTL4BinaryFunction> bf = [self newBinaryFunctionWithDescriptor:descCopy
                                                      compilerTaskOptions:optsCopy
                                                                    error:&err];
        [task nmv2MarkFinished];
        if (completionHandler) completionHandler(bf, err);
    });
    return task;
}

- (id<MTL4CompilerTask>)newMachineLearningPipelineStateWithDescriptor:(MTL4MachineLearningPipelineDescriptor *)descriptor
                                                    completionHandler:(MTL4NewMachineLearningPipelineStateCompletionHandler)completionHandler {
    NMV2Metal4CompilerTask *task = [[NMV2Metal4CompilerTask alloc] initWithCompiler:self];
    MTL4MachineLearningPipelineDescriptor *descCopy = [descriptor copy];
    dispatch_async(nmv2_m4_compile_queue(), ^{
        [task nmv2MarkCompiling];
        NSError *err = nil;
        id<MTL4MachineLearningPipelineState> pso =
            [self newMachineLearningPipelineStateWithDescriptor:descCopy error:&err];
        [task nmv2MarkFinished];
        if (completionHandler) completionHandler(pso, err);
    });
    return task;
}

@end

// ============================================================================
// Device Factory Entrypoints
// ============================================================================

id<MTL4Compiler> _Nullable nmv2_m4_new_compiler(
    id<MTLDevice> device,
    MTL4CompilerDescriptor * _Nullable descriptor,
    NSError * _Nullable * _Nullable error) {
    return [[NMV2Metal4Compiler alloc] initWithDevice:device descriptor:descriptor error:error];
}

id<MTL4Archive> _Nullable nmv2_m4_new_archive_with_url(
    id<MTLDevice> device,
    NSURL * _Nullable url,
    NSError * _Nullable * _Nullable error) {
    return [[NMV2Metal4Archive alloc] initWithDevice:device url:url error:error];
}

id<MTL4PipelineDataSetSerializer> _Nullable nmv2_m4_new_pipeline_dataset_serializer(
    id<MTLDevice> device,
    MTL4PipelineDataSetSerializerDescriptor * _Nullable descriptor) {
    if (!device) return nil;
    return [[NMV2Metal4PipelineDataSetSerializer alloc] initWithDevice:device descriptor:descriptor];
}

#pragma clang diagnostic pop
