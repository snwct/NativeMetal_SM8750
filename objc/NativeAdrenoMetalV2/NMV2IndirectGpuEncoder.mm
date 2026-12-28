// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "NMV2IndirectGpuEncoder.h"
#import "NMV2IndirectCommandBuffer.h"

#include <atomic>
#include <cstdio>
#include <mutex>

namespace {

static void nmv2_icb_enc_log_reject_once(const char *kind) {
    static std::atomic<bool> sLoggedRender{false};
    static std::atomic<bool> sLoggedCompute{false};
    std::atomic<bool> &flag = (kind[0] == 'r') ? sLoggedRender : sLoggedCompute;
    if (!flag.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
            "nmv2: newIndirect%sCommandEncoderWithBuffer: rejected invalid/mismatched buffer "
            "(requires matching MTLIndirectCommandBuffer)\n",
            (kind[0] == 'r') ? "Render" : "Compute");
    }
}

} // namespace

@implementation NMV2IndirectRenderGpuEncoder {
    __weak id<MTLDevice> _device;
    NMV2IndirectCommandBuffer *_icb;
    NSString *_label;
    BOOL _ended;
    std::mutex _lock;
}

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device buffer:(nullable id)buffer {
    if (!device || ![buffer isKindOfClass:[NMV2IndirectCommandBuffer class]]) {
        if (buffer != nil) nmv2_icb_enc_log_reject_once("render");
        return nil;
    }
    NMV2IndirectCommandBuffer *icb = (NMV2IndirectCommandBuffer *)buffer;
    if (icb.isCompute) {
        nmv2_icb_enc_log_reject_once("render");
        return nil;
    }
    self = [super init];
    if (self) {
        _device = device;
        _icb = icb;
        _ended = NO;
    }
    return self;
}

- (nullable id<MTLDevice>)device { return _device; }
- (nullable NSString *)label {
    std::lock_guard<std::mutex> guard(_lock);
    return _label;
}
- (void)setLabel:(nullable NSString *)label {
    std::lock_guard<std::mutex> guard(_lock);
    _label = label ? [label copy] : nil;
}
- (nullable id<MTLIndirectCommandBuffer>)indirectCommandBuffer { return _icb; }
- (NSUInteger)commandCount { return _icb ? _icb.size : 0u; }

- (nullable id<MTLIndirectRenderCommand>)objectAtIndexedSubscript:(NSUInteger)index {
    std::lock_guard<std::mutex> guard(_lock);
    if (_ended || !_icb) return nil;
    return [_icb indirectRenderCommandAtIndex:index];
}

- (nullable id<MTLIndirectRenderCommand>)objectAtIndexSubscript:(NSUInteger)index {
    return [self objectAtIndexedSubscript:index];
}

- (void)endEncoding {
    std::lock_guard<std::mutex> guard(_lock);
    _ended = YES;
}

@end

@implementation NMV2IndirectComputeGpuEncoder {
    __weak id<MTLDevice> _device;
    NMV2IndirectCommandBuffer *_icb;
    NSString *_label;
    BOOL _ended;
    std::mutex _lock;
}

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device buffer:(nullable id)buffer {
    if (!device || ![buffer isKindOfClass:[NMV2IndirectCommandBuffer class]]) {
        if (buffer != nil) nmv2_icb_enc_log_reject_once("compute");
        return nil;
    }
    NMV2IndirectCommandBuffer *icb = (NMV2IndirectCommandBuffer *)buffer;
    if (!icb.isCompute) {
        nmv2_icb_enc_log_reject_once("compute");
        return nil;
    }
    self = [super init];
    if (self) {
        _device = device;
        _icb = icb;
        _ended = NO;
    }
    return self;
}

- (nullable id<MTLDevice>)device { return _device; }
- (nullable NSString *)label {
    std::lock_guard<std::mutex> guard(_lock);
    return _label;
}
- (void)setLabel:(nullable NSString *)label {
    std::lock_guard<std::mutex> guard(_lock);
    _label = label ? [label copy] : nil;
}
- (nullable id<MTLIndirectCommandBuffer>)indirectCommandBuffer { return _icb; }
- (NSUInteger)commandCount { return _icb ? _icb.size : 0u; }

- (nullable id<MTLIndirectComputeCommand>)objectAtIndexedSubscript:(NSUInteger)index {
    std::lock_guard<std::mutex> guard(_lock);
    if (_ended || !_icb) return nil;
    return [_icb indirectComputeCommandAtIndex:index];
}

- (nullable id<MTLIndirectComputeCommand>)objectAtIndexSubscript:(NSUInteger)index {
    return [self objectAtIndexedSubscript:index];
}

- (void)endEncoding {
    std::lock_guard<std::mutex> guard(_lock);
    _ended = YES;
}

@end

id nmv2_new_indirect_render_gpu_encoder(id<MTLDevice> device, id buffer) {
    if (!device || !buffer) return nil;
    return [[NMV2IndirectRenderGpuEncoder alloc] initWithDevice:device buffer:buffer];
}

id nmv2_new_indirect_compute_gpu_encoder(id<MTLDevice> device, id buffer) {
    if (!device || !buffer) return nil;
    return [[NMV2IndirectComputeGpuEncoder alloc] initWithDevice:device buffer:buffer];
}
