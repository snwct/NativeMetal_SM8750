// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "NMV2IOCommandQueue.h"

#include <compression.h>
#include <errno.h>
#include <fcntl.h>
#include <os/lock.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <vector>

#if __has_include("air_to_nir/le_codec.hpp")
#include "air_to_nir/le_codec.hpp"
#else
#include "../../cpp/air-to-nir/include/air_to_nir/le_codec.hpp"
#endif

namespace {

static constexpr uint64_t kNMV2IOCompressedMagic = 0x00000000badc0feeULL;
static constexpr uint64_t kNMV2IOMaxChunkCount = 16ULL * 1024ULL * 1024ULL;
static constexpr uint64_t kNMV2IOMaxChunkSize = 64ULL * 1024ULL * 1024ULL;

static NSError *nmv2_make_io_error(MTLIOError code, NSString *desc) {
    return [NSError errorWithDomain:MTLIOErrorDomain
                               code:(NSInteger)code
                           userInfo:@{NSLocalizedDescriptionKey: desc ?: @"MTL IO error"}];
}

static bool nmv2_pread_exact(int fd, void *dst, size_t len, uint64_t offset) {
    uint8_t *out = static_cast<uint8_t *>(dst);
    size_t done = 0;
    while (done < len) {
        const ssize_t n = pread(fd, out + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

static bool nmv2_map_compression_algo(MTLIOCompressionMethod method, compression_algorithm &outAlgo) {
    switch (method) {
        case MTLIOCompressionMethodZlib:
            outAlgo = COMPRESSION_ZLIB;
            return true;
        case MTLIOCompressionMethodLZFSE:
            outAlgo = COMPRESSION_LZFSE;
            return true;
        case MTLIOCompressionMethodLZ4:
            outAlgo = COMPRESSION_LZ4_RAW;
            return true;
        case MTLIOCompressionMethodLZMA:
            outAlgo = COMPRESSION_LZMA;
            return true;
        case MTLIOCompressionMethodLZBitmap:
            outAlgo = COMPRESSION_LZBITMAP;
            return true;
        default:
            return false;
    }
}

static NSUInteger nmv2_io_block_height(MTLPixelFormat fmt) {
    switch (fmt) {
        case MTLPixelFormatBC1_RGBA:
        case MTLPixelFormatBC1_RGBA_sRGB:
        case MTLPixelFormatBC2_RGBA:
        case MTLPixelFormatBC2_RGBA_sRGB:
        case MTLPixelFormatBC3_RGBA:
        case MTLPixelFormatBC3_RGBA_sRGB:
        case MTLPixelFormatBC4_RUnorm:
        case MTLPixelFormatBC4_RSnorm:
        case MTLPixelFormatBC5_RGUnorm:
        case MTLPixelFormatBC5_RGSnorm:
        case MTLPixelFormatBC6H_RGBFloat:
        case MTLPixelFormatBC6H_RGBUfloat:
        case MTLPixelFormatBC7_RGBAUnorm:
        case MTLPixelFormatBC7_RGBAUnorm_sRGB:
        case MTLPixelFormatEAC_R11Unorm:
        case MTLPixelFormatEAC_R11Snorm:
        case MTLPixelFormatEAC_RG11Unorm:
        case MTLPixelFormatEAC_RG11Snorm:
        case MTLPixelFormatEAC_RGBA8:
        case MTLPixelFormatEAC_RGBA8_sRGB:
        case MTLPixelFormatETC2_RGB8:
        case MTLPixelFormatETC2_RGB8_sRGB:
        case MTLPixelFormatETC2_RGB8A1:
        case MTLPixelFormatETC2_RGB8A1_sRGB:
        case MTLPixelFormatASTC_4x4_sRGB:
        case MTLPixelFormatASTC_4x4_LDR:
        case MTLPixelFormatASTC_4x4_HDR:
        case MTLPixelFormatASTC_5x4_sRGB:
        case MTLPixelFormatASTC_5x4_LDR:
        case MTLPixelFormatASTC_5x4_HDR:
            return 4u;
        case MTLPixelFormatASTC_5x5_sRGB:
        case MTLPixelFormatASTC_5x5_LDR:
        case MTLPixelFormatASTC_5x5_HDR:
        case MTLPixelFormatASTC_6x5_sRGB:
        case MTLPixelFormatASTC_6x5_LDR:
        case MTLPixelFormatASTC_6x5_HDR:
        case MTLPixelFormatASTC_8x5_sRGB:
        case MTLPixelFormatASTC_8x5_LDR:
        case MTLPixelFormatASTC_8x5_HDR:
        case MTLPixelFormatASTC_10x5_sRGB:
        case MTLPixelFormatASTC_10x5_LDR:
        case MTLPixelFormatASTC_10x5_HDR:
            return 5u;
        case MTLPixelFormatASTC_6x6_sRGB:
        case MTLPixelFormatASTC_6x6_LDR:
        case MTLPixelFormatASTC_6x6_HDR:
        case MTLPixelFormatASTC_8x6_sRGB:
        case MTLPixelFormatASTC_8x6_LDR:
        case MTLPixelFormatASTC_8x6_HDR:
        case MTLPixelFormatASTC_10x6_sRGB:
        case MTLPixelFormatASTC_10x6_LDR:
        case MTLPixelFormatASTC_10x6_HDR:
            return 6u;
        case MTLPixelFormatASTC_8x8_sRGB:
        case MTLPixelFormatASTC_8x8_LDR:
        case MTLPixelFormatASTC_8x8_HDR:
        case MTLPixelFormatASTC_10x8_sRGB:
        case MTLPixelFormatASTC_10x8_LDR:
        case MTLPixelFormatASTC_10x8_HDR:
            return 8u;
        case MTLPixelFormatASTC_10x10_sRGB:
        case MTLPixelFormatASTC_10x10_LDR:
        case MTLPixelFormatASTC_10x10_HDR:
        case MTLPixelFormatASTC_12x10_sRGB:
        case MTLPixelFormatASTC_12x10_LDR:
        case MTLPixelFormatASTC_12x10_HDR:
            return 10u;
        case MTLPixelFormatASTC_12x12_sRGB:
        case MTLPixelFormatASTC_12x12_LDR:
        case MTLPixelFormatASTC_12x12_HDR:
            return 12u;
        default:
            return 1u;
    }
}

struct NMV2IOChunkEntry {
    uint64_t compressed;
    uint64_t fileOffset;
    uint64_t storedSize;
};

enum class NMV2IOOpKind : uint8_t {
    LoadBytes = 0,
    LoadBuffer = 1,
    LoadTexture = 2,
    Barrier = 3,
    WaitEvent = 4,
    SignalEvent = 5,
    CopyStatus = 6,
};

} // namespace

@interface NMV2IOFileHandle : NSObject <MTLIOFileHandle> {
@public
    int _fd;
    uint64_t _fileSize;
    BOOL _isCompressed;
    MTLIOCompressionMethod _compressionMethod;
    compression_algorithm _compressionAlgo;
    uint64_t _chunkSize;
    std::vector<NMV2IOChunkEntry> _chunks;
}
@property(nullable, copy, atomic) NSString *label;
- (BOOL)_readInto:(void *)dst size:(size_t)size fromOffset:(uint64_t)offset error:(NSError **)error;
@end

@implementation NMV2IOFileHandle
- (instancetype)init {
    self = [super init];
    if (self) {
        _fd = -1;
    }
    return self;
}

- (void)dealloc {
    if (_fd >= 0) {
        close(_fd);
        _fd = -1;
    }
}

- (BOOL)_readInto:(void *)dst size:(size_t)size fromOffset:(uint64_t)offset error:(NSError **)error {
    if (size == 0u) return YES;
    if (!dst || _fd < 0) {
        if (error) *error = nmv2_make_io_error(MTLIOErrorInternal, @"invalid IO destination or closed handle");
        return NO;
    }
    if (!_isCompressed) {
        if (offset > _fileSize || size > _fileSize - offset) {
            if (error) *error = nmv2_make_io_error(MTLIOErrorInternal, @"IO read exceeds file size");
            return NO;
        }
        if (!nmv2_pread_exact(_fd, dst, size, offset)) {
            if (error) *error = nmv2_make_io_error(MTLIOErrorInternal, @"pread failed on IO file handle");
            return NO;
        }
        return YES;
    }

    if (_chunkSize == 0ULL || _chunks.empty()) {
        if (error) *error = nmv2_make_io_error(MTLIOErrorInternal, @"compressed IO handle has empty chunk table");
        return NO;
    }
    if (offset > UINT64_MAX - size) {
        if (error) *error = nmv2_make_io_error(MTLIOErrorInternal, @"compressed IO read offset overflow");
        return NO;
    }
    const uint64_t endOffset = offset + size;
    const uint64_t firstChunk = offset / _chunkSize;
    const uint64_t lastChunk = (endOffset - 1ULL) / _chunkSize;
    if (lastChunk >= _chunks.size()) {
        if (error) *error = nmv2_make_io_error(MTLIOErrorInternal, @"compressed IO read exceeds uncompressed chunk count");
        return NO;
    }

    uint8_t *outBytes = static_cast<uint8_t *>(dst);
    size_t outPos = 0u;
    std::vector<uint8_t> rawBuf;
    std::vector<uint8_t> decBuf;

    for (uint64_t ci = firstChunk; ci <= lastChunk; ++ci) {
        const NMV2IOChunkEntry &ce = _chunks[static_cast<size_t>(ci)];
        if (ce.storedSize == 0ULL || ce.fileOffset > _fileSize || ce.storedSize > _fileSize - ce.fileOffset) {
            if (error) *error = nmv2_make_io_error(MTLIOErrorInternal, @"corrupt compressed chunk bounds");
            return NO;
        }
        rawBuf.resize(static_cast<size_t>(ce.storedSize));
        if (!nmv2_pread_exact(_fd, rawBuf.data(), rawBuf.size(), ce.fileOffset)) {
            if (error) *error = nmv2_make_io_error(MTLIOErrorInternal, @"pread failed reading compressed chunk");
            return NO;
        }

        const uint8_t *chunkPlain = nullptr;
        size_t chunkPlainLen = 0u;
        if (ce.compressed == 0ULL) {
            chunkPlain = rawBuf.data();
            chunkPlainLen = rawBuf.size();
        } else {
            decBuf.resize(static_cast<size_t>(_chunkSize) + 64u);
            size_t decoded = compression_decode_buffer(
                decBuf.data(), decBuf.size(),
                rawBuf.data(), rawBuf.size(),
                nullptr, _compressionAlgo);
            if (decoded == 0u && _compressionMethod == MTLIOCompressionMethodLZ4) {
                decoded = compression_decode_buffer(
                    decBuf.data(), decBuf.size(),
                    rawBuf.data(), rawBuf.size(),
                    nullptr, COMPRESSION_LZ4);
            }
            if (decoded == 0u || decoded > _chunkSize) {
                if (error) *error = nmv2_make_io_error(MTLIOErrorInternal, @"failed to decompress MTLIO chunk");
                return NO;
            }
            chunkPlain = decBuf.data();
            chunkPlainLen = decoded;
        }

        const uint64_t chunkStart = ci * _chunkSize;
        const uint64_t sliceStart = (offset > chunkStart) ? (offset - chunkStart) : 0ULL;
        const uint64_t sliceEndWanted = std::min<uint64_t>(endOffset - chunkStart, _chunkSize);
        if (sliceStart > chunkPlainLen || sliceEndWanted > chunkPlainLen) {
            if (error) *error = nmv2_make_io_error(MTLIOErrorInternal, @"IO read exceeds final decompressed chunk length");
            return NO;
        }
        const size_t copyLen = static_cast<size_t>(sliceEndWanted - sliceStart);
        std::memcpy(outBytes + outPos, chunkPlain + sliceStart, copyLen);
        outPos += copyLen;
    }
    return YES;
}
@end

@interface NMV2IOEncodedOp : NSObject {
@public
    NMV2IOOpKind _kind;
    void *_rawPtr;
    id<MTLBuffer> _buffer;
    id<MTLTexture> _texture;
    NMV2IOFileHandle *_handle;
    id<MTLSharedEvent> _event;
    uint64_t _eventValue;
    NSUInteger _dstOffset;
    NSUInteger _size;
    NSUInteger _srcOffset;
    NSUInteger _slice;
    NSUInteger _level;
    MTLSize _texSize;
    NSUInteger _srcBytesPerRow;
    NSUInteger _srcBytesPerImage;
    MTLOrigin _dstOrigin;
}
@end

@implementation NMV2IOEncodedOp
@end

@class NMV2IOCommandBuffer;

namespace {

struct NMV2IOWorkItem {
    void *cbBridged = nullptr; // retained NMV2IOCommandBuffer*, or nullptr for barrier
    bool isBarrier = false;
};

struct NMV2IOWorkerPool {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<NMV2IOWorkItem> queue;
    std::vector<pthread_t> threads;
    uint32_t active = 0u;
    bool barrierActive = false;
    bool stopping = false;
    qos_class_t qos = QOS_CLASS_DEFAULT;
};

static void *nmv2_io_worker_main(void *arg);

} // namespace

@interface NMV2IOCommandQueue : NSObject <MTLIOCommandQueue> {
@public
    __weak id<MTLDevice> _device;
    MTLIOCommandQueueType _type;
    MTLIOPriority _priority;
    NSUInteger _maxCommandBufferCount;
    NSUInteger _maxCommandsInFlight;
    id<MTLIOScratchBufferAllocator> _scratchAllocator;
    NMV2IOWorkerPool *_pool;
    dispatch_queue_t _notifyQueue;
    MTLSharedEventListener *_eventListener;
    os_unfair_lock _gpuQueueLock;
    id<MTLCommandQueue> _internalGpuQueue;
}
@property(nullable, copy, atomic) NSString *label;
- (id<MTLCommandQueue>)_gpuQueue;
- (void)_submitCommandBuffer:(NMV2IOCommandBuffer *)cb;
@end

@interface NMV2IOCommandBuffer : NSObject <MTLIOCommandBuffer> {
@public
    NMV2IOCommandQueue *_queue;
    os_unfair_lock _lock;
    NSMutableArray<NMV2IOEncodedOp *> *_ops;
    NSMutableArray<MTLIOCommandBufferHandler> *_handlers;
    dispatch_group_t _doneGroup;
    MTLIOStatus _status;
    NSError *_error;
    BOOL _committed;
    BOOL _completed;
    std::atomic<bool> _cancelRequested;
}
@property(nullable, copy, atomic) NSString *label;
@property(readonly) MTLIOStatus status;
@property(nullable, readonly) NSError *error;
- (void)_executeOnQueue;
@end

@implementation NMV2IOCommandQueue
- (void)dealloc {
    NMV2IOWorkerPool *pool = _pool;
    _pool = nullptr;
    if (pool) {
        {
            std::lock_guard<std::mutex> lk(pool->mu);
            pool->stopping = true;
        }
        pool->cv.notify_all();
        for (pthread_t t : pool->threads) {
            pthread_join(t, nullptr);
        }
        delete pool;
    }
}

- (id<MTLCommandQueue>)_gpuQueue {
    os_unfair_lock_lock(&_gpuQueueLock);
    id<MTLCommandQueue> q = _internalGpuQueue;
    if (!q) {
        id<MTLDevice> dev = _device;
        if (dev) {
            q = [dev newCommandQueue];
            _internalGpuQueue = q;
        }
    }
    os_unfair_lock_unlock(&_gpuQueueLock);
    return q;
}

- (void)enqueueBarrier {
    if (_type == MTLIOCommandQueueTypeConcurrent && _pool) {
        {
            std::lock_guard<std::mutex> lk(_pool->mu);
            _pool->queue.push_back(NMV2IOWorkItem{nullptr, true});
        }
        _pool->cv.notify_all();
    }
}

- (void)_submitCommandBuffer:(NMV2IOCommandBuffer *)cb {
    if (!cb || !_pool) return;
    {
        std::lock_guard<std::mutex> lk(_pool->mu);
        _pool->queue.push_back(NMV2IOWorkItem{(__bridge_retained void *)cb, false});
    }
    _pool->cv.notify_one();
}

- (id<MTLIOCommandBuffer>)_makeCommandBuffer {
    NMV2IOCommandBuffer *cb = [[NMV2IOCommandBuffer alloc] init];
    cb->_queue = self;
    cb->_lock = OS_UNFAIR_LOCK_INIT;
    cb->_ops = [[NSMutableArray alloc] init];
    cb->_handlers = [[NSMutableArray alloc] init];
    cb->_doneGroup = dispatch_group_create();
    dispatch_group_enter(cb->_doneGroup);
    cb->_status = MTLIOStatusPending;
    cb->_cancelRequested.store(false, std::memory_order_relaxed);
    return cb;
}

- (id<MTLIOCommandBuffer>)commandBuffer {
    return [self _makeCommandBuffer];
}

- (id<MTLIOCommandBuffer>)commandBufferWithUnretainedReferences {
    return [self _makeCommandBuffer];
}
@end

@implementation NMV2IOCommandBuffer

- (MTLIOStatus)status {
    os_unfair_lock_lock(&_lock);
    const MTLIOStatus s = _status;
    os_unfair_lock_unlock(&_lock);
    return s;
}

- (NSError *)error {
    os_unfair_lock_lock(&_lock);
    NSError *e = _error;
    os_unfair_lock_unlock(&_lock);
    return e;
}

- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}
- (void)enqueue {}

- (void)addCompletedHandler:(MTLIOCommandBufferHandler)block {
    if (!block) return;
    MTLIOCommandBufferHandler copied = [block copy];
    BOOL alreadyDone = NO;
    os_unfair_lock_lock(&_lock);
    if (_completed) {
        alreadyDone = YES;
    } else {
        [_handlers addObject:copied];
    }
    os_unfair_lock_unlock(&_lock);
    if (alreadyDone) {
        copied(self);
    }
}

- (void)_appendOp:(NMV2IOEncodedOp *)op {
    if (!op) return;
    os_unfair_lock_lock(&_lock);
    if (!_committed) {
        [_ops addObject:op];
    }
    os_unfair_lock_unlock(&_lock);
}

- (void)loadBytes:(void *)pointer
             size:(NSUInteger)size
     sourceHandle:(id<MTLIOFileHandle>)sourceHandle
sourceHandleOffset:(NSUInteger)sourceHandleOffset {
    NMV2IOEncodedOp *op = [[NMV2IOEncodedOp alloc] init];
    op->_kind = NMV2IOOpKind::LoadBytes;
    op->_rawPtr = pointer;
    op->_size = size;
    op->_handle = [sourceHandle isKindOfClass:[NMV2IOFileHandle class]] ? (NMV2IOFileHandle *)sourceHandle : nil;
    op->_srcOffset = sourceHandleOffset;
    [self _appendOp:op];
}

- (void)loadBuffer:(id<MTLBuffer>)buffer
            offset:(NSUInteger)offset
              size:(NSUInteger)size
      sourceHandle:(id<MTLIOFileHandle>)sourceHandle
sourceHandleOffset:(NSUInteger)sourceHandleOffset {
    NMV2IOEncodedOp *op = [[NMV2IOEncodedOp alloc] init];
    op->_kind = NMV2IOOpKind::LoadBuffer;
    op->_buffer = buffer;
    op->_dstOffset = offset;
    op->_size = size;
    op->_handle = [sourceHandle isKindOfClass:[NMV2IOFileHandle class]] ? (NMV2IOFileHandle *)sourceHandle : nil;
    op->_srcOffset = sourceHandleOffset;
    [self _appendOp:op];
}

- (void)loadTexture:(id<MTLTexture>)texture
              slice:(NSUInteger)slice
              level:(NSUInteger)level
               size:(MTLSize)size
  sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
  destinationOrigin:(MTLOrigin)destinationOrigin
       sourceHandle:(id<MTLIOFileHandle>)sourceHandle
 sourceHandleOffset:(NSUInteger)sourceHandleOffset {
    NMV2IOEncodedOp *op = [[NMV2IOEncodedOp alloc] init];
    op->_kind = NMV2IOOpKind::LoadTexture;
    op->_texture = texture;
    op->_slice = slice;
    op->_level = level;
    op->_texSize = size;
    op->_srcBytesPerRow = sourceBytesPerRow;
    op->_srcBytesPerImage = sourceBytesPerImage;
    op->_dstOrigin = destinationOrigin;
    op->_handle = [sourceHandle isKindOfClass:[NMV2IOFileHandle class]] ? (NMV2IOFileHandle *)sourceHandle : nil;
    op->_srcOffset = sourceHandleOffset;
    [self _appendOp:op];
}

- (void)copyStatusToBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset {
    NMV2IOEncodedOp *op = [[NMV2IOEncodedOp alloc] init];
    op->_kind = NMV2IOOpKind::CopyStatus;
    op->_buffer = buffer;
    op->_dstOffset = offset;
    [self _appendOp:op];
}

- (void)addBarrier {
    NMV2IOEncodedOp *op = [[NMV2IOEncodedOp alloc] init];
    op->_kind = NMV2IOOpKind::Barrier;
    [self _appendOp:op];
}

- (void)waitForEvent:(id<MTLSharedEvent>)event value:(uint64_t)value {
    if (!event) return;
    NMV2IOEncodedOp *op = [[NMV2IOEncodedOp alloc] init];
    op->_kind = NMV2IOOpKind::WaitEvent;
    op->_event = event;
    op->_eventValue = value;
    [self _appendOp:op];
}

- (void)signalEvent:(id<MTLSharedEvent>)event value:(uint64_t)value {
    if (!event) return;
    NMV2IOEncodedOp *op = [[NMV2IOEncodedOp alloc] init];
    op->_kind = NMV2IOOpKind::SignalEvent;
    op->_event = event;
    op->_eventValue = value;
    [self _appendOp:op];
}

- (void)tryCancel {
    _cancelRequested.store(true, std::memory_order_release);
}

- (void)commit {
    BOOL shouldSchedule = NO;
    os_unfair_lock_lock(&_lock);
    if (!_committed) {
        _committed = YES;
        shouldSchedule = YES;
    }
    os_unfair_lock_unlock(&_lock);
    if (!shouldSchedule) return;

    NMV2IOCommandQueue *q = _queue;
    if (!q || !q->_pool) {
        [self _executeOnQueue];
        return;
    }
    [q _submitCommandBuffer:self];
}

- (void)waitUntilCompleted {
    dispatch_group_wait(_doneGroup, DISPATCH_TIME_FOREVER);
}

- (void)dealloc {
    BOOL needLeave = NO;
    os_unfair_lock_lock(&_lock);
    if (!_completed) {
        _completed = YES;
        needLeave = YES;
    }
    os_unfair_lock_unlock(&_lock);
    if (needLeave && _doneGroup) {
        dispatch_group_leave(_doneGroup);
    }
}

- (id<MTLBuffer>)_acquireScratchOfSize:(NSUInteger)minBytes
                             outHolder:(id<MTLIOScratchBuffer> __strong *)outHolder
                          outCancelled:(BOOL *)outCancelled {
    *outHolder = nil;
    *outCancelled = NO;
    NMV2IOCommandQueue *q = _queue;
    if (!q) return nil;
    if (q->_scratchAllocator) {
        id<MTLIOScratchBuffer> sb = [q->_scratchAllocator newScratchBufferWithMinimumSize:minBytes];
        if (!sb || !sb.buffer || sb.buffer.length < minBytes || !sb.buffer.contents) {
            *outCancelled = YES;
            return nil;
        }
        *outHolder = sb;
        return sb.buffer;
    }
    id<MTLDevice> dev = q->_device;
    if (!dev) return nil;
    return [dev newBufferWithLength:minBytes options:MTLResourceStorageModeShared];
}

- (void)_executeOnQueue {
    NSArray<NMV2IOEncodedOp *> *ops = nil;
    os_unfair_lock_lock(&_lock);
    ops = [_ops copy];
    [_ops removeAllObjects];
    os_unfair_lock_unlock(&_lock);

    NSMutableArray<NMV2IOEncodedOp *> *statusOps = [[NSMutableArray alloc] init];
    NSMutableArray *pendingScratch = [[NSMutableArray alloc] init];
    id<MTLCommandBuffer> pendingGpuCb = nil;
    id<MTLBlitCommandEncoder> pendingBlit = nil;

    auto flushGpuBlits = [&]() -> BOOL {
        if (pendingBlit) {
            [pendingBlit endEncoding];
            pendingBlit = nil;
        }
        if (pendingGpuCb) {
            [pendingGpuCb commit];
            [pendingGpuCb waitUntilCompleted];
            const BOOL ok = (pendingGpuCb.status == MTLCommandBufferStatusCompleted && !pendingGpuCb.error);
            pendingGpuCb = nil;
            [pendingScratch removeAllObjects];
            return ok;
        }
        [pendingScratch removeAllObjects];
        return YES;
    };

    auto ensureBlitEncoder = [&]() -> id<MTLBlitCommandEncoder> {
        if (!pendingBlit) {
            id<MTLCommandQueue> gq = [_queue _gpuQueue];
            if (!gq) return nil;
            pendingGpuCb = [gq commandBuffer];
            if (!pendingGpuCb) return nil;
            pendingBlit = [pendingGpuCb blitCommandEncoder];
        }
        return pendingBlit;
    };

    MTLIOStatus finalStatus = MTLIOStatusComplete;
    NSError *finalError = nil;

    for (NMV2IOEncodedOp *op in ops) {
        if (op->_kind == NMV2IOOpKind::CopyStatus) {
            [statusOps addObject:op];
            continue;
        }
        if (_cancelRequested.load(std::memory_order_acquire)) {
            finalStatus = MTLIOStatusCancelled;
            break;
        }
        if (finalStatus != MTLIOStatusComplete) {
            continue;
        }

        switch (op->_kind) {
            case NMV2IOOpKind::Barrier: {
                if (!flushGpuBlits()) {
                    finalStatus = MTLIOStatusError;
                    finalError = nmv2_make_io_error(MTLIOErrorInternal, @"GPU blit failed during MTLIO barrier");
                }
                break;
            }
            case NMV2IOOpKind::WaitEvent: {
                if (!flushGpuBlits()) {
                    finalStatus = MTLIOStatusError;
                    finalError = nmv2_make_io_error(MTLIOErrorInternal, @"GPU blit failed before waitForEvent");
                    break;
                }
                id<MTLSharedEvent> ev = op->_event;
                const uint64_t targetVal = op->_eventValue;
                if (ev.signaledValue < targetVal) {
                    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                    [ev notifyListener:_queue->_eventListener atValue:targetVal block:^(id<MTLSharedEvent> e, uint64_t v) {
                        (void)e; (void)v;
                        dispatch_semaphore_signal(sem);
                    }];
                    while (ev.signaledValue < targetVal) {
                        if (_cancelRequested.load(std::memory_order_acquire)) {
                            finalStatus = MTLIOStatusCancelled;
                            break;
                        }
                        if (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_MSEC)) == 0) {
                            break;
                        }
                    }
                }
                break;
            }
            case NMV2IOOpKind::SignalEvent: {
                if (!flushGpuBlits()) {
                    finalStatus = MTLIOStatusError;
                    finalError = nmv2_make_io_error(MTLIOErrorInternal, @"GPU blit failed before signalEvent");
                    break;
                }
                op->_event.signaledValue = op->_eventValue;
                break;
            }
            case NMV2IOOpKind::LoadBytes: {
                if (!op->_handle) {
                    finalStatus = MTLIOStatusError;
                    finalError = nmv2_make_io_error(MTLIOErrorInternal, @"loadBytes missing valid sourceHandle");
                    break;
                }
                NSError *readErr = nil;
                if (![op->_handle _readInto:op->_rawPtr size:op->_size fromOffset:op->_srcOffset error:&readErr]) {
                    finalStatus = MTLIOStatusError;
                    finalError = readErr;
                }
                break;
            }
            case NMV2IOOpKind::LoadBuffer: {
                if (!op->_handle || !op->_buffer) {
                    finalStatus = MTLIOStatusError;
                    finalError = nmv2_make_io_error(MTLIOErrorInternal, @"loadBuffer missing valid buffer or sourceHandle");
                    break;
                }
                if (op->_dstOffset > op->_buffer.length || op->_size > op->_buffer.length - op->_dstOffset) {
                    finalStatus = MTLIOStatusError;
                    finalError = nmv2_make_io_error(MTLIOErrorInternal, @"loadBuffer destination range out of bounds");
                    break;
                }
                if (op->_size == 0u) break;

                if (op->_buffer.storageMode != MTLStorageModePrivate && op->_buffer.contents != nullptr) {
                    uint8_t *dst = static_cast<uint8_t *>(op->_buffer.contents) + op->_dstOffset;
                    NSError *readErr = nil;
                    if (![op->_handle _readInto:dst size:op->_size fromOffset:op->_srcOffset error:&readErr]) {
                        finalStatus = MTLIOStatusError;
                        finalError = readErr;
                    }
                } else {
                    id<MTLIOScratchBuffer> holder = nil;
                    BOOL cancelled = NO;
                    id<MTLBuffer> scratch = [self _acquireScratchOfSize:op->_size
                                                              outHolder:&holder
                                                           outCancelled:&cancelled];
                    if (cancelled) {
                        finalStatus = MTLIOStatusCancelled;
                        break;
                    }
                    if (!scratch || !scratch.contents) {
                        finalStatus = MTLIOStatusError;
                        finalError = nmv2_make_io_error(MTLIOErrorInternal, @"failed to allocate IO scratch buffer");
                        break;
                    }
                    NSError *readErr = nil;
                    if (![op->_handle _readInto:scratch.contents size:op->_size fromOffset:op->_srcOffset error:&readErr]) {
                        finalStatus = MTLIOStatusError;
                        finalError = readErr;
                        break;
                    }
                    id<MTLBlitCommandEncoder> blit = ensureBlitEncoder();
                    if (!blit) {
                        finalStatus = MTLIOStatusError;
                        finalError = nmv2_make_io_error(MTLIOErrorInternal, @"failed to create GPU blit encoder for loadBuffer");
                        break;
                    }
                    [blit copyFromBuffer:scratch
                            sourceOffset:0
                                toBuffer:op->_buffer
                       destinationOffset:op->_dstOffset
                                    size:op->_size];
                    [pendingScratch addObject:(holder ? (id)holder : (id)scratch)];
                }
                break;
            }
            case NMV2IOOpKind::LoadTexture: {
                if (!op->_handle || !op->_texture) {
                    finalStatus = MTLIOStatusError;
                    finalError = nmv2_make_io_error(MTLIOErrorInternal, @"loadTexture missing valid texture or sourceHandle");
                    break;
                }
                if (op->_texSize.width == 0u || op->_texSize.height == 0u || op->_texSize.depth == 0u) break;
                const NSUInteger blkH = nmv2_io_block_height(op->_texture.pixelFormat);
                const NSUInteger rowBlocks = (op->_texSize.height + blkH - 1u) / blkH;
                const uint64_t rowBytes = (uint64_t)op->_srcBytesPerRow;
                const uint64_t imgBytes = (op->_srcBytesPerImage > 0u)
                    ? (uint64_t)op->_srcBytesPerImage
                    : (rowBytes * (uint64_t)rowBlocks);
                const uint64_t totalBytes = (op->_texSize.depth > 1u)
                    ? (imgBytes * (uint64_t)op->_texSize.depth)
                    : ((rowBytes > 0ULL) ? (rowBytes * (uint64_t)rowBlocks) : imgBytes);
                if (totalBytes == 0ULL || totalBytes > (uint64_t)NSUIntegerMax) {
                    finalStatus = MTLIOStatusError;
                    finalError = nmv2_make_io_error(MTLIOErrorInternal, @"loadTexture computed zero or overflowing byte size");
                    break;
                }
                id<MTLIOScratchBuffer> holder = nil;
                BOOL cancelled = NO;
                id<MTLBuffer> scratch = [self _acquireScratchOfSize:(NSUInteger)totalBytes
                                                          outHolder:&holder
                                                       outCancelled:&cancelled];
                if (cancelled) {
                    finalStatus = MTLIOStatusCancelled;
                    break;
                }
                if (!scratch || !scratch.contents) {
                    finalStatus = MTLIOStatusError;
                    finalError = nmv2_make_io_error(MTLIOErrorInternal, @"failed to allocate IO scratch buffer for texture");
                    break;
                }
                NSError *readErr = nil;
                if (![op->_handle _readInto:scratch.contents size:(size_t)totalBytes fromOffset:op->_srcOffset error:&readErr]) {
                    finalStatus = MTLIOStatusError;
                    finalError = readErr;
                    break;
                }
                id<MTLBlitCommandEncoder> blit = ensureBlitEncoder();
                if (!blit) {
                    finalStatus = MTLIOStatusError;
                    finalError = nmv2_make_io_error(MTLIOErrorInternal, @"failed to create GPU blit encoder for loadTexture");
                    break;
                }
                [blit copyFromBuffer:scratch
                        sourceOffset:0
                   sourceBytesPerRow:op->_srcBytesPerRow
                 sourceBytesPerImage:op->_srcBytesPerImage
                          sourceSize:op->_texSize
                           toTexture:op->_texture
                    destinationSlice:op->_slice
                    destinationLevel:op->_level
                   destinationOrigin:op->_dstOrigin];
                [pendingScratch addObject:(holder ? (id)holder : (id)scratch)];
                break;
            }
            case NMV2IOOpKind::CopyStatus:
                break;
        }
    }

    if (finalStatus == MTLIOStatusComplete) {
        if (!flushGpuBlits()) {
            finalStatus = MTLIOStatusError;
            finalError = nmv2_make_io_error(MTLIOErrorInternal, @"GPU blit failed completing MTLIOCommandBuffer");
        }
    } else {
        (void)flushGpuBlits();
    }

    // Write copyStatusToBuffer: targets (8-byte little-endian MTLIOStatus, matching Apple Metal).
    const int64_t statusVal = static_cast<int64_t>(finalStatus);
    for (NMV2IOEncodedOp *sop in statusOps) {
        if (!sop->_buffer || sop->_dstOffset > sop->_buffer.length ||
            sizeof(int64_t) > sop->_buffer.length - sop->_dstOffset) {
            continue;
        }
        if (sop->_buffer.storageMode != MTLStorageModePrivate && sop->_buffer.contents != nullptr) {
            std::memcpy(static_cast<uint8_t *>(sop->_buffer.contents) + sop->_dstOffset,
                        &statusVal, sizeof(statusVal));
        } else {
            id<MTLDevice> dev = _queue ? _queue->_device : nil;
            id<MTLBuffer> tmp = dev ? [dev newBufferWithLength:sizeof(statusVal)
                                                       options:MTLResourceStorageModeShared] : nil;
            if (tmp && tmp.contents) {
                std::memcpy(tmp.contents, &statusVal, sizeof(statusVal));
                id<MTLBlitCommandEncoder> blit = ensureBlitEncoder();
                if (blit) {
                    [blit copyFromBuffer:tmp sourceOffset:0 toBuffer:sop->_buffer
                       destinationOffset:sop->_dstOffset size:sizeof(statusVal)];
                    [pendingScratch addObject:tmp];
                }
            }
        }
    }
    (void)flushGpuBlits();

    NSArray<MTLIOCommandBufferHandler> *handlersToRun = nil;
    os_unfair_lock_lock(&_lock);
    _status = finalStatus;
    _error = finalError;
    _completed = YES;
    handlersToRun = [_handlers copy];
    [_handlers removeAllObjects];
    os_unfair_lock_unlock(&_lock);

    for (MTLIOCommandBufferHandler h in handlersToRun) {
        h(self);
    }
    dispatch_group_leave(_doneGroup);
}

@end

namespace {

static void *nmv2_io_worker_main(void *arg) {
    NMV2IOWorkerPool *pool = static_cast<NMV2IOWorkerPool *>(arg);
    pthread_set_qos_class_self_np(pool->qos, 0);
    for (;;) {
        NMV2IOCommandBuffer *cb = nil;
        {
            std::unique_lock<std::mutex> lk(pool->mu);
            pool->cv.wait(lk, [&]() {
                if (pool->stopping && pool->queue.empty()) return true;
                if (pool->queue.empty() || pool->barrierActive) return false;
                if (pool->queue.front().isBarrier) {
                    return pool->active == 0u;
                }
                return true;
            });
            if (pool->stopping && pool->queue.empty()) {
                break;
            }
            if (pool->queue.front().isBarrier) {
                pool->queue.pop_front();
                pool->cv.notify_all();
                continue;
            }
            NMV2IOWorkItem item = pool->queue.front();
            pool->queue.pop_front();
            pool->active += 1u;
            cb = (__bridge_transfer NMV2IOCommandBuffer *)item.cbBridged;
        }
        @autoreleasepool {
            [cb _executeOnQueue];
            cb = nil;
        }
        {
            std::lock_guard<std::mutex> lk(pool->mu);
            pool->active -= 1u;
        }
        pool->cv.notify_all();
    }
    return nullptr;
}

} // namespace

id<MTLIOCommandQueue> nmv2_new_io_command_queue(
    id<MTLDevice> device,
    MTLIOCommandQueueDescriptor *descriptor,
    NSError **error) {
    if (!device) {
        if (error) *error = nmv2_make_io_error(MTLIOErrorInternal, @"device unavailable");
        return nil;
    }
    if (!descriptor) {
        if (error) *error = nmv2_make_io_error(MTLIOErrorInternal, @"MTLIOCommandQueueDescriptor is nil");
        return nil;
    }

    qos_class_t qos = QOS_CLASS_DEFAULT;
    switch (descriptor.priority) {
        case MTLIOPriorityHigh: qos = QOS_CLASS_USER_INITIATED; break;
        case MTLIOPriorityLow: qos = QOS_CLASS_UTILITY; break;
        case MTLIOPriorityNormal:
        default: qos = QOS_CLASS_DEFAULT; break;
    }

    uint32_t workerCount = 1u;
    if (descriptor.type == MTLIOCommandQueueTypeConcurrent) {
        const NSUInteger req = descriptor.maxCommandsInFlight;
        workerCount = (req > 0u) ? static_cast<uint32_t>(std::min<NSUInteger>(req, 4u)) : 4u;
        if (workerCount < 2u) workerCount = 2u;
    }

    NMV2IOWorkerPool *pool = new NMV2IOWorkerPool();
    pool->qos = qos;
    pthread_attr_t attr{};
    pthread_attr_init(&attr);
    // 2 MiB stack prevents stack-guard faults when invoking inline Rust/PM4 GPU Blit commits.
    pthread_attr_setstacksize(&attr, 2u * 1024u * 1024u);
    for (uint32_t i = 0; i < workerCount; ++i) {
        pthread_t tid{};
        if (pthread_create(&tid, &attr, nmv2_io_worker_main, pool) == 0) {
            pool->threads.push_back(tid);
        }
    }
    pthread_attr_destroy(&attr);
    if (pool->threads.empty()) {
        delete pool;
        if (error) *error = nmv2_make_io_error(MTLIOErrorInternal, @"failed to spawn MTLIO worker thread");
        return nil;
    }

    NMV2IOCommandQueue *q = [[NMV2IOCommandQueue alloc] init];
    q->_device = device;
    q->_type = descriptor.type;
    q->_priority = descriptor.priority;
    q->_maxCommandBufferCount = descriptor.maxCommandBufferCount;
    q->_maxCommandsInFlight = descriptor.maxCommandsInFlight;
    q->_scratchAllocator = descriptor.scratchBufferAllocator;
    q->_pool = pool;
    q->_notifyQueue = dispatch_queue_create("org.erhai.nativemetal.io.ev", DISPATCH_QUEUE_SERIAL);
    q->_eventListener = [[MTLSharedEventListener alloc] initWithDispatchQueue:q->_notifyQueue];
    q->_gpuQueueLock = OS_UNFAIR_LOCK_INIT;
    return q;
}

static NMV2IOFileHandle *nmv2_open_raw_handle(NSURL *url, NSError **error) {
    if (!url || !url.isFileURL || url.path.length == 0u) {
        if (error) *error = nmv2_make_io_error(MTLIOErrorURLInvalid, @"MTLIOFileHandle requires a valid file URL");
        return nil;
    }
    const char *fsPath = url.fileSystemRepresentation;
    if (!fsPath || !fsPath[0]) {
        if (error) *error = nmv2_make_io_error(MTLIOErrorURLInvalid, @"invalid file system path for MTLIOFileHandle");
        return nil;
    }
    const int fd = open(fsPath, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (error) {
            *error = nmv2_make_io_error(
                MTLIOErrorURLInvalid,
                [NSString stringWithFormat:@"failed to open IO file '%s': %s", fsPath, strerror(errno)]);
        }
        return nil;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        if (error) *error = nmv2_make_io_error(MTLIOErrorURLInvalid, @"MTLIOFileHandle target is not a regular file");
        return nil;
    }
    NMV2IOFileHandle *h = [[NMV2IOFileHandle alloc] init];
    h->_fd = fd;
    h->_fileSize = static_cast<uint64_t>(st.st_size);
    h->_isCompressed = NO;
    return h;
}

id<MTLIOFileHandle> nmv2_new_io_file_handle(id<MTLDevice> device, NSURL *url, NSError **error) {
    (void)device;
    return nmv2_open_raw_handle(url, error);
}

id<MTLIOFileHandle> nmv2_new_io_compressed_file_handle(
    id<MTLDevice> device,
    NSURL *url,
    MTLIOCompressionMethod compressionMethod,
    NSError **error) {
    (void)device;
    compression_algorithm algo = COMPRESSION_ZLIB;
    if (!nmv2_map_compression_algo(compressionMethod, algo)) {
        if (error) *error = nmv2_make_io_error(MTLIOErrorInternal, @"unsupported MTLIOCompressionMethod");
        return nil;
    }
    NMV2IOFileHandle *h = nmv2_open_raw_handle(url, error);
    if (!h) return nil;

    if (h->_fileSize < 24ULL) {
        if (error) *error = nmv2_make_io_error(MTLIOErrorInternal, @"compressed IO file too small for header");
        return nil;
    }
    uint8_t hdr[24]{};
    if (!nmv2_pread_exact(h->_fd, hdr, sizeof(hdr), 0ULL)) {
        if (error) *error = nmv2_make_io_error(MTLIOErrorInternal, @"failed reading compressed IO header");
        return nil;
    }
    nm::le::Reader hr{hdr, sizeof(hdr), 0};
    uint64_t magic = 0, chunkSize = 0, chunkCount = 0;
    if (!hr.get_u64(magic) || !hr.get_u64(chunkSize) || !hr.get_u64(chunkCount) ||
        magic != kNMV2IOCompressedMagic ||
        chunkSize == 0ULL || chunkSize > kNMV2IOMaxChunkSize ||
        chunkCount == 0ULL || chunkCount > kNMV2IOMaxChunkCount) {
        if (error) *error = nmv2_make_io_error(MTLIOErrorInternal, @"invalid MTLIO compressed file header");
        return nil;
    }
    const uint64_t tableBytes = chunkCount * 24ULL;
    if (24ULL + tableBytes > h->_fileSize) {
        if (error) *error = nmv2_make_io_error(MTLIOErrorInternal, @"compressed IO chunk table exceeds file size");
        return nil;
    }

    std::vector<uint8_t> tableRaw(static_cast<size_t>(tableBytes));
    if (!nmv2_pread_exact(h->_fd, tableRaw.data(), tableRaw.size(), 24ULL)) {
        if (error) *error = nmv2_make_io_error(MTLIOErrorInternal, @"failed reading compressed IO chunk table");
        return nil;
    }
    nm::le::Reader tr{tableRaw.data(), tableRaw.size(), 0};
    h->_chunks.resize(static_cast<size_t>(chunkCount));
    for (uint64_t i = 0; i < chunkCount; ++i) {
        NMV2IOChunkEntry ce{};
        if (!tr.get_u64(ce.compressed) || !tr.get_u64(ce.fileOffset) || !tr.get_u64(ce.storedSize) ||
            ce.storedSize == 0ULL || ce.fileOffset > h->_fileSize || ce.storedSize > h->_fileSize - ce.fileOffset) {
            if (error) *error = nmv2_make_io_error(MTLIOErrorInternal, @"compressed IO chunk entry out of bounds");
            return nil;
        }
        h->_chunks[static_cast<size_t>(i)] = ce;
    }
    h->_isCompressed = YES;
    h->_compressionMethod = compressionMethod;
    h->_compressionAlgo = algo;
    h->_chunkSize = chunkSize;
    return h;
}
