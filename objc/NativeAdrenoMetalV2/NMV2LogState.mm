// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "NMV2LogState.h"

#import <os/log.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

static NSError *nmv2_make_log_state_error(MTLLogStateError code, NSString *msg) {
    return [NSError errorWithDomain:MTLLogStateErrorDomain
                               code:(NSInteger)code
                           userInfo:@{NSLocalizedDescriptionKey : msg ?: @"MTLLogState error"}];
}

static inline uint16_t rd_u16_le(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

static inline uint32_t rd_u32_le(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

struct ParsedLogArg {
    uint8_t kind = NM_AIR_LOG_ARG_I32;
    uint8_t comps = 1u;
    uint8_t elem_bytes = 4u;
    uint8_t dword_count = 1u;
};

struct ParsedLogSite {
    uint8_t flags = 0u;
    uint8_t default_mtl_level = 3u;
    std::string subsystem;
    std::string category;
    std::string format;
    std::vector<ParsedLogArg> args;
};

static bool nmv2_parse_log_table(const uint8_t *bytes,
                                 size_t len,
                                 std::vector<ParsedLogSite> &outSites) {
    outSites.clear();
    if (!bytes || len < 12u) return false;
    const uint32_t magic = rd_u32_le(bytes + 0u);
    const uint32_t ver = rd_u32_le(bytes + 4u);
    const uint32_t count = rd_u32_le(bytes + 8u);
    if (magic != NM_AIR_LOG_TABLE_MAGIC || ver != NM_AIR_LOG_TABLE_VERSION) return false;
    if (count > NM_AIR_LOG_MAX_SITES) return false;

    size_t off = 12u;
    outSites.reserve(count);
    for (uint32_t si = 0u; si < count; ++si) {
        if (off + 4u > len) return false;
        ParsedLogSite site{};
        site.flags = bytes[off + 0u];
        site.default_mtl_level = bytes[off + 1u];
        const uint16_t argCount = rd_u16_le(bytes + off + 2u);
        off += 4u;
        if (argCount > NM_AIR_LOG_MAX_ARGS) return false;

        auto read_str = [&](std::string &dst) -> bool {
            if (off + 2u > len) return false;
            const uint16_t slen = rd_u16_le(bytes + off);
            off += 2u;
            if (off + slen > len) return false;
            dst.assign(reinterpret_cast<const char *>(bytes + off), slen);
            off += slen;
            return true;
        };
        if (!read_str(site.subsystem) || !read_str(site.category) || !read_str(site.format)) {
            return false;
        }
        if (off + static_cast<size_t>(argCount) * 4u > len) return false;
        site.args.reserve(argCount);
        for (uint16_t ai = 0u; ai < argCount; ++ai) {
            ParsedLogArg a{};
            a.kind = bytes[off + 0u];
            a.comps = bytes[off + 1u];
            a.elem_bytes = bytes[off + 2u];
            a.dword_count = bytes[off + 3u];
            off += 4u;
            site.args.push_back(a);
        }
        outSites.push_back(std::move(site));
    }
    return true;
}

static bool nmv2_read_arg_signed_int(const ParsedLogArg &arg,
                                     const uint32_t *words,
                                     uint32_t wordCount,
                                     uint32_t wordOff,
                                     uint32_t compIdx,
                                     int64_t &outVal) {
    if (arg.kind == NM_AIR_LOG_ARG_I64 || arg.kind == NM_AIR_LOG_ARG_PTR) {
        const uint32_t idx = wordOff + compIdx * 2u;
        if (idx + 1u >= wordCount) return false;
        const uint64_t u = static_cast<uint64_t>(words[idx]) |
                           (static_cast<uint64_t>(words[idx + 1u]) << 32u);
        outVal = static_cast<int64_t>(u);
        return true;
    }
    const uint32_t idx = wordOff + compIdx;
    if (idx >= wordCount) return false;
    const uint32_t w = words[idx];
    if (arg.elem_bytes == 1u) {
        outVal = static_cast<int64_t>(static_cast<int8_t>(w & 0xFFu));
    } else if (arg.elem_bytes == 2u) {
        outVal = static_cast<int64_t>(static_cast<int16_t>(w & 0xFFFFu));
    } else {
        outVal = static_cast<int64_t>(static_cast<int32_t>(w));
    }
    return true;
}

static bool nmv2_read_arg_unsigned_int(const ParsedLogArg &arg,
                                       const uint32_t *words,
                                       uint32_t wordCount,
                                       uint32_t wordOff,
                                       uint32_t compIdx,
                                       uint64_t &outVal) {
    if (arg.kind == NM_AIR_LOG_ARG_I64 || arg.kind == NM_AIR_LOG_ARG_PTR) {
        const uint32_t idx = wordOff + compIdx * 2u;
        if (idx + 1u >= wordCount) return false;
        outVal = static_cast<uint64_t>(words[idx]) |
                 (static_cast<uint64_t>(words[idx + 1u]) << 32u);
        return true;
    }
    const uint32_t idx = wordOff + compIdx;
    if (idx >= wordCount) return false;
    const uint32_t w = words[idx];
    if (arg.elem_bytes == 1u) {
        outVal = static_cast<uint64_t>(w & 0xFFu);
    } else if (arg.elem_bytes == 2u) {
        outVal = static_cast<uint64_t>(w & 0xFFFFu);
    } else {
        outVal = static_cast<uint64_t>(w);
    }
    return true;
}

static bool nmv2_read_arg_double(const ParsedLogArg &arg,
                                 const uint32_t *words,
                                 uint32_t wordCount,
                                 uint32_t wordOff,
                                 uint32_t compIdx,
                                 double &outVal) {
    if (arg.kind == NM_AIR_LOG_ARG_F64) {
        const uint32_t idx = wordOff + compIdx * 2u;
        if (idx + 1u >= wordCount) return false;
        const uint64_t bits = static_cast<uint64_t>(words[idx]) |
                              (static_cast<uint64_t>(words[idx + 1u]) << 32u);
        double d = 0.0;
        std::memcpy(&d, &bits, sizeof(d));
        outVal = d;
        return true;
    }
    if (arg.kind == NM_AIR_LOG_ARG_F32) {
        const uint32_t idx = wordOff + compIdx;
        if (idx >= wordCount) return false;
        float f = 0.0f;
        std::memcpy(&f, &words[idx], sizeof(f));
        outVal = static_cast<double>(f);
        return true;
    }
    int64_t iv = 0;
    if (!nmv2_read_arg_signed_int(arg, words, wordCount, wordOff, compIdx, iv)) return false;
    outVal = static_cast<double>(iv);
    return true;
}

static std::string nmv2_format_single_component(const std::string &flagsAndWidthPrec,
                                                char conv,
                                                const ParsedLogArg &arg,
                                                const uint32_t *words,
                                                uint32_t wordCount,
                                                uint32_t wordOff,
                                                uint32_t compIdx) {
    char tmp[128]{};
    std::string spec = "%";
    spec += flagsAndWidthPrec;
    switch (conv) {
        case 'd':
        case 'i': {
            int64_t v = 0;
            (void)nmv2_read_arg_signed_int(arg, words, wordCount, wordOff, compIdx, v);
            spec += "lld";
            std::snprintf(tmp, sizeof(tmp), spec.c_str(), static_cast<long long>(v));
            return std::string(tmp);
        }
        case 'u':
        case 'o':
        case 'x':
        case 'X': {
            uint64_t v = 0;
            (void)nmv2_read_arg_unsigned_int(arg, words, wordCount, wordOff, compIdx, v);
            spec += "ll";
            spec.push_back(conv);
            std::snprintf(tmp, sizeof(tmp), spec.c_str(), static_cast<unsigned long long>(v));
            return std::string(tmp);
        }
        case 'f':
        case 'F':
        case 'e':
        case 'E':
        case 'g':
        case 'G':
        case 'a':
        case 'A': {
            double v = 0.0;
            (void)nmv2_read_arg_double(arg, words, wordCount, wordOff, compIdx, v);
            spec.push_back(conv);
            std::snprintf(tmp, sizeof(tmp), spec.c_str(), v);
            return std::string(tmp);
        }
        case 'c': {
            int64_t v = 0;
            (void)nmv2_read_arg_signed_int(arg, words, wordCount, wordOff, compIdx, v);
            spec.push_back('c');
            std::snprintf(tmp, sizeof(tmp), spec.c_str(), static_cast<int>(v & 0xFF));
            return std::string(tmp);
        }
        case 'p': {
            uint64_t v = 0;
            (void)nmv2_read_arg_unsigned_int(arg, words, wordCount, wordOff, compIdx, v);
            if (v == 0ULL) {
                return std::string("0x0");
            }
            std::snprintf(tmp, sizeof(tmp), "0x%llx", static_cast<unsigned long long>(v));
            return std::string(tmp);
        }
        case 's':
            return std::string("(null)");
        default:
            return spec;
    }
}

static std::string nmv2_format_message_cpp(const char *fmt,
                                           size_t fmtLen,
                                           const std::vector<ParsedLogArg> &args,
                                           const uint32_t *payloadWords,
                                           uint32_t payloadWordCount) {
    if (!fmt || fmtLen == 0u) return std::string();
    std::vector<uint32_t> argWordOffsets(args.size(), 0u);
    uint32_t curWordOff = 0u;
    for (size_t i = 0u; i < args.size(); ++i) {
        argWordOffsets[i] = curWordOff;
        curWordOff += args[i].dword_count;
    }

    std::string out;
    out.reserve(fmtLen + 32u);
    size_t argIdx = 0u;

    for (size_t i = 0u; i < fmtLen; ) {
        if (fmt[i] != '%') {
            out.push_back(fmt[i++]);
            continue;
        }
        if (i + 1u < fmtLen && fmt[i + 1u] == '%') {
            out.push_back('%');
            i += 2u;
            continue;
        }

        const size_t specStart = i++;
        std::string flagsWidthPrec;

        // 1. Flags
        while (i < fmtLen && (fmt[i] == '-' || fmt[i] == '+' || fmt[i] == ' ' ||
                              fmt[i] == '#' || fmt[i] == '0')) {
            flagsWidthPrec.push_back(fmt[i++]);
        }

        // 2. Width
        if (i < fmtLen && fmt[i] == '*') {
            ++i;
            int64_t w = 0;
            if (argIdx < args.size()) {
                (void)nmv2_read_arg_signed_int(args[argIdx], payloadWords, payloadWordCount,
                                               argWordOffsets[argIdx], 0u, w);
                ++argIdx;
            }
            flagsWidthPrec += std::to_string(std::clamp<long long>(static_cast<long long>(w), -64, 64));
        } else {
            while (i < fmtLen && fmt[i] >= '0' && fmt[i] <= '9') {
                flagsWidthPrec.push_back(fmt[i++]);
            }
        }

        // 3. Precision
        if (i < fmtLen && fmt[i] == '.') {
            flagsWidthPrec.push_back(fmt[i++]);
            if (i < fmtLen && fmt[i] == '*') {
                ++i;
                int64_t p = 0;
                if (argIdx < args.size()) {
                    (void)nmv2_read_arg_signed_int(args[argIdx], payloadWords, payloadWordCount,
                                                   argWordOffsets[argIdx], 0u, p);
                    ++argIdx;
                }
                flagsWidthPrec += std::to_string(std::clamp<long long>(static_cast<long long>(p), 0, 32));
            } else {
                while (i < fmtLen && fmt[i] >= '0' && fmt[i] <= '9') {
                    flagsWidthPrec.push_back(fmt[i++]);
                }
            }
        }

        // 4. Optional OpenCL / MSL vector specifier: v2 / v3 / v4
        uint32_t vecCount = 0u;
        if (i + 1u < fmtLen && fmt[i] == 'v' &&
            (fmt[i + 1u] == '2' || fmt[i + 1u] == '3' || fmt[i + 1u] == '4')) {
            vecCount = static_cast<uint32_t>(fmt[i + 1u] - '0');
            i += 2u;
        }

        // 5. Length modifiers (hh, h, hl, ll, l, z, t, j, L)
        if (i + 1u < fmtLen &&
            ((fmt[i] == 'h' && (fmt[i + 1u] == 'h' || fmt[i + 1u] == 'l')) ||
             (fmt[i] == 'l' && fmt[i + 1u] == 'l'))) {
            i += 2u;
        } else if (i < fmtLen &&
                   (fmt[i] == 'h' || fmt[i] == 'l' || fmt[i] == 'z' ||
                    fmt[i] == 't' || fmt[i] == 'j' || fmt[i] == 'L')) {
            ++i;
        }

        if (i >= fmtLen) {
            out.append(fmt + specStart, fmtLen - specStart);
            break;
        }
        const char conv = fmt[i++];

        if (argIdx >= args.size()) {
            out.append(fmt + specStart, i - specStart);
            continue;
        }
        const ParsedLogArg &curArg = args[argIdx];
        const uint32_t wOff = argWordOffsets[argIdx];
        ++argIdx;

        const uint32_t nComps = (vecCount > 0u)
            ? std::min<uint32_t>(vecCount, std::max<uint32_t>(1u, curArg.comps))
            : 1u;
        for (uint32_t ci = 0u; ci < nComps; ++ci) {
            if (ci > 0u) out.push_back(',');
            out += nmv2_format_single_component(
                flagsWidthPrec, conv, curArg, payloadWords, payloadWordCount, wOff, ci);
        }
    }
    return out;
}

static os_log_type_t nmv2_mtl_level_to_os_log_type(MTLLogLevel lvl) {
    switch (lvl) {
        case MTLLogLevelDebug:  return OS_LOG_TYPE_DEBUG;
        case MTLLogLevelInfo:   return OS_LOG_TYPE_INFO;
        case MTLLogLevelNotice: return OS_LOG_TYPE_DEFAULT;
        case MTLLogLevelError:  return OS_LOG_TYPE_ERROR;
        case MTLLogLevelFault:  return OS_LOG_TYPE_FAULT;
        default:                return OS_LOG_TYPE_DEFAULT;
    }
}

} // namespace

@implementation NMV2LogState {
@private
    std::mutex _mu;
    MTLLogLevel _level;
    NSInteger _bufferSize;
    NSMutableArray<NMV2LogHandlerBlock> *_handlers;
}

- (instancetype)initWithDescriptor:(MTLLogStateDescriptor *)descriptor {
    self = [super init];
    if (!self) return nil;
    _level = descriptor ? descriptor.level : MTLLogLevelDebug;
    _bufferSize = (descriptor && descriptor.bufferSize >= (NSInteger)NM_AIR_LOG_MIN_BUFFER_BYTES)
        ? descriptor.bufferSize
        : (NSInteger)NM_AIR_LOG_DEFAULT_BUFFER_BYTES;
    _handlers = [[NSMutableArray alloc] init];
    return self;
}

- (MTLLogLevel)level {
    return _level;
}

- (NSInteger)bufferSize {
    return _bufferSize;
}

- (void)addLogHandler:(NMV2LogHandlerBlock)block {
    if (!block) return;
    std::lock_guard<std::mutex> lock(_mu);
    [_handlers addObject:[block copy]];
}

- (NSUInteger)nmv2HandlerCount {
    std::lock_guard<std::mutex> lock(_mu);
    return _handlers.count;
}

- (void)nmv2DispatchMessage:(NSString *)message
                      level:(MTLLogLevel)level
                  subsystem:(NSString * _Nullable)subsystem
                   category:(NSString * _Nullable)category {
    if (!message) return;
    NSArray<NMV2LogHandlerBlock> *snapshot = nil;
    {
        std::lock_guard<std::mutex> lock(_mu);
        if (_handlers.count > 0u) {
            snapshot = [_handlers copy];
        }
    }
    if (snapshot && snapshot.count > 0u) {
        for (NMV2LogHandlerBlock handler in snapshot) {
            handler(subsystem, category, level, message);
        }
        return;
    }

    // Default handler when no custom handlers are registered: emit via unified os_log.
    const os_log_type_t osType = nmv2_mtl_level_to_os_log_type(level);
    if (subsystem.length > 0u && category.length > 0u) {
        os_log_t custom = os_log_create(subsystem.UTF8String, category.UTF8String);
        os_log_with_type(custom, osType, "%{public}s", message.UTF8String);
    } else {
        os_log_with_type(OS_LOG_DEFAULT, osType, "%{public}s", message.UTF8String);
    }
}

@end

@implementation NMV2LogSession {
@private
    std::mutex _mu;
    NMV2LogState *_logState;
    id _bufferOwner;
    void *_mappedPtr;
    uint64_t _gpuVa;
    uint32_t _capacityBytes;
    NSMutableDictionary<NSNumber *, NSData *> *_shaderTables;
    std::unordered_map<const void *, uint32_t> _tablePtrToId;
    uint32_t _nextShaderLogId;
    std::atomic<bool> _flushed;
}

- (instancetype)initWithLogState:(NMV2LogState *)logState {
    self = [super init];
    if (!self) return nil;
    _logState = logState;
    _mappedPtr = nullptr;
    _gpuVa = 0ULL;
    _capacityBytes = 0u;
    _shaderTables = [[NSMutableDictionary alloc] init];
    _nextShaderLogId = 1u;
    _flushed.store(false, std::memory_order_relaxed);
    return self;
}

- (NMV2LogState *)logState {
    return _logState;
}

- (BOOL)hasBuffer {
    std::lock_guard<std::mutex> lock(_mu);
    return (_mappedPtr != nullptr && _gpuVa != 0ULL && _capacityBytes >= NM_AIR_LOG_MIN_BUFFER_BYTES);
}

- (uint64_t)gpuVa {
    std::lock_guard<std::mutex> lock(_mu);
    return _gpuVa;
}

- (uint32_t)capacityBytes {
    std::lock_guard<std::mutex> lock(_mu);
    return _capacityBytes;
}

- (id)bufferOwner {
    std::lock_guard<std::mutex> lock(_mu);
    return _bufferOwner;
}

- (void)attachBufferOwner:(id)owner
                mappedPtr:(void *)mappedPtr
                    gpuVa:(uint64_t)gpuVa
            capacityBytes:(uint32_t)capacityBytes {
    if (!mappedPtr || gpuVa == 0ULL || capacityBytes < NM_AIR_LOG_MIN_BUFFER_BYTES) return;
    std::lock_guard<std::mutex> lock(_mu);
    if (_mappedPtr != nullptr) return;
    _bufferOwner = owner;
    _mappedPtr = mappedPtr;
    _gpuVa = gpuVa;
    _capacityBytes = capacityBytes;
    NmAirLogBufferHeader hdr{};
    hdr.write_offset = NM_AIR_LOG_BUF_HEADER_BYTES;
    hdr.capacity_bytes = capacityBytes;
    hdr.min_log_level = static_cast<uint32_t>(_logState ? _logState.level : MTLLogLevelDebug);
    hdr.dropped_count = 0u;
    std::memcpy(_mappedPtr, &hdr, sizeof(hdr));
}

- (uint32_t)registerShaderLogTable:(NSData *)logTableData {
    if (!logTableData || logTableData.length == 0u) return 0u;
    std::lock_guard<std::mutex> lock(_mu);
    const void *ptrKey = (__bridge const void *)logTableData;
    auto it = _tablePtrToId.find(ptrKey);
    if (it != _tablePtrToId.end()) {
        return it->second;
    }
    const uint32_t sid = _nextShaderLogId++;
    _shaderTables[@(sid)] = logTableData;
    _tablePtrToId.emplace(ptrKey, sid);
    return sid;
}

- (NSUInteger)flushAndDispatch {
    bool expected = false;
    if (!_flushed.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return 0u;
    }
    void *ptr = nullptr;
    uint32_t cap = 0u;
    NSDictionary<NSNumber *, NSData *> *tables = nil;
    NMV2LogState *state = nil;
    {
        std::lock_guard<std::mutex> lock(_mu);
        ptr = _mappedPtr;
        cap = _capacityBytes;
        tables = [_shaderTables copy];
        state = _logState;
    }
    if (!ptr || cap < NM_AIR_LOG_BUF_HEADER_BYTES || !state || tables.count == 0u) {
        return 0u;
    }
    return nmv2_log_state_decode_buffer(ptr, cap, tables, state);
}

@end

id<MTLLogState> nmv2_new_log_state(id<MTLDevice> device,
                                   MTLLogStateDescriptor *descriptor,
                                   NSError **error) {
    if (!descriptor || ![descriptor isKindOfClass:[MTLLogStateDescriptor class]]) {
        if (error) {
            *error = nmv2_make_log_state_error(
                MTLLogStateErrorInvalid,
                @"MTLLogState is not created: descriptor is nil or invalid.");
        }
        return nil;
    }
    if (descriptor.bufferSize < (NSInteger)NM_AIR_LOG_MIN_BUFFER_BYTES) {
        if (error) {
            *error = nmv2_make_log_state_error(
                MTLLogStateErrorInvalidSize,
                @"MTLLogState is not created: minimum size is 1024 bytes.");
        }
        return nil;
    }
    const NSUInteger maxCap = (device && [device respondsToSelector:@selector(maxBufferLength)])
        ? std::min<NSUInteger>([device maxBufferLength], (NSUInteger)(1ULL << 30))
        : (NSUInteger)(1ULL << 30);
    if ((NSUInteger)descriptor.bufferSize > maxCap) {
        if (error) {
            *error = nmv2_make_log_state_error(
                MTLLogStateErrorInvalidSize,
                @"MTLLogState is not created: bufferSize exceeds maximum allowed size.");
        }
        return nil;
    }
    if (descriptor.level < MTLLogLevelUndefined || descriptor.level > MTLLogLevelFault) {
        if (error) {
            *error = nmv2_make_log_state_error(
                MTLLogStateErrorInvalid,
                @"MTLLogState is not created: invalid MTLLogLevel.");
        }
        return nil;
    }
    return [[NMV2LogState alloc] initWithDescriptor:descriptor];
}

NSString *nmv2_log_format_message(const char *fmt,
                                  size_t fmtLen,
                                  const uint8_t *argDescs,
                                  uint32_t argCount,
                                  const uint32_t *payloadWords,
                                  uint32_t payloadWordCount) {
    std::vector<ParsedLogArg> args;
    if (argDescs && argCount > 0u) {
        const uint32_t n = std::min<uint32_t>(argCount, NM_AIR_LOG_MAX_ARGS);
        args.reserve(n);
        for (uint32_t i = 0u; i < n; ++i) {
            ParsedLogArg a{};
            a.kind = argDescs[i * 4u + 0u];
            a.comps = argDescs[i * 4u + 1u];
            a.elem_bytes = argDescs[i * 4u + 2u];
            a.dword_count = argDescs[i * 4u + 3u];
            args.push_back(a);
        }
    }
    const std::string res = nmv2_format_message_cpp(fmt, fmtLen, args, payloadWords, payloadWordCount);
    return [NSString stringWithUTF8String:res.c_str()] ?: @"";
}

NSUInteger nmv2_log_state_decode_buffer(const void *bufferBytes,
                                        size_t bufferLength,
                                        NSDictionary<NSNumber *, NSData *> *shaderLogTables,
                                        NMV2LogState *targetLogState) {
    if (!bufferBytes || bufferLength < NM_AIR_LOG_BUF_HEADER_BYTES || !targetLogState) {
        return 0u;
    }
    const uint8_t *raw = static_cast<const uint8_t *>(bufferBytes);
    NmAirLogBufferHeader hdr{};
    std::memcpy(&hdr, raw, sizeof(hdr));
    const size_t effectiveCap = std::min<size_t>(bufferLength, static_cast<size_t>(hdr.capacity_bytes));
    if (effectiveCap < NM_AIR_LOG_BUF_HEADER_BYTES) return 0u;
    const size_t endOff = std::min<size_t>(effectiveCap, static_cast<size_t>(hdr.write_offset));
    if (endOff <= NM_AIR_LOG_BUF_HEADER_BYTES) return 0u;

    std::unordered_map<uint32_t, std::vector<ParsedLogSite>> parsedTables;
    for (NSNumber *sidNum in shaderLogTables) {
        NSData *td = shaderLogTables[sidNum];
        if (!td || td.length < 12u) continue;
        std::vector<ParsedLogSite> sites;
        if (nmv2_parse_log_table(static_cast<const uint8_t *>(td.bytes), td.length, sites)) {
            parsedTables.emplace(sidNum.unsignedIntValue, std::move(sites));
        }
    }

    NSUInteger decoded = 0u;
    size_t off = NM_AIR_LOG_BUF_HEADER_BYTES;
    while (off + NM_AIR_LOG_RECORD_HDR_BYTES <= endOff) {
        NmAirLogRecordHeader rec{};
        std::memcpy(&rec, raw + off, sizeof(rec));
        if (rec.magic != NM_AIR_LOG_RECORD_MAGIC ||
            rec.record_bytes < NM_AIR_LOG_RECORD_HDR_BYTES ||
            (rec.record_bytes & 3u) != 0u ||
            off + rec.record_bytes > endOff) {
            break;
        }
        const uint32_t siteId = rec.level_and_site & 0xFFFFu;
        const uint32_t levelRaw = (rec.level_and_site >> 16u) & 0xFFFFu;
        auto tit = parsedTables.find(rec.shader_log_id);
        if (tit != parsedTables.end() && siteId < tit->second.size()) {
            const ParsedLogSite &site = tit->second[siteId];
            const MTLLogLevel lvl = (levelRaw >= 1u && levelRaw <= 5u)
                ? static_cast<MTLLogLevel>(levelRaw)
                : static_cast<MTLLogLevel>(site.default_mtl_level);
            if ((site.flags & NM_AIR_LOG_SITE_DISABLED) == 0u &&
                static_cast<uint32_t>(lvl) >= hdr.min_log_level) {
                const uint32_t payloadBytes = rec.record_bytes - NM_AIR_LOG_RECORD_HDR_BYTES;
                const uint32_t wordCount = payloadBytes / 4u;
                std::vector<uint32_t> words(wordCount, 0u);
                if (wordCount > 0u) {
                    std::memcpy(words.data(), raw + off + NM_AIR_LOG_RECORD_HDR_BYTES, payloadBytes);
                }
                const std::string formatted = nmv2_format_message_cpp(
                    site.format.data(), site.format.size(), site.args,
                    words.empty() ? nullptr : words.data(), wordCount);
                NSString *nsMsg = [NSString stringWithUTF8String:formatted.c_str()] ?: @"";
                NSString *nsSub = ((site.flags & NM_AIR_LOG_SITE_HAS_SUBSYSTEM) != 0u)
                    ? ([NSString stringWithUTF8String:site.subsystem.c_str()] ?: @"")
                    : nil;
                NSString *nsCat = ((site.flags & NM_AIR_LOG_SITE_HAS_CATEGORY) != 0u)
                    ? ([NSString stringWithUTF8String:site.category.c_str()] ?: @"")
                    : nil;
                [targetLogState nmv2DispatchMessage:nsMsg
                                              level:lvl
                                          subsystem:nsSub
                                           category:nsCat];
                ++decoded;
            }
        }
        off += rec.record_bytes;
    }
    return decoded;
}
