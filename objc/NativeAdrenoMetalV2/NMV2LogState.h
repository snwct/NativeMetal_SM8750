// SPDX-License-Identifier: BSD-2-Clause-Patent
#ifndef NATIVEMETAL_NMV2_LOG_STATE_H
#define NATIVEMETAL_NMV2_LOG_STATE_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stddef.h>
#include <stdint.h>

#if __has_include("air_to_nir/air_log_format.h")
#include "air_to_nir/air_log_format.h"
#else
#include "../../cpp/air-to-nir/include/air_to_nir/air_log_format.h"
#endif

#ifndef NM_AIR_LOG_MIN_BUFFER_BYTES
#define NM_AIR_LOG_MIN_BUFFER_BYTES     UINT32_C(1024)
#endif
#ifndef NM_AIR_LOG_DEFAULT_BUFFER_BYTES
#define NM_AIR_LOG_DEFAULT_BUFFER_BYTES UINT32_C(1048576)
#endif

NS_ASSUME_NONNULL_BEGIN

typedef void (^NMV2LogHandlerBlock)(NSString * _Nullable subSystem,
                                    NSString * _Nullable category,
                                    MTLLogLevel logLevel,
                                    NSString *message);

// Metal 3.2 (macOS 15.0) MTLLogState implementation extracted into an independent
// module (#107 modularity).
@interface NMV2LogState : NSObject <MTLLogState>

@property(readonly) MTLLogLevel level;
@property(readonly) NSInteger bufferSize;

- (instancetype)initWithDescriptor:(MTLLogStateDescriptor *)descriptor;

- (void)addLogHandler:(NMV2LogHandlerBlock)block;

- (void)nmv2DispatchMessage:(NSString *)message
                      level:(MTLLogLevel)level
                  subsystem:(NSString * _Nullable)subsystem
                   category:(NSString * _Nullable)category;

- (NSUInteger)nmv2HandlerCount;

@end

// Per-command-buffer GPU shader logging session.
// Owns the shared log buffer allocation, assigns 1-based shaderLogIds for every
// logging-capable shader bound in the command buffer, and decodes/dispatches
// records upon command buffer completion before completedHandlers execute.
@interface NMV2LogSession : NSObject

- (instancetype)initWithLogState:(NMV2LogState *)logState;

@property(readonly, strong) NMV2LogState *logState;
@property(readonly) BOOL hasBuffer;
@property(readonly) uint64_t gpuVa;
@property(readonly) uint32_t capacityBytes;
@property(readonly, strong, nullable) id bufferOwner;

// Attaches the shared GPU log BO and initializes its NmAirLogBufferHeader.
- (void)attachBufferOwner:(id)owner
                mappedPtr:(void *)mappedPtr
                    gpuVa:(uint64_t)gpuVa
            capacityBytes:(uint32_t)capacityBytes;

// Registers a serialized NMLT v1 shader log-site table and returns its 1-based shaderLogId.
- (uint32_t)registerShaderLogTable:(NSData *)logTableData;

// Decodes all GPU-written log records and dispatches them to logState (idempotent).
- (NSUInteger)flushAndDispatch;

@end

// Factory helper invoked by NMV2DeviceMethods -newLogStateWithDescriptor:error:.
id<MTLLogState> _Nullable nmv2_new_log_state(
    id<MTLDevice> device,
    MTLLogStateDescriptor * _Nullable descriptor,
    NSError * _Nullable * _Nullable error);

// Pure wire-format decoder & MSL/printf formatter (directly unit-testable on host).
NSString *nmv2_log_format_message(const char *fmt,
                                  size_t fmtLen,
                                  const uint8_t * _Nullable argDescs,
                                  uint32_t argCount,
                                  const uint32_t * _Nullable payloadWords,
                                  uint32_t payloadWordCount);

// Decodes a complete GPU shader log buffer against shaderLogId -> NMLT table map
// and dispatches every record to targetLogState. Returns number of dispatched records.
NSUInteger nmv2_log_state_decode_buffer(
    const void *bufferBytes,
    size_t bufferLength,
    NSDictionary<NSNumber *, NSData *> *shaderLogTables,
    NMV2LogState *targetLogState);

NS_ASSUME_NONNULL_END

#endif // NATIVEMETAL_NMV2_LOG_STATE_H
