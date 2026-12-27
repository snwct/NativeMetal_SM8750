// SPDX-License-Identifier: BSD-2-Clause-Patent
#ifndef NM_V2_IO_COMMAND_QUEUE_H
#define NM_V2_IO_COMMAND_QUEUE_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

NS_ASSUME_NONNULL_BEGIN

// Metal 3 Fast Resource Loading (MTLIOCommandQueue / MTLIOCommandBuffer / MTLIOFileHandle).
id<MTLIOCommandQueue> _Nullable nmv2_new_io_command_queue(
    id<MTLDevice> device,
    MTLIOCommandQueueDescriptor * _Nullable descriptor,
    NSError * _Nullable * _Nullable error);

id<MTLIOFileHandle> _Nullable nmv2_new_io_file_handle(
    id<MTLDevice> device,
    NSURL * _Nullable url,
    NSError * _Nullable * _Nullable error);

id<MTLIOFileHandle> _Nullable nmv2_new_io_compressed_file_handle(
    id<MTLDevice> device,
    NSURL * _Nullable url,
    MTLIOCompressionMethod compressionMethod,
    NSError * _Nullable * _Nullable error);

NS_ASSUME_NONNULL_END

#endif // NM_V2_IO_COMMAND_QUEUE_H
