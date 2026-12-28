// SPDX-License-Identifier: BSD-2-Clause-Patent
#ifndef NATIVEMETAL_NMV2_METAL4_COMPILER_H
#define NATIVEMETAL_NMV2_METAL4_COMPILER_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

NS_ASSUME_NONNULL_BEGIN

// ============================================================================
// Modular Metal 4 Explicit Compiler, Archive, Serializer, BinaryFunction (M4-3)
// Reuses existing NMV2 air-to-nir compilation, NMV2BinaryArchive (NMBA0001),
// NMV2FunctionLinking, and NMV2MeshPipeline without duplicating backend logic.
// ============================================================================

@interface NMV2Metal4BinaryFunction : NSObject <MTL4BinaryFunction>
- (instancetype)initWithFunction:(id<MTLFunction>)function
                            name:(nullable NSString *)name
                         options:(MTL4BinaryFunctionOptions)options;
- (id<MTLFunction>)nmv2UnderlyingFunction;
- (MTL4BinaryFunctionOptions)nmv2Options;
@end

@interface NMV2Metal4Archive : NSObject <MTL4Archive>
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                                    url:(NSURL *)url
                                  error:(NSError * _Nullable * _Nullable)error;
- (id<MTLBinaryArchive>)nmv2BinaryArchive;
@end

@interface NMV2Metal4PipelineDataSetSerializer : NSObject <MTL4PipelineDataSetSerializer>
- (instancetype)initWithDevice:(id<MTLDevice>)device
                    descriptor:(MTL4PipelineDataSetSerializerDescriptor *)descriptor;
- (void)nmv2RecordComputeDescriptor:(MTLComputePipelineDescriptor *)descriptor
                              label:(nullable NSString *)label;
- (void)nmv2RecordRenderDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                             label:(nullable NSString *)label;
- (void)nmv2RecordMeshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                           label:(nullable NSString *)label;
@end

@interface NMV2Metal4Compiler : NSObject <MTL4Compiler>
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             descriptor:(MTL4CompilerDescriptor *)descriptor
                                  error:(NSError * _Nullable * _Nullable)error;
@end

// Device factory entrypoints
id<MTL4Compiler> _Nullable nmv2_m4_new_compiler(
    id<MTLDevice> device,
    MTL4CompilerDescriptor * _Nullable descriptor,
    NSError * _Nullable * _Nullable error);

id<MTL4Archive> _Nullable nmv2_m4_new_archive_with_url(
    id<MTLDevice> device,
    NSURL * _Nullable url,
    NSError * _Nullable * _Nullable error);

id<MTL4PipelineDataSetSerializer> _Nullable nmv2_m4_new_pipeline_dataset_serializer(
    id<MTLDevice> device,
    MTL4PipelineDataSetSerializerDescriptor * _Nullable descriptor);

NS_ASSUME_NONNULL_END

#pragma clang diagnostic pop

#endif // NATIVEMETAL_NMV2_METAL4_COMPILER_H
