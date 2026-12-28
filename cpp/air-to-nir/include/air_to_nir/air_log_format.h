/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* Shared binary wire format for MSL 3.2 Shader Logging (metal::os_log / MTLLogState).
 * Shared between cpp/air-to-nir (air_log.inc) and objc/NativeAdrenoMetalV2 (NMV2LogState.mm).
 * Pure C11/C++20/ObjC++ header with zero external dependencies. */
#ifndef NATIVE_METAL_AIR_LOG_FORMAT_H
#define NATIVE_METAL_AIR_LOG_FORMAT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NM_AIR_LOG_BUF_HEADER_BYTES   UINT32_C(16)
#define NM_AIR_LOG_RECORD_MAGIC       UINT32_C(0x4E4D4C47) /* 'NMLG' LE */
#define NM_AIR_LOG_RECORD_HDR_BYTES   UINT32_C(16)
#define NM_AIR_LOG_TABLE_MAGIC        UINT32_C(0x4E4D4C54) /* 'NMLT' LE */
#define NM_AIR_LOG_TABLE_VERSION      UINT32_C(1)
#define NM_AIR_LOG_VA_TABLE_OFFSET    UINT32_C(400) /* Byte offset inside __nm_buf_va_table (slot 31) */
#define NM_AIR_LOG_VA_TABLE_BYTES     UINT32_C(416)
#define NM_AIR_LOG_MAX_SITES          UINT32_C(4096)
#define NM_AIR_LOG_MAX_ARGS           UINT32_C(32)
#define NM_AIR_LOG_MAX_TABLE_BYTES    UINT32_C(1048576) /* 1 MiB safety cap */

/* GPU-side log ring/linear buffer header at byte offset 0 of the CB's shared log BO. */
typedef struct NmAirLogBufferHeader {
    uint32_t write_offset;   /* Atomic u32 cursor, initialized to NM_AIR_LOG_BUF_HEADER_BYTES (16) */
    uint32_t capacity_bytes; /* Total byte capacity of the log BO (>= 1024) */
    uint32_t min_log_level;  /* MTLLogLevel: 1=Debug, 2=Info, 3=Notice, 4=Error, 5=Fault */
    uint32_t dropped_count;  /* Atomic u32 count of records dropped when buffer fills */
} NmAirLogBufferHeader;

/* Per-record header written by GPU shaders at [old_off .. old_off + 16). */
typedef struct NmAirLogRecordHeader {
    uint32_t magic;          /* NM_AIR_LOG_RECORD_MAGIC */
    uint32_t record_bytes;   /* 16 + payload_dwords * 4 */
    uint32_t shader_log_id;  /* Unique per-shader table ID inside the command buffer */
    uint32_t level_and_site; /* (mtl_log_level << 16) | (site_id & 0xFFFF) */
} NmAirLogRecordHeader;

/* Argument encoding kind stored in serialized log-site table. */
typedef enum NmAirLogArgKind {
    NM_AIR_LOG_ARG_I32 = 1, /* 1 dword/comp (zero-extended from elem_bytes: 1, 2, or 4) */
    NM_AIR_LOG_ARG_I64 = 2, /* 2 dwords/comp LE (lo, hi) */
    NM_AIR_LOG_ARG_F32 = 3, /* 1 dword/comp IEEE-754 float32 */
    NM_AIR_LOG_ARG_F64 = 4, /* 2 dwords/comp LE IEEE-754 float64 bits */
    NM_AIR_LOG_ARG_F16 = 5, /* 1 dword/comp low 16 bits IEEE-754 float16 */
    NM_AIR_LOG_ARG_PTR = 6, /* 2 dwords LE 64-bit GPU virtual address */
} NmAirLogArgKind;

/* Site metadata flags. */
enum NmAirLogSiteFlags {
    NM_AIR_LOG_SITE_HAS_SUBSYSTEM = 1u << 0,
    NM_AIR_LOG_SITE_HAS_CATEGORY  = 1u << 1,
    NM_AIR_LOG_SITE_DISABLED      = 1u << 2,
};

/* Map Apple <os/log.h> os_log_type_t emitted in AIR to Metal MTLLogLevel (verified on Apple M4):
 *   OS_LOG_TYPE_DEBUG   (2)    -> MTLLogLevelDebug  (1)
 *   OS_LOG_TYPE_INFO    (1)    -> MTLLogLevelInfo   (2)
 *   OS_LOG_TYPE_DEFAULT (0)    -> MTLLogLevelNotice (3)
 *   OS_LOG_TYPE_ERROR   (0x10) -> MTLLogLevelError  (4)
 *   OS_LOG_TYPE_FAULT   (0x11) -> MTLLogLevelFault  (5)
 */
static inline uint32_t nm_air_os_log_type_to_mtl_level(uint32_t os_type) {
    switch (os_type) {
        case 2u:  return 1u; /* MTLLogLevelDebug */
        case 1u:  return 2u; /* MTLLogLevelInfo */
        case 0u:  return 3u; /* MTLLogLevelNotice */
        case 16u: return 4u; /* MTLLogLevelError */
        case 17u: return 5u; /* MTLLogLevelFault */
        default:  return 3u; /* MTLLogLevelNotice */
    }
}

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_METAL_AIR_LOG_FORMAT_H */
