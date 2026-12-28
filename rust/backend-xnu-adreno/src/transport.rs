// SPDX-License-Identifier: BSD-2-Clause-Patent
//! XNU `AGXAccelerator` `0x4147` tunnel transport + macOS IOKit FFI + testable Mock transport.

use std::collections::BTreeMap;
use std::mem::size_of;

use native_metal_schema::{
    gpu_profile_for_chip_or_default, ADRENO740_CHIP_ID, ADRENO740_VA_SIZE, ADRENO740_VA_START,
    ADRENO830_CHIP_ID, GOP_SCANOUT_HEIGHT, GOP_SCANOUT_STRIDE_BYTES, GOP_SCANOUT_TOTAL_BYTES,
    GOP_SCANOUT_WIDTH,
};

use crate::abi::{
    access_flags, as_bytes, device_flags, display_hold_op, fence_page, manifest_flags, method,
    params_flags, status_page, NativeAdrenoAbiBoAlloc, NativeAdrenoAbiBoAllocReply,
    NativeAdrenoAbiBoCpuMap, NativeAdrenoAbiBoCpuMapReply, NativeAdrenoAbiBoCpuUnmap,
    NativeAdrenoAbiBoFree, NativeAdrenoAbiBoImport, NativeAdrenoAbiBoMap,
    NativeAdrenoAbiBoMapReply, NativeAdrenoAbiDeviceInfo, NativeAdrenoAbiDisplayHold,
    NativeAdrenoAbiDisplayHoldReply, NativeAdrenoAbiFencePage, NativeAdrenoAbiParams,
    NativeAdrenoAbiQueueReply, NativeAdrenoAbiStatus, NativeAdrenoAbiSubmit,
    NativeAdrenoAbiSubmitAccessLegacy, NativeAdrenoAbiSubmitManifest,
    NativeAdrenoAbiSubmitManifestFlexHdr, NativeAdrenoAbiSubmitReply,
    NativeAdrenoAbiSurfaceGenQuery, NativeAdrenoAbiSurfaceGenReply, NativeAdrenoAbiTimestamp,
    NativeAdrenoAbiWaitFence, NativeAdrenoSharedStatus, NgpMode,
    NATIVE_ADRENO_ABI_MAX_MANIFEST_ACCESSES, NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ACCESSES,
    NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_BUFFERS, NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ENTRIES,
    NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_WIRE_BYTES,
    NATIVE_ADRENO_ABI_MAX_MANIFEST_LEGACY_ACCESSES, NATIVE_ADRENO_ABI_VERSION,
    NATIVE_ADRENO_HANDOFF_BASE, NGP_BGRX8888, NGP_METHOD_MODE, NGP_VERSION,
};
use crate::XnuAdrenoError;

pub const NATIVE_ADRENO_PROBE_METHOD: u32 = 0xFFFF_FFFF;
pub const NATIVE_ADRENO_MAX_PROBE_SELECTOR: u32 = 256;
pub const NATIVE_ADRENO_MAILBOX_MEMORY_TYPE: u32 = 0xC0DE;
pub const NATIVE_ADRENO_MAILBOX_MAGIC: u32 = 0x4D41_494C; // "MAIL"
pub const NATIVE_ADRENO_MAILBOX_MAX_BYTES: usize = 0x700;

/// Probes selectors `0..256` to find the first selector admitted by the macOS sandbox
/// profile for `AGXAccelerator` (`NativeAdrenoPublish.cpp:1145-1159`, #179.3).
pub fn discover_tunnel_selector<F>(mut probe_fn: F) -> Option<u32>
where
    F: FnMut(u32) -> i32,
{
    for selector in 0..NATIVE_ADRENO_MAX_PROBE_SELECTOR {
        if probe_fn(selector) == 0 {
            return Some(selector);
        }
    }
    None
}

pub trait XnuAdrenoTransport: Send {
    /// Executes a tunneled `NativeAdrenoABI` v2 method (`magic = 'NTNL', method, input`)
    /// through an admitted `AGXAccelerator` `0x4147` selector (or `0xC0DE` mailbox fallback).
    fn call_tunnel(
        &mut self,
        abi_method: u32,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize, XnuAdrenoError>;

    /// Maps a BO's CPU view (`IOConnectMapMemory64` using token returned by `BoCpuMap`).
    fn map_cpu_view(&mut self, token: u32) -> Result<(*mut u8, usize), XnuAdrenoError>;

    /// Unmaps a previously mapped BO CPU view (`IOConnectUnmapMemory64`).
    fn unmap_cpu_view(&mut self, token: u32, addr: *mut u8) -> Result<(), XnuAdrenoError>;

    /// Returns whether this transport supports full-size `NativeAdrenoAbiSubmit` (3104 B).
    /// The single-page `0xC0DE` mailbox is capped at `0x700` (1792 B) and cannot submit IBs (`C2-P0.1`).
    fn supports_submit(&self) -> bool {
        true
    }

    /// Returns whether this transport speaks the direct IOKit selector ABI (`Sm8750Gpu`:
    /// selectors 1..17 without `'NTNL'` tunnel wrapper).
    fn is_direct_abi(&self) -> bool {
        false
    }

    /// Returns whether this transport speaks `Sm8750Gpu` `gpu_abi.h` v3 (`0x4133` or `0x41330002`,
    /// 16 KiB `GpuPage` and kernel-managed IOVA/surfaces).
    fn is_gpu_abi_v3(&self) -> bool {
        false
    }

    /// Returns the active `gpu_abi.h` protocol version:
    /// - `0`: legacy `0x4147` (Direct / Tunnel / Mailbox)
    /// - `1`: `0.15.0` `Sm8750Gpu` `gpu_abi.h` (`GpuOpenType = 0x4133`)
    /// - `2`: `1.0.0` `TurnipMetal` `gpu_abi.h` (`GpuOpenType = 0x41330002`, `GpuAbiVersion = 2`)
    fn gpu_abi_v3_version(&self) -> u32 {
        if self.is_gpu_abi_v3() { 1 } else { 0 }
    }

    /// Executes a `Sm8750Gpu` `gpu_abi.h` v3 method (`0..10`) directly via `IOConnectCallStructMethod`.
    fn call_v3(
        &mut self,
        abi_method: u32,
        _input: &[u8],
        _output: &mut [u8],
    ) -> Result<usize, XnuAdrenoError> {
        Err(XnuAdrenoError::UnsupportedMethod(abi_method))
    }

    /// Maps the read-only shared fence/status page (`NativeAdrenoStatusPageType = 'STAT'`) when
    /// advertised via `params_flags::STATUS_PAGE` (`M4.9 R2-1`).
    fn map_status_page(&mut self) -> Option<*const NativeAdrenoSharedStatus> {
        None
    }

    /// Unmaps a previously mapped shared status page.
    fn unmap_status_page(&mut self, _ptr: *const NativeAdrenoSharedStatus) {}

    /// Maps the read-only `Sm8750Gpu` retired-fence page (`NativeAdrenoFencePageType = 0x464E`, v2).
    fn map_fence_page(&mut self) -> Option<*const NativeAdrenoAbiFencePage> {
        None
    }

    /// Unmaps a previously mapped `Sm8750Gpu` retired-fence page.
    fn unmap_fence_page(&mut self, _ptr: *const NativeAdrenoAbiFencePage) {}
}

// ============================================================================
// Real macOS / XNU IOKit Transport (`AGXAccelerator` open type 0x4147)
// ============================================================================
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub mod iokit {
    use core::ptr::{read_volatile, write_volatile};
    use core::sync::atomic::{fence, Ordering};
    use std::time::Duration;

    use super::*;
    use crate::abi::{
        as_bytes, NativeAdrenoAbiWaitFence, NATIVE_ADRENO_PLUGIN_OPEN_TYPE,
        NATIVE_ADRENO_TUNNEL_MAGIC,
    };

    pub type KernReturn = i32;
    pub type IoReturn = i32;
    pub type MachPort = u32;
    pub type IoService = MachPort;
    pub type IoConnect = MachPort;
    pub type MachVmAddress = u64;
    pub type MachVmSize = u64;

    const KERN_SUCCESS: KernReturn = 0;
    const K_IO_MAP_ANYWHERE: u32 = 1;
    const K_IO_MAP_READ_ONLY: u32 = 0x0000_1000;

    /// Sentinel selector returned by `wait_fence_handle()` when speaking `Sm8750Gpu` Direct ABI
    /// (selectors `1..=17` dispatched directly without the 8-byte `'NTNL'` tunnel wrapper).
    pub const DIRECT_ABI_SELECTOR: u32 = u32::MAX;
    /// Sentinel selector returned by `wait_fence_handle()` when speaking `Sm8750Gpu` `gpu_abi.h`
    /// v3 (`GpuOpenType = 0x4133`, selectors `0..=9` with 16 KiB read-only `GpuPage`).
    pub const GPU_ABI_V3_SELECTOR: u32 = u32::MAX - 1;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MachTimebaseInfo {
        numer: u32,
        denom: u32,
    }

    unsafe extern "C" {
        fn mach_absolute_time() -> u64;
        fn mach_timebase_info(info: *mut MachTimebaseInfo) -> KernReturn;
    }

    #[inline]
    pub fn mach_now_abs() -> u64 {
        unsafe { mach_absolute_time() }
    }

    #[inline]
    fn mach_timebase() -> (u64, u64) {
        static TB: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
        *TB.get_or_init(|| {
            let mut info = MachTimebaseInfo { numer: 1, denom: 1 };
            let rc = unsafe { mach_timebase_info(&mut info) };
            if rc == KERN_SUCCESS && info.numer != 0 && info.denom != 0 {
                (u64::from(info.numer), u64::from(info.denom))
            } else {
                (125, 3) // 24 MHz Apple/SM8750 default
            }
        })
    }

    #[inline]
    pub fn abs_to_ns(ticks: u64) -> u64 {
        let (numer, denom) = mach_timebase();
        ((u128::from(ticks).saturating_mul(u128::from(numer))) / u128::from(denom)) as u64
    }

    #[inline]
    pub fn signed_abs_to_ns(ticks: i64) -> i64 {
        let (numer, denom) = mach_timebase();
        ((i128::from(ticks) * i128::from(numer)) / i128::from(denom)) as i64
    }

    #[inline]
    pub fn ns_to_abs(ns: u64) -> u64 {
        let (numer, denom) = mach_timebase();
        let prod = u128::from(ns).saturating_mul(u128::from(denom));
        let q = prod / u128::from(numer);
        u64::try_from(q).unwrap_or(u64::MAX)
    }

    #[inline]
    pub fn v3_timestamp_from_clock_zero(clock_zero: u64) -> u64 {
        let now = mach_now_abs();
        let elapsed_abs = now.wrapping_sub(clock_zero);
        crate::abi::v3::ns_to_gpu_ticks(abs_to_ns(elapsed_abs))
    }

    /// Executes a `Sm8750Gpu` `gpu_abi.h` v3 method (`0..10`) directly on `connect` without
    /// requiring `&mut IoKitAdrenoTransport`.
    pub fn call_v3_raw(
        connect: IoConnect,
        abi_method: u32,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize, XnuAdrenoError> {
        let expected_out = output.len();
        let mut out_len = expected_out;
        let in_ptr = if input.is_empty() {
            core::ptr::null()
        } else {
            input.as_ptr()
        };
        let (out_ptr, out_len_ptr) = if expected_out == 0 {
            (core::ptr::null_mut(), core::ptr::null_mut())
        } else {
            (output.as_mut_ptr(), &mut out_len as *mut usize)
        };
        let kr: IoReturn = unsafe {
            IOConnectCallStructMethod(
                connect,
                abi_method,
                in_ptr,
                input.len(),
                out_ptr,
                out_len_ptr,
            )
        };
        if kr != KERN_SUCCESS {
            return Err(XnuAdrenoError::IoKitError {
                method: abi_method,
                status: kr,
            });
        }
        if expected_out != 0 && out_len != expected_out {
            return Err(XnuAdrenoError::AbiMismatch("v3 ioctl output length mismatch"));
        }
        Ok(out_len)
    }

    /// Lock-free wait for a `gpu_abi.h` v3 Queue or Event timeline point using 0-trap `GpuPage`
    /// polling + short bounded spin (~20 us) + `GpuMethodWait` with `mach_absolute_time` deadline.
    pub fn wait_point_v3_raw(
        connect: IoConnect,
        handle: u64,
        page_ptr: usize,
        value_slot: u32,
        target_value: u64,
        timeout_ns: u64,
    ) -> Result<u64, XnuAdrenoError> {
        use core::sync::atomic::{AtomicU32, AtomicU64};
        use crate::abi::v3;

        const K_IORETURN_TIMEOUT: IoReturn = 0xe000_02d6u32 as IoReturn;
        const K_IORETURN_ABORTED: IoReturn = 0xe000_02ebu32 as IoReturn;
        const K_IORETURN_NOT_RESPONDING: IoReturn = 0xe000_02edu32 as IoReturn;

        let read_page = || -> Option<(bool, u64)> {
            if page_ptr == 0 || (value_slot as usize) >= v3::GPU_PAGE_SLOTS {
                return None;
            }
            let page = page_ptr as *const v3::GpuPage;
            unsafe {
                let lost = (&*(&(*page).lost as *const u32 as *const AtomicU32))
                    .load(Ordering::Acquire);
                let val = (&*(&(*page).slots[value_slot as usize] as *const u64 as *const AtomicU64))
                    .load(Ordering::Acquire);
                Some((lost != 0, val))
            }
        };

        if let Some((lost, val)) = read_page() {
            if val >= target_value {
                return Ok(val);
            }
            if lost {
                return Err(XnuAdrenoError::IoKitError {
                    method: v3::method::WAIT,
                    status: K_IORETURN_ABORTED,
                });
            }
            if timeout_ns == 0 {
                return Err(XnuAdrenoError::IoKitError {
                    method: v3::method::WAIT,
                    status: K_IORETURN_TIMEOUT,
                });
            }
        }

        let now = mach_now_abs();
        let deadline = if timeout_ns == u64::MAX {
            u64::MAX
        } else {
            now.saturating_add(ns_to_abs(timeout_ns))
        };

        // ~20 us spin before blocking in kernel (matches `userland/metal/backend/queue.cc`).
        if page_ptr != 0 && timeout_ns > 0 {
            let spin_until = deadline.min(now.saturating_add(ns_to_abs(20_000)));
            while mach_now_abs() < spin_until {
                if let Some((lost, val)) = read_page() {
                    if val >= target_value {
                        return Ok(val);
                    }
                    if lost {
                        return Err(XnuAdrenoError::IoKitError {
                            method: v3::method::WAIT,
                            status: K_IORETURN_ABORTED,
                        });
                    }
                }
                core::hint::spin_loop();
            }
        }

        let mut req_buf = [0u8; size_of::<v3::GpuWait>() + size_of::<v3::GpuPoint>()];
        let hdr = v3::GpuWait {
            deadline,
            count: 1,
            flags: 0,
        };
        let pt = v3::GpuPoint {
            handle,
            value: target_value,
        };
        req_buf[..16].copy_from_slice(as_bytes(&hdr));
        req_buf[16..32].copy_from_slice(as_bytes(&pt));

        loop {
            match call_v3_raw(connect, v3::method::WAIT, &req_buf, &mut []) {
                Ok(_) => {
                    let reached = read_page().map(|(_, v)| v).unwrap_or(target_value);
                    return Ok(reached.max(target_value));
                }
                Err(XnuAdrenoError::IoKitError {
                    status: K_IORETURN_TIMEOUT,
                    ..
                }) => {
                    if let Some((lost, val)) = read_page() {
                        if val >= target_value {
                            return Ok(val);
                        }
                        if lost {
                            return Err(XnuAdrenoError::IoKitError {
                                method: v3::method::WAIT,
                                status: K_IORETURN_ABORTED,
                            });
                        }
                    }
                    // Signal interruption returns Timeout early; loop until real deadline passes.
                    if deadline == u64::MAX || mach_now_abs() < deadline {
                        continue;
                    }
                    return Err(XnuAdrenoError::IoKitError {
                        method: v3::method::WAIT,
                        status: K_IORETURN_TIMEOUT,
                    });
                }
                Err(XnuAdrenoError::IoKitError {
                    status: K_IORETURN_ABORTED | K_IORETURN_NOT_RESPONDING,
                    ..
                }) => {
                    return Err(XnuAdrenoError::IoKitError {
                        method: v3::method::WAIT,
                        status: K_IORETURN_ABORTED,
                    });
                }
                Err(e) => return Err(e),
            }
        }
    }

    #[link(name = "IOKit", kind = "framework")]
    unsafe extern "C" {
        fn mach_task_self() -> MachPort;
        fn IOServiceOpen(
            service: IoService,
            owning_task: MachPort,
            open_type: u32,
            connect: *mut IoConnect,
        ) -> KernReturn;
        fn IOServiceClose(connect: IoConnect) -> KernReturn;
        fn IOConnectCallStructMethod(
            connection: IoConnect,
            selector: u32,
            input_struct: *const u8,
            input_struct_cnt: usize,
            output_struct: *mut u8,
            output_struct_cnt: *mut usize,
        ) -> KernReturn;
        fn IOConnectMapMemory64(
            connect: IoConnect,
            memory_type: u32,
            into_task: MachPort,
            at_address: *mut MachVmAddress,
            of_size: *mut MachVmSize,
            options: u32,
        ) -> KernReturn;
        fn IOConnectUnmapMemory64(
            connect: IoConnect,
            memory_type: u32,
            from_task: MachPort,
            at_address: MachVmAddress,
        ) -> KernReturn;
    }

    enum TransportChannel {
        GpuAbiV3 { abi_version: u32 },
        Tunnel { selector: u32 },
        Direct,
        Mailbox { base: *mut u32, seq: u32, poisoned: bool },
    }

    pub struct IoKitAdrenoTransport {
        connect: IoConnect,
        channel: TransportChannel,
    }

    // SAFETY: Exclusively owned behind `&mut self` (and `Mutex` in `NmV2Device`).
    unsafe impl Send for IoKitAdrenoTransport {}

    /// Executes an arbitrary `Tunnel`-mode ABI call directly on an IOKit `io_connect_t` without
    /// requiring `&mut IoKitAdrenoTransport` (used to run blocking `SUBMIT` / `SUBMIT_MANIFEST`
    /// ioctls outside `DeviceInner`'s mutex while serialized by a dedicated submit-ioctl mutex).
    pub fn call_tunnel_raw(
        connect: IoConnect,
        selector: u32,
        abi_method: u32,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize, XnuAdrenoError> {
        let mut out_len = output.len();
        let (out_ptr, out_len_ptr) = if out_len == 0 {
            (core::ptr::null_mut(), core::ptr::null_mut())
        } else {
            (output.as_mut_ptr(), &mut out_len as *mut usize)
        };
        if selector == DIRECT_ABI_SELECTOR {
            let in_ptr = if input.is_empty() {
                core::ptr::null()
            } else {
                input.as_ptr()
            };
            let kr: IoReturn = unsafe {
                IOConnectCallStructMethod(
                    connect,
                    abi_method,
                    in_ptr,
                    input.len(),
                    out_ptr,
                    out_len_ptr,
                )
            };
            if kr != KERN_SUCCESS {
                return Err(XnuAdrenoError::IoKitError {
                    method: abi_method,
                    status: kr,
                });
            }
            return Ok(out_len);
        }
        let total_len = 8 + input.len();
        let mut stack_buf = [0u8; 4096];
        let mut heap_buf: Vec<u8>;
        let send_slice: &[u8] = if total_len <= stack_buf.len() {
            stack_buf[0..4].copy_from_slice(&NATIVE_ADRENO_TUNNEL_MAGIC.to_le_bytes());
            stack_buf[4..8].copy_from_slice(&abi_method.to_le_bytes());
            if !input.is_empty() {
                stack_buf[8..total_len].copy_from_slice(input);
            }
            &stack_buf[..total_len]
        } else {
            heap_buf = Vec::with_capacity(total_len);
            heap_buf.extend_from_slice(&NATIVE_ADRENO_TUNNEL_MAGIC.to_le_bytes());
            heap_buf.extend_from_slice(&abi_method.to_le_bytes());
            heap_buf.extend_from_slice(input);
            &heap_buf
        };
        let kr: IoReturn = unsafe {
            IOConnectCallStructMethod(
                connect,
                selector,
                send_slice.as_ptr(),
                send_slice.len(),
                out_ptr,
                out_len_ptr,
            )
        };
        if kr != KERN_SUCCESS {
            return Err(XnuAdrenoError::IoKitError {
                method: abi_method,
                status: kr,
            });
        }
        Ok(out_len)
    }

    /// Unmaps a previously mapped BO CPU view directly on a `Tunnel`-mode IOKit connection
    /// without holding `DeviceInner`'s mutex (paired with unlocked `BO_CPU_UNMAP` / `BO_FREE`).
    /// Maps a BO CPU view (`IOConnectMapMemory64`) directly on a `Tunnel`-mode IOKit connection
    /// without requiring mutable access to the owning transport or holding `DeviceInner`.
    pub fn map_cpu_view_raw(
        connect: IoConnect,
        token: u32,
    ) -> Result<(*mut u8, usize), XnuAdrenoError> {
        let mut addr: MachVmAddress = 0;
        let mut size: MachVmSize = 0;
        let kr = unsafe {
            IOConnectMapMemory64(
                connect,
                token,
                mach_task_self(),
                &mut addr,
                &mut size,
                K_IO_MAP_ANYWHERE,
            )
        };
        if kr != KERN_SUCCESS || addr == 0 || size == 0 {
            return Err(XnuAdrenoError::IoKitError {
                method: method::BO_CPU_MAP,
                status: kr,
            });
        }
        Ok((addr as *mut u8, size as usize))
    }

    pub fn unmap_cpu_view_raw(
        connect: IoConnect,
        token: u32,
        addr: *mut u8,
    ) -> Result<(), XnuAdrenoError> {
        let kr = unsafe {
            IOConnectUnmapMemory64(connect, token, mach_task_self(), addr as MachVmAddress)
        };
        if kr != KERN_SUCCESS {
            return Err(XnuAdrenoError::IoKitError {
                method: method::BO_CPU_UNMAP,
                status: kr,
            });
        }
        Ok(())
    }

    /// Executes `NativeAdrenoMethodWaitFence` directly on a `Tunnel`-mode IOKit connection
    /// without requiring mutable access to the owning transport, matching `NativeAdrenoPublish.cpp:847`
    /// where `WAIT_FENCE` sleeps outside the kernel lock so other threads are never starved.
    pub fn wait_fence_tunnel_raw(
        connect: IoConnect,
        selector: u32,
        fence_value: u64,
        timeout_ns: u64,
    ) -> Result<(), XnuAdrenoError> {
        let req = NativeAdrenoAbiWaitFence {
            fence: fence_value,
            timeout_ns,
        };
        let req_bytes = as_bytes(&req);
        if selector == DIRECT_ABI_SELECTOR {
            let kr: IoReturn = unsafe {
                IOConnectCallStructMethod(
                    connect,
                    method::WAIT_FENCE,
                    req_bytes.as_ptr(),
                    req_bytes.len(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                )
            };
            if kr != KERN_SUCCESS {
                return Err(XnuAdrenoError::IoKitError {
                    method: method::WAIT_FENCE,
                    status: kr,
                });
            }
            return Ok(());
        }
        let mut buf = [0u8; 8 + core::mem::size_of::<NativeAdrenoAbiWaitFence>()];
        buf[0..4].copy_from_slice(&NATIVE_ADRENO_TUNNEL_MAGIC.to_le_bytes());
        buf[4..8].copy_from_slice(&method::WAIT_FENCE.to_le_bytes());
        buf[8..8 + req_bytes.len()].copy_from_slice(req_bytes);
        let kr: IoReturn = unsafe {
            IOConnectCallStructMethod(
                connect,
                selector,
                buf.as_ptr(),
                buf.len(),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
            )
        };
        if kr != KERN_SUCCESS {
            return Err(XnuAdrenoError::IoKitError {
                method: method::WAIT_FENCE,
                status: kr,
            });
        }
        Ok(())
    }

    pub fn poll_status_tunnel_raw(
        connect: IoConnect,
        selector: u32,
    ) -> Result<crate::abi::NativeAdrenoAbiStatus, XnuAdrenoError> {
        let mut st = crate::abi::NativeAdrenoAbiStatus::default();
        let out_bytes = unsafe {
            core::slice::from_raw_parts_mut(
                (&mut st as *mut crate::abi::NativeAdrenoAbiStatus).cast::<u8>(),
                core::mem::size_of::<crate::abi::NativeAdrenoAbiStatus>(),
            )
        };
        call_tunnel_raw(connect, selector, method::GET_STATUS, &[], out_bytes)?;
        Ok(st)
    }

    /// Executes `Sm8750Gpu` selector 17 `DisplayHold` directly without holding any device mutex,
    /// eliminating lock inversion between WindowServer's frame-commit thread (`TAKE`) and the
    /// async RT submit thread (`END`). Strictly rejects non-Direct ABI transports so A740/A750
    /// selector 17 (`SET_PRIORITY`) can never be invoked through this path.
    pub fn display_hold_tunnel_raw(
        connect: IoConnect,
        selector: u32,
        op: u32,
        ticket: u64,
    ) -> Result<u64, XnuAdrenoError> {
        if selector != DIRECT_ABI_SELECTOR {
            return Err(XnuAdrenoError::UnsupportedMethod(method::DISPLAY_HOLD));
        }
        let req = crate::abi::NativeAdrenoAbiDisplayHold {
            ticket,
            op,
            reserved: 0,
        };
        let mut rep = crate::abi::NativeAdrenoAbiDisplayHoldReply::default();
        call_tunnel_raw(
            connect,
            DIRECT_ABI_SELECTOR,
            method::DISPLAY_HOLD,
            as_bytes(&req),
            crate::abi::as_bytes_mut(&mut rep),
        )?;
        Ok(rep.ticket)
    }

    impl IoKitAdrenoTransport {
        /// Opens an `AGXAccelerator` user client:
        /// 1. First probes `Sm8750Gpu` `gpu_abi.h` v3 (`GpuOpenType = 0x4133`, `GpuMethodInfo`).
        /// 2. Falls back to `0x4147` (`'AG'`) Direct ABI v2 -> `'NTNL'` Tunnel -> `0xC0DE` Mailbox
        ///    for full backwards compatibility with `0.14.1` `Sm8750Gpu` and `UniXNU/Adreno740`.
        pub fn open(accelerator_service: IoService) -> Result<Self, XnuAdrenoError> {
            if accelerator_service == 0 {
                return Err(XnuAdrenoError::InvalidArgument("null accelerator io_service_t"));
            }

            // 1. Try `gpu_abi.h` v2 (`GpuOpenType = 0x41330002`, 1.0.0+) first, then fall back
            //    to 0.15.0 `gpu_abi.h` (`GpuOpenType = 0x4133`).
            for &(open_type, abi_version) in &[
                (crate::abi::v3::GPU_OPEN_TYPE_V2, crate::abi::v3::GPU_ABI_VERSION_V2),
                (crate::abi::v3::GPU_OPEN_TYPE, 1u32),
            ] {
                let mut v3_connect: IoConnect = 0;
                let v3_open_kr = unsafe {
                    IOServiceOpen(
                        accelerator_service,
                        mach_task_self(),
                        open_type,
                        &mut v3_connect,
                    )
                };
                if v3_open_kr == KERN_SUCCESS && v3_connect != 0 {
                    let mut info = crate::abi::v3::GpuInfo::default();
                    let mut info_len = size_of::<crate::abi::v3::GpuInfo>();
                    let ikr = unsafe {
                        IOConnectCallStructMethod(
                            v3_connect,
                            crate::abi::v3::method::INFO,
                            core::ptr::null(),
                            0,
                            (&mut info as *mut crate::abi::v3::GpuInfo).cast::<u8>(),
                            &mut info_len,
                        )
                    };
                    if ikr == KERN_SUCCESS
                        && info_len == size_of::<crate::abi::v3::GpuInfo>()
                        && info.page != 0
                        && info.chip_id != 0
                    {
                        return Ok(Self {
                            connect: v3_connect,
                            channel: TransportChannel::GpuAbiV3 { abi_version },
                        });
                    }
                    unsafe {
                        let _ = IOServiceClose(v3_connect);
                    }
                }
            }

            // 2. Fall back to ABI v2 (`0x4147` `'AG'`).
            let mut connect: IoConnect = 0;
            let kr = unsafe {
                IOServiceOpen(
                    accelerator_service,
                    mach_task_self(),
                    NATIVE_ADRENO_PLUGIN_OPEN_TYPE,
                    &mut connect,
                )
            };
            if kr != KERN_SUCCESS || connect == 0 {
                return Err(XnuAdrenoError::IoKitError { method: 0, status: kr });
            }

            // Probe Sm8750Gpu direct IOKit ABI FIRST (selector 1 = QUERY, 0B in -> 24B
            // NativeAdrenoAbiParams with abi_version == 2). This avoids 256 rejected selector
            // probes on every macOS process launch on Adreno 830 / Sm8750Gpu while remaining a
            // harmless rejected call on A740/A750 'NTNL' tunnel drivers.
            let mut direct_params = NativeAdrenoAbiParams::default();
            let mut direct_len = size_of::<NativeAdrenoAbiParams>();
            let dkr: IoReturn = unsafe {
                IOConnectCallStructMethod(
                    connect,
                    method::QUERY,
                    core::ptr::null(),
                    0,
                    (&mut direct_params as *mut NativeAdrenoAbiParams).cast::<u8>(),
                    &mut direct_len,
                )
            };
            if dkr == KERN_SUCCESS
                && direct_len == size_of::<NativeAdrenoAbiParams>()
                && direct_params.abi_version == NATIVE_ADRENO_ABI_VERSION
            {
                return Ok(Self {
                    connect,
                    channel: TransportChannel::Direct,
                });
            }

            let mut probe_hdr = [0u8; 8];
            probe_hdr[0..4].copy_from_slice(&NATIVE_ADRENO_TUNNEL_MAGIC.to_le_bytes());
            probe_hdr[4..8].copy_from_slice(&NATIVE_ADRENO_PROBE_METHOD.to_le_bytes());

            let mut last_kr: IoReturn = dkr;
            if let Some(selector) = discover_tunnel_selector(|s| {
                let st = unsafe {
                    IOConnectCallStructMethod(
                        connect,
                        s,
                        probe_hdr.as_ptr(),
                        probe_hdr.len(),
                        core::ptr::null_mut(),
                        core::ptr::null_mut(),
                    )
                };
                last_kr = st;
                st
            }) {
                return Ok(Self {
                    connect,
                    channel: TransportChannel::Tunnel { selector },
                });
            }

            // No selector in 0..256 admitted by sandbox: try `0xC0DE` mailbox fallback
            // (`NativeAdrenoUserTest.h:83-88`).
            let mut addr: MachVmAddress = 0;
            let mut length: MachVmSize = 0;
            let mkr = unsafe {
                IOConnectMapMemory64(
                    connect,
                    NATIVE_ADRENO_MAILBOX_MEMORY_TYPE,
                    mach_task_self(),
                    &mut addr,
                    &mut length,
                    K_IO_MAP_ANYWHERE,
                )
            };
            if mkr == KERN_SUCCESS && addr != 0 && length >= 4096 {
                let base = addr as *mut u32;
                let magic = unsafe { read_volatile(base) };
                if magic == NATIVE_ADRENO_MAILBOX_MAGIC {
                    return Ok(Self {
                        connect,
                        channel: TransportChannel::Mailbox {
                            base,
                            seq: 0,
                            poisoned: false,
                        },
                    });
                }
                unsafe {
                    let _ = IOConnectUnmapMemory64(
                        connect,
                        NATIVE_ADRENO_MAILBOX_MEMORY_TYPE,
                        mach_task_self(),
                        addr,
                    );
                }
            }

            unsafe {
                let _ = IOServiceClose(connect);
            }
            Err(XnuAdrenoError::IoKitError {
                method: NATIVE_ADRENO_PROBE_METHOD,
                status: if mkr != KERN_SUCCESS { mkr } else { last_kr },
            })
        }

        pub const fn raw_connect(&self) -> IoConnect {
            self.connect
        }

        /// Returns `(connect, selector)` if running over `gpu_abi.h` v3 (`GPU_ABI_V3_SELECTOR`),
        /// sandbox-admitted tunnel, or Sm8750Gpu Direct ABI (`DIRECT_ABI_SELECTOR`) allowing
        /// lock-free waits/submits, or `None` for the single-page `0xC0DE` mailbox.
        pub const fn wait_fence_handle(&self) -> Option<(IoConnect, u32)> {
            match self.channel {
                TransportChannel::GpuAbiV3 { .. } => Some((self.connect, GPU_ABI_V3_SELECTOR)),
                TransportChannel::Tunnel { selector } => Some((self.connect, selector)),
                TransportChannel::Direct => Some((self.connect, DIRECT_ABI_SELECTOR)),
                TransportChannel::Mailbox { .. } => None,
            }
        }

        pub const fn is_gpu_abi_v3(&self) -> bool {
            matches!(self.channel, TransportChannel::GpuAbiV3 { .. })
        }

        pub const fn gpu_abi_v3_version(&self) -> u32 {
            match self.channel {
                TransportChannel::GpuAbiV3 { abi_version } => abi_version,
                _ => 0,
            }
        }

        pub const fn is_direct(&self) -> bool {
            matches!(self.channel, TransportChannel::Direct)
        }

        pub const fn is_mailbox(&self) -> bool {
            matches!(self.channel, TransportChannel::Mailbox { .. })
        }

        fn call_mailbox(
            base: *mut u32,
            seq_slot: &mut u32,
            poisoned: &mut bool,
            abi_method: u32,
            input: &[u8],
            output: &mut [u8],
        ) -> Result<usize, XnuAdrenoError> {
            // P1-2: Once a mailbox RPC times out, nativeAdrenoMailboxPoller may still complete
            // the stale request asynchronously and overwrite the shared page. Poison the channel
            // permanently so subsequent RPCs never read torn or mismatched replies.
            if *poisoned {
                return Err(XnuAdrenoError::IoKitError {
                    method: abi_method,
                    status: -2,
                });
            }
            if input.len() > NATIVE_ADRENO_MAILBOX_MAX_BYTES
                || output.len() > NATIVE_ADRENO_MAILBOX_MAX_BYTES
            {
                return Err(XnuAdrenoError::InvalidArgument(
                    "mailbox payload exceeds 0x700 bytes",
                ));
            }
            unsafe {
                if !input.is_empty() {
                    let in_dst = base.add(0x10).cast::<u8>();
                    core::ptr::copy_nonoverlapping(input.as_ptr(), in_dst, input.len());
                }
                write_volatile(base.add(3), abi_method);
                write_volatile(base.add(5), input.len() as u32);
                write_volatile(base.add(6), output.len() as u32);
                fence(Ordering::SeqCst);
                let next_seq = seq_slot.wrapping_add(1);
                *seq_slot = if next_seq == 0 { 1 } else { next_seq };
                let seq = *seq_slot;
                write_volatile(base.add(1), seq);
                fence(Ordering::SeqCst);

                let mut done = false;
                for _ in 0..6000 {
                    if read_volatile(base.add(2)) == seq {
                        done = true;
                        break;
                    }
                    std::thread::sleep(Duration::from_micros(500));
                }
                if !done {
                    *poisoned = true;
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: -2,
                    });
                }
                fence(Ordering::SeqCst);
                let status = read_volatile(base.add(4)) as i32;
                if status != 0 {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status,
                    });
                }
                if !output.is_empty() {
                    let out_src = base.add(0x200).cast::<u8>();
                    core::ptr::copy_nonoverlapping(out_src, output.as_mut_ptr(), output.len());
                }
            }
            Ok(output.len())
        }
    }

    impl Drop for IoKitAdrenoTransport {
        fn drop(&mut self) {
            if self.connect != 0 {
                if let TransportChannel::Mailbox { base, .. } = self.channel {
                    if !base.is_null() {
                        unsafe {
                            let _ = IOConnectUnmapMemory64(
                                self.connect,
                                NATIVE_ADRENO_MAILBOX_MEMORY_TYPE,
                                mach_task_self(),
                                base as MachVmAddress,
                            );
                        }
                    }
                }
                unsafe {
                    let _ = IOServiceClose(self.connect);
                }
                self.connect = 0;
            }
        }
    }

    impl XnuAdrenoTransport for IoKitAdrenoTransport {
        fn supports_submit(&self) -> bool {
            !self.is_mailbox()
        }

        fn is_direct_abi(&self) -> bool {
            self.is_direct()
        }

        fn is_gpu_abi_v3(&self) -> bool {
            self.is_gpu_abi_v3()
        }

        fn gpu_abi_v3_version(&self) -> u32 {
            self.gpu_abi_v3_version()
        }

        fn call_v3(
            &mut self,
            abi_method: u32,
            input: &[u8],
            output: &mut [u8],
        ) -> Result<usize, XnuAdrenoError> {
            match self.channel {
                TransportChannel::GpuAbiV3 { .. } => call_v3_raw(self.connect, abi_method, input, output),
                _ => Err(XnuAdrenoError::UnsupportedMethod(abi_method)),
            }
        }

        fn call_tunnel(
            &mut self,
            abi_method: u32,
            input: &[u8],
            output: &mut [u8],
        ) -> Result<usize, XnuAdrenoError> {
            match &mut self.channel {
                TransportChannel::GpuAbiV3 { .. } => Err(XnuAdrenoError::UnsupportedMethod(abi_method)),
                TransportChannel::Mailbox { base, seq, poisoned } => {
                    Self::call_mailbox(*base, seq, poisoned, abi_method, input, output)
                }
                TransportChannel::Direct => {
                    call_tunnel_raw(self.connect, DIRECT_ABI_SELECTOR, abi_method, input, output)
                }
                TransportChannel::Tunnel { selector } => {
                    call_tunnel_raw(self.connect, *selector, abi_method, input, output)
                }
            }
        }

        fn map_cpu_view(&mut self, token: u32) -> Result<(*mut u8, usize), XnuAdrenoError> {
            let mut addr: MachVmAddress = 0;
            let mut size: MachVmSize = 0;
            let kr = unsafe {
                IOConnectMapMemory64(
                    self.connect,
                    token,
                    mach_task_self(),
                    &mut addr,
                    &mut size,
                    K_IO_MAP_ANYWHERE,
                )
            };
            if kr != KERN_SUCCESS || addr == 0 || size == 0 {
                return Err(XnuAdrenoError::IoKitError {
                    method: method::BO_CPU_MAP,
                    status: kr,
                });
            }
            Ok((addr as *mut u8, size as usize))
        }

        fn unmap_cpu_view(&mut self, token: u32, addr: *mut u8) -> Result<(), XnuAdrenoError> {
            let kr = unsafe {
                IOConnectUnmapMemory64(self.connect, token, mach_task_self(), addr as MachVmAddress)
            };
            if kr != KERN_SUCCESS {
                return Err(XnuAdrenoError::IoKitError {
                    method: method::BO_CPU_UNMAP,
                    status: kr,
                });
            }
            Ok(())
        }

        fn map_status_page(&mut self) -> Option<*const NativeAdrenoSharedStatus> {
            let mut addr: MachVmAddress = 0;
            let mut size: MachVmSize = 0;
            let kr = unsafe {
                IOConnectMapMemory64(
                    self.connect,
                    status_page::MEMORY_TYPE,
                    mach_task_self(),
                    &mut addr,
                    &mut size,
                    K_IO_MAP_ANYWHERE,
                )
            };
            if kr != KERN_SUCCESS || addr == 0 {
                return None;
            }
            if (size as usize) < size_of::<NativeAdrenoSharedStatus>() {
                unsafe {
                    let _ = IOConnectUnmapMemory64(
                        self.connect,
                        status_page::MEMORY_TYPE,
                        mach_task_self(),
                        addr,
                    );
                }
                return None;
            }
            let ptr = addr as *const NativeAdrenoSharedStatus;
            let (magic, version) = unsafe {
                (
                    core::ptr::read_volatile(&(*ptr).magic),
                    core::ptr::read_volatile(&(*ptr).version),
                )
            };
            if magic != status_page::MAGIC || version != status_page::VERSION {
                unsafe {
                    let _ = IOConnectUnmapMemory64(
                        self.connect,
                        status_page::MEMORY_TYPE,
                        mach_task_self(),
                        addr,
                    );
                }
                return None;
            }
            Some(ptr)
        }

        fn unmap_status_page(&mut self, ptr: *const NativeAdrenoSharedStatus) {
            if !ptr.is_null() && self.connect != 0 {
                unsafe {
                    let _ = IOConnectUnmapMemory64(
                        self.connect,
                        status_page::MEMORY_TYPE,
                        mach_task_self(),
                        ptr as MachVmAddress,
                    );
                }
            }
        }

        fn map_fence_page(&mut self) -> Option<*const NativeAdrenoAbiFencePage> {
            let mut addr: MachVmAddress = 0;
            let mut size: MachVmSize = 0;
            let kr = unsafe {
                IOConnectMapMemory64(
                    self.connect,
                    fence_page::MEMORY_TYPE,
                    mach_task_self(),
                    &mut addr,
                    &mut size,
                    K_IO_MAP_ANYWHERE | K_IO_MAP_READ_ONLY,
                )
            };
            if kr != KERN_SUCCESS || addr == 0 {
                return None;
            }
            if (size as usize) < size_of::<NativeAdrenoAbiFencePage>() {
                unsafe {
                    let _ = IOConnectUnmapMemory64(
                        self.connect,
                        fence_page::MEMORY_TYPE,
                        mach_task_self(),
                        addr,
                    );
                }
                return None;
            }
            let ptr = addr as *const NativeAdrenoAbiFencePage;
            let (magic, version) = unsafe {
                let m = &*(&(*ptr).magic as *const u32 as *const core::sync::atomic::AtomicU32);
                let v = &*(&(*ptr).version as *const u32 as *const core::sync::atomic::AtomicU32);
                (m.load(Ordering::Acquire), v.load(Ordering::Acquire))
            };
            if magic != fence_page::MAGIC || version != fence_page::VERSION {
                unsafe {
                    let _ = IOConnectUnmapMemory64(
                        self.connect,
                        fence_page::MEMORY_TYPE,
                        mach_task_self(),
                        addr,
                    );
                }
                return None;
            }
            Some(ptr)
        }

        fn unmap_fence_page(&mut self, ptr: *const NativeAdrenoAbiFencePage) {
            if !ptr.is_null() && self.connect != 0 {
                unsafe {
                    let _ = IOConnectUnmapMemory64(
                        self.connect,
                        fence_page::MEMORY_TYPE,
                        mach_task_self(),
                        ptr as MachVmAddress,
                    );
                }
            }
        }
    }
}

// ============================================================================
// Deterministic In-Memory Mock Transport for Offline Host/CI Verification
// ============================================================================
#[derive(Debug)]
struct MockKernelBo {
    bytes: usize,
    iova: Option<u64>,
    imported_ptr: Option<*mut u8>,
    mapped_permissions: u32,
    backing: Vec<u8>,
    cpu_token: Option<u32>,
}

// SAFETY: Used strictly under `&mut self` in single-owner tests.
unsafe impl Send for MockKernelBo {}

pub struct MockXnuTransport {
    pub params_flags: u32,
    pub direct_abi: bool,
    pub gpu_abi_v3: bool,
    pub device_flags_override: Option<u32>,
    pub chip_id_override: Option<u32>,
    pub va_size_override: Option<u64>,
    pub fail_method: Option<u32>,
    /// Return `kIOReturnBusy` (`0xe000_02d5`) for the next N submit calls to test busy retry backoff.
    pub fail_submit_busy_count: u32,
    pub submit_busy_rejections: u32,
    pub fail_map_cpu_view: bool,
    /// When true, mirrors UniXNU `NativeAdrenoVm::preflight` (`aliasClass` check): rejects
    /// `BO_MAP` with `kIOReturnBadArgument` (`-536_870_206`) if another live imported BO covers
    /// overlapping host addresses with different `permissions & WRITE` (RO coherent vs RW non-coherent).
    pub enforce_import_alias_class: bool,
    pub last_mapped_permissions: Option<u32>,
    pub last_mapped_writeback: Option<u32>,
    pub last_mapped_shareability: Option<u32>,
    pub last_mapped_reserved: Option<u32>,
    /// Simulate kernel rejecting WB-IS coherent RW import (e.g. owner_uncached_ WC surface / boot-arg off).
    pub reject_rw_coherent_map: bool,
    /// Simulate kernel `entry->memory.ownerUncached()` (all pages verified VM_MEM_NOT_CACHEABLE / WC).
    pub mock_import_is_uncached: bool,
    pub faults: u64,
    pub suspends: u64,
    next_handle: u64,
    next_token: u32,
    next_queue: u64,
    next_fence: u64,
    timestamp_ticks: u64,
    bos: BTreeMap<u64, MockKernelBo>,
    tokens: BTreeMap<u32, u64>,
    pub submitted_ib_count: usize,
    pub submitted_words_total: usize,
    pub last_priority: Option<(u32, u32)>,
    pub get_status_calls: u64,
    pub wait_fence_calls: u64,
    pub manifest_submit_calls: u64,
    /// Method 21 calls that reached the kernel, and those it accepted.
    pub manifest_flex_attempts: u64,
    pub manifest_flex_submit_calls: u64,
    /// Bytes of the last accepted Method 21 record.
    pub last_flex_wire_bytes: usize,
    /// Refuse Method 21 with `kIOReturnUnsupported` although `params_flags` advertises it.
    pub reject_manifest_flex: bool,
    pub last_manifest_flags: u32,
    pub last_manifest_accesses: Vec<(u64, u32, u32, u64)>,
    pub last_submitted_buffers: Vec<crate::abi::NativeAdrenoAbiSubmitBuffer>,
    pub status_page_box: Box<NativeAdrenoSharedStatus>,
    pub auto_retire_status_page: bool,
    pub fence_page_box: Box<NativeAdrenoAbiFencePage>,
    pub auto_retire_fence_page: bool,
    pub display_hold_calls: Vec<(u64, u32)>,
    next_display_hold_ticket: u64,
    // ---- Sm8750Gpu `gpu_abi.h` v3 (`0x4133`) mock state ----
    pub v3_page_box: Box<crate::abi::v3::GpuPage>,
    pub v3_auto_retire: bool,
    pub v3_fail_method: Option<u32>,
    pub v3_fail_submit_no_resources_count: u32,
    pub v3_submit_calls: u64,
    pub v3_wait_calls: u64,
    pub v3_close_calls: u64,
    pub v3_budget_bytes: u64,
    pub v3_last_ibs: Vec<crate::abi::v3::GpuIb>,
    pub v3_last_surface_uses: Vec<crate::abi::v3::GpuSurfaceUse>,
    pub v3_last_waits: Vec<crate::abi::v3::GpuPoint>,
    pub v3_last_signals: Vec<crate::abi::v3::GpuPoint>,
    v3_next_iova: u64,
    v3_next_slot: u32,
    v3_next_port: u32,
    /// queue_handle -> (value_slot, fault_slot, submitted_count)
    v3_queues: BTreeMap<u64, (u32, u32, u64)>,
    /// event_handle -> (value_slot, current_value)
    v3_events: BTreeMap<u64, (u32, u64)>,
    /// exported mach port name -> event_handle
    v3_exported_ports: BTreeMap<u32, u64>,
    /// bo_handle -> current GpuBoStateValue (Keep/Volatile/Empty)
    v3_bo_states: BTreeMap<u64, u32>,
    /// bo_handle -> iosurface_id (only for GpuBoSurface handles)
    v3_surface_bos: BTreeMap<u64, u32>,
    /// iosurface_id -> (alloc_size, sub_page_offset)
    v3_registered_surfaces: BTreeMap<u32, (u64, u64)>,
    /// Sparse BO handles created with `v3::bo_flags::SPARSE`
    v3_sparse_bos: BTreeMap<u64, u64>,
    /// Recorded `BO_SPARSE_BIND` calls (0x4133): (dst_bo, ops)
    pub v3_sparse_binds: Vec<(u64, Vec<crate::abi::v3::GpuSparseBindOp>)>,
    /// Active `gpu_abi.h` protocol version (`0` = off, `1` = 0x4133, `2` = 0x41330002).
    pub gpu_abi_v3_version: u32,
    /// Recorded `GpuMethodBind` calls (0x41330002): (queue, dst_bo, memory_bo, ranges).
    pub v3_v2_binds: Vec<(u64, u64, u64, Vec<crate::abi::v3::GpuBindRange>)>,
}

impl Default for MockXnuTransport {
    fn default() -> Self {
        let sp = Box::new(NativeAdrenoSharedStatus {
            magic: status_page::MAGIC,
            version: status_page::VERSION,
            seq: 2,
            flags: status_page::FLAG_IRQ_RETIRE,
            submitted: 0,
            global_retired: 0,
            ring_retired: [0, 0],
            fault_epoch: 0,
            suspends: 0,
            recovery_epoch: 0,
            reserved: [0; 5],
        });
        let fp = Box::new(NativeAdrenoAbiFencePage {
            magic: fence_page::MAGIC,
            version: fence_page::VERSION,
            retired: 0,
            flags: 0,
            epoch: 1,
            reserved: 0,
        });
        let v3_page = Box::new(crate::abi::v3::GpuPage {
            lost: 0,
            zero: 0,
            clock_zero: 1_000_000,
            reserved: [0; 6],
            slots: [0; crate::abi::v3::GPU_PAGE_SLOTS],
        });
        Self {
            params_flags: params_flags::HOST_IMPORT | params_flags::OWNED_COHERENT,
            direct_abi: false,
            gpu_abi_v3: false,
            device_flags_override: None,
            chip_id_override: None,
            va_size_override: None,
            fail_method: None,
            fail_submit_busy_count: 0,
            submit_busy_rejections: 0,
            fail_map_cpu_view: false,
            enforce_import_alias_class: false,
            last_mapped_permissions: None,
            last_mapped_writeback: None,
            last_mapped_shareability: None,
            last_mapped_reserved: None,
            reject_rw_coherent_map: false,
            mock_import_is_uncached: false,
            faults: 0,
            suspends: 0,
            next_handle: 1,
            next_token: 100,
            next_queue: 1,
            next_fence: 1,
            timestamp_ticks: 19_200_000,
            bos: BTreeMap::new(),
            tokens: BTreeMap::new(),
            submitted_ib_count: 0,
            submitted_words_total: 0,
            last_priority: None,
            get_status_calls: 0,
            wait_fence_calls: 0,
            manifest_submit_calls: 0,
            manifest_flex_attempts: 0,
            manifest_flex_submit_calls: 0,
            last_flex_wire_bytes: 0,
            reject_manifest_flex: false,
            last_manifest_flags: 0,
            last_manifest_accesses: Vec::new(),
            last_submitted_buffers: Vec::new(),
            status_page_box: sp,
            auto_retire_status_page: true,
            fence_page_box: fp,
            auto_retire_fence_page: true,
            display_hold_calls: Vec::new(),
            next_display_hold_ticket: 1,
            v3_page_box: v3_page,
            v3_auto_retire: true,
            v3_fail_method: None,
            v3_fail_submit_no_resources_count: 0,
            v3_submit_calls: 0,
            v3_wait_calls: 0,
            v3_close_calls: 0,
            v3_budget_bytes: 8u64 << 30,
            v3_last_ibs: Vec::new(),
            v3_last_surface_uses: Vec::new(),
            v3_last_waits: Vec::new(),
            v3_last_signals: Vec::new(),
            v3_next_iova: 0x0001_0000_0000,
            v3_next_slot: 0,
            v3_next_port: 0x7001,
            v3_queues: BTreeMap::new(),
            v3_events: BTreeMap::new(),
            v3_exported_ports: BTreeMap::new(),
            v3_bo_states: BTreeMap::new(),
            v3_surface_bos: BTreeMap::new(),
            v3_registered_surfaces: BTreeMap::new(),
            v3_sparse_bos: BTreeMap::new(),
            v3_sparse_binds: Vec::new(),
            gpu_abi_v3_version: 0,
            v3_v2_binds: Vec::new(),
        }
    }
}

impl MockXnuTransport {
    /// Constructs a mock transport mirroring real `Sm8750Gpu` (Adreno 830 / OPD2413):
    /// direct IOKit selectors `1..=17`, `chip_id = 0x44050001`, `params.flags = HOST_IMPORT | GPU_PRIVATE`,
    /// `device_flags = CLIENT_IOVA`, and read-only `'FN'` retired-fence page v2.
    pub fn new_sm8750_direct() -> Self {
        let mut tr = Self::default();
        tr.direct_abi = true;
        tr.chip_id_override = Some(ADRENO830_CHIP_ID);
        tr.params_flags = params_flags::HOST_IMPORT | params_flags::GPU_PRIVATE;
        tr.device_flags_override = Some(device_flags::CLIENT_IOVA);
        tr
    }

    /// Constructs a mock transport mirroring real `Sm8750Gpu` 0.15.0 `gpu_abi.h`
    /// (`GpuOpenType = 0x4133`, 16 KiB `GpuPage`, kernel-managed IOVA & `GpuBoSurface`).
    pub fn new_sm8750_gpu_abi_v3() -> Self {
        let mut tr = Self::default();
        tr.gpu_abi_v3 = true;
        tr.gpu_abi_v3_version = 1;
        tr.chip_id_override = Some(ADRENO830_CHIP_ID);
        tr
    }

    /// Constructs a mock transport mirroring `1.0.0` `TurnipMetal` `gpu_abi.h` (`GpuAbiVersion = 2`,
    /// `GpuOpenType = 0x41330002`, queue-ordered `GpuMethodBind` selector 12, `GpuIbBegins`, `cores`).
    pub fn new_sm8750_gpu_abi_v3_v2() -> Self {
        let mut tr = Self::default();
        tr.gpu_abi_v3 = true;
        tr.gpu_abi_v3_version = crate::abi::v3::GPU_ABI_VERSION_V2;
        tr.chip_id_override = Some(ADRENO830_CHIP_ID);
        tr
    }

    pub fn register_mock_v3_surface(&mut self, surface_id: u32, alloc_bytes: u64, sub_page_offset: u64) {
        self.v3_registered_surfaces
            .insert(surface_id, (alloc_bytes, sub_page_offset));
    }

    pub fn set_mock_v3_lost(&mut self, lost: bool) {
        self.v3_page_box.lost = u32::from(lost);
    }

    pub fn advance_mock_v3_queue(&mut self, queue_handle: u64, value: u64, fault: Option<u64>) {
        if let Some(&(val_slot, fault_slot, _)) = self.v3_queues.get(&queue_handle) {
            if let Some(f) = fault {
                self.v3_page_box.slots[fault_slot as usize] = f;
            }
            self.v3_page_box.slots[val_slot as usize] = value;
        }
    }

    pub fn publish_mock_fence_page(&mut self, retired: u32, flags: u32, epoch: u32) {
        self.fence_page_box.retired = retired;
        self.fence_page_box.flags = flags;
        self.fence_page_box.epoch = epoch;
    }
    pub fn live_bo_count(&self) -> usize {
        self.bos.len()
    }

    pub fn live_cpu_token_count(&self) -> usize {
        self.tokens.len()
    }

    pub fn bo_bytes(&self, handle: u64) -> Option<&[u8]> {
        self.bos.get(&handle).map(|b| b.backing.as_slice())
    }

    pub fn publish_mock_status_page(
        &mut self,
        flags: u32,
        submitted: u32,
        global_retired: u32,
        ring_retired: [u32; 2],
        fault_epoch: u32,
        suspends: u32,
    ) {
        let next_even = self.status_page_box.seq.wrapping_add(2);
        self.status_page_box.seq = next_even.wrapping_sub(1);
        self.status_page_box.flags = flags;
        self.status_page_box.submitted = submitted;
        self.status_page_box.global_retired = global_retired;
        self.status_page_box.ring_retired = ring_retired;
        self.status_page_box.fault_epoch = fault_epoch;
        self.status_page_box.suspends = suspends;
        self.status_page_box.seq = next_even;
    }
}

impl XnuAdrenoTransport for MockXnuTransport {
    fn call_tunnel(
        &mut self,
        abi_method: u32,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize, XnuAdrenoError> {
        if self.fail_method == Some(abi_method) {
            return Err(XnuAdrenoError::IoKitError {
                method: abi_method,
                status: -536_870_212, // kIOReturnError
            });
        }
        match abi_method {
            method::QUERY => {
                let p = NativeAdrenoAbiParams {
                    abi_version: NATIVE_ADRENO_ABI_VERSION,
                    input_bits: 48,
                    output_bits: 40,
                    flags: self.params_flags,
                    max_bo_bytes: 512 * 1024 * 1024,
                };
                let b = as_bytes(&p);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::GET_DEVICE_INFO => {
                let chip_id = self.chip_id_override.unwrap_or(ADRENO740_CHIP_ID);
                let prof = gpu_profile_for_chip_or_default(chip_id);
                let info = NativeAdrenoAbiDeviceInfo {
                    chip_id,
                    gmem_bytes: prof.gmem_total_bytes,
                    gmem_base: prof.gmem_base,
                    uche_trap_base: prof.uche_trap_base,
                    va_start: ADRENO740_VA_START,
                    va_size: self.va_size_override.unwrap_or(ADRENO740_VA_SIZE),
                    highest_bank_bit: prof.highest_bank_bit,
                    ubwc_swizzle: prof.ubwc_swizzle,
                    macrotile_mode: prof.macrotile_mode,
                    ubwc_version: prof.ubwc_version,
                    flags: self
                        .device_flags_override
                        .unwrap_or(device_flags::CLIENT_IOVA | device_flags::CACHED_COHERENT),
                    reserved: 0,
                };
                let b = as_bytes(&info);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::BO_ALLOC => {
                if input.len() != size_of::<NativeAdrenoAbiBoAlloc>() {
                    return Err(XnuAdrenoError::AbiMismatch("bad BO_ALLOC size"));
                }
                let mut req = NativeAdrenoAbiBoAlloc::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                if req.bytes == 0 || req.bytes % 4096 != 0 {
                    return Err(XnuAdrenoError::InvalidArgument("BO_ALLOC bytes not 4KiB multiple"));
                }
                let h = self.next_handle;
                self.next_handle += 1;
                self.bos.insert(
                    h,
                    MockKernelBo {
                        bytes: req.bytes as usize,
                        iova: None,
                        imported_ptr: None,
                        mapped_permissions: 0,
                        backing: vec![0u8; req.bytes as usize],
                        cpu_token: None,
                    },
                );
                let rep = NativeAdrenoAbiBoAllocReply { handle: h };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::BO_IMPORT => {
                if input.len() != size_of::<NativeAdrenoAbiBoImport>() {
                    return Err(XnuAdrenoError::AbiMismatch("bad BO_IMPORT size"));
                }
                let mut req = NativeAdrenoAbiBoImport::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                if req.address == 0 || req.address % 4096 != 0 || req.bytes == 0 || req.bytes % 4096 != 0 {
                    return Err(XnuAdrenoError::InvalidArgument("BO_IMPORT unaligned"));
                }
                let h = self.next_handle;
                self.next_handle += 1;
                self.bos.insert(
                    h,
                    MockKernelBo {
                        bytes: req.bytes as usize,
                        iova: None,
                        imported_ptr: Some(req.address as *mut u8),
                        mapped_permissions: 0,
                        backing: Vec::new(),
                        cpu_token: None,
                    },
                );
                let rep = NativeAdrenoAbiBoAllocReply { handle: h };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            #[cfg(test)]
            method::SET_METADATA => {
                use crate::abi::{NativeAdrenoAbiMetadata, NATIVE_ADRENO_ABI_METADATA_BYTES};
                if input.len() != size_of::<NativeAdrenoAbiMetadata>() {
                    return Err(XnuAdrenoError::AbiMismatch("bad metadata size"));
                }
                let mut req = NativeAdrenoAbiMetadata {
                    handle: 0, bytes: 0, reserved: 0, text: [0; NATIVE_ADRENO_ABI_METADATA_BYTES],
                };
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                if req.bytes != 4 || &req.text[..4] != b"DPUQ" {
                    return Err(XnuAdrenoError::UnsupportedMethod(abi_method));
                }
                if !self.bos.get(&req.handle).is_some_and(|b| b.imported_ptr.is_some()) {
                    return Err(XnuAdrenoError::InvalidBoHandle);
                }
                Ok(0)
            }
            method::BO_MAP => {
                let mut req = NativeAdrenoAbiBoMap::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                let (imp_ptr, imp_len) = {
                    let bo = self.bos.get(&req.handle).ok_or(XnuAdrenoError::InvalidBoHandle)?;
                    (bo.imported_ptr.map(|p| p as usize), bo.bytes)
                };
                if self.enforce_import_alias_class {
                    if let Some(a0) = imp_ptr {
                        let a1 = a0.saturating_add(imp_len);
                        let req_write = (req.permissions & crate::abi::map_perm::WRITE) != 0;
                        let conflict = self.bos.iter().any(|(&h, other)| {
                            if h == req.handle || other.iova.is_none() {
                                return false;
                            }
                            let Some(b0) = other.imported_ptr.map(|p| p as usize) else {
                                return false;
                            };
                            let b1 = b0.saturating_add(other.bytes);
                            let overlaps = a0 < b1 && b0 < a1;
                            let other_write =
                                (other.mapped_permissions & crate::abi::map_perm::WRITE) != 0;
                            overlaps && (other_write != req_write)
                        });
                        if conflict {
                            return Err(XnuAdrenoError::IoKitError {
                                method: method::BO_MAP,
                                status: 0xe000_02c2u32 as i32, // kIOReturnBadArgument
                            });
                        }
                    }
                }
                let require_uncached = req.reserved == crate::abi::map_flag::REQUIRE_UNCACHED;
                if req.reserved != 0 && !require_uncached {
                    return Err(XnuAdrenoError::IoKitError {
                        method: method::BO_MAP,
                        status: 0xe000_02c2u32 as i32, // kIOReturnBadArgument
                    });
                }
                if require_uncached {
                    if (self.params_flags & params_flags::IMPORT_UNCACHED_PROBE) == 0
                        || imp_ptr.is_none()
                        || (req.permissions & crate::abi::map_perm::WRITE) == 0
                        || req.writeback != 0
                        || req.shareability != crate::abi::map_perm::SHARE_OUTER
                    {
                        return Err(XnuAdrenoError::IoKitError {
                            method: method::BO_MAP,
                            status: 0xe000_02c2u32 as i32, // kIOReturnBadArgument
                        });
                    }
                    if !self.mock_import_is_uncached {
                        return Err(XnuAdrenoError::IoKitError {
                            method: method::BO_MAP,
                            status: 0xe000_02c7u32 as i32, // kIOReturnUnsupported
                        });
                    }
                }
                if (self.reject_rw_coherent_map || self.mock_import_is_uncached)
                    && imp_ptr.is_some()
                    && (req.permissions & crate::abi::map_perm::WRITE) != 0
                    && req.writeback != 0
                {
                    return Err(XnuAdrenoError::IoKitError {
                        method: method::BO_MAP,
                        status: 0xe000_02c2u32 as i32, // kIOReturnBadArgument
                    });
                }
                let bo = self.bos.get_mut(&req.handle).ok_or(XnuAdrenoError::InvalidBoHandle)?;
                bo.iova = Some(req.iova);
                bo.mapped_permissions = req.permissions;
                self.last_mapped_permissions = Some(req.permissions);
                self.last_mapped_writeback = Some(req.writeback);
                self.last_mapped_shareability = Some(req.shareability);
                self.last_mapped_reserved = Some(req.reserved);
                let rep = NativeAdrenoAbiBoMapReply { iova: req.iova };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::BO_CPU_MAP => {
                let mut req = NativeAdrenoAbiBoCpuMap::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                let bo = self.bos.get_mut(&req.handle).ok_or(XnuAdrenoError::InvalidBoHandle)?;
                if bo.imported_ptr.is_some() {
                    return Err(XnuAdrenoError::InvalidArgument("imported BO has no CPU map token"));
                }
                let tok = self.next_token;
                self.next_token += 1;
                bo.cpu_token = Some(tok);
                self.tokens.insert(tok, req.handle);
                let rep = NativeAdrenoAbiBoCpuMapReply {
                    token: tok,
                    reserved: 0,
                    bytes: bo.bytes as u64,
                };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::BO_CPU_UNMAP => {
                let mut req = NativeAdrenoAbiBoCpuUnmap::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                self.tokens.remove(&req.token);
                if let Some(bo) = self.bos.get_mut(&req.handle) {
                    bo.cpu_token = None;
                }
                Ok(0)
            }
            method::BO_FREE => {
                let mut req = NativeAdrenoAbiBoFree::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                if let Some(bo) = self.bos.remove(&req.handle) {
                    if let Some(tok) = bo.cpu_token {
                        self.tokens.remove(&tok);
                    }
                    Ok(0)
                } else {
                    Err(XnuAdrenoError::InvalidBoHandle)
                }
            }
            method::CREATE_QUEUE => {
                let q = self.next_queue;
                self.next_queue += 1;
                let rep = NativeAdrenoAbiQueueReply { queue: q };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::CLOSE_QUEUE => Ok(0),
            method::SUBMIT => {
                if self.fail_submit_busy_count > 0 {
                    self.fail_submit_busy_count -= 1;
                    self.submit_busy_rejections += 1;
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: 0xe000_02d5u32 as i32, // kIOReturnBusy
                    });
                }
                let buffer_count: usize =
                    if input.len() == size_of::<NativeAdrenoAbiSubmit>() {
                        let mut req = NativeAdrenoAbiSubmit::default();
                        crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                        if req.buffer_count == 0
                            || req.buffer_count as usize > crate::abi::NATIVE_ADRENO_ABI_MAX_BUFFERS
                        {
                            return Err(XnuAdrenoError::InvalidArgument(
                                "SUBMIT buffer_count out of range",
                            ));
                        }
                        let mut sub_bufs = Vec::with_capacity(req.buffer_count as usize);
                        for i in 0..req.buffer_count as usize {
                            let sb = req.buffers[i];
                            let bo = self.bos.get(&sb.handle).ok_or(XnuAdrenoError::InvalidBoHandle)?;
                            let mapped_iova = bo.iova.ok_or(XnuAdrenoError::InvalidBoHandle)?;
                            if sb.bytes == 0
                                || (sb.bytes & 3) != 0
                                || sb.iova < mapped_iova
                                || sb.iova - mapped_iova > bo.bytes as u64
                                || sb.bytes > (bo.bytes as u64) - (sb.iova - mapped_iova)
                            {
                                return Err(XnuAdrenoError::InvalidArgument("SUBMIT buffer out of BO range"));
                            }
                            self.submitted_words_total += (sb.bytes / 4) as usize;
                            sub_bufs.push(sb);
                        }
                        self.last_submitted_buffers = sub_bufs;
                        req.buffer_count as usize
                    } else if !self.direct_abi
                        && input.len() == size_of::<crate::abi::NativeAdrenoAbiSubmitScoped>()
                    {
                        let mut req = crate::abi::NativeAdrenoAbiSubmitScoped::default();
                        crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                        let scoped = (req.reserved & crate::abi::NATIVE_ADRENO_SUBMIT_SCOPED_IMPORTS) != 0;
                        let import_count = if scoped {
                            (req.reserved & crate::abi::NATIVE_ADRENO_SUBMIT_SCOPED_IMPORT_MASK) as usize
                        } else {
                            0
                        };
                        if req.buffer_count == 0
                            || req.buffer_count as usize + import_count
                                > crate::abi::NATIVE_ADRENO_ABI_SCOPED_MAX_BUFFERS
                        {
                            return Err(XnuAdrenoError::InvalidArgument(
                                "scoped SUBMIT counts out of range",
                            ));
                        }
                        for i in 0..req.buffer_count as usize {
                            let sb = req.buffers[i];
                            if !self.bos.contains_key(&sb.handle) {
                                return Err(XnuAdrenoError::InvalidBoHandle);
                            }
                            self.submitted_words_total += (sb.bytes / 4) as usize;
                        }
                        for i in 0..import_count {
                            let sb = req.buffers[req.buffer_count as usize + i];
                            if sb.iova != 0 || (sb.bytes != 1 && sb.bytes != 3) {
                                return Err(XnuAdrenoError::InvalidArgument(
                                    "invalid scoped import entry",
                                ));
                            }
                            if !self.bos.contains_key(&sb.handle) {
                                return Err(XnuAdrenoError::InvalidBoHandle);
                            }
                        }
                        req.buffer_count as usize
                    } else {
                        return Err(XnuAdrenoError::AbiMismatch("bad SUBMIT size"));
                    };
                self.submitted_ib_count += buffer_count;
                let f = self.next_fence;
                self.next_fence += 1;
                self.timestamp_ticks += 1000;
                {
                    let f32v = f as u32;
                    let flags = self.status_page_box.flags;
                    let fe = self.status_page_box.fault_epoch;
                    let su = self.status_page_box.suspends;
                    if self.auto_retire_status_page {
                        self.publish_mock_status_page(flags, f32v, f32v, [f32v, 0], fe, su);
                    } else {
                        let gr = self.status_page_box.global_retired;
                        let rr = self.status_page_box.ring_retired;
                        self.publish_mock_status_page(flags, f32v, gr, rr, fe, su);
                    }
                    if self.auto_retire_fence_page {
                        self.fence_page_box.retired = f32v;
                    }
                }
                let rep = NativeAdrenoAbiSubmitReply { fence: f };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::SUBMIT_MANIFEST => {
                if self.direct_abi {
                    return Err(XnuAdrenoError::UnsupportedMethod(abi_method));
                }
                if self.fail_submit_busy_count > 0 {
                    self.fail_submit_busy_count -= 1;
                    self.submit_busy_rejections += 1;
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: 0xe000_02d5u32 as i32, // kIOReturnBusy
                    });
                }
                if input.len() != size_of::<NativeAdrenoAbiSubmitManifest>() {
                    return Err(XnuAdrenoError::AbiMismatch("bad SUBMIT_MANIFEST size"));
                }
                let mut req = NativeAdrenoAbiSubmitManifest::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                if req.base.buffer_count == 0
                    || req.base.buffer_count as usize > crate::abi::NATIVE_ADRENO_ABI_MAX_BUFFERS
                    || req.base.reserved != 0
                    || (req.manifest_flags & !manifest_flags::KNOWN_MASK) != 0
                {
                    return Err(XnuAdrenoError::InvalidArgument("invalid SUBMIT_MANIFEST header"));
                }
                let has_cpu_tags = (req.manifest_flags & manifest_flags::HAS_CPU_TAGS) != 0;
                let max_entries = if has_cpu_tags {
                    NATIVE_ADRENO_ABI_MAX_MANIFEST_ACCESSES
                } else {
                    NATIVE_ADRENO_ABI_MAX_MANIFEST_LEGACY_ACCESSES
                };
                if req.access_count as usize > max_entries {
                    return Err(XnuAdrenoError::InvalidArgument(
                        "SUBMIT_MANIFEST access_count out of range",
                    ));
                }
                let mut sub_bufs = Vec::with_capacity(req.base.buffer_count as usize);
                for i in 0..req.base.buffer_count as usize {
                    let sb = req.base.buffers[i];
                    let bo = self.bos.get(&sb.handle).ok_or(XnuAdrenoError::InvalidBoHandle)?;
                    let mapped_iova = bo.iova.ok_or(XnuAdrenoError::InvalidBoHandle)?;
                    if sb.bytes == 0
                        || (sb.bytes & 3) != 0
                        || sb.iova < mapped_iova
                        || sb.iova - mapped_iova > bo.bytes as u64
                        || sb.bytes > (bo.bytes as u64) - (sb.iova - mapped_iova)
                    {
                        return Err(XnuAdrenoError::InvalidArgument("SUBMIT_MANIFEST buffer out of BO range"));
                    }
                    self.submitted_words_total += (sb.bytes / 4) as usize;
                    sub_bufs.push(sb);
                }
                self.last_submitted_buffers = sub_bufs;
                let mut parsed_accesses = Vec::with_capacity(req.access_count as usize);
                let raw_access_bytes = unsafe {
                    core::slice::from_raw_parts(
                        req.accesses.as_ptr().cast::<u8>(),
                        size_of::<NativeAdrenoAbiSubmitAccessLegacy>()
                            * NATIVE_ADRENO_ABI_MAX_MANIFEST_LEGACY_ACCESSES,
                    )
                };
                for i in 0..req.access_count as usize {
                    let (handle, offset_pages, pages_and_flags, cpu_tag) = if has_cpu_tags {
                        let a = req.accesses[i];
                        (a.handle, a.offset_pages, a.pages_and_flags, a.cpu_tag)
                    } else {
                        let mut leg = NativeAdrenoAbiSubmitAccessLegacy::default();
                        let off = i * size_of::<NativeAdrenoAbiSubmitAccessLegacy>();
                        crate::abi::as_bytes_mut(&mut leg).copy_from_slice(
                            &raw_access_bytes[off..off + size_of::<NativeAdrenoAbiSubmitAccessLegacy>()],
                        );
                        (leg.handle, leg.offset_pages, leg.pages_and_flags, 0u64)
                    };
                    let pages = pages_and_flags & access_flags::PAGE_COUNT_MASK;
                    let acc = (pages_and_flags >> 30) & 3u32;
                    let bo = self.bos.get(&handle).ok_or(XnuAdrenoError::InvalidBoHandle)?;
                    let off_bytes = (offset_pages as u64) << 12;
                    let len_bytes = (pages as u64) << 12;
                    if pages == 0
                        || acc == 0
                        || off_bytes > bo.bytes as u64
                        || len_bytes > (bo.bytes as u64).saturating_sub(off_bytes)
                    {
                        return Err(XnuAdrenoError::InvalidArgument(
                            "SUBMIT_MANIFEST access out of BO bounds",
                        ));
                    }
                    parsed_accesses.push((handle, offset_pages, pages_and_flags, cpu_tag));
                }
                self.manifest_submit_calls += 1;
                self.last_manifest_flags = req.manifest_flags;
                self.last_manifest_accesses = parsed_accesses;
                self.submitted_ib_count += req.base.buffer_count as usize;
                let f = self.next_fence;
                self.next_fence += 1;
                self.timestamp_ticks += 1000;
                {
                    let f32v = f as u32;
                    let flags = self.status_page_box.flags;
                    let fe = self.status_page_box.fault_epoch;
                    let su = self.status_page_box.suspends;
                    if self.auto_retire_status_page {
                        self.publish_mock_status_page(flags, f32v, f32v, [f32v, 0], fe, su);
                    } else {
                        let gr = self.status_page_box.global_retired;
                        let rr = self.status_page_box.ring_retired;
                        self.publish_mock_status_page(flags, f32v, gr, rr, fe, su);
                    }
                    if self.auto_retire_fence_page {
                        self.fence_page_box.retired = f32v;
                    }
                }
                let rep = NativeAdrenoAbiSubmitReply { fence: f };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::SUBMIT_MANIFEST_FLEX => {
                // The kernel refuses a method it does not know with kIOReturnUnsupported.
                const K_IORETURN_UNSUPPORTED: i32 = 0xe000_02c7u32 as i32;
                const K_IORETURN_BAD_ARGUMENT: i32 = 0xe000_02c2u32 as i32;
                if (self.params_flags & params_flags::SUBMIT_MANIFEST_FLEX) == 0 {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_UNSUPPORTED,
                    });
                }
                self.manifest_flex_attempts += 1;
                if self.reject_manifest_flex {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_UNSUPPORTED,
                    });
                }
                let bad = Err(XnuAdrenoError::IoKitError {
                    method: abi_method,
                    status: K_IORETURN_BAD_ARGUMENT,
                });
                let hdr_len = size_of::<NativeAdrenoAbiSubmitManifestFlexHdr>();
                if input.len() < hdr_len || input.len() > NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_WIRE_BYTES {
                    return bad;
                }
                let mut hdr = NativeAdrenoAbiSubmitManifestFlexHdr::default();
                crate::abi::as_bytes_mut(&mut hdr).copy_from_slice(&input[..hdr_len]);
                let (n_ib, n_acc) = (hdr.buffer_count as usize, hdr.access_count as usize);
                if n_ib == 0
                    || n_ib > NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_BUFFERS
                    || n_acc > NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ACCESSES
                    || n_ib + n_acc > NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ENTRIES
                    || hdr.reserved != 0
                    || (hdr.manifest_flags & !manifest_flags::KNOWN_MASK) != 0
                    || input.len() != hdr_len + 24 * (n_ib + n_acc)
                {
                    return bad;
                }
                let mut sub_bufs = Vec::with_capacity(n_ib);
                for i in 0..n_ib {
                    let mut sb = crate::abi::NativeAdrenoAbiSubmitBuffer::default();
                    let off = hdr_len + 24 * i;
                    crate::abi::as_bytes_mut(&mut sb).copy_from_slice(&input[off..off + 24]);
                    let bo = self.bos.get(&sb.handle).ok_or(XnuAdrenoError::InvalidBoHandle)?;
                    let mapped_iova = bo.iova.ok_or(XnuAdrenoError::InvalidBoHandle)?;
                    if sb.bytes == 0
                        || (sb.bytes & 3) != 0
                        || sb.iova < mapped_iova
                        || sb.iova - mapped_iova > bo.bytes as u64
                        || sb.bytes > (bo.bytes as u64) - (sb.iova - mapped_iova)
                    {
                        return bad;
                    }
                    self.submitted_words_total += (sb.bytes / 4) as usize;
                    sub_bufs.push(sb);
                }
                let has_cpu_tags = (hdr.manifest_flags & manifest_flags::HAS_CPU_TAGS) != 0;
                let mut parsed_accesses = Vec::with_capacity(n_acc);
                for i in 0..n_acc {
                    let mut a = crate::abi::NativeAdrenoAbiSubmitAccess::default();
                    let off = hdr_len + 24 * (n_ib + i);
                    crate::abi::as_bytes_mut(&mut a).copy_from_slice(&input[off..off + 24]);
                    let pages = a.pages_and_flags & access_flags::PAGE_COUNT_MASK;
                    let acc = (a.pages_and_flags >> 30) & 3u32;
                    let bo = self.bos.get(&a.handle).ok_or(XnuAdrenoError::InvalidBoHandle)?;
                    let off_bytes = (a.offset_pages as u64) << 12;
                    let len_bytes = (pages as u64) << 12;
                    if pages == 0
                        || acc == 0
                        || off_bytes > bo.bytes as u64
                        || len_bytes > (bo.bytes as u64).saturating_sub(off_bytes)
                    {
                        return bad;
                    }
                    let cpu_tag = if has_cpu_tags { a.cpu_tag } else { 0 };
                    parsed_accesses.push((a.handle, a.offset_pages, a.pages_and_flags, cpu_tag));
                }
                self.last_submitted_buffers = sub_bufs;
                self.manifest_flex_submit_calls += 1;
                self.last_flex_wire_bytes = input.len();
                self.last_manifest_flags = hdr.manifest_flags;
                self.last_manifest_accesses = parsed_accesses;
                self.submitted_ib_count += n_ib;
                let f = self.next_fence;
                self.next_fence += 1;
                self.timestamp_ticks += 1000;
                {
                    let f32v = f as u32;
                    let flags = self.status_page_box.flags;
                    let fe = self.status_page_box.fault_epoch;
                    let su = self.status_page_box.suspends;
                    if self.auto_retire_status_page {
                        self.publish_mock_status_page(flags, f32v, f32v, [f32v, 0], fe, su);
                    } else {
                        let gr = self.status_page_box.global_retired;
                        let rr = self.status_page_box.ring_retired;
                        self.publish_mock_status_page(flags, f32v, gr, rr, fe, su);
                    }
                    if self.auto_retire_fence_page {
                        self.fence_page_box.retired = f32v;
                    }
                }
                let rep = NativeAdrenoAbiSubmitReply { fence: f };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::GET_SURFACE_GEN => {
                if input.len() != size_of::<NativeAdrenoAbiSurfaceGenQuery>() {
                    return Err(XnuAdrenoError::AbiMismatch("bad GET_SURFACE_GEN size"));
                }
                let mut req = NativeAdrenoAbiSurfaceGenQuery::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                if !self.bos.contains_key(&req.handle) {
                    return Err(XnuAdrenoError::InvalidBoHandle);
                }
                let rep = NativeAdrenoAbiSurfaceGenReply { surface_gen: 1 };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::WAIT_FENCE => {
                self.wait_fence_calls += 1;
                let mut req = NativeAdrenoAbiWaitFence::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                if req.fence >= self.next_fence {
                    return Err(XnuAdrenoError::InvalidArgument("unknown future fence"));
                }
                Ok(0)
            }
            method::GET_TIMESTAMP => {
                self.timestamp_ticks += 100;
                let rep = NativeAdrenoAbiTimestamp {
                    ticks: self.timestamp_ticks,
                };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::GET_STATUS => {
                self.get_status_calls += 1;
                let rep = NativeAdrenoAbiStatus {
                    faults: self.faults,
                    suspends: self.suspends,
                };
                let b = as_bytes(&rep);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            method::SET_PRIORITY => {
                if self.direct_abi {
                    // Sm8750Gpu selector 17 is DISPLAY_HOLD (16B -> 8B), never SET_PRIORITY (8B -> 0B).
                    if input.len() != size_of::<NativeAdrenoAbiDisplayHold>()
                        || output.len() != size_of::<NativeAdrenoAbiDisplayHoldReply>()
                    {
                        return Err(XnuAdrenoError::AbiMismatch("bad DISPLAY_HOLD size"));
                    }
                    let mut req = NativeAdrenoAbiDisplayHold::default();
                    crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                    if req.reserved != 0 {
                        return Err(XnuAdrenoError::InvalidArgument("non-zero DisplayHold reserved"));
                    }
                    self.display_hold_calls.push((req.ticket, req.op));
                    let ticket = match req.op {
                        display_hold_op::TAKE_OR_END if req.ticket == 0 => {
                            let t = self.next_display_hold_ticket;
                            self.next_display_hold_ticket = t.wrapping_add(1).max(1);
                            t
                        }
                        display_hold_op::TAKE_OR_END | display_hold_op::ABANDON => req.ticket,
                        display_hold_op::NOTE_SYNC => 0,
                        _ => {
                            return Err(XnuAdrenoError::InvalidArgument("invalid DisplayHold op"));
                        }
                    };
                    let rep = NativeAdrenoAbiDisplayHoldReply { ticket };
                    let b = as_bytes(&rep);
                    output[..b.len()].copy_from_slice(b);
                    return Ok(b.len());
                }
                let fg = u32::from_le_bytes(input[0..4].try_into().unwrap());
                let bg = u32::from_le_bytes(input[4..8].try_into().unwrap());
                if fg == 3 || fg > 5 || bg > 5 {
                    return Err(XnuAdrenoError::InvalidArgument("invalid GPU priority"));
                }
                self.last_priority = Some((fg, bg));
                Ok(0)
            }
            x if x == NATIVE_ADRENO_HANDOFF_BASE + NGP_METHOD_MODE => {
                let mode = NgpMode {
                    version: NGP_VERSION,
                    format: NGP_BGRX8888,
                    width: u64::from(GOP_SCANOUT_WIDTH),
                    height: u64::from(GOP_SCANOUT_HEIGHT),
                    stride: u64::from(GOP_SCANOUT_STRIDE_BYTES),
                    bytes: u64::from(GOP_SCANOUT_TOTAL_BYTES),
                };
                let b = as_bytes(&mode);
                output[..b.len()].copy_from_slice(b);
                Ok(b.len())
            }
            _ => Err(XnuAdrenoError::UnsupportedMethod(abi_method)),
        }
    }

    fn map_cpu_view(&mut self, token: u32) -> Result<(*mut u8, usize), XnuAdrenoError> {
        if self.fail_map_cpu_view {
            return Err(XnuAdrenoError::IoKitError {
                method: method::BO_CPU_MAP,
                status: -536_870_212,
            });
        }
        let &handle = self.tokens.get(&token).ok_or(XnuAdrenoError::InvalidBoHandle)?;
        let bo = self.bos.get_mut(&handle).ok_or(XnuAdrenoError::InvalidBoHandle)?;
        Ok((bo.backing.as_mut_ptr(), bo.bytes))
    }

    fn unmap_cpu_view(&mut self, _token: u32, _addr: *mut u8) -> Result<(), XnuAdrenoError> {
        Ok(())
    }

    fn is_direct_abi(&self) -> bool {
        self.direct_abi
    }

    fn is_gpu_abi_v3(&self) -> bool {
        self.gpu_abi_v3 || self.gpu_abi_v3_version > 0
    }

    fn gpu_abi_v3_version(&self) -> u32 {
        if self.gpu_abi_v3_version > 0 {
            self.gpu_abi_v3_version
        } else if self.gpu_abi_v3 {
            1
        } else {
            0
        }
    }

    fn call_v3(
        &mut self,
        abi_method: u32,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize, XnuAdrenoError> {
        use crate::abi::v3;
        let abi_ver = self.gpu_abi_v3_version();
        if abi_ver == 0 {
            return Err(XnuAdrenoError::UnsupportedMethod(abi_method));
        }
        if self.v3_fail_method == Some(abi_method) {
            return Err(XnuAdrenoError::IoKitError {
                method: abi_method,
                status: -536_870_212,
            });
        }
        const K_IORETURN_BAD_ARGUMENT: i32 = 0xe000_02c2u32 as i32;
        const K_IORETURN_NO_RESOURCES: i32 = 0xe000_02beu32 as i32;
        const K_IORETURN_NOT_FOUND: i32 = 0xe000_02f0u32 as i32;
        const K_IORETURN_TIMEOUT: i32 = 0xe000_02d6u32 as i32;
        const K_IORETURN_ABORTED: i32 = 0xe000_02ebu32 as i32;
        match abi_method {
            v3::method::INFO => {
                if !input.is_empty() || output.len() != size_of::<v3::GpuInfo>() {
                    return Err(XnuAdrenoError::AbiMismatch("bad v3 GpuInfo size"));
                }
                let chip_id = self.chip_id_override.unwrap_or(ADRENO830_CHIP_ID);
                let prof = gpu_profile_for_chip_or_default(chip_id);
                let (flags, cores) = if abi_ver >= 2 {
                    (v3::GPU_INFO_CACHED | v3::GPU_INFO_RAY_TRACING, 6u32)
                } else {
                    (
                        v3::GPU_INFO_CACHED | v3::GPU_INFO_SPARSE | v3::GPU_INFO_SPARSE_PRR,
                        0u32,
                    )
                };
                let info = v3::GpuInfo {
                    chip_id,
                    flags,
                    page: (&*self.v3_page_box as *const v3::GpuPage) as u64,
                    gmem_base: prof.gmem_base,
                    uche_trap_base: prof.uche_trap_base,
                    gmem_bytes: prof.gmem_total_bytes,
                    highest_bank_bit: prof.highest_bank_bit,
                    ubwc_swizzle: prof.ubwc_swizzle,
                    ubwc_version: prof.ubwc_version,
                    macrotile_mode: prof.macrotile_mode,
                    zero: cores,
                    max_bo_bytes: 512 * 1024 * 1024,
                    budget_bytes: self.v3_budget_bytes,
                };
                let b = as_bytes(&info);
                output.copy_from_slice(b);
                Ok(b.len())
            }
            v3::method::BO_CREATE => {
                if input.len() != size_of::<v3::GpuBoCreate>()
                    || output.len() != size_of::<v3::GpuBoCreated>()
                {
                    return Err(XnuAdrenoError::AbiMismatch("bad v3 BoCreate size"));
                }
                let mut req = v3::GpuBoCreate::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                if self.v3_page_box.lost != 0 {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: -536_870_163, // kIOReturnNotResponding
                    });
                }
                let h = self.next_handle;
                self.next_handle += 1;
                let (iova, cpu, bytes) = match req.source {
                    v3::bo_source::NEW => {
                        let allowed = v3::bo_flags::CACHED
                            | v3::bo_flags::NO_CPU
                            | v3::bo_flags::GPU_READ_ONLY
                            | v3::bo_flags::UNBACKED
                            | v3::bo_flags::SPARSE;
                        let is_sparse = (req.flags & v3::bo_flags::SPARSE) != 0;
                        let bad_sparse_flags = if abi_ver >= 2 {
                            is_sparse && req.flags != v3::bo_flags::SPARSE
                        } else {
                            is_sparse
                                && ((req.flags & v3::bo_flags::NO_CPU) == 0
                                    || (req.flags & v3::bo_flags::UNBACKED) != 0)
                        };
                        if req.object != 0
                            || req.bytes == 0
                            || (req.flags & !allowed) != 0
                            || bad_sparse_flags
                        {
                            return Err(XnuAdrenoError::IoKitError {
                                method: abi_method,
                                status: K_IORETURN_BAD_ARGUMENT,
                            });
                        }
                        let rounded = (req.bytes.saturating_add(4095)) & !4095;
                        let mut backing = if is_sparse {
                            Vec::new()
                        } else {
                            vec![0u8; rounded as usize]
                        };
                        let cpu = if is_sparse || (req.flags & v3::bo_flags::NO_CPU) != 0 {
                            0u64
                        } else {
                            backing.as_mut_ptr() as u64
                        };
                        let iova = self.v3_next_iova;
                        self.v3_next_iova = self
                            .v3_next_iova
                            .saturating_add((rounded.saturating_add(0xFFFF)) & !0xFFFF);
                        if is_sparse {
                            self.v3_sparse_bos.insert(h, rounded);
                        } else {
                            let init_state = if (req.flags & v3::bo_flags::UNBACKED) != 0 {
                                v3::bo_state::EMPTY
                            } else {
                                v3::bo_state::KEEP
                            };
                            self.v3_bo_states.insert(h, init_state);
                        }
                        self.bos.insert(
                            h,
                            MockKernelBo {
                                bytes: rounded as usize,
                                iova: Some(iova),
                                imported_ptr: None,
                                mapped_permissions: if (req.flags & v3::bo_flags::GPU_READ_ONLY) != 0 {
                                    crate::abi::map_perm::READ
                                } else {
                                    crate::abi::map_perm::READ | crate::abi::map_perm::WRITE
                                },
                                backing,
                                cpu_token: None,
                            },
                        );
                        (iova, cpu, rounded)
                    }
                    v3::bo_source::SURFACE => {
                        if req.bytes != 0 || req.flags != 0 || req.object == 0 || req.object > u64::from(u32::MAX) {
                            return Err(XnuAdrenoError::IoKitError {
                                method: abi_method,
                                status: K_IORETURN_BAD_ARGUMENT,
                            });
                        }
                        let sid = req.object as u32;
                        let (surf_bytes, sub_off) = self
                            .v3_registered_surfaces
                            .get(&sid)
                            .copied()
                            .unwrap_or((65536, 0));
                        if surf_bytes == 0 {
                            return Err(XnuAdrenoError::IoKitError {
                                method: abi_method,
                                status: K_IORETURN_NOT_FOUND,
                            });
                        }
                        let base_iova = self.v3_next_iova;
                        let aligned = (surf_bytes.saturating_add(sub_off).saturating_add(0xFFFF)) & !0xFFFF;
                        self.v3_next_iova = self.v3_next_iova.saturating_add(aligned.max(0x10000));
                        let iova = base_iova.saturating_add(sub_off);
                        self.v3_surface_bos.insert(h, sid);
                        self.bos.insert(
                            h,
                            MockKernelBo {
                                bytes: surf_bytes as usize,
                                iova: Some(iova),
                                imported_ptr: Some(0x1000 as *mut u8),
                                mapped_permissions: crate::abi::map_perm::READ | crate::abi::map_perm::WRITE,
                                backing: Vec::new(),
                                cpu_token: None,
                            },
                        );
                        (iova, 0, surf_bytes)
                    }
                    v3::bo_source::PAGES => {
                        if req.object == 0
                            || (req.object & 4095) != 0
                            || req.bytes == 0
                            || (req.bytes & 4095) != 0
                            || (req.flags & !v3::bo_flags::GPU_READ_ONLY) != 0
                        {
                            return Err(XnuAdrenoError::IoKitError {
                                method: abi_method,
                                status: K_IORETURN_BAD_ARGUMENT,
                            });
                        }
                        let iova = self.v3_next_iova;
                        let aligned = (req.bytes.saturating_add(0xFFFF)) & !0xFFFF;
                        self.v3_next_iova = self.v3_next_iova.saturating_add(aligned.max(0x10000));
                        self.bos.insert(
                            h,
                            MockKernelBo {
                                bytes: req.bytes as usize,
                                iova: Some(iova),
                                imported_ptr: Some(req.object as *mut u8),
                                mapped_permissions: if (req.flags & v3::bo_flags::GPU_READ_ONLY) != 0 {
                                    crate::abi::map_perm::READ
                                } else {
                                    crate::abi::map_perm::READ | crate::abi::map_perm::WRITE
                                },
                                backing: Vec::new(),
                                cpu_token: None,
                            },
                        );
                        (iova, 0, req.bytes)
                    }
                    _ => {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    }
                };
                let rep = v3::GpuBoCreated {
                    handle: h,
                    iova,
                    cpu,
                    bytes,
                };
                output.copy_from_slice(as_bytes(&rep));
                Ok(size_of::<v3::GpuBoCreated>())
            }
            v3::method::BO_STATE => {
                if input.len() != size_of::<v3::GpuBoState>()
                    || output.len() != size_of::<v3::GpuBoState>()
                {
                    return Err(XnuAdrenoError::AbiMismatch("bad v3 BoState size"));
                }
                let mut req = v3::GpuBoState::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                if req.zero != 0 || req.state > v3::bo_state::EMPTY {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_BAD_ARGUMENT,
                    });
                }
                let Some(entry) = self.v3_bo_states.get_mut(&req.handle) else {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_BAD_ARGUMENT,
                    });
                };
                let before = *entry;
                *entry = req.state;
                let rep = v3::GpuBoState {
                    handle: req.handle,
                    state: before,
                    zero: 0,
                };
                output.copy_from_slice(as_bytes(&rep));
                Ok(size_of::<v3::GpuBoState>())
            }
            v3::method::QUEUE_CREATE => {
                if !input.is_empty() || output.len() != size_of::<v3::GpuQueueCreated>() {
                    return Err(XnuAdrenoError::AbiMismatch("bad v3 QueueCreate size"));
                }
                let h = self.next_handle;
                self.next_handle += 1;
                let value_slot = self.v3_next_slot;
                let fault_slot = self.v3_next_slot + 1;
                self.v3_next_slot += 2;
                self.v3_page_box.slots[value_slot as usize] = 0;
                self.v3_page_box.slots[fault_slot as usize] = 0;
                self.v3_queues.insert(h, (value_slot, fault_slot, 0));
                let rep = v3::GpuQueueCreated {
                    handle: h,
                    value_slot,
                    fault_slot,
                };
                output.copy_from_slice(as_bytes(&rep));
                Ok(size_of::<v3::GpuQueueCreated>())
            }
            v3::method::EVENT_CREATE => {
                if input.len() != size_of::<v3::GpuEventCreate>()
                    || output.len() != size_of::<v3::GpuEventCreated>()
                {
                    return Err(XnuAdrenoError::AbiMismatch("bad v3 EventCreate size"));
                }
                let mut req = v3::GpuEventCreate::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                if req.zero != 0 || (req.port != 0 && req.initial != 0) {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_BAD_ARGUMENT,
                    });
                }
                let (slot, initial) = if req.port != 0 {
                    let Some(&orig_handle) = self.v3_exported_ports.get(&req.port) else {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    };
                    let Some(&(orig_slot, orig_val)) = self.v3_events.get(&orig_handle) else {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    };
                    (orig_slot, orig_val)
                } else {
                    let slot = self.v3_next_slot;
                    self.v3_next_slot += 1;
                    self.v3_page_box.slots[slot as usize] = req.initial;
                    (slot, req.initial)
                };
                let h = self.next_handle;
                self.next_handle += 1;
                self.v3_events.insert(h, (slot, initial));
                let rep = v3::GpuEventCreated {
                    handle: h,
                    value_slot: slot,
                    zero: 0,
                };
                output.copy_from_slice(as_bytes(&rep));
                Ok(size_of::<v3::GpuEventCreated>())
            }
            v3::method::EVENT_EXPORT => {
                if input.len() != size_of::<v3::GpuHandle>()
                    || output.len() != size_of::<v3::GpuPort>()
                {
                    return Err(XnuAdrenoError::AbiMismatch("bad v3 EventExport size"));
                }
                let mut req = v3::GpuHandle::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                if !self.v3_events.contains_key(&req.handle) {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_BAD_ARGUMENT,
                    });
                }
                let port = self.v3_next_port;
                self.v3_next_port += 1;
                self.v3_exported_ports.insert(port, req.handle);
                let rep = v3::GpuPort { name: port, zero: 0 };
                output.copy_from_slice(as_bytes(&rep));
                Ok(size_of::<v3::GpuPort>())
            }
            v3::method::EVENT_SIGNAL => {
                if input.len() != size_of::<v3::GpuPoint>() || !output.is_empty() {
                    return Err(XnuAdrenoError::AbiMismatch("bad v3 EventSignal size"));
                }
                let mut req = v3::GpuPoint::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                let Some((slot, val)) = self.v3_events.get_mut(&req.handle) else {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_BAD_ARGUMENT,
                    });
                };
                if req.value > *val {
                    *val = req.value;
                    self.v3_page_box.slots[*slot as usize] = req.value;
                }
                Ok(0)
            }
            v3::method::SUBMIT => {
                if input.len() < size_of::<v3::GpuSubmit>()
                    || input.len() > v3::GPU_MAX_INPUT
                    || output.len() != size_of::<v3::GpuSubmitted>()
                {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_BAD_ARGUMENT,
                    });
                }
                if self.v3_fail_submit_no_resources_count > 0 {
                    self.v3_fail_submit_no_resources_count -= 1;
                    self.submit_busy_rejections += 1;
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_NO_RESOURCES,
                    });
                }
                if self.fail_submit_busy_count > 0 {
                    self.fail_submit_busy_count -= 1;
                    self.submit_busy_rejections += 1;
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: 0xe000_02d5u32 as i32,
                    });
                }
                let mut hdr = v3::GpuSubmit::default();
                crate::abi::as_bytes_mut(&mut hdr).copy_from_slice(&input[..16]);
                let expected_len = 16
                    + usize::from(hdr.ibs) * 16
                    + usize::from(hdr.surfaces) * 16
                    + (usize::from(hdr.waits) + usize::from(hdr.signals)) * 16;
                if input.len() != expected_len {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_BAD_ARGUMENT,
                    });
                }
                if !self.v3_queues.contains_key(&hdr.queue) {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_BAD_ARGUMENT,
                    });
                }
                let mut off = 16usize;
                let mut ibs = Vec::with_capacity(usize::from(hdr.ibs));
                for _ in 0..hdr.ibs {
                    let mut ib = v3::GpuIb::default();
                    crate::abi::as_bytes_mut(&mut ib).copy_from_slice(&input[off..off + 16]);
                    off += 16;
                    let bad_ib_flags = if abi_ver >= 2 {
                        (ib.zero & !v3::GPU_IB_BEGINS) != 0
                    } else {
                        ib.zero != 0
                    };
                    if bad_ib_flags
                        || ib.dwords == 0
                        || ib.dwords > v3::GPU_MAX_IB_DWORDS
                        || (ib.iova & 3) != 0
                    {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    }
                    let bytes = u64::from(ib.dwords) * 4;
                    let readable = self.bos.values().any(|b| {
                        b.iova.is_some_and(|va| {
                            ib.iova >= va && ib.iova.saturating_add(bytes) <= va.saturating_add(b.bytes as u64)
                        })
                    });
                    if !readable {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    }
                    ibs.push(ib);
                }
                let mut surfaces = Vec::with_capacity(usize::from(hdr.surfaces));
                for _ in 0..hdr.surfaces {
                    let mut su = v3::GpuSurfaceUse::default();
                    crate::abi::as_bytes_mut(&mut su).copy_from_slice(&input[off..off + 16]);
                    off += 16;
                    if su.zero != 0
                        || su.access == 0
                        || (su.access & !(v3::surface_access::READ | v3::surface_access::WRITE)) != 0
                        || !self.v3_surface_bos.contains_key(&su.bo)
                    {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    }
                    surfaces.push(su);
                }
                let mut waits = Vec::with_capacity(usize::from(hdr.waits));
                for _ in 0..hdr.waits {
                    let mut pt = v3::GpuPoint::default();
                    crate::abi::as_bytes_mut(&mut pt).copy_from_slice(&input[off..off + 16]);
                    off += 16;
                    if !self.v3_queues.contains_key(&pt.handle) && !self.v3_events.contains_key(&pt.handle) {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    }
                    waits.push(pt);
                }
                let mut signals = Vec::with_capacity(usize::from(hdr.signals));
                for _ in 0..hdr.signals {
                    let mut pt = v3::GpuPoint::default();
                    crate::abi::as_bytes_mut(&mut pt).copy_from_slice(&input[off..off + 16]);
                    off += 16;
                    if !self.v3_events.contains_key(&pt.handle) {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    }
                    signals.push(pt);
                }
                self.v3_submit_calls += 1;
                self.submitted_ib_count += ibs.len();
                self.submitted_words_total += ibs.iter().map(|i| i.dwords as usize).sum::<usize>();
                self.v3_last_ibs = ibs;
                self.v3_last_surface_uses = surfaces;
                self.v3_last_waits = waits;
                self.v3_last_signals = signals.clone();

                let (val_slot, next_val) = {
                    let q = self.v3_queues.get_mut(&hdr.queue).unwrap();
                    q.2 += 1;
                    (q.0, q.2)
                };
                if self.v3_auto_retire {
                    self.v3_page_box.slots[val_slot as usize] = next_val;
                    for pt in signals {
                        if let Some((eslot, eval)) = self.v3_events.get_mut(&pt.handle) {
                            if pt.value > *eval {
                                *eval = pt.value;
                                self.v3_page_box.slots[*eslot as usize] = pt.value;
                            }
                        }
                    }
                }
                let rep = v3::GpuSubmitted { value: next_val };
                output.copy_from_slice(as_bytes(&rep));
                Ok(size_of::<v3::GpuSubmitted>())
            }
            v3::method::WAIT => {
                if input.len() < size_of::<v3::GpuWait>() || !output.is_empty() {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_BAD_ARGUMENT,
                    });
                }
                let mut hdr = v3::GpuWait::default();
                crate::abi::as_bytes_mut(&mut hdr).copy_from_slice(&input[..16]);
                if hdr.count == 0
                    || (hdr.flags & !v3::wait_flags::ANY) != 0
                    || input.len() != 16 + (hdr.count as usize) * 16
                {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_BAD_ARGUMENT,
                    });
                }
                self.v3_wait_calls += 1;
                if self.v3_page_box.lost != 0 {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_ABORTED,
                    });
                }
                let mut reached = 0u32;
                for i in 0..(hdr.count as usize) {
                    let mut pt = v3::GpuPoint::default();
                    crate::abi::as_bytes_mut(&mut pt)
                        .copy_from_slice(&input[16 + i * 16..16 + (i + 1) * 16]);
                    let slot = if let Some(&(vs, _, _)) = self.v3_queues.get(&pt.handle) {
                        vs
                    } else if let Some(&(es, _)) = self.v3_events.get(&pt.handle) {
                        es
                    } else {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    };
                    if self.v3_page_box.slots[slot as usize] >= pt.value {
                        reached += 1;
                    }
                }
                let ok = if (hdr.flags & v3::wait_flags::ANY) != 0 {
                    reached != 0
                } else {
                    reached == hdr.count
                };
                if ok {
                    Ok(0)
                } else {
                    Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_TIMEOUT,
                    })
                }
            }
            v3::method::CLOSE => {
                if input.len() != size_of::<v3::GpuHandle>() || !output.is_empty() {
                    return Err(XnuAdrenoError::AbiMismatch("bad v3 Close size"));
                }
                let mut req = v3::GpuHandle::default();
                crate::abi::as_bytes_mut(&mut req).copy_from_slice(input);
                self.v3_close_calls += 1;
                if self.bos.remove(&req.handle).is_some() {
                    self.v3_bo_states.remove(&req.handle);
                    self.v3_surface_bos.remove(&req.handle);
                    self.v3_sparse_bos.remove(&req.handle);
                    Ok(0)
                } else if self.v3_queues.remove(&req.handle).is_some() {
                    Ok(0)
                } else if self.v3_events.remove(&req.handle).is_some() {
                    Ok(0)
                } else {
                    Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_BAD_ARGUMENT,
                    })
                }
            }
            v3::method::BO_SPARSE_BIND if abi_ver == 1 => {
                if input.len() < size_of::<v3::GpuBoSparseBind>() || !output.is_empty() {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_BAD_ARGUMENT,
                    });
                }
                let mut hdr = v3::GpuBoSparseBind::default();
                crate::abi::as_bytes_mut(&mut hdr).copy_from_slice(&input[..16]);
                if hdr.count == 0
                    || (hdr.count as usize) > v3::GPU_SPARSE_MAX_OPS
                    || hdr.flags != 0
                    || input.len() != 16 + (hdr.count as usize) * size_of::<v3::GpuSparseBindOp>()
                {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_BAD_ARGUMENT,
                    });
                }
                let Some(&dst_bytes) = self.v3_sparse_bos.get(&hdr.bo) else {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_BAD_ARGUMENT,
                    });
                };
                let mut ops = Vec::with_capacity(hdr.count as usize);
                for i in 0..(hdr.count as usize) {
                    let mut op = v3::GpuSparseBindOp::default();
                    crate::abi::as_bytes_mut(&mut op).copy_from_slice(&input[16 + i * 32..16 + (i + 1) * 32]);
                    if op.bytes == 0
                        || ((op.dst_offset | op.bytes) & 4095) != 0
                        || op.dst_offset > dst_bytes
                        || op.bytes > dst_bytes - op.dst_offset
                    {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    }
                    if op.src_bo != 0 {
                        let Some(src) = self.bos.get(&op.src_bo) else {
                            return Err(XnuAdrenoError::IoKitError {
                                method: abi_method,
                                status: K_IORETURN_BAD_ARGUMENT,
                            });
                        };
                        if self.v3_sparse_bos.contains_key(&op.src_bo)
                            || (op.src_offset & 4095) != 0
                            || op.src_offset > src.bytes as u64
                            || op.bytes > (src.bytes as u64) - op.src_offset
                        {
                            return Err(XnuAdrenoError::IoKitError {
                                method: abi_method,
                                status: K_IORETURN_BAD_ARGUMENT,
                            });
                        }
                    } else if op.src_offset != 0 {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    }
                    ops.push(op);
                }
                self.v3_sparse_binds.push((hdr.bo, ops));
                Ok(0)
            }
            v3::method::BIND if abi_ver >= 2 => {
                if input.len() < size_of::<v3::GpuBind>()
                    || input.len() > v3::GPU_MAX_INPUT
                    || output.len() != size_of::<v3::GpuSubmitted>()
                {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_BAD_ARGUMENT,
                    });
                }
                let mut hdr = v3::GpuBind::default();
                crate::abi::as_bytes_mut(&mut hdr).copy_from_slice(&input[..32]);
                let expected = 32
                    + (usize::from(hdr.waits) + usize::from(hdr.signals)) * 16
                    + usize::from(hdr.ranges) * 12;
                if hdr.zero != 0 || hdr.ranges == 0 || input.len() != expected {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_BAD_ARGUMENT,
                    });
                }
                if !self.v3_queues.contains_key(&hdr.queue) {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_BAD_ARGUMENT,
                    });
                }
                let Some(&dst_bytes) = self.v3_sparse_bos.get(&hdr.bo) else {
                    return Err(XnuAdrenoError::IoKitError {
                        method: abi_method,
                        status: K_IORETURN_BAD_ARGUMENT,
                    });
                };
                let mem_bytes = if hdr.memory != 0 {
                    let Some(mem) = self.bos.get(&hdr.memory) else {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    };
                    if self.v3_sparse_bos.contains_key(&hdr.memory)
                        || self.v3_surface_bos.contains_key(&hdr.memory)
                        || self.v3_bo_states.get(&hdr.memory) != Some(&v3::bo_state::KEEP)
                    {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    }
                    mem.bytes as u64
                } else {
                    0u64
                };
                let mut off = 32usize;
                for _ in 0..hdr.waits {
                    let mut pt = v3::GpuPoint::default();
                    crate::abi::as_bytes_mut(&mut pt).copy_from_slice(&input[off..off + 16]);
                    off += 16;
                    if !self.v3_queues.contains_key(&pt.handle) && !self.v3_events.contains_key(&pt.handle) {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    }
                }
                let mut signals = Vec::with_capacity(usize::from(hdr.signals));
                for _ in 0..hdr.signals {
                    let mut pt = v3::GpuPoint::default();
                    crate::abi::as_bytes_mut(&mut pt).copy_from_slice(&input[off..off + 16]);
                    off += 16;
                    if !self.v3_events.contains_key(&pt.handle) {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    }
                    signals.push(pt);
                }
                let mut ranges = Vec::with_capacity(usize::from(hdr.ranges));
                let mut prev_end: u64 = 0;
                for _ in 0..hdr.ranges {
                    let mut r = v3::GpuBindRange::default();
                    crate::abi::as_bytes_mut(&mut r).copy_from_slice(&input[off..off + 12]);
                    off += 12;
                    let page = u64::from(r.page);
                    let pages = u64::from(r.pages);
                    let mem_page = u64::from(r.memory_page);
                    if pages == 0
                        || page < prev_end
                        || page.saturating_add(pages).saturating_mul(4096) > dst_bytes
                        || if hdr.memory != 0 {
                            mem_page.saturating_add(pages).saturating_mul(4096) > mem_bytes
                        } else {
                            mem_page != 0
                        }
                    {
                        return Err(XnuAdrenoError::IoKitError {
                            method: abi_method,
                            status: K_IORETURN_BAD_ARGUMENT,
                        });
                    }
                    prev_end = page + pages;
                    ranges.push(r);
                }
                self.v3_v2_binds.push((hdr.queue, hdr.bo, hdr.memory, ranges));
                let (val_slot, next_val) = {
                    let q = self.v3_queues.get_mut(&hdr.queue).unwrap();
                    q.2 += 1;
                    (q.0, q.2)
                };
                if self.v3_auto_retire {
                    self.v3_page_box.slots[val_slot as usize] = next_val;
                    for pt in signals {
                        if let Some((eslot, eval)) = self.v3_events.get_mut(&pt.handle) {
                            if pt.value > *eval {
                                *eval = pt.value;
                                self.v3_page_box.slots[*eslot as usize] = pt.value;
                            }
                        }
                    }
                }
                let rep = v3::GpuSubmitted { value: next_val };
                output.copy_from_slice(as_bytes(&rep));
                Ok(size_of::<v3::GpuSubmitted>())
            }
            _ => Err(XnuAdrenoError::UnsupportedMethod(abi_method)),
        }
    }

    fn map_status_page(&mut self) -> Option<*const NativeAdrenoSharedStatus> {
        if !self.direct_abi && (self.params_flags & params_flags::STATUS_PAGE) != 0 {
            Some(&*self.status_page_box as *const NativeAdrenoSharedStatus)
        } else {
            None
        }
    }

    fn map_fence_page(&mut self) -> Option<*const NativeAdrenoAbiFencePage> {
        if self.direct_abi
            && self.fence_page_box.magic == fence_page::MAGIC
            && self.fence_page_box.version == fence_page::VERSION
        {
            Some(&*self.fence_page_box as *const NativeAdrenoAbiFencePage)
        } else {
            None
        }
    }
}
