// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Exact `#[repr(C)]` Rust bindings for UniXNU `NativeAdrenoABI.h` v2 and `NativeGOPWire.h` v1.
//! Every struct size is checked at compile time against the kernel headers' `static_assert`s.

use core::mem::size_of;

pub const NATIVE_ADRENO_ABI_VERSION: u32 = 2;
pub const NATIVE_ADRENO_ABI_MAX_BUFFERS: usize = 128;
pub const NATIVE_ADRENO_ABI_SCOPED_MAX_BUFFERS: usize = 160;
pub const NATIVE_ADRENO_ABI_MAX_MANIFEST_ACCESSES: usize = 40;
pub const NATIVE_ADRENO_ABI_MAX_MANIFEST_LEGACY_ACCESSES: usize = 60;
/// Method 21 (`NativeAdrenoMethodSubmitManifestFlex`) limits: IBs, accesses, IBs + accesses, record bytes.
pub const NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_BUFFERS: usize = 32;
pub const NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ACCESSES: usize = 160;
pub const NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ENTRIES: usize = 168;
pub const NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_WIRE_BYTES: usize = 4080;
pub const NATIVE_ADRENO_SUBMIT_SCOPED_IMPORTS: u32 = 0x8000_0000;
pub const NATIVE_ADRENO_SUBMIT_SCOPED_IMPORT_MASK: u32 = 0x0000_FFFF;
pub const NATIVE_ADRENO_ABI_METADATA_BYTES: usize = 64;
pub const NATIVE_ADRENO_NOTE_WORDS: usize = 30;

pub const NATIVE_ADRENO_PLUGIN_OPEN_TYPE: u32 = 0x4147; // 'AG'
pub const NATIVE_ADRENO_HANDOFF_OPEN_TYPE: u32 = 0x4148; // 'AH'
pub const NATIVE_ADRENO_TUNNEL_MAGIC: u32 = 0x4E54_4E4C; // 'NTNL'
pub const NATIVE_ADRENO_HANDOFF_BASE: u32 = 0x7000;
pub const NATIVE_ADRENO_SCANOUT_TYPE: u32 = 0x5343; // 'SC'

pub mod method {
    pub const QUERY: u32 = 1;
    pub const BO_ALLOC: u32 = 2;
    pub const BO_MAP: u32 = 3;
    pub const BO_FREE: u32 = 4;
    pub const SUBMIT: u32 = 5;
    pub const WAIT_FENCE: u32 = 6;
    pub const GET_TIMESTAMP: u32 = 7;
    pub const GET_STATUS: u32 = 8;
    pub const SET_METADATA: u32 = 9;
    pub const GET_METADATA: u32 = 10;
    pub const CREATE_QUEUE: u32 = 11;
    pub const CLOSE_QUEUE: u32 = 12;
    pub const BO_CPU_MAP: u32 = 13;
    pub const BO_CPU_UNMAP: u32 = 14;
    pub const GET_DEVICE_INFO: u32 = 15;
    pub const BO_IMPORT: u32 = 16;
    /// UniXNU tunnel selector 17 (`NativeAdrenoAbiPriority`). Collides with Sm8750Gpu `DISPLAY_HOLD`.
    pub const SET_PRIORITY: u32 = 17;
    /// Sm8750Gpu direct IOKit selector 17 (`NativeAdrenoAbiDisplayHold` -> `NativeAdrenoAbiDisplayHoldReply`).
    /// Only valid on Direct (`Sm8750Gpu`) transports.
    pub const DISPLAY_HOLD: u32 = 17;
    pub const NOTE: u32 = 18;
    pub const SUBMIT_MANIFEST: u32 = 19;
    pub const GET_SURFACE_GEN: u32 = 20;
    pub const SUBMIT_MANIFEST_FLEX: u32 = 21;
}

pub mod params_flags {
    pub const HOST_IMPORT: u32 = 1;
    pub const OWNED_COHERENT: u32 = 2;
    /// UniXNU tunnel bit 2: memory pressure. Collides with Sm8750Gpu `GPU_PRIVATE`.
    pub const MEMORY_PRESSURE: u32 = 4;
    /// Sm8750Gpu direct ABI bit 2 (`NativeAdrenoParamsGpuPrivate`): GPU-private BoAlloc accepted.
    pub const GPU_PRIVATE: u32 = 4;
    pub const SUBMIT_MANIFEST: u32 = 8;
    pub const SUBMIT_MANIFEST_SEED: u32 = 16;
    pub const STATUS_PAGE: u32 = 32;
    /// Method 21 (`NativeAdrenoAbiSubmitManifestFlexHdr` + packed IBs and accesses) accepted.
    pub const SUBMIT_MANIFEST_FLEX: u32 = 64;
    /// Non-compositor client `VM_WIMG_DEFAULT` RW host imports (including `ExternalIoSurface`) may
    /// request hardware-coherent WB inner-shareable SMMU mappings (`writeback=1, shareability=3`).
    pub const IMPORT_RW_COHERENT: u32 = 128;
    /// `BO_MAP` accepts `reserved = map_flag::REQUIRE_UNCACHED` (`writeback=0, shareability=2`, RW import)
    /// and returns `Ok` iff kernel pmap verified every page is `owner_uncached` (WC/non-cacheable), else
    /// `kIOReturnUnsupported` (`0xe00002c7`) without mapping.
    pub const IMPORT_UNCACHED_PROBE: u32 = 256;
    /// 2-bit DPU UBWC 4.0 direct-scanout mode (0=unset/off, 1=apps, 2=all) advertised via
    /// `NativeAdreno` IOKit `QUERY` so sandboxed iOS clients do not rely on custom `hw.*` sysctls.
    pub const DPU_UBWC_MODE_SHIFT: u32 = 10;
    pub const DPU_UBWC_MODE_MASK: u32 = 3;
    /// Sm8750Gpu Direct ABI bit 12: kernel supports live GPU/VM memory pressure reporting via bit 13
    /// (separate from bit 2 which is `GPU_PRIVATE` on Sm8750Gpu).
    pub const DIRECT_MEMORY_PRESSURE_CAP: u32 = 1 << 12;
    /// Sm8750Gpu Direct ABI bit 13: live GPU/VM memory pressure active; userspace should trim idle BO pools.
    pub const DIRECT_MEMORY_PRESSURE_ACTIVE: u32 = 1 << 13;
}

pub mod manifest_flags {
    pub const HAS_MANIFEST: u32 = 1 << 0;
    pub const COMPLETE: u32 = 1 << 1;
    pub const HAS_CPU_TAGS: u32 = 1 << 2;
    pub const REASON_SHIFT: u32 = 8;
    pub const REASON_MASK: u32 = 0xFF;
    pub const KNOWN_MASK: u32 = HAS_MANIFEST | COMPLETE | HAS_CPU_TAGS | (REASON_MASK << REASON_SHIFT);
    pub const REASON_UNRESOLVED_LEASE: u32 = 1 << 0; // kernel NativeAdrenoVm.cpp s[4] (inc[1] unbound)
    pub const REASON_TOO_MANY_ACCESSES: u32 = 1 << 4; // kernel NativeAdrenoVm.cpp s[8] (trunc, line 1000/1213)
}

pub mod access_flags {
    pub const PAGE_COUNT_MASK: u32 = 0x3FFF_FFFF;
    pub const READ: u32 = 1 << 30;
    pub const WRITE: u32 = 1 << 31;
}

pub mod status_page {
    pub const MEMORY_TYPE: u32 = 0x5354_4154; // 'STAT'
    pub const MAGIC: u32 = 0x4144_5253; // 'ADRS'
    pub const VERSION: u32 = 1;
    pub const FLAG_IRQ_RETIRE: u32 = 1 << 0;
    pub const FLAG_POISONED: u32 = 1 << 1;
    pub const FLAG_PREEMPTION: u32 = 1 << 2;
}

/// Sm8750Gpu read-only shared retired-fence page (`NativeAdrenoFencePageType = 'FN'`, ABI v2).
pub mod fence_page {
    pub const MEMORY_TYPE: u32 = 0x464E; // 'FN'
    pub const MAGIC: u32 = 0x464E_4331; // 'FNC1'
    pub const VERSION: u32 = 2;
    pub const FLAG_LOST: u32 = 1 << 0;
    pub const FLAG_POLLING: u32 = 1 << 1;
    pub const FLAG_RECOVERING: u32 = 1 << 2;
}

/// Sm8750Gpu `DisplayHold` selector 17 operations (`DisplayHold.h`).
pub mod display_hold_op {
    pub const TAKE_OR_END: u32 = 0;
    pub const ABANDON: u32 = 1;
    pub const NOTE_SYNC: u32 = 2;
}

/// Sm8750Gpu `NativeAdrenoAbiBoAlloc::contiguous` mode flags.
pub mod bo_alloc_flags {
    pub const ORDINARY: u32 = 0;
    pub const CONTIGUOUS: u32 = 1;
    pub const GPU_PRIVATE: u32 = 4;
}

pub mod device_flags {
    pub const CLIENT_IOVA: u32 = 1;
    pub const CACHED_COHERENT: u32 = 2;
}

pub mod map_perm {
    pub const READ: u32 = 1 << 0;
    pub const WRITE: u32 = 1 << 1;
    pub const SHARE_OUTER: u32 = 2;
    pub const SHARE_INNER: u32 = 3;
}

pub mod map_flag {
    /// `NativeAdrenoAbiBoMap::reserved` flag requiring kernel-verified `ownerUncached` (WC/NC) RW import.
    pub const REQUIRE_UNCACHED: u32 = 1;
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiParams {
    pub abi_version: u32,
    pub input_bits: u32,
    pub output_bits: u32,
    pub flags: u32,
    pub max_bo_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiBoAlloc {
    pub bytes: u64,
    pub align_log2: u32,
    pub contiguous: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiBoAllocReply {
    pub handle: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiBoImport {
    pub address: u64,
    pub bytes: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiBoMap {
    pub handle: u64,
    pub iova: u64,
    pub permissions: u32,
    pub writeback: u32,
    pub shareability: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiBoMapReply {
    pub iova: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiBoFree {
    pub handle: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiSubmitBuffer {
    pub handle: u64,
    pub iova: u64,
    pub bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiSubmit {
    pub buffer_count: u32,
    pub reserved: u32,
    pub queue: u64,
    pub wait_fence: u64,
    pub wait_timeout_ns: u64,
    pub buffers: [NativeAdrenoAbiSubmitBuffer; NATIVE_ADRENO_ABI_MAX_BUFFERS],
}

impl Default for NativeAdrenoAbiSubmit {
    fn default() -> Self {
        Self {
            buffer_count: 0,
            reserved: 0,
            queue: 0,
            wait_fence: 0,
            wait_timeout_ns: 0,
            buffers: [NativeAdrenoAbiSubmitBuffer::default(); NATIVE_ADRENO_ABI_MAX_BUFFERS],
        }
    }
}

/// Optional scoped-import submit wire struct (3872 bytes, max 160 entries). Trailing entries
/// `buffers[buffer_count .. buffer_count + import_count]` list only touched host-imported BOs
/// with `iova = 0` and `bytes = 1 (read) | 3 (read+write)` so kernels supporting scoped
/// maintenance skip full-VM sweeps (older kernels return kIOReturnBadArgument and fall back
/// automatically to the legacy 3104-byte NativeAdrenoAbiSubmit).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiSubmitScoped {
    pub buffer_count: u32,
    pub reserved: u32,
    pub queue: u64,
    pub wait_fence: u64,
    pub wait_timeout_ns: u64,
    pub buffers: [NativeAdrenoAbiSubmitBuffer; NATIVE_ADRENO_ABI_SCOPED_MAX_BUFFERS],
}

impl Default for NativeAdrenoAbiSubmitScoped {
    fn default() -> Self {
        Self {
            buffer_count: 0,
            reserved: 0,
            queue: 0,
            wait_fence: 0,
            wait_timeout_ns: 0,
            buffers: [NativeAdrenoAbiSubmitBuffer::default(); NATIVE_ADRENO_ABI_SCOPED_MAX_BUFFERS],
        }
    }
}

const _: () = {
    assert!(size_of::<NativeAdrenoAbiSubmitScoped>() == 3872);
};

/// Legacy M4.7 Method 19 submit manifest access entry (16 bytes, `HasCpuTags == 0`).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiSubmitAccessLegacy {
    pub handle: u64,
    pub offset_pages: u32,
    pub pages_and_flags: u32,
}

/// Upstream `UniXNU/Adreno740` Method 19 submit manifest access entry (24 bytes, `HasCpuTags == 1`).
/// `cpu_tag`: 0 = untracked/always clean; `bit63=1 | ((cpu_gen & 0x7fff_ffff) << 32) | iosurface_seed`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiSubmitAccess {
    pub handle: u64,
    pub offset_pages: u32,
    pub pages_and_flags: u32,
    pub cpu_tag: u64,
}

/// Upstream `UniXNU/Adreno740` Method 19 (`NativeAdrenoMethodSubmitManifest`) 4,080-byte request.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiSubmitManifest {
    pub base: NativeAdrenoAbiSubmit,
    pub manifest_flags: u32,
    pub access_count: u32,
    pub manifest_seq: u64,
    pub accesses: [NativeAdrenoAbiSubmitAccess; NATIVE_ADRENO_ABI_MAX_MANIFEST_ACCESSES],
}

impl Default for NativeAdrenoAbiSubmitManifest {
    fn default() -> Self {
        Self {
            base: NativeAdrenoAbiSubmit::default(),
            manifest_flags: 0,
            access_count: 0,
            manifest_seq: 0,
            accesses: [NativeAdrenoAbiSubmitAccess::default(); NATIVE_ADRENO_ABI_MAX_MANIFEST_ACCESSES],
        }
    }
}

/// Upstream `UniXNU/Adreno740` Method 21 (`NativeAdrenoMethodSubmitManifestFlex`) header: followed by
/// `buffer_count` (`1..=32`) `NativeAdrenoAbiSubmitBuffer` and `access_count` (`0..=160`, at most 168
/// entries in all) `NativeAdrenoAbiSubmitAccess`; the record is exactly `48 + 24 * entries` bytes.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiSubmitManifestFlexHdr {
    pub buffer_count: u32,
    pub access_count: u32,
    pub manifest_flags: u32,
    pub reserved: u32,
    pub queue: u64,
    pub wait_fence: u64,
    pub wait_timeout_ns: u64,
    pub manifest_seq: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiSurfaceGenQuery {
    pub handle: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiSurfaceGenReply {
    pub surface_gen: u64,
}

/// M4.9 R2-1: 64-byte seqlock cache-line record at offset 0 of the RO `STAT` shared status page.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoSharedStatus {
    pub magic: u32,
    pub version: u32,
    pub seq: u32,
    pub flags: u32,
    pub submitted: u32,
    pub global_retired: u32,
    pub ring_retired: [u32; 2],
    pub fault_epoch: u32,
    pub suspends: u32,
    pub recovery_epoch: u32,
    pub reserved: [u32; 5],
}

/// Sm8750Gpu read-only shared retired-fence page (24 bytes, mapped via `0x464E` `'FN'` with `kIOMapReadOnly`).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiFencePage {
    pub magic: u32,
    pub version: u32,
    pub retired: u32,
    pub flags: u32,
    pub epoch: u32,
    pub reserved: u32,
}

/// Sm8750Gpu selector 17 `DisplayHold` input record (16 bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiDisplayHold {
    pub ticket: u64,
    pub op: u32,
    pub reserved: u32,
}

/// Sm8750Gpu selector 17 `DisplayHold` reply record (8 bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiDisplayHoldReply {
    pub ticket: u64,
}

const _: () = {
    assert!(size_of::<NativeAdrenoAbiSubmitAccessLegacy>() == 16);
    assert!(size_of::<NativeAdrenoAbiSubmitAccess>() == 24);
    assert!(
        size_of::<NativeAdrenoAbiSubmitAccessLegacy>() * NATIVE_ADRENO_ABI_MAX_MANIFEST_LEGACY_ACCESSES
            == size_of::<NativeAdrenoAbiSubmitAccess>() * NATIVE_ADRENO_ABI_MAX_MANIFEST_ACCESSES
    );
    assert!(size_of::<NativeAdrenoAbiSubmitManifest>() == 4080);
    assert!(size_of::<NativeAdrenoAbiSubmitManifestFlexHdr>() == 48);
    assert!(
        size_of::<NativeAdrenoAbiSubmitManifestFlexHdr>()
            + size_of::<NativeAdrenoAbiSubmitAccess>() * NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_ENTRIES
            == NATIVE_ADRENO_ABI_MAX_MANIFEST_FLEX_WIRE_BYTES
    );
    assert!(size_of::<NativeAdrenoAbiSubmitBuffer>() == size_of::<NativeAdrenoAbiSubmitAccess>());
    assert!(size_of::<NativeAdrenoAbiSurfaceGenQuery>() == 8);
    assert!(size_of::<NativeAdrenoAbiSurfaceGenReply>() == 8);
    assert!(size_of::<NativeAdrenoSharedStatus>() == 64);
    assert!(size_of::<NativeAdrenoAbiFencePage>() == 24);
    assert!(size_of::<NativeAdrenoAbiDisplayHold>() == 16);
    assert!(size_of::<NativeAdrenoAbiDisplayHoldReply>() == 8);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiMetadata {
    pub handle: u64,
    pub bytes: u32,
    pub reserved: u32,
    pub text: [u8; NATIVE_ADRENO_ABI_METADATA_BYTES],
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiSubmitReply {
    pub fence: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiWaitFence {
    pub fence: u64,
    pub timeout_ns: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiTimestamp {
    pub ticks: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiBoCpuMap {
    pub handle: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiBoCpuMapReply {
    pub token: u32,
    pub reserved: u32,
    pub bytes: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiBoCpuUnmap {
    pub handle: u64,
    pub token: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiPriority {
    pub foreground: u32,
    pub background: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiNote {
    pub kind: u32,
    pub count: u32,
    pub words: [u32; NATIVE_ADRENO_NOTE_WORDS],
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiQueue {
    pub queue: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiQueueReply {
    pub queue: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiStatus {
    pub faults: u64,
    pub suspends: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NativeAdrenoAbiDeviceInfo {
    pub chip_id: u32,
    pub gmem_bytes: u32,
    pub gmem_base: u64,
    pub uche_trap_base: u64,
    pub va_start: u64,
    pub va_size: u64,
    pub highest_bank_bit: u32,
    pub ubwc_swizzle: u32,
    pub macrotile_mode: u32,
    pub ubwc_version: u32,
    pub flags: u32,
    pub reserved: u32,
}

// ---- NativeGOPWire.h v1 ----
pub const NGP_VERSION: u32 = 1;
pub const NGP_BGRX8888: u32 = 1;
pub const NGP_RGBA16F_LINEAR: u32 = 2;
pub const NGP_RGBA16F_ENCODED: u32 = 3;

pub const NGP_METHOD_MODE: u32 = 0;
pub const NGP_METHOD_PRESENT: u32 = 1;
pub const NGP_METHOD_WAIT_SWAP: u32 = 2;
pub const NGP_METHOD_COMPLETE_SWAP: u32 = 3;
pub const NGP_MEMORY_SCANOUT_RW: u32 = 1;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NgpMode {
    pub version: u32,
    pub format: u32,
    pub width: u64,
    pub height: u64,
    pub stride: u64,
    pub bytes: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NgpPresent {
    pub address: u64,
    pub bytes: u64,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NgpTransfer {
    pub sequence: u64,
    pub bytes: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NgpWait {
    pub timeout_ms: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NgpSwap {
    pub sequence: u64,
    pub address: u64,
    pub bytes: u64,
    pub stride: u64,
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NgpComplete {
    pub sequence: u64,
    pub status: u32,
    pub reserved: u32,
}

// Compile-time size proofs matching NativeAdrenoABI.h:166-181 and NativeGOPWire.h:18-19!
const _: () = {
    assert!(size_of::<NativeAdrenoAbiDeviceInfo>() == 64);
    assert!(size_of::<NativeAdrenoAbiParams>() == 24);
    assert!(size_of::<NativeAdrenoAbiBoAlloc>() == 16);
    assert!(size_of::<NativeAdrenoAbiBoAllocReply>() == 8);
    assert!(size_of::<NativeAdrenoAbiBoMap>() == 32);
    assert!(size_of::<NativeAdrenoAbiBoMapReply>() == 8);
    assert!(size_of::<NativeAdrenoAbiBoFree>() == 8);
    assert!(size_of::<NativeAdrenoAbiBoImport>() == 16);
    assert!(size_of::<NativeAdrenoAbiSubmitBuffer>() == 24);
    assert!(size_of::<NativeAdrenoAbiSubmit>() == 32 + 24 * NATIVE_ADRENO_ABI_MAX_BUFFERS);
    assert!(size_of::<NativeAdrenoAbiBoCpuMap>() == 8);
    assert!(size_of::<NativeAdrenoAbiBoCpuMapReply>() == 16);
    assert!(size_of::<NativeAdrenoAbiBoCpuUnmap>() == 16);
    assert!(size_of::<NativeAdrenoAbiQueue>() == 8);
    assert!(size_of::<NativeAdrenoAbiQueueReply>() == 8);
    assert!(size_of::<NativeAdrenoAbiMetadata>() == 80);
    assert!(size_of::<NativeAdrenoAbiWaitFence>() == 16);
    assert!(size_of::<NativeAdrenoAbiTimestamp>() == 8);
    assert!(size_of::<NativeAdrenoAbiStatus>() == 16);
    assert!(size_of::<NativeAdrenoAbiPriority>() == 8);
    assert!(size_of::<NativeAdrenoAbiNote>() == 128);
    assert!(size_of::<NgpWait>() == 8);
    assert!(size_of::<NgpSwap>() == 48);
    assert!(size_of::<NgpComplete>() == 16);
    assert!(size_of::<NgpMode>() == 40);
    assert!(size_of::<NgpPresent>() == 32);
    assert!(size_of::<NgpTransfer>() == 16);
};

/// Marker trait for verified zero-padding `#[repr(C)]` NativeAdrenoABI wire types (`C2-P2`).
///
/// # Safety
/// Implementors MUST be `#[repr(C)]` POD structs with zero uninitialized padding bytes and all
/// bit patterns valid.
pub unsafe trait AbiWirePod: Copy {}

unsafe impl AbiWirePod for NativeAdrenoAbiParams {}
unsafe impl AbiWirePod for NativeAdrenoAbiDeviceInfo {}
unsafe impl AbiWirePod for NativeAdrenoAbiQueue {}
unsafe impl AbiWirePod for NativeAdrenoAbiQueueReply {}
unsafe impl AbiWirePod for NativeAdrenoAbiBoAlloc {}
unsafe impl AbiWirePod for NativeAdrenoAbiBoAllocReply {}
unsafe impl AbiWirePod for NativeAdrenoAbiBoImport {}
unsafe impl AbiWirePod for NativeAdrenoAbiBoMap {}
unsafe impl AbiWirePod for NativeAdrenoAbiBoMapReply {}
unsafe impl AbiWirePod for NativeAdrenoAbiBoCpuMap {}
unsafe impl AbiWirePod for NativeAdrenoAbiBoCpuMapReply {}
unsafe impl AbiWirePod for NativeAdrenoAbiBoCpuUnmap {}
unsafe impl AbiWirePod for NativeAdrenoAbiBoFree {}
unsafe impl AbiWirePod for NativeAdrenoAbiSubmitBuffer {}
unsafe impl AbiWirePod for NativeAdrenoAbiSubmit {}
unsafe impl AbiWirePod for NativeAdrenoAbiSubmitScoped {}
unsafe impl AbiWirePod for NativeAdrenoAbiSubmitAccessLegacy {}
unsafe impl AbiWirePod for NativeAdrenoAbiSubmitAccess {}
unsafe impl AbiWirePod for NativeAdrenoAbiSubmitManifest {}
unsafe impl AbiWirePod for NativeAdrenoAbiSubmitManifestFlexHdr {}
unsafe impl AbiWirePod for NativeAdrenoAbiSurfaceGenQuery {}
unsafe impl AbiWirePod for NativeAdrenoAbiSurfaceGenReply {}
unsafe impl AbiWirePod for NativeAdrenoSharedStatus {}
unsafe impl AbiWirePod for NativeAdrenoAbiFencePage {}
unsafe impl AbiWirePod for NativeAdrenoAbiDisplayHold {}
unsafe impl AbiWirePod for NativeAdrenoAbiDisplayHoldReply {}
unsafe impl AbiWirePod for NativeAdrenoAbiSubmitReply {}
unsafe impl AbiWirePod for NativeAdrenoAbiWaitFence {}
unsafe impl AbiWirePod for NativeAdrenoAbiMetadata {}
unsafe impl AbiWirePod for NativeAdrenoAbiTimestamp {}
unsafe impl AbiWirePod for NativeAdrenoAbiStatus {}
unsafe impl AbiWirePod for NativeAdrenoAbiPriority {}
unsafe impl AbiWirePod for NativeAdrenoAbiNote {}
unsafe impl AbiWirePod for NgpWait {}
unsafe impl AbiWirePod for NgpSwap {}
unsafe impl AbiWirePod for NgpComplete {}
unsafe impl AbiWirePod for NgpMode {}
unsafe impl AbiWirePod for NgpPresent {}
unsafe impl AbiWirePod for NgpTransfer {}

#[inline]
pub fn as_bytes<T: AbiWirePod>(val: &T) -> &[u8] {
    unsafe { core::slice::from_raw_parts((val as *const T).cast::<u8>(), size_of::<T>()) }
}

#[inline]
pub fn as_bytes_mut<T: AbiWirePod>(val: &mut T) -> &mut [u8] {
    unsafe { core::slice::from_raw_parts_mut((val as *mut T).cast::<u8>(), size_of::<T>()) }
}

// ============================================================================
// Sm8750Gpu `gpu_abi.h` v3 (`GpuOpenType = 0x4133`, 10-method ABI)
// Exact `#[repr(C)]` bindings verified at compile time against `gpu_abi.h`.
// ============================================================================
pub mod v3 {
    use core::mem::{offset_of, size_of};

    use super::AbiWirePod;

    pub const GPU_OPEN_TYPE: u32 = 0x4133;
    pub const GPU_ABI_VERSION_V2: u32 = 2;
    pub const GPU_OPEN_TYPE_V2: u32 = 0x4133_0000 | GPU_ABI_VERSION_V2;
    pub const GPU_MAX_INPUT: usize = 4096;
    pub const GPU_PAGE_BYTES: usize = 16384;
    pub const GPU_PAGE_SLOTS: usize = (GPU_PAGE_BYTES - 64) / 8;
    pub const GPU_INFO_CACHED: u32 = 1;
    pub const GPU_INFO_SPARSE: u32 = 2;
    pub const GPU_INFO_SPARSE_PRR: u32 = 4;
    /// `GpuAbiVersion = 2` (`0x41330002`) `GpuInfo::flags` bit 1: hardware ray intersection fuse active.
    pub const GPU_INFO_RAY_TRACING: u32 = 2;
    /// `GpuAbiVersion = 2` (`0x41330002`) `GpuIb::zero` (flags) bit 0: IB begins a command buffer.
    pub const GPU_IB_BEGINS: u32 = 1;
    /// Maximum 16-byte entries (`ibs + surfaces + waits + signals`) fitting after `GpuSubmit` (16 B) in 4096 B.
    pub const GPU_SUBMIT_MAX_ENTRIES: usize = (GPU_MAX_INPUT - size_of::<GpuSubmit>()) / 16;
    /// Maximum `GpuPoint` entries fitting after `GpuWait` (16 B) in 4096 B.
    pub const GPU_WAIT_MAX_POINTS: usize = (GPU_MAX_INPUT - size_of::<GpuWait>()) / size_of::<GpuPoint>();
    /// Maximum `GpuSparseBindOp` entries fitting after `GpuBoSparseBind` (16 B) in 4096 B.
    pub const GPU_SPARSE_MAX_OPS: usize = (GPU_MAX_INPUT - size_of::<GpuBoSparseBind>()) / size_of::<GpuSparseBindOp>();
    /// Maximum `GpuBindRange` entries fitting after `GpuBind` (32 B) in 4096 B (with 0 waits/signals).
    pub const GPU_BIND_MAX_RANGES: usize = (GPU_MAX_INPUT - size_of::<GpuBind>()) / size_of::<GpuBindRange>();
    /// Maximum dwords per IB (`CP_INDIRECT_BUFFER` 20-bit IB_SIZE field).
    pub const GPU_MAX_IB_DWORDS: u32 = 0x000F_FFFF;

    pub mod method {
        pub const INFO: u32 = 0;
        pub const BO_CREATE: u32 = 1;
        pub const BO_STATE: u32 = 2;
        pub const QUEUE_CREATE: u32 = 3;
        pub const EVENT_CREATE: u32 = 4;
        pub const EVENT_EXPORT: u32 = 5;
        pub const EVENT_SIGNAL: u32 = 6;
        pub const SUBMIT: u32 = 7;
        pub const WAIT: u32 = 8;
        pub const CLOSE: u32 = 9;
        /// `0x4133` (0.15.0) synchronous sparse bind extension.
        pub const BO_SPARSE_BIND: u32 = 10;
        pub const COUNT: u32 = 11;
        /// `0x41330002` (`GpuAbiVersion = 2`) OpenGL window lookup.
        pub const WINDOW: u32 = 10;
        /// `0x41330002` (`GpuAbiVersion = 2`) OpenGL window image binding.
        pub const WINDOW_IMAGE: u32 = 11;
        /// `0x41330002` (`GpuAbiVersion = 2`) queue-ordered sparse memory bind (`GpuBind` + `GpuBindRange[]`).
        pub const BIND: u32 = 12;
        pub const COUNT_V2: u32 = 13;
    }

    pub mod bo_source {
        pub const NEW: u32 = 0;
        pub const SURFACE: u32 = 1;
        pub const PAGES: u32 = 2;
    }

    pub mod bo_flags {
        pub const CACHED: u32 = 1;
        pub const NO_CPU: u32 = 2;
        pub const GPU_READ_ONLY: u32 = 4;
        pub const UNBACKED: u32 = 8;
        pub const SPARSE: u32 = 16;
    }

    pub mod bo_state {
        pub const KEEP: u32 = 0;
        pub const VOLATILE: u32 = 1;
        pub const EMPTY: u32 = 2;
    }

    pub mod surface_access {
        pub const READ: u32 = 1;
        pub const WRITE: u32 = 2;
    }

    pub mod wait_flags {
        pub const ANY: u32 = 1;
    }

    #[inline]
    pub const fn gpu_ticks_to_ns(ticks: u64) -> u64 {
        ((ticks as u128).saturating_mul(625) / 12) as u64
    }

    #[inline]
    pub const fn ns_to_gpu_ticks(ns: u64) -> u64 {
        ((ns as u128).saturating_mul(12) / 625) as u64
    }

    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct GpuHandle {
        pub handle: u64,
    }

    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct GpuPort {
        pub name: u32,
        pub zero: u32,
    }

    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct GpuPoint {
        pub handle: u64,
        pub value: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct GpuPage {
        pub lost: u32,
        pub zero: u32,
        pub clock_zero: u64,
        pub reserved: [u64; 6],
        pub slots: [u64; GPU_PAGE_SLOTS],
    }

    impl Default for GpuPage {
        fn default() -> Self {
            Self {
                lost: 0,
                zero: 0,
                clock_zero: 0,
                reserved: [0; 6],
                slots: [0; GPU_PAGE_SLOTS],
            }
        }
    }

    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct GpuInfo {
        pub chip_id: u32,
        pub flags: u32,
        pub page: u64,
        pub gmem_base: u64,
        pub uche_trap_base: u64,
        pub gmem_bytes: u32,
        pub highest_bank_bit: u32,
        pub ubwc_swizzle: u32,
        pub ubwc_version: u32,
        pub macrotile_mode: u32,
        pub zero: u32,
        pub max_bo_bytes: u64,
        pub budget_bytes: u64,
    }

    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct GpuBoCreate {
        pub object: u64,
        pub bytes: u64,
        pub source: u32,
        pub flags: u32,
    }

    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct GpuBoCreated {
        pub handle: u64,
        pub iova: u64,
        pub cpu: u64,
        pub bytes: u64,
    }

    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct GpuBoState {
        pub handle: u64,
        pub state: u32,
        pub zero: u32,
    }

    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct GpuQueueCreated {
        pub handle: u64,
        pub value_slot: u32,
        pub fault_slot: u32,
    }

    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct GpuEventCreate {
        pub initial: u64,
        pub port: u32,
        pub zero: u32,
    }

    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct GpuEventCreated {
        pub handle: u64,
        pub value_slot: u32,
        pub zero: u32,
    }

    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct GpuSubmit {
        pub queue: u64,
        pub ibs: u16,
        pub surfaces: u16,
        pub waits: u16,
        pub signals: u16,
    }

    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct GpuIb {
        pub iova: u64,
        pub dwords: u32,
        pub zero: u32,
    }

    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct GpuSurfaceUse {
        pub bo: u64,
        pub access: u32,
        pub zero: u32,
    }

    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct GpuSubmitted {
        pub value: u64,
    }

    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct GpuWait {
        pub deadline: u64,
        pub count: u32,
        pub flags: u32,
    }

    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct GpuBoSparseBind {
        pub bo: u64,
        pub count: u32,
        pub flags: u32,
    }

    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct GpuSparseBindOp {
        pub dst_offset: u64,
        pub bytes: u64,
        pub src_bo: u64,
        pub src_offset: u64,
    }

    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct GpuBind {
        pub queue: u64,
        pub bo: u64,
        pub memory: u64,
        pub waits: u16,
        pub signals: u16,
        pub ranges: u16,
        pub zero: u16,
    }

    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct GpuBindRange {
        pub page: u32,
        pub memory_page: u32,
        pub pages: u32,
    }

    // Compile-time layout proofs matching `drivers/soc/gpu/Sm8750Gpu/gpu_abi.h` static_asserts.
    const _: () = {
        assert!(size_of::<GpuHandle>() == 8);
        assert!(size_of::<GpuPort>() == 8);
        assert!(size_of::<GpuPoint>() == 16);
        assert!(size_of::<GpuPage>() == GPU_PAGE_BYTES);
        assert!(offset_of!(GpuPage, lost) == 0);
        assert!(offset_of!(GpuPage, clock_zero) == 8);
        assert!(offset_of!(GpuPage, slots) == 64);
        assert!(size_of::<GpuInfo>() == 72);
        assert!(offset_of!(GpuInfo, page) == 8);
        assert!(offset_of!(GpuInfo, gmem_base) == 16);
        assert!(offset_of!(GpuInfo, uche_trap_base) == 24);
        assert!(offset_of!(GpuInfo, gmem_bytes) == 32);
        assert!(offset_of!(GpuInfo, ubwc_swizzle) == 40);
        assert!(offset_of!(GpuInfo, max_bo_bytes) == 56);
        assert!(offset_of!(GpuInfo, budget_bytes) == 64);
        assert!(size_of::<GpuBoCreate>() == 24);
        assert!(size_of::<GpuBoCreated>() == 32);
        assert!(size_of::<GpuBoState>() == 16);
        assert!(size_of::<GpuQueueCreated>() == 16);
        assert!(size_of::<GpuEventCreate>() == 16);
        assert!(size_of::<GpuEventCreated>() == 16);
        assert!(size_of::<GpuSubmit>() == 16);
        assert!(size_of::<GpuIb>() == 16);
        assert!(size_of::<GpuSurfaceUse>() == 16);
        assert!(size_of::<GpuSubmitted>() == 8);
        assert!(size_of::<GpuWait>() == 16);
        assert!(size_of::<GpuBoSparseBind>() == 16);
        assert!(size_of::<GpuSparseBindOp>() == 32);
        assert!(size_of::<GpuBind>() == 32);
        assert!(size_of::<GpuBindRange>() == 12);
        assert!(GPU_SUBMIT_MAX_ENTRIES == 255);
        assert!(GPU_WAIT_MAX_POINTS == 255);
        assert!(GPU_SPARSE_MAX_OPS == 127);
        assert!(GPU_BIND_MAX_RANGES == 338);
    };

    unsafe impl AbiWirePod for GpuHandle {}
    unsafe impl AbiWirePod for GpuPort {}
    unsafe impl AbiWirePod for GpuPoint {}
    unsafe impl AbiWirePod for GpuInfo {}
    unsafe impl AbiWirePod for GpuBoCreate {}
    unsafe impl AbiWirePod for GpuBoCreated {}
    unsafe impl AbiWirePod for GpuBoState {}
    unsafe impl AbiWirePod for GpuQueueCreated {}
    unsafe impl AbiWirePod for GpuEventCreate {}
    unsafe impl AbiWirePod for GpuEventCreated {}
    unsafe impl AbiWirePod for GpuSubmit {}
    unsafe impl AbiWirePod for GpuIb {}
    unsafe impl AbiWirePod for GpuSurfaceUse {}
    unsafe impl AbiWirePod for GpuSubmitted {}
    unsafe impl AbiWirePod for GpuWait {}
    unsafe impl AbiWirePod for GpuBoSparseBind {}
    unsafe impl AbiWirePod for GpuSparseBindOp {}
    unsafe impl AbiWirePod for GpuBind {}
    unsafe impl AbiWirePod for GpuBindRange {}
}
