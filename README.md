# NativeMetal (SM8750 / Adreno 830 Edition)

Independently maintained **Metal -> Adreno 740/750/830** GPU driver repository focused on Snapdragon 8 Elite (SM8750 / Adreno 830) for UniXNU on macOS 27 and iOS/iPadOS 27, with zero `metal2vulkan`, Vulkan/Turnip, or `libLLVM` dependency.

- **Branch policy**: `sm8750` is the default active branch carrying full Adreno 830 and cross-chip enhancements; `main` tracks upstream `UniXNU/NativeMetal` cleanly.
- **Pipeline**: `objc/NativeAdrenoMetalV2` -> `cpp/air-to-nir` (direct AIR 2.9 -> NIR -> IR3, atomic v3 disk cache, cross-chip `MTLBinaryArchive` / `NMBA0001` + in-memory `NMAC`) -> `rust/metal-plan` -> `cpp/pm4-a740` (Gen7 A740/A750 + Gen8 A830 emitters/descriptors/UBWC) -> `rust/backend-xnu-adreno` -> `UniXNU/Adreno740` (`Sm8750Gpu` Direct ABI on SM8750).
- **Adreno 830 (Gen8 / SM8750)**: `NmGpuProfile`-dispatched Gen8 backend pinned to Mesa `6faf5977d56f`, 12 MiB GMEM binning with VSC/LRZ/OPT-C pass fusion, UBWC 5.0 offscreen textures (47 formats, `HBB=16`, `macrotile_mode=1`), in-place DPU 12.0 UBWC 5.0 direct scanout with live Linear fallback, Direct ABI Method 21 `SubmitManifestFlex`, `'FN'` v2 fence page, lock-free `DisplayHold`, and memory-pressure reclaim.
- **Compiler & Runtime Enhancements**: Sparse `ir3_spill` next-use distance patch, single-pass large-shader compile budget, sandbox-safe `air_cache` `fsync`, bounded `kIOReturnBusy` submit retry, Metal 3.0 32-bit `atomic_float` CAS lowering, VFD `FLOAT_CONVERT` integer-to-float vertex fetch, 2 MiB `RealtimeExecutor` submit worker stack, and offline reproducible `arm64e` bundle builder (`tools/build_arm64e_bundle.py`).
- **Adreno 740/750 (Gen7)**: Preserved end-to-end with hybrid 16 KiB/4 KiB CPU + 4 KiB GPU IOVA, Method 21 `SubmitManifestFlex`, UBWC 4.0 scanout, 120 Hz async WindowServer/backboardd pacing, and `tools/rust_arm64e_pac.cpp`.

Upstream documentation: [NativeMetal docs](https://unixnu.com/drivers/native-metal) | [component catalog](https://unixnu.com/reference/components).
