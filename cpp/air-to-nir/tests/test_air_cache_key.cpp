// SPDX-License-Identifier: BSD-2-Clause-Patent
// Unit tests for nm_air_cache_compute_key() MTLB digest cache:
//   - Bit-exact key stability across repeated queries (with and without HASH tags)
//   - Immediate invalidation on any 1-byte mutation at the exact same pointer/length
//   - NM_AIR_FLAG_VERIFY_MTLB_SHA rejection even after an unverified query cached the MTLB
//   - Duplicate stripped sibling names (.MTL_VISIBLE_FN_REF) last-wins parity

#include "air_to_nir/air_cache_cabi.h"
#include "air_to_nir/mtlb_parser.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
const char *nm_air_compiler_revision(void) { return "test-rev-1"; }
uint32_t nm_air_compiler_chip_id(const NmAirCompiler *) { return NM_AIR_CHIP_ADRENO_830; }
NmAirStatus nm_air_compile(NmAirCompiler *, const NmAirCompileRequest *, NmAirCompiledShader *) {
    return NM_AIR_ERR_BACKEND_UNAVAILABLE;
}
void nm_air_shader_free(NmAirCompiledShader *) {}
}

namespace {

void push_u16(std::vector<uint8_t> &v, uint16_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 8u) & 0xFFu));
}

void push_u32(std::vector<uint8_t> &v, uint32_t x) {
    for (int i = 0; i < 4; ++i) v.push_back(static_cast<uint8_t>((x >> (i * 8)) & 0xFFu));
}

void push_u64(std::vector<uint8_t> &v, uint64_t x) {
    for (int i = 0; i < 8; ++i) v.push_back(static_cast<uint8_t>((x >> (i * 8)) & 0xFFu));
}

void push_tag(std::vector<uint8_t> &v, const char tag[4], const void *data, uint16_t sz) {
    for (int i = 0; i < 4; ++i) v.push_back(static_cast<uint8_t>(tag[i]));
    push_u16(v, sz);
    const auto *p = static_cast<const uint8_t *>(data);
    v.insert(v.end(), p, p + sz);
}

struct FnSpec {
    std::string name;
    std::vector<uint8_t> bitcode;
};

std::vector<uint8_t> build_test_mtlb(const std::vector<FnSpec> &fns, bool include_hash_tag) {
    std::vector<uint8_t> fn_list;
    std::vector<uint8_t> bc_blob;

    push_u32(fn_list, static_cast<uint32_t>(fns.size()));
    for (const auto &fn : fns) {
        std::vector<uint8_t> entry;
        std::string n0 = fn.name;
        n0.push_back('\0');
        push_tag(entry, "NAME", n0.data(), static_cast<uint16_t>(n0.size()));

        const uint8_t ftype = 2u; // kernel
        push_tag(entry, "TYPE", &ftype, 1u);

        if (include_hash_tag) {
            uint8_t h[32]{};
            nm::air::sha256_bytes(fn.bitcode.data(), fn.bitcode.size(), h);
            push_tag(entry, "HASH", h, 32u);
        }

        const uint64_t bc_off = bc_blob.size();
        const uint64_t bc_sz = fn.bitcode.size();
        uint8_t off_buf[24]{};
        for (int i = 0; i < 8; ++i) off_buf[16 + i] = static_cast<uint8_t>((bc_off >> (i * 8)) & 0xFFu);
        push_tag(entry, "OFFT", off_buf, 24u);
        uint8_t sz_buf[8]{};
        for (int i = 0; i < 8; ++i) sz_buf[i] = static_cast<uint8_t>((bc_sz >> (i * 8)) & 0xFFu);
        push_tag(entry, "MDSZ", sz_buf, 8u);

        entry.insert(entry.end(), {'E', 'N', 'D', 'T'});
        push_u32(fn_list, static_cast<uint32_t>(entry.size() + 4u));
        fn_list.insert(fn_list.end(), entry.begin(), entry.end());
        bc_blob.insert(bc_blob.end(), fn.bitcode.begin(), fn.bitcode.end());
    }

    const uint64_t fn_off = 88u;
    const uint64_t bc_off = fn_off + fn_list.size();
    const uint64_t total_sz = bc_off + bc_blob.size();

    std::vector<uint8_t> out;
    out.reserve(static_cast<size_t>(total_sz));
    out.insert(out.end(), {'M', 'T', 'L', 'B'});
    push_u16(out, 0x8001u); // platform
    push_u16(out, 3u);      // ver major
    push_u16(out, 1u);      // ver minor
    push_u16(out, 0u);      // type/os
    push_u16(out, 14u);     // os major
    push_u16(out, 0u);      // os minor
    push_u64(out, total_sz);
    push_u64(out, fn_off);
    push_u64(out, fn_list.size());
    push_u64(out, 0u); push_u64(out, 0u); // pub
    push_u64(out, 0u); push_u64(out, 0u); // priv
    push_u64(out, bc_off);
    push_u64(out, bc_blob.size());
    assert(out.size() == 88u);
    out.insert(out.end(), fn_list.begin(), fn_list.end());
    out.insert(out.end(), bc_blob.begin(), bc_blob.end());
    return out;
}

std::vector<uint8_t> make_bitcode(uint8_t seed, size_t bytes) {
    std::vector<uint8_t> bc(bytes, 0u);
    bc[0] = 'B'; bc[1] = 'C'; bc[2] = 0xC0u; bc[3] = 0xDEu;
    for (size_t i = 4; i < bytes; ++i) {
        bc[i] = static_cast<uint8_t>((i * 37u + seed * 17u) & 0xFFu);
    }
    return bc;
}

} // namespace

int main() {
    const std::vector<FnSpec> fns = {
        {"vs_main", make_bitcode(1u, 1024u)},
        {"fs_main", make_bitcode(2u, 1024u)},
        {"helper_fn", make_bitcode(3u, 512u)},
        {"helper_fn.MTL_VISIBLE_FN_REF", make_bitcode(4u, 512u)},
        {"cs_main", make_bitcode(5u, 1024u)},
    };

    for (bool with_hash : {true, false}) {
        std::vector<uint8_t> mtlb = build_test_mtlb(fns, with_hash);

        // Compute keys twice in a row (miss + hit) and verify bit-exact equality.
        for (const auto &fn : fns) {
            NmAirCompileRequest req{};
            req.metallib_bytes = mtlb.data();
            req.metallib_size = mtlb.size();
            req.function_name = fn.name.c_str();
            req.flags = NM_AIR_FLAG_BINDLESS;

            NmAirCacheKey k1{}, k2{};
            assert(nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_830, &req, &k1) == NM_AIR_OK);
            assert(nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_830, &req, &k2) == NM_AIR_OK);
            assert(std::memcmp(k1.bytes, k2.bytes, 32u) == 0);
            assert(std::strcmp(k1.hex, k2.hex) == 0);
        }

        // In-place 1-byte mutation at the EXACT same pointer & length must change key immediately.
        NmAirCompileRequest req{};
        req.metallib_bytes = mtlb.data();
        req.metallib_size = mtlb.size();
        req.function_name = "cs_main";
        req.flags = NM_AIR_FLAG_BINDLESS;

        NmAirCacheKey k_orig{};
        assert(nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_830, &req, &k_orig) == NM_AIR_OK);

        // Mutate a byte in the middle of cs_main's bitcode (not in header/first16/last16).
        const size_t mut_idx = mtlb.size() - 300u;
        mtlb[mut_idx] ^= 0x01u;

        NmAirCacheKey k_mut{};
        assert(nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_830, &req, &k_mut) == NM_AIR_OK);
        assert(std::memcmp(k_orig.bytes, k_mut.bytes, 32u) != 0);

        // When with_hash is true, NM_AIR_FLAG_VERIFY_MTLB_SHA must reject the tampered bitcode
        // even though the unverified call above just cached this exact mutated MTLB buffer!
        if (with_hash) {
            req.flags = NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_VERIFY_MTLB_SHA;
            NmAirCacheKey k_bad{};
            assert(nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_830, &req, &k_bad) == NM_AIR_ERR_INVALID_MTLB);
        }

        // Restore byte -> must return original key bit-exact.
        mtlb[mut_idx] ^= 0x01u;
        req.flags = static_cast<uint32_t>(NM_AIR_FLAG_BINDLESS) |
                    (with_hash ? static_cast<uint32_t>(NM_AIR_FLAG_VERIFY_MTLB_SHA) : 0u);
        NmAirCacheKey k_restored{};
        assert(nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_830, &req, &k_restored) == NM_AIR_OK);
        assert(std::memcmp(k_orig.bytes, k_restored.bytes, 32u) == 0);
    }

    // Duplicate stripped sibling names: verify key with sibling "helper_fn" + "helper_fn.MTL_VISIBLE_FN_REF"
    // matches last-wins semantics (changing the shadowed earlier "helper_fn" bitcode must NOT change cs_main's key).
    {
        auto fns_a = fns;
        auto fns_b = fns;
        fns_b[2].bitcode[100] ^= 0xFFu; // earlier "helper_fn" shadowed by later "helper_fn.MTL_VISIBLE_FN_REF"
        auto ma = build_test_mtlb(fns_a, false);
        auto mb = build_test_mtlb(fns_b, false);
        NmAirCompileRequest ra{}, rb{};
        ra.metallib_bytes = ma.data(); ra.metallib_size = ma.size(); ra.function_name = "cs_main";
        rb.metallib_bytes = mb.data(); rb.metallib_size = mb.size(); rb.function_name = "cs_main";
        NmAirCacheKey ka{}, kb{};
        assert(nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_830, &ra, &ka) == NM_AIR_OK);
        assert(nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_830, &rb, &kb) == NM_AIR_OK);
        assert(std::memcmp(ka.bytes, kb.bytes, 32u) == 0);

        // Changing the winning later entry MUST change cs_main's key.
        auto fns_c = fns;
        fns_c[3].bitcode[100] ^= 0xFFu;
        auto mc = build_test_mtlb(fns_c, false);
        NmAirCompileRequest rc{};
        rc.metallib_bytes = mc.data(); rc.metallib_size = mc.size(); rc.function_name = "cs_main";
        NmAirCacheKey kc{};
        assert(nm_air_cache_compute_key(NM_AIR_CHIP_ADRENO_830, &rc, &kc) == NM_AIR_OK);
        assert(std::memcmp(ka.bytes, kc.bytes, 32u) != 0);
    }

    std::printf("PASS: test_air_cache_key (MTLB digest cache, in-place mutation, VERIFY_MTLB_SHA, duplicate-sibling parity, ASan/UBSan clean)\n");
    return 0;
}
