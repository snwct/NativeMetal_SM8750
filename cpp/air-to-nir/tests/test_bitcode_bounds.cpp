// SPDX-License-Identifier: BSD-2-Clause-Patent
// Standalone zero-Mesa ASan/UBSan regression tests for LLVM/AIR bitcode VBR allocation bounds.
#include "air_to_nir/bitcode_reader.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

class BitWriter {
public:
    void write(unsigned bits, uint64_t val) {
        for (unsigned i = 0; i < bits; ++i) {
            const size_t byte_idx = bitpos_ >> 3;
            if (byte_idx >= bytes_.size()) bytes_.push_back(0u);
            if ((val >> i) & 1u) {
                bytes_[byte_idx] |= static_cast<uint8_t>(1u << (bitpos_ & 7u));
            }
            ++bitpos_;
        }
    }

    void write_vbr(unsigned width, uint64_t val) {
        const uint64_t mask = (uint64_t(1) << (width - 1u)) - 1u;
        const uint64_t cont = uint64_t(1) << (width - 1u);
        do {
            uint64_t chunk = val & mask;
            val >>= (width - 1u);
            if (val != 0u) chunk |= cont;
            write(width, chunk);
        } while (val != 0u);
    }

    void align32() {
        const size_t rem = bitpos_ & 31u;
        if (rem != 0u) write(static_cast<unsigned>(32u - rem), 0u);
    }

    void emit_header() {
        // LLVM raw bitcode magic: 'B', 'C', 0xC0, 0xDE
        write(8, 'B');
        write(8, 'C');
        write(8, 0xC0u);
        write(8, 0xDEu);
    }

    // Emit ENTER_SUBBLOCK with given block ID and new abbrev width, returning word offset of blocklen.
    size_t begin_block(unsigned cur_abbrev_w, uint32_t block_id, unsigned new_abbrev_w) {
        write(cur_abbrev_w, 1u); // ENTER_SUBBLOCK
        write_vbr(8, block_id);
        write_vbr(4, new_abbrev_w);
        align32();
        const size_t len_byte_off = bitpos_ >> 3;
        write(32, 0u); // placeholder blocklen in 32-bit words
        return len_byte_off;
    }

    void end_block(unsigned cur_abbrev_w, size_t len_byte_off) {
        write(cur_abbrev_w, 0u); // END_BLOCK
        align32();
        const size_t end_byte_off = bitpos_ >> 3;
        const uint32_t words = static_cast<uint32_t>((end_byte_off - (len_byte_off + 4u)) / 4u);
        bytes_[len_byte_off + 0u] = static_cast<uint8_t>(words & 0xFFu);
        bytes_[len_byte_off + 1u] = static_cast<uint8_t>((words >> 8u) & 0xFFu);
        bytes_[len_byte_off + 2u] = static_cast<uint8_t>((words >> 16u) & 0xFFu);
        bytes_[len_byte_off + 3u] = static_cast<uint8_t>((words >> 24u) & 0xFFu);
    }

    const std::vector<uint8_t> &bytes() const { return bytes_; }

private:
    std::vector<uint8_t> bytes_;
    size_t bitpos_ = 0;
};

void test_unabbrev_huge_nops_rejected() {
    BitWriter bw;
    bw.emit_header();
    const size_t mod_len = bw.begin_block(2, 8u /* BLK_MODULE */, 3);
    // UNABBREV_RECORD (aid = 3), code = 1, nops = 1ULL << 40 (would OOM without remaining_bits guard)
    bw.write(3, 3u);
    bw.write_vbr(6, 1u);
    bw.write_vbr(6, uint64_t(1) << 40);
    bw.end_block(3, mod_len);

    nm::air::AirModule mod;
    std::string err;
    const bool ok = nm::air::parse_air_bitcode(bw.bytes().data(), bw.bytes().size(), mod, err);
    assert(!ok);
    assert(!err.empty());
}

void test_abbrev_array_huge_len_rejected(bool literal_elem) {
    BitWriter bw;
    bw.emit_header();
    const size_t mod_len = bw.begin_block(2, 8u /* BLK_MODULE */, 3);
    // DEFINE_ABBREV (aid = 2): 3 ops: Literal(1), Array(3), (Literal(0) or Fixed(8))
    bw.write(3, 2u);
    bw.write_vbr(5, 3u); // num_ops = 3
    // Op 0: Literal(1) -> is_lit=1, vbr(8)=1
    bw.write(1, 1u);
    bw.write_vbr(8, 1u);
    // Op 1: Array -> is_lit=0, enc=3
    bw.write(1, 0u);
    bw.write(3, 3u);
    // Op 2: element type
    if (literal_elem) {
        bw.write(1, 1u);
        bw.write_vbr(8, 0u);
    } else {
        bw.write(1, 0u);
        bw.write(3, 1u); // Fixed
        bw.write_vbr(5, 8u);
    }
    // Use abbrev id 4 with n = 1ULL << 38
    bw.write(3, 4u);
    bw.write_vbr(6, uint64_t(1) << 38);
    bw.end_block(3, mod_len);

    nm::air::AirModule mod;
    std::string err;
    const bool ok = nm::air::parse_air_bitcode(bw.bytes().data(), bw.bytes().size(), mod, err);
    assert(!ok);
    assert(!err.empty());
}

void test_type_numentry_wrap_and_huge_capped() {
    BitWriter bw;
    bw.emit_header();
    const size_t mod_len = bw.begin_block(2, 8u /* BLK_MODULE */, 3);
    const size_t tb_len = bw.begin_block(3, 17u /* BLK_TYPE_NEW */, 3);
    // UNABBREV_RECORD: code = TYPE_NUMENTRY (1), nops = 1, val = UINT64_MAX - 4 (would wrap +16)
    bw.write(3, 3u);
    bw.write_vbr(6, 1u);
    bw.write_vbr(6, 1u);
    bw.write_vbr(6, UINT64_MAX - 4u);
    // Followed by a valid TYPE_VOID (code = 2, nops = 0)
    bw.write(3, 3u);
    bw.write_vbr(6, 2u);
    bw.write_vbr(6, 0u);
    bw.end_block(3, tb_len);
    bw.end_block(3, mod_len);

    nm::air::AirModule mod;
    std::string err;
    const bool ok = nm::air::parse_air_bitcode(bw.bytes().data(), bw.bytes().size(), mod, err);
    assert(ok);
    assert(mod.types.size() == 1u);
    assert(mod.types[0].kind == nm::air::TypeKind::Void);
}

} // namespace

int main() {
    test_unabbrev_huge_nops_rejected();
    test_abbrev_array_huge_len_rejected(false);
    test_abbrev_array_huge_len_rejected(true);
    test_type_numentry_wrap_and_huge_capped();
    std::printf("PASS: test_bitcode_bounds (VBR unabbrev/array/TYPE_NUMENTRY bounds, ASan/UBSan clean)\n");
    return 0;
}
