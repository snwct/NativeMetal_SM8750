// SPDX-License-Identifier: BSD-2-Clause-Patent
// Branchless virtual 32-lane simdgroup lowering for Adreno Compute/Object/Mesh
// shaders (Apple Silicon 32-lane SIMD contract on 64-lane IR3_SINGLE_ONLY
// hardware waves).
//
// Each 64-lane hardware wave (IR3_SINGLE_ONLY + CS_FORCE_LINEAR forced whenever
// uses_subgroups || uses_simdgroup_matrix) hosts two 32-lane virtual simdgroups:
//   Half 0: hardware fibers  0..31 (simdgroup_id = local_invocation_index >> 5)
//   Half 1: hardware fibers 32..63 (thread_index_in_simdgroup = fiber_id & 31)
//
// Every subgroup reduction, inclusive/exclusive prefix scan, vote, ballot,
// elect, broadcast, broadcast_first, is_uniform, and rotate is lowered 100%
// branchlessly with ZERO nir_push_loop / nir_jump_break / getlast / getone
// macros:
//   - Reductions & prefix scans use 3 straight-line hardware brcst.active
//     steps (w2, w4, w8) for exact divergent-safe 8-lane octet scans, followed
//     by 8 uniform read_invocation (movs) reads of each octet's last active
//     lane (computed from 64-bit movmsk ballot) and scalar per-half combine.
//   - Broadcast / broadcast_first use 2 uniform read_invocation (movs) ops.
//   - Rotates use 2 uniform shfl.rdown/shfl.rup ops + in-half bcsel.
// Included inside AirToNirLowerer (cpp/air-to-nir/src/air_to_nir.cpp).

    enum class SgmScanKind : uint8_t {
        Reduce,
        Inclusive,
        Exclusive,
    };

    bool use_virtual_simd32() const {
        return entry_.stage == AirStage::Compute ||
               entry_.stage == AirStage::Object ||
               entry_.stage == AirStage::Mesh;
    }

    nir_def *sgm_reduction_identity(nir_op op, uint32_t bit_size) {
        switch (op) {
        case nir_op_fadd:
            return nir_imm_floatN_t(&b_, 0.0, bit_size);
        case nir_op_fmul:
            return nir_imm_floatN_t(&b_, 1.0, bit_size);
        case nir_op_fmin: {
            const uint64_t pos_inf = (bit_size == 16u) ? 0x7C00ULL
                                   : (bit_size == 32u) ? 0x7F800000ULL
                                                       : 0x7FF0000000000000ULL;
            return nir_imm_intN_t(&b_, pos_inf, bit_size);
        }
        case nir_op_fmax: {
            const uint64_t neg_inf = (bit_size == 16u) ? 0xFC00ULL
                                   : (bit_size == 32u) ? 0xFF800000ULL
                                                       : 0xFFF0000000000000ULL;
            return nir_imm_intN_t(&b_, neg_inf, bit_size);
        }
        case nir_op_imul:
            return nir_imm_intN_t(&b_, 1ULL, bit_size);
        case nir_op_iand:
        case nir_op_umin:
            return nir_imm_intN_t(&b_, ~0ULL, bit_size);
        case nir_op_imin: {
            const uint64_t smax = (bit_size >= 64u) ? 0x7FFFFFFFFFFFFFFFULL
                                                    : ((1ULL << (bit_size - 1u)) - 1ULL);
            return nir_imm_intN_t(&b_, smax, bit_size);
        }
        case nir_op_imax: {
            const uint64_t smin = (bit_size >= 64u) ? 0x8000000000000000ULL
                                                    : (1ULL << (bit_size - 1u));
            return nir_imm_intN_t(&b_, smin, bit_size);
        }
        case nir_op_iadd:
        case nir_op_ior:
        case nir_op_ixor:
        case nir_op_umax:
        default:
            return nir_imm_intN_t(&b_, 0ULL, bit_size);
        }
    }

    nir_def *sgm_brcst_active_any(nir_def *ident, nir_def *src, unsigned cs) {
        struct _nir_brcst_active_ir3_indices bi{};
        bi.cluster_size = cs;
        if (src->bit_size == 64u) {
            nir_def *b_lo = _nir_build_brcst_active_ir3(
                &b_, nir_unpack_64_2x32_split_x(&b_, ident),
                nir_unpack_64_2x32_split_x(&b_, src), bi);
            nir_def *b_hi = _nir_build_brcst_active_ir3(
                &b_, nir_unpack_64_2x32_split_y(&b_, ident),
                nir_unpack_64_2x32_split_y(&b_, src), bi);
            return nir_pack_64_2x32_split(&b_, b_lo, b_hi);
        }
        if (src->bit_size == 1u) {
            nir_def *r32 = _nir_build_brcst_active_ir3(
                &b_, nir_b2i32(&b_, ident), nir_b2i32(&b_, src), bi);
            return nir_ine_imm(&b_, r32, 0);
        }
        if (src->bit_size != 32u) {
            nir_def *r32 = _nir_build_brcst_active_ir3(
                &b_, nir_u2u32(&b_, ident), nir_u2u32(&b_, src), bi);
            return nir_u2uN(&b_, r32, src->bit_size);
        }
        return _nir_build_brcst_active_ir3(&b_, ident, src, bi);
    }

    nir_def *sgm_read_invocation_any(nir_def *val, nir_def *uniform_lane) {
        if (val->bit_size == 64u) {
            nir_def *lo = _nir_build_read_invocation(
                &b_, nir_unpack_64_2x32_split_x(&b_, val), uniform_lane);
            nir_def *hi = _nir_build_read_invocation(
                &b_, nir_unpack_64_2x32_split_y(&b_, val), uniform_lane);
            return nir_pack_64_2x32_split(&b_, lo, hi);
        }
        if (val->bit_size == 1u) {
            nir_def *r32 = _nir_build_read_invocation(&b_, nir_b2i32(&b_, val), uniform_lane);
            return nir_ine_imm(&b_, r32, 0);
        }
        if (val->bit_size != 32u) {
            nir_def *r32 = _nir_build_read_invocation(&b_, nir_u2u32(&b_, val), uniform_lane);
            return nir_u2uN(&b_, r32, val->bit_size);
        }
        return _nir_build_read_invocation(&b_, val, uniform_lane);
    }

    nir_def *sgm_ballot_32lane(nir_def *cond, uint32_t dst_bit_size) {
        nir_def *hw = nir_load_subgroup_invocation(&b_);
        nir_def *is_lo = nir_ieq_imm(&b_, nir_iand_imm(&b_, hw, 32), 0);
        nir_def *b64 = _nir_build_ballot(&b_, 1, 64, cond);
        nir_def *lo32 = nir_unpack_64_2x32_split_x(&b_, b64);
        nir_def *hi32 = nir_unpack_64_2x32_split_y(&b_, b64);
        nir_def *m32 = nir_bcsel(&b_, is_lo, lo32, hi32);
        return (dst_bit_size == 64u) ? nir_u2u64(&b_, m32)
             : ((dst_bit_size == 32u) ? m32 : nir_u2uN(&b_, m32, dst_bit_size));
    }

    nir_def *sgm_vote_any_32lane(nir_def *cond) {
        return nir_ine_imm(&b_, sgm_ballot_32lane(cond, 32u), 0);
    }

    nir_def *sgm_vote_all_32lane(nir_def *cond) {
        return nir_ieq_imm(&b_, sgm_ballot_32lane(nir_inot(&b_, cond), 32u), 0);
    }

    nir_def *sgm_elect_32lane() {
        nir_def *hw = nir_load_subgroup_invocation(&b_);
        nir_def *lane32 = nir_iand_imm(&b_, hw, 31);
        nir_def *act32 = sgm_ballot_32lane(nir_imm_true(&b_), 32u);
        return nir_ieq(&b_, lane32, nir_find_lsb(&b_, act32));
    }

    nir_def *sgm_broadcast_first_32lane(nir_def *v) {
        nir_def *hw = nir_load_subgroup_invocation(&b_);
        nir_def *is_hi = nir_ine_imm(&b_, nir_iand_imm(&b_, hw, 32), 0);
        nir_def *b64 = _nir_build_ballot(&b_, 1, 64, nir_imm_true(&b_));
        nir_def *lo32 = nir_unpack_64_2x32_split_x(&b_, b64);
        nir_def *hi32 = nir_unpack_64_2x32_split_y(&b_, b64);
        nir_def *lo_nz = nir_ine_imm(&b_, lo32, 0);
        nir_def *hi_nz = nir_ine_imm(&b_, hi32, 0);
        nir_def *first0 = nir_find_lsb(&b_, lo32);
        nir_def *first1 = nir_ior_imm(&b_, nir_find_lsb(&b_, hi32), 32);
        nir_def *safe0 = nir_bcsel(&b_, lo_nz, first0, first1);
        nir_def *safe1 = nir_bcsel(&b_, hi_nz, first1, first0);
        const unsigned nc = std::min<unsigned>(v->num_components, 16u);
        nir_def *lanes[16];
        for (unsigned ci = 0; ci < nc; ++ci) {
            nir_def *c = nir_channel(&b_, v, ci);
            nir_def *v0 = sgm_read_invocation_any(c, safe0);
            nir_def *v1 = sgm_read_invocation_any(c, safe1);
            lanes[ci] = nir_bcsel(&b_, is_hi, v1, v0);
        }
        return (nc == 1u) ? lanes[0] : nir_vec(&b_, lanes, nc);
    }

    nir_def *sgm_broadcast_32lane(nir_def *v, nir_def *lane) {
        nir_def *hw = nir_load_subgroup_invocation(&b_);
        nir_def *is_hi = nir_ine_imm(&b_, nir_iand_imm(&b_, hw, 32), 0);
        nir_def *b64 = _nir_build_ballot(&b_, 1, 64, nir_imm_true(&b_));
        nir_def *lo32 = nir_unpack_64_2x32_split_x(&b_, b64);
        nir_def *hi32 = nir_unpack_64_2x32_split_y(&b_, b64);
        nir_def *lo_nz = nir_ine_imm(&b_, lo32, 0);
        nir_def *hi_nz = nir_ine_imm(&b_, hi32, 0);
        nir_def *first0 = nir_find_lsb(&b_, lo32);
        nir_def *first1 = nir_ior_imm(&b_, nir_find_lsb(&b_, hi32), 32);
        nir_def *safe0 = nir_bcsel(&b_, lo_nz, first0, first1);
        nir_def *safe1 = nir_bcsel(&b_, hi_nz, first1, first0);
        nir_def *lane32 = nir_iand_imm(&b_, lane, 31);
        nir_def *l0 = nir_bcsel(&b_, lo_nz, sgm_read_invocation_any(lane32, safe0), first1);
        nir_def *l1 = nir_bcsel(&b_, hi_nz,
                                nir_ior_imm(&b_, sgm_read_invocation_any(lane32, safe1), 32),
                                first0);
        const unsigned nc = std::min<unsigned>(v->num_components, 16u);
        nir_def *lanes[16];
        for (unsigned ci = 0; ci < nc; ++ci) {
            nir_def *c = nir_channel(&b_, v, ci);
            nir_def *v0 = sgm_read_invocation_any(c, l0);
            nir_def *v1 = sgm_read_invocation_any(c, l1);
            lanes[ci] = nir_bcsel(&b_, is_hi, v1, v0);
        }
        return (nc == 1u) ? lanes[0] : nir_vec(&b_, lanes, nc);
    }

    nir_def *sgm_shuffle_rotate_32lane(nir_def *v, nir_def *delta, bool is_down) {
        nir_def *d32 = nir_iand_imm(&b_, delta, 31);
        nir_def *inv_d = nir_isub(&b_, nir_imm_int(&b_, 32), d32);
        nir_def *lane32 = nir_iand_imm(&b_, nir_load_subgroup_invocation(&b_), 31);
        nir_def *use_direct = is_down ? nir_ult(&b_, lane32, inv_d)
                                      : nir_uge(&b_, lane32, d32);
        const unsigned nc = std::min<unsigned>(v->num_components, 16u);
        nir_def *lanes[16];
        for (unsigned ci = 0; ci < nc; ++ci) {
            nir_def *c = nir_channel(&b_, v, ci);
            nir_def *a = is_down ? _nir_build_shuffle_down(&b_, c, d32)
                                 : _nir_build_shuffle_up(&b_, c, d32);
            nir_def *b_sh = is_down ? _nir_build_shuffle_up(&b_, c, inv_d)
                                    : _nir_build_shuffle_down(&b_, c, inv_d);
            lanes[ci] = nir_bcsel(&b_, use_direct, a, b_sh);
        }
        return (nc == 1u) ? lanes[0] : nir_vec(&b_, lanes, nc);
    }

    nir_def *sgm_is_uniform_32lane(nir_def *v) {
        nir_def *first_vec = sgm_broadcast_first_32lane(v);
        const unsigned nc = std::min<unsigned>(v->num_components, 16u);
        nir_def *all_eq = nullptr;
        for (unsigned ci = 0; ci < nc; ++ci) {
            nir_def *c = nir_channel(&b_, v, ci);
            nir_def *f = nir_channel(&b_, first_vec, ci);
            if (c->bit_size == 1u) {
                c = nir_b2i32(&b_, c);
                f = nir_b2i32(&b_, f);
            }
            nir_def *eq = nir_ieq(&b_, c, f);
            all_eq = all_eq ? nir_iand(&b_, all_eq, eq) : eq;
        }
        return sgm_vote_all_32lane(all_eq ? all_eq : nir_imm_true(&b_));
    }

    nir_def *sgm_reduce_or_scan_32lane(nir_def *v, nir_op op, SgmScanKind kind) {
        nir_def *hw = nir_load_subgroup_invocation(&b_);
        nir_def *is_hi = nir_ine_imm(&b_, nir_iand_imm(&b_, hw, 32), 0);
        nir_def *b64 = _nir_build_ballot(&b_, 1, 64, nir_imm_true(&b_));
        nir_def *lo32 = nir_unpack_64_2x32_split_x(&b_, b64);
        nir_def *hi32 = nir_unpack_64_2x32_split_y(&b_, b64);
        nir_def *lo_nz = nir_ine_imm(&b_, lo32, 0);
        nir_def *first_any = nir_bcsel(
            &b_, lo_nz, nir_find_lsb(&b_, lo32),
            nir_ior_imm(&b_, nir_find_lsb(&b_, hi32), 32));

        nir_def *has_oct[8];
        nir_def *safe_lane[8];
        for (unsigned c = 0u; c < 8u; ++c) {
            nir_def *word = (c < 4u) ? lo32 : hi32;
            nir_def *mask8 = nir_ubitfield_extract_imm(&b_, word, (c & 3u) * 8u, 8u);
            has_oct[c] = nir_ine_imm(&b_, mask8, 0);
            nir_def *last_c = nir_iadd_imm(&b_, nir_ufind_msb(&b_, mask8), static_cast<int64_t>(c * 8u));
            safe_lane[c] = nir_bcsel(&b_, has_oct[c], last_c, first_any);
        }

        nir_def *oct_bit0 = (kind != SgmScanKind::Reduce) ? nir_ine_imm(&b_, nir_iand_imm(&b_, hw, 8), 0) : nullptr;
        nir_def *oct_bit1 = (kind != SgmScanKind::Reduce) ? nir_ine_imm(&b_, nir_iand_imm(&b_, hw, 16), 0) : nullptr;

        const unsigned nc = std::min<unsigned>(v->num_components, 16u);
        nir_def *lanes[16];
        for (unsigned ci = 0; ci < nc; ++ci) {
            nir_def *c = nir_channel(&b_, v, ci);
            nir_def *ident = sgm_reduction_identity(op, c->bit_size);
            nir_def *inc8 = c;
            nir_def *exc8 = ident;
            for (unsigned cs = 2u; cs <= 8u; cs *= 2u) {
                nir_def *brcst = sgm_brcst_active_any(ident, inc8, cs);
                inc8 = nir_build_alu2(&b_, op, inc8, brcst);
                if (kind == SgmScanKind::Exclusive) {
                    exc8 = nir_build_alu2(&b_, op, exc8, brcst);
                }
            }

            nir_def *oct[8];
            for (unsigned oi = 0u; oi < 8u; ++oi) {
                nir_def *raw = sgm_read_invocation_any(inc8, safe_lane[oi]);
                oct[oi] = nir_bcsel(&b_, has_oct[oi], raw, ident);
            }

            nir_def *p0_1 = oct[0];
            nir_def *p0_2 = nir_build_alu2(&b_, op, p0_1, oct[1]);
            nir_def *p0_3 = nir_build_alu2(&b_, op, p0_2, oct[2]);
            nir_def *tot0 = nir_build_alu2(&b_, op, p0_3, oct[3]);

            nir_def *p1_1 = oct[4];
            nir_def *p1_2 = nir_build_alu2(&b_, op, p1_1, oct[5]);
            nir_def *p1_3 = nir_build_alu2(&b_, op, p1_2, oct[6]);
            nir_def *tot1 = nir_build_alu2(&b_, op, p1_3, oct[7]);

            if (kind == SgmScanKind::Reduce) {
                lanes[ci] = nir_bcsel(&b_, is_hi, tot1, tot0);
            } else {
                nir_def *p1 = nir_bcsel(&b_, is_hi, p1_1, p0_1);
                nir_def *p2 = nir_bcsel(&b_, is_hi, p1_2, p0_2);
                nir_def *p3 = nir_bcsel(&b_, is_hi, p1_3, p0_3);
                nir_def *p_lo = nir_bcsel(&b_, oct_bit0, p1, ident);
                nir_def *p_hi = nir_bcsel(&b_, oct_bit0, p3, p2);
                nir_def *prefix = nir_bcsel(&b_, oct_bit1, p_hi, p_lo);
                lanes[ci] = nir_build_alu2(&b_, op, prefix,
                                           (kind == SgmScanKind::Inclusive) ? inc8 : exc8);
            }
        }
        return (nc == 1u) ? lanes[0] : nir_vec(&b_, lanes, nc);
    }
