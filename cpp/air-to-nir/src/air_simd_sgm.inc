// SPDX-License-Identifier: BSD-2-Clause-Patent
// Virtual 32-lane simdgroup_matrix x simd_* interoperability helpers.
// On Adreno GPUs with 64-lane hardware waves (IR3_SINGLE_ONLY forced whenever
// uses_simdgroup_matrix is true), each hardware wave hosts two 32-lane virtual
// simdgroups: half 0 (lanes 0..31) and half 1 (lanes 32..63).
//
// Votes, ballots, elect, broadcast_first, and is_uniform are lowered 100%
// branchlessly via 64-bit hardware ballot split into lo32/hi32 masks, which is
// exact under arbitrary divergent control flow and immune to NIR branch-merging.
// Prefix scans and 64-bit reductions use a 2-iteration cluster loop (matching
// Mesa ir3_lower_subgroups::foreach_cluster) so NIR/IR3 optimizers never merge
// the two 32-lane halves back into a 64-lane wave operation.
// Included inside AirToNirLowerer (cpp/air-to-nir/src/air_to_nir.cpp).

    const struct glsl_type *sgm_temp_glsl_type(uint32_t bit_size, uint32_t ncomp) const {
        enum glsl_base_type base = GLSL_TYPE_UINT;
        if (bit_size == 1u) base = GLSL_TYPE_BOOL;
        else if (bit_size == 8u) base = GLSL_TYPE_UINT8;
        else if (bit_size == 16u) base = GLSL_TYPE_UINT16;
        else if (bit_size == 64u) base = GLSL_TYPE_UINT64;
        return glsl_vector_type(base, ncomp);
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
        nir_def *act32 = sgm_ballot_32lane(nir_imm_true(&b_), 32u);
        nir_def *first_lane32 = nir_find_lsb(&b_, act32);
        nir_def *first_hw = nir_ior(&b_, nir_iand_imm(&b_, hw, ~31), first_lane32);
        const unsigned nc = std::min<unsigned>(v->num_components, 16u);
        nir_def *lanes[16];
        for (unsigned ci = 0; ci < nc; ++ci) {
            lanes[ci] = _nir_build_shuffle(&b_, nir_channel(&b_, v, ci), first_hw);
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

    nir_def *sgm_run_per_32lane_half(uint32_t bit_size,
                                     uint32_t ncomp,
                                     const std::function<nir_def *()> &emit_op) {
        // Mesa ir3_lower_subgroups::foreach_cluster(32) loop pattern:
        // guarantees half 0 (lanes 0..31) and half 1 (lanes 32..63) execute in
        // strictly separate active masks without identical if/else arms that
        // nir_opt_if/peephole_select could merge back into a 64-lane op.
        nir_def *hw = nir_load_subgroup_invocation(&b_);
        nir_variable *end_var = create_temp_var(glsl_uint_type(), "sgm_cluster_end");
        nir_store_var(&b_, end_var, nir_imm_int(&b_, 32), 1u);
        nir_variable *tmp = create_temp_var(sgm_temp_glsl_type(bit_size, ncomp), "sgm_simd");
        const unsigned wrmask = (1u << ncomp) - 1u;
        ++dynamic_cf_depth_;
        nir_loop *loop = nir_push_loop(&b_);
        {
            nir_def *cur_end = nir_load_var(&b_, end_var);
            nir_def *in_half = nir_ult(&b_, hw, cur_end);
            nir_if *nif = nir_push_if(&b_, in_half);
            {
                nir_store_var(&b_, tmp, emit_op(), wrmask);
                nir_jump(&b_, nir_jump_break);
            }
            nir_pop_if(&b_, nif);
            nir_store_var(&b_, end_var, nir_iadd_imm(&b_, cur_end, 32), 1u);
        }
        nir_pop_loop(&b_, loop);
        --dynamic_cf_depth_;
        return nir_load_var(&b_, tmp);
    }
