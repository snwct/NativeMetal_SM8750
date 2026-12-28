// SPDX-License-Identifier: BSD-2-Clause-Patent
// Modular MSL 3.1 math & integer extension intrinsics:
//   - air.nextafter.* (IEEE-754 bit-exact FP32/FP16 nextafter, FTZ-safe)
//   - air.frexp.* (IEEE-754 bit-exact FP32/FP16 frexp, FTZ-safe subnormals, out-ptr & struct return)
//   - air.copysign.* / llvm.copysign.* (FP32/FP16 sign copy)
//   - air.mul_hi.{u,s}.* / air.mad_hi.{u,s}.* (8/16/32/64-bit signed & unsigned high multiply)
//   - llvm.{u,s}{add,sub}.sat.* / air.{add,sub}_sat.{u,s}.* (8/16/32/64-bit saturating add/sub)
// Included inside AirToNirLowerer (cpp/air-to-nir/src/air_to_nir.cpp).

    nir_def *emit_mul_hi_val(nir_def *a, nir_def *c, bool is_signed) {
        const uint32_t bs = a->bit_size;
        if (bs == 32u) {
            return is_signed ? nir_imul_high(&b_, a, c) : nir_umul_high(&b_, a, c);
        }
        if (bs == 8u || bs == 16u) {
            nir_def *a32 = is_signed ? nir_i2i32(&b_, a) : nir_u2u32(&b_, a);
            nir_def *c32 = is_signed ? nir_i2i32(&b_, c) : nir_u2u32(&b_, c);
            nir_def *p32 = nir_imul(&b_, a32, c32);
            nir_def *hi32 = is_signed ? nir_ishr_imm(&b_, p32, static_cast<int>(bs))
                                      : nir_ushr_imm(&b_, p32, static_cast<int>(bs));
            return is_signed ? nir_i2iN(&b_, hi32, bs) : nir_u2uN(&b_, hi32, bs);
        }
        if (bs == 64u) {
            // Exact 64x64 -> high-64 via 32x32->64 schoolbook split (per component).
            auto mul_hi_64_scalar = [&](nir_def *x, nir_def *y) -> nir_def * {
                nir_def *xl = nir_u2u64(&b_, nir_unpack_64_2x32_split_x(&b_, x));
                nir_def *xh = nir_u2u64(&b_, nir_unpack_64_2x32_split_y(&b_, x));
                nir_def *yl = nir_u2u64(&b_, nir_unpack_64_2x32_split_x(&b_, y));
                nir_def *yh = nir_u2u64(&b_, nir_unpack_64_2x32_split_y(&b_, y));
                nir_def *ll = nir_imul(&b_, xl, yl);
                nir_def *lh = nir_imul(&b_, xl, yh);
                nir_def *hl = nir_imul(&b_, xh, yl);
                nir_def *hh = nir_imul(&b_, xh, yh);
                nir_def *mask32 = nir_imm_int64(&b_, 0xFFFFFFFFULL);
                nir_def *mid = nir_iadd(&b_,
                                        nir_iadd(&b_, nir_ushr_imm(&b_, ll, 32), nir_iand(&b_, lh, mask32)),
                                        nir_iand(&b_, hl, mask32));
                nir_def *uhi = nir_iadd(&b_,
                                        nir_iadd(&b_, hh, nir_ushr_imm(&b_, lh, 32)),
                                        nir_iadd(&b_, nir_ushr_imm(&b_, hl, 32), nir_ushr_imm(&b_, mid, 32)));
                if (!is_signed) return uhi;
                nir_def *zero64 = nir_imm_int64(&b_, 0);
                nir_def *x_neg = nir_ilt(&b_, x, zero64);
                nir_def *y_neg = nir_ilt(&b_, y, zero64);
                nir_def *adj_x = nir_bcsel(&b_, x_neg, y, zero64);
                nir_def *adj_y = nir_bcsel(&b_, y_neg, x, zero64);
                return nir_isub(&b_, nir_isub(&b_, uhi, adj_x), adj_y);
            };
            const unsigned nc = std::min<unsigned>(a->num_components, 16u);
            if (nc == 1u) return mul_hi_64_scalar(a, c);
            nir_def *lanes[16]{};
            for (unsigned ci = 0; ci < nc; ++ci) {
                lanes[ci] = mul_hi_64_scalar(nir_channel(&b_, a, ci), nir_channel(&b_, c, ci));
            }
            return nir_vec(&b_, lanes, nc);
        }
        return nullptr;
    }

    bool maybe_lower_math_ext_intrinsic(const std::string &op,
                                        const AirInst &inst,
                                        const std::vector<AirVal> &args,
                                        AirVal &out) {
        auto a0 = [&]() -> nir_def * { return (!args.empty() && args[0].ssa) ? args[0].ssa : nullptr; };
        auto a1 = [&]() -> nir_def * { return (args.size() >= 2 && args[1].ssa) ? args[1].ssa : nullptr; };
        auto a2 = [&]() -> nir_def * { return (args.size() >= 3 && args[2].ssa) ? args[2].ssa : nullptr; };

        if (starts_with(op, "air.frexp.") && a0()) {
            nir_def *x = a0();
            const uint32_t bs = x->bit_size;
            if (bs == 16u || bs == 32u) {
                nir_def *x32 = (bs == 16u) ? nir_f2f32(&b_, x) : x;
                nir_def *sign = nir_iand(&b_, x32, nir_imm_int(&b_, static_cast<int>(0x80000000u)));
                nir_def *abs_bits = nir_iand(&b_, x32, nir_imm_int(&b_, 0x7FFFFFFF));
                nir_def *raw_exp = nir_ushr_imm(&b_, abs_bits, 23);
                nir_def *raw_mant = nir_iand(&b_, abs_bits, nir_imm_int(&b_, 0x007FFFFF));
                nir_def *exp_half = nir_imm_int(&b_, 0x3F000000);
                nir_def *m_norm = nir_ior(&b_, nir_ior(&b_, sign, exp_half), raw_mant);
                nir_def *e_norm = nir_iadd_imm(&b_, raw_exp, -126);

                // FTZ-safe integer subnormal normalization (abs_bits != 0 && raw_exp == 0).
                nir_def *is_zero = nir_ieq_imm(&b_, abs_bits, 0);
                nir_def *is_inf_nan = nir_ieq_imm(&b_, raw_exp, 255);
                nir_def *is_special = nir_ior(&b_, is_zero, is_inf_nan);
                nir_def *is_sub = nir_iand(&b_, nir_ieq_imm(&b_, raw_exp, 0), nir_inot(&b_, is_zero));
                nir_def *msb = nir_ufind_msb(&b_, nir_bcsel(&b_, is_sub, abs_bits, nir_imm_int(&b_, 1)));
                nir_def *shift = nir_isub(&b_, nir_imm_int(&b_, 23), msb);
                nir_def *sub_mant = nir_iand(&b_, nir_ishl(&b_, abs_bits, shift), nir_imm_int(&b_, 0x007FFFFF));
                nir_def *m_sub = nir_ior(&b_, nir_ior(&b_, sign, exp_half), sub_mant);
                nir_def *e_sub = nir_iadd_imm(&b_, msb, -148);

                nir_def *m32 = nir_bcsel(&b_, is_special, x32, nir_bcsel(&b_, is_sub, m_sub, m_norm));
                nir_def *e32 = nir_bcsel(&b_, is_special, nir_imm_int(&b_, 0), nir_bcsel(&b_, is_sub, e_sub, e_norm));
                nir_def *m_out = (bs == 16u) ? nir_bcsel(&b_, is_special, x, nir_f2f16(&b_, m32)) : m32;

                if (args.size() >= 2 && args[1].is_ptr) {
                    uint32_t exp_bits = 32u;
                    const uint32_t ptid = args[1].ptr.pointee_tid;
                    if (ptid < cur_mod_->types.size()) {
                        const AirType &pt = cur_mod_->types[ptid];
                        const AirType &et = (pt.kind == TypeKind::Vector && pt.elem_type < cur_mod_->types.size())
                                                ? cur_mod_->types[pt.elem_type]
                                                : pt;
                        if (et.kind == TypeKind::Integer && et.bit_width == 16u) exp_bits = 16u;
                    }
                    AirVal ev;
                    ev.type_id = find_int_tid(exp_bits);
                    ev.ssa = (exp_bits == 16u) ? nir_i2i16(&b_, e32) : e32;
                    const uint32_t align = std::max(1u, (exp_bits / 8u) * ev.ssa->num_components);
                    if (!lower_store(args[1].ptr, ev, align)) return false;
                    out.ssa = m_out;
                    return true;
                }
                if (inst.type_id < cur_mod_->types.size() &&
                    cur_mod_->types[inst.type_id].kind == TypeKind::Struct &&
                    cur_mod_->types[inst.type_id].fields.size() >= 2) {
                    out.is_agg = true;
                    AirVal f0, f1;
                    f0.type_id = cur_mod_->types[inst.type_id].fields[0]; f0.ssa = m_out;
                    f1.type_id = cur_mod_->types[inst.type_id].fields[1]; f1.ssa = e32;
                    out.agg = {f0, f1};
                    return true;
                }
                out.ssa = m_out;
                return true;
            }
        }

        if ((starts_with(op, "llvm.uadd.sat.") || starts_with(op, "air.add_sat.u.")) && a0() && a1()) {
            nir_def *a = a0(), *c = a1();
            const uint32_t bs = a->bit_size;
            if (bs == 8u || bs == 16u || bs == 32u || bs == 64u) {
                nir_def *sum = nir_iadd(&b_, a, c);
                nir_def *max_u = nir_imm_intN_t(&b_, ~0ULL, bs);
                out.ssa = nir_bcsel(&b_, nir_ult(&b_, sum, a), max_u, sum);
                return true;
            }
        }
        if ((starts_with(op, "llvm.usub.sat.") || starts_with(op, "air.sub_sat.u.")) && a0() && a1()) {
            nir_def *a = a0(), *c = a1();
            const uint32_t bs = a->bit_size;
            if (bs == 8u || bs == 16u || bs == 32u || bs == 64u) {
                out.ssa = nir_isub(&b_, nir_umax(&b_, a, c), c);
                return true;
            }
        }
        if ((starts_with(op, "llvm.sadd.sat.") || starts_with(op, "air.add_sat.s.")) && a0() && a1()) {
            nir_def *a = a0(), *c = a1();
            const uint32_t bs = a->bit_size;
            if (bs == 8u || bs == 16u || bs == 32u || bs == 64u) {
                const uint64_t min_bits = 1ULL << (bs - 1u);
                const uint64_t max_bits = min_bits - 1ULL;
                nir_def *sum = nir_iadd(&b_, a, c);
                nir_def *zero = nir_imm_intN_t(&b_, 0ULL, bs);
                nir_def *ovf = nir_ilt(&b_, nir_iand(&b_, nir_ixor(&b_, a, sum), nir_ixor(&b_, c, sum)), zero);
                nir_def *sat = nir_bcsel(&b_, nir_ilt(&b_, a, zero),
                                         nir_imm_intN_t(&b_, min_bits, bs),
                                         nir_imm_intN_t(&b_, max_bits, bs));
                out.ssa = nir_bcsel(&b_, ovf, sat, sum);
                return true;
            }
        }
        if ((starts_with(op, "llvm.ssub.sat.") || starts_with(op, "air.sub_sat.s.")) && a0() && a1()) {
            nir_def *a = a0(), *c = a1();
            const uint32_t bs = a->bit_size;
            if (bs == 8u || bs == 16u || bs == 32u || bs == 64u) {
                const uint64_t min_bits = 1ULL << (bs - 1u);
                const uint64_t max_bits = min_bits - 1ULL;
                nir_def *diff = nir_isub(&b_, a, c);
                nir_def *zero = nir_imm_intN_t(&b_, 0ULL, bs);
                nir_def *ovf = nir_ilt(&b_, nir_iand(&b_, nir_ixor(&b_, a, c), nir_ixor(&b_, a, diff)), zero);
                nir_def *sat = nir_bcsel(&b_, nir_ilt(&b_, a, zero),
                                         nir_imm_intN_t(&b_, min_bits, bs),
                                         nir_imm_intN_t(&b_, max_bits, bs));
                out.ssa = nir_bcsel(&b_, ovf, sat, diff);
                return true;
            }
        }

        if ((starts_with(op, "air.copysign.") || starts_with(op, "llvm.copysign.")) && a0() && a1()) {
            nir_def *x = a0();
            nir_def *y = a1();
            const uint32_t bs = x->bit_size;
            if (bs == 16u || bs == 32u || bs == 64u) {
                const uint64_t sign_bit = (bs == 16u) ? 0x8000ULL
                                        : ((bs == 32u) ? 0x80000000ULL : 0x8000000000000000ULL);
                const uint64_t mag_mask = sign_bit - 1ULL;
                nir_def *s_c = nir_imm_intN_t(&b_, sign_bit, bs);
                nir_def *m_c = nir_imm_intN_t(&b_, mag_mask, bs);
                out.ssa = nir_ior(&b_, nir_iand(&b_, x, m_c), nir_iand(&b_, y, s_c));
                return true;
            }
        }

        if (starts_with(op, "air.nextafter.") && a0() && a1()) {
            nir_def *x = a0();
            nir_def *y = a1();
            const uint32_t bs = x->bit_size;
            if (bs == 16u || bs == 32u) {
                const uint64_t sign_bit = (bs == 16u) ? 0x8000ULL : 0x80000000ULL;
                const uint64_t abs_mask = (bs == 16u) ? 0x7FFFULL : 0x7FFFFFFFULL;
                const uint64_t inf_mask = (bs == 16u) ? 0x7C00ULL : 0x7F800000ULL;
                nir_def *sign_c = nir_imm_intN_t(&b_, sign_bit, bs);
                nir_def *abs_c  = nir_imm_intN_t(&b_, abs_mask, bs);
                nir_def *inf_c  = nir_imm_intN_t(&b_, inf_mask, bs);
                nir_def *one_c  = nir_imm_intN_t(&b_, 1ULL, bs);
                nir_def *zero_c = nir_imm_intN_t(&b_, 0ULL, bs);
                nir_def *ax = nir_iand(&b_, x, abs_c);
                nir_def *ay = nir_iand(&b_, y, abs_c);
                nir_def *x_nan = nir_ult(&b_, inf_c, ax);
                nir_def *y_nan = nir_ult(&b_, inf_c, ay);
                nir_def *any_nan = nir_ior(&b_, x_nan, y_nan);
                nir_def *x_zero = nir_ieq(&b_, ax, zero_c);
                nir_def *y_zero = nir_ieq(&b_, ay, zero_c);
                nir_def *xy_eq = nir_ior(&b_, nir_ieq(&b_, x, y), nir_iand(&b_, x_zero, y_zero));
                nir_def *x_neg = nir_ine(&b_, nir_iand(&b_, x, sign_c), zero_c);
                nir_def *y_neg = nir_ine(&b_, nir_iand(&b_, y, sign_c), zero_c);
                nir_def *ox = nir_bcsel(&b_, x_neg, nir_ineg(&b_, ax), ax);
                nir_def *oy = nir_bcsel(&b_, y_neg, nir_ineg(&b_, ay), ay);
                nir_def *x_lt_y = nir_ilt(&b_, ox, oy);
                nir_def *inc = nir_ixor(&b_, x_neg, x_lt_y);
                nir_def *stepped = nir_bcsel(&b_, inc, nir_iadd(&b_, x, one_c), nir_isub(&b_, x, one_c));
                nir_def *from_zero = nir_ior(&b_, nir_iand(&b_, y, sign_c), one_c);
                nir_def *res = nir_bcsel(&b_, x_zero, from_zero, stepped);
                res = nir_bcsel(&b_, xy_eq, y, res);
                res = nir_bcsel(&b_, any_nan, nir_fadd(&b_, x, y), res);
                out.ssa = res;
                return true;
            }
        }

        if ((starts_with(op, "air.mul_hi.s.") || starts_with(op, "air.mul_hi.u.")) && a0() && a1()) {
            const bool is_signed = starts_with(op, "air.mul_hi.s.");
            if (nir_def *hi = emit_mul_hi_val(a0(), a1(), is_signed)) {
                out.ssa = hi;
                return true;
            }
        }

        if ((starts_with(op, "air.mad_hi.s.") || starts_with(op, "air.mad_hi.u.")) && a0() && a1() && a2()) {
            const bool is_signed = starts_with(op, "air.mad_hi.s.");
            if (nir_def *hi = emit_mul_hi_val(a0(), a1(), is_signed)) {
                out.ssa = nir_iadd(&b_, hi, a2());
                return true;
            }
        }

        return false;
    }
