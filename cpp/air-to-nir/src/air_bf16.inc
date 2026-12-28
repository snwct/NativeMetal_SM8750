// SPDX-License-Identifier: BSD-2-Clause-Patent
// Modular MSL 3.1 BF16 (bfloat / bfloat2 / bfloat3 / bfloat4) intrinsic lowering.
// Included inside AirToNirLowerer (cpp/air-to-nir/src/air_to_nir.cpp).

    bool is_bf16_bit_preserving_intrinsic(const std::string &name) const {
        return starts_with(name, "air.simd_shuffle.") ||
               starts_with(name, "air.simd_shuffle_down.") ||
               starts_with(name, "air.simd_shuffle_up.") ||
               starts_with(name, "air.simd_shuffle_xor.") ||
               starts_with(name, "air.simd_shuffle_rotate_down.") ||
               starts_with(name, "air.simd_shuffle_rotate_up.") ||
               starts_with(name, "air.simd_broadcast.") ||
               starts_with(name, "air.simd_broadcast_first.") ||
               starts_with(name, "air.quad_broadcast.") ||
               starts_with(name, "air.quad_shuffle.") ||
               starts_with(name, "air.quad_shuffle_down.") ||
               starts_with(name, "air.quad_shuffle_up.") ||
               starts_with(name, "air.quad_shuffle_xor.") ||
               starts_with(name, "air.is_uniform.");
    }

    bool is_bf16_natively_aware_intrinsic(const std::string &name) const {
        return starts_with(name, "llvm.lifetime.") || starts_with(name, "llvm.dbg.") ||
               starts_with(name, "llvm.assume") || starts_with(name, "llvm.experimental.noalias") ||
               starts_with(name, "air.alias") ||
               starts_with(name, "llvm.memcpy.") || starts_with(name, "llvm.memmove.") ||
               starts_with(name, "llvm.memset.") ||
               starts_with(name, "air.convert.") ||
               starts_with(name, "air.simdgroup_matrix_8x8_") ||
               starts_with(name, "air.simdgroup_async_copy_") ||
               is_bf16_bit_preserving_intrinsic(name);
    }

    bool is_bf16_promotable_fp_intrinsic(const std::string &name) const {
        std::string norm;
        if (starts_with(name, "air.fast_")) {
            norm.assign("air.").append(name, 9, std::string::npos);
        }
        const std::string &op = norm.empty() ? name : norm;
        return starts_with(name, "llvm.fabs.") ||
               starts_with(name, "llvm.fma.") ||
               starts_with(name, "llvm.fmuladd.") ||
               starts_with(name, "llvm.minnum.") ||
               starts_with(name, "llvm.maxnum.") ||
               starts_with(name, "llvm.copysign.") ||
               starts_with(name, "llvm.floor.") ||
               starts_with(name, "llvm.ceil.") ||
               starts_with(name, "llvm.trunc.") ||
               starts_with(name, "llvm.round.") ||
               starts_with(name, "llvm.rint.") ||
               starts_with(name, "llvm.sqrt.") ||
               starts_with(op, "air.fma.") ||
               starts_with(op, "air.mad.") ||
               starts_with(op, "air.fabs.") ||
               starts_with(op, "air.fmin.") ||
               starts_with(op, "air.fmax.") ||
               starts_with(op, "air.fmin3.") ||
               starts_with(op, "air.fmax3.") ||
               starts_with(op, "air.fmedian3.") ||
               starts_with(op, "air.clamp.") ||
               starts_with(op, "air.saturate.") ||
               starts_with(op, "air.copysign.") ||
               starts_with(op, "air.floor.") ||
               starts_with(op, "air.ceil.") ||
               starts_with(op, "air.trunc.") ||
               starts_with(op, "air.round.") ||
               starts_with(op, "air.rint.") ||
               starts_with(op, "air.fract.") ||
               starts_with(op, "air.sign.") ||
               starts_with(op, "air.sqrt.") ||
               starts_with(op, "air.rsqrt.") ||
               starts_with(op, "air.exp.") ||
               starts_with(op, "air.exp2.") ||
               starts_with(op, "air.exp10.") ||
               starts_with(op, "air.log.") ||
               starts_with(op, "air.log2.") ||
               starts_with(op, "air.log10.") ||
               starts_with(op, "air.sin.") ||
               starts_with(op, "air.cos.") ||
               starts_with(op, "air.tan.") ||
               starts_with(op, "air.sinh.") ||
               starts_with(op, "air.cosh.") ||
               starts_with(op, "air.tanh.") ||
               starts_with(op, "air.asin.") ||
               starts_with(op, "air.acos.") ||
               starts_with(op, "air.atan.") ||
               starts_with(op, "air.atan2.") ||
               starts_with(op, "air.pow.") ||
               starts_with(op, "air.powr.") ||
               starts_with(op, "air.ldexp.") ||
               starts_with(op, "air.nextafter.") ||
               starts_with(op, "air.isnan.") ||
               starts_with(op, "air.isinf.") ||
               starts_with(op, "air.isfinite.") ||
               starts_with(op, "air.simd_sum.") ||
               starts_with(op, "air.simd_product.") ||
               starts_with(op, "air.simd_min.") ||
               starts_with(op, "air.simd_max.") ||
               starts_with(op, "air.simd_prefix_inclusive_sum.") ||
               starts_with(op, "air.simd_prefix_exclusive_sum.") ||
               starts_with(op, "air.simd_prefix_inclusive_product.") ||
               starts_with(op, "air.simd_prefix_exclusive_product.") ||
               starts_with(op, "air.quad_sum.") ||
               starts_with(op, "air.quad_product.") ||
               starts_with(op, "air.quad_min.") ||
               starts_with(op, "air.quad_max.");
    }

    // Returns true if this helper handled (or failed) the call; false means continue normal lowering.
    bool maybe_lower_bf16_intrinsic(const std::string &name,
                                    const AirInst &inst,
                                    const std::vector<AirVal> &args,
                                    AirVal &out,
                                    bool &ok_out) {
        if (!bf16_lowering_enabled() || in_bf16_promote_) return false;
        bool any_bf16 = is_bf16_type(inst.type_id);
        for (size_t i = 0; !any_bf16 && i < args.size(); ++i) {
            any_bf16 = is_bf16_type(args[i].type_id);
        }
        if (!any_bf16) return false;
        if (is_bf16_natively_aware_intrinsic(name)) return false;

        if (!is_bf16_promotable_fp_intrinsic(name)) {
            ok_out = fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported BF16 intrinsic: " + name);
            return true;
        }

        // Promote BF16 SSA inputs to FP32, rewrite "bf16" -> "f32" in the intrinsic name,
        // delegate to the existing FP32 lowering, and round-to-nearest-even back to BF16 if needed.
        std::string promoted_name = name;
        for (size_t pos = 0; (pos = promoted_name.find("bf16", pos)) != std::string::npos; pos += 3) {
            promoted_name.replace(pos, 4, "f32");
        }
        std::vector<AirVal> promoted_args = args;
        for (auto &av : promoted_args) {
            if (is_bf16_type(av.type_id) && av.ssa) {
                av.ssa = bf16_to_f32(av.ssa);
            }
        }
        in_bf16_promote_ = true;
        const bool ok = lower_intrinsic_call(promoted_name, inst, promoted_args, out);
        in_bf16_promote_ = false;
        if (ok && is_bf16_type(inst.type_id) && out.ssa) {
            out.ssa = f32_to_bf16(out.ssa);
        }
        ok_out = ok;
        return true;
    }
