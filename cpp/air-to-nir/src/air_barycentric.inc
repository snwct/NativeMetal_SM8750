// SPDX-License-Identifier: BSD-2-Clause-Patent
// Metal 3 Shader Barycentric Coordinates ([[barycentric_coord]]) and Pull-Model
// Interpolation (interpolant<T>::interpolate_at_{center,centroid,sample,offset}).
// Included inside AirToNirLowerer (mirrors air_imageblock.inc to keep air_to_nir.cpp lean).

    nir_def *build_barycentric_for_mode(unsigned imode, bool sample_interp, bool centroid_interp) {
        if (sample_interp && !opts_.single_sample) {
            struct _nir_load_barycentric_sample_indices bi{};
            bi.interp_mode = imode;
            return _nir_build_load_barycentric_sample(&b_, 32, bi);
        }
        if (centroid_interp) {
            struct _nir_load_barycentric_centroid_indices bi{};
            bi.interp_mode = imode;
            return _nir_build_load_barycentric_centroid(&b_, 32, bi);
        }
        struct _nir_load_barycentric_pixel_indices bi{};
        bi.interp_mode = imode;
        return _nir_build_load_barycentric_pixel(&b_, 32, bi);
    }

    bool lower_barycentric_coord_arg(const AirArgMeta &arg, uint32_t tid, AirVal &av) {
        if (b_.shader->info.stage != MESA_SHADER_FRAGMENT) {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "air.barycentric_coord is only valid in fragment shaders");
        }
        const unsigned imode = (arg.interp == AirInterpMode::NoPerspective)
                                   ? INTERP_MODE_NOPERSPECTIVE
                                   : INTERP_MODE_SMOOTH;
        // On Adreno (ir3 bary.f), IJ = (b1, b2) where v = (1 - b1 - b2)*v0 + b1*v1 + b2*v2,
        // matching Apple Metal [[barycentric_coord]] = float3(b0, b1, b2) = float3(1-i-j, i, j).
        nir_def *ij = build_barycentric_for_mode(imode, arg.sample_interp, arg.centroid_interp);
        nir_def *b1 = nir_channel(&b_, ij, 0);
        nir_def *b2 = nir_channel(&b_, ij, 1);
        nir_def *b0 = nir_fsub(&b_, nir_fsub(&b_, nir_imm_float(&b_, 1.0f), b1), b2);
        nir_def *bary3 = nir_vec3(&b_, b0, b1, b2);

        uint32_t nc = 3, bs = 32;
        bool fp = true;
        get_vec_info(tid, nc, bs, fp);
        if (nc != 3u) bary3 = resize_vec(bary3, nc);
        if (bs == 16u) bary3 = nir_f2f16(&b_, bary3);
        av.ssa = bary3;
        return true;
    }

    bool lower_pull_interpolate_call(const std::string &name,
                                     const AirInst &inst,
                                     const std::vector<AirVal> &args,
                                     AirVal &out) {
        if (b_.shader->info.stage != MESA_SHADER_FRAGMENT) {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        name + " is only valid in fragment shaders");
        }
        if (args.empty() || !args[0].is_ptr || args[0].ptr.kind != PtrKind::PullInterpolant) {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        name + " requires a pull-model interpolant fragment input");
        }
        const uint32_t loc = args[0].ptr.metal_index;
        const uint32_t vslot = VARYING_SLOT_VAR0 + loc;
        const unsigned imode = contains(name, "_no_perspective")
                                   ? INTERP_MODE_NOPERSPECTIVE
                                   : INTERP_MODE_SMOOTH;

        nir_def *bary = nullptr;
        if (starts_with(name, "air.interpolate_center_")) {
            bary = build_barycentric_for_mode(imode, false, false);
        } else if (starts_with(name, "air.interpolate_centroid_")) {
            bary = build_barycentric_for_mode(imode, false, true);
        } else if (starts_with(name, "air.interpolate_sample_")) {
            if (args.size() < 2 || !args[1].ssa) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing sample_id operand");
            }
            if (opts_.single_sample) {
                bary = build_barycentric_for_mode(imode, false, false);
            } else {
                struct _nir_load_barycentric_at_sample_indices bi{};
                bi.interp_mode = imode;
                bary = _nir_build_load_barycentric_at_sample(&b_, 32, as_u32(args[1].ssa), bi);
            }
        } else if (starts_with(name, "air.interpolate_offset_")) {
            if (args.size() < 2 || !args[1].ssa) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing offset operand");
            }
            nir_def *off = args[1].ssa;
            if (off->bit_size == 16) off = nir_f2f32(&b_, off);
            off = resize_vec(off, 2);
            // Metal interpolate_at_offset(float2) uses pixel top-left origin [0, 1] where
            // (0.5, 0.5) is pixel center; NIR load_barycentric_at_offset uses center-relative [-0.5, 0.5].
            nir_def *rel = nir_fsub(&b_, off, nir_imm_vec2(&b_, 0.5f, 0.5f));
            struct _nir_load_barycentric_at_offset_indices bi{};
            bi.interp_mode = imode;
            bary = _nir_build_load_barycentric_at_offset(&b_, 32, rel, bi);
        } else {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported pull interpolation intrinsic: " + name);
        }

        uint32_t nc = 1, bs = 32;
        bool fp = true;
        get_vec_info(inst.type_id, nc, bs, fp);
        struct _nir_load_interpolated_input_indices idx{};
        idx.base = static_cast<int>(loc);
        idx.component = 0;
        idx.dest_type = nir_alu_type_for(inst.type_id);
        idx.io_semantics.location = vslot;
        idx.io_semantics.num_slots = 1;
        out.type_id = inst.type_id;
        out.ssa = _nir_build_load_interpolated_input(&b_, nc, bs, bary, nir_imm_int(&b_, 0), idx);
        return true;
    }
