// SPDX-License-Identifier: BSD-2-Clause-Patent
// Metal 3 Indirect Command Buffers (GPU-side shader encoding intrinsics:
// air.get_size_command_buffer, air.*_render_command*, air.*_compute_command*).
// Included inside AirToNirLowerer (mirrors air_barycentric.inc / air_imageblock.inc).
//
// Canonical GPU memory layout (matching rust/metal-plan/src/icb.rs & NMV2IndirectCommandBuffer.h):
//   Header (64 bytes at icb_va + 0):
//     +0:  u32 magic (0x4E4D4943)
//     +4:  u32 max_commands
//     +8:  u32 command_types
//     +12: u32 flags
//     ...
//   Slot i (1024 bytes at icb_va + 64 + i * 1024):
//     Render slot:
//       +0:   u32 cmd_kind (0=Empty, 1=Draw, 2=DrawIndexed)
//       +4:   u32 prim_type (0..4)
//       +8:   u32 index_type (0=u16, 1=u32)
//       +12:  u32 flags (bit0=has_pso, bit1=cull, bit2=winding, bit3=fill, bit4=depth_bias, bit5=depth_clip, bit6=dss)
//       +16:  u64 pso_handle
//       +24:  u32 vertex_start_or_base_vertex
//       +28:  u32 vertex_or_index_count
//       +32:  u32 instance_count
//       +36:  u32 base_instance
//       +40:  u64 index_buffer_va
//       +48:  u32 vbuf_mask
//       +52:  u32 fbuf_mask
//       +56:  u32 cull_winding_fill_clip (byte0=cull, byte1=winding, byte2=fill, byte3=clip)
//       +64:  f32 depth_bias, depth_slope_scale, depth_clamp
//       +80:  u64 dss_handle
//       +88:  u32 vbuf_stride_mask
//       +96:  u64 vbuf_va[32]      (256 B)
//       +352: u64 fbuf_va[32]      (256 B)
//       +608: u32 vbuf_stride[32]  (128 B)
//     Compute slot:
//       +0:   u32 cmd_kind (0=Empty, 3=DispatchThreadgroups, 4=DispatchThreads)
//       +4:   u32 flags (bit0=has_pso, bit1=barrier, bit2=stage_in_region)
//       +8:   u64 pso_handle
//       +16:  u32 grid[3]          (threadgroupsPerGrid or threadsPerGrid)
//       +32:  u32 tg[3]            (threadsPerThreadgroup)
//       +44:  u32 kbuf_mask
//       +48:  u32 ktg_mask
//       +52:  u32 kbuf_stride_mask
//       +56:  u32 stage_in_origin[3]
//       +68:  u32 stage_in_size[3]
//       +96:  u64 kbuf_va[32]      (256 B)
//       +352: u32 ktg_len[32]      (128 B)
//       +480: u32 kbuf_stride[32]  (128 B)

    static bool is_icb_intrinsic(const std::string &name) {
        return name == "air.get_size_command_buffer" ||
               name.find("_render_command") != std::string::npos ||
               name.find("_compute_command") != std::string::npos;
    }

    nir_def *icb_extract_va(const AirVal &v) {
        if (v.is_ptr) {
            if (v.ptr.kind == PtrKind::GlobalAddr) {
                return effective_global_va(v.ptr);
            }
            if (can_materialize_buffer_va(v.ptr)) {
                if (nir_def *va = materialize_buffer_va(v.ptr)) return va;
            }
            if (v.ptr.kind == PtrKind::Invalid) {
                return nir_imm_int64(&b_, 0);
            }
        }
        if (v.ssa) {
            if (v.ssa->bit_size == 64u) return v.ssa;
            return nir_u2u64(&b_, v.ssa);
        }
        return nir_imm_int64(&b_, 0);
    }

    nir_def *icb_load_u32(nir_def *addr) {
        struct _nir_load_global_indices gidx{};
        gidx.align_mul = 4u;
        gidx.align_offset = 0u;
        return _nir_build_load_global(&b_, 1, 32, addr, gidx);
    }

    void icb_store_u32(nir_def *addr, nir_def *val) {
        struct _nir_store_global_indices gidx{};
        gidx.write_mask = 0x1u;
        gidx.align_mul = 4u;
        gidx.align_offset = 0u;
        _nir_build_store_global(&b_, as_u32(val), addr, gidx);
    }

    void icb_store_u64(nir_def *addr, nir_def *val64) {
        nir_def *pair = nir_unpack_64_2x32(&b_, val64);
        struct _nir_store_global_indices gidx{};
        gidx.write_mask = 0x3u;
        gidx.align_mul = 8u;
        gidx.align_offset = 0u;
        _nir_build_store_global(&b_, pair, addr, gidx);
    }

    void icb_store_uvec4(nir_def *addr, nir_def *v4) {
        struct _nir_store_global_indices gidx{};
        gidx.write_mask = 0xFu;
        gidx.align_mul = 16u;
        gidx.align_offset = 0u;
        _nir_build_store_global(&b_, v4, addr, gidx);
    }

    void icb_rmw_u32_or(nir_def *addr, nir_def *bits) {
        nir_def *cur = icb_load_u32(addr);
        icb_store_u32(addr, nir_ior(&b_, cur, as_u32(bits)));
    }

    void icb_rmw_u32_and(nir_def *addr, uint32_t keep_mask) {
        nir_def *cur = icb_load_u32(addr);
        icb_store_u32(addr, nir_iand_imm(&b_, cur, keep_mask));
    }

    // Compute guarded slot VA and push a bounds-check `nir_if`: caller MUST call nir_pop_if.
    nir_if *icb_begin_slot_guard(nir_def *icb_va, nir_def *cmd_idx, nir_def **out_slot_va) {
        nir_def *idx32 = as_u32(cmd_idx);
        nir_def *nz = nir_ine_imm(&b_, icb_va, 0);
        nir_def *max_cmds = nir_imm_int(&b_, 0);
        // Safe load of max_commands only when icb_va != 0.
        nir_variable *max_var = nir_local_variable_create(b_.impl, glsl_uint_type(), "icb_max");
        nir_store_var(&b_, max_var, max_cmds, 1u);
        nir_if *nz_if = nir_push_if(&b_, nz);
        nir_store_var(&b_, max_var, icb_load_u32(nir_iadd_imm(&b_, icb_va, 4)), 1u);
        nir_pop_if(&b_, nz_if);

        nir_def *in_bounds = nir_iand(&b_, nz, nir_ult(&b_, idx32, nir_load_var(&b_, max_var)));
        nir_def *off64 = nir_iadd_imm(&b_, nir_ishl_imm(&b_, nir_u2u64(&b_, idx32), 10), 64);
        *out_slot_va = nir_iadd(&b_, icb_va, off64);
        return nir_push_if(&b_, in_bounds);
    }

    void icb_reset_slot_header(nir_def *slot_va) {
        nir_def *z4 = nir_imm_ivec4(&b_, 0, 0, 0, 0);
        for (int64_t off = 0; off < 96; off += 16) {
            icb_store_uvec4(nir_iadd_imm(&b_, slot_va, off), z4);
        }
    }

    void icb_copy_full_slot(nir_def *dst_slot_va, nir_def *src_slot_va) {
        // Copy all 1024 bytes (64 x 16B uvec4) via a compact NIR loop.
        nir_variable *iv = nir_local_variable_create(b_.impl, glsl_uint_type(), "icb_cpy_i");
        nir_store_var(&b_, iv, nir_imm_int(&b_, 0), 1u);
        nir_loop *loop = nir_push_loop(&b_);
        nir_def *i = nir_load_var(&b_, iv);
        nir_if *done = nir_push_if(&b_, nir_uge_imm(&b_, i, 64u));
        nir_jump(&b_, nir_jump_break);
        nir_pop_if(&b_, done);
        nir_def *boff = nir_ishl_imm(&b_, nir_u2u64(&b_, i), 4);
        struct _nir_load_global_indices lidx{};
        lidx.align_mul = 16u;
        lidx.align_offset = 0u;
        nir_def *v = _nir_build_load_global(&b_, 4, 32, nir_iadd(&b_, src_slot_va, boff), lidx);
        icb_store_uvec4(nir_iadd(&b_, dst_slot_va, boff), v);
        nir_store_var(&b_, iv, nir_iadd_imm(&b_, i, 1), 1u);
        nir_pop_loop(&b_, loop);
    }

    bool lower_icb_call(const std::string &name,
                        const AirInst &inst,
                        const std::vector<AirVal> &args,
                        AirVal &out) {
        out.type_id = inst.type_id;

        if (name == "air.get_size_command_buffer") {
            if (args.empty()) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing icb operand");
            }
            nir_def *icb_va = icb_extract_va(args[0]);
            nir_variable *sz_var = nir_local_variable_create(b_.impl, glsl_uint_type(), "icb_sz");
            nir_store_var(&b_, sz_var, nir_imm_int(&b_, 0), 1u);
            nir_if *nz_if = nir_push_if(&b_, nir_ine_imm(&b_, icb_va, 0));
            nir_store_var(&b_, sz_var, icb_load_u32(nir_iadd_imm(&b_, icb_va, 4)), 1u);
            nir_pop_if(&b_, nz_if);
            out.ssa = nir_load_var(&b_, sz_var);
            return true;
        }

        // All remaining ICB intrinsics take (icb, cmd_idx, ...) and write to device memory.
        if (args.size() < 2u || !args[1].ssa) {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " requires (icb, index)");
        }
        module_has_device_writes_ = true;
        nir_def *icb_va = icb_extract_va(args[0]);
        nir_def *cmd_idx = as_u32(args[1].ssa);

        if (name == "air.reset_render_command" || name == "air.reset_compute_command") {
            nir_def *slot_va = nullptr;
            nir_if *guard = icb_begin_slot_guard(icb_va, cmd_idx, &slot_va);
            icb_reset_slot_header(slot_va);
            nir_pop_if(&b_, guard);
            return true;
        }

        if (name == "air.copy_render_command" || name == "air.copy_compute_command") {
            if (args.size() < 4u || !args[3].ssa) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " requires 4 operands");
            }
            nir_def *src_va = icb_extract_va(args[2]);
            nir_def *src_idx = as_u32(args[3].ssa);
            nir_def *dst_slot = nullptr;
            nir_if *g_dst = icb_begin_slot_guard(icb_va, cmd_idx, &dst_slot);
            nir_def *src_slot = nullptr;
            nir_if *g_src = icb_begin_slot_guard(src_va, src_idx, &src_slot);
            icb_copy_full_slot(dst_slot, src_slot);
            nir_pop_if(&b_, g_src);
            nir_pop_if(&b_, g_dst);
            return true;
        }

        // --- Render command intrinsics ---
        if (name == "air.set_pipeline_state_render_command") {
            if (args.size() < 3u) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing pso");
            nir_def *pso_va = icb_extract_va(args[2]);
            nir_def *slot_va = nullptr;
            nir_if *guard = icb_begin_slot_guard(icb_va, cmd_idx, &slot_va);
            icb_store_u64(nir_iadd_imm(&b_, slot_va, 16), pso_va);
            icb_rmw_u32_or(nir_iadd_imm(&b_, slot_va, 12), nir_imm_int(&b_, 1));
            nir_pop_if(&b_, guard);
            return true;
        }

        if (starts_with(name, "air.set_vertex_buffer_render_command")) {
            // Signature: (icb, idx, ptr, stride_i64, slot_i32) or 4-arg legacy (icb, idx, ptr, slot_i32)
            if (args.size() < 4u) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing args");
            nir_def *buf_va = icb_extract_va(args[2]);
            const bool has_stride = (args.size() >= 5u && args[3].ssa && args[4].ssa);
            nir_def *stride64 = has_stride ? args[3].ssa : nir_imm_int64(&b_, -1);
            if (stride64->bit_size != 64u) stride64 = nir_u2u64(&b_, stride64);
            nir_def *slot_idx = as_u32(has_stride ? args[4].ssa : args[3].ssa);

            nir_def *slot_va = nullptr;
            nir_if *guard = icb_begin_slot_guard(icb_va, cmd_idx, &slot_va);
            nir_if *s_ok = nir_push_if(&b_, nir_ult_imm(&b_, slot_idx, 31u));
            nir_def *va_off = nir_iadd_imm(&b_, nir_ishl_imm(&b_, nir_u2u64(&b_, slot_idx), 3), 96);
            icb_store_u64(nir_iadd(&b_, slot_va, va_off), buf_va);
            nir_def *bit = nir_ishl(&b_, nir_imm_int(&b_, 1), slot_idx);
            icb_rmw_u32_or(nir_iadd_imm(&b_, slot_va, 48), bit);
            nir_if *has_st = nir_push_if(&b_, nir_ine_imm(&b_, stride64, -1));
            nir_def *st_off = nir_iadd_imm(&b_, nir_ishl_imm(&b_, nir_u2u64(&b_, slot_idx), 2), 608);
            icb_store_u32(nir_iadd(&b_, slot_va, st_off), nir_u2u32(&b_, stride64));
            icb_rmw_u32_or(nir_iadd_imm(&b_, slot_va, 88), bit);
            nir_pop_if(&b_, has_st);
            nir_pop_if(&b_, s_ok);
            nir_pop_if(&b_, guard);
            return true;
        }

        if (starts_with(name, "air.set_fragment_buffer_render_command")) {
            if (args.size() < 4u || !args[3].ssa) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing args");
            }
            nir_def *buf_va = icb_extract_va(args[2]);
            nir_def *slot_idx = as_u32(args[3].ssa);
            nir_def *slot_va = nullptr;
            nir_if *guard = icb_begin_slot_guard(icb_va, cmd_idx, &slot_va);
            nir_if *s_ok = nir_push_if(&b_, nir_ult_imm(&b_, slot_idx, 31u));
            nir_def *va_off = nir_iadd_imm(&b_, nir_ishl_imm(&b_, nir_u2u64(&b_, slot_idx), 3), 352);
            icb_store_u64(nir_iadd(&b_, slot_va, va_off), buf_va);
            icb_rmw_u32_or(nir_iadd_imm(&b_, slot_va, 52), nir_ishl(&b_, nir_imm_int(&b_, 1), slot_idx));
            nir_pop_if(&b_, s_ok);
            nir_pop_if(&b_, guard);
            return true;
        }

        if (name == "air.draw_primitives_render_command") {
            if (args.size() < 7u) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " requires 7 args");
            nir_def *slot_va = nullptr;
            nir_if *guard = icb_begin_slot_guard(icb_va, cmd_idx, &slot_va);
            icb_store_u32(slot_va, nir_imm_int(&b_, 1));                       // cmd_kind = Draw
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 4), as_u32(args[2].ssa)); // prim_type
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 24), as_u32(args[3].ssa));// vertex_start
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 28), as_u32(args[4].ssa));// vertex_count
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 32), as_u32(args[5].ssa));// instance_count
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 36), as_u32(args[6].ssa));// base_instance
            nir_pop_if(&b_, guard);
            return true;
        }

        if (starts_with(name, "air.draw_indexed_primitives_render_command")) {
            if (args.size() < 8u) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " requires 8 args");
            const uint32_t idx_type = name.ends_with("i32") ? 1u : 0u;
            nir_def *ibuf_va = icb_extract_va(args[4]);
            nir_def *slot_va = nullptr;
            nir_if *guard = icb_begin_slot_guard(icb_va, cmd_idx, &slot_va);
            icb_store_u32(slot_va, nir_imm_int(&b_, 2));                        // cmd_kind = DrawIndexed
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 4), as_u32(args[2].ssa));  // prim_type
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 8), nir_imm_int(&b_, idx_type));
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 28), as_u32(args[3].ssa)); // index_count
            icb_store_u64(nir_iadd_imm(&b_, slot_va, 40), ibuf_va);             // index_buffer_va
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 32), as_u32(args[5].ssa)); // instance_count
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 24), as_u32(args[6].ssa)); // base_vertex
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 36), as_u32(args[7].ssa)); // base_instance
            nir_pop_if(&b_, guard);
            return true;
        }

        if (name == "air.set_cull_mode_render_command" ||
            name == "air.set_front_facing_winding_render_command" ||
            name == "air.set_triangle_fill_mode_render_command" ||
            name == "air.set_depth_clip_mode_render_command") {
            if (args.size() < 3u || !args[2].ssa) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name);
            uint32_t byte_shift = 0u, flag_bit = 1u << 1u;
            if (name == "air.set_front_facing_winding_render_command") { byte_shift = 8u; flag_bit = 1u << 2u; }
            else if (name == "air.set_triangle_fill_mode_render_command") { byte_shift = 16u; flag_bit = 1u << 3u; }
            else if (name == "air.set_depth_clip_mode_render_command") { byte_shift = 24u; flag_bit = 1u << 5u; }
            nir_def *val = nir_ishl_imm(&b_, nir_iand_imm(&b_, as_u32(args[2].ssa), 0xFFu), byte_shift);
            nir_def *slot_va = nullptr;
            nir_if *guard = icb_begin_slot_guard(icb_va, cmd_idx, &slot_va);
            nir_def *cur = icb_load_u32(nir_iadd_imm(&b_, slot_va, 56));
            nir_def *upd = nir_ior(&b_, nir_iand_imm(&b_, cur, ~(0xFFu << byte_shift)), val);
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 56), upd);
            icb_rmw_u32_or(nir_iadd_imm(&b_, slot_va, 12), nir_imm_int(&b_, flag_bit));
            nir_pop_if(&b_, guard);
            return true;
        }

        if (name == "air.set_depth_bias_render_command") {
            if (args.size() < 5u) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name);
            nir_def *slot_va = nullptr;
            nir_if *guard = icb_begin_slot_guard(icb_va, cmd_idx, &slot_va);
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 64), as_u32(args[2].ssa));
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 68), as_u32(args[3].ssa));
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 72), as_u32(args[4].ssa));
            icb_rmw_u32_or(nir_iadd_imm(&b_, slot_va, 12), nir_imm_int(&b_, 1 << 4));
            nir_pop_if(&b_, guard);
            return true;
        }

        if (name == "air.set_depth_stencil_state_render_command") {
            if (args.size() < 3u) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name);
            nir_def *dss_va = icb_extract_va(args[2]);
            nir_def *slot_va = nullptr;
            nir_if *guard = icb_begin_slot_guard(icb_va, cmd_idx, &slot_va);
            icb_store_u64(nir_iadd_imm(&b_, slot_va, 80), dss_va);
            icb_rmw_u32_or(nir_iadd_imm(&b_, slot_va, 12), nir_imm_int(&b_, 1 << 6));
            nir_pop_if(&b_, guard);
            return true;
        }

        // --- Compute command intrinsics ---
        if (name == "air.set_pipeline_state_compute_command") {
            if (args.size() < 3u) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing pso");
            nir_def *pso_va = icb_extract_va(args[2]);
            nir_def *slot_va = nullptr;
            nir_if *guard = icb_begin_slot_guard(icb_va, cmd_idx, &slot_va);
            icb_store_u64(nir_iadd_imm(&b_, slot_va, 8), pso_va);
            icb_rmw_u32_or(nir_iadd_imm(&b_, slot_va, 4), nir_imm_int(&b_, 1));
            nir_pop_if(&b_, guard);
            return true;
        }

        if (starts_with(name, "air.set_kernel_buffer_compute_command")) {
            if (args.size() < 4u) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing args");
            nir_def *buf_va = icb_extract_va(args[2]);
            const bool has_stride = (args.size() >= 5u && args[3].ssa && args[4].ssa);
            nir_def *stride64 = has_stride ? args[3].ssa : nir_imm_int64(&b_, -1);
            if (stride64->bit_size != 64u) stride64 = nir_u2u64(&b_, stride64);
            nir_def *slot_idx = as_u32(has_stride ? args[4].ssa : args[3].ssa);

            nir_def *slot_va = nullptr;
            nir_if *guard = icb_begin_slot_guard(icb_va, cmd_idx, &slot_va);
            nir_if *s_ok = nir_push_if(&b_, nir_ult_imm(&b_, slot_idx, 31u));
            nir_def *va_off = nir_iadd_imm(&b_, nir_ishl_imm(&b_, nir_u2u64(&b_, slot_idx), 3), 96);
            icb_store_u64(nir_iadd(&b_, slot_va, va_off), buf_va);
            nir_def *bit = nir_ishl(&b_, nir_imm_int(&b_, 1), slot_idx);
            icb_rmw_u32_or(nir_iadd_imm(&b_, slot_va, 44), bit);
            nir_if *has_st = nir_push_if(&b_, nir_ine_imm(&b_, stride64, -1));
            nir_def *st_off = nir_iadd_imm(&b_, nir_ishl_imm(&b_, nir_u2u64(&b_, slot_idx), 2), 480);
            icb_store_u32(nir_iadd(&b_, slot_va, st_off), nir_u2u32(&b_, stride64));
            icb_rmw_u32_or(nir_iadd_imm(&b_, slot_va, 52), bit);
            nir_pop_if(&b_, has_st);
            nir_pop_if(&b_, s_ok);
            nir_pop_if(&b_, guard);
            return true;
        }

        if (name == "air.concurrent_dispatch_threadgroups_compute_command" ||
            name == "air.concurrent_dispatch_threads_compute_command") {
            if (args.size() < 4u || !args[2].ssa || !args[3].ssa) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing grid/tg args");
            }
            const uint32_t kind = (name == "air.concurrent_dispatch_threads_compute_command") ? 4u : 3u;
            nir_def *g3 = resize_vec(args[2].ssa, 3);
            nir_def *t3 = resize_vec(args[3].ssa, 3);
            nir_def *slot_va = nullptr;
            nir_if *guard = icb_begin_slot_guard(icb_va, cmd_idx, &slot_va);
            icb_store_u32(slot_va, nir_imm_int(&b_, kind));
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 16), as_u32(nir_channel(&b_, g3, 0)));
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 20), as_u32(nir_channel(&b_, g3, 1)));
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 24), as_u32(nir_channel(&b_, g3, 2)));
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 32), as_u32(nir_channel(&b_, t3, 0)));
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 36), as_u32(nir_channel(&b_, t3, 1)));
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 40), as_u32(nir_channel(&b_, t3, 2)));
            nir_pop_if(&b_, guard);
            return true;
        }

        if (name == "air.set_barrier_compute_command") {
            nir_def *slot_va = nullptr;
            nir_if *guard = icb_begin_slot_guard(icb_va, cmd_idx, &slot_va);
            icb_rmw_u32_or(nir_iadd_imm(&b_, slot_va, 4), nir_imm_int(&b_, 2));
            nir_pop_if(&b_, guard);
            return true;
        }

        if (name == "air.clear_barrier_compute_command") {
            nir_def *slot_va = nullptr;
            nir_if *guard = icb_begin_slot_guard(icb_va, cmd_idx, &slot_va);
            icb_rmw_u32_and(nir_iadd_imm(&b_, slot_va, 4), ~2u);
            nir_pop_if(&b_, guard);
            return true;
        }

        if (name == "air.set_threadgroup_memory_length_compute_command") {
            if (args.size() < 4u || !args[2].ssa || !args[3].ssa) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing length/index");
            }
            nir_def *tg_len = as_u32(args[2].ssa);
            nir_def *slot_idx = as_u32(args[3].ssa);
            nir_def *slot_va = nullptr;
            nir_if *guard = icb_begin_slot_guard(icb_va, cmd_idx, &slot_va);
            nir_if *s_ok = nir_push_if(&b_, nir_ult_imm(&b_, slot_idx, 31u));
            nir_def *off = nir_iadd_imm(&b_, nir_ishl_imm(&b_, nir_u2u64(&b_, slot_idx), 2), 352);
            icb_store_u32(nir_iadd(&b_, slot_va, off), tg_len);
            icb_rmw_u32_or(nir_iadd_imm(&b_, slot_va, 48), nir_ishl(&b_, nir_imm_int(&b_, 1), slot_idx));
            nir_pop_if(&b_, s_ok);
            nir_pop_if(&b_, guard);
            return true;
        }

        if (name == "air.set_stage_in_region_compute_command") {
            if (args.size() < 4u || !args[2].ssa || !args[3].ssa) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing origin/size");
            }
            nir_def *o3 = resize_vec(args[2].ssa, 3);
            nir_def *s3 = resize_vec(args[3].ssa, 3);
            nir_def *slot_va = nullptr;
            nir_if *guard = icb_begin_slot_guard(icb_va, cmd_idx, &slot_va);
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 56), as_u32(nir_channel(&b_, o3, 0)));
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 60), as_u32(nir_channel(&b_, o3, 1)));
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 64), as_u32(nir_channel(&b_, o3, 2)));
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 68), as_u32(nir_channel(&b_, s3, 0)));
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 72), as_u32(nir_channel(&b_, s3, 1)));
            icb_store_u32(nir_iadd_imm(&b_, slot_va, 76), as_u32(nir_channel(&b_, s3, 2)));
            icb_rmw_u32_or(nir_iadd_imm(&b_, slot_va, 4), nir_imm_int(&b_, 4));
            nir_pop_if(&b_, guard);
            return true;
        }

        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported ICB intrinsic: " + name);
    }
