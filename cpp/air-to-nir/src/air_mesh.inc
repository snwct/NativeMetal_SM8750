// SPDX-License-Identifier: BSD-2-Clause-Patent
// Metal 3 Object & Mesh Shaders (Compute -> Synthetic Passthrough VS -> Hardware Rasterizer).
// Included inside AirToNirLowerer (mirrors air_barycentric.inc / air_icb.inc).

    static bool is_mesh_intrinsic(const std::string &name) {
        return name == "air.set_threadgroups_per_grid_mesh_properties" ||
               name == "air.set_primitive_count_mesh" ||
               name == "air.set_index_mesh" ||
               name == "air.set_position_mesh" ||
               name == "air.set_point_size_mesh" ||
               name == "air.set_primitive_culled_mesh" ||
               starts_with(name, "air.set_vertex_data_mesh.") ||
               starts_with(name, "air.set_primitive_data_mesh.") ||
               starts_with(name, "air.set_render_target_array_index_mesh.") ||
               starts_with(name, "air.set_viewport_array_index_mesh.") ||
               starts_with(name, "air.set_clip_distance_mesh.");
    }

    nir_def *mesh_meta_handle() {
        if (opts_.bindless) {
            return nir_bindless_resource_ir3(&b_, 32, nir_imm_int(&b_, static_cast<int>(NM_AIR_MESH_META_BUFFER_INDEX)),
                                             .desc_set = stage_desc_set());
        }
        return nir_imm_int(&b_, static_cast<int>(NM_AIR_MESH_META_BUFFER_INDEX));
    }

    nir_def *mesh_load_ubo_u32(uint32_t byte_off) {
        struct _nir_load_ubo_indices uidx{};
        uidx.align_mul = 4u;
        uidx.align_offset = 0u;
        uidx.range_base = 0u;
        uidx.range = sizeof(NmAirMeshStageMetaUbo);
        return _nir_build_load_ubo(&b_, 1, 32, mesh_meta_handle(), nir_imm_int(&b_, static_cast<int>(byte_off)), uidx);
    }

    nir_def *mesh_load_ubo_u64(uint32_t byte_off) {
        struct _nir_load_ubo_indices uidx{};
        uidx.align_mul = 8u;
        uidx.align_offset = 0u;
        uidx.range_base = 0u;
        uidx.range = sizeof(NmAirMeshStageMetaUbo);
        nir_def *pair = _nir_build_load_ubo(&b_, 2, 32, mesh_meta_handle(),
                                            nir_imm_int(&b_, static_cast<int>(byte_off)), uidx);
        return nir_pack_64_2x32(&b_, pair);
    }

    nir_def *mesh_load_global_u32(nir_def *addr) {
        struct _nir_load_global_indices gidx{};
        gidx.align_mul = 4u;
        gidx.align_offset = 0u;
        return _nir_build_load_global(&b_, 1, 32, addr, gidx);
    }

    nir_def *mesh_load_global_uvec4(nir_def *addr) {
        struct _nir_load_global_indices gidx{};
        gidx.align_mul = 16u;
        gidx.align_offset = 0u;
        return _nir_build_load_global(&b_, 4, 32, addr, gidx);
    }

    void mesh_store_global_u32(nir_def *addr, nir_def *val) {
        struct _nir_store_global_indices gidx{};
        gidx.write_mask = 0x1u;
        gidx.align_mul = 4u;
        gidx.align_offset = 0u;
        _nir_build_store_global(&b_, as_u32(val), addr, gidx);
    }

    void mesh_store_global_uvec4(nir_def *addr, nir_def *v4) {
        struct _nir_store_global_indices gidx{};
        gidx.write_mask = 0xFu;
        gidx.align_mul = 16u;
        gidx.align_offset = 0u;
        _nir_build_store_global(&b_, v4, addr, gidx);
    }

    nir_def *mesh_global_atomic_iadd(nir_def *addr, nir_def *val) {
        struct _nir_global_atomic_indices gidx{};
        gidx.atomic_op = nir_atomic_op_iadd;
        return _nir_build_global_atomic(&b_, 32, addr, as_u32(val), gidx);
    }

    nir_def *mesh_global_atomic_umin(nir_def *addr, nir_def *val) {
        struct _nir_global_atomic_indices gidx{};
        gidx.atomic_op = nir_atomic_op_umin;
        return _nir_build_global_atomic(&b_, 32, addr, as_u32(val), gidx);
    }

    void mesh_store_shared_u32(uint32_t off, nir_def *val) {
        struct _nir_store_shared_indices sidx{};
        sidx.base = mesh_shared_base_ + off;
        sidx.write_mask = 0x1u;
        sidx.align_mul = 4u;
        sidx.align_offset = 0u;
        _nir_build_store_shared(&b_, as_u32(val), nir_imm_int(&b_, 0), sidx);
    }

    nir_def *mesh_load_shared_u32(uint32_t off) {
        struct _nir_load_shared_indices sidx{};
        sidx.base = mesh_shared_base_ + off;
        sidx.align_mul = 4u;
        sidx.align_offset = 0u;
        return _nir_build_load_shared(&b_, 1, 32, nir_imm_int(&b_, 0), sidx);
    }

    void mesh_workgroup_barrier(bool include_global) {
        struct _nir_barrier_indices bidx{};
        bidx.execution_scope = SCOPE_WORKGROUP;
        bidx.memory_scope = include_global ? SCOPE_DEVICE : SCOPE_WORKGROUP;
        bidx.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
        bidx.memory_modes = include_global
                                ? static_cast<nir_variable_mode>(nir_var_mem_shared | nir_var_mem_ssbo | nir_var_mem_global)
                                : nir_var_mem_shared;
        _nir_build_barrier(&b_, bidx);
    }

    nir_def *mesh_pack_uvec4(nir_def *v) {
        if (!v) return nir_imm_ivec4(&b_, 0, 0, 0, 0);
        nir_def *u = v;
        if (u->bit_size == 1u) {
            u = nir_b2i32(&b_, u);
        } else if (u->bit_size < 32u) {
            u = nir_u2u32(&b_, u);
        } else if (u->bit_size > 32u) {
            u = nir_u2u32(&b_, u);
        }
        nir_def *lanes[4];
        for (uint32_t c = 0u; c < 4u; ++c) {
            lanes[c] = (c < u->num_components) ? nir_channel(&b_, u, c) : nir_imm_int(&b_, 0);
        }
        return nir_vec(&b_, lanes, 4);
    }

    int32_t mesh_find_attr_slot(uint32_t attr_idx, bool is_prim) const {
        if (!is_prim) {
            for (uint32_t i = 0u; i < mesh_meta_.vertex_attr_count; ++i) {
                if (mesh_meta_.vertex_attrs[i].attr_index == attr_idx) return static_cast<int32_t>(i);
            }
        } else {
            for (uint32_t i = 0u; i < mesh_meta_.primitive_attr_count; ++i) {
                if (mesh_meta_.primitive_attrs[i].attr_index == attr_idx) return static_cast<int32_t>(i);
            }
        }
        return -1;
    }

    void emit_mesh_stage_prologue() {
        if (entry_.stage != AirStage::Object && entry_.stage != AirStage::Mesh) return;
        mesh_stage_active_ = true;
        fill_mesh_metadata_from_entry(entry_, mesh_meta_);

        // Register synthetic internal meta UBO at Metal buffer slot 30.
        NmAirBinding mb{};
        mb.kind = NM_AIR_BIND_BUFFER_CONSTANT;
        mb.access = NM_AIR_ACCESS_READ;
        mb.metal_index = NM_AIR_MESH_META_BUFFER_INDEX;
        mb.desc_set = stage_desc_set();
        mb.desc_slot = NM_AIR_MESH_META_BUFFER_INDEX;
        mb.address_space = 2u;
        mb.buffer_size = sizeof(NmAirMeshStageMetaUbo);
        std::snprintf(mb.name, sizeof(mb.name), "%s", "__nm_mesh_stage_meta");
        meta_.bindings.push_back(mb);

        mesh_payload_va_ = mesh_load_ubo_u64(offsetof(NmAirMeshStageMetaUbo, payload_va));
        mesh_obj_to_mesh_va_ = mesh_load_ubo_u64(offsetof(NmAirMeshStageMetaUbo, obj_to_mesh_va));
        mesh_scratch_va_ = mesh_load_ubo_u64(offsetof(NmAirMeshStageMetaUbo, scratch_va));
        mesh_out_verts_va_ = mesh_load_ubo_u64(offsetof(NmAirMeshStageMetaUbo, out_verts_va));
        mesh_payload_stride_ = mesh_load_ubo_u32(offsetof(NmAirMeshStageMetaUbo, payload_stride));
        mesh_scratch_stride_ = mesh_load_ubo_u32(offsetof(NmAirMeshStageMetaUbo, scratch_stride));
        mesh_max_mesh_tgs_ = mesh_load_ubo_u32(offsetof(NmAirMeshStageMetaUbo, max_mesh_tgs));
        mesh_max_out_vertices_ = mesh_load_ubo_u32(offsetof(NmAirMeshStageMetaUbo, max_out_vertices));
        mesh_out_vertex_stride_ = mesh_load_ubo_u32(offsetof(NmAirMeshStageMetaUbo, out_vertex_stride));

        // Reserve 16 bytes of workgroup shared memory for epilogue handoff.
        mesh_shared_base_ = (b_.shader->info.shared_size + 15u) & ~15u;
        b_.shader->info.shared_size = mesh_shared_base_ + 16u;
        meta_.uses_shared_mem = true;

        nir_def *local_idx = nir_load_local_invocation_index(&b_);
        nir_def *is_lane0 = nir_ieq_imm(&b_, local_idx, 0);

        if (entry_.stage == AirStage::Object) {
            nir_def *wg = nir_load_workgroup_id(&b_);
            nir_def *nwg = nir_load_num_workgroups(&b_);
            nir_def *wx = nir_channel(&b_, wg, 0);
            nir_def *wy = nir_channel(&b_, wg, 1);
            nir_def *wz = nir_channel(&b_, wg, 2);
            nir_def *nx = nir_channel(&b_, nwg, 0);
            nir_def *ny = nir_channel(&b_, nwg, 1);
            nir_def *lin = nir_iadd(&b_, wx, nir_imul(&b_, nx, nir_iadd(&b_, wy, nir_imul(&b_, ny, wz))));
            nir_def *max_obj = nir_umax(&b_, mesh_load_ubo_u32(offsetof(NmAirMeshStageMetaUbo, max_obj_tgs)),
                                        nir_imm_int(&b_, 1));
            nir_def *lin_safe = nir_umin(&b_, lin, nir_iadd_imm(&b_, max_obj, -1));
            mesh_obj_idx_ = lin_safe;
            mesh_payload_base_va_ = nir_iadd(&b_, mesh_payload_va_,
                                             nir_imul(&b_, nir_u2u64(&b_, lin_safe), nir_u2u64(&b_, mesh_payload_stride_)));
            nir_if *nif = nir_push_if(&b_, is_lane0);
            mesh_store_shared_u32(0u, nir_imm_int(&b_, 0));
            mesh_store_shared_u32(4u, nir_imm_int(&b_, 0));
            mesh_store_shared_u32(8u, nir_imm_int(&b_, 0));
            nir_pop_if(&b_, nif);
            mesh_workgroup_barrier(false);
        } else {
            // Mesh stage
            nir_def *work_idx = nullptr;
            if (opts_.mesh_has_object) {
                work_idx = nir_channel(&b_, nir_load_workgroup_id(&b_), 0);
                nir_def *wi_off = nir_iadd_imm(&b_, nir_imul_imm(&b_, nir_u2u64(&b_, work_idx), 32u), 16u);
                nir_def *wi_addr = nir_iadd(&b_, mesh_obj_to_mesh_va_, wi_off);
                nir_def *w0 = mesh_load_global_uvec4(wi_addr);
                nir_def *w1 = mesh_load_global_uvec4(nir_iadd_imm(&b_, wi_addr, 16u));
                mesh_obj_idx_ = nir_channel(&b_, w0, 0);
                mesh_eff_wg_id_ = nir_vec3(&b_, nir_channel(&b_, w0, 1), nir_channel(&b_, w0, 2), nir_channel(&b_, w0, 3));
                mesh_eff_num_wg_ = nir_vec3(&b_, nir_channel(&b_, w1, 0), nir_channel(&b_, w1, 1), nir_channel(&b_, w1, 2));
                mesh_payload_base_va_ = nir_iadd(&b_, mesh_payload_va_,
                                                 nir_imul(&b_, nir_u2u64(&b_, mesh_obj_idx_),
                                                          nir_u2u64(&b_, mesh_payload_stride_)));
            } else {
                nir_def *wg = nir_load_workgroup_id(&b_);
                nir_def *nwg = nir_load_num_workgroups(&b_);
                nir_def *wx = nir_channel(&b_, wg, 0);
                nir_def *wy = nir_channel(&b_, wg, 1);
                nir_def *wz = nir_channel(&b_, wg, 2);
                nir_def *nx = nir_channel(&b_, nwg, 0);
                nir_def *ny = nir_channel(&b_, nwg, 1);
                work_idx = nir_iadd(&b_, wx, nir_imul(&b_, nx, nir_iadd(&b_, wy, nir_imul(&b_, ny, wz))));
                mesh_eff_wg_id_ = wg;
                mesh_eff_num_wg_ = nwg;
                mesh_payload_base_va_ = mesh_payload_va_;
            }
            nir_def *max_m_safe = nir_umax(&b_, mesh_max_mesh_tgs_, nir_imm_int(&b_, 1));
            nir_def *work_idx_safe = nir_umin(&b_, work_idx, nir_iadd_imm(&b_, max_m_safe, -1));
            mesh_scratch_base_va_ = nir_iadd(&b_, mesh_scratch_va_,
                                             nir_imul(&b_, nir_u2u64(&b_, work_idx_safe),
                                                      nir_u2u64(&b_, mesh_scratch_stride_)));
            // Initialize per-TG prim_count = 0 (and primitive metadata = 0 when used).
            nir_if *nif = nir_push_if(&b_, is_lane0);
            mesh_store_global_u32(mesh_scratch_base_va_, nir_imm_int(&b_, 0));
            nir_pop_if(&b_, nif);

            if ((mesh_meta_.has_primitive_culled || mesh_meta_.has_render_target_array_index ||
                 mesh_meta_.has_viewport_array_index) && mesh_meta_.max_primitives > 0u) {
                nir_def *wgs = nir_load_workgroup_size(&b_);
                nir_def *tg_size = nir_imul(&b_, nir_channel(&b_, wgs, 0),
                                            nir_imul(&b_, nir_channel(&b_, wgs, 1), nir_channel(&b_, wgs, 2)));
                nir_variable *p_var = create_temp_var(glsl_uint_type(), "mesh_init_p");
                nir_store_var(&b_, p_var, local_idx, 1u);
                nir_loop *zloop = nir_push_loop(&b_);
                nir_def *p = nir_load_var(&b_, p_var);
                nir_if *done = nir_push_if(&b_, nir_uge_imm(&b_, p, mesh_meta_.max_primitives));
                nir_jump(&b_, nir_jump_break);
                nir_pop_if(&b_, done);
                nir_def *p_off = nir_iadd_imm(&b_, nir_imul_imm(&b_, p, mesh_meta_.scratch_p_stride),
                                              mesh_meta_.scratch_p_off);
                mesh_store_global_uvec4(nir_iadd(&b_, mesh_scratch_base_va_, nir_u2u64(&b_, p_off)),
                                        nir_imm_ivec4(&b_, 0, 0, 0, 0));
                nir_store_var(&b_, p_var, nir_iadd(&b_, p, tg_size), 1u);
                nir_pop_loop(&b_, zloop);
            }
            mesh_workgroup_barrier(true);
        }
    }

    bool lower_mesh_intrinsic(const std::string &name,
                              const AirInst &inst,
                              const std::vector<AirVal> &args,
                              AirVal &out) {
        (void)inst;
        (void)out;
        if (!mesh_stage_active_) {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "mesh intrinsic outside object/mesh stage: " + name);
        }
        if (name == "air.set_threadgroups_per_grid_mesh_properties") {
            if (args.size() < 2u || !args[1].ssa) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " missing grid argument");
            }
            nir_def *g = as_u32(args[1].ssa);
            nir_def *gx = nir_channel(&b_, g, 0);
            nir_def *gy = (g->num_components > 1u) ? nir_channel(&b_, g, 1) : nir_imm_int(&b_, 1);
            nir_def *gz = (g->num_components > 2u) ? nir_channel(&b_, g, 2) : nir_imm_int(&b_, 1);
            mesh_store_shared_u32(0u, gx);
            mesh_store_shared_u32(4u, gy);
            mesh_store_shared_u32(8u, gz);
            return true;
        }
        if (name == "air.set_primitive_count_mesh") {
            if (args.size() < 2u || !args[1].ssa) return true;
            mesh_store_global_u32(mesh_scratch_base_va_, as_u32(args[1].ssa));
            return true;
        }
        if (name == "air.set_index_mesh") {
            if (args.size() < 3u || !args[1].ssa || !args[2].ssa) return true;
            const uint32_t vpp = (mesh_meta_.topology == 1u) ? 1u : (mesh_meta_.topology == 2u ? 2u : 3u);
            const uint32_t max_idx = mesh_meta_.max_primitives * vpp;
            nir_def *idx = as_u32(args[1].ssa);
            nir_def *val = (args[2].ssa->bit_size < 32u) ? nir_u2u32(&b_, args[2].ssa) : as_u32(args[2].ssa);
            nir_if *ok = nir_push_if(&b_, nir_ult_imm(&b_, idx, max_idx));
            nir_def *bo = nir_iadd_imm(&b_, nir_ishl_imm(&b_, idx, 2), mesh_meta_.scratch_i_off);
            mesh_store_global_u32(nir_iadd(&b_, mesh_scratch_base_va_, nir_u2u64(&b_, bo)), val);
            nir_pop_if(&b_, ok);
            return true;
        }
        if (name == "air.set_position_mesh") {
            if (args.size() < 3u || !args[1].ssa || !args[2].ssa) return true;
            nir_def *v = as_u32(args[1].ssa);
            nir_if *ok = nir_push_if(&b_, nir_ult_imm(&b_, v, mesh_meta_.max_vertices));
            nir_def *bo = nir_iadd_imm(&b_, nir_imul_imm(&b_, v, mesh_meta_.scratch_v_stride),
                                       mesh_meta_.scratch_v_off);
            mesh_store_global_uvec4(nir_iadd(&b_, mesh_scratch_base_va_, nir_u2u64(&b_, bo)),
                                    mesh_pack_uvec4(args[2].ssa));
            nir_pop_if(&b_, ok);
            return true;
        }
        if (name == "air.set_point_size_mesh") {
            if (args.size() < 3u || !args[1].ssa || !args[2].ssa) return true;
            nir_def *v = as_u32(args[1].ssa);
            nir_if *ok = nir_push_if(&b_, nir_ult_imm(&b_, v, mesh_meta_.max_vertices));
            nir_def *bo = nir_iadd_imm(&b_, nir_imul_imm(&b_, v, mesh_meta_.scratch_v_stride),
                                       mesh_meta_.scratch_v_off + 16u);
            mesh_store_global_u32(nir_iadd(&b_, mesh_scratch_base_va_, nir_u2u64(&b_, bo)), as_u32(args[2].ssa));
            nir_pop_if(&b_, ok);
            return true;
        }
        if (starts_with(name, "air.set_vertex_data_mesh.")) {
            if (args.size() < 4u || !args[1].ssa || !args[2].ssa || !args[3].ssa) return true;
            uint64_t attr_idx_c = 0u;
            if (!eval_const_u64(args[1].ssa, attr_idx_c)) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " non-constant attribute index");
            }
            const int32_t slot = mesh_find_attr_slot(static_cast<uint32_t>(attr_idx_c), false);
            if (slot < 0) return true;
            nir_def *v = as_u32(args[2].ssa);
            nir_if *ok = nir_push_if(&b_, nir_ult_imm(&b_, v, mesh_meta_.max_vertices));
            nir_def *bo = nir_iadd_imm(&b_, nir_imul_imm(&b_, v, mesh_meta_.scratch_v_stride),
                                       mesh_meta_.scratch_v_off + 32u + static_cast<uint32_t>(slot) * 16u);
            mesh_store_global_uvec4(nir_iadd(&b_, mesh_scratch_base_va_, nir_u2u64(&b_, bo)),
                                    mesh_pack_uvec4(args[3].ssa));
            nir_pop_if(&b_, ok);
            return true;
        }
        if (starts_with(name, "air.set_primitive_data_mesh.")) {
            if (args.size() < 4u || !args[1].ssa || !args[2].ssa || !args[3].ssa) return true;
            uint64_t attr_idx_c = 0u;
            if (!eval_const_u64(args[1].ssa, attr_idx_c)) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " non-constant primitive attribute index");
            }
            const int32_t slot = mesh_find_attr_slot(static_cast<uint32_t>(attr_idx_c), true);
            if (slot < 0) return true;
            nir_def *p = as_u32(args[2].ssa);
            nir_if *ok = nir_push_if(&b_, nir_ult_imm(&b_, p, mesh_meta_.max_primitives));
            nir_def *bo = nir_iadd_imm(&b_, nir_imul_imm(&b_, p, mesh_meta_.scratch_p_stride),
                                       mesh_meta_.scratch_p_off + 16u + static_cast<uint32_t>(slot) * 16u);
            mesh_store_global_uvec4(nir_iadd(&b_, mesh_scratch_base_va_, nir_u2u64(&b_, bo)),
                                    mesh_pack_uvec4(args[3].ssa));
            nir_pop_if(&b_, ok);
            return true;
        }
        if (name == "air.set_primitive_culled_mesh") {
            if (args.size() < 3u || !args[1].ssa || !args[2].ssa) return true;
            nir_def *p = as_u32(args[1].ssa);
            nir_def *c = (args[2].ssa->bit_size == 1u)
                             ? nir_b2i32(&b_, args[2].ssa)
                             : nir_b2i32(&b_, nir_ine_imm(&b_, args[2].ssa, 0));
            nir_if *ok = nir_push_if(&b_, nir_ult_imm(&b_, p, mesh_meta_.max_primitives));
            nir_def *bo = nir_iadd_imm(&b_, nir_imul_imm(&b_, p, mesh_meta_.scratch_p_stride),
                                       mesh_meta_.scratch_p_off + 0u);
            mesh_store_global_u32(nir_iadd(&b_, mesh_scratch_base_va_, nir_u2u64(&b_, bo)), c);
            nir_pop_if(&b_, ok);
            return true;
        }
        if (starts_with(name, "air.set_render_target_array_index_mesh.")) {
            if (args.size() < 3u || !args[1].ssa || !args[2].ssa) return true;
            nir_def *p = as_u32(args[1].ssa);
            nir_def *rta = (args[2].ssa->bit_size < 32u) ? nir_u2u32(&b_, args[2].ssa) : as_u32(args[2].ssa);
            nir_if *ok = nir_push_if(&b_, nir_ult_imm(&b_, p, mesh_meta_.max_primitives));
            nir_def *bo = nir_iadd_imm(&b_, nir_imul_imm(&b_, p, mesh_meta_.scratch_p_stride),
                                       mesh_meta_.scratch_p_off + 4u);
            mesh_store_global_u32(nir_iadd(&b_, mesh_scratch_base_va_, nir_u2u64(&b_, bo)), rta);
            nir_pop_if(&b_, ok);
            return true;
        }
        if (starts_with(name, "air.set_viewport_array_index_mesh.")) {
            if (args.size() < 3u || !args[1].ssa || !args[2].ssa) return true;
            nir_def *p = as_u32(args[1].ssa);
            nir_def *vpa = (args[2].ssa->bit_size < 32u) ? nir_u2u32(&b_, args[2].ssa) : as_u32(args[2].ssa);
            nir_if *ok = nir_push_if(&b_, nir_ult_imm(&b_, p, mesh_meta_.max_primitives));
            nir_def *bo = nir_iadd_imm(&b_, nir_imul_imm(&b_, p, mesh_meta_.scratch_p_stride),
                                       mesh_meta_.scratch_p_off + 8u);
            mesh_store_global_u32(nir_iadd(&b_, mesh_scratch_base_va_, nir_u2u64(&b_, bo)), vpa);
            nir_pop_if(&b_, ok);
            return true;
        }
        if (starts_with(name, "air.set_clip_distance_mesh.")) {
            return true;
        }
        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported mesh intrinsic: " + name);
    }

    void emit_mesh_stage_epilogue() {
        if (!mesh_stage_active_) return;
        nir_def *local_idx = nir_load_local_invocation_index(&b_);
        nir_def *is_lane0 = nir_ieq_imm(&b_, local_idx, 0);

        if (entry_.stage == AirStage::Object) {
            mesh_workgroup_barrier(true);
            nir_if *l0 = nir_push_if(&b_, is_lane0);
            nir_def *gx = mesh_load_shared_u32(0u);
            nir_def *gy = mesh_load_shared_u32(4u);
            nir_def *gz = mesh_load_shared_u32(8u);
            nir_def *gxy = nir_imul(&b_, gx, gy);
            nir_def *total = nir_imul(&b_, gxy, gz);
            nir_if *has_work = nir_push_if(&b_, nir_ugt_imm(&b_, total, 0));
            nir_def *base = mesh_global_atomic_iadd(mesh_obj_to_mesh_va_, total);
            nir_variable *ivar = create_temp_var(glsl_uint_type(), "obj_emit_i");
            nir_store_var(&b_, ivar, nir_imm_int(&b_, 0), 1u);
            nir_loop *eloop = nir_push_loop(&b_);
            nir_def *i = nir_load_var(&b_, ivar);
            nir_if *done = nir_push_if(&b_, nir_uge(&b_, i, total));
            nir_jump(&b_, nir_jump_break);
            nir_pop_if(&b_, done);
            nir_def *slot = nir_iadd(&b_, base, i);
            nir_if *inb = nir_push_if(&b_, nir_ult(&b_, slot, mesh_max_mesh_tgs_));
            nir_def *mz = nir_udiv(&b_, i, gxy);
            nir_def *rem = nir_umod(&b_, i, gxy);
            nir_def *my = nir_udiv(&b_, rem, gx);
            nir_def *mx = nir_umod(&b_, rem, gx);
            nir_def *wi_off = nir_iadd_imm(&b_, nir_imul_imm(&b_, nir_u2u64(&b_, slot), 32u), 16u);
            nir_def *wi_addr = nir_iadd(&b_, mesh_obj_to_mesh_va_, wi_off);
            mesh_store_global_uvec4(wi_addr, nir_vec4(&b_, mesh_obj_idx_, mx, my, mz));
            mesh_store_global_uvec4(nir_iadd_imm(&b_, wi_addr, 16u), nir_vec4(&b_, gx, gy, gz, nir_imm_int(&b_, 0)));
            nir_pop_if(&b_, inb);
            nir_store_var(&b_, ivar, nir_iadd_imm(&b_, i, 1), 1u);
            nir_pop_loop(&b_, eloop);
            (void)mesh_global_atomic_umin(mesh_obj_to_mesh_va_, mesh_max_mesh_tgs_);
            nir_pop_if(&b_, has_work);
            nir_pop_if(&b_, l0);
            return;
        }

        // Mesh stage epilogue: expand per-meshlet (verts, prims, indices) into flat OutVerts.
        const uint32_t vpp = (mesh_meta_.topology == 1u) ? 1u : (mesh_meta_.topology == 2u ? 2u : 3u);
        mesh_workgroup_barrier(true);
        nir_if *l0 = nir_push_if(&b_, is_lane0);
        nir_def *raw_pc = mesh_load_global_u32(mesh_scratch_base_va_);
        nir_def *pc = nir_umin(&b_, raw_pc, nir_imm_int(&b_, static_cast<int>(mesh_meta_.max_primitives)));
        nir_def *emitted = nir_imul_imm(&b_, pc, vpp);
        nir_variable *bv_var = create_temp_var(glsl_uint_type(), "mesh_base_v");
        nir_store_var(&b_, bv_var, nir_imm_int(&b_, 0), 1u);
        nir_if *has_emit = nir_push_if(&b_, nir_ugt_imm(&b_, emitted, 0));
        nir_def *bv = mesh_global_atomic_iadd(mesh_out_verts_va_, emitted);
        nir_store_var(&b_, bv_var, bv, 1u);
        (void)mesh_global_atomic_umin(mesh_out_verts_va_, mesh_max_out_vertices_);
        nir_pop_if(&b_, has_emit);
        mesh_store_shared_u32(0u, pc);
        mesh_store_shared_u32(4u, nir_load_var(&b_, bv_var));
        nir_pop_if(&b_, l0);

        mesh_workgroup_barrier(false);
        nir_def *tg_pc = mesh_load_shared_u32(0u);
        nir_def *tg_base_v = mesh_load_shared_u32(4u);

        nir_def *wgs = nir_load_workgroup_size(&b_);
        nir_def *tg_size = nir_imul(&b_, nir_channel(&b_, wgs, 0),
                                    nir_imul(&b_, nir_channel(&b_, wgs, 1), nir_channel(&b_, wgs, 2)));
        nir_variable *p_var = create_temp_var(glsl_uint_type(), "mesh_emit_p");
        nir_store_var(&b_, p_var, local_idx, 1u);
        nir_loop *ploop = nir_push_loop(&b_);
        nir_def *p = nir_load_var(&b_, p_var);
        nir_if *pdone = nir_push_if(&b_, nir_uge(&b_, p, tg_pc));
        nir_jump(&b_, nir_jump_break);
        nir_pop_if(&b_, pdone);

        nir_def *p_bo = nir_iadd_imm(&b_, nir_imul_imm(&b_, p, mesh_meta_.scratch_p_stride),
                                     mesh_meta_.scratch_p_off);
        nir_def *p_addr = nir_iadd(&b_, mesh_scratch_base_va_, nir_u2u64(&b_, p_bo));
        nir_def *p_meta = (mesh_meta_.has_primitive_culled || mesh_meta_.has_render_target_array_index ||
                           mesh_meta_.has_viewport_array_index)
                              ? mesh_load_global_uvec4(p_addr)
                              : nir_imm_ivec4(&b_, 0, 0, 0, 0);
        nir_def *is_culled = mesh_meta_.has_primitive_culled
                                 ? nir_ine_imm(&b_, nir_channel(&b_, p_meta, 0), 0)
                                 : nir_imm_false(&b_);
        nir_def *rta_val = nir_channel(&b_, p_meta, 1);
        nir_def *vpa_val = nir_channel(&b_, p_meta, 2);

        for (uint32_t k = 0u; k < vpp; ++k) {
            nir_def *idx_slot = nir_iadd_imm(&b_, nir_imul_imm(&b_, p, vpp), k);
            nir_def *out_v = nir_iadd(&b_, tg_base_v, idx_slot);
            nir_if *vinb = nir_push_if(&b_, nir_ult(&b_, out_v, mesh_max_out_vertices_));
            nir_def *i_bo = nir_iadd_imm(&b_, nir_ishl_imm(&b_, idx_slot, 2), mesh_meta_.scratch_i_off);
            nir_def *vidx_raw = mesh_load_global_u32(nir_iadd(&b_, mesh_scratch_base_va_, nir_u2u64(&b_, i_bo)));
            const uint32_t max_v_clamp = mesh_meta_.max_vertices > 0u ? (mesh_meta_.max_vertices - 1u) : 0u;
            nir_def *vidx = nir_umin(&b_, vidx_raw, nir_imm_int(&b_, static_cast<int>(max_v_clamp)));
            nir_def *v_bo = nir_iadd_imm(&b_, nir_imul_imm(&b_, vidx, mesh_meta_.scratch_v_stride),
                                         mesh_meta_.scratch_v_off);
            nir_def *v_addr = nir_iadd(&b_, mesh_scratch_base_va_, nir_u2u64(&b_, v_bo));
            nir_def *dst_off = nir_iadd_imm(&b_,
                                            nir_imul(&b_, nir_u2u64(&b_, out_v), nir_u2u64(&b_, mesh_out_vertex_stride_)),
                                            16u);
            nir_def *dst_addr = nir_iadd(&b_, mesh_out_verts_va_, dst_off);

            nir_def *pos = mesh_load_global_uvec4(v_addr);
            if (mesh_meta_.has_primitive_culled) {
                nir_def *nan4 = nir_imm_ivec4(&b_, 0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000);
                pos = nir_bcsel(&b_, is_culled, nan4, pos);
            }
            mesh_store_global_uvec4(dst_addr, pos);

            nir_def *psiz = mesh_meta_.has_point_size
                                ? mesh_load_global_u32(nir_iadd_imm(&b_, v_addr, 16u))
                                : nir_imm_int(&b_, 0x3f800000); // 1.0f
            mesh_store_global_uvec4(nir_iadd_imm(&b_, dst_addr, 16u),
                                    nir_vec4(&b_, psiz, rta_val, vpa_val, nir_imm_int(&b_, 0)));

            for (uint32_t a = 0u; a < mesh_meta_.vertex_attr_count; ++a) {
                nir_def *av = mesh_load_global_uvec4(nir_iadd_imm(&b_, v_addr, 32u + a * 16u));
                mesh_store_global_uvec4(nir_iadd_imm(&b_, dst_addr, 32u + a * 16u), av);
            }
            for (uint32_t b = 0u; b < mesh_meta_.primitive_attr_count; ++b) {
                nir_def *pv = mesh_load_global_uvec4(nir_iadd_imm(&b_, p_addr, 16u + b * 16u));
                mesh_store_global_uvec4(
                    nir_iadd_imm(&b_, dst_addr, 32u + (mesh_meta_.vertex_attr_count + b) * 16u), pv);
            }
            nir_pop_if(&b_, vinb);
        }

        nir_store_var(&b_, p_var, nir_iadd(&b_, p, tg_size), 1u);
        nir_pop_loop(&b_, ploop);
    }
