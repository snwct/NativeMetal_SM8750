// SPDX-License-Identifier: BSD-2-Clause-Patent
// Metal 3 Ray Tracing (Software Threaded BVH2 Traversal via GlobalAddr).
// Included inside AirToNirLowerer (mirrors air_barycentric.inc / air_icb.inc / air_mesh.inc).

    // Shared binary layout with objc/NativeAdrenoMetalV2/NMV2RayTracing.mm:
    //   NmRtAccelHeader (80 B):
    //     +0:  magic (u32 = 0x4E4D5254)
    //     +4:  kind  (u32: 1=BLAS, 2=TLAS)
    //     +8:  node_count (u32)
    //     +12: prim_count (u32)
    //     +16: nodes_offset (u32)
    //     +20: prims_offset (u32)
    //     +24: refit_offset (u32)
    //     +28: flags (u32)
    //     +32: compacted_bytes (u64)
    //     +40: root_node_idx (u32)
    //     +44: pad0 (u32)
    //     +48: root_bmin (f32x4)
    //     +64: root_bmax (f32x4)
    //   NmRtBvhNode (32 B):
    //     +0:  vec4(bmin.xyz, as_float(hit_or_prim))  // bit31==1 => leaf prim_slot = & 0x7FFFFFFF
    //     +16: vec4(bmax.xyz, as_float(miss_next))    // 0xFFFFFFFF => END
    //   NmRtTriangle (48 B):
    //     +0:  vec4(v0.xyz, as_float(prim_id))
    //     +16: vec4(e1.xyz, as_float(geom_id))
    //     +32: vec4(e2.xyz, as_float(flags))          // bit0 => geometry opaque
    //   NmRtInstance (160 B):
    //     +0:  uvec4(blas_va_lo, blas_va_hi, instance_id, user_id)
    //     +16: uvec4(mask, options, ift_offset, pad0)
    //     +32: o2w_c0..c3 (4 x vec4, xyz)
    //     +96: w2o_c0..c3 (4 x vec4, xyz)
    static constexpr uint32_t kNmRtMagic = 0x4E4D5254u;
    static constexpr uint32_t kNmRtNodeBytes = 32u;
    static constexpr uint32_t kNmRtTriBytes = 48u;
    static constexpr uint32_t kNmRtInstBytes = 160u;
    static constexpr uint32_t kNmRtEndNode = 0xFFFFFFFFu;

    struct RtQueryState {
        bool has_instancing = false;
        bool has_tri_data = false;
        bool has_world_data = false;

        // Ray parameters & immutable traversal flags
        nir_variable *w_orig = nullptr;       // vec3
        nir_variable *w_dir = nullptr;        // vec3
        nir_variable *w_inv_dir = nullptr;    // vec3
        nir_variable *tmin = nullptr;         // f32
        nir_variable *tmax = nullptr;         // f32
        // 64-bit GPU VAs are stored as explicit 32-bit (lo, hi) pairs so NIR never
        // forms 64-bit loop PHIs (Mesa ir3 emit_phi only handles 32-bit scalar PHIs).
        nir_variable *tlas_nodes_lo = nullptr;// u32
        nir_variable *tlas_nodes_hi = nullptr;// u32
        nir_variable *tlas_prims_lo = nullptr;// u32
        nir_variable *tlas_prims_hi = nullptr;// u32
        nir_variable *tlas_node_cnt = nullptr;// u32
        nir_variable *ray_mask = nullptr;     // u32
        nir_variable *winding = nullptr;      // u32 (0=CW, 1=CCW)
        nir_variable *tri_cull = nullptr;     // u32 (0=none, 1=front, 2=back)
        nir_variable *geom_cull = nullptr;    // u32 (bit0=tri)
        nir_variable *opac_cull = nullptr;    // u32 (0=none, 1=opaque, 2=non_opaque)
        nir_variable *force_opac = nullptr;   // u32 (0=none, 1=opaque, 2=non_opaque)
        nir_variable *accept_any = nullptr;   // bool

        // Threaded stackless traversal cursors (2 scalars — zero stack arrays!)
        nir_variable *active = nullptr;           // bool
        nir_variable *tlas_cur = nullptr;         // u32 (kNmRtEndNode = done)
        nir_variable *blas_cur = nullptr;         // u32 (kNmRtEndNode = not in BLAS)
        nir_variable *cur_blas_nodes_lo = nullptr;// u32
        nir_variable *cur_blas_nodes_hi = nullptr;// u32
        nir_variable *cur_blas_prims_lo = nullptr;// u32
        nir_variable *cur_blas_prims_hi = nullptr;// u32
        nir_variable *cur_blas_node_cnt = nullptr;// u32
        nir_variable *o_orig = nullptr;           // vec3 (active ray in BLAS space)
        nir_variable *o_dir = nullptr;            // vec3
        nir_variable *o_inv_dir = nullptr;        // vec3
        nir_variable *cur_inst_slot = nullptr;    // u32
        nir_variable *cur_inst_id = nullptr;      // u32
        nir_variable *cur_user_id = nullptr;      // u32
        nir_variable *cur_inst_opts = nullptr;    // u32

        // Candidate intersection state
        nir_variable *cand_type = nullptr;     // u32 (0=none, 1=tri)
        nir_variable *cand_dist = nullptr;     // f32
        nir_variable *cand_prim_id = nullptr;  // u32
        nir_variable *cand_geom_id = nullptr;  // u32
        nir_variable *cand_bary = nullptr;     // vec2
        nir_variable *cand_front = nullptr;    // bool
        nir_variable *cand_inst_id = nullptr;  // u32
        nir_variable *cand_user_id = nullptr;  // u32
        nir_variable *cand_inst_slot = nullptr;// u32

        // Committed intersection state
        nir_variable *comm_type = nullptr;     // u32 (0=none, 1=tri)
        nir_variable *comm_dist = nullptr;     // f32
        nir_variable *comm_prim_id = nullptr;  // u32
        nir_variable *comm_geom_id = nullptr;  // u32
        nir_variable *comm_bary = nullptr;     // vec2
        nir_variable *comm_front = nullptr;    // bool
        nir_variable *comm_inst_id = nullptr;  // u32
        nir_variable *comm_user_id = nullptr;  // u32
        nir_variable *comm_inst_slot = nullptr;// u32
    };

    std::vector<RtQueryState> rt_queries_;

    static bool is_raytracing_intrinsic(const std::string &name) {
        return starts_with(name, "air.intersect.") ||
               starts_with(name, "air.intersect_direct_access") ||
               name == "air.intersect" ||
               contains(name, "_intersection_query") ||
               contains(name, "_intersection_result") ||
               contains(name, "_acceleration_structure") ||
               contains(name, "_intersection_function_table");
    }

    nir_def *rt_as_bool(nir_def *v) {
        if (!v) return nir_imm_false(&b_);
        if (v->bit_size == 1) return v;
        return nir_i2b(&b_, v);
    }

    nir_def *rt_as_f32(nir_def *v) {
        if (!v) return nir_imm_float(&b_, 0.0f);
        if (v->bit_size == 32) return v;
        if (v->bit_size == 16) return nir_f2f32(&b_, v);
        return v;
    }

    nir_def *materialize_rt_va(const PointerRef &p, int depth = 0) {
        if (depth > 16) return nir_imm_int64(&b_, 0);
        if (p.kind == PtrKind::Invalid || p.kind == PtrKind::PredicatedOff) {
            return nir_imm_int64(&b_, 0);
        }
        if (p.kind == PtrKind::Selected && p.sel_cond && p.sel_true && p.sel_false) {
            nir_def *tva = materialize_rt_va(*p.sel_true, depth + 1);
            nir_def *fva = materialize_rt_va(*p.sel_false, depth + 1);
            return nir_bcsel(&b_, rt_as_bool(p.sel_cond), tva, fva);
        }
        nir_def *va = materialize_buffer_va(p);
        return va ? va : nir_imm_int64(&b_, 0);
    }

    void rt_store_va_plus_u32(nir_variable *lo_var,
                              nir_variable *hi_var,
                              nir_def *base_lo,
                              nir_def *base_hi,
                              nir_def *off32) {
        nir_def *sum_lo = nir_iadd(&b_, base_lo, off32);
        nir_def *carry = nir_b2i32(&b_, nir_ult(&b_, sum_lo, base_lo));
        nir_def *sum_hi = nir_iadd(&b_, base_hi, carry);
        nir_store_var(&b_, lo_var, sum_lo, 0x1);
        nir_store_var(&b_, hi_var, sum_hi, 0x1);
    }

    nir_def *rt_load_va(nir_variable *lo_var, nir_variable *hi_var) {
        return nir_pack_64_2x32_split(&b_, nir_load_var(&b_, lo_var), nir_load_var(&b_, hi_var));
    }

    nir_def *rt_va_nonzero(nir_variable *lo_var, nir_variable *hi_var) {
        return nir_ine_imm(&b_, nir_ior(&b_, nir_load_var(&b_, lo_var), nir_load_var(&b_, hi_var)), 0);
    }

    nir_def *rt_load_global_uvec4(nir_def *addr) {
        struct _nir_load_global_indices gidx{};
        gidx.access = ACCESS_NON_WRITEABLE;
        gidx.align_mul = 16u;
        gidx.align_offset = 0u;
        return _nir_build_load_global(&b_, 4, 32, addr, gidx);
    }

    nir_def *rt_load_global_u32(nir_def *addr) {
        struct _nir_load_global_indices gidx{};
        gidx.access = ACCESS_NON_WRITEABLE;
        gidx.align_mul = 4u;
        gidx.align_offset = 0u;
        return _nir_build_load_global(&b_, 1, 32, addr, gidx);
    }

    nir_def *rt_vec3(nir_def *v) {
        if (!v) return nir_imm_vec3(&b_, 0.0f, 0.0f, 0.0f);
        if (v->num_components == 3 && v->bit_size == 32) return v;
        nir_def *c[3];
        for (unsigned i = 0; i < 3; ++i) {
            c[i] = (i < v->num_components) ? rt_as_f32(nir_channel(&b_, v, i)) : nir_imm_float(&b_, 0.0f);
        }
        return nir_vec(&b_, c, 3);
    }

    nir_def *rt_dot3(nir_def *a, nir_def *b) {
        nir_def *ax = nir_channel(&b_, a, 0);
        nir_def *ay = nir_channel(&b_, a, 1);
        nir_def *az = nir_channel(&b_, a, 2);
        nir_def *bx = nir_channel(&b_, b, 0);
        nir_def *by = nir_channel(&b_, b, 1);
        nir_def *bz = nir_channel(&b_, b, 2);
        return nir_fadd(&b_, nir_fmul(&b_, az, bz),
                        nir_fadd(&b_, nir_fmul(&b_, ay, by), nir_fmul(&b_, ax, bx)));
    }

    nir_def *rt_cross3(nir_def *a, nir_def *b) {
        nir_def *ax = nir_channel(&b_, a, 0);
        nir_def *ay = nir_channel(&b_, a, 1);
        nir_def *az = nir_channel(&b_, a, 2);
        nir_def *bx = nir_channel(&b_, b, 0);
        nir_def *by = nir_channel(&b_, b, 1);
        nir_def *bz = nir_channel(&b_, b, 2);
        nir_def *rx = nir_fsub(&b_, nir_fmul(&b_, ay, bz), nir_fmul(&b_, az, by));
        nir_def *ry = nir_fsub(&b_, nir_fmul(&b_, az, bx), nir_fmul(&b_, ax, bz));
        nir_def *rz = nir_fsub(&b_, nir_fmul(&b_, ax, by), nir_fmul(&b_, ay, bx));
        return nir_vec3(&b_, rx, ry, rz);
    }

    nir_def *rt_safe_inv_dir(nir_def *d) {
        nir_def *c[3];
        for (unsigned i = 0; i < 3; ++i) {
            nir_def *di = nir_channel(&b_, d, i);
            nir_def *nz = nir_fneu(&b_, di, nir_imm_float(&b_, 0.0f));
            nir_def *safe = nir_bcsel(&b_, nz, di, nir_imm_float(&b_, 1.0f));
            c[i] = nir_frcp(&b_, safe);
        }
        return nir_vec(&b_, c, 3);
    }

    // Exact, NaN-free ray/AABB slab test handling zero-direction rays on zero-thickness AABBs.
    nir_def *rt_aabb_hit(nir_def *orig,
                         nir_def *dir,
                         nir_def *inv_dir,
                         nir_def *tmin,
                         nir_def *tmax,
                         nir_def *bmin,
                         nir_def *bmax) {
        nir_def *lo[3];
        nir_def *hi[3];
        nir_def *neg_big = nir_imm_float(&b_, -1.0e30f);
        nir_def *pos_big = nir_imm_float(&b_, 1.0e30f);
        nir_def *zero = nir_imm_float(&b_, 0.0f);
        for (unsigned i = 0; i < 3; ++i) {
            nir_def *oi = nir_channel(&b_, orig, i);
            nir_def *di = nir_channel(&b_, dir, i);
            nir_def *ii = nir_channel(&b_, inv_dir, i);
            nir_def *mn = nir_channel(&b_, bmin, i);
            nir_def *mx = nir_channel(&b_, bmax, i);
            nir_def *t0 = nir_fmul(&b_, nir_fsub(&b_, mn, oi), ii);
            nir_def *t1 = nir_fmul(&b_, nir_fsub(&b_, mx, oi), ii);
            nir_def *slo = nir_fmin(&b_, t0, t1);
            nir_def *shi = nir_fmax(&b_, t0, t1);
            nir_def *is_zero = nir_feq(&b_, di, zero);
            nir_def *inside = nir_iand(&b_, nir_fge(&b_, oi, mn), nir_fge(&b_, mx, oi));
            lo[i] = nir_bcsel(&b_, is_zero, nir_bcsel(&b_, inside, neg_big, pos_big), slo);
            hi[i] = nir_bcsel(&b_, is_zero, nir_bcsel(&b_, inside, pos_big, neg_big), shi);
        }
        nir_def *t_enter = nir_fmax(&b_, nir_fmax(&b_, tmin, lo[0]), nir_fmax(&b_, lo[1], lo[2]));
        nir_def *t_exit = nir_fmin(&b_, nir_fmin(&b_, tmax, hi[0]), nir_fmin(&b_, hi[1], hi[2]));
        return nir_fge(&b_, t_exit, t_enter);
    }

    void rt_load_inst_matrix(nir_def *tlas_prims_va,
                             nir_def *inst_slot,
                             uint32_t mat_byte_off,
                             nir_def *out_cols[4]) {
        nir_def *inst_off = nir_umul24(&b_, inst_slot, nir_imm_int(&b_, kNmRtInstBytes));
        nir_def *base = nir_iadd(&b_, tlas_prims_va, nir_u2u64(&b_, inst_off));
        for (uint32_t c = 0; c < 4u; ++c) {
            nir_def *v4 = rt_load_global_uvec4(nir_iadd_imm(&b_, base, mat_byte_off + c * 16u));
            out_cols[c] = nir_vec3(&b_, nir_channel(&b_, v4, 0),
                                   nir_channel(&b_, v4, 1), nir_channel(&b_, v4, 2));
        }
    }

    nir_def *rt_xform_dir(nir_def *cols[4], nir_def *v) {
        nir_def *vx = nir_channel(&b_, v, 0);
        nir_def *vy = nir_channel(&b_, v, 1);
        nir_def *vz = nir_channel(&b_, v, 2);
        return nir_fadd(&b_, nir_fmul(&b_, cols[2], vz),
                        nir_fadd(&b_, nir_fmul(&b_, cols[1], vy), nir_fmul(&b_, cols[0], vx)));
    }

    nir_def *rt_xform_point(nir_def *cols[4], nir_def *p) {
        return nir_fadd(&b_, rt_xform_dir(cols, p), cols[3]);
    }

    void rt_identity_matrix(nir_def *out_cols[4]) {
        out_cols[0] = nir_imm_vec3(&b_, 1.0f, 0.0f, 0.0f);
        out_cols[1] = nir_imm_vec3(&b_, 0.0f, 1.0f, 0.0f);
        out_cols[2] = nir_imm_vec3(&b_, 0.0f, 0.0f, 1.0f);
        out_cols[3] = nir_imm_vec3(&b_, 0.0f, 0.0f, 0.0f);
    }

    uint32_t rt_alloc_query(bool has_instancing, bool has_tri_data, bool has_world_data) {
        RtQueryState q{};
        q.has_instancing = has_instancing;
        q.has_tri_data = has_tri_data;
        q.has_world_data = has_world_data;

        const struct glsl_type *t_u32 = glsl_uint_type();
        const struct glsl_type *t_f32 = glsl_float_type();
        const struct glsl_type *t_bool = glsl_bool_type();
        const struct glsl_type *t_v2 = glsl_vector_type(GLSL_TYPE_FLOAT, 2);
        const struct glsl_type *t_v3 = glsl_vector_type(GLSL_TYPE_FLOAT, 3);

        q.w_orig = create_temp_var(t_v3, "rt_w_orig");
        q.w_dir = create_temp_var(t_v3, "rt_w_dir");
        q.w_inv_dir = create_temp_var(t_v3, "rt_w_inv");
        q.tmin = create_temp_var(t_f32, "rt_tmin");
        q.tmax = create_temp_var(t_f32, "rt_tmax");
        q.tlas_nodes_lo = create_temp_var(t_u32, "rt_tlas_nlo");
        q.tlas_nodes_hi = create_temp_var(t_u32, "rt_tlas_nhi");
        q.tlas_prims_lo = create_temp_var(t_u32, "rt_tlas_plo");
        q.tlas_prims_hi = create_temp_var(t_u32, "rt_tlas_phi");
        q.tlas_node_cnt = create_temp_var(t_u32, "rt_tlas_ncnt");
        q.ray_mask = create_temp_var(t_u32, "rt_mask");
        q.winding = create_temp_var(t_u32, "rt_wind");
        q.tri_cull = create_temp_var(t_u32, "rt_tcull");
        q.geom_cull = create_temp_var(t_u32, "rt_gcull");
        q.opac_cull = create_temp_var(t_u32, "rt_ocull");
        q.force_opac = create_temp_var(t_u32, "rt_fopac");
        q.accept_any = create_temp_var(t_bool, "rt_any");

        q.active = create_temp_var(t_bool, "rt_act");
        q.tlas_cur = create_temp_var(t_u32, "rt_tcur");
        q.blas_cur = create_temp_var(t_u32, "rt_bcur");
        q.cur_blas_nodes_lo = create_temp_var(t_u32, "rt_bnlo");
        q.cur_blas_nodes_hi = create_temp_var(t_u32, "rt_bnhi");
        q.cur_blas_prims_lo = create_temp_var(t_u32, "rt_bplo");
        q.cur_blas_prims_hi = create_temp_var(t_u32, "rt_bphi");
        q.cur_blas_node_cnt = create_temp_var(t_u32, "rt_bncnt");
        q.o_orig = create_temp_var(t_v3, "rt_o_orig");
        q.o_dir = create_temp_var(t_v3, "rt_o_dir");
        q.o_inv_dir = create_temp_var(t_v3, "rt_o_inv");
        q.cur_inst_slot = create_temp_var(t_u32, "rt_islot");
        q.cur_inst_id = create_temp_var(t_u32, "rt_iid");
        q.cur_user_id = create_temp_var(t_u32, "rt_uid");
        q.cur_inst_opts = create_temp_var(t_u32, "rt_iopts");

        q.cand_type = create_temp_var(t_u32, "rt_ctype");
        q.cand_dist = create_temp_var(t_f32, "rt_cdist");
        q.cand_prim_id = create_temp_var(t_u32, "rt_cprim");
        q.cand_geom_id = create_temp_var(t_u32, "rt_cgeom");
        q.cand_bary = create_temp_var(t_v2, "rt_cbary");
        q.cand_front = create_temp_var(t_bool, "rt_cfront");
        q.cand_inst_id = create_temp_var(t_u32, "rt_ciid");
        q.cand_user_id = create_temp_var(t_u32, "rt_cuid");
        q.cand_inst_slot = create_temp_var(t_u32, "rt_cislot");

        q.comm_type = create_temp_var(t_u32, "rt_mtype");
        q.comm_dist = create_temp_var(t_f32, "rt_mdist");
        q.comm_prim_id = create_temp_var(t_u32, "rt_mprim");
        q.comm_geom_id = create_temp_var(t_u32, "rt_mgeom");
        q.comm_bary = create_temp_var(t_v2, "rt_mbary");
        q.comm_front = create_temp_var(t_bool, "rt_mfront");
        q.comm_inst_id = create_temp_var(t_u32, "rt_miid");
        q.comm_user_id = create_temp_var(t_u32, "rt_muid");
        q.comm_inst_slot = create_temp_var(t_u32, "rt_mislot");

        // Safe zero defaults in case a query is inspected before reset
        nir_store_var(&b_, q.active, nir_imm_false(&b_), 0x1);
        nir_store_var(&b_, q.tlas_cur, nir_imm_int(&b_, static_cast<int>(kNmRtEndNode)), 0x1);
        nir_store_var(&b_, q.blas_cur, nir_imm_int(&b_, static_cast<int>(kNmRtEndNode)), 0x1);
        nir_store_var(&b_, q.cand_type, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.comm_type, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.cand_dist, nir_imm_float(&b_, 0.0f), 0x1);
        nir_store_var(&b_, q.comm_dist, nir_imm_float(&b_, 0.0f), 0x1);
        nir_store_var(&b_, q.cand_prim_id, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.comm_prim_id, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.cand_geom_id, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.comm_geom_id, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.cand_bary, nir_imm_vec2(&b_, 0.0f, 0.0f), 0x3);
        nir_store_var(&b_, q.comm_bary, nir_imm_vec2(&b_, 0.0f, 0.0f), 0x3);
        nir_store_var(&b_, q.cand_front, nir_imm_false(&b_), 0x1);
        nir_store_var(&b_, q.comm_front, nir_imm_false(&b_), 0x1);
        nir_store_var(&b_, q.cand_inst_id, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.comm_inst_id, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.cand_user_id, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.comm_user_id, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.cand_inst_slot, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.comm_inst_slot, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.tlas_nodes_lo, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.tlas_nodes_hi, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.tlas_prims_lo, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.tlas_prims_hi, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.tlas_node_cnt, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.cur_blas_nodes_lo, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.cur_blas_nodes_hi, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.cur_blas_prims_lo, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.cur_blas_prims_hi, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.cur_blas_node_cnt, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.cur_inst_slot, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.cur_inst_id, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.cur_user_id, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.cur_inst_opts, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.w_orig, nir_imm_vec3(&b_, 0.0f, 0.0f, 0.0f), 0x7);
        nir_store_var(&b_, q.w_dir, nir_imm_vec3(&b_, 0.0f, 0.0f, 0.0f), 0x7);
        nir_store_var(&b_, q.w_inv_dir, nir_imm_vec3(&b_, 0.0f, 0.0f, 0.0f), 0x7);
        nir_store_var(&b_, q.o_orig, nir_imm_vec3(&b_, 0.0f, 0.0f, 0.0f), 0x7);
        nir_store_var(&b_, q.o_dir, nir_imm_vec3(&b_, 0.0f, 0.0f, 0.0f), 0x7);
        nir_store_var(&b_, q.o_inv_dir, nir_imm_vec3(&b_, 0.0f, 0.0f, 0.0f), 0x7);
        nir_store_var(&b_, q.tmin, nir_imm_float(&b_, 0.0f), 0x1);
        nir_store_var(&b_, q.tmax, nir_imm_float(&b_, 0.0f), 0x1);

        const uint32_t id = static_cast<uint32_t>(rt_queries_.size());
        rt_queries_.push_back(q);
        return id;
    }

    void rt_emit_reset(RtQueryState &q,
                       nir_def *orig,
                       nir_def *dir,
                       nir_def *tmin,
                       nir_def *tmax,
                       nir_def *accel_va,
                       nir_def *ray_mask,
                       nir_def *winding,
                       nir_def *tri_cull,
                       nir_def *geom_cull,
                       nir_def *opac_cull,
                       nir_def *force_opac,
                       nir_def *accept_any) {
        nir_def *wo = rt_vec3(orig);
        nir_def *wd = rt_vec3(dir);
        nir_def *wi = rt_safe_inv_dir(wd);
        nir_def *f_tmin = rt_as_f32(tmin);
        nir_def *f_tmax = rt_as_f32(tmax);

        nir_store_var(&b_, q.w_orig, wo, 0x7);
        nir_store_var(&b_, q.w_dir, wd, 0x7);
        nir_store_var(&b_, q.w_inv_dir, wi, 0x7);
        nir_store_var(&b_, q.o_orig, wo, 0x7);
        nir_store_var(&b_, q.o_dir, wd, 0x7);
        nir_store_var(&b_, q.o_inv_dir, wi, 0x7);
        nir_store_var(&b_, q.tmin, f_tmin, 0x1);
        nir_store_var(&b_, q.tmax, f_tmax, 0x1);
        nir_store_var(&b_, q.ray_mask, as_u32(ray_mask), 0x1);
        nir_store_var(&b_, q.winding, as_u32(winding), 0x1);
        nir_store_var(&b_, q.tri_cull, as_u32(tri_cull), 0x1);
        nir_store_var(&b_, q.geom_cull, as_u32(geom_cull), 0x1);
        nir_store_var(&b_, q.opac_cull, as_u32(opac_cull), 0x1);
        nir_store_var(&b_, q.force_opac, as_u32(force_opac), 0x1);
        nir_store_var(&b_, q.accept_any, rt_as_bool(accept_any), 0x1);

        nir_store_var(&b_, q.cand_type, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.comm_type, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.cand_dist, f_tmax, 0x1);
        nir_store_var(&b_, q.comm_dist, f_tmax, 0x1);
        nir_store_var(&b_, q.cand_prim_id, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.comm_prim_id, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.cand_geom_id, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.comm_geom_id, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.cand_bary, nir_imm_vec2(&b_, 0.0f, 0.0f), 0x3);
        nir_store_var(&b_, q.comm_bary, nir_imm_vec2(&b_, 0.0f, 0.0f), 0x3);
        nir_store_var(&b_, q.cand_front, nir_imm_false(&b_), 0x1);
        nir_store_var(&b_, q.comm_front, nir_imm_false(&b_), 0x1);
        nir_store_var(&b_, q.cand_inst_id, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.comm_inst_id, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.cand_user_id, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.comm_user_id, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.cand_inst_slot, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.comm_inst_slot, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.cur_inst_opts, nir_imm_int(&b_, 0), 0x1);

        nir_store_var(&b_, q.active, nir_imm_false(&b_), 0x1);
        nir_store_var(&b_, q.tlas_cur, nir_imm_int(&b_, static_cast<int>(kNmRtEndNode)), 0x1);
        nir_store_var(&b_, q.blas_cur, nir_imm_int(&b_, static_cast<int>(kNmRtEndNode)), 0x1);
        nir_store_var(&b_, q.tlas_node_cnt, nir_imm_int(&b_, 0), 0x1);
        nir_store_var(&b_, q.cur_blas_node_cnt, nir_imm_int(&b_, 0), 0x1);

        // Guard against null acceleration structure, invalid range (tmin > tmax), or triangle culling all triangles.
        nir_def *accel_lo = nir_unpack_64_2x32_split_x(&b_, accel_va);
        nir_def *accel_hi = nir_unpack_64_2x32_split_y(&b_, accel_va);
        nir_def *accel_nz = nir_ine_imm(&b_, nir_ior(&b_, accel_lo, accel_hi), 0);
        nir_def *tri_not_culled = nir_ieq_imm(&b_, nir_iand_imm(&b_, as_u32(geom_cull), 1), 0);
        nir_def *valid_ray = nir_iand(&b_,
                                      nir_iand(&b_, accel_nz, nir_fge(&b_, f_tmax, f_tmin)),
                                      tri_not_culled);
        nir_push_if(&b_, valid_ray);
        {
            nir_def *va_here = nir_pack_64_2x32_split(&b_, accel_lo, accel_hi);
            nir_def *hdr0 = rt_load_global_uvec4(va_here);
            nir_def *hdr1 = rt_load_global_uvec4(nir_iadd_imm(&b_, va_here, 16));
            nir_def *magic = nir_channel(&b_, hdr0, 0);
            nir_def *node_cnt = nir_channel(&b_, hdr0, 2);
            nir_def *nodes_off = nir_channel(&b_, hdr1, 0);
            nir_def *prims_off = nir_channel(&b_, hdr1, 1);
            nir_def *hdr_ok = nir_iand(&b_,
                                       nir_ieq_imm(&b_, magic, static_cast<int>(kNmRtMagic)),
                                       nir_ine_imm(&b_, node_cnt, 0));
            nir_push_if(&b_, hdr_ok);
            {
                nir_store_var(&b_, q.active, nir_imm_true(&b_), 0x1);
                if (q.has_instancing) {
                    rt_store_va_plus_u32(q.tlas_nodes_lo, q.tlas_nodes_hi, accel_lo, accel_hi, nodes_off);
                    rt_store_va_plus_u32(q.tlas_prims_lo, q.tlas_prims_hi, accel_lo, accel_hi, prims_off);
                    nir_store_var(&b_, q.tlas_node_cnt, node_cnt, 0x1);
                    nir_store_var(&b_, q.tlas_cur, nir_imm_int(&b_, 0), 0x1);
                    nir_store_var(&b_, q.blas_cur, nir_imm_int(&b_, static_cast<int>(kNmRtEndNode)), 0x1);
                } else {
                    rt_store_va_plus_u32(q.cur_blas_nodes_lo, q.cur_blas_nodes_hi, accel_lo, accel_hi, nodes_off);
                    rt_store_va_plus_u32(q.cur_blas_prims_lo, q.cur_blas_prims_hi, accel_lo, accel_hi, prims_off);
                    nir_store_var(&b_, q.cur_blas_node_cnt, node_cnt, 0x1);
                    nir_store_var(&b_, q.blas_cur, nir_imm_int(&b_, 0), 0x1);
                }
            }
            nir_pop_if(&b_, nullptr);
        }
        nir_pop_if(&b_, nullptr);
    }

    // Advances threaded BVH2 traversal. When auto_commit_all==true (air.intersect), runs to
    // completion and commits every valid hit (opaque or non-opaque). When auto_commit_all==false
    // (air.next_intersection_query), auto-commits opaque hits and returns true on each non-opaque
    // candidate hit.
    nir_def *rt_emit_step_next(RtQueryState &q, bool auto_commit_all) {
        nir_variable *yielded_var = create_temp_var(glsl_bool_type(), "rt_yield");
        nir_store_var(&b_, yielded_var, nir_imm_false(&b_), 0x1);
        nir_store_var(&b_, q.cand_type, nir_imm_int(&b_, 0), 0x1);

        nir_push_loop(&b_);
        {
            nir_def *is_act = nir_load_var(&b_, q.active);
            nir_push_if(&b_, nir_inot(&b_, is_act));
            {
                nir_jump(&b_, nir_jump_break);
            }
            nir_pop_if(&b_, nullptr);

            nir_def *bcur = nir_load_var(&b_, q.blas_cur);
            nir_def *in_blas = nir_iand(&b_,
                                        nir_ine_imm(&b_, bcur, static_cast<int>(kNmRtEndNode)),
                                        nir_ult(&b_, bcur, nir_load_var(&b_, q.cur_blas_node_cnt)));
            nir_push_if(&b_, in_blas);
            {
                nir_def *bnva = rt_load_va(q.cur_blas_nodes_lo, q.cur_blas_nodes_hi);
                nir_def *node_addr = nir_iadd(&b_, bnva, nir_u2u64(&b_, nir_ishl_imm(&b_, bcur, 5)));
                nir_def *n0 = rt_load_global_uvec4(node_addr);
                nir_def *n1 = rt_load_global_uvec4(nir_iadd_imm(&b_, node_addr, 16));
                nir_def *bmin = nir_vec3(&b_, nir_channel(&b_, n0, 0), nir_channel(&b_, n0, 1), nir_channel(&b_, n0, 2));
                nir_def *bmax = nir_vec3(&b_, nir_channel(&b_, n1, 0), nir_channel(&b_, n1, 1), nir_channel(&b_, n1, 2));
                nir_def *hit_or_prim = nir_channel(&b_, n0, 3);
                nir_def *miss_next = nir_channel(&b_, n1, 3);

                nir_def *ro = nir_load_var(&b_, q.o_orig);
                nir_def *rd = nir_load_var(&b_, q.o_dir);
                nir_def *ri = nir_load_var(&b_, q.o_inv_dir);
                nir_def *r_tmin = nir_load_var(&b_, q.tmin);
                nir_def *r_tmax = nir_load_var(&b_, q.tmax);

                nir_def *box_hit = rt_aabb_hit(ro, rd, ri, r_tmin, r_tmax, bmin, bmax);
                nir_push_if(&b_, nir_inot(&b_, box_hit));
                {
                    nir_store_var(&b_, q.blas_cur, miss_next, 0x1);
                }
                nir_push_else(&b_, nullptr);
                {
                    nir_def *is_leaf = nir_ine_imm(&b_, nir_iand_imm(&b_, hit_or_prim, static_cast<int>(0x80000000u)), 0);
                    nir_push_if(&b_, nir_inot(&b_, is_leaf));
                    {
                        nir_def *next_b = nir_bcsel(&b_, nir_ine(&b_, hit_or_prim, bcur), hit_or_prim, miss_next);
                        nir_store_var(&b_, q.blas_cur, next_b, 0x1);
                    }
                    nir_push_else(&b_, nullptr);
                    {
                        // Advance cursor BEFORE hit test so resume after yield is automatic.
                        nir_store_var(&b_, q.blas_cur, miss_next, 0x1);
                        nir_def *prim_slot = nir_iand_imm(&b_, hit_or_prim, 0x7FFFFFFF);
                        nir_def *bpva = rt_load_va(q.cur_blas_prims_lo, q.cur_blas_prims_hi);
                        nir_def *tri_off = nir_umul24(&b_, prim_slot, nir_imm_int(&b_, kNmRtTriBytes));
                        nir_def *tri_addr = nir_iadd(&b_, bpva, nir_u2u64(&b_, tri_off));
                        nir_def *t0 = rt_load_global_uvec4(tri_addr);
                        nir_def *t1 = rt_load_global_uvec4(nir_iadd_imm(&b_, tri_addr, 16));
                        nir_def *t2 = rt_load_global_uvec4(nir_iadd_imm(&b_, tri_addr, 32));

                        nir_def *v0 = nir_vec3(&b_, nir_channel(&b_, t0, 0), nir_channel(&b_, t0, 1), nir_channel(&b_, t0, 2));
                        nir_def *e1 = nir_vec3(&b_, nir_channel(&b_, t1, 0), nir_channel(&b_, t1, 1), nir_channel(&b_, t1, 2));
                        nir_def *e2 = nir_vec3(&b_, nir_channel(&b_, t2, 0), nir_channel(&b_, t2, 1), nir_channel(&b_, t2, 2));
                        nir_def *prim_id = nir_channel(&b_, t0, 3);
                        nir_def *geom_id = nir_channel(&b_, t1, 3);
                        nir_def *tri_flags = nir_channel(&b_, t2, 3);

                        // Möller-Trumbore intersection
                        nir_def *pvec = rt_cross3(rd, e2);
                        nir_def *det = rt_dot3(e1, pvec);
                        nir_def *det_nz = nir_fneu(&b_, det, nir_imm_float(&b_, 0.0f));
                        nir_def *safe_det = nir_bcsel(&b_, det_nz, det, nir_imm_float(&b_, 1.0f));
                        nir_def *inv_det = nir_frcp(&b_, safe_det);
                        nir_def *tvec = nir_fsub(&b_, ro, v0);
                        nir_def *u = nir_fmul(&b_, rt_dot3(tvec, pvec), inv_det);
                        nir_def *qvec = rt_cross3(tvec, e1);
                        nir_def *v = nir_fmul(&b_, rt_dot3(rd, qvec), inv_det);
                        nir_def *dist = nir_fmul(&b_, rt_dot3(e2, qvec), inv_det);

                        // Winding & front-facing (Apple M4 verified: CW(0) => front iff det > 0)
                        nir_def *zero_f = nir_imm_float(&b_, 0.0f);
                        nir_def *one_f = nir_imm_float(&b_, 1.0f);
                        nir_def *det_pos = nir_flt(&b_, zero_f, det);
                        nir_def *is_ccw_ray = nir_ine_imm(&b_, nir_load_var(&b_, q.winding), 0);
                        nir_def *front = nir_ixor(&b_, det_pos, is_ccw_ray);

                        nir_def *disable_cull = nir_imm_false(&b_);
                        nir_def *geom_opaque = nir_ine_imm(&b_, nir_iand_imm(&b_, tri_flags, 1), 0);
                        nir_def *is_opaque = geom_opaque;
                        if (q.has_instancing) {
                            nir_def *iopts = nir_load_var(&b_, q.cur_inst_opts);
                            // bit 0: DisableTriangleCulling; bit 1: TriangleFrontFacingWindingCounterClockwise
                            disable_cull = nir_ine_imm(&b_, nir_iand_imm(&b_, iopts, 1), 0);
                            nir_def *inst_ccw = nir_ine_imm(&b_, nir_iand_imm(&b_, iopts, 2), 0);
                            front = nir_ixor(&b_, front, inst_ccw);
                            // bit 2: Opaque; bit 3: NonOpaque
                            nir_def *inst_opq = nir_ine_imm(&b_, nir_iand_imm(&b_, iopts, 4), 0);
                            nir_def *inst_nop = nir_ine_imm(&b_, nir_iand_imm(&b_, iopts, 8), 0);
                            is_opaque = nir_bcsel(&b_, inst_opq, nir_imm_true(&b_),
                                                  nir_bcsel(&b_, inst_nop, nir_imm_false(&b_), geom_opaque));
                        }
                        // forced_opacity: 0=none, 1=opaque, 2=non_opaque (highest precedence)
                        nir_def *fop = nir_load_var(&b_, q.force_opac);
                        is_opaque = nir_bcsel(&b_, nir_ieq_imm(&b_, fop, 1), nir_imm_true(&b_),
                                              nir_bcsel(&b_, nir_ieq_imm(&b_, fop, 2), nir_imm_false(&b_), is_opaque));

                        // Triangle culling (1=front, 2=back)
                        nir_def *tc = nir_load_var(&b_, q.tri_cull);
                        nir_def *cull_f = nir_iand(&b_, nir_ieq_imm(&b_, tc, 1), front);
                        nir_def *cull_b = nir_iand(&b_, nir_ieq_imm(&b_, tc, 2), nir_inot(&b_, front));
                        nir_def *tri_culled = nir_iand(&b_, nir_inot(&b_, disable_cull), nir_ior(&b_, cull_f, cull_b));

                        // Opacity culling (1=opaque, 2=non_opaque)
                        nir_def *oc = nir_load_var(&b_, q.opac_cull);
                        nir_def *opac_culled = nir_ior(
                            &b_,
                            nir_iand(&b_, nir_ieq_imm(&b_, oc, 1), is_opaque),
                            nir_iand(&b_, nir_ieq_imm(&b_, oc, 2), nir_inot(&b_, is_opaque)));

                        nir_def *uv_ok = nir_iand(
                            &b_,
                            nir_iand(&b_, nir_fge(&b_, u, zero_f), nir_fge(&b_, v, zero_f)),
                            nir_fge(&b_, one_f, nir_fadd(&b_, u, v)));
                        nir_def *t_ok = nir_iand(&b_, nir_fge(&b_, dist, r_tmin), nir_fge(&b_, r_tmax, dist));
                        nir_def *valid_hit = nir_iand(
                            &b_,
                            nir_iand(&b_, det_nz, nir_inot(&b_, nir_ior(&b_, tri_culled, opac_culled))),
                            nir_iand(&b_, uv_ok, t_ok));

                        nir_push_if(&b_, valid_hit);
                        {
                            nir_def *bary = nir_vec2(&b_, u, v);
                            nir_def *do_commit = auto_commit_all ? nir_imm_true(&b_) : is_opaque;
                            nir_push_if(&b_, do_commit);
                            {
                                nir_store_var(&b_, q.comm_type, nir_imm_int(&b_, 1), 0x1);
                                nir_store_var(&b_, q.comm_dist, dist, 0x1);
                                nir_store_var(&b_, q.tmax, dist, 0x1);
                                nir_store_var(&b_, q.comm_prim_id, prim_id, 0x1);
                                nir_store_var(&b_, q.comm_geom_id, geom_id, 0x1);
                                nir_store_var(&b_, q.comm_bary, bary, 0x3);
                                nir_store_var(&b_, q.comm_front, front, 0x1);
                                if (q.has_instancing) {
                                    nir_store_var(&b_, q.comm_inst_id, nir_load_var(&b_, q.cur_inst_id), 0x1);
                                    nir_store_var(&b_, q.comm_user_id, nir_load_var(&b_, q.cur_user_id), 0x1);
                                    nir_store_var(&b_, q.comm_inst_slot, nir_load_var(&b_, q.cur_inst_slot), 0x1);
                                }
                                nir_push_if(&b_, nir_load_var(&b_, q.accept_any));
                                {
                                    nir_store_var(&b_, q.active, nir_imm_false(&b_), 0x1);
                                    nir_jump(&b_, nir_jump_break);
                                }
                                nir_pop_if(&b_, nullptr);
                            }
                            if (!auto_commit_all) {
                                nir_push_else(&b_, nullptr);
                                {
                                    nir_store_var(&b_, q.cand_type, nir_imm_int(&b_, 1), 0x1);
                                    nir_store_var(&b_, q.cand_dist, dist, 0x1);
                                    nir_store_var(&b_, q.cand_prim_id, prim_id, 0x1);
                                    nir_store_var(&b_, q.cand_geom_id, geom_id, 0x1);
                                    nir_store_var(&b_, q.cand_bary, bary, 0x3);
                                    nir_store_var(&b_, q.cand_front, front, 0x1);
                                    if (q.has_instancing) {
                                        nir_store_var(&b_, q.cand_inst_id, nir_load_var(&b_, q.cur_inst_id), 0x1);
                                        nir_store_var(&b_, q.cand_user_id, nir_load_var(&b_, q.cur_user_id), 0x1);
                                        nir_store_var(&b_, q.cand_inst_slot, nir_load_var(&b_, q.cur_inst_slot), 0x1);
                                    }
                                    nir_store_var(&b_, yielded_var, nir_imm_true(&b_), 0x1);
                                    nir_jump(&b_, nir_jump_break);
                                }
                            }
                            nir_pop_if(&b_, nullptr);
                        }
                        nir_pop_if(&b_, nullptr);
                    }
                    nir_pop_if(&b_, nullptr);
                }
                nir_pop_if(&b_, nullptr);
            }
            nir_push_else(&b_, nullptr);
            {
                if (!q.has_instancing) {
                    nir_store_var(&b_, q.active, nir_imm_false(&b_), 0x1);
                    nir_jump(&b_, nir_jump_break);
                } else {
                    nir_def *tcur = nir_load_var(&b_, q.tlas_cur);
                    nir_def *tlas_done = nir_ior(&b_,
                                                 nir_ieq_imm(&b_, tcur, static_cast<int>(kNmRtEndNode)),
                                                 nir_uge(&b_, tcur, nir_load_var(&b_, q.tlas_node_cnt)));
                    nir_push_if(&b_, tlas_done);
                    {
                        nir_store_var(&b_, q.active, nir_imm_false(&b_), 0x1);
                        nir_jump(&b_, nir_jump_break);
                    }
                    nir_pop_if(&b_, nullptr);

                    nir_def *tnva = rt_load_va(q.tlas_nodes_lo, q.tlas_nodes_hi);
                    nir_def *tn_addr = nir_iadd(&b_, tnva, nir_u2u64(&b_, nir_ishl_imm(&b_, tcur, 5)));
                    nir_def *tn0 = rt_load_global_uvec4(tn_addr);
                    nir_def *tn1 = rt_load_global_uvec4(nir_iadd_imm(&b_, tn_addr, 16));
                    nir_def *tbmin = nir_vec3(&b_, nir_channel(&b_, tn0, 0), nir_channel(&b_, tn0, 1), nir_channel(&b_, tn0, 2));
                    nir_def *tbmax = nir_vec3(&b_, nir_channel(&b_, tn1, 0), nir_channel(&b_, tn1, 1), nir_channel(&b_, tn1, 2));
                    nir_def *thit_or_prim = nir_channel(&b_, tn0, 3);
                    nir_def *tmiss_next = nir_channel(&b_, tn1, 3);

                    nir_def *wo = nir_load_var(&b_, q.w_orig);
                    nir_def *wd = nir_load_var(&b_, q.w_dir);
                    nir_def *wi = nir_load_var(&b_, q.w_inv_dir);
                    nir_def *tbox_hit = rt_aabb_hit(wo, wd, wi, nir_load_var(&b_, q.tmin),
                                                    nir_load_var(&b_, q.tmax), tbmin, tbmax);
                    nir_push_if(&b_, nir_inot(&b_, tbox_hit));
                    {
                        nir_store_var(&b_, q.tlas_cur, tmiss_next, 0x1);
                    }
                    nir_push_else(&b_, nullptr);
                    {
                        nir_def *tis_leaf = nir_ine_imm(&b_, nir_iand_imm(&b_, thit_or_prim, static_cast<int>(0x80000000u)), 0);
                        nir_push_if(&b_, nir_inot(&b_, tis_leaf));
                        {
                            nir_def *next_t = nir_bcsel(&b_, nir_ine(&b_, thit_or_prim, tcur), thit_or_prim, tmiss_next);
                            nir_store_var(&b_, q.tlas_cur, next_t, 0x1);
                        }
                        nir_push_else(&b_, nullptr);
                        {
                            nir_store_var(&b_, q.tlas_cur, tmiss_next, 0x1);
                            nir_def *inst_slot = nir_iand_imm(&b_, thit_or_prim, 0x7FFFFFFF);
                            nir_def *tpva = rt_load_va(q.tlas_prims_lo, q.tlas_prims_hi);
                            nir_def *inst_off = nir_umul24(&b_, inst_slot, nir_imm_int(&b_, kNmRtInstBytes));
                            nir_def *inst_addr = nir_iadd(&b_, tpva, nir_u2u64(&b_, inst_off));
                            nir_def *i0 = rt_load_global_uvec4(inst_addr);
                            nir_def *i1 = rt_load_global_uvec4(nir_iadd_imm(&b_, inst_addr, 16));

                            nir_def *blas_lo = nir_channel(&b_, i0, 0);
                            nir_def *blas_hi = nir_channel(&b_, i0, 1);
                            nir_def *blas_nz = nir_ine_imm(&b_, nir_ior(&b_, blas_lo, blas_hi), 0);
                            nir_def *inst_mask = nir_channel(&b_, i1, 0);
                            nir_def *mask_ok = nir_ine_imm(&b_, nir_iand(&b_, inst_mask, nir_load_var(&b_, q.ray_mask)), 0);
                            nir_def *enter_inst = nir_iand(&b_, blas_nz, mask_ok);

                            nir_push_if(&b_, enter_inst);
                            {
                                nir_def *blas_va = nir_pack_64_2x32_split(&b_, blas_lo, blas_hi);
                                nir_def *bh0 = rt_load_global_uvec4(blas_va);
                                nir_def *bh1 = rt_load_global_uvec4(nir_iadd_imm(&b_, blas_va, 16));
                                nir_def *bh_ncnt = nir_channel(&b_, bh0, 2);
                                nir_def *bh_ok = nir_iand(
                                    &b_,
                                    nir_ieq_imm(&b_, nir_channel(&b_, bh0, 0), static_cast<int>(kNmRtMagic)),
                                    nir_ine_imm(&b_, bh_ncnt, 0));
                                nir_push_if(&b_, bh_ok);
                                {
                                    nir_def *w2o[4];
                                    for (uint32_t c = 0; c < 4u; ++c) {
                                        nir_def *col4 = rt_load_global_uvec4(nir_iadd_imm(&b_, inst_addr, 96u + c * 16u));
                                        w2o[c] = nir_vec3(&b_, nir_channel(&b_, col4, 0),
                                                          nir_channel(&b_, col4, 1), nir_channel(&b_, col4, 2));
                                    }
                                    nir_def *oo = rt_xform_point(w2o, wo);
                                    nir_def *od = rt_xform_dir(w2o, wd);
                                    nir_store_var(&b_, q.o_orig, oo, 0x7);
                                    nir_store_var(&b_, q.o_dir, od, 0x7);
                                    nir_store_var(&b_, q.o_inv_dir, rt_safe_inv_dir(od), 0x7);
                                    rt_store_va_plus_u32(q.cur_blas_nodes_lo, q.cur_blas_nodes_hi,
                                                         blas_lo, blas_hi, nir_channel(&b_, bh1, 0));
                                    rt_store_va_plus_u32(q.cur_blas_prims_lo, q.cur_blas_prims_hi,
                                                         blas_lo, blas_hi, nir_channel(&b_, bh1, 1));
                                    nir_store_var(&b_, q.cur_blas_node_cnt, bh_ncnt, 0x1);
                                    nir_store_var(&b_, q.cur_inst_slot, inst_slot, 0x1);
                                    nir_store_var(&b_, q.cur_inst_id, nir_channel(&b_, i0, 2), 0x1);
                                    nir_store_var(&b_, q.cur_user_id, nir_channel(&b_, i0, 3), 0x1);
                                    nir_store_var(&b_, q.cur_inst_opts, nir_channel(&b_, i1, 1), 0x1);
                                    nir_store_var(&b_, q.blas_cur, nir_imm_int(&b_, 0), 0x1);
                                }
                                nir_pop_if(&b_, nullptr);
                            }
                            nir_pop_if(&b_, nullptr);
                        }
                        nir_pop_if(&b_, nullptr);
                    }
                    nir_pop_if(&b_, nullptr);
                }
            }
            nir_pop_if(&b_, nullptr);
        }
        nir_pop_loop(&b_, nullptr);

        return nir_load_var(&b_, yielded_var);
    }

    void rt_load_hit_matrix_or_identity(const RtQueryState &q,
                                        nir_variable *type_var,
                                        nir_variable *slot_var,
                                        uint32_t mat_byte_off,
                                        nir_def *out_cols[4]) {
        if (!q.has_instancing) {
            rt_identity_matrix(out_cols);
            return;
        }
        nir_variable *mv[4];
        const struct glsl_type *t_v3 = glsl_vector_type(GLSL_TYPE_FLOAT, 3);
        nir_def *id[4];
        rt_identity_matrix(id);
        for (uint32_t c = 0; c < 4u; ++c) {
            mv[c] = create_temp_var(t_v3, "rt_matc");
            nir_store_var(&b_, mv[c], id[c], 0x7);
        }
        nir_def *ok = nir_iand(&b_, nir_ine_imm(&b_, nir_load_var(&b_, type_var), 0),
                               rt_va_nonzero(q.tlas_prims_lo, q.tlas_prims_hi));
        nir_push_if(&b_, ok);
        {
            nir_def *tpva = rt_load_va(q.tlas_prims_lo, q.tlas_prims_hi);
            nir_def *ld[4];
            rt_load_inst_matrix(tpva, nir_load_var(&b_, slot_var), mat_byte_off, ld);
            for (uint32_t c = 0; c < 4u; ++c) {
                nir_store_var(&b_, mv[c], ld[c], 0x7);
            }
        }
        nir_pop_if(&b_, nullptr);
        for (uint32_t c = 0; c < 4u; ++c) {
            out_cols[c] = nir_load_var(&b_, mv[c]);
        }
    }

    bool rt_check_supported_tags(const std::string &name) {
        if (contains(name, ".curve_data") ||
            contains(name, ".max_levels") ||
            contains(name, ".motion") ||
            contains(name, ".intersection_function_buffer")) {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "unsupported Metal raytracing tag in intrinsic: " + name);
        }
        return true;
    }

    bool lower_raytracing_intrinsic(const std::string &name,
                                    const AirInst &inst,
                                    const std::vector<AirVal> &args,
                                    AirVal &out) {
        out = AirVal{};
        out.type_id = inst.type_id;

        // 1. Null / resource-ID / table helpers
        if (name == "air.get_null_intersection_function_table") {
            out.is_ptr = true;
            out.ptr.kind = PtrKind::IntersectionFuncTable;
            out.ptr.global_va = nir_imm_int64(&b_, 0);
            return true;
        }
        if (name == "air.is_null_intersection_function_table") {
            out.ssa = nir_imm_true(&b_);
            return true;
        }
        if (name == "air.get_size_intersection_function_table") {
            out.ssa = nir_imm_int(&b_, 0);
            return true;
        }
        if (name == "air.get_null_primitive_acceleration_structure" ||
            name == "air.get_null_instance_acceleration_structure" ||
            name == "air.get_null_acceleration_structure") {
            out.is_ptr = true;
            out.ptr.kind = PtrKind::GlobalAddr;
            out.ptr.global_va = nir_imm_int64(&b_, 0);
            return true;
        }
        if (name == "air.is_null_primitive_acceleration_structure" ||
            name == "air.is_null_instance_acceleration_structure" ||
            name == "air.is_null_acceleration_structure") {
            nir_def *va = (!args.empty() && args[0].is_ptr) ? materialize_rt_va(args[0].ptr) : nir_imm_int64(&b_, 0);
            nir_def *lo = nir_unpack_64_2x32_split_x(&b_, va);
            nir_def *hi = nir_unpack_64_2x32_split_y(&b_, va);
            out.ssa = nir_ieq_imm(&b_, nir_ior(&b_, lo, hi), 0);
            return true;
        }
        if (name == "air.get_resource_id_primitive_acceleration_structure" ||
            name == "air.get_resource_id_instance_acceleration_structure") {
            nir_def *va = (!args.empty() && args[0].is_ptr) ? materialize_rt_va(args[0].ptr) : nir_imm_int64(&b_, 0);
            out.ssa = va;
            return true;
        }
        if (name == "air.get_instance_count_instance_acceleration_structure") {
            nir_def *va = (!args.empty() && args[0].is_ptr) ? materialize_rt_va(args[0].ptr) : nir_imm_int64(&b_, 0);
            nir_def *lo = nir_unpack_64_2x32_split_x(&b_, va);
            nir_def *hi = nir_unpack_64_2x32_split_y(&b_, va);
            nir_variable *cnt = create_temp_var(glsl_uint_type(), "rt_icnt");
            nir_store_var(&b_, cnt, nir_imm_int(&b_, 0), 0x1);
            nir_push_if(&b_, nir_ine_imm(&b_, nir_ior(&b_, lo, hi), 0));
            {
                nir_def *va_here = nir_pack_64_2x32_split(&b_, lo, hi);
                nir_def *hdr0 = rt_load_global_uvec4(va_here);
                nir_def *ok = nir_ieq_imm(&b_, nir_channel(&b_, hdr0, 0), static_cast<int>(kNmRtMagic));
                nir_store_var(&b_, cnt, nir_bcsel(&b_, ok, nir_channel(&b_, hdr0, 3), nir_imm_int(&b_, 0)), 0x1);
            }
            nir_pop_if(&b_, nullptr);
            out.ssa = nir_load_var(&b_, cnt);
            return true;
        }
        if (starts_with(name, "air.release_intersect_payload") ||
            starts_with(name, "air.release_intersection_result")) {
            return true;
        }

        // 2. Direct air.intersect.<tags>(...)
        if (name == "air.intersect" || starts_with(name, "air.intersect.")) {
            if (!rt_check_supported_tags(name)) return false;
            const bool has_inst = contains(name, ".instancing");
            const bool has_tri = contains(name, ".triangle_data");
            const bool has_ws = contains(name, ".world_space_data");
            const size_t min_args = has_inst ? 20u : 18u;
            if (args.size() < min_args) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "air.intersect argument count mismatch: " + name);
            }

            nir_def *orig = args[0].ssa;
            nir_def *dir = args[1].ssa;
            nir_def *tmin = args[2].ssa;
            nir_def *tmax = args[3].ssa;
            nir_def *accel_va = args[4].is_ptr ? materialize_rt_va(args[4].ptr) : nir_imm_int64(&b_, 0);
            nir_def *ray_mask = has_inst ? args[5].ssa : nir_imm_int(&b_, -1);
            const size_t pbase = has_inst ? 9u : 8u;
            nir_def *winding = args[pbase + 0u].ssa;
            nir_def *tri_cull = args[pbase + 1u].ssa;
            nir_def *geom_cull = args[pbase + 2u].ssa;
            nir_def *opac_cull = args[pbase + 3u].ssa;
            nir_def *force_opac = args[pbase + 4u].ssa;
            nir_def *accept_any = args[has_inst ? 19u : 17u].ssa;

            const uint32_t qid = rt_alloc_query(has_inst, has_tri, has_ws);
            RtQueryState &q = rt_queries_[qid];
            rt_emit_reset(q, orig, dir, tmin, tmax, accel_va, ray_mask,
                          winding, tri_cull, geom_cull, opac_cull, force_opac, accept_any);
            (void)rt_emit_step_next(q, /*auto_commit_all=*/true);

            if (inst.type_id >= cur_mod_->types.size() ||
                cur_mod_->types[inst.type_id].kind != TypeKind::Struct) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "air.intersect expects struct return type");
            }
            const auto &fields = cur_mod_->types[inst.type_id].fields;
            out.is_agg = true;
            out.agg.reserve(fields.size());

            auto push_ssa = [&](nir_def *d) {
                AirVal v{};
                const size_t fi = out.agg.size();
                v.type_id = (fi < fields.size()) ? fields[fi] : 0u;
                v.ssa = d;
                out.agg.push_back(std::move(v));
            };
            // Base 5 fields: type, distance, primitive_id, geometry_id, primitive_data(ptr)
            push_ssa(nir_load_var(&b_, q.comm_type));
            push_ssa(nir_load_var(&b_, q.comm_dist));
            push_ssa(nir_load_var(&b_, q.comm_prim_id));
            push_ssa(nir_load_var(&b_, q.comm_geom_id));
            {
                AirVal pv{};
                const size_t fi = out.agg.size();
                pv.type_id = (fi < fields.size()) ? fields[fi] : 0u;
                pv.is_ptr = true;
                pv.ptr.kind = PtrKind::GlobalAddr;
                pv.ptr.global_va = nir_imm_int64(&b_, 0);
                out.agg.push_back(std::move(pv));
            }
            if (has_inst) {
                push_ssa(nir_load_var(&b_, q.comm_inst_id));
                push_ssa(nir_load_var(&b_, q.comm_user_id));
            }
            if (has_tri) {
                push_ssa(nir_load_var(&b_, q.comm_bary));
                push_ssa(nir_load_var(&b_, q.comm_front));
            }
            if (has_ws) {
                // Apple metal_raytracing order: world_to_object_transform (4xvec3), then object_to_world_transform (4xvec3)
                nir_def *w2o[4];
                nir_def *o2w[4];
                rt_load_hit_matrix_or_identity(q, q.comm_type, q.comm_inst_slot, 96u, w2o);
                rt_load_hit_matrix_or_identity(q, q.comm_type, q.comm_inst_slot, 32u, o2w);
                for (uint32_t c = 0; c < 4u; ++c) push_ssa(w2o[c]);
                for (uint32_t c = 0; c < 4u; ++c) push_ssa(o2w[c]);
            }
            if (out.agg.size() != fields.size()) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "air.intersect return struct field count mismatch (" +
                                std::to_string(out.agg.size()) + " vs " + std::to_string(fields.size()) +
                                ") for " + name);
            }
            return true;
        }

        // 2b. MSL 3.2 Direct Access: air.intersect_direct_access.<tags>(...)
        if (name == "air.intersect_direct_access" || starts_with(name, "air.intersect_direct_access.")) {
            if (!rt_check_supported_tags(name)) return false;
            const bool has_inst = contains(name, ".instancing");
            const bool has_tri = contains(name, ".triangle_data");
            const bool has_ws = contains(name, ".world_space_data");
            const size_t min_args = has_inst ? 20u : 18u;
            if (args.size() < min_args) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "air.intersect_direct_access argument count mismatch: " + name);
            }
            nir_def *orig = args[0].ssa;
            nir_def *dir = args[1].ssa;
            nir_def *tmin = args[2].ssa;
            nir_def *tmax = args[3].ssa;
            nir_def *accel_va = args[4].is_ptr ? materialize_rt_va(args[4].ptr) : nir_imm_int64(&b_, 0);
            nir_def *ray_mask = has_inst ? args[5].ssa : nir_imm_int(&b_, -1);
            const size_t pbase = has_inst ? 9u : 8u;
            nir_def *winding = args[pbase + 0u].ssa;
            nir_def *tri_cull = args[pbase + 1u].ssa;
            nir_def *geom_cull = args[pbase + 2u].ssa;
            nir_def *opac_cull = args[pbase + 3u].ssa;
            nir_def *force_opac = args[pbase + 4u].ssa;
            nir_def *accept_any = args[has_inst ? 19u : 17u].ssa;

            const uint32_t qid = rt_alloc_query(has_inst, has_tri, has_ws);
            RtQueryState &q = rt_queries_[qid];
            rt_emit_reset(q, orig, dir, tmin, tmax, accel_va, ray_mask,
                          winding, tri_cull, geom_cull, opac_cull, force_opac, accept_any);
            (void)rt_emit_step_next(q, /*auto_commit_all=*/true);

            AirVal ref_val{};
            ref_val.is_ptr = true;
            ref_val.ptr.kind = PtrKind::RayQuery;
            ref_val.ptr.ray_query_id = qid;

            if (inst.type_id < cur_mod_->types.size() &&
                cur_mod_->types[inst.type_id].kind == TypeKind::Struct) {
                const auto &fields = cur_mod_->types[inst.type_id].fields;
                out.is_agg = true;
                out.agg.reserve(fields.size());
                if (!fields.empty()) {
                    ref_val.type_id = fields[0];
                    out.agg.push_back(std::move(ref_val));
                }
                for (size_t fi = 1u; fi < fields.size(); ++fi) {
                    AirVal pv{};
                    pv.type_id = fields[fi];
                    pv.is_ptr = true;
                    pv.ptr.kind = PtrKind::GlobalAddr;
                    pv.ptr.global_va = nir_imm_int64(&b_, 0);
                    out.agg.push_back(std::move(pv));
                }
            } else {
                ref_val.type_id = inst.type_id;
                out = std::move(ref_val);
            }
            return true;
        }

        // 2c. MSL 3.2 Direct Access result getters: air.*_intersection_result*
        if (contains(name, "_intersection_result")) {
            if (!rt_check_supported_tags(name)) return false;
            if (args.empty() || !args[0].is_ptr || args[0].ptr.kind != PtrKind::RayQuery ||
                args[0].ptr.ray_query_id >= rt_queries_.size()) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "intersection_result intrinsic missing valid result ref: " + name);
            }
            RtQueryState &q = rt_queries_[args[0].ptr.ray_query_id];
            if (starts_with(name, "air.get_type_intersection_result")) {
                out.ssa = nir_load_var(&b_, q.comm_type);
                return true;
            }
            if (starts_with(name, "air.get_distance_intersection_result")) {
                out.ssa = nir_load_var(&b_, q.comm_dist);
                return true;
            }
            if (starts_with(name, "air.get_primitive_id_intersection_result")) {
                out.ssa = nir_load_var(&b_, q.comm_prim_id);
                return true;
            }
            if (starts_with(name, "air.get_geometry_id_intersection_result")) {
                out.ssa = nir_load_var(&b_, q.comm_geom_id);
                return true;
            }
            if (starts_with(name, "air.get_instance_id_intersection_result")) {
                out.ssa = nir_load_var(&b_, q.comm_inst_id);
                return true;
            }
            if (starts_with(name, "air.get_user_instance_id_intersection_result")) {
                out.ssa = nir_load_var(&b_, q.comm_user_id);
                return true;
            }
            if (starts_with(name, "air.get_instance_count_intersection_result")) {
                out.ssa = q.has_instancing
                              ? nir_b2i32(&b_, nir_ine_imm(&b_, nir_load_var(&b_, q.comm_type), 0))
                              : nir_imm_int(&b_, 0);
                return true;
            }
            if (starts_with(name, "air.get_triangle_barycentric_coord_intersection_result")) {
                out.ssa = nir_load_var(&b_, q.comm_bary);
                return true;
            }
            if (starts_with(name, "air.is_triangle_front_facing_intersection_result")) {
                out.ssa = nir_load_var(&b_, q.comm_front);
                return true;
            }
            if (starts_with(name, "air.get_primitive_data_intersection_result")) {
                out.is_ptr = true;
                out.ptr.kind = PtrKind::GlobalAddr;
                out.ptr.global_va = nir_imm_int64(&b_, 0);
                return true;
            }
            if (starts_with(name, "air.get_ray_origin_intersection_result")) {
                out.ssa = nir_load_var(&b_, q.w_orig);
                return true;
            }
            if (starts_with(name, "air.get_ray_direction_intersection_result")) {
                out.ssa = nir_load_var(&b_, q.w_dir);
                return true;
            }
            if (starts_with(name, "air.get_ray_min_distance_intersection_result")) {
                out.ssa = nir_load_var(&b_, q.tmin);
                return true;
            }
            if (starts_with(name, "air.get_object_to_world_transform_intersection_result") ||
                starts_with(name, "air.get_world_to_object_transform_intersection_result")) {
                const uint32_t mat_off = starts_with(name, "air.get_object_to_world_") ? 32u : 96u;
                nir_def *cols[4];
                rt_load_hit_matrix_or_identity(q, q.comm_type, q.comm_inst_slot, mat_off, cols);
                if (inst.type_id >= cur_mod_->types.size() ||
                    cur_mod_->types[inst.type_id].kind != TypeKind::Struct ||
                    cur_mod_->types[inst.type_id].fields.size() != 4u) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unexpected transform return type: " + name);
                }
                const auto &f = cur_mod_->types[inst.type_id].fields;
                out.is_agg = true;
                out.agg.reserve(4u);
                for (uint32_t c = 0; c < 4u; ++c) {
                    AirVal cv{};
                    cv.type_id = f[c];
                    cv.ssa = cols[c];
                    out.agg.push_back(std::move(cv));
                }
                return true;
            }
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported intersection_result intrinsic: " + name);
        }

        // 3. intersection_query lifecycle & accessors
        if (!contains(name, "_intersection_query")) {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported raytracing intrinsic: " + name);
        }
        if (!rt_check_supported_tags(name)) return false;

        if (starts_with(name, "air.allocate_intersection_query")) {
            const bool has_inst = contains(name, ".instancing");
            const bool has_tri = contains(name, ".triangle_data");
            const bool has_ws = contains(name, ".world_space_data");
            const uint32_t qid = rt_alloc_query(has_inst, has_tri, has_ws);
            out.is_ptr = true;
            out.ptr.kind = PtrKind::RayQuery;
            out.ptr.ray_query_id = qid;
            return true;
        }

        if (args.empty() || !args[0].is_ptr || args[0].ptr.kind != PtrKind::RayQuery ||
            args[0].ptr.ray_query_id >= rt_queries_.size()) {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "intersection_query intrinsic missing valid query handle: " + name);
        }
        RtQueryState &q = rt_queries_[args[0].ptr.ray_query_id];

        if (starts_with(name, "air.deallocate_intersection_query")) {
            return true;
        }
        if (starts_with(name, "air.abort_intersection_query")) {
            nir_store_var(&b_, q.active, nir_imm_false(&b_), 0x1);
            return true;
        }
        if (starts_with(name, "air.reset_intersection_query")) {
            const bool has_inst = q.has_instancing;
            const size_t min_args = has_inst ? 18u : 16u;
            if (args.size() < min_args) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                            "air.reset_intersection_query argument count mismatch: " + name);
            }
            nir_def *orig = args[1].ssa;
            nir_def *dir = args[2].ssa;
            nir_def *tmin = args[3].ssa;
            nir_def *tmax = args[4].ssa;
            nir_def *accel_va = args[5].is_ptr ? materialize_rt_va(args[5].ptr) : nir_imm_int64(&b_, 0);
            nir_def *ray_mask = has_inst ? args[6].ssa : nir_imm_int(&b_, -1);
            const size_t pbase = has_inst ? 7u : 6u;
            nir_def *winding = args[pbase + 0u].ssa;
            nir_def *tri_cull = args[pbase + 1u].ssa;
            nir_def *geom_cull = args[pbase + 2u].ssa;
            nir_def *opac_cull = args[pbase + 3u].ssa;
            nir_def *force_opac = args[pbase + 4u].ssa;
            nir_def *accept_any = args[has_inst ? 17u : 15u].ssa;
            rt_emit_reset(q, orig, dir, tmin, tmax, accel_va, ray_mask,
                          winding, tri_cull, geom_cull, opac_cull, force_opac, accept_any);
            return true;
        }
        if (starts_with(name, "air.next_intersection_query")) {
            out.ssa = rt_emit_step_next(q, /*auto_commit_all=*/false);
            return true;
        }
        if (starts_with(name, "air.commit_triangle_intersection_intersection_query")) {
            nir_def *has_cand = nir_ieq_imm(&b_, nir_load_var(&b_, q.cand_type), 1);
            nir_push_if(&b_, has_cand);
            {
                nir_def *cd = nir_load_var(&b_, q.cand_dist);
                nir_store_var(&b_, q.comm_type, nir_imm_int(&b_, 1), 0x1);
                nir_store_var(&b_, q.comm_dist, cd, 0x1);
                nir_store_var(&b_, q.tmax, cd, 0x1);
                nir_store_var(&b_, q.comm_prim_id, nir_load_var(&b_, q.cand_prim_id), 0x1);
                nir_store_var(&b_, q.comm_geom_id, nir_load_var(&b_, q.cand_geom_id), 0x1);
                nir_store_var(&b_, q.comm_bary, nir_load_var(&b_, q.cand_bary), 0x3);
                nir_store_var(&b_, q.comm_front, nir_load_var(&b_, q.cand_front), 0x1);
                if (q.has_instancing) {
                    nir_store_var(&b_, q.comm_inst_id, nir_load_var(&b_, q.cand_inst_id), 0x1);
                    nir_store_var(&b_, q.comm_user_id, nir_load_var(&b_, q.cand_user_id), 0x1);
                    nir_store_var(&b_, q.comm_inst_slot, nir_load_var(&b_, q.cand_inst_slot), 0x1);
                }
                nir_push_if(&b_, nir_load_var(&b_, q.accept_any));
                {
                    nir_store_var(&b_, q.active, nir_imm_false(&b_), 0x1);
                }
                nir_pop_if(&b_, nullptr);
            }
            nir_pop_if(&b_, nullptr);
            return true;
        }

        // Candidate accessors
        if (starts_with(name, "air.get_candidate_intersection_type_intersection_query")) {
            out.ssa = nir_load_var(&b_, q.cand_type);
            return true;
        }
        if (starts_with(name, "air.get_candidate_triangle_distance_intersection_query")) {
            out.ssa = nir_load_var(&b_, q.cand_dist);
            return true;
        }
        if (starts_with(name, "air.get_candidate_triangle_barycentric_coord_intersection_query")) {
            out.ssa = nir_load_var(&b_, q.cand_bary);
            return true;
        }
        if (starts_with(name, "air.is_candidate_triangle_front_facing_intersection_query")) {
            out.ssa = nir_load_var(&b_, q.cand_front);
            return true;
        }
        if (starts_with(name, "air.get_candidate_primitive_id_intersection_query")) {
            out.ssa = nir_load_var(&b_, q.cand_prim_id);
            return true;
        }
        if (starts_with(name, "air.get_candidate_geometry_id_intersection_query")) {
            out.ssa = nir_load_var(&b_, q.cand_geom_id);
            return true;
        }
        if (starts_with(name, "air.get_candidate_instance_id_intersection_query")) {
            out.ssa = nir_load_var(&b_, q.cand_inst_id);
            return true;
        }
        if (starts_with(name, "air.get_candidate_user_instance_id_intersection_query")) {
            out.ssa = nir_load_var(&b_, q.cand_user_id);
            return true;
        }
        if (starts_with(name, "air.get_candidate_instance_count_intersection_query")) {
            out.ssa = q.has_instancing
                          ? nir_b2i32(&b_, nir_ine_imm(&b_, nir_load_var(&b_, q.cand_type), 0))
                          : nir_imm_int(&b_, 0);
            return true;
        }
        if (starts_with(name, "air.get_candidate_primitive_data_intersection_query")) {
            out.is_ptr = true;
            out.ptr.kind = PtrKind::GlobalAddr;
            out.ptr.global_va = nir_imm_int64(&b_, 0);
            return true;
        }
        if (starts_with(name, "air.is_candidate_non_opaque_bounding_box_intersection_query")) {
            out.ssa = nir_imm_false(&b_);
            return true;
        }

        // Committed accessors
        if (starts_with(name, "air.get_committed_intersection_type_intersection_query")) {
            out.ssa = nir_load_var(&b_, q.comm_type);
            return true;
        }
        if (starts_with(name, "air.get_committed_distance_intersection_query")) {
            out.ssa = nir_load_var(&b_, q.comm_dist);
            return true;
        }
        if (starts_with(name, "air.get_committed_triangle_barycentric_coord_intersection_query")) {
            out.ssa = nir_load_var(&b_, q.comm_bary);
            return true;
        }
        if (starts_with(name, "air.is_committed_triangle_front_facing_intersection_query")) {
            out.ssa = nir_load_var(&b_, q.comm_front);
            return true;
        }
        if (starts_with(name, "air.get_committed_primitive_id_intersection_query")) {
            out.ssa = nir_load_var(&b_, q.comm_prim_id);
            return true;
        }
        if (starts_with(name, "air.get_committed_geometry_id_intersection_query")) {
            out.ssa = nir_load_var(&b_, q.comm_geom_id);
            return true;
        }
        if (starts_with(name, "air.get_committed_instance_id_intersection_query")) {
            out.ssa = nir_load_var(&b_, q.comm_inst_id);
            return true;
        }
        if (starts_with(name, "air.get_committed_user_instance_id_intersection_query")) {
            out.ssa = nir_load_var(&b_, q.comm_user_id);
            return true;
        }
        if (starts_with(name, "air.get_committed_instance_count_intersection_query")) {
            out.ssa = q.has_instancing
                          ? nir_b2i32(&b_, nir_ine_imm(&b_, nir_load_var(&b_, q.comm_type), 0))
                          : nir_imm_int(&b_, 0);
            return true;
        }
        if (starts_with(name, "air.get_committed_primitive_data_intersection_query")) {
            out.is_ptr = true;
            out.ptr.kind = PtrKind::GlobalAddr;
            out.ptr.global_va = nir_imm_int64(&b_, 0);
            return true;
        }

        // Ray accessors (world & object space)
        if (starts_with(name, "air.get_world_space_ray_origin_intersection_query")) {
            out.ssa = nir_load_var(&b_, q.w_orig);
            return true;
        }
        if (starts_with(name, "air.get_world_space_ray_direction_intersection_query")) {
            out.ssa = nir_load_var(&b_, q.w_dir);
            return true;
        }
        if (starts_with(name, "air.get_ray_min_distance_intersection_query")) {
            out.ssa = nir_load_var(&b_, q.tmin);
            return true;
        }
        if (starts_with(name, "air.get_candidate_ray_origin_intersection_query")) {
            nir_def *w2o[4];
            rt_load_hit_matrix_or_identity(q, q.cand_type, q.cand_inst_slot, 96u, w2o);
            out.ssa = q.has_instancing ? rt_xform_point(w2o, nir_load_var(&b_, q.w_orig)) : nir_load_var(&b_, q.w_orig);
            return true;
        }
        if (starts_with(name, "air.get_candidate_ray_direction_intersection_query")) {
            nir_def *w2o[4];
            rt_load_hit_matrix_or_identity(q, q.cand_type, q.cand_inst_slot, 96u, w2o);
            out.ssa = q.has_instancing ? rt_xform_dir(w2o, nir_load_var(&b_, q.w_dir)) : nir_load_var(&b_, q.w_dir);
            return true;
        }
        if (starts_with(name, "air.get_committed_ray_origin_intersection_query")) {
            nir_def *w2o[4];
            rt_load_hit_matrix_or_identity(q, q.comm_type, q.comm_inst_slot, 96u, w2o);
            out.ssa = q.has_instancing ? rt_xform_point(w2o, nir_load_var(&b_, q.w_orig)) : nir_load_var(&b_, q.w_orig);
            return true;
        }
        if (starts_with(name, "air.get_committed_ray_direction_intersection_query")) {
            nir_def *w2o[4];
            rt_load_hit_matrix_or_identity(q, q.comm_type, q.comm_inst_slot, 96u, w2o);
            out.ssa = q.has_instancing ? rt_xform_dir(w2o, nir_load_var(&b_, q.w_dir)) : nir_load_var(&b_, q.w_dir);
            return true;
        }

        // Transform accessors ({ <3xf32>, <3xf32>, <3xf32>, <3xf32> })
        auto emit_mat_ret = [&](nir_variable *tvar, nir_variable *svar, uint32_t mat_off) -> bool {
            nir_def *cols[4];
            rt_load_hit_matrix_or_identity(q, tvar, svar, mat_off, cols);
            if (inst.type_id >= cur_mod_->types.size() ||
                cur_mod_->types[inst.type_id].kind != TypeKind::Struct ||
                cur_mod_->types[inst.type_id].fields.size() != 4u) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unexpected transform return type: " + name);
            }
            const auto &f = cur_mod_->types[inst.type_id].fields;
            out.is_agg = true;
            out.agg.reserve(4u);
            for (uint32_t c = 0; c < 4u; ++c) {
                AirVal cv{};
                cv.type_id = f[c];
                cv.ssa = cols[c];
                out.agg.push_back(std::move(cv));
            }
            return true;
        };
        if (starts_with(name, "air.get_candidate_object_to_world_transform_intersection_query")) {
            return emit_mat_ret(q.cand_type, q.cand_inst_slot, 32u);
        }
        if (starts_with(name, "air.get_candidate_world_to_object_transform_intersection_query")) {
            return emit_mat_ret(q.cand_type, q.cand_inst_slot, 96u);
        }
        if (starts_with(name, "air.get_committed_object_to_world_transform_intersection_query")) {
            return emit_mat_ret(q.comm_type, q.comm_inst_slot, 32u);
        }
        if (starts_with(name, "air.get_committed_world_to_object_transform_intersection_query")) {
            return emit_mat_ret(q.comm_type, q.comm_inst_slot, 96u);
        }

        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported intersection_query intrinsic: " + name);
    }
