// SPDX-License-Identifier: BSD-2-Clause-Patent
// Modular MSL 3.2 Shader Logging (metal::os_log / air.os_log) compiler backend.
// Included inside AirToNirLowerer (cpp/air-to-nir/src/air_to_nir.cpp).
//
// Extracts compile-time subsystem, category, format string, and argument signatures into
// a compact serialized Log Site Table (NmAirReflection.log_table_bytes) and emits branch-guarded,
// lock-free GPU global-memory log appends via __nm_buf_va_table[400..415] ({logBufVA, shaderLogId}).
// Zero FP64 ALU is emitted on Adreno GPUs: vararg fpext float->double unwraps back to f32,
// and double constants serialize directly as raw IEEE-754 u32 pairs.

    struct AirLogArgEntry {
        uint8_t kind = NM_AIR_LOG_ARG_I32;
        uint8_t comps = 1u;
        uint8_t elem_bytes = 4u;
        uint8_t dword_count = 1u;
    };

    struct AirLogSiteEntry {
        uint8_t flags = 0u;
        uint8_t default_mtl_level = 3u;
        std::string subsystem;
        std::string category;
        std::string format;
        std::vector<AirLogArgEntry> args;
    };

    std::vector<AirLogSiteEntry> log_sites_;
    bool uses_va_table_log_ = false;

    // Extract a compile-time NUL-terminated C string from a module global, constant expression,
    // or function-local Cast/GEP instruction (real macOS 27.3 MTLCompiler emits ConstExprGep
    // as a function-local constant at os_log::log* call sites!).
    bool log_extract_const_cstring(const AirModule &mod,
                                   const AirFunction *fn,
                                   uint32_t val_id,
                                   std::string &out_str,
                                   bool &out_is_null,
                                   int64_t &out_sentinel,
                                   uint32_t depth = 0u) const {
        out_str.clear();
        out_is_null = false;
        out_sentinel = 0;
        if (depth > 12u) return false;

        if (const AirConstant *c = mod.lookup_constant(fn, val_id)) {
            if (c->kind == ValueKind::ConstNull || c->kind == ValueKind::ConstUndef ||
                c->kind == ValueKind::ConstPoison) {
                out_is_null = true;
                return true;
            }
            if (c->kind == ValueKind::ConstInt) {
                out_sentinel = static_cast<int64_t>(c->int_val);
                return true;
            }
            if ((c->kind == ValueKind::ConstExprCast || c->kind == ValueKind::ConstExprGep) && !c->elems.empty()) {
                // ConstExprCast: IntToPtr (10), BitCast (11), AddrSpaceCast (12); ConstExprGep: elems[0] = base ptr
                if (c->kind == ValueKind::ConstExprCast && c->opcode == 10u) { // IntToPtr
                    if (const AirConstant *ic = mod.lookup_constant(fn, c->elems[0])) {
                        if (ic->kind == ValueKind::ConstInt) {
                            out_sentinel = static_cast<int64_t>(ic->int_val);
                            return true;
                        }
                    }
                    return false;
                }
                const bool ok = log_extract_const_cstring(
                    mod, fn, c->elems[0], out_str, out_is_null, out_sentinel, depth + 1u);
                if (ok && c->kind == ValueKind::ConstExprGep && !out_is_null && out_sentinel == 0 &&
                    c->elems.size() >= 2u) {
                    // Apply trailing constant byte offset when GEP points into a string suffix.
                    if (const AirConstant *offc = mod.lookup_constant(fn, c->elems.back())) {
                        if (offc->kind == ValueKind::ConstInt && offc->int_val > 0u) {
                            const size_t byte_off = static_cast<size_t>(offc->int_val);
                            if (byte_off <= out_str.size()) out_str.erase(0u, byte_off);
                            else out_str.clear();
                        }
                    }
                }
                return ok;
            }
            if (c->kind == ValueKind::ConstDataSeq) {
                out_str.reserve(c->data.size());
                for (uint64_t b : c->data) {
                    const char ch = static_cast<char>(b & 0xFFu);
                    if (ch == '\0') break;
                    out_str.push_back(ch);
                }
                return true;
            }
            if (c->kind == ValueKind::ConstAggregate) {
                out_str.reserve(c->elems.size());
                for (uint32_t eid : c->elems) {
                    const AirConstant *ec = mod.lookup_constant(fn, eid);
                    if (!ec || ec->kind != ValueKind::ConstInt) break;
                    const char ch = static_cast<char>(ec->int_val & 0xFFu);
                    if (ch == '\0') break;
                    out_str.push_back(ch);
                }
                return true;
            }
            return false;
        }
        if (fn) {
            if (const AirInst *li = fn->get_inst(val_id)) {
                if ((li->kind == InstKind::Cast || li->kind == InstKind::Gep) && !li->operands.empty()) {
                    if (li->kind == InstKind::Cast && li->opcode == 10u) { // IntToPtr
                        if (const AirConstant *ic = mod.lookup_constant(fn, li->operands[0])) {
                            if (ic->kind == ValueKind::ConstInt) {
                                out_sentinel = static_cast<int64_t>(ic->int_val);
                                return true;
                            }
                        }
                        return false;
                    }
                    const bool ok = log_extract_const_cstring(
                        mod, fn, li->operands[0], out_str, out_is_null, out_sentinel, depth + 1u);
                    if (ok && li->kind == InstKind::Gep && !out_is_null && out_sentinel == 0 &&
                        li->operands.size() >= 2u) {
                        if (const AirConstant *offc = mod.lookup_constant(fn, li->operands.back())) {
                            if (offc->kind == ValueKind::ConstInt && offc->int_val > 0u) {
                                const size_t byte_off = static_cast<size_t>(offc->int_val);
                                if (byte_off <= out_str.size()) out_str.erase(0u, byte_off);
                                else out_str.clear();
                            }
                        }
                    }
                    return ok;
                }
            }
        }
        if (const AirGlobalVar *gv = mod.lookup_global(val_id)) {
            if (gv->init_val_id == 0u) return false;
            return log_extract_const_cstring(mod, nullptr, gv->init_val_id - 1u, out_str, out_is_null, out_sentinel, depth + 1u);
        }
        return false;
    }

    // Resolve a `constant metal::os_log` struct pointer (operand 0 of os_log::log*).
    void log_extract_os_log_handle(const AirModule &mod,
                                   const AirFunction *fn,
                                   uint32_t val_id,
                                   std::string &out_sub,
                                   std::string &out_cat,
                                   uint8_t &out_flags) const {
        out_sub.clear();
        out_cat.clear();
        out_flags = 0u;
        // Unwrap constexpr or instruction-level casts/GEPs to reach the AirGlobalVar.
        uint32_t cur_id = val_id;
        for (uint32_t d = 0u; d < 8u; ++d) {
            const AirConstant *c = mod.lookup_constant(fn, cur_id);
            if (c && (c->kind == ValueKind::ConstExprCast || c->kind == ValueKind::ConstExprGep) && !c->elems.empty()) {
                cur_id = c->elems[0];
                continue;
            }
            if (fn) {
                const AirInst *li = fn->get_inst(cur_id);
                if (li && (li->kind == InstKind::Cast || li->kind == InstKind::Gep) && !li->operands.empty()) {
                    cur_id = li->operands[0];
                    continue;
                }
            }
            break;
        }
        const AirGlobalVar *gv = mod.lookup_global(cur_id);
        if (!gv) return;
        if (contains(gv->name, "os_log_disabled")) {
            out_flags = NM_AIR_LOG_SITE_DISABLED;
            return;
        }
        if (contains(gv->name, "os_log_default")) {
            return;
        }
        if (gv->init_val_id == 0u) return;
        const AirConstant *init = mod.lookup_constant(nullptr, gv->init_val_id - 1u);
        if (!init || init->kind != ValueKind::ConstAggregate || init->elems.size() < 2u) return;

        bool sub_null = false, cat_null = false;
        int64_t sub_sent = 0, cat_sent = 0;
        std::string sub_s, cat_s;
        const bool sub_ok = log_extract_const_cstring(mod, nullptr, init->elems[0], sub_s, sub_null, sub_sent);
        const bool cat_ok = log_extract_const_cstring(mod, nullptr, init->elems[1], cat_s, cat_null, cat_sent);
        if (cat_sent == -2) {
            out_flags = NM_AIR_LOG_SITE_DISABLED;
            return;
        }
        if (cat_sent == -1) {
            return; // os_log_default
        }
        if (sub_ok && !sub_null && sub_sent == 0) {
            out_sub = std::move(sub_s);
            out_flags |= NM_AIR_LOG_SITE_HAS_SUBSYSTEM;
        }
        if (cat_ok && !cat_null && cat_sent == 0) {
            out_cat = std::move(cat_s);
            out_flags |= NM_AIR_LOG_SITE_HAS_CATEGORY;
        }
    }

    // Detect Apple's alwaysinline variadic metal::os_log::log* wrapper function directly
    // by inspecting its body for a call to @air.os_log (independent of name mangling).
    bool detect_os_log_wrapper(const AirModule &mod,
                               const AirFunction &callee,
                               int32_t &out_fixed_os_type,
                               bool &out_has_type_arg) const {
        out_fixed_os_type = -1;
        out_has_type_arg = false;
        if (callee.is_declaration || callee.blocks.empty()) return false;
        // Quick guard: must be variadic or contain os_log in name.
        bool is_vararg = false;
        if (callee.func_type_id < mod.types.size()) {
            is_vararg = mod.types[callee.func_type_id].is_vararg;
        }
        if (!is_vararg && !contains(callee.name, "os_log")) return false;

        for (const auto &bb : callee.blocks) {
            for (const auto &inst : bb.insts) {
                if (inst.kind != InstKind::Call) continue;
                const AirFunction *inner = mod.lookup_function(inst.callee_val_id);
                if (!inner || inner->name != "air.os_log") continue;
                if (inst.operands.size() < 6u) continue;
                const uint32_t type_op = inst.operands[2];
                if (const AirConstant *tc = mod.lookup_constant(&callee, type_op)) {
                    if (tc->kind == ValueKind::ConstInt) {
                        out_fixed_os_type = static_cast<int32_t>(tc->int_val);
                        out_has_type_arg = false;
                        return true;
                    }
                    if (tc->kind == ValueKind::ConstNull) {
                        out_fixed_os_type = 0;
                        out_has_type_arg = false;
                        return true;
                    }
                }
                if (callee.arg_value_ids.size() >= 2u && type_op == callee.arg_value_ids[1]) {
                    out_fixed_os_type = -1;
                    out_has_type_arg = true;
                    return true;
                }
                // Fallback: treat as dynamic type arg 1 if param count >= 4
                if (callee.arg_value_ids.size() >= 4u) {
                    out_fixed_os_type = -1;
                    out_has_type_arg = true;
                    return true;
                }
                return false;
            }
        }
        return false;
    }

    nir_def *log_map_os_type_to_mtl_level_nir(nir_def *os_type_u32) {
        // 2 -> 1 (Debug), 1 -> 2 (Info), 0 -> 3 (Notice), 16 -> 4 (Error), 17 -> 5 (Fault)
        nir_def *t = as_u32(os_type_u32);
        nir_def *lvl = nir_imm_int(&b_, 3);
        lvl = nir_bcsel(&b_, nir_ieq_imm(&b_, t, 2), nir_imm_int(&b_, 1), lvl);
        lvl = nir_bcsel(&b_, nir_ieq_imm(&b_, t, 1), nir_imm_int(&b_, 2), lvl);
        lvl = nir_bcsel(&b_, nir_ieq_imm(&b_, t, 16), nir_imm_int(&b_, 4), lvl);
        lvl = nir_bcsel(&b_, nir_ieq_imm(&b_, t, 17), nir_imm_int(&b_, 5), lvl);
        return lvl;
    }

    // Emit lock-free GPU log record append into the CB's shared log buffer via __nm_buf_va_table[400..415].
    bool emit_os_log_record(const std::string &sub,
                            const std::string &cat,
                            uint8_t site_flags,
                            const std::string &fmt,
                            int32_t fixed_os_type,
                            nir_def *dyn_os_type,
                            const std::vector<AirVal> &varargs) {
        if (!opts_.bindless) {
            return true; // Non-bindless synthetic/legacy path: safe no-op
        }
        if ((site_flags & NM_AIR_LOG_SITE_DISABLED) != 0u) {
            return true; // metal::os_log_disabled produces zero records
        }
        if (log_sites_.size() >= NM_AIR_LOG_MAX_SITES) {
            return true;
        }

        AirLogSiteEntry site{};
        site.flags = site_flags;
        site.default_mtl_level = (fixed_os_type >= 0)
            ? static_cast<uint8_t>(nm_air_os_log_type_to_mtl_level(static_cast<uint32_t>(fixed_os_type)))
            : 3u;
        site.subsystem = sub;
        site.category = cat;
        site.format = fmt;

        std::vector<nir_def *> payload_words;
        const size_t max_args = std::min<size_t>(varargs.size(), NM_AIR_LOG_MAX_ARGS);
        for (size_t ai = 0u; ai < max_args; ++ai) {
            const AirVal &av = varargs[ai];
            AirLogArgEntry ae{};
            if (av.is_ptr) {
                nir_def *va = materialize_buffer_va(av.ptr);
                if (!va && av.ptr.kind == PtrKind::GlobalAddr) {
                    va = effective_global_va(av.ptr);
                }
                if (!va) va = nir_imm_int64(&b_, 0);
                ae.kind = NM_AIR_LOG_ARG_PTR;
                ae.comps = 1u;
                ae.elem_bytes = 8u;
                ae.dword_count = 2u;
                payload_words.push_back(nir_unpack_64_2x32_split_x(&b_, va));
                payload_words.push_back(nir_unpack_64_2x32_split_y(&b_, va));
                site.args.push_back(ae);
                continue;
            }
            if (!av.ssa) {
                ae.kind = NM_AIR_LOG_ARG_I32;
                ae.comps = 1u;
                ae.elem_bytes = 4u;
                ae.dword_count = 1u;
                payload_words.push_back(nir_imm_int(&b_, 0));
                site.args.push_back(ae);
                continue;
            }

            nir_def *v = av.ssa;
            const uint32_t nc = std::min<uint32_t>(4u, std::max<uint32_t>(1u, v->num_components));
            const AirType *at = (av.type_id < cur_mod_->types.size()) ? &cur_mod_->types[av.type_id] : nullptr;
            const AirType *et = (at && at->kind == TypeKind::Vector && at->elem_type < cur_mod_->types.size())
                                    ? &cur_mod_->types[at->elem_type]
                                    : at;
            const bool is_double_ty = (et && et->kind == TypeKind::Double) || (v->bit_size == 64u && is_fp_type(av.type_id));
            const bool is_bf16_ty = (et && et->kind == TypeKind::BFloat16);
            const bool is_fp = is_fp_type(av.type_id) || is_bf16_ty;

            if (is_double_ty && nc == 1u) {
                // Zero-FP64 path:
                //  1. Constant double -> emit raw IEEE-754 64-bit bits directly as two u32s.
                //  2. Dynamic fpext float -> double -> unwrap to f32 (nir_opt_dce removes f2f64!).
                nir_instr *vi = nir_def_instr(v);
                if (vi && vi->type == nir_instr_type_load_const) {
                    const nir_load_const_instr *lc = nir_instr_as_load_const(vi);
                    const uint64_t bits = lc->value[0].u64;
                    ae.kind = NM_AIR_LOG_ARG_F64;
                    ae.comps = 1u;
                    ae.elem_bytes = 8u;
                    ae.dword_count = 2u;
                    payload_words.push_back(nir_imm_int(&b_, static_cast<int>(bits & 0xFFFFFFFFu)));
                    payload_words.push_back(nir_imm_int(&b_, static_cast<int>((bits >> 32u) & 0xFFFFFFFFu)));
                    site.args.push_back(ae);
                    continue;
                }
                if (vi && vi->type == nir_instr_type_alu) {
                    const nir_alu_instr *alu = nir_instr_as_alu(vi);
                    if (alu->op == nir_op_f2f64) {
                        nir_def *src = alu->src[0].src.ssa;
                        const unsigned swz = alu->src[0].swizzle[0];
                        nir_def *s = (src->num_components > 1u) ? nir_channel(&b_, src, swz) : src;
                        if (s->bit_size == 16u) s = nir_f2f32(&b_, s);
                        ae.kind = NM_AIR_LOG_ARG_F32;
                        ae.comps = 1u;
                        ae.elem_bytes = 4u;
                        ae.dword_count = 1u;
                        payload_words.push_back(s);
                        site.args.push_back(ae);
                        continue;
                    }
                }
                ae.kind = NM_AIR_LOG_ARG_F64;
                ae.comps = 1u;
                ae.elem_bytes = 8u;
                ae.dword_count = 2u;
                payload_words.push_back(nir_unpack_64_2x32_split_x(&b_, v));
                payload_words.push_back(nir_unpack_64_2x32_split_y(&b_, v));
                site.args.push_back(ae);
                continue;
            }

            if (is_fp) {
                ae.kind = NM_AIR_LOG_ARG_F32;
                ae.comps = static_cast<uint8_t>(nc);
                ae.elem_bytes = 4u;
                ae.dword_count = static_cast<uint8_t>(nc);
                for (uint32_t ci = 0u; ci < nc; ++ci) {
                    nir_def *lane = (v->num_components > 1u) ? nir_channel(&b_, v, ci) : v;
                    if (is_bf16_ty) lane = bf16_to_f32(lane);
                    else if (lane->bit_size == 16u) lane = nir_f2f32(&b_, lane);
                    else if (lane->bit_size == 64u) lane = nir_f2f32(&b_, lane);
                    payload_words.push_back(lane);
                }
                site.args.push_back(ae);
                continue;
            }

            if (v->bit_size == 64u) {
                ae.kind = NM_AIR_LOG_ARG_I64;
                ae.comps = static_cast<uint8_t>(nc);
                ae.elem_bytes = 8u;
                ae.dword_count = static_cast<uint8_t>(nc * 2u);
                for (uint32_t ci = 0u; ci < nc; ++ci) {
                    nir_def *lane = (v->num_components > 1u) ? nir_channel(&b_, v, ci) : v;
                    payload_words.push_back(nir_unpack_64_2x32_split_x(&b_, lane));
                    payload_words.push_back(nir_unpack_64_2x32_split_y(&b_, lane));
                }
                site.args.push_back(ae);
                continue;
            }

            const uint32_t eb = (et && et->kind == TypeKind::Integer)
                ? ((et->bit_width <= 8u) ? 1u : (et->bit_width <= 16u ? 2u : 4u))
                : ((v->bit_size <= 8u) ? 1u : (v->bit_size <= 16u ? 2u : 4u));
            ae.kind = NM_AIR_LOG_ARG_I32;
            ae.comps = static_cast<uint8_t>(nc);
            ae.elem_bytes = static_cast<uint8_t>(eb);
            ae.dword_count = static_cast<uint8_t>(nc);
            for (uint32_t ci = 0u; ci < nc; ++ci) {
                nir_def *lane = (v->num_components > 1u) ? nir_channel(&b_, v, ci) : v;
                if (lane->bit_size == 1u) lane = nir_b2i32(&b_, lane);
                else if (lane->bit_size < 32u) lane = nir_u2u32(&b_, lane);
                payload_words.push_back(lane);
            }
            site.args.push_back(ae);
        }

        const uint32_t site_id = static_cast<uint32_t>(log_sites_.size());
        log_sites_.push_back(std::move(site));

        uses_buffer_va_table_ = true;
        uses_va_table_log_ = true;
        meta_.uses_bindless = true;
        meta_.uses_logging = true;

        nir_def *mtl_level = (fixed_os_type >= 0)
            ? nir_imm_int(&b_, static_cast<int>(nm_air_os_log_type_to_mtl_level(static_cast<uint32_t>(fixed_os_type))))
            : log_map_os_type_to_mtl_level_nir(dyn_os_type ? dyn_os_type : nir_imm_int(&b_, 0));

        // Load { log_buf_va_lo, log_buf_va_hi, shader_log_id, reserved } from __nm_buf_va_table[400..415].
        nir_def *tbl = make_bindless_handle(stage_desc_set(), 31u);
        struct _nir_load_ubo_indices uidx{};
        uidx.align_mul = 16u;
        uidx.align_offset = 0u;
        uidx.range_base = NM_AIR_LOG_VA_TABLE_OFFSET;
        uidx.range = 16u;
        nir_def *log_meta = _nir_build_load_ubo(
            &b_, 4, 32, tbl, nir_imm_int(&b_, static_cast<int>(NM_AIR_LOG_VA_TABLE_OFFSET)), uidx);
        nir_def *va_lo = nir_channel(&b_, log_meta, 0);
        nir_def *va_hi = nir_channel(&b_, log_meta, 1);
        nir_def *shader_log_id = nir_channel(&b_, log_meta, 2);
        nir_def *has_log_buf = nir_ine_imm(&b_, nir_ior(&b_, va_lo, va_hi), 0);

        const uint32_t rec_bytes = NM_AIR_LOG_RECORD_HDR_BYTES +
                                   static_cast<uint32_t>(payload_words.size()) * 4u;

        nir_push_if(&b_, has_log_buf);
        {
            nir_def *log_va = nir_pack_64_2x32_split(&b_, va_lo, va_hi);
            struct _nir_load_global_indices hidx{};
            hidx.access = static_cast<enum gl_access_qualifier>(ACCESS_COHERENT);
            hidx.align_mul = 16u;
            hidx.align_offset = 0u;
            nir_def *hdr = _nir_build_load_global(&b_, 4, 32, log_va, hidx);
            nir_def *cap = nir_channel(&b_, hdr, 1);
            nir_def *min_lvl = nir_channel(&b_, hdr, 2);

            nir_def *level_ok = nir_ige(&b_, mtl_level, min_lvl);
            nir_def *cap_ok = nir_uge(&b_, cap, nir_imm_int(&b_, static_cast<int>(NM_AIR_LOG_BUF_HEADER_BYTES + rec_bytes)));
            nir_push_if(&b_, nir_iand(&b_, level_ok, cap_ok));
            {
                struct _nir_global_atomic_indices aidx{};
                aidx.atomic_op = nir_atomic_op_iadd;
                nir_def *old_off = _nir_build_global_atomic(
                    &b_, 32, log_va, nir_imm_int(&b_, static_cast<int>(rec_bytes)), aidx);
                nir_def *max_off = nir_isub(&b_, cap, nir_imm_int(&b_, static_cast<int>(rec_bytes)));
                nir_def *fits = nir_iand(
                    &b_,
                    nir_uge(&b_, old_off, nir_imm_int(&b_, static_cast<int>(NM_AIR_LOG_BUF_HEADER_BYTES))),
                    nir_uge(&b_, max_off, old_off));
                nir_push_if(&b_, fits);
                {
                    nir_def *rec_addr = nir_iadd(&b_, log_va, nir_u2u64(&b_, old_off));
                    nir_def *lvl_site = nir_ior(
                        &b_,
                        nir_ishl_imm(&b_, mtl_level, 16),
                        nir_imm_int(&b_, static_cast<int>(site_id & 0xFFFFu)));
                    nir_def *rec_hdr = nir_vec4(
                        &b_,
                        nir_imm_int(&b_, static_cast<int>(NM_AIR_LOG_RECORD_MAGIC)),
                        nir_imm_int(&b_, static_cast<int>(rec_bytes)),
                        shader_log_id,
                        lvl_site);
                    struct _nir_store_global_indices sidx{};
                    sidx.write_mask = 0xFu;
                    sidx.access = static_cast<enum gl_access_qualifier>(ACCESS_COHERENT);
                    sidx.align_mul = 4u;
                    sidx.align_offset = 0u;
                    _nir_build_store_global(&b_, rec_hdr, rec_addr, sidx);

                    for (size_t wi = 0u; wi < payload_words.size(); ) {
                        const size_t chunk = std::min<size_t>(4u, payload_words.size() - wi);
                        nir_def *dst_addr = nir_iadd_imm(
                            &b_, rec_addr, static_cast<int64_t>(NM_AIR_LOG_RECORD_HDR_BYTES + wi * 4u));
                        nir_def *sv = nullptr;
                        if (chunk == 1u) {
                            sv = payload_words[wi];
                        } else {
                            nir_def *lanes[4];
                            for (size_t k = 0u; k < chunk; ++k) lanes[k] = payload_words[wi + k];
                            sv = nir_vec(&b_, lanes, static_cast<unsigned>(chunk));
                        }
                        struct _nir_store_global_indices pidx{};
                        pidx.write_mask = (1u << chunk) - 1u;
                        pidx.access = static_cast<enum gl_access_qualifier>(ACCESS_COHERENT);
                        pidx.align_mul = 4u;
                        pidx.align_offset = 0u;
                        _nir_build_store_global(&b_, sv, dst_addr, pidx);
                        wi += chunk;
                    }
                }
                nir_push_else(&b_, nullptr);
                {
                    // Increment dropped_count at log_va + 12.
                    struct _nir_global_atomic_indices didx{};
                    didx.atomic_op = nir_atomic_op_iadd;
                    (void)_nir_build_global_atomic(
                        &b_, 32, nir_iadd_imm(&b_, log_va, 12), nir_imm_int(&b_, 1), didx);
                }
                nir_pop_if(&b_, nullptr);
            }
            nir_pop_if(&b_, nullptr);
        }
        nir_pop_if(&b_, nullptr);
        return true;
    }

    // Intercept variadic metal::os_log::log* wrapper call at the call site.
    bool lower_os_log_wrapper_call(const AirModule &callee_mod,
                                   const AirFunction &callee,
                                   const AirInst &inst,
                                   const std::vector<AirVal> &cargs,
                                   bool &out_handled) {
        out_handled = false;
        int32_t fixed_os_type = -1;
        bool has_type_arg = false;
        if (!detect_os_log_wrapper(callee_mod, callee, fixed_os_type, has_type_arg)) {
            return true;
        }
        out_handled = true;
        const size_t fmt_idx = has_type_arg ? 2u : 1u;
        const size_t va_start = has_type_arg ? 4u : 3u;
        if (inst.operands.size() <= fmt_idx) {
            return true;
        }
        std::string sub, cat, fmt;
        uint8_t sflags = 0u;
        log_extract_os_log_handle(*cur_mod_, cur_fn_, inst.operands[0], sub, cat, sflags);
        bool fmt_null = false;
        int64_t fmt_sent = 0;
        if (!log_extract_const_cstring(*cur_mod_, cur_fn_, inst.operands[fmt_idx], fmt, fmt_null, fmt_sent) || fmt_null) {
            fmt = "<invalid format>";
        }
        nir_def *dyn_type = (has_type_arg && cargs.size() > 1u) ? cargs[1].ssa : nullptr;
        std::vector<AirVal> va_args;
        if (cargs.size() > va_start) {
            va_args.assign(cargs.begin() + static_cast<ptrdiff_t>(va_start), cargs.end());
        }
        return emit_os_log_record(sub, cat, sflags, fmt, fixed_os_type, dyn_type, va_args);
    }

    // Direct @air.os_log(sub, cat, type, fmt, va_ptr, va_size) intrinsic fallback (e.g. unit tests).
    bool lower_direct_air_os_log(const AirInst &inst, const std::vector<AirVal> &args) {
        if (inst.operands.size() < 4u) return true;
        std::string sub, cat, fmt;
        bool sub_null = false, cat_null = false, fmt_null = false;
        int64_t sub_sent = 0, cat_sent = 0, fmt_sent = 0;
        uint8_t sflags = 0u;
        if (log_extract_const_cstring(*cur_mod_, cur_fn_, inst.operands[0], sub, sub_null, sub_sent) &&
            !sub_null && sub_sent == 0) {
            sflags |= NM_AIR_LOG_SITE_HAS_SUBSYSTEM;
        }
        if (log_extract_const_cstring(*cur_mod_, cur_fn_, inst.operands[1], cat, cat_null, cat_sent)) {
            if (cat_sent == -2) sflags |= NM_AIR_LOG_SITE_DISABLED;
            else if (!cat_null && cat_sent == 0) sflags |= NM_AIR_LOG_SITE_HAS_CATEGORY;
        }
        if (!log_extract_const_cstring(*cur_mod_, cur_fn_, inst.operands[3], fmt, fmt_null, fmt_sent) || fmt_null) {
            fmt = "";
        }
        int32_t fixed_type = -1;
        nir_def *dyn_type = (args.size() > 2u) ? args[2].ssa : nullptr;
        uint64_t tv = 0;
        if (dyn_type && eval_const_u64(dyn_type, tv)) {
            fixed_type = static_cast<int32_t>(tv);
            dyn_type = nullptr;
        }
        std::vector<AirVal> extra;
        if (args.size() > 6u) {
            extra.assign(args.begin() + 6, args.end());
        }
        return emit_os_log_record(sub, cat, sflags, fmt, fixed_type, dyn_type, extra);
    }

    // Serialize all collected log sites into meta_.log_table_bytes (little-endian NMLT v1).
    void finalize_log_site_table() {
        if (log_sites_.empty()) return;
        std::vector<uint8_t> &buf = meta_.log_table_bytes;
        buf.clear();
        buf.reserve(64u + log_sites_.size() * 64u);
        auto put_u8 = [&](uint8_t v) { buf.push_back(v); };
        auto put_u16 = [&](uint16_t v) {
            buf.push_back(static_cast<uint8_t>(v & 0xFFu));
            buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
        };
        auto put_u32 = [&](uint32_t v) {
            buf.push_back(static_cast<uint8_t>(v & 0xFFu));
            buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
            buf.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
            buf.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
        };
        auto put_str = [&](const std::string &s) {
            const uint16_t n = static_cast<uint16_t>(std::min<size_t>(s.size(), 4096u));
            put_u16(n);
            buf.insert(buf.end(), s.begin(), s.begin() + n);
        };
        put_u32(NM_AIR_LOG_TABLE_MAGIC);
        put_u32(NM_AIR_LOG_TABLE_VERSION);
        put_u32(static_cast<uint32_t>(log_sites_.size()));
        for (const auto &s : log_sites_) {
            put_u8(s.flags);
            put_u8(s.default_mtl_level);
            put_u16(static_cast<uint16_t>(s.args.size()));
            put_str(s.subsystem);
            put_str(s.category);
            put_str(s.format);
            for (const auto &a : s.args) {
                put_u8(a.kind);
                put_u8(a.comps);
                put_u8(a.elem_bytes);
                put_u8(a.dword_count);
            }
        }
    }
