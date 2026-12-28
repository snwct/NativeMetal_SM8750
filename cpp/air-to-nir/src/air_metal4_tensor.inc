// SPDX-License-Identifier: BSD-2-Clause-Patent
// Metal 4 MSL 4.0 `metal::tensor` and `mpp::tensor_ops::matmul2d` AIR -> NIR lowering.
//
// Shared GPU descriptor ABI (288 bytes, little-endian, NMV2Metal4Tensor.h):
//   +0   u64 data_va        (64-bit GPU VA of backing data buffer + bufferOffset)
//   +8   u32 rank           (0..16)
//   +12  u32 data_type      (MTLTensorDataType raw enum)
//   +16  u32 elem_bytes     (1, 2, or 4)
//   +20  u32 reserved0
//   +24  u64 byte_length
//   +32  u64 extents[16]    (dim0 = innermost / columns, dim1 = rows)
//   +160 u64 strides[16]    (element strides, strides[0] = 1 for packed)
//
// Included inside AirToNirLowerer (cpp/air-to-nir/src/air_to_nir.cpp).

    static constexpr uint32_t kM4MaxTensorRank = 16u;

    struct M4PrivateTensorSlot {
        uint32_t rank = 0u;
        uint32_t elem_bytes = 4u;
        uint32_t elem_type_code = 0u;
        bool is_shared = false;
        LocalPtrSlot data_ptr_slot;
        nir_variable *ext_vars[kM4MaxTensorRank] = {};
        nir_variable *str_vars[kM4MaxTensorRank] = {};
    };

    std::unordered_map<const nir_variable *, M4PrivateTensorSlot> m4_private_tensors_;

    enum class M4MatMulDt : uint8_t {
        F32 = 0,
        F16 = 1,
        BF16 = 2,
        I8 = 3,
        U8 = 4,
        I32 = 5,
        U32 = 6,
    };

    static uint32_t m4_air_elem_type_bytes(uint64_t code) {
        switch (code) {
            case 0u: // float
            case 7u: // int32
            case 8u: // uint32
                return 4u;
            case 1u: // half
            case 2u: // bfloat
            case 5u: // int16
            case 6u: // uint16
                return 2u;
            case 3u: // int8
            case 4u: // uint8
                return 1u;
            default:
                return 4u;
        }
    }

    static M4MatMulDt m4_dt_from_ops_code(uint64_t code) {
        switch (code) {
            case 0x10000020ULL: return M4MatMulDt::F32;
            case 0x10000010ULL: return M4MatMulDt::F16;
            case 0x90000010ULL: return M4MatMulDt::BF16;
            case 0x20000008ULL: return M4MatMulDt::I8;
            case 0x00000008ULL: return M4MatMulDt::U8;
            case 0x20000020ULL: return M4MatMulDt::I32;
            case 0x00000020ULL: return M4MatMulDt::U32;
            default: {
                const uint32_t bits = static_cast<uint32_t>(code & 0xFFFFu);
                const bool is_flt = (code & 0x10000000ULL) != 0u;
                const bool is_sgn = (code & 0x20000000ULL) != 0u;
                const bool is_alt = (code & 0x80000000ULL) != 0u;
                if (is_flt) {
                    if (bits <= 16u) return is_alt ? M4MatMulDt::BF16 : M4MatMulDt::F16;
                    return M4MatMulDt::F32;
                }
                if (bits <= 8u) return is_sgn ? M4MatMulDt::I8 : M4MatMulDt::U8;
                return is_sgn ? M4MatMulDt::I32 : M4MatMulDt::U32;
            }
        }
    }

    static bool m4_dt_from_token(const std::string &tok, M4MatMulDt &out) {
        if (tok == "f32") { out = M4MatMulDt::F32; return true; }
        if (tok == "f16") { out = M4MatMulDt::F16; return true; }
        if (tok == "b16") { out = M4MatMulDt::BF16; return true; }
        if (tok == "i8") { out = M4MatMulDt::I8; return true; }
        if (tok == "ui8") { out = M4MatMulDt::U8; return true; }
        if (tok == "i32") { out = M4MatMulDt::I32; return true; }
        if (tok == "ui32") { out = M4MatMulDt::U32; return true; }
        return false;
    }

    static uint32_t m4_dt_bytes(M4MatMulDt dt) {
        switch (dt) {
            case M4MatMulDt::F32:
            case M4MatMulDt::I32:
            case M4MatMulDt::U32:
                return 4u;
            case M4MatMulDt::F16:
            case M4MatMulDt::BF16:
                return 2u;
            case M4MatMulDt::I8:
            case M4MatMulDt::U8:
                return 1u;
        }
        return 4u;
    }

    static bool m4_dt_is_int(M4MatMulDt dt) {
        return dt == M4MatMulDt::I8 || dt == M4MatMulDt::U8 ||
               dt == M4MatMulDt::I32 || dt == M4MatMulDt::U32;
    }

    static bool m4_is_tensor_intrinsic(const std::string &name) {
        return starts_with(name, "air.get_descriptor_size_tensor") ||
               starts_with(name, "air.get_extent_global_tensor") ||
               starts_with(name, "air.get_extent_private_tensor") ||
               starts_with(name, "air.get_stride_global_tensor") ||
               starts_with(name, "air.get_stride_private_tensor") ||
               starts_with(name, "air.get_stride_bytes_global_tensor") ||
               starts_with(name, "air.get_stride_bytes_private_tensor") ||
               starts_with(name, "air.get_data_pointer_global_tensor") ||
               starts_with(name, "air.get_data_pointer_private_tensor") ||
               starts_with(name, "air.init_strided_private_tensor") ||
               starts_with(name, "air.slice_private_tensor_") ||
               starts_with(name, "air.slice_global_tensor_") ||
               starts_with(name, "__tensorops_impl_");
    }

    static bool m4_ends_with(const std::string &s, const char *suf) {
        const size_t sl = std::strlen(suf);
        return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
    }

    // Pure-AST compile-time evaluator for `.MTL_SIZEAS()` dynamic alloca byte counts.
    // Needed because BB0 alloca hoisting executes before BB0 calls are lowered.
    static bool eval_mtl_sizeas_val(const AirModule &mod,
                                    const AirFunction &fn,
                                    uint32_t vid,
                                    uint64_t &out,
                                    int depth = 0) {
        if (depth > 10) return false;
        if (const AirConstant *c = mod.lookup_constant(&fn, vid)) {
            if (c->kind == ValueKind::ConstInt) {
                out = c->int_val;
                return true;
            }
            if (c->kind == ValueKind::ConstNull) {
                out = 0u;
                return true;
            }
            return false;
        }
        const AirInst *ins = fn.get_inst(vid);
        if (!ins) return false;
        if (ins->kind == InstKind::Cast && !ins->operands.empty()) {
            uint64_t v = 0;
            if (!eval_mtl_sizeas_val(mod, fn, ins->operands[0], v, depth + 1)) return false;
            uint32_t dst_bits = 64u;
            if (ins->type_id < mod.types.size() && mod.types[ins->type_id].kind == TypeKind::Integer) {
                dst_bits = mod.types[ins->type_id].bit_width;
            }
            if (ins->opcode == 1u) { // ZExt
                uint32_t src_bits = 64u;
                if (const AirValueRef *vr = mod.lookup_value(&fn, ins->operands[0]);
                    vr && vr->type_id < mod.types.size() && mod.types[vr->type_id].kind == TypeKind::Integer) {
                    src_bits = mod.types[vr->type_id].bit_width;
                }
                v &= mask_for_bits(src_bits);
            } else if (ins->opcode == 2u) { // SExt
                uint32_t src_bits = 64u;
                if (const AirValueRef *vr = mod.lookup_value(&fn, ins->operands[0]);
                    vr && vr->type_id < mod.types.size() && mod.types[vr->type_id].kind == TypeKind::Integer) {
                    src_bits = mod.types[vr->type_id].bit_width;
                }
                v = static_cast<uint64_t>(sext_bits(v, src_bits));
            }
            out = v & mask_for_bits(dst_bits);
            return true;
        }
        if (ins->kind == InstKind::BinOp && ins->operands.size() >= 2u) {
            uint64_t a = 0, b = 0;
            if (!eval_mtl_sizeas_val(mod, fn, ins->operands[0], a, depth + 1) ||
                !eval_mtl_sizeas_val(mod, fn, ins->operands[1], b, depth + 1)) {
                return false;
            }
            switch (ins->opcode) {
                case 0u: out = a + b; return true;
                case 1u: out = a - b; return true;
                case 2u: out = a * b; return true;
                case 3u: out = b ? (a / b) : 0u; return true;
                case 4u: out = b ? static_cast<uint64_t>(static_cast<int64_t>(a) / static_cast<int64_t>(b)) : 0u; return true;
                case 5u: out = b ? (a % b) : 0u; return true;
                case 6u: out = b ? static_cast<uint64_t>(static_cast<int64_t>(a) % static_cast<int64_t>(b)) : 0u; return true;
                case 7u: out = a << (b & 63u); return true;
                case 8u: out = a >> (b & 63u); return true;
                case 9u: out = static_cast<uint64_t>(static_cast<int64_t>(a) >> (b & 63u)); return true;
                case 10u: out = a & b; return true;
                case 11u: out = a | b; return true;
                case 12u: out = a ^ b; return true;
                default: return false;
            }
        }
        if (ins->kind == InstKind::Call) {
            const AirFunction *callee = mod.lookup_function(ins->callee_val_id);
            if (!callee) return false;
            if (starts_with(callee->name, "air.get_simdgroup_size")) {
                out = 32u;
                return true;
            }
            if (starts_with(callee->name, "air.get_descriptor_size_tensor")) {
                // Private inline tensor metadata is stored in compiler-tracked M4PrivateTensorSlot.
                out = 4u;
                return true;
            }
            if (starts_with(callee->name, "__tensorops_impl_matmul2d_op_cooperative_tensor_data_size") ||
                starts_with(callee->name, "__tensorops_impl_matmul2d_op_cooperative_destination_data_size")) {
                const bool has_op = !contains(callee->name, "_cooperative_destination_");
                const size_t base = has_op ? 1u : 0u;
                if (ins->operands.size() < base + 11u) return false;
                uint64_t op_idx = 2u;
                if (has_op && !eval_mtl_sizeas_val(mod, fn, ins->operands[0], op_idx, depth + 1)) return false;
                uint64_t m_v = 0, n_v = 0, k_v = 0, ldt = 0, rdt = 0, ddt = 0, thr = 0;
                if (!eval_mtl_sizeas_val(mod, fn, ins->operands[base + 0u], m_v, depth + 1) ||
                    !eval_mtl_sizeas_val(mod, fn, ins->operands[base + 1u], n_v, depth + 1) ||
                    !eval_mtl_sizeas_val(mod, fn, ins->operands[base + 2u], k_v, depth + 1) ||
                    !eval_mtl_sizeas_val(mod, fn, ins->operands[base + 7u], ldt, depth + 1) ||
                    !eval_mtl_sizeas_val(mod, fn, ins->operands[base + 8u], rdt, depth + 1) ||
                    !eval_mtl_sizeas_val(mod, fn, ins->operands[base + 9u], ddt, depth + 1) ||
                    !eval_mtl_sizeas_val(mod, fn, ins->operands[base + 10u], thr, depth + 1)) {
                    return false;
                }
                const uint64_t m = m_v & 0xFFFFFFFFULL;
                const uint64_t n = n_v & 0xFFFFFFFFULL;
                const int64_t ks = static_cast<int32_t>(k_v & 0xFFFFFFFFULL);
                const uint64_t k = (ks > 0) ? static_cast<uint64_t>(ks) : 1u;
                const uint64_t rows = (op_idx == 1u) ? k : m;
                const uint64_t cols = (op_idx == 0u) ? k : n;
                const uint64_t dt_code = (op_idx == 0u) ? ldt : ((op_idx == 1u) ? rdt : ddt);
                const uint64_t eb = m4_dt_bytes(m4_dt_from_ops_code(dt_code));
                const uint64_t t = std::max<uint64_t>(1u, thr & 0xFFFFFFFFULL);
                const uint64_t elems = (rows * cols + t - 1u) / t;
                out = std::max<uint64_t>(4u, elems * eb);
                return true;
            }
            if (!callee->is_declaration && callee->blocks.size() == 1u && ins->operands.empty()) {
                for (const auto &ci : callee->blocks[0].insts) {
                    if (ci.kind == InstKind::Ret && !ci.operands.empty()) {
                        return eval_mtl_sizeas_val(mod, *callee, ci.operands[0], out, depth + 1);
                    }
                }
            }
        }
        return false;
    }

    // Direct raw scalar load/store (8/16/32/64-bit) independent of AirModule type IDs.
    nir_def *m4_load_raw_scalar(const PointerRef &ptr, uint32_t bits, uint32_t align) {
        const uint32_t eff_align = std::max(1u, align ? align : (bits / 8u));
        nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
        if (ptr.kind == PtrKind::LocalAlloca || ptr.kind == PtrKind::ConstGlobalData) {
            if (!ptr.local_var) return nir_imm_intN_t(&b_, 0, bits);
            if (ptr.local_is_scalar_or_vec) {
                nir_def *v = nir_load_var(&b_, ptr.local_var);
                if (v->num_components > 1u) v = nir_channel(&b_, v, 0);
                return (v->bit_size == bits) ? v : nir_u2uN(&b_, v, bits);
            }
            if (ptr.local_is_typed_array && ptr.local_elem_stride > 0u) {
                nir_def *idx = nir_udiv_imm(&b_, off, ptr.local_elem_stride);
                nir_deref_instr *d = nir_build_deref_array(&b_, nir_build_deref_var(&b_, ptr.local_var), idx);
                nir_def *v = nir_load_deref(&b_, d);
                if (v->num_components > 1u) v = nir_channel(&b_, v, 0);
                return (v->bit_size == bits) ? v : nir_u2uN(&b_, v, bits);
            }
            nir_def *widx = nir_ushr_imm(&b_, as_u32(off), 2);
            nir_deref_instr *d = nir_build_deref_array(&b_, nir_build_deref_var(&b_, ptr.local_var), widx);
            nir_def *w = nir_load_deref(&b_, d);
            if (bits == 32u) return w;
            if (bits == 16u) {
                nir_def *sh = nir_ishl_imm(&b_, nir_iand_imm(&b_, as_u32(off), 2), 3);
                return nir_u2u16(&b_, nir_ushr(&b_, w, sh));
            }
            if (bits == 8u) {
                nir_def *sh = nir_ishl_imm(&b_, nir_iand_imm(&b_, as_u32(off), 3), 3);
                return nir_u2u8(&b_, nir_ushr(&b_, w, sh));
            }
            nir_deref_instr *d1 = nir_build_deref_array(&b_, nir_build_deref_var(&b_, ptr.local_var),
                                                        nir_iadd_imm(&b_, widx, 1));
            nir_def *w1 = nir_load_deref(&b_, d1);
            return nir_pack_64_2x32_split(&b_, w, w1);
        }
        if (ptr.kind == PtrKind::GlobalAddr) {
            nir_def *addr = effective_global_va(ptr);
            struct _nir_load_global_indices gidx{};
            if (ptr.is_constant_space) {
                gidx.access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
            }
            gidx.align_mul = eff_align;
            gidx.align_offset = 0;
            if (bits == 64u) {
                nir_def *pair = _nir_build_load_global(&b_, 2, 32, addr, gidx);
                return nir_pack_64_2x32(&b_, pair);
            }
            return _nir_build_load_global(&b_, 1, bits, addr, gidx);
        }
        if (ptr.kind == PtrKind::DeviceBuffer) {
            if (bits == 8u && entry_.stage == AirStage::Compute && opts_.bindless &&
                !ptr.is_promoted_tp_argbuf && !ptr.is_promoted_lsu_ssbo &&
                can_materialize_buffer_va(ptr)) {
                if (nir_def *addr = materialize_buffer_va(ptr)) {
                    struct _nir_load_global_indices gidx{};
                    gidx.align_mul = 1u;
                    gidx.align_offset = 0;
                    return _nir_build_load_global(&b_, 1, 8, addr, gidx);
                }
            }
            nir_def *buf = opts_.bindless
                               ? make_bindless_handle(stage_desc_set(), ptr.desc_slot)
                               : nir_imm_int(&b_, static_cast<int>(ptr.metal_index));
            struct _nir_load_ssbo_indices idx{};
            if (!(ptr.access & NM_AIR_ACCESS_WRITE)) idx.access = ACCESS_NON_WRITEABLE;
            idx.align_mul = eff_align;
            idx.align_offset = 0;
            if (bits == 64u) {
                nir_def *pair = _nir_build_load_ssbo(&b_, 2, 32, buf, as_u32(off), idx);
                return nir_pack_64_2x32(&b_, pair);
            }
            return _nir_build_load_ssbo(&b_, 1, bits, buf, as_u32(off), idx);
        }
        if (ptr.kind == PtrKind::ConstantBuffer || ptr.kind == PtrKind::ArgumentBuffer) {
            nir_def *buf = (opts_.bindless && !ptr.is_direct_st6_ubo)
                               ? make_bindless_handle(stage_desc_set(), ptr.desc_slot)
                               : nir_imm_int(&b_, static_cast<int>(ptr.is_direct_st6_ubo ? ptr.desc_slot : ptr.metal_index));
            struct _nir_load_ubo_indices idx{};
            idx.align_mul = std::max(4u, eff_align);
            idx.align_offset = 0;
            idx.range_base = 0;
            idx.range = ~0u;
            if (bits == 64u) {
                nir_def *pair = _nir_build_load_ubo(&b_, 2, 32, buf, as_u32(off), idx);
                return nir_pack_64_2x32(&b_, pair);
            }
            if (bits == 32u) {
                return _nir_build_load_ubo(&b_, 1, 32, buf, as_u32(off), idx);
            }
            nir_def *a4 = nir_iand_imm(&b_, as_u32(off), ~3u);
            nir_def *w = _nir_build_load_ubo(&b_, 1, 32, buf, a4, idx);
            nir_def *sh = nir_ishl_imm(&b_, nir_iand_imm(&b_, as_u32(off), 3u), 3u);
            nir_def *s = nir_ushr(&b_, w, sh);
            return (bits == 16u) ? nir_u2u16(&b_, s) : nir_u2u8(&b_, s);
        }
        if (ptr.kind == PtrKind::ThreadgroupBuffer) {
            nir_def *sh_off = threadgroup_offset(ptr, as_u32(off));
            struct _nir_load_shared_indices idx{};
            idx.base = 0;
            idx.align_mul = eff_align;
            idx.align_offset = 0;
            if (bits == 64u) {
                nir_def *pair = _nir_build_load_shared(&b_, 2, 32, sh_off, idx);
                return nir_pack_64_2x32(&b_, pair);
            }
            return _nir_build_load_shared(&b_, 1, bits, sh_off, idx);
        }
        if (ptr.kind == PtrKind::Selected && ptr.sel_cond && ptr.sel_true && ptr.sel_false) {
            nir_variable *res_var = create_temp_var(
                bits == 64u ? glsl_uint64_t_type()
                            : (bits == 32u ? glsl_uint_type()
                                           : (bits == 16u ? glsl_uint16_t_type() : glsl_uint8_t_type())),
                "m4_sel_ld");
            PointerRef tp = *ptr.sel_true;
            PointerRef fp = *ptr.sel_false;
            if (ptr.byte_offset) {
                tp = offset_ptr_bytes(tp, ptr.byte_offset);
                fp = offset_ptr_bytes(fp, ptr.byte_offset);
            }
            ++dynamic_cf_depth_;
            nir_if *nif = nir_push_if(&b_, ptr.sel_cond);
            nir_store_var(&b_, res_var, m4_load_raw_scalar(tp, bits, align), 1u);
            nir_push_else(&b_, nif);
            nir_store_var(&b_, res_var, m4_load_raw_scalar(fp, bits, align), 1u);
            nir_pop_if(&b_, nif);
            --dynamic_cf_depth_;
            return nir_load_var(&b_, res_var);
        }
        return nir_imm_intN_t(&b_, 0, bits);
    }

    void m4_store_raw_scalar(const PointerRef &ptr, nir_def *val, uint32_t bits, uint32_t align) {
        const uint32_t eff_align = std::max(1u, align ? align : (bits / 8u));
        nir_def *off = ptr.byte_offset ? ptr.byte_offset : nir_imm_int(&b_, 0);
        nir_def *sv = (val->bit_size == bits) ? val : nir_u2uN(&b_, val, bits);
        if (ptr.kind == PtrKind::LocalAlloca) {
            if (!ptr.local_var) return;
            if (ptr.local_is_scalar_or_vec) {
                nir_store_var(&b_, ptr.local_var, sv, 1u);
                return;
            }
            if (ptr.local_is_typed_array && ptr.local_elem_stride > 0u) {
                nir_def *idx = nir_udiv_imm(&b_, as_u32(off), ptr.local_elem_stride);
                nir_deref_instr *d = nir_build_deref_array(&b_, nir_build_deref_var(&b_, ptr.local_var), idx);
                nir_store_deref(&b_, d, sv, 1u);
                return;
            }
            nir_def *widx = nir_ushr_imm(&b_, as_u32(off), 2);
            nir_deref_instr *d = nir_build_deref_array(&b_, nir_build_deref_var(&b_, ptr.local_var), widx);
            if (bits == 32u) {
                nir_store_deref(&b_, d, sv, 1u);
            } else if (bits == 16u) {
                nir_def *cur = nir_load_deref(&b_, d);
                nir_def *sh = nir_ishl_imm(&b_, nir_iand_imm(&b_, as_u32(off), 2), 3);
                nir_def *mask = nir_inot(&b_, nir_ishl(&b_, nir_imm_int(&b_, 0xFFFF), sh));
                nir_def *upd = nir_ior(&b_, nir_iand(&b_, cur, mask), nir_ishl(&b_, nir_u2u32(&b_, sv), sh));
                nir_store_deref(&b_, d, upd, 1u);
            } else if (bits == 8u) {
                nir_def *cur = nir_load_deref(&b_, d);
                nir_def *sh = nir_ishl_imm(&b_, nir_iand_imm(&b_, as_u32(off), 3), 3);
                nir_def *mask = nir_inot(&b_, nir_ishl(&b_, nir_imm_int(&b_, 0xFF), sh));
                nir_def *upd = nir_ior(&b_, nir_iand(&b_, cur, mask),
                                       nir_ishl(&b_, nir_iand_imm(&b_, nir_u2u32(&b_, sv), 0xFF), sh));
                nir_store_deref(&b_, d, upd, 1u);
            } else {
                nir_store_deref(&b_, d, nir_unpack_64_2x32_split_x(&b_, sv), 1u);
                nir_deref_instr *d1 = nir_build_deref_array(&b_, nir_build_deref_var(&b_, ptr.local_var),
                                                            nir_iadd_imm(&b_, widx, 1));
                nir_store_deref(&b_, d1, nir_unpack_64_2x32_split_y(&b_, sv), 1u);
            }
            return;
        }
        if (ptr.kind == PtrKind::GlobalAddr) {
            nir_def *addr = effective_global_va(ptr);
            struct _nir_store_global_indices gidx{};
            gidx.align_mul = eff_align;
            gidx.align_offset = 0;
            if (bits == 64u) {
                gidx.write_mask = 3u;
                _nir_build_store_global(&b_, nir_unpack_64_2x32(&b_, sv), addr, gidx);
            } else {
                gidx.write_mask = 1u;
                _nir_build_store_global(&b_, sv, addr, gidx);
            }
            return;
        }
        if (ptr.kind == PtrKind::DeviceBuffer) {
            if (bits < 16u && entry_.stage == AirStage::Compute && opts_.bindless &&
                !ptr.is_promoted_tp_argbuf && !ptr.is_promoted_lsu_ssbo &&
                can_materialize_buffer_va(ptr)) {
                if (nir_def *addr = materialize_buffer_va(ptr)) {
                    struct _nir_store_global_indices gidx{};
                    gidx.write_mask = 1u;
                    gidx.align_mul = 1u;
                    gidx.align_offset = 0;
                    _nir_build_store_global(&b_, sv, addr, gidx);
                    return;
                }
            }
            nir_def *buf = opts_.bindless
                               ? make_bindless_handle(stage_desc_set(), ptr.desc_slot)
                               : nir_imm_int(&b_, static_cast<int>(ptr.metal_index));
            struct _nir_store_ssbo_indices idx{};
            idx.align_mul = eff_align;
            idx.align_offset = 0;
            if (bits == 64u) {
                idx.write_mask = 3u;
                _nir_build_store_ssbo(&b_, nir_unpack_64_2x32(&b_, sv), buf, as_u32(off), idx);
            } else {
                idx.write_mask = 1u;
                _nir_build_store_ssbo(&b_, sv, buf, as_u32(off), idx);
            }
            return;
        }
        if (ptr.kind == PtrKind::ThreadgroupBuffer) {
            nir_def *sh_off = threadgroup_offset(ptr, as_u32(off));
            struct _nir_store_shared_indices idx{};
            idx.base = 0;
            idx.align_mul = eff_align;
            idx.align_offset = 0;
            if (bits == 64u) {
                idx.write_mask = 3u;
                _nir_build_store_shared(&b_, nir_unpack_64_2x32(&b_, sv), sh_off, idx);
            } else {
                idx.write_mask = 1u;
                _nir_build_store_shared(&b_, sv, sh_off, idx);
            }
            return;
        }
        if (ptr.kind == PtrKind::Selected && ptr.sel_cond && ptr.sel_true && ptr.sel_false) {
            PointerRef tp = *ptr.sel_true;
            PointerRef fp = *ptr.sel_false;
            if (ptr.byte_offset) {
                tp = offset_ptr_bytes(tp, ptr.byte_offset);
                fp = offset_ptr_bytes(fp, ptr.byte_offset);
            }
            ++dynamic_cf_depth_;
            nir_if *nif = nir_push_if(&b_, ptr.sel_cond);
            m4_store_raw_scalar(tp, sv, bits, align);
            nir_push_else(&b_, nif);
            m4_store_raw_scalar(fp, sv, bits, align);
            nir_pop_if(&b_, nif);
            --dynamic_cf_depth_;
        }
    }

    nir_def *m4_load_elem_as_acc(const PointerRef &ptr, M4MatMulDt dt, bool int_acc) {
        const uint32_t eb = m4_dt_bytes(dt);
        nir_def *raw = m4_load_raw_scalar(ptr, eb * 8u, eb);
        if (int_acc) {
            switch (dt) {
                case M4MatMulDt::I8: return nir_i2i32(&b_, raw);
                case M4MatMulDt::U8: return nir_u2u32(&b_, raw);
                case M4MatMulDt::I32:
                case M4MatMulDt::U32: return raw;
                case M4MatMulDt::F16: return nir_f2i32(&b_, nir_f2f32(&b_, raw));
                case M4MatMulDt::BF16: return nir_f2i32(&b_, bf16_to_f32(raw));
                case M4MatMulDt::F32: return nir_f2i32(&b_, raw);
            }
        }
        switch (dt) {
            case M4MatMulDt::F32: return raw;
            case M4MatMulDt::F16: return nir_f2f32(&b_, raw);
            case M4MatMulDt::BF16: return bf16_to_f32(raw);
            case M4MatMulDt::I8: return nir_i2f32(&b_, nir_i2i32(&b_, raw));
            case M4MatMulDt::U8: return nir_u2f32(&b_, nir_u2u32(&b_, raw));
            case M4MatMulDt::I32: return nir_i2f32(&b_, raw);
            case M4MatMulDt::U32: return nir_u2f32(&b_, raw);
        }
        return raw;
    }

    void m4_store_acc_as_elem(const PointerRef &ptr, nir_def *acc, M4MatMulDt dt, bool int_acc) {
        const uint32_t eb = m4_dt_bytes(dt);
        nir_def *out_v = acc;
        if (int_acc) {
            switch (dt) {
                case M4MatMulDt::I8:
                case M4MatMulDt::U8: out_v = nir_u2u8(&b_, acc); break;
                case M4MatMulDt::I32:
                case M4MatMulDt::U32: out_v = acc; break;
                case M4MatMulDt::F32: out_v = nir_i2f32(&b_, acc); break;
                case M4MatMulDt::F16: out_v = nir_f2f16(&b_, nir_i2f32(&b_, acc)); break;
                case M4MatMulDt::BF16: out_v = f32_to_bf16(nir_i2f32(&b_, acc)); break;
            }
        } else {
            switch (dt) {
                case M4MatMulDt::F32: out_v = acc; break;
                case M4MatMulDt::F16: out_v = nir_f2f16(&b_, acc); break;
                case M4MatMulDt::BF16: out_v = f32_to_bf16(acc); break;
                case M4MatMulDt::I8: out_v = nir_i2i8(&b_, nir_f2i32(&b_, acc)); break;
                case M4MatMulDt::U8: out_v = nir_u2u8(&b_, nir_f2u32(&b_, acc)); break;
                case M4MatMulDt::I32: out_v = nir_f2i32(&b_, acc); break;
                case M4MatMulDt::U32: out_v = nir_f2u32(&b_, acc); break;
            }
        }
        m4_store_raw_scalar(ptr, out_v, eb * 8u, eb);
    }

    void m4_ensure_priv_tensor_vars(M4PrivateTensorSlot &slot, uint32_t rank) {
        const uint32_t r = std::min(rank, kM4MaxTensorRank);
        if (r > slot.rank) slot.rank = r;
        for (uint32_t d = 0; d < r; ++d) {
            if (!slot.ext_vars[d]) slot.ext_vars[d] = create_temp_var(glsl_uint_type(), "m4_pt_ext");
            if (!slot.str_vars[d]) slot.str_vars[d] = create_temp_var(glsl_uint_type(), "m4_pt_str");
        }
    }

    bool m4_copy_priv_tensor_slot(const nir_variable *dst_var, const nir_variable *src_var) {
        auto it = m4_private_tensors_.find(src_var);
        if (it == m4_private_tensors_.end()) return false;
        const M4PrivateTensorSlot &src = it->second;
        M4PrivateTensorSlot &dst = m4_private_tensors_[dst_var];
        dst.rank = src.rank;
        dst.elem_bytes = src.elem_bytes;
        dst.elem_type_code = src.elem_type_code;
        dst.is_shared = src.is_shared;
        m4_ensure_priv_tensor_vars(dst, src.rank);
        PointerRef base_p = load_local_ptr_slot(src.data_ptr_slot, 0u);
        if (!store_local_ptr_slot(dst.data_ptr_slot, base_p, nullptr)) return false;
        for (uint32_t d = 0; d < src.rank; ++d) {
            nir_store_var(&b_, dst.ext_vars[d], nir_load_var(&b_, src.ext_vars[d]), 1u);
            nir_store_var(&b_, dst.str_vars[d], nir_load_var(&b_, src.str_vars[d]), 1u);
        }
        return true;
    }

    struct M4TensorView {
        PointerRef base_ptr;
        nir_def *ext[2] = {};
        nir_def *str[2] = {}; // 64-bit if GlobalAddr else 32-bit
        nir_def *off[2] = {}; // 32-bit signed origin offset (tensor_offset)
        uint32_t rank = 2u;
        uint32_t elem_bytes = 4u;
        bool is_global_va = false;
    };

    bool m4_resolve_tensor_view(const AirVal &tensor_arg,
                                uint64_t desc_type,
                                uint32_t rank,
                                uint32_t elem_bytes,
                                M4TensorView &out) {
        out = M4TensorView{};
        out.rank = std::max(1u, std::min(rank, 2u));
        out.elem_bytes = std::max(1u, elem_bytes);
        if (!tensor_arg.is_ptr) {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "matmul2d tensor argument is not a pointer");
        }
        if (desc_type == 2u) {
            // tensor_inline -> compiler-tracked M4PrivateTensorSlot
            if (tensor_arg.ptr.kind != PtrKind::LocalAlloca || !tensor_arg.ptr.local_var) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "matmul2d tensor_inline must reference LocalAlloca");
            }
            auto it = m4_private_tensors_.find(tensor_arg.ptr.local_var);
            if (it == m4_private_tensors_.end()) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "matmul2d tensor_inline was never initialized");
            }
            const M4PrivateTensorSlot &slot = it->second;
            out.base_ptr = load_local_ptr_slot(slot.data_ptr_slot, 0u);
            out.is_global_va = (out.base_ptr.kind == PtrKind::GlobalAddr);
            for (uint32_t d = 0; d < out.rank; ++d) {
                out.ext[d] = (d < slot.rank && slot.ext_vars[d]) ? nir_load_var(&b_, slot.ext_vars[d])
                                                                 : nir_imm_int(&b_, 1);
                nir_def *s32 = (d < slot.rank && slot.str_vars[d]) ? nir_load_var(&b_, slot.str_vars[d])
                                                                   : nir_imm_int(&b_, 1);
                out.str[d] = out.is_global_va ? nir_u2u64(&b_, s32) : s32;
                out.off[d] = nir_imm_int(&b_, 0);
            }
            return true;
        }
        if (desc_type == 0u || desc_type == 1u) {
            // tensor_handle (0): ptr to LocalAlloca holding ptr(as1, _tensor_t) at +0 (or direct handle ptr)
            // tensor_offset (1): ptr to LocalAlloca holding { i32 off[rank], pad, ptr(as1, _tensor_t) }
            PointerRef desc_ptr{};
            if (desc_type == 0u) {
                out.off[0] = nir_imm_int(&b_, 0);
                out.off[1] = nir_imm_int(&b_, 0);
                if (tensor_arg.ptr.kind == PtrKind::LocalAlloca && tensor_arg.ptr.local_var) {
                    uint64_t bo = 0u;
                    if (tensor_arg.ptr.byte_offset) eval_const_u64(tensor_arg.ptr.byte_offset, bo);
                    auto ait = local_alloca_ptrs_.find(tensor_arg.ptr.local_var);
                    if (ait == local_alloca_ptrs_.end() || ait->second.find(bo) == ait->second.end()) {
                        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "matmul2d tensor_handle pointer slot missing");
                    }
                    desc_ptr = load_local_ptr_slot(ait->second.at(bo), 0u);
                } else {
                    desc_ptr = tensor_arg.ptr;
                }
            } else {
                if (tensor_arg.ptr.kind != PtrKind::LocalAlloca || !tensor_arg.ptr.local_var) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "matmul2d tensor_offset must reference LocalAlloca");
                }
                for (uint32_t d = 0; d < out.rank; ++d) {
                    out.off[d] = m4_load_raw_scalar(
                        offset_ptr_bytes(tensor_arg.ptr, nir_imm_int(&b_, static_cast<int>(d * 4u))), 32u, 4u);
                }
                uint64_t bo = 0u;
                if (tensor_arg.ptr.byte_offset) eval_const_u64(tensor_arg.ptr.byte_offset, bo);
                const uint64_t handle_off = bo + ((static_cast<uint64_t>(out.rank) * 4u + 7u) & ~7ULL);
                auto ait = local_alloca_ptrs_.find(tensor_arg.ptr.local_var);
                if (ait == local_alloca_ptrs_.end()) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "matmul2d tensor_offset pointer slot map missing");
                }
                auto sit = ait->second.find(handle_off);
                if (sit == ait->second.end() && ait->second.size() == 1u) {
                    sit = ait->second.begin();
                }
                if (sit == ait->second.end()) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "matmul2d tensor_offset handle slot missing");
                }
                desc_ptr = load_local_ptr_slot(sit->second, 0u);
            }
            // Read NMV2TensorGpuDesc: +0 data_va (u64), +32 extents[d] (u64), +160 strides[d] (u64)
            nir_def *data_va = m4_load_raw_scalar(desc_ptr, 64u, 8u);
            out.base_ptr = PointerRef{};
            out.base_ptr.kind = PtrKind::GlobalAddr;
            out.base_ptr.global_va = data_va;
            out.base_ptr.byte_offset = nir_imm_int(&b_, 0);
            out.base_ptr.access = NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE;
            out.is_global_va = true;
            for (uint32_t d = 0; d < out.rank; ++d) {
                nir_def *raw_ext = m4_load_raw_scalar(
                    offset_ptr_bytes(desc_ptr, nir_imm_int(&b_, static_cast<int>(32u + d * 8u))), 32u, 4u);
                out.str[d] = m4_load_raw_scalar(
                    offset_ptr_bytes(desc_ptr, nir_imm_int(&b_, static_cast<int>(160u + d * 8u))), 64u, 8u);
                if (desc_type == 1u) {
                    nir_def *rem = nir_bcsel(&b_, nir_ilt(&b_, out.off[d], raw_ext),
                                             nir_isub(&b_, raw_ext, out.off[d]),
                                             nir_imm_int(&b_, 0));
                    out.ext[d] = rem;
                } else {
                    out.ext[d] = raw_ext;
                }
            }
            return true;
        }
        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported matmul2d tensor descriptor type");
    }

    PointerRef m4_tensor_view_elem_ptr(const M4TensorView &v, nir_def *c0, nir_def *c1) {
        nir_def *x = v.off[0] ? nir_iadd(&b_, as_u32(c0), as_u32(v.off[0])) : as_u32(c0);
        if (v.is_global_va) {
            nir_def *elem_off = nir_imul(&b_, nir_i2i64(&b_, x), v.str[0]);
            if (v.rank >= 2u && c1) {
                nir_def *y = v.off[1] ? nir_iadd(&b_, as_u32(c1), as_u32(v.off[1])) : as_u32(c1);
                elem_off = nir_iadd(&b_, elem_off, nir_imul(&b_, nir_i2i64(&b_, y), v.str[1]));
            }
            nir_def *boff = nir_imul_imm(&b_, elem_off, static_cast<int64_t>(v.elem_bytes));
            return offset_ptr_bytes(v.base_ptr, boff);
        }
        nir_def *elem_off = nir_imul(&b_, x, v.str[0]);
        if (v.rank >= 2u && c1) {
            nir_def *y = v.off[1] ? nir_iadd(&b_, as_u32(c1), as_u32(v.off[1])) : as_u32(c1);
            elem_off = nir_iadd(&b_, elem_off, nir_imul(&b_, y, v.str[1]));
        }
        nir_def *boff = nir_imul_imm(&b_, elem_off, static_cast<int>(v.elem_bytes));
        return offset_ptr_bytes(v.base_ptr, boff);
    }

    nir_def *m4_coop_tid(nir_def *threads_def) {
        meta_.uses_subgroups = true;
        uint64_t tc = 0;
        if (eval_const_u64(threads_def, tc)) {
            const uint32_t t = static_cast<uint32_t>(tc & 0xFFFFFFFFULL);
            if (t <= 1u) return nir_imm_int(&b_, 0);
            nir_def *lidx = nir_load_local_invocation_index(&b_);
            if ((t & (t - 1u)) == 0u) return nir_iand_imm(&b_, lidx, static_cast<int>(t - 1u));
            return nir_umod(&b_, lidx, nir_imm_int(&b_, static_cast<int>(t)));
        }
        nir_def *lidx = nir_load_local_invocation_index(&b_);
        nir_def *t = nir_umax(&b_, as_u32(threads_def), nir_imm_int(&b_, 1));
        return nir_umod(&b_, lidx, t);
    }

    nir_def *m4_coop_num_elems(nir_def *rows, nir_def *cols, nir_def *threads_def) {
        nir_def *total = nir_imul(&b_, as_u32(rows), as_u32(cols));
        nir_def *t = nir_umax(&b_, as_u32(threads_def), nir_imm_int(&b_, 1));
        return nir_udiv(&b_, nir_iadd(&b_, total, nir_iadd_imm(&b_, t, -1)), t);
    }

    void m4_coop_dims_for_op(nir_def *op_idx_def,
                             nir_def *m_def,
                             nir_def *n_def,
                             nir_def *k_def,
                             nir_def *&rows_out,
                             nir_def *&cols_out) {
        nir_def *m = as_u32(m_def);
        nir_def *n = as_u32(n_def);
        nir_def *k = nir_bcsel(&b_, nir_ilt_imm(&b_, as_u32(k_def), 1), nir_imm_int(&b_, 1), as_u32(k_def));
        uint64_t op_c = 2u;
        if (eval_const_u64(op_idx_def, op_c)) {
            if (op_c == 0u) { rows_out = m; cols_out = k; return; }
            if (op_c == 1u) { rows_out = k; cols_out = n; return; }
            rows_out = m; cols_out = n; return;
        }
        nir_def *is_l = nir_ieq_imm(&b_, as_u32(op_idx_def), 0);
        nir_def *is_r = nir_ieq_imm(&b_, as_u32(op_idx_def), 1);
        rows_out = nir_bcsel(&b_, is_r, k, m);
        cols_out = nir_bcsel(&b_, is_l, k, n);
    }

    // Parse `_dv_f16_tg_b16_f32` or `_tg_f16_dv_f16_tg_f32` suffixes from matmul2d run names.
    static bool m4_parse_run_dts(const std::string &base_name,
                                 bool is_coop,
                                 M4MatMulDt &l_dt,
                                 M4MatMulDt &r_dt,
                                 M4MatMulDt &d_dt) {
        std::vector<std::string> toks;
        size_t pos = 0;
        while (pos < base_name.size()) {
            size_t next = base_name.find('_', pos);
            if (next == std::string::npos) next = base_name.size();
            if (next > pos) toks.push_back(base_name.substr(pos, next - pos));
            pos = next + 1;
        }
        if (is_coop) {
            // ... <l_as> <l_dt> <r_as> <r_dt> <d_dt>
            if (toks.size() < 5u) return false;
            return m4_dt_from_token(toks[toks.size() - 4u], l_dt) &&
                   m4_dt_from_token(toks[toks.size() - 2u], r_dt) &&
                   m4_dt_from_token(toks[toks.size() - 1u], d_dt);
        }
        // ... <l_as> <l_dt> <r_as> <r_dt> <d_as> <d_dt>
        if (toks.size() < 6u) return false;
        return m4_dt_from_token(toks[toks.size() - 5u], l_dt) &&
               m4_dt_from_token(toks[toks.size() - 3u], r_dt) &&
               m4_dt_from_token(toks[toks.size() - 1u], d_dt);
    }

    bool m4_lower_matmul2d_run(const std::string &name,
                               const AirInst &inst,
                               const std::vector<AirVal> &args) {
        std::string core = name;
        const bool is_v3 = m4_ends_with(core, "_v3");
        const bool is_v2 = !is_v3 && m4_ends_with(core, "_v2");
        if (is_v3 || is_v2) core.resize(core.size() - 3u);

        const bool is_coop = starts_with(core, "__tensorops_impl_matmul2d_op_run_cooperative_");
        const bool is_single = starts_with(core, "__tensorops_impl_matmul2d_op_run_single_thread_");
        M4MatMulDt l_dt = M4MatMulDt::F16;
        M4MatMulDt r_dt = M4MatMulDt::F16;
        M4MatMulDt d_dt = M4MatMulDt::F32;
        if (!m4_parse_run_dts(core, is_coop, l_dt, r_dt, d_dt)) {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "cannot parse matmul2d dtypes from " + name);
        }

        const bool extended_abi = is_v2 || is_v3;
        const size_t r_idx = extended_abi ? 8u : 3u;
        const size_t d_idx = extended_abi ? 15u : 5u;
        const size_t thr_idx = is_coop ? (extended_abi ? 16u : 6u) : (extended_abi ? 19u : 7u);
        const size_t min_args = is_single ? (d_idx + 2u) : (thr_idx + 1u);
        if (args.size() < min_args || !args[0].is_ptr) {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "insufficient args for " + name);
        }

        uint64_t l_desc_type = 2u, r_desc_type = 2u, d_desc_type = 2u;
        if (!args[2].ssa || !eval_const_u64(args[2].ssa, l_desc_type)) {
            if (const AirConstant *c = cur_mod_->lookup_constant(cur_fn_, inst.operands[2]); c && c->kind == ValueKind::ConstInt)
                l_desc_type = c->int_val;
        }
        if (!args[r_idx + 1u].ssa || !eval_const_u64(args[r_idx + 1u].ssa, r_desc_type)) {
            if (const AirConstant *c = cur_mod_->lookup_constant(cur_fn_, inst.operands[r_idx + 1u]); c && c->kind == ValueKind::ConstInt)
                r_desc_type = c->int_val;
        }
        if (!is_coop) {
            if (!args[d_idx + 1u].ssa || !eval_const_u64(args[d_idx + 1u].ssa, d_desc_type)) {
                if (const AirConstant *c = cur_mod_->lookup_constant(cur_fn_, inst.operands[d_idx + 1u]); c && c->kind == ValueKind::ConstInt)
                    d_desc_type = c->int_val;
            }
        }

        // Read struct matmul2d_descriptor (20 bytes):
        //   +0 i32 m, +4 i32 n, +8 i32 k, +12 u8 trL, +13 u8 trR, +14 u8 rel, +16 i32 mode
        const PointerRef &desc_p = args[0].ptr;
        nir_def *m_def = m4_load_raw_scalar(desc_p, 32u, 4u);
        nir_def *n_def = m4_load_raw_scalar(offset_ptr_bytes(desc_p, nir_imm_int(&b_, 4)), 32u, 4u);
        nir_def *k_def = m4_load_raw_scalar(offset_ptr_bytes(desc_p, nir_imm_int(&b_, 8)), 32u, 4u);
        nir_def *tr_l_u8 = m4_load_raw_scalar(offset_ptr_bytes(desc_p, nir_imm_int(&b_, 12)), 8u, 1u);
        nir_def *tr_r_u8 = m4_load_raw_scalar(offset_ptr_bytes(desc_p, nir_imm_int(&b_, 13)), 8u, 1u);
        nir_def *mode_def = m4_load_raw_scalar(offset_ptr_bytes(desc_p, nir_imm_int(&b_, 16)), 32u, 4u);
        nir_def *tr_l = nir_ine_imm(&b_, tr_l_u8, 0);
        nir_def *tr_r = nir_ine_imm(&b_, tr_r_u8, 0);
        nir_def *is_accum = nir_ine_imm(&b_, mode_def, 0);

        nir_def *threads_def = is_single ? nir_imm_int(&b_, 1) : as_u32(args[thr_idx].ssa);
        nir_def *tid = m4_coop_tid(threads_def);
        nir_def *t_safe = nir_umax(&b_, threads_def, nir_imm_int(&b_, 1));
        nir_def *total_mn = nir_imul(&b_, m_def, n_def);
        nir_def *num_elems = m4_coop_num_elems(m_def, n_def, t_safe);

        M4TensorView view_a{}, view_b{}, view_c{};
        if (!m4_resolve_tensor_view(args[1], l_desc_type, 2u, m4_dt_bytes(l_dt), view_a)) return false;
        if (!m4_resolve_tensor_view(args[r_idx], r_desc_type, 2u, m4_dt_bytes(r_dt), view_b)) return false;
        if (!is_coop) {
            if (!m4_resolve_tensor_view(args[d_idx], d_desc_type, 2u, m4_dt_bytes(d_dt), view_c)) return false;
        } else if (!args[d_idx].is_ptr) {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "matmul2d cooperative dest is not a pointer");
        }

        // Axis convention (MPPTensorOpsMatMul2d.h): dim0 = col, dim1 = row.
        // !trL -> A[k, row] (ext0=K, ext1=M); trL -> A[row, k] (ext0=M, ext1=K)
        // !trR -> B[col, k] (ext0=N, ext1=K); trR -> B[k, col] (ext0=K, ext1=N)
        nir_def *a_k_ext = nir_bcsel(&b_, tr_l, view_a.ext[1], view_a.ext[0]);
        nir_def *a_m_ext = nir_bcsel(&b_, tr_l, view_a.ext[0], view_a.ext[1]);
        nir_def *b_k_ext = nir_bcsel(&b_, tr_r, view_b.ext[0], view_b.ext[1]);
        nir_def *b_n_ext = nir_bcsel(&b_, tr_r, view_b.ext[1], view_b.ext[0]);
        nir_def *min_k = nir_umin(&b_, a_k_ext, b_k_ext);
        nir_def *k_is_dyn = nir_ior(&b_, nir_ilt_imm(&b_, k_def, 0), nir_ieq_imm(&b_, k_def, 0x7FFFFFFF));
        nir_def *eff_k = nir_bcsel(&b_, k_is_dyn, min_k, nir_umin(&b_, k_def, min_k));

        const bool int_acc = m4_dt_is_int(d_dt) && m4_dt_is_int(l_dt) && m4_dt_is_int(r_dt);
        const uint32_t d_eb = m4_dt_bytes(d_dt);

        nir_variable *i_var = create_temp_var(glsl_uint_type(), "m4_mm_i");
        nir_variable *k_var = create_temp_var(glsl_uint_type(), "m4_mm_k");
        nir_variable *acc_var = create_temp_var(int_acc ? glsl_int_type() : glsl_float_type(), "m4_mm_acc");
        nir_store_var(&b_, i_var, nir_imm_int(&b_, 0), 1u);

        ++dynamic_cf_depth_;
        nir_loop *outer = nir_push_loop(&b_);
        nir_def *iv = nir_load_var(&b_, i_var);
        nir_if *o_brk = nir_push_if(&b_, nir_uge(&b_, iv, num_elems));
        nir_jump(&b_, nir_jump_break);
        nir_pop_if(&b_, o_brk);

        nir_def *lin = nir_iadd(&b_, nir_imul(&b_, iv, t_safe), tid);
        nir_def *valid = nir_ult(&b_, lin, total_mn);
        nir_def *col = nir_umod(&b_, lin, n_def);
        nir_def *row = nir_udiv(&b_, lin, n_def);

        nir_def *do_elem = valid;
        if (!is_coop) {
            do_elem = nir_iand(&b_, valid,
                               nir_iand(&b_, nir_ult(&b_, col, view_c.ext[0]),
                                        nir_ult(&b_, row, view_c.ext[1])));
        }
        nir_if *if_valid = nir_push_if(&b_, do_elem);

        PointerRef dst_elem_ptr{};
        if (is_coop) {
            dst_elem_ptr = offset_ptr_bytes(args[d_idx].ptr, nir_imul_imm(&b_, iv, static_cast<int>(d_eb)));
        } else {
            dst_elem_ptr = m4_tensor_view_elem_ptr(view_c, col, row);
        }

        nir_def *zero_acc = int_acc ? nir_imm_int(&b_, 0) : nir_imm_float(&b_, 0.0f);
        nir_store_var(&b_, acc_var, zero_acc, 1u);
        nir_if *if_acc = nir_push_if(&b_, is_accum);
        nir_store_var(&b_, acc_var, m4_load_elem_as_acc(dst_elem_ptr, d_dt, int_acc), 1u);
        nir_pop_if(&b_, if_acc);

        nir_def *in_ab = nir_iand(&b_, nir_ult(&b_, row, a_m_ext), nir_ult(&b_, col, b_n_ext));
        nir_if *if_ab = nir_push_if(&b_, in_ab);
        nir_store_var(&b_, k_var, nir_imm_int(&b_, 0), 1u);
        nir_loop *inner = nir_push_loop(&b_);
        nir_def *kv = nir_load_var(&b_, k_var);
        nir_if *k_brk = nir_push_if(&b_, nir_uge(&b_, kv, eff_k));
        nir_jump(&b_, nir_jump_break);
        nir_pop_if(&b_, k_brk);

        nir_def *a_c0 = nir_bcsel(&b_, tr_l, row, kv);
        nir_def *a_c1 = nir_bcsel(&b_, tr_l, kv, row);
        nir_def *b_c0 = nir_bcsel(&b_, tr_r, kv, col);
        nir_def *b_c1 = nir_bcsel(&b_, tr_r, col, kv);

        nir_def *av = m4_load_elem_as_acc(m4_tensor_view_elem_ptr(view_a, a_c0, a_c1), l_dt, int_acc);
        nir_def *bv = m4_load_elem_as_acc(m4_tensor_view_elem_ptr(view_b, b_c0, b_c1), r_dt, int_acc);
        nir_def *cur_acc = nir_load_var(&b_, acc_var);
        nir_def *next_acc = int_acc ? nir_iadd(&b_, cur_acc, nir_imul(&b_, av, bv))
                                    : nir_fadd(&b_, nir_fmul(&b_, av, bv), cur_acc);
        nir_store_var(&b_, acc_var, next_acc, 1u);

        nir_store_var(&b_, k_var, nir_iadd_imm(&b_, kv, 1), 1u);
        nir_pop_loop(&b_, inner);
        nir_pop_if(&b_, if_ab);

        m4_store_acc_as_elem(dst_elem_ptr, nir_load_var(&b_, acc_var), d_dt, int_acc);
        nir_pop_if(&b_, if_valid);

        nir_store_var(&b_, i_var, nir_iadd_imm(&b_, iv, 1), 1u);
        nir_pop_loop(&b_, outer);
        --dynamic_cf_depth_;
        return true;
    }

    bool lower_m4_tensor_intrinsic(const std::string &name,
                                   const AirInst &inst,
                                   const std::vector<AirVal> &args,
                                   AirVal &out) {
        // 1. air.get_descriptor_size_tensor(i16 rank, i16 elem_sz) -> i16
        if (starts_with(name, "air.get_descriptor_size_tensor")) {
            out.ssa = cast_sysval_to_type(nir_imm_int(&b_, 4), inst.type_id);
            return true;
        }

        // 2. air.get_extent_{global,private}_tensor.*(ptr, i16 rank, i16 dim, i16 plane) -> i32/i64
        if (starts_with(name, "air.get_extent_global_tensor") ||
            starts_with(name, "air.get_stride_global_tensor") ||
            starts_with(name, "air.get_stride_bytes_global_tensor")) {
            if (args.size() < 3u || !args[0].is_ptr || !args[2].ssa) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " invalid args");
            }
            const bool is_stride = contains(name, "get_stride");
            const bool is_bytes = contains(name, "get_stride_bytes");
            nir_def *dim = as_u32(args[2].ssa);
            nir_def *field_off = nir_iadd_imm(&b_, nir_ishl_imm(&b_, dim, 3), is_stride ? 160 : 32);
            nir_def *val64 = m4_load_raw_scalar(offset_ptr_bytes(args[0].ptr, field_off), 64u, 8u);
            if (is_bytes) {
                nir_def *eb = nir_u2u64(&b_, m4_load_raw_scalar(
                    offset_ptr_bytes(args[0].ptr, nir_imm_int(&b_, 16)), 32u, 4u));
                val64 = nir_imul(&b_, val64, eb);
            }
            out.ssa = cast_sysval_to_type(val64, inst.type_id);
            return true;
        }
        if (starts_with(name, "air.get_extent_private_tensor") ||
            starts_with(name, "air.get_stride_private_tensor") ||
            starts_with(name, "air.get_stride_bytes_private_tensor")) {
            if (args.size() < 3u || !args[0].is_ptr || args[0].ptr.kind != PtrKind::LocalAlloca ||
                !args[0].ptr.local_var || !args[2].ssa) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " invalid private tensor arg");
            }
            auto it = m4_private_tensors_.find(args[0].ptr.local_var);
            if (it == m4_private_tensors_.end()) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " uninitialized private tensor");
            }
            const M4PrivateTensorSlot &slot = it->second;
            const bool is_stride = contains(name, "get_stride");
            const bool is_bytes = contains(name, "get_stride_bytes");
            nir_def *dim = as_u32(args[2].ssa);
            uint64_t dc = 0;
            nir_def *val32 = nir_imm_int(&b_, 1);
            if (eval_const_u64(dim, dc)) {
                const uint32_t d = static_cast<uint32_t>(dc);
                if (d < slot.rank) {
                    nir_variable *v = is_stride ? slot.str_vars[d] : slot.ext_vars[d];
                    if (v) val32 = nir_load_var(&b_, v);
                }
            } else {
                for (uint32_t d = 0; d < slot.rank; ++d) {
                    nir_variable *v = is_stride ? slot.str_vars[d] : slot.ext_vars[d];
                    if (v) {
                        val32 = nir_bcsel(&b_, nir_ieq_imm(&b_, dim, static_cast<int>(d)),
                                          nir_load_var(&b_, v), val32);
                    }
                }
            }
            if (is_bytes) {
                val32 = nir_imul_imm(&b_, val32, static_cast<int>(slot.elem_bytes));
            }
            out.ssa = cast_sysval_to_type(val32, inst.type_id);
            return true;
        }

        // 3. air.init_strided_private_tensor.*(dstPriv, rank, dataPtr, extArr, strArr, elemTypeCode, scalePtr, scaleRank, pad)
        if (starts_with(name, "air.init_strided_private_tensor")) {
            if (args.size() < 6u || !args[0].is_ptr || args[0].ptr.kind != PtrKind::LocalAlloca ||
                !args[0].ptr.local_var || !args[2].is_ptr || !args[3].is_ptr || !args[4].is_ptr) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " invalid args");
            }
            uint64_t rank_v = 2u;
            if (!args[1].ssa || !eval_const_u64(args[1].ssa, rank_v)) {
                if (const AirConstant *c = cur_mod_->lookup_constant(cur_fn_, inst.operands[1]);
                    c && c->kind == ValueKind::ConstInt) rank_v = c->int_val;
            }
            const uint32_t rank = std::min<uint32_t>(static_cast<uint32_t>(rank_v), kM4MaxTensorRank);
            uint64_t et_code = 0u;
            if (args[5].ssa) eval_const_u64(args[5].ssa, et_code);
            else if (const AirConstant *c = cur_mod_->lookup_constant(cur_fn_, inst.operands[5]);
                     c && c->kind == ValueKind::ConstInt) et_code = c->int_val;

            M4PrivateTensorSlot &slot = m4_private_tensors_[args[0].ptr.local_var];
            slot.elem_type_code = static_cast<uint32_t>(et_code);
            slot.elem_bytes = m4_air_elem_type_bytes(et_code);
            slot.is_shared = (args[2].ptr.kind == PtrKind::ThreadgroupBuffer) || m4_ends_with(name, ".local");
            m4_ensure_priv_tensor_vars(slot, rank);
            if (!store_local_ptr_slot(slot.data_ptr_slot, args[2].ptr, nullptr)) return false;
            for (uint32_t d = 0; d < rank; ++d) {
                nir_def *ev = m4_load_raw_scalar(
                    offset_ptr_bytes(args[3].ptr, nir_imm_int(&b_, static_cast<int>(d * 4u))), 32u, 4u);
                nir_def *sv = m4_load_raw_scalar(
                    offset_ptr_bytes(args[4].ptr, nir_imm_int(&b_, static_cast<int>(d * 4u))), 32u, 4u);
                nir_store_var(&b_, slot.ext_vars[d], ev, 1u);
                nir_store_var(&b_, slot.str_vars[d], sv, 1u);
            }
            return true;
        }

        // 4. air.slice_{private,global}_tensor_private_tensor.*(dstPriv, src, rank, originsPtr, extentsPtr)
        if (starts_with(name, "air.slice_private_tensor_private_tensor") ||
            starts_with(name, "air.slice_global_tensor_private_tensor")) {
            if (args.size() < 5u || !args[0].is_ptr || args[0].ptr.kind != PtrKind::LocalAlloca ||
                !args[0].ptr.local_var || !args[1].is_ptr) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " invalid args");
            }
            const bool src_is_global = starts_with(name, "air.slice_global_tensor_");
            uint64_t rank_v = 2u;
            if (!args[2].ssa || !eval_const_u64(args[2].ssa, rank_v)) {
                if (const AirConstant *c = cur_mod_->lookup_constant(cur_fn_, inst.operands[2]);
                    c && c->kind == ValueKind::ConstInt) rank_v = c->int_val;
            }
            const uint32_t rank = std::min<uint32_t>(static_cast<uint32_t>(rank_v), kM4MaxTensorRank);
            const bool has_orig = args[3].is_ptr && args[3].ptr.kind != PtrKind::Invalid && !args[3].ptr.is_null_or_dead_const;
            const bool has_ext = args[4].is_ptr && args[4].ptr.kind != PtrKind::Invalid && !args[4].ptr.is_null_or_dead_const;

            PointerRef src_base{};
            uint32_t elem_bytes = 4u;
            uint32_t et_code = 0u;
            bool is_shared = false;
            nir_def *src_exts[kM4MaxTensorRank]{};
            nir_def *src_strs[kM4MaxTensorRank]{};

            if (src_is_global) {
                src_base.kind = PtrKind::GlobalAddr;
                src_base.global_va = m4_load_raw_scalar(args[1].ptr, 64u, 8u);
                src_base.byte_offset = nir_imm_int(&b_, 0);
                src_base.access = NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE;
                nir_def *eb_def = m4_load_raw_scalar(offset_ptr_bytes(args[1].ptr, nir_imm_int(&b_, 16)), 32u, 4u);
                uint64_t eb_c = 4u;
                if (eval_const_u64(eb_def, eb_c) && eb_c > 0u) elem_bytes = static_cast<uint32_t>(eb_c);
                for (uint32_t d = 0; d < rank; ++d) {
                    src_exts[d] = m4_load_raw_scalar(
                        offset_ptr_bytes(args[1].ptr, nir_imm_int(&b_, static_cast<int>(32u + d * 8u))), 32u, 4u);
                    src_strs[d] = m4_load_raw_scalar(
                        offset_ptr_bytes(args[1].ptr, nir_imm_int(&b_, static_cast<int>(160u + d * 8u))), 32u, 4u);
                }
            } else {
                if (args[1].ptr.kind != PtrKind::LocalAlloca || !args[1].ptr.local_var) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " src must be LocalAlloca");
                }
                auto sit = m4_private_tensors_.find(args[1].ptr.local_var);
                if (sit == m4_private_tensors_.end()) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " uninitialized src private tensor");
                }
                const M4PrivateTensorSlot &src_slot = sit->second;
                src_base = load_local_ptr_slot(src_slot.data_ptr_slot, 0u);
                elem_bytes = src_slot.elem_bytes;
                et_code = src_slot.elem_type_code;
                is_shared = src_slot.is_shared;
                for (uint32_t d = 0; d < rank; ++d) {
                    src_exts[d] = (d < src_slot.rank && src_slot.ext_vars[d]) ? nir_load_var(&b_, src_slot.ext_vars[d])
                                                                              : nir_imm_int(&b_, 1);
                    src_strs[d] = (d < src_slot.rank && src_slot.str_vars[d]) ? nir_load_var(&b_, src_slot.str_vars[d])
                                                                              : nir_imm_int(&b_, 1);
                }
            }

            nir_def *shift_elems_64 = nir_imm_int64(&b_, 0);
            nir_def *shift_elems_32 = nir_imm_int(&b_, 0);
            nir_def *dst_exts[kM4MaxTensorRank]{};
            for (uint32_t d = 0; d < rank; ++d) {
                nir_def *orig = has_orig
                                    ? m4_load_raw_scalar(
                                          offset_ptr_bytes(args[3].ptr, nir_imm_int(&b_, static_cast<int>(d * 4u))), 32u, 4u)
                                    : nir_imm_int(&b_, 0);
                nir_def *rem = nir_bcsel(&b_, nir_ilt(&b_, orig, src_exts[d]),
                                         nir_isub(&b_, src_exts[d], orig),
                                         nir_imm_int(&b_, 0));
                if (has_ext) {
                    nir_def *req = m4_load_raw_scalar(
                        offset_ptr_bytes(args[4].ptr, nir_imm_int(&b_, static_cast<int>(d * 4u))), 32u, 4u);
                    nir_def *is_dyn = nir_ior(&b_, nir_ilt_imm(&b_, req, 0), nir_ieq_imm(&b_, req, 0x7FFFFFFF));
                    dst_exts[d] = nir_bcsel(&b_, is_dyn, rem, nir_umin(&b_, rem, req));
                } else {
                    dst_exts[d] = rem;
                }
                shift_elems_64 = nir_iadd(&b_, shift_elems_64, nir_imul(&b_, nir_i2i64(&b_, orig), nir_u2u64(&b_, src_strs[d])));
                shift_elems_32 = nir_iadd(&b_, shift_elems_32, nir_imul(&b_, orig, src_strs[d]));
            }

            PointerRef dst_base = src_base;
            if (has_orig) {
                if (src_is_global) {
                    nir_def *eb64 = nir_u2u64(&b_, m4_load_raw_scalar(
                        offset_ptr_bytes(args[1].ptr, nir_imm_int(&b_, 16)), 32u, 4u));
                    dst_base = offset_ptr_bytes(dst_base, nir_imul(&b_, shift_elems_64, eb64));
                } else if (dst_base.kind == PtrKind::GlobalAddr) {
                    dst_base = offset_ptr_bytes(dst_base, nir_imul_imm(&b_, shift_elems_64, static_cast<int64_t>(elem_bytes)));
                } else {
                    dst_base = offset_ptr_bytes(dst_base, nir_imul_imm(&b_, shift_elems_32, static_cast<int>(elem_bytes)));
                }
            }

            M4PrivateTensorSlot &dst_slot = m4_private_tensors_[args[0].ptr.local_var];
            dst_slot.elem_bytes = elem_bytes;
            dst_slot.elem_type_code = et_code;
            dst_slot.is_shared = is_shared;
            m4_ensure_priv_tensor_vars(dst_slot, rank);
            if (!store_local_ptr_slot(dst_slot.data_ptr_slot, dst_base, nullptr)) return false;
            for (uint32_t d = 0; d < rank; ++d) {
                nir_store_var(&b_, dst_slot.ext_vars[d], dst_exts[d], 1u);
                nir_store_var(&b_, dst_slot.str_vars[d], src_strs[d], 1u);
            }
            return true;
        }

        // 5. air.get_data_pointer_{global,private}_tensor.{s,u}.i32.{global,local}(tensor, rank, coordsPtr, hasBounds, plane)
        if (starts_with(name, "air.get_data_pointer_global_tensor") ||
            starts_with(name, "air.get_data_pointer_private_tensor")) {
            if (args.size() < 3u || !args[0].is_ptr || !args[2].is_ptr) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " invalid args");
            }
            const bool is_global = starts_with(name, "air.get_data_pointer_global_tensor");
            const bool is_signed = contains(name, ".s.");
            uint64_t rank_v = 2u;
            if (!args[1].ssa || !eval_const_u64(args[1].ssa, rank_v)) {
                if (const AirConstant *c = cur_mod_->lookup_constant(cur_fn_, inst.operands[1]);
                    c && c->kind == ValueKind::ConstInt) rank_v = c->int_val;
            }
            const uint32_t rank = std::min<uint32_t>(static_cast<uint32_t>(rank_v), kM4MaxTensorRank);

            if (is_global) {
                nir_def *data_va = m4_load_raw_scalar(args[0].ptr, 64u, 8u);
                nir_def *elem_bytes = m4_load_raw_scalar(offset_ptr_bytes(args[0].ptr, nir_imm_int(&b_, 16)), 32u, 4u);
                nir_def *elem_off = nir_imm_int64(&b_, 0);
                for (uint32_t d = 0; d < rank; ++d) {
                    nir_def *coord = m4_load_raw_scalar(
                        offset_ptr_bytes(args[2].ptr, nir_imm_int(&b_, static_cast<int>(d * 4u))), 32u, 4u);
                    nir_def *c64 = is_signed ? nir_i2i64(&b_, coord) : nir_u2u64(&b_, coord);
                    nir_def *st64 = m4_load_raw_scalar(
                        offset_ptr_bytes(args[0].ptr, nir_imm_int(&b_, static_cast<int>(160u + d * 8u))), 64u, 8u);
                    elem_off = nir_iadd(&b_, elem_off, nir_imul(&b_, c64, st64));
                }
                nir_def *byte_off = nir_imul(&b_, elem_off, nir_u2u64(&b_, elem_bytes));
                out.is_ptr = true;
                out.ptr = PointerRef{};
                out.ptr.kind = PtrKind::GlobalAddr;
                out.ptr.global_va = nir_iadd(&b_, data_va, byte_off);
                out.ptr.byte_offset = nir_imm_int(&b_, 0);
                out.ptr.access = NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE;
                if (inst.type_id < cur_mod_->types.size() && cur_mod_->types[inst.type_id].kind == TypeKind::Pointer) {
                    out.ptr.pointee_tid = cur_mod_->types[inst.type_id].elem_type;
                }
                return true;
            }
            if (args[0].ptr.kind != PtrKind::LocalAlloca || !args[0].ptr.local_var) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " private tensor must be LocalAlloca");
            }
            auto it = m4_private_tensors_.find(args[0].ptr.local_var);
            if (it == m4_private_tensors_.end()) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " uninitialized private tensor");
            }
            const M4PrivateTensorSlot &slot = it->second;
            PointerRef base_p = load_local_ptr_slot(slot.data_ptr_slot, 0u);
            if (base_p.kind == PtrKind::GlobalAddr) {
                nir_def *elem_off = nir_imm_int64(&b_, 0);
                for (uint32_t d = 0; d < rank && d < slot.rank; ++d) {
                    nir_def *coord = m4_load_raw_scalar(
                        offset_ptr_bytes(args[2].ptr, nir_imm_int(&b_, static_cast<int>(d * 4u))), 32u, 4u);
                    nir_def *c64 = is_signed ? nir_i2i64(&b_, coord) : nir_u2u64(&b_, coord);
                    nir_def *st64 = nir_u2u64(&b_, nir_load_var(&b_, slot.str_vars[d]));
                    elem_off = nir_iadd(&b_, elem_off, nir_imul(&b_, c64, st64));
                }
                base_p = offset_ptr_bytes(base_p, nir_imul_imm(&b_, elem_off, static_cast<int64_t>(slot.elem_bytes)));
            } else {
                nir_def *elem_off = nir_imm_int(&b_, 0);
                for (uint32_t d = 0; d < rank && d < slot.rank; ++d) {
                    nir_def *coord = m4_load_raw_scalar(
                        offset_ptr_bytes(args[2].ptr, nir_imm_int(&b_, static_cast<int>(d * 4u))), 32u, 4u);
                    nir_def *st32 = nir_load_var(&b_, slot.str_vars[d]);
                    elem_off = nir_iadd(&b_, elem_off, nir_imul(&b_, coord, st32));
                }
                base_p = offset_ptr_bytes(base_p, nir_imul_imm(&b_, elem_off, static_cast<int>(slot.elem_bytes)));
            }
            out.is_ptr = true;
            out.ptr = base_p;
            if (inst.type_id < cur_mod_->types.size() && cur_mod_->types[inst.type_id].kind == TypeKind::Pointer) {
                out.ptr.pointee_tid = cur_mod_->types[inst.type_id].elem_type;
            }
            return true;
        }

        // 6. __tensorops_impl_matmul2d_op_*
        if (starts_with(name, "__tensorops_impl_matmul2d_op_")) {
            if (starts_with(name, "__tensorops_impl_matmul2d_op_run_")) {
                return m4_lower_matmul2d_run(name, inst, args);
            }

            const bool has_op = !contains(name, "_cooperative_destination_");
            const size_t base = has_op ? 1u : 0u;
            nir_def *op_idx_def = has_op ? as_u32(args[0].ssa) : nir_imm_int(&b_, 2);
            if (args.size() < base + 8u) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " too few args");
            }
            nir_def *m_def = as_u32(args[base + 0u].ssa);
            nir_def *n_def = as_u32(args[base + 1u].ssa);
            nir_def *k_def = as_u32(args[base + 2u].ssa);
            nir_def *rows = nullptr;
            nir_def *cols = nullptr;
            m4_coop_dims_for_op(op_idx_def, m_def, n_def, k_def, rows, cols);

            auto get_op_dt = [&](size_t ldt_idx, size_t rdt_idx, size_t ddt_idx) -> M4MatMulDt {
                uint64_t op_c = 2u;
                eval_const_u64(op_idx_def, op_c);
                const size_t pick = (op_c == 0u) ? ldt_idx : ((op_c == 1u) ? rdt_idx : ddt_idx);
                uint64_t code = 0x10000020ULL;
                if (pick < args.size() && args[pick].ssa) eval_const_u64(args[pick].ssa, code);
                else if (pick < inst.operands.size()) {
                    if (const AirConstant *c = cur_mod_->lookup_constant(cur_fn_, inst.operands[pick]);
                        c && c->kind == ValueKind::ConstInt) code = c->int_val;
                }
                return m4_dt_from_ops_code(code);
            };

            // 6a. cooperative_*_data_size[_v3]
            if (contains(name, "_data_size")) {
                if (args.size() < base + 11u) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " too few args");
                const uint32_t eb = m4_dt_bytes(get_op_dt(base + 7u, base + 8u, base + 9u));
                nir_def *ne = m4_coop_num_elems(rows, cols, args[base + 10u].ssa);
                nir_def *bytes = nir_umax(&b_, nir_imul_imm(&b_, ne, static_cast<int>(eb)), nir_imm_int(&b_, 4));
                out.ssa = cast_sysval_to_type(bytes, inst.type_id);
                return true;
            }

            // 6b. cooperative_*_num_elements[_v3]
            if (contains(name, "_num_elements")) {
                if (args.size() < base + 11u) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " too few args");
                nir_def *ne = m4_coop_num_elems(rows, cols, args[base + 10u].ssa);
                out.ssa = cast_sysval_to_type(ne, inst.type_id);
                return true;
            }

            // 6c. cooperative_*_init[_v3]
            if (contains(name, "_init")) {
                if (args.size() < base + 12u || !args[base + 7u].is_ptr) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " invalid args");
                }
                const uint32_t eb = m4_dt_bytes(get_op_dt(base + 8u, base + 9u, base + 10u));
                nir_def *ne = m4_coop_num_elems(rows, cols, args[base + 11u].ssa);
                nir_variable *iv = create_temp_var(glsl_uint_type(), "m4_ci_i");
                nir_store_var(&b_, iv, nir_imm_int(&b_, 0), 1u);
                ++dynamic_cf_depth_;
                nir_loop *lp = nir_push_loop(&b_);
                nir_def *i = nir_load_var(&b_, iv);
                nir_if *brk = nir_push_if(&b_, nir_uge(&b_, i, ne));
                nir_jump(&b_, nir_jump_break);
                nir_pop_if(&b_, brk);
                PointerRef ep = offset_ptr_bytes(args[base + 7u].ptr, nir_imul_imm(&b_, i, static_cast<int>(eb)));
                m4_store_raw_scalar(ep, nir_imm_intN_t(&b_, 0, eb * 8u), eb * 8u, eb);
                nir_store_var(&b_, iv, nir_iadd_imm(&b_, i, 1), 1u);
                nir_pop_loop(&b_, lp);
                --dynamic_cf_depth_;
                return true;
            }

            // 6d. cooperative_*_get_element_pointer[_v3]
            if (contains(name, "_get_element_pointer")) {
                if (args.size() < base + 12u || !args[base + 7u].is_ptr || !args[base + 8u].ssa) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " invalid args");
                }
                const uint32_t eb = m4_dt_bytes(get_op_dt(base + 9u, base + 10u, base + 11u));
                nir_def *idx16 = nir_iand_imm(&b_, as_u32(args[base + 8u].ssa), 0xFFFF);
                // __tensor_ops_reserved_index (0xFFFF) returns base storage pointer (+0) for run_cooperative.
                nir_def *eff_idx = nir_bcsel(&b_, nir_ieq_imm(&b_, idx16, 0xFFFF), nir_imm_int(&b_, 0), idx16);
                out.is_ptr = true;
                out.ptr = offset_ptr_bytes(args[base + 7u].ptr, nir_imul_imm(&b_, eff_idx, static_cast<int>(eb)));
                if (inst.type_id < cur_mod_->types.size() && cur_mod_->types[inst.type_id].kind == TypeKind::Pointer) {
                    out.ptr.pointee_tid = cur_mod_->types[inst.type_id].elem_type;
                }
                return true;
            }

            // 6e. cooperative_*_is_valid_element[_v3]
            if (contains(name, "_is_valid_element")) {
                if (args.size() < base + 13u || !args[base + 8u].ssa || !args[base + 12u].ssa) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " invalid args");
                }
                nir_def *idx = nir_iand_imm(&b_, as_u32(args[base + 8u].ssa), 0xFFFF);
                nir_def *t_safe = nir_umax(&b_, as_u32(args[base + 12u].ssa), nir_imm_int(&b_, 1));
                nir_def *tid = m4_coop_tid(t_safe);
                nir_def *lin = nir_iadd(&b_, nir_imul(&b_, idx, t_safe), tid);
                nir_def *valid = nir_ult(&b_, lin, nir_imul(&b_, rows, cols));
                out.ssa = cast_sysval_to_type(valid, inst.type_id);
                return true;
            }

            // 6f. cooperative_*_get_coordinate[_v3]
            if (contains(name, "_get_coordinate")) {
                if (args.size() < base + 12u || !args[base + 8u].ssa || !args[base + 9u].is_ptr ||
                    !args[base + 11u].ssa) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " invalid args");
                }
                nir_def *idx = nir_iand_imm(&b_, as_u32(args[base + 8u].ssa), 0xFFFF);
                nir_def *t_safe = nir_umax(&b_, as_u32(args[base + 11u].ssa), nir_imm_int(&b_, 1));
                nir_def *tid = m4_coop_tid(t_safe);
                nir_def *lin = nir_iadd(&b_, nir_imul(&b_, idx, t_safe), tid);
                nir_def *col = nir_umod(&b_, lin, cols);
                nir_def *row = nir_udiv(&b_, lin, cols);
                uint64_t cdt = 0x20000020ULL;
                if (args[base + 10u].ssa) eval_const_u64(args[base + 10u].ssa, cdt);
                const uint32_t cb = std::max(1u, std::min(4u, static_cast<uint32_t>((cdt & 0xFFFFu) >> 3u)));
                m4_store_raw_scalar(args[base + 9u].ptr, col, cb * 8u, cb);
                m4_store_raw_scalar(offset_ptr_bytes(args[base + 9u].ptr, nir_imm_int(&b_, static_cast<int>(cb))),
                                    row, cb * 8u, cb);
                return true;
            }

            // 6g. cooperative_*_get_element_index[_v3]
            if (contains(name, "_get_element_index")) {
                if (args.size() < base + 9u || !args[base + 8u].is_ptr) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " invalid args");
                }
                nir_def *col = m4_load_raw_scalar(args[base + 8u].ptr, 32u, 4u);
                nir_def *row = m4_load_raw_scalar(offset_ptr_bytes(args[base + 8u].ptr, nir_imm_int(&b_, 4)), 32u, 4u);
                nir_def *lin = nir_iadd(&b_, nir_imul(&b_, row, cols), col);
                nir_def *t = nir_imm_int(&b_, 32);
                nir_def *tid = m4_coop_tid(t);
                nir_def *owned = nir_ieq(&b_, nir_umod(&b_, lin, t), tid);
                nir_def *res = nir_bcsel(&b_, owned, nir_udiv(&b_, lin, t), nir_imm_int(&b_, 0xFFFF));
                out.ssa = cast_sysval_to_type(res, inst.type_id);
                return true;
            }

            // 6h. cooperative_*_store_{dv,tg}_<dt>[_v3]
            if (contains(name, "_store_")) {
                const size_t thr_idx = has_op ? (base + 13u) : (base + 12u);
                if (args.size() <= thr_idx || !args[base + 7u].is_ptr || !args[base + 8u].is_ptr || !args[thr_idx].ssa) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " invalid args");
                }
                std::string core = name;
                if (m4_ends_with(core, "_v3") || m4_ends_with(core, "_v2")) core.resize(core.size() - 3u);
                const size_t us = core.rfind('_');
                M4MatMulDt dst_dt = M4MatMulDt::F32;
                if (us == std::string::npos || !m4_dt_from_token(core.substr(us + 1u), dst_dt)) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "cannot parse store dtype from " + name);
                }
                const M4MatMulDt coop_dt = has_op ? get_op_dt(base + 10u, base + 11u, base + 12u) : dst_dt;
                uint64_t desc_type = 2u;
                if (args[base + 9u].ssa) eval_const_u64(args[base + 9u].ssa, desc_type);

                M4TensorView dst_view{};
                if (!m4_resolve_tensor_view(args[base + 8u], desc_type, 2u, m4_dt_bytes(dst_dt), dst_view)) return false;

                nir_def *t_safe = nir_umax(&b_, as_u32(args[thr_idx].ssa), nir_imm_int(&b_, 1));
                nir_def *tid = m4_coop_tid(t_safe);
                nir_def *total = nir_imul(&b_, rows, cols);
                nir_def *ne = m4_coop_num_elems(rows, cols, t_safe);
                const bool int_acc = m4_dt_is_int(coop_dt) && m4_dt_is_int(dst_dt);
                const uint32_t c_eb = m4_dt_bytes(coop_dt);

                nir_variable *iv = create_temp_var(glsl_uint_type(), "m4_st_i");
                nir_store_var(&b_, iv, nir_imm_int(&b_, 0), 1u);
                ++dynamic_cf_depth_;
                nir_loop *lp = nir_push_loop(&b_);
                nir_def *i = nir_load_var(&b_, iv);
                nir_if *brk = nir_push_if(&b_, nir_uge(&b_, i, ne));
                nir_jump(&b_, nir_jump_break);
                nir_pop_if(&b_, brk);

                nir_def *lin = nir_iadd(&b_, nir_imul(&b_, i, t_safe), tid);
                nir_def *col = nir_umod(&b_, lin, cols);
                nir_def *row = nir_udiv(&b_, lin, cols);
                nir_def *in_b = nir_iand(&b_, nir_ult(&b_, lin, total),
                                         nir_iand(&b_, nir_ult(&b_, col, dst_view.ext[0]),
                                                  nir_ult(&b_, row, dst_view.ext[1])));
                nir_if *ib = nir_push_if(&b_, in_b);
                PointerRef src_p = offset_ptr_bytes(args[base + 7u].ptr, nir_imul_imm(&b_, i, static_cast<int>(c_eb)));
                nir_def *val = m4_load_elem_as_acc(src_p, coop_dt, int_acc);
                m4_store_acc_as_elem(m4_tensor_view_elem_ptr(dst_view, col, row), val, dst_dt, int_acc);
                nir_pop_if(&b_, ib);

                nir_store_var(&b_, iv, nir_iadd_imm(&b_, i, 1), 1u);
                nir_pop_loop(&b_, lp);
                --dynamic_cf_depth_;
                return true;
            }

            // 6i. cooperative_*_load_{dv,tg}_<dt>[_v3]
            if (contains(name, "_load_")) {
                const size_t thr_idx = has_op ? (base + 14u) : (base + 13u);
                if (args.size() <= thr_idx || !args[base + 7u].is_ptr || !args[base + 8u].is_ptr || !args[thr_idx].ssa) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " invalid args");
                }
                std::string core = name;
                if (m4_ends_with(core, "_v3") || m4_ends_with(core, "_v2")) core.resize(core.size() - 3u);
                const size_t us = core.rfind('_');
                M4MatMulDt src_dt = M4MatMulDt::F32;
                if (us == std::string::npos || !m4_dt_from_token(core.substr(us + 1u), src_dt)) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "cannot parse load dtype from " + name);
                }
                const M4MatMulDt coop_dt = has_op ? get_op_dt(base + 11u, base + 12u, base + 13u) : src_dt;
                uint64_t desc_type = 2u;
                if (args[base + 9u].ssa) eval_const_u64(args[base + 9u].ssa, desc_type);
                uint64_t src_rank = 2u;
                if (args[base + 10u].ssa) eval_const_u64(args[base + 10u].ssa, src_rank);
                const uint32_t srank = (src_rank == 1u) ? 1u : 2u;

                M4TensorView src_view{};
                if (!m4_resolve_tensor_view(args[base + 8u], desc_type, srank, m4_dt_bytes(src_dt), src_view)) return false;

                nir_def *t_safe = nir_umax(&b_, as_u32(args[thr_idx].ssa), nir_imm_int(&b_, 1));
                nir_def *tid = m4_coop_tid(t_safe);
                nir_def *total = nir_imul(&b_, rows, cols);
                nir_def *ne = m4_coop_num_elems(rows, cols, t_safe);
                const bool int_acc = m4_dt_is_int(coop_dt) && m4_dt_is_int(src_dt);
                const uint32_t c_eb = m4_dt_bytes(coop_dt);

                nir_variable *iv = create_temp_var(glsl_uint_type(), "m4_ld_i");
                nir_variable *val_v = create_temp_var(int_acc ? glsl_int_type() : glsl_float_type(), "m4_ld_v");
                nir_store_var(&b_, iv, nir_imm_int(&b_, 0), 1u);
                ++dynamic_cf_depth_;
                nir_loop *lp = nir_push_loop(&b_);
                nir_def *i = nir_load_var(&b_, iv);
                nir_if *brk = nir_push_if(&b_, nir_uge(&b_, i, ne));
                nir_jump(&b_, nir_jump_break);
                nir_pop_if(&b_, brk);

                nir_def *lin = nir_iadd(&b_, nir_imul(&b_, i, t_safe), tid);
                nir_def *col = nir_umod(&b_, lin, cols);
                nir_def *row = nir_udiv(&b_, lin, cols);
                nir_def *in_src = (srank == 1u)
                                      ? nir_ult(&b_, col, src_view.ext[0])
                                      : nir_iand(&b_, nir_ult(&b_, col, src_view.ext[0]),
                                                 nir_ult(&b_, row, src_view.ext[1]));
                nir_def *valid = nir_ult(&b_, lin, total);
                nir_if *if_v = nir_push_if(&b_, valid);
                nir_store_var(&b_, val_v, int_acc ? nir_imm_int(&b_, 0) : nir_imm_float(&b_, 0.0f), 1u);
                nir_if *if_ib = nir_push_if(&b_, in_src);
                nir_store_var(&b_, val_v,
                              m4_load_elem_as_acc(m4_tensor_view_elem_ptr(src_view, col, srank == 1u ? nullptr : row),
                                                  src_dt, int_acc),
                              1u);
                nir_pop_if(&b_, if_ib);
                PointerRef dst_p = offset_ptr_bytes(args[base + 7u].ptr, nir_imul_imm(&b_, i, static_cast<int>(c_eb)));
                m4_store_acc_as_elem(dst_p, nir_load_var(&b_, val_v), coop_dt, int_acc);
                nir_pop_if(&b_, if_v);

                nir_store_var(&b_, iv, nir_iadd_imm(&b_, i, 1), 1u);
                nir_pop_loop(&b_, lp);
                --dynamic_cf_depth_;
                return true;
            }

            // 6j. cooperative_tensor_copy_construct / move_construct
            if (contains(name, "_copy_construct") || contains(name, "_move_construct")) {
                if (args.size() < base + 13u || !args[base + 7u].is_ptr || !args[base + 8u].is_ptr ||
                    !args[base + 12u].ssa) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " invalid args");
                }
                const uint32_t eb = m4_dt_bytes(get_op_dt(base + 9u, base + 10u, base + 11u));
                nir_def *ne = m4_coop_num_elems(rows, cols, args[base + 12u].ssa);
                nir_variable *iv = create_temp_var(glsl_uint_type(), "m4_cc_i");
                nir_store_var(&b_, iv, nir_imm_int(&b_, 0), 1u);
                ++dynamic_cf_depth_;
                nir_loop *lp = nir_push_loop(&b_);
                nir_def *i = nir_load_var(&b_, iv);
                nir_if *brk = nir_push_if(&b_, nir_uge(&b_, i, ne));
                nir_jump(&b_, nir_jump_break);
                nir_pop_if(&b_, brk);
                nir_def *bo = nir_imul_imm(&b_, i, static_cast<int>(eb));
                nir_def *v = m4_load_raw_scalar(offset_ptr_bytes(args[base + 8u].ptr, bo), eb * 8u, eb);
                m4_store_raw_scalar(offset_ptr_bytes(args[base + 7u].ptr, bo), v, eb * 8u, eb);
                nir_store_var(&b_, iv, nir_iadd_imm(&b_, i, 1), 1u);
                nir_pop_loop(&b_, lp);
                --dynamic_cf_depth_;
                return true;
            }

            // 6k. cooperative_tensor_is_compatible_as_input
            if (contains(name, "_is_compatible_as_input")) {
                out.ssa = cast_sysval_to_type(nir_imm_true(&b_), inst.type_id);
                return true;
            }

            // 6l. cooperative_tensor_copy(opIdx, dstDesc[7], srcDesc[7], dstPtr, srcPtr, dL,dR,dD, sL,sR,sD, threads [,ext])
            if (contains(name, "_copy")) {
                if (args.size() < 24u || !args[15].is_ptr || !args[16].is_ptr || !args[23].ssa) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " invalid args");
                }
                const M4MatMulDt dst_dt = get_op_dt(17u, 18u, 19u);
                const M4MatMulDt src_dt = get_op_dt(20u, 21u, 22u);
                const bool int_acc = m4_dt_is_int(dst_dt) && m4_dt_is_int(src_dt);
                const uint32_t d_eb = m4_dt_bytes(dst_dt);
                const uint32_t s_eb = m4_dt_bytes(src_dt);
                nir_def *ne = m4_coop_num_elems(rows, cols, args[23].ssa);
                nir_variable *iv = create_temp_var(glsl_uint_type(), "m4_cp_i");
                nir_store_var(&b_, iv, nir_imm_int(&b_, 0), 1u);
                ++dynamic_cf_depth_;
                nir_loop *lp = nir_push_loop(&b_);
                nir_def *i = nir_load_var(&b_, iv);
                nir_if *brk = nir_push_if(&b_, nir_uge(&b_, i, ne));
                nir_jump(&b_, nir_jump_break);
                nir_pop_if(&b_, brk);
                nir_def *v = m4_load_elem_as_acc(
                    offset_ptr_bytes(args[16].ptr, nir_imul_imm(&b_, i, static_cast<int>(s_eb))), src_dt, int_acc);
                m4_store_acc_as_elem(
                    offset_ptr_bytes(args[15].ptr, nir_imul_imm(&b_, i, static_cast<int>(d_eb))), v, dst_dt, int_acc);
                nir_store_var(&b_, iv, nir_iadd_imm(&b_, i, 1), 1u);
                nir_pop_loop(&b_, lp);
                --dynamic_cf_depth_;
                return true;
            }
        }

        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported Metal 4 tensor intrinsic: " + name);
    }
