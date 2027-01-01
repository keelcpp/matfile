#include "mat_mcos.hpp"

#include "keel/arena.h"
#include "keel/bits.h"
#include "keel/small_array.h"

namespace keel::matfile::detail {

namespace {

[[nodiscard]] u32 rd_u32(const u8* p, bool be) noexcept {
    return be ? read_be32(p) : read_le32(p);
}

[[nodiscard]] u64 rd_u64(const u8* p, bool be) noexcept {
    return be ? read_be64(p) : read_le64(p);
}

[[nodiscard]] bool checked_mul_sz(usize a, usize b, usize& out) noexcept {
    if (a == 0u || b == 0u) {
        out = 0u;
        return true;
    }
    if (a > Limits<usize>::kMax / b) {
        return false;
    }
    out = a * b;
    return true;
}

[[nodiscard]] MatArray clone_mat_array(const MatArray& src, Allocator* alloc, usize depth, usize max_depth) {
    MatArray dst(alloc);
    dst.kind = src.kind;
    dst.is_complex = src.is_complex;
    dst.dims.reserve(src.dims.size());
    for (usize i = 0u; i < src.dims.size(); ++i) {
        dst.dims.push_back(src.dims[i]);
    }
    if (!src.data.empty()) {
        dst.data.append(src.data.as_ref());
    }
    if (!src.imag_data.empty()) {
        dst.imag_data.append(src.imag_data.as_ref());
    }
    if (src.composite != nullptr && depth <= max_depth) {
        dst.composite = make_unique_in<MatComposite>(alloc, alloc);
        dst.composite->class_name = src.composite->class_name.clone();
        dst.composite->sparse_nzmax = src.composite->sparse_nzmax;
        if (!src.composite->sparse_ir.empty()) {
            dst.composite->sparse_ir.append(src.composite->sparse_ir.as_ref());
        }
        if (!src.composite->sparse_jc.empty()) {
            dst.composite->sparse_jc.append(src.composite->sparse_jc.as_ref());
        }
        dst.composite->field_names.reserve(src.composite->field_names.size());
        for (usize i = 0u; i < src.composite->field_names.size(); ++i) {
            dst.composite->field_names.push_back(src.composite->field_names[i].clone());
        }
        dst.composite->items.reserve(src.composite->items.size());
        for (usize i = 0u; i < src.composite->items.size(); ++i) {
            dst.composite->items.push_back(clone_mat_array(src.composite->items[i], alloc, depth + 1u, max_depth));
        }
    }
    return dst;
}

struct McosClassDef {
    String full_name;
    explicit McosClassDef(Allocator* a) noexcept : full_name(a) {}
};

struct McosObjectRec {
    u32 class_id = 0u;
    u32 save_props_id = 0u;
    u32 normal_props_id = 0u;
    u32 dep_id = 0u;
};

struct McosPropEntry {
    StringRef name{};
    u32 flags = 0u;
    u32 value_idx = 0u;
};

struct McosContext {
    const MatArray& fw_cells;
    ByteRef meta{};
    bool be = false;
    u32 version = 0u;
    Array<StringRef> strings;      // 1-based: strings[1..num_strings]
    Array<McosClassDef> classes;   // 1-based: classes[1..num_classes]
    Array<McosObjectRec> objects;  // 1-based: objects[1..num_objects]
    usize reg1_off = 0u;           // Class table
    usize reg2_off = 0u;           // Saved property blocks
    usize reg3_off = 0u;           // Object table
    usize reg4_off = 0u;           // Normal property blocks
    usize reg5_off = 0u;           // Dynamic property blocks
    bool valid = false;

    McosContext(const MatArray& cells, bool big_endian, Allocator* scratch_alloc) noexcept
        : fw_cells(cells), be(big_endian), strings(scratch_alloc), classes(scratch_alloc), objects(scratch_alloc) {}

    [[nodiscard]] StringRef str_at(u32 idx) const noexcept {
        return (idx > 0u && as<usize>(idx) < strings.size()) ? strings[as<usize>(idx)] : StringRef{};
    }

    bool parse(Allocator* scratch_alloc) {
        if (fw_cells.kind != MatClass::Cell || fw_cells.num_cells() < 2u) {
            return false;
        }
        const auto c0 = fw_cells.cell(0u);
        if (!c0.has_value() || c0->data.size() < 64u) {
            return false;
        }
        meta = c0->data.as_ref();
        version = rd_u32(meta.data(), be);
        if (version < 2u || version > 5u) {
            return false;
        }
        const u32 num_strings = rd_u32(meta.data() + 4u, be);
        if (num_strings > 2'000'000u) {
            return false;
        }

        // Determine offset table slot count (v2 has 6 or 7 u64s; v3/v4+ have 8 u64s).
        // Verify by checking that `offsets` are monotonically non-decreasing within `meta.size()`
        // and scanning `num_strings` NUL-terminated strings lands <= `offsets[0]`.
        usize num_off_slots = (version == 2u) ? 6u : 8u;
        const usize cand_slots[3] = {num_off_slots, 8u, 7u};
        usize str_start = 0u;
        u64 offs[8]{};
        bool found_layout = false;

        for (usize ci = 0u; ci < 3u; ++ci) {
            const usize slots = cand_slots[ci];
            const usize hdr_bytes = 8u + slots * 8u;
            if (hdr_bytes > meta.size()) {
                continue;
            }
            bool mono = true;
            u64 prev = as<u64>(hdr_bytes);
            for (usize s = 0u; s < slots; ++s) {
                offs[s] = rd_u64(meta.data() + 8u + s * 8u, be);
                if (offs[s] < prev || offs[s] > as<u64>(meta.size())) {
                    mono = false;
                    break;
                }
                prev = offs[s];
            }
            if (!mono) {
                continue;
            }
            // Count `num_strings` NUL-terminated strings starting at `hdr_bytes`
            usize p = hdr_bytes;
            const usize lim = as<usize>(offs[0]);
            u32 counted = 0u;
            while (counted < num_strings && p < lim) {
                while (p < lim && meta[p] != 0u) {
                    ++p;
                }
                if (p >= lim) {
                    break;
                }
                ++p; // consume '\0'
                ++counted;
            }
            // Padding up to 8-byte boundary between last string NUL and `offs[0]`
            if (counted == num_strings && p <= lim && (lim - p) <= 16u) {
                str_start = hdr_bytes;
                found_layout = true;
                break;
            }
        }

        if (!found_layout) {
            return false;
        }

        strings.resize(as<usize>(num_strings) + 1u);
        usize p = str_start;
        const usize str_lim = as<usize>(offs[0]);
        for (u32 si = 1u; si <= num_strings; ++si) {
            const usize s0 = p;
            while (p < str_lim && meta[p] != 0u) {
                ++p;
            }
            strings[as<usize>(si)] = StringRef(reinterpret_cast<const char*>(meta.data() + s0), p - s0);
            if (p < str_lim) {
                ++p;
            }
        }

        reg1_off = as<usize>(offs[0]);
        reg2_off = as<usize>(offs[1]);
        reg3_off = as<usize>(offs[2]);
        reg4_off = as<usize>(offs[3]);
        reg5_off = as<usize>(offs[4]);

        // Region 1: Class table (16 bytes per entry, index 0 is dummy)
        if (reg2_off >= reg1_off + 16u) {
            const usize n_cls_entries = (reg2_off - reg1_off) / 16u;
            classes.reserve(n_cls_entries);
            for (usize ci = 0u; ci < n_cls_entries; ++ci) {
                const u8* rec = meta.data() + reg1_off + ci * 16u;
                const u32 pkg_id = rd_u32(rec, be);
                const u32 cls_id = rd_u32(rec + 4u, be);
                McosClassDef cdef(scratch_alloc);
                const StringRef pkg = str_at(pkg_id);
                const StringRef cls = str_at(cls_id);
                if (!pkg.empty() && !cls.empty()) {
                    cdef.full_name.reserve(pkg.size() + 1u + cls.size());
                    cdef.full_name.append(pkg);
                    cdef.full_name.push_back('.');
                    cdef.full_name.append(cls);
                } else if (!cls.empty()) {
                    cdef.full_name.assign(cls);
                }
                classes.push_back(keel::move(cdef));
            }
        }

        // Region 3: Object table (24 bytes per entry, index 0 is dummy)
        if (reg4_off >= reg3_off + 24u) {
            const usize n_obj_entries = (reg4_off - reg3_off) / 24u;
            objects.resize(n_obj_entries);
            for (usize oi = 0u; oi < n_obj_entries; ++oi) {
                const u8* rec = meta.data() + reg3_off + oi * 24u;
                McosObjectRec o{};
                o.class_id = rd_u32(rec, be);
                o.save_props_id = rd_u32(rec + 12u, be);
                o.normal_props_id = rd_u32(rec + 16u, be);
                o.dep_id = rd_u32(rec + 20u, be);
                objects[oi] = o;
            }
        }

        valid = !classes.empty() && !objects.empty();
        return valid;
    }

    // Parses the variable-length property block #`block_id` (1-based) inside `[region_start .. region_end)`.
    void collect_prop_block(
        usize region_start,
        usize region_end,
        u32 block_id,
        Array<McosPropEntry>& out_props
    ) const {
        if (block_id == 0u || region_start + 8u > region_end || region_end > meta.size()) {
            return;
        }
        // Entry 0 is an empty 8-byte header (u32 count = 0 + 4B pad)
        usize cur = region_start;
        for (u32 idx = 0u; cur + 4u <= region_end; ++idx) {
            const u32 nprops = rd_u32(meta.data() + cur, be);
            if (nprops > 65536u) {
                return;
            }
            const usize raw_bytes = 4u + as<usize>(nprops) * 12u;
            const usize aligned_bytes = (raw_bytes + 7u) & ~usize{7u};
            if (cur + raw_bytes > region_end) {
                return;
            }
            if (idx == block_id) {
                for (u32 k = 0u; k < nprops; ++k) {
                    const u8* p = meta.data() + cur + 4u + as<usize>(k) * 12u;
                    const u32 name_id = rd_u32(p, be);
                    const u32 flags = rd_u32(p + 4u, be);
                    const u32 val_id = rd_u32(p + 8u, be);
                    const StringRef pname = str_at(name_id);
                    if (!pname.empty()) {
                        out_props.push_back(McosPropEntry{pname, flags, val_id});
                    }
                }
                return;
            }
            if (aligned_bytes == 0u || cur + aligned_bytes > region_end) {
                return;
            }
            cur += aligned_bytes;
        }
    }

    [[nodiscard]] MatArray materialize_prop_value(const McosPropEntry& pe, Allocator* alloc, usize depth, usize max_depth) const {
        if (pe.flags == 0u) {
            return MatArray::from_utf8(str_at(pe.value_idx), alloc);
        }
        if (pe.flags == 1u) {
            const usize cell_idx = 2u + as<usize>(pe.value_idx);
            if (const auto c = fw_cells.cell(cell_idx); c.has_value()) {
                return clone_mat_array(*c, alloc, depth + 1u, max_depth);
            }
        }
        if (pe.flags == 2u) {
            const usize cell_idx = 2u + as<usize>(pe.value_idx);
            if (const auto c = fw_cells.cell(cell_idx); c.has_value()) {
                return clone_mat_array(*c, alloc, depth + 1u, max_depth);
            }
        }
        const usize zdims[2] = {0u, 0u};
        return MatArray::make_dense(MatClass::Double, ArrayRef<usize>(zdims, 2u), false, alloc);
    }
};

[[nodiscard]] bool extract_mcos_ref_words(
    const MatArray& node,
    bool big_endian,
    Array<u32>& out_words
) {
    out_words.clear();
    if (node.kind != MatClass::Object || node.data.size() < 24u || (node.data.size() & 3u) != 0u) {
        return false;
    }
    const usize count = node.data.size() / 4u;
    const u32 w0_native = read_le32(node.data.data());
    const u32 w0_end = rd_u32(node.data.data(), big_endian);
    bool use_be = false;
    if (w0_native == kMcosRefMagic) {
        use_be = false;
    } else if (w0_end == kMcosRefMagic) {
        use_be = big_endian;
    } else {
        return false;
    }
    out_words.resize(count);
    for (usize i = 0u; i < count; ++i) {
        out_words[i] = rd_u32(node.data.data() + i * 4u, use_be);
    }
    return true;
}

void resolve_mcos_recursive(
    MatArray& node,
    const McosContext& ctx,
    SmallArray<u32, 32>& active_stack,
    usize depth,
    usize max_depth,
    Allocator* alloc
) {
    if (depth > max_depth) {
        return;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<u32> words(scratch.allocator());
    if (extract_mcos_ref_words(node, ctx.be, words)) {
        Array<usize> dims(scratch.allocator());
        if (!parse_mcos_ref_dims(words.as_ref(), 32u, dims)) {
            return;
        }
        usize numel = 1u;
        for (usize i = 0u; i < dims.size(); ++i) {
            if (!checked_mul_sz(numel, dims[i], numel)) {
                return;
            }
        }
        const usize ids_start = 2u + dims.size();
        if (words.size() < ids_start + numel + 1u) {
            return;
        }
        const u32 ref_class_id = words[ids_start + numel];

        String cls_name(alloc);
        if (node.composite != nullptr && !node.composite->class_name.empty()) {
            cls_name = node.composite->class_name.clone();
        } else if (ref_class_id > 0u && as<usize>(ref_class_id) < ctx.classes.size()) {
            cls_name = String::from(ctx.classes[as<usize>(ref_class_id)].full_name.as_ref(), alloc);
        }

        if (numel == 0u) {
            node = MatArray::make_object(cls_name.as_ref(), dims.as_ref(), {}, alloc);
            return;
        }

        // Check if ALL referenced object IDs are already on the active recursion stack (Parent back-reference cycle)
        bool all_cyclic = true;
        for (usize ei = 0u; ei < numel; ++ei) {
            const u32 oid = words[ids_start + ei];
            bool in_stack = false;
            for (usize s = 0u; s < active_stack.size(); ++s) {
                if (active_stack[s] == oid && oid != 0u) {
                    in_stack = true;
                    break;
                }
            }
            if (!in_stack) {
                all_cyclic = false;
                break;
            }
        }
        if (all_cyclic) {
            const StringRef stub_fields[1] = {"__mcos_cyclic_id"};
            MatArray stub = MatArray::make_object(cls_name.as_ref(), dims.as_ref(), ArrayRef<StringRef>(stub_fields, 1u), alloc);
            const usize d11[2] = {1u, 1u};
            for (usize ei = 0u; ei < numel; ++ei) {
                const f64 id_val = as<f64>(words[ids_start + ei]);
                *stub.field_mut(ei, 0u) = MatArray::from_f64(ArrayRef<usize>(d11, 2u), ArrayRef<f64>(&id_val, 1u), alloc);
            }
            node = keel::move(stub);
            return;
        }

        // Collect union of property names across default class struct + all instance elements
        const usize total_cells = ctx.fw_cells.num_cells();
        const usize num_real_classes = (ctx.classes.size() > 0u) ? (ctx.classes.size() - 1u) : 0u;

        Array<StringRef> union_names(scratch.allocator());
        auto add_unique_name = [&](StringRef nm) {
            if (nm.empty()) return;
            for (usize k = 0u; k < union_names.size(); ++k) {
                if (union_names[k] == nm) return;
            }
            union_names.push_back(nm);
        };

        // Class default struct lives near the tail of `FileWrapper__` (`cell[total_cells - num_real_classes - 1 + cid]` or `- num_real_classes + cid - 1`)
        const MatArray* default_struct = nullptr;
        if (ref_class_id > 0u && as<usize>(ref_class_id) <= num_real_classes && total_cells >= 2u + num_real_classes) {
            // In FileWrapper__, the last cell is region-end sentinel/empty or class defaults sit at `[total_cells - num_real_classes - 1 + cid]`
            const usize cand1 = total_cells - num_real_classes - 1u + as<usize>(ref_class_id);
            const usize cand2 = total_cells - num_real_classes + as<usize>(ref_class_id) - 1u;
            if (cand1 >= 2u && cand1 < total_cells) {
                if (const auto c = ctx.fw_cells.cell(cand1); c.has_value() && c->kind == MatClass::Struct) {
                    default_struct = &(*c);
                }
            }
            if (default_struct == nullptr && cand2 >= 2u && cand2 < total_cells) {
                if (const auto c = ctx.fw_cells.cell(cand2); c.has_value() && c->kind == MatClass::Struct) {
                    default_struct = &(*c);
                }
            }
        }
        if (default_struct != nullptr) {
            const ArrayRef<String> dfn = default_struct->field_names();
            for (usize fi = 0u; fi < dfn.size(); ++fi) {
                add_unique_name(dfn[fi].as_ref());
            }
        }

        // Gather per-element property blocks
        Array<Array<McosPropEntry>> elem_props(scratch.allocator());
        elem_props.reserve(numel);
        for (usize ei = 0u; ei < numel; ++ei) {
            Array<McosPropEntry> plist(scratch.allocator());
            const u32 oid = words[ids_start + ei];
            if (oid > 0u && as<usize>(oid) < ctx.objects.size()) {
                const McosObjectRec& orec = ctx.objects[as<usize>(oid)];
                if (cls_name.empty() && orec.class_id > 0u && as<usize>(orec.class_id) < ctx.classes.size()) {
                    cls_name = String::from(ctx.classes[as<usize>(orec.class_id)].full_name.as_ref(), alloc);
                }
                ctx.collect_prop_block(ctx.reg2_off, ctx.reg3_off, orec.save_props_id, plist);
                ctx.collect_prop_block(ctx.reg4_off, ctx.reg5_off, orec.normal_props_id, plist);
                for (usize pi = 0u; pi < plist.size(); ++pi) {
                    add_unique_name(plist[pi].name);
                }
            }
            elem_props.push_back(keel::move(plist));
        }

        MatArray resolved = MatArray::make_object(cls_name.as_ref(), dims.as_ref(), union_names.as_ref(), alloc);
        const usize stack_mark = active_stack.size();
        for (usize ei = 0u; ei < numel; ++ei) {
            const u32 oid = words[ids_start + ei];
            bool cyclic_elem = false;
            for (usize s = 0u; s < stack_mark; ++s) {
                if (active_stack[s] == oid && oid != 0u) {
                    cyclic_elem = true;
                    break;
                }
            }
            if (cyclic_elem) {
                continue;
            }
            if (oid != 0u) {
                active_stack.push_back(oid);
            }

            // 1. Seed defaults
            if (default_struct != nullptr && default_struct->numel() >= 1u) {
                for (usize fi = 0u; fi < union_names.size(); ++fi) {
                    if (const auto df = default_struct->field(union_names[fi], 0u); df.has_value()) {
                        *resolved.field_mut(ei, fi) = clone_mat_array(*df, alloc, depth + 1u, max_depth);
                    }
                }
            }
            // 2. Apply instance overrides
            const Array<McosPropEntry>& plist = elem_props[ei];
            for (usize pi = 0u; pi < plist.size(); ++pi) {
                if (const auto fidx = resolved.find_field(plist[pi].name); fidx.has_value()) {
                    *resolved.field_mut(ei, *fidx) =
                        ctx.materialize_prop_value(plist[pi], alloc, depth + 1u, max_depth);
                }
            }
            // 3. Recursively resolve nested MCOS properties for this element
            for (usize fi = 0u; fi < union_names.size(); ++fi) {
                if (auto fv = resolved.field_mut(ei, fi); fv.has_value()) {
                    resolve_mcos_recursive(*fv, ctx, active_stack, depth + 1u, max_depth, alloc);
                }
            }

            if (oid != 0u) {
                active_stack.pop_back();
            }
        }

        node = keel::move(resolved);
        return;
    }

    // Traverse composite children (Cell / Struct / already-expanded Object)
    if (node.composite != nullptr) {
        for (usize i = 0u; i < node.composite->items.size(); ++i) {
            resolve_mcos_recursive(node.composite->items[i], ctx, active_stack, depth + 1u, max_depth, alloc);
        }
    }
}

} // namespace

bool parse_mcos_ref_dims(
    ArrayRef<u32> words,
    usize max_rank,
    Array<usize>& out_dims
) {
    out_dims.clear();
    if (words.size() < 5u || words[0] != kMcosRefMagic) {
        return false;
    }
    const usize ndims = as<usize>(words[1]);
    if (ndims < 2u || ndims > max_rank || words.size() < 2u + ndims + 1u) {
        return false;
    }
    usize numel = 1u;
    out_dims.reserve(ndims);
    for (usize i = 0u; i < ndims; ++i) {
        const usize d = as<usize>(words[2u + i]);
        out_dims.push_back(d);
        if (!checked_mul_sz(numel, d, numel)) {
            out_dims.clear();
            return false;
        }
    }
    if (words.size() < 2u + ndims + numel + 1u) {
        out_dims.clear();
        return false;
    }
    return true;
}

void resolve_mcos_tree(
    MatArray& node,
    const MatArray& fw_cells,
    bool big_endian,
    usize max_depth,
    Allocator* alloc
) {
    ArenaTemp scratch = get_scratch(alloc);
    McosContext ctx(fw_cells, big_endian, scratch.allocator());
    if (!ctx.parse(scratch.allocator())) {
        return;
    }
    SmallArray<u32, 32> active_stack(scratch.allocator());
    resolve_mcos_recursive(node, ctx, active_stack, 0u, max_depth, alloc);
}

} // namespace keel::matfile::detail
