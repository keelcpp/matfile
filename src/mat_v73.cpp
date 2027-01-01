#include "keel/matfile.h"

#include "mat_mcos.hpp"

#include "keel/arena.h"
#include "keel/fs.h"
#include "keel/hdf5.h"

namespace keel::matfile::detail {

namespace {

inline constexpr u8 kHdf5Sig[8] = {0x89u, as<u8>('H'), as<u8>('D'), as<u8>('F'), 0x0Du, 0x0Au, 0x1Au, 0x0Au};
inline constexpr usize kMat73ArenaReserveBytes = (sizeof(void*) >= 8u) ? (8ULL * 1024ULL * 1024ULL) : (2ULL * 1024ULL * 1024ULL);

[[nodiscard]] inline Allocator* resolve_alloc(Allocator* alloc) noexcept {
    return alloc ? alloc : default_allocator();
}

[[nodiscard]] bool checked_mul(usize a, usize b, usize& out) noexcept {
    if (a == 0u || b == 0u) {
        out = 0u;
        return true;
    }
    if (a > Limits<usize>::kMax / b) return false;
    out = a * b;
    return true;
}

[[nodiscard]] bool has_hdf5_sig_at(ByteRef bytes, usize off) noexcept {
    if (bytes.size() < off + 8u) return false;
    for (usize i = 0u; i < 8u; ++i) {
        if (bytes[off + i] != kHdf5Sig[i]) return false;
    }
    return true;
}

// External-buffer `ReadWriteStore` so `encode_mat73` writes directly into the returned `Array<u8>`.
class DirectArrayStore final : public hdf5::ReadWriteStore {
public:
    explicit DirectArrayStore(Array<u8>& target) noexcept : m_buf(target) {}

    [[nodiscard]] u64 size() const noexcept override { return as<u64>(m_buf.size()); }

    [[nodiscard]] Result<usize> read_at(u64 offset, MutByteRef buf) const noexcept override {
        if (buf.empty() || offset >= as<u64>(m_buf.size())) return usize{0};
        const usize off = as<usize>(offset);
        const usize avail = m_buf.size() - off;
        const usize n = (buf.size() < avail) ? buf.size() : avail;
        mem_copy(buf.data(), m_buf.data() + off, n);
        return n;
    }

    [[nodiscard]] ByteRef contiguous_view() const noexcept override { return m_buf.as_ref(); }
    [[nodiscard]] bool is_writable() const noexcept override { return true; }

    [[nodiscard]] Error write_at(u64 offset, ByteRef data) noexcept override {
        if (data.empty()) return Error::ok();
        if (offset > as<u64>(Limits<usize>::kMax) - data.size()) return Error{ErrorCode::Overflow, 0};
        const usize end = as<usize>(offset) + data.size();
        if (end > m_buf.size()) m_buf.resize(end, 0u);
        mem_copy(m_buf.data() + as<usize>(offset), data.data(), data.size());
        return Error::ok();
    }

    [[nodiscard]] Error truncate(u64 new_size) noexcept override {
        if (new_size > as<u64>(Limits<usize>::kMax)) return Error{ErrorCode::Overflow, 0};
        m_buf.resize(as<usize>(new_size), 0u);
        return Error::ok();
    }

    [[nodiscard]] Error flush() noexcept override { return Error::ok(); }

private:
    Array<u8>& m_buf;
};

void stamp_mat73_userblock(MutByteRef buf512, StringRef custom_header) noexcept {
    if (buf512.size() < 512u) return;
    mem_set(buf512.data(), 0, 512u);
    const StringRef default_hdr("MATLAB 7.3 MAT-file, Platform: GLNXA64, Created by keel::matfile HDF5 schema 1.00 .");
    const StringRef src = custom_header.empty() ? default_hdr : custom_header;
    mem_set(buf512.data(), as<u8>(' '), 116u);
    const usize copy_n = (src.size() < 116u) ? src.size() : usize{116u};
    if (copy_n > 0u) mem_copy(buf512.data(), src.data(), copy_n);
    // Version 0x0200 LE at 124..125, endian 'IM' at 126..127
    buf512[124] = 0x00u;
    buf512[125] = 0x02u;
    buf512[126] = as<u8>('I');
    buf512[127] = as<u8>('M');
}

[[nodiscard]] StringRef mat_class_to_attr_name(MatClass kind) noexcept {
    switch (kind) {
        case MatClass::Double:  return "double";
        case MatClass::Single:  return "single";
        case MatClass::Int8:    return "int8";
        case MatClass::Uint8:   return "uint8";
        case MatClass::Int16:   return "int16";
        case MatClass::Uint16:  return "uint16";
        case MatClass::Int32:   return "int32";
        case MatClass::Uint32:  return "uint32";
        case MatClass::Int64:   return "int64";
        case MatClass::Uint64:  return "uint64";
        case MatClass::Logical: return "logical";
        case MatClass::Char:    return "char";
        case MatClass::Cell:    return "cell";
        case MatClass::Struct:  return "struct";
        case MatClass::Object:  return "struct";
        case MatClass::Sparse:  return "double";
    }
    return "double";
}

[[nodiscard]] Optional<MatClass> attr_name_to_mat_class(StringRef cls) noexcept {
    if (cls == "double")          return MatClass::Double;
    if (cls == "single")          return MatClass::Single;
    if (cls == "int8")            return MatClass::Int8;
    if (cls == "uint8")           return MatClass::Uint8;
    if (cls == "int16")           return MatClass::Int16;
    if (cls == "uint16")          return MatClass::Uint16;
    if (cls == "int32")           return MatClass::Int32;
    if (cls == "uint32")          return MatClass::Uint32;
    if (cls == "int64")           return MatClass::Int64;
    if (cls == "uint64")          return MatClass::Uint64;
    if (cls == "logical")         return MatClass::Logical;
    if (cls == "char")            return MatClass::Char;
    if (cls == "cell")            return MatClass::Cell;
    if (cls == "struct")          return MatClass::Struct;
    if (cls == "canonical empty") return MatClass::Double;
    return kNullOpt;
}

[[nodiscard]] hdf5::Datatype numeric_or_dense_h5_type(MatClass kind, Allocator* alloc) {
    switch (kind) {
        case MatClass::Double:  return hdf5::Datatype::float64(hdf5::Endian::Little, alloc);
        case MatClass::Single:  return hdf5::Datatype::float32(hdf5::Endian::Little, alloc);
        case MatClass::Int8:    return hdf5::Datatype::int8(alloc);
        case MatClass::Uint8:   return hdf5::Datatype::uint8(alloc);
        case MatClass::Logical: return hdf5::Datatype::uint8(alloc);
        case MatClass::Int16:   return hdf5::Datatype::int16(hdf5::Endian::Little, alloc);
        case MatClass::Uint16:  return hdf5::Datatype::uint16(hdf5::Endian::Little, alloc);
        case MatClass::Char:    return hdf5::Datatype::uint16(hdf5::Endian::Little, alloc);
        case MatClass::Int32:   return hdf5::Datatype::int32(hdf5::Endian::Little, alloc);
        case MatClass::Uint32:  return hdf5::Datatype::uint32(hdf5::Endian::Little, alloc);
        case MatClass::Int64:   return hdf5::Datatype::int64(hdf5::Endian::Little, alloc);
        case MatClass::Uint64:  return hdf5::Datatype::uint64(hdf5::Endian::Little, alloc);
        default:                return hdf5::Datatype::float64(hdf5::Endian::Little, alloc);
    }
}

[[nodiscard]] Optional<MatClass> infer_mat_class_from_h5_type(const hdf5::Datatype& dt) noexcept {
    if (dt.kind == hdf5::TypeClass::FloatingPoint) {
        return (dt.byte_size == 4u) ? Optional<MatClass>(MatClass::Single) : Optional<MatClass>(MatClass::Double);
    }
    if (dt.kind == hdf5::TypeClass::FixedPoint) {
        switch (dt.byte_size) {
            case 1u: return dt.fixed.is_signed ? Optional<MatClass>(MatClass::Int8) : Optional<MatClass>(MatClass::Uint8);
            case 2u: return dt.fixed.is_signed ? Optional<MatClass>(MatClass::Int16) : Optional<MatClass>(MatClass::Uint16);
            case 4u: return dt.fixed.is_signed ? Optional<MatClass>(MatClass::Int32) : Optional<MatClass>(MatClass::Uint32);
            case 8u: return dt.fixed.is_signed ? Optional<MatClass>(MatClass::Int64) : Optional<MatClass>(MatClass::Uint64);
            default: break;
        }
    }
    if (dt.kind == hdf5::TypeClass::Compound && dt.members.size() == 2u && dt.members[0].type) {
        return infer_mat_class_from_h5_type(*dt.members[0].type);
    }
    if (dt.kind == hdf5::TypeClass::Reference) return MatClass::Cell;
    return kNullOpt;
}

template <typename OwnerT>
[[nodiscard]] Error write_ascii_attr(OwnerT& owner, StringRef attr_name, StringRef val, Allocator* alloc) {
    const u32 sz = val.empty() ? 1u : as<u32>(val.size());
    const hdf5::Datatype dt = hdf5::Datatype::fixed_string(sz, hdf5::CharEncoding::Ascii, hdf5::StringPad::NullTerm, alloc);
    KEEL_TRY_ASSIGN(hdf5::Attribute a, owner.create_attribute(attr_name, dt, hdf5::Dataspace::scalar(alloc), {}, alloc));
    if (val.empty()) {
        const u8 z = 0u;
        return a.write_raw(ByteRef(&z, 1u));
    }
    return a.write_raw(ByteRef(reinterpret_cast<const u8*>(val.data()), val.size()));
}

template <typename OwnerT>
[[nodiscard]] Error write_u8_scalar_attr(OwnerT& owner, StringRef attr_name, u8 v, Allocator* alloc) {
    KEEL_TRY_ASSIGN(hdf5::Attribute a,
                    owner.create_attribute(attr_name, hdf5::Datatype::uint8(alloc), hdf5::Dataspace::scalar(alloc), {}, alloc));
    return a.write_raw(ByteRef(&v, 1u));
}

template <typename OwnerT>
[[nodiscard]] Error write_i32_scalar_attr(OwnerT& owner, StringRef attr_name, i32 v, Allocator* alloc) {
    KEEL_TRY_ASSIGN(hdf5::Attribute a,
                    owner.create_attribute(attr_name, hdf5::Datatype::int32(hdf5::Endian::Little, alloc),
                                           hdf5::Dataspace::scalar(alloc), {}, alloc));
    return a.write_from(hdf5::Datatype::int32(), ByteRef(reinterpret_cast<const u8*>(&v), 4u));
}

template <typename OwnerT>
[[nodiscard]] Error write_u64_scalar_attr(OwnerT& owner, StringRef attr_name, u64 v, Allocator* alloc) {
    KEEL_TRY_ASSIGN(hdf5::Attribute a,
                    owner.create_attribute(attr_name, hdf5::Datatype::uint64(hdf5::Endian::Little, alloc),
                                           hdf5::Dataspace::scalar(alloc), {}, alloc));
    return a.write_from(hdf5::Datatype::uint64(), ByteRef(reinterpret_cast<const u8*>(&v), 8u));
}

template <typename OwnerT>
[[nodiscard]] Error write_matlab_fields_attr(OwnerT& owner, ArrayRef<String> field_names, Allocator* scratch_alloc) {
    if (field_names.empty()) return Error::ok();
    const u64 nf64 = as<u64>(field_names.size());
    KEEL_TRY_ASSIGN(hdf5::Dataspace sp, hdf5::Dataspace::simple(ArrayRef<const u64>(&nf64, 1u), {}, scratch_alloc));
    hdf5::Datatype char1 =
        hdf5::Datatype::fixed_string(1u, hdf5::CharEncoding::Ascii, hdf5::StringPad::NullPad, scratch_alloc);
    const hdf5::Datatype vl_type = hdf5::Datatype::vlen_sequence(keel::move(char1), scratch_alloc);
    KEEL_TRY_ASSIGN(hdf5::Attribute a, owner.create_attribute("MATLAB_fields", vl_type, sp, {}, scratch_alloc));

    Array<ByteRef> seqs(scratch_alloc);
    seqs.reserve(field_names.size());
    for (usize i = 0u; i < field_names.size(); ++i) {
        seqs.push_back(ByteRef(reinterpret_cast<const u8*>(field_names[i].data()), field_names[i].size()));
    }
    return a.write_vlen_sequences(seqs.as_ref());
}

template <typename OwnerT>
[[nodiscard]] Optional<String> read_ascii_attr_opt(const OwnerT& owner, StringRef attr_name, Allocator* alloc) {
    if (!owner.has_attribute(attr_name)) return kNullOpt;
    auto a = owner.open_attribute(attr_name, alloc);
    if (!a.is_ok()) return kNullOpt;
    if (auto s = a->read_string_scalar(alloc); s.is_ok()) return keel::move(*s);
    if (auto raw = a->read_raw(alloc); raw.is_ok()) {
        usize len = raw->size();
        while (len > 0u && (*raw)[len - 1u] == 0u) --len;
        return String::from(StringRef(reinterpret_cast<const char*>(raw->data()), len), alloc);
    }
    return kNullOpt;
}

template <typename OwnerT>
[[nodiscard]] Optional<u64> read_u64_attr_opt(const OwnerT& owner, StringRef attr_name, Allocator* alloc) {
    if (!owner.has_attribute(attr_name)) return kNullOpt;
    auto a = owner.open_attribute(attr_name, alloc);
    if (!a.is_ok()) return kNullOpt;
    u64 v = 0u;
    if (a->read_into(hdf5::Datatype::uint64(), MutByteRef(reinterpret_cast<u8*>(&v), 8u)).is_ok()) return v;
    return kNullOpt;
}

template <typename OwnerT>
[[nodiscard]] Optional<i64> read_i64_attr_opt(const OwnerT& owner, StringRef attr_name, Allocator* alloc) {
    if (!owner.has_attribute(attr_name)) return kNullOpt;
    auto a = owner.open_attribute(attr_name, alloc);
    if (!a.is_ok()) return kNullOpt;
    i64 v = 0;
    if (a->read_into(hdf5::Datatype::int64(), MutByteRef(reinterpret_cast<u8*>(&v), 8u)).is_ok()) return v;
    return kNullOpt;
}

template <typename OwnerT>
[[nodiscard]] Result<Array<String>> read_matlab_fields_attr(const OwnerT& owner, Allocator* scratch_alloc) {
    Array<String> names(scratch_alloc);
    if (!owner.has_attribute("MATLAB_fields")) return names;
    KEEL_TRY_ASSIGN(hdf5::Attribute a, owner.open_attribute("MATLAB_fields", scratch_alloc));
    if (a.datatype().kind == hdf5::TypeClass::VarLen && !a.datatype().is_vlen_string()) {
        KEEL_TRY_ASSIGN(Array<Array<u8>> seqs, a.read_vlen_sequences(scratch_alloc));
        names.reserve(seqs.size());
        for (usize i = 0u; i < seqs.size(); ++i) {
            usize len = seqs[i].size();
            while (len > 0u && seqs[i][len - 1u] == 0u) --len;
            names.push_back(String::from(StringRef(reinterpret_cast<const char*>(seqs[i].data()), len), scratch_alloc));
        }
        return names;
    }
    if (auto strs = a.read_strings(scratch_alloc); strs.is_ok()) return keel::move(*strs);
    return names;
}

// ============================================================================
// MAT v7.3 Writer Context
// ============================================================================

struct Mat73WriteCtx {
    hdf5::File& file;
    Arena& tmp_arena;
    hdf5::Group refs_group;
    bool has_refs_group = false;
    u64 next_ref_id = 0u;
    i32 compression_level = 6;

    [[nodiscard]] Result<String> next_ref_name(Allocator* scratch_alloc) {
        if (!has_refs_group) {
            KEEL_TRY_ASSIGN(refs_group, file.create_group("/#refs#"));
            has_refs_group = true;
        }
        static constexpr char kAlpha[52] = {
            'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v','w','x','y','z',
            'A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z'};
        u64 v = next_ref_id++;
        char rev[16];
        usize n = 0u;
        do {
            rev[n++] = kAlpha[as<usize>(v % 52u)];
            v /= 52u;
        } while (v > 0u && n < 16u);
        String s(scratch_alloc);
        s.reserve(n);
        for (usize i = 0u; i < n; ++i) s.push_back(rev[n - 1u - i]);
        return s;
    }

    void configure_dcpl(hdf5::DatasetCreateProps& dcpl, ArrayRef<const u64> c_dims, usize elem_bytes,
                        Allocator* scratch_alloc) const {
        u64 numel = 1u;
        for (usize i = 0u; i < c_dims.size(); ++i) numel *= c_dims[i];
        const u64 total_bytes = numel * as<u64>(elem_bytes);
        if (compression_level <= 0 || total_bytes < 128u || c_dims.empty()) {
            dcpl.layout = hdf5::LayoutClass::Contiguous;
            return;
        }
        SmallArray<u64, 8> chunks(scratch_alloc);
        chunks.resize(c_dims.size());
        u64 budget = (elem_bytes > 0u) ? (65536u / as<u64>(elem_bytes)) : 4096u;
        if (budget == 0u) budget = 1u;
        for (usize d = c_dims.size(); d > 0u; --d) {
            const usize idx = d - 1u;
            const u64 take = (c_dims[idx] < budget) ? c_dims[idx] : budget;
            chunks[idx] = (take > 0u) ? take : 1u;
            budget = (budget / chunks[idx] > 0u) ? (budget / chunks[idx]) : 1u;
        }
        dcpl.set_chunk(chunks.as_ref());
        dcpl.filters.add_shuffle();
        dcpl.filters.add_deflate(as<u32>((compression_level > 9) ? 9 : compression_level));
    }
};

[[nodiscard]] Result<hdf5::Addr> write_mat73_node(Mat73WriteCtx& ctx, hdf5::Group& parent, StringRef link_name,
                                                  StringRef h5path_opt, const MatArray& arr, bool is_canonical_empty);

[[nodiscard]] Result<hdf5::ObjectRef> write_mat73_ref_child(Mat73WriteCtx& ctx, const MatArray* elem_opt) {
    ArenaTemp scratch = ctx.tmp_arena.begin_temp();
    KEEL_TRY_ASSIGN(String rname, ctx.next_ref_name(scratch.allocator()));
    String full_path(scratch.allocator());
    full_path.append("/#refs#/");
    full_path.append(rname.as_ref());

    if (!elem_opt) {
        MatArray empty_ph(scratch.allocator());
        KEEL_TRY_ASSIGN(hdf5::Addr addr,
                        write_mat73_node(ctx, ctx.refs_group, rname.as_ref(), full_path.as_ref(), empty_ph, true));
        return hdf5::ObjectRef{addr};
    }
    KEEL_TRY_ASSIGN(hdf5::Addr addr,
                    write_mat73_node(ctx, ctx.refs_group, rname.as_ref(), full_path.as_ref(), *elem_opt, false));
    return hdf5::ObjectRef{addr};
}

[[nodiscard]] Result<hdf5::Addr> write_mat73_empty_dataset(Mat73WriteCtx& ctx, hdf5::Group& parent, StringRef link_name,
                                                           StringRef h5path_opt, const MatArray& arr,
                                                           bool is_canonical_empty) {
    ArenaTemp scratch = ctx.tmp_arena.begin_temp();
    SmallArray<u64, 8> m_dims(scratch.allocator());
    if (arr.dims.empty()) {
        m_dims.push_back(0u);
        m_dims.push_back(0u);
    } else {
        for (usize i = 0u; i < arr.dims.size(); ++i) m_dims.push_back(as<u64>(arr.dims[i]));
        if (m_dims.size() == 1u) m_dims.push_back(1u);
    }

    const u64 rank64 = as<u64>(m_dims.size());
    KEEL_TRY_ASSIGN(hdf5::Dataspace sp, hdf5::Dataspace::simple(ArrayRef<const u64>(&rank64, 1u), {}, scratch.allocator()));
    KEEL_TRY_ASSIGN(hdf5::Dataset ds,
                    parent.create_dataset(link_name, hdf5::Datatype::uint64(hdf5::Endian::Little, scratch.allocator()), sp));
    KEEL_TRY(ds.write_all(hdf5::Datatype::uint64(),
                          ByteRef(reinterpret_cast<const u8*>(m_dims.data()), m_dims.size() * 8u)));

    StringRef cls_str = is_canonical_empty ? StringRef("canonical empty") : mat_class_to_attr_name(arr.kind);
    if (!is_canonical_empty && arr.kind == MatClass::Object && !arr.object_class_name().empty()) {
        cls_str = arr.object_class_name();
    }
    KEEL_TRY(write_ascii_attr(ds, "MATLAB_class", cls_str, scratch.allocator()));
    KEEL_TRY(write_u8_scalar_attr(ds, "MATLAB_empty", 1u, scratch.allocator()));

    if (!is_canonical_empty) {
        if (arr.kind == MatClass::Logical) {
            KEEL_TRY(write_i32_scalar_attr(ds, "MATLAB_int_decode", 1, scratch.allocator()));
        } else if (arr.kind == MatClass::Char) {
            KEEL_TRY(write_i32_scalar_attr(ds, "MATLAB_int_decode", 2, scratch.allocator()));
        } else if (arr.kind == MatClass::Object) {
            KEEL_TRY(write_i32_scalar_attr(ds, "MATLAB_object_decode", 2, scratch.allocator()));
        }
        if ((arr.kind == MatClass::Struct || arr.kind == MatClass::Object) && arr.num_fields() > 0u) {
            KEEL_TRY(write_matlab_fields_attr(ds, arr.field_names(), scratch.allocator()));
        }
    }
    if (!h5path_opt.empty()) {
        KEEL_TRY(write_ascii_attr(ds, "H5PATH", h5path_opt, scratch.allocator()));
    }
    return ds.addr();
}

[[nodiscard]] Result<hdf5::Addr> write_mat73_node(Mat73WriteCtx& ctx, hdf5::Group& parent, StringRef link_name,
                                                  StringRef h5path_opt, const MatArray& arr, bool is_canonical_empty) {
    ArenaTemp scratch = ctx.tmp_arena.begin_temp();

    // 1. Sparse matrix (always stored as an HDF5 Group, even when 0 nonzeros or 0xN)
    if (!is_canonical_empty && arr.kind == MatClass::Sparse) {
        if (!arr.composite) return Error{ErrorCode::InvalidArgument, 0};
        const usize nrows = arr.rows();
        const usize ncols = arr.cols();
        const auto& ir32 = arr.composite->sparse_ir;
        const auto& jc32 = arr.composite->sparse_jc;
        if (jc32.size() != ncols + 1u) return Error{ErrorCode::InvalidArgument, 0};
        const usize nnz = jc32.empty() ? 0u : as<usize>(jc32[jc32.size() - 1u]);
        if (ir32.size() < nnz) return Error{ErrorCode::InvalidArgument, 0};

        const bool is_log_sparse = (nnz > 0u && arr.data.size() == nnz && !arr.is_complex);
        KEEL_TRY_ASSIGN(hdf5::Group sg, parent.create_group(link_name));
        KEEL_TRY(write_ascii_attr(sg, "MATLAB_class", is_log_sparse ? "logical" : "double", scratch.allocator()));
        if (is_log_sparse) {
            KEEL_TRY(write_i32_scalar_attr(sg, "MATLAB_int_decode", 1, scratch.allocator()));
        }
        KEEL_TRY(write_u64_scalar_attr(sg, "MATLAB_sparse", as<u64>(nrows), scratch.allocator()));
        if (!h5path_opt.empty()) {
            KEEL_TRY(write_ascii_attr(sg, "H5PATH", h5path_opt, scratch.allocator()));
        }

        // Write `jc` (1D [ncols + 1] uint64)
        Array<u64> jc64(scratch.allocator());
        jc64.resize(jc32.size());
        for (usize j = 0u; j < jc32.size(); ++j) jc64[j] = as<u64>(jc32[j]);
        const u64 jc_len = as<u64>(jc64.size());
        KEEL_TRY_ASSIGN(hdf5::Dataspace jc_sp,
                        hdf5::Dataspace::simple(ArrayRef<const u64>(&jc_len, 1u), {}, scratch.allocator()));
        hdf5::DatasetCreateProps jc_dcpl(scratch.allocator());
        ctx.configure_dcpl(jc_dcpl, ArrayRef<const u64>(&jc_len, 1u), 8u, scratch.allocator());
        KEEL_TRY_ASSIGN(hdf5::Dataset jc_ds,
                        sg.create_dataset("jc", hdf5::Datatype::uint64(hdf5::Endian::Little, scratch.allocator()),
                                          jc_sp, {}, jc_dcpl));
        KEEL_TRY(jc_ds.write_all(hdf5::Datatype::uint64(),
                                 ByteRef(reinterpret_cast<const u8*>(jc64.data()), jc64.size() * 8u)));

        if (nnz > 0u) {
            Array<u64> ir64(scratch.allocator());
            ir64.resize(nnz);
            for (usize k = 0u; k < nnz; ++k) ir64[k] = as<u64>(ir32[k]);
            const u64 ir_len = as<u64>(nnz);
            KEEL_TRY_ASSIGN(hdf5::Dataspace ir_sp,
                            hdf5::Dataspace::simple(ArrayRef<const u64>(&ir_len, 1u), {}, scratch.allocator()));
            hdf5::DatasetCreateProps ir_dcpl(scratch.allocator());
            ctx.configure_dcpl(ir_dcpl, ArrayRef<const u64>(&ir_len, 1u), 8u, scratch.allocator());
            KEEL_TRY_ASSIGN(hdf5::Dataset ir_ds,
                            sg.create_dataset("ir", hdf5::Datatype::uint64(hdf5::Endian::Little, scratch.allocator()),
                                              ir_sp, {}, ir_dcpl));
            KEEL_TRY(ir_ds.write_all(hdf5::Datatype::uint64(),
                                     ByteRef(reinterpret_cast<const u8*>(ir64.data()), ir64.size() * 8u)));

            if (is_log_sparse) {
                hdf5::DatasetCreateProps d_dcpl(scratch.allocator());
                ctx.configure_dcpl(d_dcpl, ArrayRef<const u64>(&ir_len, 1u), 1u, scratch.allocator());
                KEEL_TRY_ASSIGN(hdf5::Dataset d_ds,
                                sg.create_dataset("data", hdf5::Datatype::uint8(scratch.allocator()), ir_sp, {}, d_dcpl));
                KEEL_TRY(d_ds.write_all(hdf5::Datatype::uint8(), ByteRef(arr.data.data(), nnz)));
            } else if (arr.is_complex) {
                if (arr.data.size() < nnz * 8u || arr.imag_data.size() < nnz * 8u) {
                    return Error{ErrorCode::InvalidArgument, 0};
                }
                hdf5::Datatype cdt = hdf5::Datatype::compound_empty(16u, scratch.allocator());
                KEEL_TRY(cdt.compound_insert("real", 0u, hdf5::Datatype::float64(hdf5::Endian::Little, scratch.allocator())));
                KEEL_TRY(cdt.compound_insert("imag", 8u, hdf5::Datatype::float64(hdf5::Endian::Little, scratch.allocator())));
                Array<u8> inter(scratch.allocator());
                inter.resize(nnz * 16u);
                for (usize k = 0u; k < nnz; ++k) {
                    mem_copy(inter.data() + k * 16u, arr.data.data() + k * 8u, 8u);
                    mem_copy(inter.data() + k * 16u + 8u, arr.imag_data.data() + k * 8u, 8u);
                }
                hdf5::DatasetCreateProps d_dcpl(scratch.allocator());
                ctx.configure_dcpl(d_dcpl, ArrayRef<const u64>(&ir_len, 1u), 16u, scratch.allocator());
                KEEL_TRY_ASSIGN(hdf5::Dataset d_ds, sg.create_dataset("data", cdt, ir_sp, {}, d_dcpl));
                KEEL_TRY(d_ds.write_all(cdt, inter.as_ref()));
            } else {
                if (arr.data.size() < nnz * 8u) return Error{ErrorCode::InvalidArgument, 0};
                hdf5::DatasetCreateProps d_dcpl(scratch.allocator());
                ctx.configure_dcpl(d_dcpl, ArrayRef<const u64>(&ir_len, 1u), 8u, scratch.allocator());
                KEEL_TRY_ASSIGN(hdf5::Dataset d_ds,
                                sg.create_dataset("data", hdf5::Datatype::float64(hdf5::Endian::Little, scratch.allocator()),
                                                  ir_sp, {}, d_dcpl));
                KEEL_TRY(d_ds.write_all(hdf5::Datatype::float64(), ByteRef(arr.data.data(), nnz * 8u)));
            }
        }
        return sg.addr();
    }

    const usize numel = arr.numel();
    // 2. Empty arrays OR Structs/Objects with 0 fields -> `MATLAB_empty = 1` dataset
    if (is_canonical_empty || numel == 0u ||
        ((arr.kind == MatClass::Struct || arr.kind == MatClass::Object) && arr.num_fields() == 0u)) {
        return write_mat73_empty_dataset(ctx, parent, link_name, h5path_opt, arr, is_canonical_empty);
    }

    // Reversed HDF5 C-order dimensions `[d_{R-1}, ..., d_0]` (minimum rank 2)
    SmallArray<u64, 8> c_dims(scratch.allocator());
    if (arr.dims.size() >= 2u) {
        c_dims.resize(arr.dims.size());
        for (usize i = 0u; i < arr.dims.size(); ++i) {
            c_dims[i] = as<u64>(arr.dims[arr.dims.size() - 1u - i]);
        }
    } else {
        c_dims.push_back(1u);
        c_dims.push_back(arr.dims.empty() ? 1u : as<u64>(arr.dims[0]));
    }
    KEEL_TRY_ASSIGN(hdf5::Dataspace c_sp, hdf5::Dataspace::simple(c_dims.as_ref(), {}, scratch.allocator()));

    // 3. Cell array (`numel > 0`) -> Dataset of `ObjectRef` pointing into `/#refs#`
    if (arr.kind == MatClass::Cell) {
        Array<u8> refs_raw(scratch.allocator());
        refs_raw.resize(numel * 8u, 0u);
        for (usize i = 0u; i < numel; ++i) {
            const auto elem = arr.cell(i);
            KEEL_TRY_ASSIGN(hdf5::ObjectRef oref, write_mat73_ref_child(ctx, elem ? &(*elem) : nullptr));
            mem_copy(refs_raw.data() + i * 8u, &oref.obj_addr, 8u);
        }
        hdf5::DatasetCreateProps dcpl(scratch.allocator());
        ctx.configure_dcpl(dcpl, c_dims.as_ref(), 8u, scratch.allocator());
        KEEL_TRY_ASSIGN(hdf5::Dataset ds,
                        parent.create_dataset(link_name, hdf5::Datatype::object_ref(scratch.allocator()), c_sp, {}, dcpl));
        KEEL_TRY(ds.write_all(hdf5::Datatype::object_ref(), refs_raw.as_ref()));
        KEEL_TRY(write_ascii_attr(ds, "MATLAB_class", "cell", scratch.allocator()));
        if (!h5path_opt.empty()) KEEL_TRY(write_ascii_attr(ds, "H5PATH", h5path_opt, scratch.allocator()));
        return ds.addr();
    }

    // 4. Struct / Object (`numel >= 1` and `num_fields >= 1`) -> Group
    if (arr.kind == MatClass::Struct || arr.kind == MatClass::Object) {
        KEEL_TRY_ASSIGN(hdf5::Group grp, parent.create_group(link_name));
        const StringRef cls_str =
            (arr.kind == MatClass::Object && !arr.object_class_name().empty()) ? arr.object_class_name() : StringRef("struct");
        KEEL_TRY(write_ascii_attr(grp, "MATLAB_class", cls_str, scratch.allocator()));
        if (arr.kind == MatClass::Object) {
            KEEL_TRY(write_i32_scalar_attr(grp, "MATLAB_object_decode", 2, scratch.allocator()));
        }
        const ArrayRef<String> fnames = arr.field_names();
        KEEL_TRY(write_matlab_fields_attr(grp, fnames, scratch.allocator()));
        if (!h5path_opt.empty()) KEEL_TRY(write_ascii_attr(grp, "H5PATH", h5path_opt, scratch.allocator()));

        String grp_h5path(scratch.allocator());
        if (!h5path_opt.empty()) {
            grp_h5path = String::from(h5path_opt, scratch.allocator());
        } else {
            grp_h5path.push_back('/');
            grp_h5path.append(link_name);
        }

        if (numel == 1u) {
            // Scalar struct/object: each field is stored directly under `grp` with `H5PATH = grp_h5path`
            MatArray empty_ph(scratch.allocator());
            for (usize fi = 0u; fi < fnames.size(); ++fi) {
                const auto fv = arr.field(0u, fi);
                KEEL_TRY(write_mat73_node(ctx, grp, fnames[fi].as_ref(), grp_h5path.as_ref(),
                                          fv ? *fv : empty_ph, false));
            }
        } else {
            // Multi-element struct/object array: each field is an `ObjectRef` dataset (NO `MATLAB_class` attr!)
            hdf5::DatasetCreateProps f_dcpl(scratch.allocator());
            ctx.configure_dcpl(f_dcpl, c_dims.as_ref(), 8u, scratch.allocator());
            for (usize fi = 0u; fi < fnames.size(); ++fi) {
                Array<u8> refs_raw(scratch.allocator());
                refs_raw.resize(numel * 8u, 0u);
                for (usize ei = 0u; ei < numel; ++ei) {
                    const auto fv = arr.field(ei, fi);
                    KEEL_TRY_ASSIGN(hdf5::ObjectRef oref, write_mat73_ref_child(ctx, fv ? &(*fv) : nullptr));
                    mem_copy(refs_raw.data() + ei * 8u, &oref.obj_addr, 8u);
                }
                KEEL_TRY_ASSIGN(hdf5::Dataset fds,
                                grp.create_dataset(fnames[fi].as_ref(),
                                                   hdf5::Datatype::object_ref(scratch.allocator()), c_sp, {}, f_dcpl));
                KEEL_TRY(fds.write_all(hdf5::Datatype::object_ref(), refs_raw.as_ref()));
            }
        }
        return grp.addr();
    }

    // 5. Dense numeric, Logical, or Char (`numel > 0`)
    const usize elem_sz = class_element_bytes(arr.kind);
    usize plane_bytes = 0u;
    if (!checked_mul(numel, elem_sz, plane_bytes) || arr.data.size() < plane_bytes) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const hdf5::Datatype base_dt = numeric_or_dense_h5_type(arr.kind, scratch.allocator());
    hdf5::Dataset ds;
    if (arr.is_complex && arr.is_numeric()) {
        if (arr.imag_data.size() < plane_bytes) return Error{ErrorCode::InvalidArgument, 0};
        const u32 csz = as<u32>(elem_sz * 2u);
        hdf5::Datatype cdt = hdf5::Datatype::compound_empty(csz, scratch.allocator());
        KEEL_TRY(cdt.compound_insert("real", 0u, base_dt.clone(scratch.allocator())));
        KEEL_TRY(cdt.compound_insert("imag", as<u32>(elem_sz), base_dt.clone(scratch.allocator())));

        Array<u8> inter(scratch.allocator());
        inter.resize(plane_bytes * 2u);
        for (usize i = 0u; i < numel; ++i) {
            mem_copy(inter.data() + i * elem_sz * 2u, arr.data.data() + i * elem_sz, elem_sz);
            mem_copy(inter.data() + i * elem_sz * 2u + elem_sz, arr.imag_data.data() + i * elem_sz, elem_sz);
        }
        hdf5::DatasetCreateProps dcpl(scratch.allocator());
        ctx.configure_dcpl(dcpl, c_dims.as_ref(), elem_sz * 2u, scratch.allocator());
        KEEL_TRY_ASSIGN(ds, parent.create_dataset(link_name, cdt, c_sp, {}, dcpl));
        KEEL_TRY(ds.write_all(cdt, inter.as_ref()));
    } else {
        hdf5::DatasetCreateProps dcpl(scratch.allocator());
        ctx.configure_dcpl(dcpl, c_dims.as_ref(), elem_sz, scratch.allocator());
        KEEL_TRY_ASSIGN(ds, parent.create_dataset(link_name, base_dt, c_sp, {}, dcpl));
        KEEL_TRY(ds.write_all(base_dt, ByteRef(arr.data.data(), plane_bytes)));
    }

    KEEL_TRY(write_ascii_attr(ds, "MATLAB_class", mat_class_to_attr_name(arr.kind), scratch.allocator()));
    if (arr.kind == MatClass::Logical) {
        KEEL_TRY(write_i32_scalar_attr(ds, "MATLAB_int_decode", 1, scratch.allocator()));
    } else if (arr.kind == MatClass::Char) {
        KEEL_TRY(write_i32_scalar_attr(ds, "MATLAB_int_decode", 2, scratch.allocator()));
    }
    if (!h5path_opt.empty()) {
        KEEL_TRY(write_ascii_attr(ds, "H5PATH", h5path_opt, scratch.allocator()));
    }
    return ds.addr();
}

// ============================================================================
// MAT v7.3 Reader Context
// ============================================================================

struct Mat73ReadCtx {
    const hdf5::File& file;
    const MatReadOptions& opts;
    Arena& tmp_arena;
    Allocator* alloc = nullptr;
};

[[nodiscard]] Result<MatArray> read_mat73_dataset(Mat73ReadCtx& ctx, const hdf5::Dataset& ds, usize depth);
[[nodiscard]] Result<MatArray> read_mat73_group(Mat73ReadCtx& ctx, const hdf5::Group& grp, usize depth);

[[nodiscard]] Result<MatArray> read_mat73_by_ref(Mat73ReadCtx& ctx, hdf5::ObjectRef oref, usize depth) {
    if (depth > ctx.opts.max_nesting_depth) return Error{ErrorCode::OutOfRange, 0};
    if (oref.is_null()) {
        const usize zdims[2] = {0u, 0u};
        return MatArray::make_dense(MatClass::Double, ArrayRef<const usize>(zdims, 2u), false, ctx.alloc);
    }
    KEEL_TRY_ASSIGN(hdf5::ObjectInfo oi, ctx.file.deref_info(oref));
    if (oi.type == hdf5::ObjectType::Dataset) {
        KEEL_TRY_ASSIGN(hdf5::Dataset ds, ctx.file.deref_dataset(oref));
        return read_mat73_dataset(ctx, ds, depth + 1u);
    }
    if (oi.type == hdf5::ObjectType::Group) {
        KEEL_TRY_ASSIGN(hdf5::Group grp, ctx.file.deref_group(oref));
        return read_mat73_group(ctx, grp, depth + 1u);
    }
    return Error{ErrorCode::InvalidData, 0};
}

[[nodiscard]] Result<Array<usize>> reverse_c_dims_to_matlab(ArrayRef<const u64> c_dims, usize max_rank, Allocator* alloc) {
    if (c_dims.size() > max_rank) return Error{ErrorCode::OutOfRange, 0};
    Array<usize> out(alloc);
    if (c_dims.empty()) {
        out.push_back(1u);
        out.push_back(1u);
        return out;
    }
    if (c_dims.size() == 1u) {
        if (c_dims[0] > as<u64>(Limits<usize>::kMax)) return Error{ErrorCode::OutOfRange, 0};
        out.push_back(as<usize>(c_dims[0]));
        out.push_back(1u);
        return out;
    }
    out.resize(c_dims.size());
    usize acc = 1u;
    for (usize i = 0u; i < c_dims.size(); ++i) {
        const u64 d = c_dims[c_dims.size() - 1u - i];
        if (d > as<u64>(Limits<usize>::kMax)) return Error{ErrorCode::OutOfRange, 0};
        out[i] = as<usize>(d);
        if (!checked_mul(acc, out[i], acc)) return Error{ErrorCode::OutOfRange, 0};
    }
    return out;
}

[[nodiscard]] Result<MatArray> read_mat73_dataset(Mat73ReadCtx& ctx, const hdf5::Dataset& ds, usize depth) {
    if (depth > ctx.opts.max_nesting_depth) return Error{ErrorCode::OutOfRange, 0};
    ArenaTemp scratch = ctx.tmp_arena.begin_temp();

    KEEL_TRY_ASSIGN(hdf5::Datatype dt, ds.datatype(scratch.allocator()));
    KEEL_TRY_ASSIGN(hdf5::Dataspace sp, ds.dataspace(scratch.allocator()));

    const Optional<String> cls_attr = read_ascii_attr_opt(ds, "MATLAB_class", scratch.allocator());
    const Optional<u64> empty_attr = read_u64_attr_opt(ds, "MATLAB_empty", scratch.allocator());
    const Optional<i64> int_dec = read_i64_attr_opt(ds, "MATLAB_int_decode", scratch.allocator());
    const Optional<i64> obj_dec = read_i64_attr_opt(ds, "MATLAB_object_decode", scratch.allocator());

    MatClass kind = MatClass::Double;
    bool is_object = false;
    if (cls_attr.has_value()) {
        if (auto k = attr_name_to_mat_class(cls_attr->as_ref()); k.has_value()) {
            kind = *k;
        } else if (obj_dec.has_value()) {
            kind = MatClass::Object;
            is_object = true;
        }
    } else if (auto k = infer_mat_class_from_h5_type(dt); k.has_value()) {
        kind = *k;
    }
    if (int_dec.has_value()) {
        if (*int_dec == 1 && !cls_attr.has_value()) kind = MatClass::Logical;
        if (*int_dec == 2 && !cls_attr.has_value()) kind = MatClass::Char;
    }

    // 1. `MATLAB_empty == 1` dataset: payload holds MATLAB-order dimensions
    if (empty_attr.has_value() && *empty_attr != 0u) {
        KEEL_TRY_ASSIGN(Array<u8> raw_dims, ds.read_all(hdf5::Datatype::uint64(), scratch.allocator()));
        const usize rcount = raw_dims.size() / 8u;
        if (rcount > ctx.opts.max_rank) return Error{ErrorCode::OutOfRange, 0};
        Array<usize> m_dims(ctx.alloc);
        if (rcount == 0u) {
            m_dims.push_back(0u);
            m_dims.push_back(0u);
        } else {
            const auto* u = reinterpret_cast<const u64*>(raw_dims.data());
            for (usize i = 0u; i < rcount; ++i) {
                if (u[i] > as<u64>(Limits<usize>::kMax)) return Error{ErrorCode::OutOfRange, 0};
                m_dims.push_back(as<usize>(u[i]));
            }
            if (m_dims.size() == 1u) m_dims.push_back(0u);
        }

        if (kind == MatClass::Cell) {
            return MatArray::make_cell(m_dims.as_ref(), ctx.alloc);
        }
        if (kind == MatClass::Struct || is_object) {
            KEEL_TRY_ASSIGN(Array<String> fnames, read_matlab_fields_attr(ds, scratch.allocator()));
            Array<StringRef> frefs(scratch.allocator());
            frefs.reserve(fnames.size());
            for (usize i = 0u; i < fnames.size(); ++i) frefs.push_back(fnames[i].as_ref());
            if (is_object && cls_attr.has_value()) {
                return MatArray::make_object(cls_attr->as_ref(), m_dims.as_ref(), frefs.as_ref(), ctx.alloc);
            }
            return MatArray::make_struct(m_dims.as_ref(), frefs.as_ref(), ctx.alloc);
        }
        return MatArray::make_dense(kind, m_dims.as_ref(), false, ctx.alloc);
    }

    KEEL_TRY_ASSIGN(Array<usize> m_dims, reverse_c_dims_to_matlab(sp.dims(), ctx.opts.max_rank, ctx.alloc));
    MatArray out(ctx.alloc);
    out.kind = kind;
    out.dims = keel::move(m_dims);
    const usize numel = out.numel();

    // 2. Cell array (`Datatype::Reference`)
    if (kind == MatClass::Cell || dt.kind == hdf5::TypeClass::Reference) {
        out.kind = MatClass::Cell;
        out.composite = make_unique_in<MatComposite>(ctx.alloc, ctx.alloc);
        out.composite->items.reserve(numel);
        KEEL_TRY_ASSIGN(Array<u8> raw_refs, ds.read_all(hdf5::Datatype::object_ref(), scratch.allocator()));
        if (raw_refs.size() < numel * 8u) return Error{ErrorCode::InvalidData, 0};
        for (usize i = 0u; i < numel; ++i) {
            hdf5::ObjectRef oref{};
            mem_copy(&oref.obj_addr, raw_refs.data() + i * 8u, 8u);
            KEEL_TRY_ASSIGN(MatArray child, read_mat73_by_ref(ctx, oref, depth));
            out.composite->items.push_back(keel::move(child));
        }
        return out;
    }

    // 3. String dataset written by external HDF5 tools -> `MatClass::Char`
    if (dt.is_fixed_string() || dt.is_vlen_string()) {
        KEEL_TRY_ASSIGN(Array<String> strs, ds.read_all_strings(scratch.allocator()));
        if (strs.size() == 1u) return MatArray::from_utf8(strs[0].as_ref(), ctx.alloc);
        MatArray cell = MatArray::make_cell(out.dims.as_ref(), ctx.alloc);
        for (usize i = 0u; i < numel && i < strs.size(); ++i) {
            *cell.cell_mut(i) = MatArray::from_utf8(strs[i].as_ref(), ctx.alloc);
        }
        return cell;
    }

    // 4. Complex numeric dataset (`Compound {real, imag}`)
    if (dt.kind == hdf5::TypeClass::Compound && dt.members.size() == 2u) {
        if (!class_is_numeric(out.kind)) out.kind = MatClass::Double;
        out.is_complex = true;
        const usize elem_sz = class_element_bytes(out.kind);
        usize plane_bytes = 0u;
        if (!checked_mul(numel, elem_sz, plane_bytes)) return Error{ErrorCode::OutOfRange, 0};

        const hdf5::Datatype base_dt = numeric_or_dense_h5_type(out.kind, scratch.allocator());
        hdf5::Datatype mem_cdt = hdf5::Datatype::compound_empty(as<u32>(elem_sz * 2u), scratch.allocator());
        // Match member names ("real"/"imag" in MATLAB, or fallback to member[0]/member[1] names e.g. "r"/"i" in h5py)
        const StringRef re_name = dt.members[0].name.as_ref();
        const StringRef im_name = dt.members[1].name.as_ref();
        KEEL_TRY(mem_cdt.compound_insert(re_name, 0u, base_dt.clone(scratch.allocator())));
        KEEL_TRY(mem_cdt.compound_insert(im_name, as<u32>(elem_sz), base_dt.clone(scratch.allocator())));

        KEEL_TRY_ASSIGN(Array<u8> inter, ds.read_all(mem_cdt, scratch.allocator()));
        if (inter.size() < plane_bytes * 2u) return Error{ErrorCode::InvalidData, 0};
        out.data.resize(plane_bytes);
        out.imag_data.resize(plane_bytes);
        for (usize i = 0u; i < numel; ++i) {
            mem_copy(out.data.data() + i * elem_sz, inter.data() + i * elem_sz * 2u, elem_sz);
            mem_copy(out.imag_data.data() + i * elem_sz, inter.data() + i * elem_sz * 2u + elem_sz, elem_sz);
        }
        return out;
    }

    // 4b. MAT v7.3 MCOS reference dataset (`MATLAB_object_decode` on numeric `uint32` dataset)
    if (is_object && dt.kind == hdf5::TypeClass::FixedPoint) {
        KEEL_TRY_ASSIGN(Array<u8> raw_u32, ds.read_all(hdf5::Datatype::uint32(), ctx.alloc));
        out.kind = MatClass::Object;
        out.composite = make_unique_in<MatComposite>(ctx.alloc, ctx.alloc);
        if (cls_attr.has_value()) {
            out.composite->class_name = String::from(cls_attr->as_ref(), ctx.alloc);
        }
        if (raw_u32.size() >= 24u && (raw_u32.size() & 3u) == 0u) {
            const usize wcount = raw_u32.size() / 4u;
            Array<u32> words(wcount, 0u, scratch.allocator());
            mem_copy(words.data(), raw_u32.data(), raw_u32.size());
            Array<usize> mcos_dims(ctx.alloc);
            if (parse_mcos_ref_dims(words.as_ref(), ctx.opts.max_rank, mcos_dims)) {
                out.dims = keel::move(mcos_dims);
            }
        }
        out.data = keel::move(raw_u32);
        return out;
    }

    // 5. Real numeric, Logical (`uint8`), or Char (`uint16`)
    const usize elem_sz = class_element_bytes(out.kind);
    usize plane_bytes = 0u;
    if (!checked_mul(numel, elem_sz, plane_bytes)) return Error{ErrorCode::OutOfRange, 0};
    out.data.resize(plane_bytes);
    if (numel > 0u) {
        const hdf5::Datatype mem_dt = numeric_or_dense_h5_type(out.kind, scratch.allocator());
        KEEL_TRY(ds.read(mem_dt, sp, sp, out.data.as_mut_ref()));
        if (out.kind == MatClass::Logical) {
            for (usize i = 0u; i < numel; ++i) out.data[i] = (out.data[i] != 0u) ? u8{1u} : u8{0u};
        }
    }
    return out;
}

[[nodiscard]] Result<MatArray> read_mat73_group(Mat73ReadCtx& ctx, const hdf5::Group& grp, usize depth) {
    if (depth > ctx.opts.max_nesting_depth) return Error{ErrorCode::OutOfRange, 0};
    ArenaTemp scratch = ctx.tmp_arena.begin_temp();

    const Optional<String> cls_attr = read_ascii_attr_opt(grp, "MATLAB_class", scratch.allocator());
    const Optional<u64> sparse_nrows = read_u64_attr_opt(grp, "MATLAB_sparse", scratch.allocator());
    const Optional<i64> obj_dec = read_i64_attr_opt(grp, "MATLAB_object_decode", scratch.allocator());

    // 1. Sparse matrix group (`MATLAB_sparse` attribute present)
    if (sparse_nrows.has_value()) {
        if (*sparse_nrows > as<u64>(Limits<usize>::kMax)) return Error{ErrorCode::OutOfRange, 0};
        const usize nrows = as<usize>(*sparse_nrows);

        KEEL_TRY_ASSIGN(hdf5::Dataset jc_ds, grp.open_dataset("jc"));
        KEEL_TRY_ASSIGN(Array<u8> jc_raw, jc_ds.read_all(hdf5::Datatype::uint64(), scratch.allocator()));
        const usize jc_count = jc_raw.size() / 8u;
        if (jc_count < 1u) return Error{ErrorCode::InvalidData, 0};
        const usize ncols = jc_count - 1u;
        const auto* jc64 = reinterpret_cast<const u64*>(jc_raw.data());

        MatArray sp(ctx.alloc);
        sp.kind = MatClass::Sparse;
        sp.dims.push_back(nrows);
        sp.dims.push_back(ncols);
        sp.composite = make_unique_in<MatComposite>(ctx.alloc, ctx.alloc);
        sp.composite->sparse_jc.resize(jc_count);
        for (usize j = 0u; j < jc_count; ++j) {
            if (jc64[j] > as<u64>(Limits<u32>::kMax)) return Error{ErrorCode::OutOfRange, 0};
            if (j > 0u && jc64[j] < jc64[j - 1u]) return Error{ErrorCode::InvalidData, 0};
            sp.composite->sparse_jc[j] = as<u32>(jc64[j]);
        }

        const usize nnz = as<usize>(sp.composite->sparse_jc[jc_count - 1u]);
        sp.composite->sparse_nzmax = nnz;
        if (nnz == 0u || !grp.exists("data") || !grp.exists("ir")) {
            if (nnz != 0u) return Error{ErrorCode::InvalidData, 0};
            return sp;
        }

        KEEL_TRY_ASSIGN(hdf5::Dataset ir_ds, grp.open_dataset("ir"));
        KEEL_TRY_ASSIGN(Array<u8> ir_raw, ir_ds.read_all(hdf5::Datatype::uint64(), scratch.allocator()));
        if (ir_raw.size() / 8u < nnz) return Error{ErrorCode::InvalidData, 0};
        const auto* ir64 = reinterpret_cast<const u64*>(ir_raw.data());
        sp.composite->sparse_ir.resize(nnz);
        for (usize k = 0u; k < nnz; ++k) {
            if (ir64[k] >= as<u64>(nrows) || ir64[k] > as<u64>(Limits<u32>::kMax)) {
                return Error{ErrorCode::InvalidData, 0};
            }
            sp.composite->sparse_ir[k] = as<u32>(ir64[k]);
        }

        KEEL_TRY_ASSIGN(hdf5::Dataset d_ds, grp.open_dataset("data"));
        KEEL_TRY_ASSIGN(hdf5::Datatype d_dt, d_ds.datatype(scratch.allocator()));
        const bool is_log_sparse = (cls_attr.has_value() && cls_attr->as_ref() == "logical");

        if (is_log_sparse) {
            KEEL_TRY_ASSIGN(Array<u8> lraw, d_ds.read_all(hdf5::Datatype::uint8(), ctx.alloc));
            if (lraw.size() < nnz) return Error{ErrorCode::InvalidData, 0};
            lraw.resize(nnz);
            for (usize k = 0u; k < nnz; ++k) lraw[k] = (lraw[k] != 0u) ? u8{1u} : u8{0u};
            sp.data = keel::move(lraw);
        } else if (d_dt.kind == hdf5::TypeClass::Compound && d_dt.members.size() == 2u) {
            sp.is_complex = true;
            hdf5::Datatype mem_cdt = hdf5::Datatype::compound_empty(16u, scratch.allocator());
            KEEL_TRY(mem_cdt.compound_insert(d_dt.members[0].name.as_ref(), 0u,
                                             hdf5::Datatype::float64(hdf5::Endian::Little, scratch.allocator())));
            KEEL_TRY(mem_cdt.compound_insert(d_dt.members[1].name.as_ref(), 8u,
                                             hdf5::Datatype::float64(hdf5::Endian::Little, scratch.allocator())));
            KEEL_TRY_ASSIGN(Array<u8> inter, d_ds.read_all(mem_cdt, scratch.allocator()));
            if (inter.size() < nnz * 16u) return Error{ErrorCode::InvalidData, 0};
            sp.data.resize(nnz * 8u);
            sp.imag_data.resize(nnz * 8u);
            for (usize k = 0u; k < nnz; ++k) {
                mem_copy(sp.data.data() + k * 8u, inter.data() + k * 16u, 8u);
                mem_copy(sp.imag_data.data() + k * 8u, inter.data() + k * 16u + 8u, 8u);
            }
        } else {
            KEEL_TRY_ASSIGN(Array<u8> draw, d_ds.read_all(hdf5::Datatype::float64(), ctx.alloc));
            if (draw.size() < nnz * 8u) return Error{ErrorCode::InvalidData, 0};
            draw.resize(nnz * 8u);
            sp.data = keel::move(draw);
        }
        return sp;
    }

    // 2. Struct or Object group
    const bool is_object = obj_dec.has_value() || (cls_attr.has_value() && cls_attr->as_ref() != "struct");
    KEEL_TRY_ASSIGN(Array<String> fnames, read_matlab_fields_attr(grp, scratch.allocator()));
    if (fnames.empty()) {
        // Fallback when an external HDF5 writer created a struct group without `MATLAB_fields`
        KEEL_TRY_ASSIGN(Array<hdf5::LinkInfo> links,
                        grp.list_links(hdf5::IndexField::CreationOrder, hdf5::IterOrder::Increasing, scratch.allocator()));
        for (usize i = 0u; i < links.size(); ++i) fnames.push_back(links[i].name.clone(scratch.allocator()));
    }

    Array<StringRef> frefs(scratch.allocator());
    frefs.reserve(fnames.size());
    for (usize i = 0u; i < fnames.size(); ++i) frefs.push_back(fnames[i].as_ref());

    if (fnames.empty()) {
        const usize d11[2] = {1u, 1u};
        if (is_object && cls_attr.has_value()) {
            return MatArray::make_object(cls_attr->as_ref(), ArrayRef<const usize>(d11, 2u), {}, ctx.alloc);
        }
        return MatArray::make_struct(ArrayRef<const usize>(d11, 2u), {}, ctx.alloc);
    }

    // Inspect first field to distinguish multi-element struct array (`Reference` dataset WITHOUT `MATLAB_class`)
    // from a 1x1 scalar struct!
    bool is_multi_struct = false;
    Array<usize> struct_dims(ctx.alloc);
    KEEL_TRY_ASSIGN(hdf5::ObjectInfo first_oi, grp.child_object_info(fnames[0].as_ref()));
    if (first_oi.type == hdf5::ObjectType::Dataset) {
        KEEL_TRY_ASSIGN(hdf5::Dataset fds0, grp.open_dataset(fnames[0].as_ref()));
        KEEL_TRY_ASSIGN(hdf5::Datatype fdt0, fds0.datatype(scratch.allocator()));
        if (fdt0.kind == hdf5::TypeClass::Reference && !fds0.has_attribute("MATLAB_class")) {
            is_multi_struct = true;
            KEEL_TRY_ASSIGN(hdf5::Dataspace fsp0, fds0.dataspace(scratch.allocator()));
            KEEL_TRY_ASSIGN(struct_dims, reverse_c_dims_to_matlab(fsp0.dims(), ctx.opts.max_rank, ctx.alloc));
        }
    }
    if (!is_multi_struct) {
        struct_dims.push_back(1u);
        struct_dims.push_back(1u);
    }

    MatArray st = (is_object && cls_attr.has_value())
                      ? MatArray::make_object(cls_attr->as_ref(), struct_dims.as_ref(), frefs.as_ref(), ctx.alloc)
                      : MatArray::make_struct(struct_dims.as_ref(), frefs.as_ref(), ctx.alloc);
    const usize numel = st.numel();

    if (!is_multi_struct) {
        for (usize fi = 0u; fi < fnames.size(); ++fi) {
            if (!grp.exists(fnames[fi].as_ref())) continue;
            KEEL_TRY_ASSIGN(hdf5::ObjectInfo oi, grp.child_object_info(fnames[fi].as_ref()));
            if (oi.type == hdf5::ObjectType::Dataset) {
                KEEL_TRY_ASSIGN(hdf5::Dataset fds, grp.open_dataset(fnames[fi].as_ref()));
                KEEL_TRY_ASSIGN(MatArray fv, read_mat73_dataset(ctx, fds, depth + 1u));
                *st.field_mut(0u, fi) = keel::move(fv);
            } else if (oi.type == hdf5::ObjectType::Group) {
                KEEL_TRY_ASSIGN(hdf5::Group fg, grp.open_group(fnames[fi].as_ref()));
                KEEL_TRY_ASSIGN(MatArray fv, read_mat73_group(ctx, fg, depth + 1u));
                *st.field_mut(0u, fi) = keel::move(fv);
            }
        }
    } else {
        for (usize fi = 0u; fi < fnames.size(); ++fi) {
            if (!grp.exists(fnames[fi].as_ref())) continue;
            KEEL_TRY_ASSIGN(hdf5::Dataset fds, grp.open_dataset(fnames[fi].as_ref()));
            KEEL_TRY_ASSIGN(Array<u8> raw_refs, fds.read_all(hdf5::Datatype::object_ref(), scratch.allocator()));
            if (raw_refs.size() < numel * 8u) return Error{ErrorCode::InvalidData, 0};
            for (usize ei = 0u; ei < numel; ++ei) {
                hdf5::ObjectRef oref{};
                mem_copy(&oref.obj_addr, raw_refs.data() + ei * 8u, 8u);
                KEEL_TRY_ASSIGN(MatArray fv, read_mat73_by_ref(ctx, oref, depth));
                *st.field_mut(ei, fi) = keel::move(fv);
            }
        }
    }
    return st;
}

[[nodiscard]] Result<MatFile> decode_mat73_opened(const hdf5::File& h5f, ByteRef header_prefix,
                                                  const MatReadOptions& opts, Allocator* dst_alloc) {
    MatFile out(dst_alloc);
    out.version = MatVersion::V73;
    out.big_endian = false;

    if (header_prefix.size() >= 128u &&
        ((header_prefix[126] == as<u8>('I') && header_prefix[127] == as<u8>('M')) ||
         (header_prefix[126] == as<u8>('M') && header_prefix[127] == as<u8>('I')))) {
        usize hlen = 116u;
        while (hlen > 0u && (header_prefix[hlen - 1u] == 0u || header_prefix[hlen - 1u] == as<u8>(' '))) --hlen;
        out.header_text = String::from(StringRef(reinterpret_cast<const char*>(header_prefix.data()), hlen), dst_alloc);
    } else {
        out.header_text = String::from("MATLAB 7.3 MAT-file (HDF5)", dst_alloc);
    }

    Arena tmp_arena(kMat73ArenaReserveBytes);
    const hdf5::Group root = h5f.root();
    KEEL_TRY_ASSIGN(Array<hdf5::LinkInfo> links,
                    root.list_links(hdf5::IndexField::Name, hdf5::IterOrder::Increasing, tmp_arena.allocator()));

    Mat73ReadCtx ctx{h5f, opts, tmp_arena, dst_alloc};
    for (usize i = 0u; i < links.size(); ++i) {
        const StringRef vname = links[i].name.as_ref();
        if (vname.empty() || vname[0] == '#') continue; // Skip `/#refs#` and `/#subsystem#`
        if (!root.exists(vname)) continue;

        KEEL_TRY_ASSIGN(hdf5::ObjectInfo oi, root.child_object_info(vname));
        if (oi.type == hdf5::ObjectType::Dataset) {
            KEEL_TRY_ASSIGN(hdf5::Dataset ds, root.open_dataset(vname));
            KEEL_TRY_ASSIGN(MatArray val, read_mat73_dataset(ctx, ds, 0u));
            out.vars.push_back(MatVar(String::from(vname, dst_alloc), keel::move(val)));
        } else if (oi.type == hdf5::ObjectType::Group) {
            KEEL_TRY_ASSIGN(hdf5::Group grp, root.open_group(vname));
            KEEL_TRY_ASSIGN(MatArray val, read_mat73_group(ctx, grp, 0u));
            out.vars.push_back(MatVar(String::from(vname, dst_alloc), keel::move(val)));
        }
    }

    if (root.exists("#subsystem#")) {
        if (auto sub_grp = root.open_group("#subsystem#"); sub_grp.is_ok() && sub_grp->exists("MCOS")) {
            if (auto mcos_ds = sub_grp->open_dataset("MCOS"); mcos_ds.is_ok()) {
                Mat73ReadCtx sctx{h5f, opts, tmp_arena, tmp_arena.allocator()};
                if (auto fw_cells = read_mat73_dataset(sctx, *mcos_ds, 0u);
                    fw_cells.is_ok() && fw_cells->kind == MatClass::Cell) {
                    for (usize vi = 0u; vi < out.vars.size(); ++vi) {
                        resolve_mcos_tree(out.vars[vi].value, *fw_cells, false, opts.max_nesting_depth, dst_alloc);
                    }
                }
            }
        }
    }
    return out;
}

[[nodiscard]] usize toc_numel_checked(ArrayRef<const usize> dims) noexcept {
    if (dims.empty()) return 0u;
    usize acc = 1u;
    for (usize i = 0u; i < dims.size(); ++i) {
        if (!checked_mul(acc, dims[i], acc)) return 0u;
    }
    return acc;
}

[[nodiscard]] Result<MatVarTocEntry> inspect_mat73_dataset_toc(const hdf5::Dataset& ds, StringRef vname,
                                                               const MatReadOptions& opts, Arena& tmp_arena,
                                                               Allocator* dst_alloc) {
    ArenaTemp scratch = tmp_arena.begin_temp();
    KEEL_TRY_ASSIGN(hdf5::Datatype dt, ds.datatype(scratch.allocator()));
    KEEL_TRY_ASSIGN(hdf5::Dataspace sp, ds.dataspace(scratch.allocator()));

    const Optional<String> cls_attr = read_ascii_attr_opt(ds, "MATLAB_class", scratch.allocator());
    const Optional<u64> empty_attr = read_u64_attr_opt(ds, "MATLAB_empty", scratch.allocator());
    const Optional<i64> int_dec = read_i64_attr_opt(ds, "MATLAB_int_decode", scratch.allocator());
    const Optional<i64> obj_dec = read_i64_attr_opt(ds, "MATLAB_object_decode", scratch.allocator());

    MatVarTocEntry entry(dst_alloc);
    entry.name = String::from(vname, dst_alloc);

    MatClass kind = MatClass::Double;
    bool is_object = false;
    if (cls_attr.has_value()) {
        if (auto k = attr_name_to_mat_class(cls_attr->as_ref()); k.has_value()) {
            kind = *k;
        } else if (obj_dec.has_value()) {
            kind = MatClass::Object;
            is_object = true;
            entry.class_name = String::from(cls_attr->as_ref(), dst_alloc);
        }
    } else if (auto k = infer_mat_class_from_h5_type(dt); k.has_value()) {
        kind = *k;
    }
    if (int_dec.has_value() && !cls_attr.has_value()) {
        if (*int_dec == 1) kind = MatClass::Logical;
        if (*int_dec == 2) kind = MatClass::Char;
    }

    if (empty_attr.has_value() && *empty_attr != 0u) {
        KEEL_TRY_ASSIGN(Array<u8> raw_dims, ds.read_all(hdf5::Datatype::uint64(), scratch.allocator()));
        const usize rcount = raw_dims.size() / 8u;
        if (rcount > opts.max_rank) return Error{ErrorCode::OutOfRange, 0};
        if (rcount == 0u) {
            entry.dims.push_back(0u);
            entry.dims.push_back(0u);
        } else {
            const auto* u = reinterpret_cast<const u64*>(raw_dims.data());
            for (usize i = 0u; i < rcount; ++i) {
                if (u[i] > as<u64>(Limits<usize>::kMax)) return Error{ErrorCode::OutOfRange, 0};
                entry.dims.push_back(as<usize>(u[i]));
            }
            if (entry.dims.size() == 1u) entry.dims.push_back(0u);
        }
        entry.kind = is_object ? MatClass::Object : kind;
        entry.approx_uncompressed_bytes = 0u;
        return entry;
    }

    KEEL_TRY_ASSIGN(entry.dims, reverse_c_dims_to_matlab(sp.dims(), opts.max_rank, dst_alloc));
    const usize numel = toc_numel_checked(entry.dims.as_ref());

    if (kind == MatClass::Cell || dt.kind == hdf5::TypeClass::Reference) {
        entry.kind = MatClass::Cell;
        usize est = 0u;
        if (checked_mul(numel, usize{8u}, est)) entry.approx_uncompressed_bytes = est;
        return entry;
    }

    if (dt.is_fixed_string() || dt.is_vlen_string()) {
        if (numel <= 1u) {
            entry.kind = MatClass::Char;
            const usize char_len = dt.is_fixed_string() ? as<usize>(dt.byte_size) : usize{1u};
            entry.dims.clear();
            entry.dims.push_back(1u);
            entry.dims.push_back(char_len);
            entry.approx_uncompressed_bytes = char_len * 2u;
        } else {
            entry.kind = MatClass::Cell;
            usize est = 0u;
            if (checked_mul(numel, usize{16u}, est)) entry.approx_uncompressed_bytes = est;
        }
        return entry;
    }

    if (dt.kind == hdf5::TypeClass::Compound && dt.members.size() == 2u) {
        if (!class_is_numeric(kind)) kind = MatClass::Double;
        entry.kind = kind;
        entry.is_complex = true;
    } else {
        entry.kind = kind;
    }

    const usize elem_sz = class_element_bytes(entry.kind);
    usize plane_bytes = 0u;
    if (elem_sz > 0u && checked_mul(numel, elem_sz, plane_bytes)) {
        usize total_bytes = plane_bytes;
        if (entry.is_complex) {
            if (!checked_mul(plane_bytes, usize{2u}, total_bytes)) total_bytes = plane_bytes;
        }
        entry.approx_uncompressed_bytes = total_bytes;
    }
    return entry;
}

[[nodiscard]] Result<MatVarTocEntry> inspect_mat73_group_toc(const hdf5::Group& grp, StringRef vname,
                                                             const MatReadOptions& opts, Arena& tmp_arena,
                                                             Allocator* dst_alloc) {
    ArenaTemp scratch = tmp_arena.begin_temp();
    const Optional<String> cls_attr = read_ascii_attr_opt(grp, "MATLAB_class", scratch.allocator());
    const Optional<u64> sparse_nrows = read_u64_attr_opt(grp, "MATLAB_sparse", scratch.allocator());
    const Optional<i64> obj_dec = read_i64_attr_opt(grp, "MATLAB_object_decode", scratch.allocator());

    MatVarTocEntry entry(dst_alloc);
    entry.name = String::from(vname, dst_alloc);

    if (sparse_nrows.has_value()) {
        if (*sparse_nrows > as<u64>(Limits<usize>::kMax)) return Error{ErrorCode::OutOfRange, 0};
        const usize nrows = as<usize>(*sparse_nrows);
        usize ncols = 0u;
        if (grp.exists("jc")) {
            KEEL_TRY_ASSIGN(hdf5::Dataset jc_ds, grp.open_dataset("jc"));
            KEEL_TRY_ASSIGN(hdf5::Dataspace jc_sp, jc_ds.dataspace(scratch.allocator()));
            u64 jc_len = jc_sp.dims().empty() ? 1u : 1u;
            for (usize d = 0u; d < jc_sp.dims().size(); ++d) jc_len *= jc_sp.dims()[d];
            if (jc_len < 1u || jc_len - 1u > as<u64>(Limits<usize>::kMax)) return Error{ErrorCode::InvalidData, 0};
            ncols = as<usize>(jc_len - 1u);
        }
        entry.kind = MatClass::Sparse;
        entry.dims.push_back(nrows);
        entry.dims.push_back(ncols);

        usize nnz = 0u;
        if (grp.exists("ir")) {
            KEEL_TRY_ASSIGN(hdf5::Dataset ir_ds, grp.open_dataset("ir"));
            KEEL_TRY_ASSIGN(hdf5::Dataspace ir_sp, ir_ds.dataspace(scratch.allocator()));
            u64 ir_len = ir_sp.dims().empty() ? 0u : 1u;
            for (usize d = 0u; d < ir_sp.dims().size(); ++d) ir_len *= ir_sp.dims()[d];
            if (ir_len <= as<u64>(Limits<usize>::kMax)) nnz = as<usize>(ir_len);
        }
        const bool is_log_sparse = (cls_attr.has_value() && cls_attr->as_ref() == "logical");
        if (grp.exists("data")) {
            KEEL_TRY_ASSIGN(hdf5::Dataset d_ds, grp.open_dataset("data"));
            KEEL_TRY_ASSIGN(hdf5::Datatype d_dt, d_ds.datatype(scratch.allocator()));
            if (!is_log_sparse && d_dt.kind == hdf5::TypeClass::Compound && d_dt.members.size() == 2u) {
                entry.is_complex = true;
            }
        }
        const usize val_sz = (is_log_sparse ? usize{1u} : usize{8u}) * (entry.is_complex ? usize{2u} : usize{1u});
        usize nz_bytes = 0u;
        if (checked_mul(nnz, val_sz + 4u, nz_bytes)) {
            entry.approx_uncompressed_bytes = nz_bytes + (ncols + 1u) * 4u;
        }
        return entry;
    }

    const bool is_object = obj_dec.has_value() || (cls_attr.has_value() && cls_attr->as_ref() != "struct");
    entry.kind = is_object ? MatClass::Object : MatClass::Struct;
    if (is_object && cls_attr.has_value()) {
        entry.class_name = String::from(cls_attr->as_ref(), dst_alloc);
    }

    KEEL_TRY_ASSIGN(Array<String> fnames, read_matlab_fields_attr(grp, scratch.allocator()));
    if (fnames.empty()) {
        KEEL_TRY_ASSIGN(Array<hdf5::LinkInfo> links,
                        grp.list_links(hdf5::IndexField::CreationOrder, hdf5::IterOrder::Increasing, scratch.allocator()));
        for (usize i = 0u; i < links.size(); ++i) fnames.push_back(links[i].name.clone(scratch.allocator()));
    }

    bool is_multi_struct = false;
    if (!fnames.empty() && grp.exists(fnames[0].as_ref())) {
        KEEL_TRY_ASSIGN(hdf5::ObjectInfo first_oi, grp.child_object_info(fnames[0].as_ref()));
        if (first_oi.type == hdf5::ObjectType::Dataset) {
            KEEL_TRY_ASSIGN(hdf5::Dataset fds0, grp.open_dataset(fnames[0].as_ref()));
            KEEL_TRY_ASSIGN(hdf5::Datatype fdt0, fds0.datatype(scratch.allocator()));
            if (fdt0.kind == hdf5::TypeClass::Reference && !fds0.has_attribute("MATLAB_class")) {
                is_multi_struct = true;
                KEEL_TRY_ASSIGN(hdf5::Dataspace fsp0, fds0.dataspace(scratch.allocator()));
                KEEL_TRY_ASSIGN(entry.dims, reverse_c_dims_to_matlab(fsp0.dims(), opts.max_rank, dst_alloc));
            }
        }
    }
    if (!is_multi_struct) {
        entry.dims.push_back(1u);
        entry.dims.push_back(1u);
    }

    const usize numel = toc_numel_checked(entry.dims.as_ref());
    usize slots = 0u;
    if (checked_mul(numel, fnames.size(), slots)) {
        usize est = 0u;
        if (checked_mul(slots, usize{64u}, est)) entry.approx_uncompressed_bytes = est;
    }
    return entry;
}

void extract_mat73_header_text(ByteRef header_prefix, String& out_hdr, Allocator* dst_alloc) {
    if (header_prefix.size() >= 128u &&
        ((header_prefix[126] == as<u8>('I') && header_prefix[127] == as<u8>('M')) ||
         (header_prefix[126] == as<u8>('M') && header_prefix[127] == as<u8>('I')))) {
        usize hlen = 116u;
        while (hlen > 0u && (header_prefix[hlen - 1u] == 0u || header_prefix[hlen - 1u] == as<u8>(' '))) --hlen;
        out_hdr = String::from(StringRef(reinterpret_cast<const char*>(header_prefix.data()), hlen), dst_alloc);
    } else {
        out_hdr = String::from("MATLAB 7.3 MAT-file (HDF5)", dst_alloc);
    }
}

} // namespace

[[nodiscard]] bool is_mat73_bytes(ByteRef bytes) noexcept {
    if (has_hdf5_sig_at(bytes, 0u) || has_hdf5_sig_at(bytes, 512u)) return true;
    if (bytes.size() >= 128u &&
        ((bytes[126] == as<u8>('I') && bytes[127] == as<u8>('M') && bytes[124] == 0x00u && bytes[125] == 0x02u) ||
         (bytes[126] == as<u8>('M') && bytes[127] == as<u8>('I') && bytes[124] == 0x02u && bytes[125] == 0x00u))) {
        return true;
    }
    return false;
}

[[nodiscard]] bool is_mat73_reader(const ByteReader& reader) noexcept {
    u8 probe[520] = {};
    auto n = reader.read_at(0u, MutByteRef(probe, sizeof(probe)));
    if (!n.is_ok() || *n < 8u) return false;
    return is_mat73_bytes(ByteRef(probe, *n));
}

[[nodiscard]] Result<MatToc> read_mat73_toc(const ByteReader& reader, const MatReadOptions& opts, Allocator* alloc) {
    Allocator* dst_alloc = resolve_alloc(alloc);
    u8 probe[520] = {};
    KEEL_TRY_ASSIGN(usize probe_n, reader.read_at(0u, MutByteRef(probe, sizeof(probe))));
    const ByteRef prefix(probe, probe_n);

    hdf5::FileAccessProps fapl{};
    fapl.max_decompress_bytes = opts.max_decompress_bytes;
    fapl.max_nesting_depth = opts.max_nesting_depth;
    KEEL_TRY_ASSIGN(hdf5::File h5f, hdf5::File::open_reader(reader, fapl, dst_alloc));

    MatToc out(dst_alloc);
    out.version = MatVersion::V73;
    out.big_endian = false;
    extract_mat73_header_text(prefix, out.header_text, dst_alloc);

    Arena tmp_arena(64ULL * 1024ULL);
    const hdf5::Group root = h5f.root();
    KEEL_TRY_ASSIGN(Array<hdf5::LinkInfo> links,
                    root.list_links(hdf5::IndexField::Name, hdf5::IterOrder::Increasing, tmp_arena.allocator()));

    for (usize i = 0u; i < links.size(); ++i) {
        const StringRef vname = links[i].name.as_ref();
        if (vname.empty() || vname[0] == '#') continue;
        if (!root.exists(vname)) continue;

        KEEL_TRY_ASSIGN(hdf5::ObjectInfo oi, root.child_object_info(vname));
        if (oi.type == hdf5::ObjectType::Dataset) {
            KEEL_TRY_ASSIGN(hdf5::Dataset ds, root.open_dataset(vname));
            KEEL_TRY_ASSIGN(MatVarTocEntry entry, inspect_mat73_dataset_toc(ds, vname, opts, tmp_arena, dst_alloc));
            out.vars.push_back(keel::move(entry));
        } else if (oi.type == hdf5::ObjectType::Group) {
            KEEL_TRY_ASSIGN(hdf5::Group grp, root.open_group(vname));
            KEEL_TRY_ASSIGN(MatVarTocEntry entry, inspect_mat73_group_toc(grp, vname, opts, tmp_arena, dst_alloc));
            out.vars.push_back(keel::move(entry));
        }
    }
    return out;
}

[[nodiscard]] Result<MatVar> read_mat73_variable(const ByteReader& reader, StringRef name,
                                                 const MatReadOptions& opts, Allocator* alloc) {
    if (name.empty() || name[0] == '#') return Error{ErrorCode::NotFound, 0};
    Allocator* dst_alloc = resolve_alloc(alloc);
    hdf5::FileAccessProps fapl{};
    fapl.max_decompress_bytes = opts.max_decompress_bytes;
    fapl.max_nesting_depth = opts.max_nesting_depth;
    KEEL_TRY_ASSIGN(hdf5::File h5f, hdf5::File::open_reader(reader, fapl, dst_alloc));

    const hdf5::Group root = h5f.root();
    if (!root.exists(name)) return Error{ErrorCode::NotFound, 0};

    Arena tmp_arena(kMat73ArenaReserveBytes);
    Mat73ReadCtx ctx{h5f, opts, tmp_arena, dst_alloc};
    KEEL_TRY_ASSIGN(hdf5::ObjectInfo oi, root.child_object_info(name));
    MatArray val(dst_alloc);
    if (oi.type == hdf5::ObjectType::Dataset) {
        KEEL_TRY_ASSIGN(hdf5::Dataset ds, root.open_dataset(name));
        KEEL_TRY_ASSIGN(val, read_mat73_dataset(ctx, ds, 0u));
    } else if (oi.type == hdf5::ObjectType::Group) {
        KEEL_TRY_ASSIGN(hdf5::Group grp, root.open_group(name));
        KEEL_TRY_ASSIGN(val, read_mat73_group(ctx, grp, 0u));
    } else {
        return Error{ErrorCode::InvalidData, 0};
    }

    if (root.exists("#subsystem#")) {
        if (auto sub_grp = root.open_group("#subsystem#"); sub_grp.is_ok() && sub_grp->exists("MCOS")) {
            if (auto mcos_ds = sub_grp->open_dataset("MCOS"); mcos_ds.is_ok()) {
                Mat73ReadCtx sctx{h5f, opts, tmp_arena, tmp_arena.allocator()};
                if (auto fw_cells = read_mat73_dataset(sctx, *mcos_ds, 0u);
                    fw_cells.is_ok() && fw_cells->kind == MatClass::Cell) {
                    resolve_mcos_tree(val, *fw_cells, false, opts.max_nesting_depth, dst_alloc);
                }
            }
        }
    }
    return MatVar(String::from(name, dst_alloc), keel::move(val));
}

[[nodiscard]] Result<MatFile> decode_mat73(ByteRef bytes, const MatReadOptions& opts, Allocator* alloc) {
    Allocator* dst_alloc = resolve_alloc(alloc);
    hdf5::FileAccessProps fapl{};
    fapl.max_decompress_bytes = opts.max_decompress_bytes;
    fapl.max_nesting_depth = opts.max_nesting_depth;

    MemoryReader mreader(bytes);
    KEEL_TRY_ASSIGN(hdf5::File h5f, hdf5::File::open_reader(mreader, fapl, dst_alloc));
    return decode_mat73_opened(h5f, bytes, opts, dst_alloc);
}

[[nodiscard]] Optional<Result<MatFile>> try_read_mat73_file(StringRef path, const MatReadOptions& opts,
                                                            Allocator* alloc) {
    auto fstore = hdf5::FileStore::open(path, hdf5::OpenMode::ReadOnly);
    if (!fstore.is_ok()) return kNullOpt;
    u8 probe[520] = {};
    auto n = fstore->read_at(0u, MutByteRef(probe, sizeof(probe)));
    if (!n.is_ok() || *n < 8u) return kNullOpt;
    const ByteRef prefix(probe, *n);
    if (!is_mat73_bytes(prefix)) return kNullOpt;

    Allocator* dst_alloc = resolve_alloc(alloc);
    hdf5::FileAccessProps fapl{};
    fapl.max_decompress_bytes = opts.max_decompress_bytes;
    fapl.max_nesting_depth = opts.max_nesting_depth;

    auto h5f = hdf5::File::open_store(
        SmallPtr<hdf5::ReadWriteStore>::make_in<hdf5::FileStore>(dst_alloc, keel::move(*fstore)),
        hdf5::OpenMode::ReadOnly, fapl, dst_alloc);
    if (!h5f.is_ok()) return Result<MatFile>(h5f.error());
    return decode_mat73_opened(*h5f, prefix, opts, dst_alloc);
}

[[nodiscard]] Result<Array<u8>> encode_mat73(ArrayRef<MatVar> vars, const MatWriteOptions& opts, Allocator* alloc) {
    Allocator* dst_alloc = resolve_alloc(alloc);
    Array<u8> out(dst_alloc);
    out.resize(512u, 0u);

    hdf5::FileCreateProps fcpl{};
    fcpl.userblock_size = 512u;
    hdf5::FileAccessProps fapl{};
    fapl.libver_low = hdf5::LibVer::Earliest;

    {
        Arena tmp_arena(kMat73ArenaReserveBytes);
        KEEL_TRY_ASSIGN(
            hdf5::File h5f,
            hdf5::File::create_in_store(SmallPtr<hdf5::ReadWriteStore>::make<DirectArrayStore>(out), fcpl, fapl));
        hdf5::Group root = h5f.root();
        Mat73WriteCtx ctx{h5f, tmp_arena, hdf5::Group{}, false, 0u, opts.compression_level};
        for (usize i = 0u; i < vars.size(); ++i) {
            if (vars[i].name.empty()) continue;
            KEEL_TRY(write_mat73_node(ctx, root, vars[i].name.as_ref(), StringRef{}, vars[i].value, false));
        }
        KEEL_TRY(h5f.close());
    }

    stamp_mat73_userblock(MutByteRef(out.data(), 512u), opts.header_text);
    return out;
}

[[nodiscard]] Error write_mat73_file(StringRef path, ArrayRef<MatVar> vars, const MatWriteOptions& opts) {
    Arena tmp_arena(kMat73ArenaReserveBytes);
    hdf5::FileCreateProps fcpl{};
    fcpl.userblock_size = 512u;
    hdf5::FileAccessProps fapl{};
    fapl.libver_low = hdf5::LibVer::Earliest;

    KEEL_TRY_ASSIGN(hdf5::File h5f, hdf5::File::create(path, hdf5::CreateMode::Truncate, fcpl, fapl));
    hdf5::Group root = h5f.root();
    Mat73WriteCtx ctx{h5f, tmp_arena, hdf5::Group{}, false, 0u, opts.compression_level};
    for (usize i = 0u; i < vars.size(); ++i) {
        if (vars[i].name.empty()) continue;
        KEEL_TRY(write_mat73_node(ctx, root, vars[i].name.as_ref(), StringRef{}, vars[i].value, false));
    }

    u8 hdr512[512];
    stamp_mat73_userblock(MutByteRef(hdr512, 512u), opts.header_text);
    KEEL_TRY(h5f.write_userblock(ByteRef(hdr512, 512u)));
    return h5f.close();
}

} // namespace keel::matfile::detail
