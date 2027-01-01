#include "keel/matfile.h"

#include "mat_mcos.hpp"

#include "keel/arena.h"
#include "keel/bits.h"
#include "keel/compress.h"
#include "keel/fs.h"
#include "keel/math.h"

namespace keel::matfile {

namespace {

// ============================================================================
// MAT5 Binary Constants
// ============================================================================

enum Mat5DataType : u32 {
    kMiInt8 = 1,
    kMiUint8 = 2,
    kMiInt16 = 3,
    kMiUint16 = 4,
    kMiInt32 = 5,
    kMiUint32 = 6,
    kMiSingle = 7,
    kMiDouble = 9,
    kMiInt64 = 12,
    kMiUint64 = 13,
    kMiMatrix = 14,
    kMiCompressed = 15,
    kMiUtf8 = 16,
    kMiUtf16 = 17,
    kMiUtf32 = 18,
};

enum Mat5ArrayClass : u8 {
    kMxCellClass = 1,
    kMxStructClass = 2,
    kMxObjectClass = 3,
    kMxCharClass = 4,
    kMxSparseClass = 5,
    kMxDoubleClass = 6,
    kMxSingleClass = 7,
    kMxInt8Class = 8,
    kMxUint8Class = 9,
    kMxInt16Class = 10,
    kMxUint16Class = 11,
    kMxInt32Class = 12,
    kMxUint32Class = 13,
    kMxInt64Class = 14,
    kMxUint64Class = 15,
    kMxFunctionClass = 16,
    kMxOpaqueClass = 17,
};

inline constexpr u8 kMat5FlagLogical = 0x02u;
inline constexpr u8 kMat5FlagComplex = 0x08u;

inline Allocator* resolve_alloc(Allocator* alloc) noexcept {
    return alloc ? alloc : default_allocator();
}

[[nodiscard]] bool checked_mul(usize a, usize b, usize& out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > Limits<usize>::kMax / b) return false;
    out = a * b;
    return true;
}

[[nodiscard]] bool checked_numel(ArrayRef<usize> dims, usize& out) noexcept {
    if (dims.empty()) {
        out = 0;
        return true;
    }
    usize acc = 1;
    for (usize i = 0; i < dims.size(); ++i) {
        if (!checked_mul(acc, dims[i], acc)) return false;
    }
    out = acc;
    return true;
}

[[nodiscard]] Array<usize> normalize_dims(ArrayRef<usize> dims, Allocator* alloc) {
    Array<usize> out(resolve_alloc(alloc));
    if (dims.empty()) {
        out.push_back(0);
        out.push_back(0);
        return out;
    }
    out.reserve(dims.size() < 2 ? 2 : dims.size());
    for (usize i = 0; i < dims.size(); ++i) out.push_back(dims[i]);
    if (out.size() == 1) out.push_back(1);
    return out;
}

// UB-free float-to-integer clamping for untrusted/fuzzed numeric widening paths.
template <typename IntT>
[[nodiscard]] IntT safe_f64_to_int(f64 v) noexcept {
    if (!keel::is_finite(v)) {
        if (keel::is_nan(v)) return static_cast<IntT>(0);
        return (v < 0.0) ? Limits<IntT>::kMin : Limits<IntT>::kMax;
    }
    const f64 lo = as<f64>(Limits<IntT>::kMin);
    const f64 hi = as<f64>(Limits<IntT>::kMax);
    if (v <= lo) return Limits<IntT>::kMin;
    if (v >= hi) return Limits<IntT>::kMax;
    return static_cast<IntT>(v);
}

// Decodes UTF-8 bytes into UTF-16 code units (BMP + surrogate pairs, U+FFFD on invalid bytes).
void decode_utf8_to_utf16(const u8* src, usize src_len, Array<u16>& out) {
    out.clear();
    usize i = 0;
    while (i < src_len) {
        const u8 b0 = src[i];
        u32 cp = 0xFFFDu;
        if (b0 < 0x80u) {
            cp = b0;
            i += 1;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < src_len && (src[i + 1] & 0xC0u) == 0x80u) {
            cp = ((as<u32>(b0) & 0x1Fu) << 6) | (as<u32>(src[i + 1]) & 0x3Fu);
            if (cp < 0x80u) cp = 0xFFFDu;
            i += 2;
        } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < src_len && (src[i + 1] & 0xC0u) == 0x80u &&
                   (src[i + 2] & 0xC0u) == 0x80u) {
            cp = ((as<u32>(b0) & 0x0Fu) << 12) | ((as<u32>(src[i + 1]) & 0x3Fu) << 6) |
                 (as<u32>(src[i + 2]) & 0x3Fu);
            if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) cp = 0xFFFDu;
            i += 3;
        } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < src_len && (src[i + 1] & 0xC0u) == 0x80u &&
                   (src[i + 2] & 0xC0u) == 0x80u && (src[i + 3] & 0xC0u) == 0x80u) {
            cp = ((as<u32>(b0) & 0x07u) << 18) | ((as<u32>(src[i + 1]) & 0x3Fu) << 12) |
                 ((as<u32>(src[i + 2]) & 0x3Fu) << 6) | (as<u32>(src[i + 3]) & 0x3Fu);
            if (cp < 0x10000u || cp > 0x10FFFFu) cp = 0xFFFDu;
            i += 4;
        } else {
            i += 1;
        }

        if (cp <= 0xFFFFu) {
            out.push_back(as<u16>(cp));
        } else {
            const u32 v = cp - 0x10000u;
            out.push_back(as<u16>(0xD800u | (v >> 10)));
            out.push_back(as<u16>(0xDC00u | (v & 0x3FFu)));
        }
    }
}

void encode_utf16_to_utf8(ArrayRef<u16> u16s, String& out) {
    usize i = 0;
    while (i < u16s.size()) {
        u32 cp = u16s[i++];
        if (cp >= 0xD800u && cp <= 0xDBFFu && i < u16s.size()) {
            const u32 lo = u16s[i];
            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                ++i;
            } else {
                cp = 0xFFFDu;
            }
        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            cp = 0xFFFDu;
        }

        if (cp < 0x80u) {
            out.push_back(as<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(as<char>(0xC0u | (cp >> 6)));
            out.push_back(as<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(as<char>(0xE0u | (cp >> 12)));
            out.push_back(as<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(as<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(as<char>(0xF0u | (cp >> 18)));
            out.push_back(as<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(as<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(as<char>(0x80u | (cp & 0x3Fu)));
        }
    }
}

[[nodiscard]] usize mat5_type_element_bytes(u32 mi_type) noexcept {
    switch (mi_type) {
        case kMiInt8:
        case kMiUint8:
        case kMiUtf8:
            return 1;
        case kMiInt16:
        case kMiUint16:
        case kMiUtf16:
            return 2;
        case kMiInt32:
        case kMiUint32:
        case kMiSingle:
        case kMiUtf32:
            return 4;
        case kMiDouble:
        case kMiInt64:
        case kMiUint64:
            return 8;
        default:
            return 0;
    }
}

// ============================================================================
// Binary Writer & Reader Helpers
// ============================================================================

class MatWriter {
public:
    Array<u8> bytes;

    explicit MatWriter(Allocator* alloc = nullptr) noexcept : bytes(resolve_alloc(alloc)) {}

    void write_u8(u8 v) { bytes.push_back(v); }

    void write_u16_le(u16 v) {
        bytes.push_back(as<u8>(v & 0xFFu));
        bytes.push_back(as<u8>((v >> 8) & 0xFFu));
    }

    void write_u32_le(u32 v) {
        bytes.push_back(as<u8>(v & 0xFFu));
        bytes.push_back(as<u8>((v >> 8) & 0xFFu));
        bytes.push_back(as<u8>((v >> 16) & 0xFFu));
        bytes.push_back(as<u8>((v >> 24) & 0xFFu));
    }

    void write_bytes(const void* data, usize count) {
        if (count == 0 || data == nullptr) return;
        const auto* p = static_cast<const u8*>(data);
        bytes.append(ArrayRef<u8>(p, count));
    }

    void write_tag(u32 type, const void* data, u32 byte_count) {
        if (byte_count > 0 && byte_count <= 4 && type != kMiCompressed && type != kMiMatrix) {
            const u32 tag = ((byte_count & 0xFFFFu) << 16) | (type & 0xFFFFu);
            write_u32_le(tag);
            u8 buf[4] = {0, 0, 0, 0};
            if (data != nullptr) {
                keel::mem_copy(buf, data, byte_count);
            }
            write_bytes(buf, 4);
        } else {
            write_u32_le(type);
            write_u32_le(byte_count);
            if (byte_count > 0 && data != nullptr) {
                write_bytes(data, byte_count);
            }
            if (type != kMiCompressed) {
                const usize bc = as<usize>(byte_count);
                const usize pad = ((bc + 7u) & ~usize{7u}) - bc;
                for (usize i = 0; i < pad; ++i) write_u8(0);
            }
        }
    }
};

struct MatTag {
    u32 type = 0;
    u32 byte_count = 0;
    const u8* payload = nullptr;
    usize total_advance = 0;
};

class MatReader {
public:
    const u8* data = nullptr;
    usize len = 0;
    usize pos = 0;
    bool big_endian = false;

    MatReader(const u8* d, usize l, bool be = false) noexcept : data(d), len(l), pos(0), big_endian(be) {}

    [[nodiscard]] bool eof() const noexcept { return pos >= len; }
    [[nodiscard]] usize remaining() const noexcept { return (pos <= len) ? (len - pos) : 0; }

    [[nodiscard]] u16 peek_u16(const u8* p) const noexcept {
        if (big_endian) {
            return as<u16>((as<u16>(p[0]) << 8) | as<u16>(p[1]));
        }
        return as<u16>(as<u16>(p[0]) | (as<u16>(p[1]) << 8));
    }

    [[nodiscard]] u32 peek_u32(const u8* p) const noexcept {
        if (big_endian) {
            return (as<u32>(p[0]) << 24) | (as<u32>(p[1]) << 16) |
                   (as<u32>(p[2]) << 8) | as<u32>(p[3]);
        }
        return as<u32>(p[0]) | (as<u32>(p[1]) << 8) | (as<u32>(p[2]) << 16) |
               (as<u32>(p[3]) << 24);
    }

    void read_scalar_bytes(const u8* p, usize sz, void* dst) const noexcept {
        if (big_endian) {
            auto* d = static_cast<u8*>(dst);
            for (usize k = 0; k < sz; ++k) d[k] = p[sz - 1 - k];
        } else {
            keel::mem_copy(dst, p, sz);
        }
    }

    [[nodiscard]] Result<MatTag> read_tag() noexcept {
        if (pos > len || len - pos < 8) return ErrorCode::EndOfFile;
        const u32 tag0 = peek_u32(data + pos);

        MatTag t;
        if ((tag0 >> 16) != 0u) {
            // Small Data Element Format (SDEF).
            t.type = tag0 & 0xFFFFu;
            t.byte_count = (tag0 >> 16) & 0xFFFFu;
            if (t.byte_count > 4u) return ErrorCode::InvalidData;
            t.payload = data + pos + 4;
            t.total_advance = 8;
            pos += 8;
        } else {
            t.type = tag0;
            t.byte_count = peek_u32(data + pos + 4);
            const usize bc = as<usize>(t.byte_count);
            const usize avail_after_hdr = len - pos - 8;
            if (bc > avail_after_hdr) return ErrorCode::InvalidData;
            t.payload = data + pos + 8;

            usize padded = (bc + 7u) & ~usize{7u};
            if (t.type == kMiCompressed) {
                const usize unpadded_end = pos + 8 + bc;
                if (unpadded_end == len) {
                    padded = bc;
                } else if (len - unpadded_end >= 8) {
                    const u32 next_type = peek_u32(data + unpadded_end);
                    if (next_type == kMiCompressed || next_type == kMiMatrix) {
                        padded = bc;
                    }
                }
            }
            if (padded > avail_after_hdr) padded = bc;
            t.total_advance = 8 + padded;
            pos += t.total_advance;
        }
        return t;
    }
};

// ============================================================================
// MAT5 Encoding
// ============================================================================

[[nodiscard]] u8 mat_class_to_mx(MatClass kind) noexcept {
    switch (kind) {
        case MatClass::Double: return kMxDoubleClass;
        case MatClass::Single: return kMxSingleClass;
        case MatClass::Int8: return kMxInt8Class;
        case MatClass::Uint8: return kMxUint8Class;
        case MatClass::Int16: return kMxInt16Class;
        case MatClass::Uint16: return kMxUint16Class;
        case MatClass::Int32: return kMxInt32Class;
        case MatClass::Uint32: return kMxUint32Class;
        case MatClass::Int64: return kMxInt64Class;
        case MatClass::Uint64: return kMxUint64Class;
        case MatClass::Logical: return kMxUint8Class;
        case MatClass::Char: return kMxCharClass;
        case MatClass::Cell: return kMxCellClass;
        case MatClass::Struct: return kMxStructClass;
        case MatClass::Object: return kMxObjectClass;
        case MatClass::Sparse: return kMxSparseClass;
    }
    return kMxDoubleClass;
}

[[nodiscard]] Mat5DataType mat_class_to_mi(MatClass kind) noexcept {
    switch (kind) {
        case MatClass::Double: return kMiDouble;
        case MatClass::Single: return kMiSingle;
        case MatClass::Int8: return kMiInt8;
        case MatClass::Uint8:
        case MatClass::Logical: return kMiUint8;
        case MatClass::Int16: return kMiInt16;
        case MatClass::Uint16: return kMiUint16;
        case MatClass::Int32: return kMiInt32;
        case MatClass::Uint32: return kMiUint32;
        case MatClass::Int64: return kMiInt64;
        case MatClass::Uint64: return kMiUint64;
        case MatClass::Char: return kMiUtf16;
        default: return kMiDouble;
    }
}

[[nodiscard]] Error encode_mat5_matrix(MatWriter& mw, StringRef name, const MatArray& arr,
                                       Allocator* scratch_alloc) {
    MatWriter inner(scratch_alloc);

    // 1. Array Flags
    const u8 array_class = mat_class_to_mx(arr.kind);
    u8 flags = 0;
    if (arr.kind == MatClass::Logical) flags |= kMat5FlagLogical;
    if (arr.is_complex) flags |= kMat5FlagComplex;

    u32 nzmax_word = 0;
    if (arr.kind == MatClass::Sparse && arr.composite) {
        // MATLAB requires nzmax >= 1 even for all-zero sparse matrices.
        const usize nz = arr.composite->sparse_nzmax > 0 ? arr.composite->sparse_nzmax : usize{1};
        nzmax_word = as<u32>(nz);
    }
    const u32 flags_buf[2] = {
        as<u32>(array_class) | (as<u32>(flags) << 8),
        nzmax_word,
    };
    inner.write_tag(kMiUint32, flags_buf, 8);

    // 2. Dimensions Array (at least 2 dims, strip trailing singletons above rank 2)
    usize nd = arr.dims.size();
    while (nd > 2 && arr.dims[nd - 1] == 1) --nd;
    if (nd < 2) nd = 2;

    Array<i32> dims_i32(nd, i32{1}, scratch_alloc);
    for (usize i = 0; i < nd; ++i) {
        const usize di = (i < arr.dims.size()) ? arr.dims[i] : (arr.dims.empty() ? usize{0} : usize{1});
        if (di > as<usize>(Limits<i32>::kMax)) return ErrorCode::OutOfRange;
        dims_i32[i] = as<i32>(di);
    }
    inner.write_tag(kMiInt32, dims_i32.data(), as<u32>(dims_i32.size() * sizeof(i32)));

    // 3. Array Name
    if (name.size() > as<usize>(Limits<u32>::kMax)) return ErrorCode::OutOfRange;
    inner.write_tag(kMiInt8, name.data(), as<u32>(name.size()));

    // 4. Data Sub-elements
    const usize n_elems = arr.numel();

    if (arr.kind == MatClass::Cell) {
        const usize n_cells = arr.num_cells();
        MatArray empty_placeholder(scratch_alloc);
        for (usize i = 0; i < n_elems; ++i) {
            const MatArray& elem = (i < n_cells) ? arr.composite->items[i] : empty_placeholder;
            const Error err = encode_mat5_matrix(inner, StringRef(), elem, scratch_alloc);
            if (!err.is_ok()) return err;
        }
    } else if (arr.kind == MatClass::Struct || arr.kind == MatClass::Object) {
        if (arr.kind == MatClass::Object) {
            const StringRef cname = arr.object_class_name();
            inner.write_tag(kMiInt8, cname.data(), as<u32>(cname.size()));
        }

        const ArrayRef<String> fnames = arr.field_names();
        const usize n_fields = fnames.size();

        // Compute fixed field-name slot width (MAT5 default 32, or longer if any name >= 32 bytes).
        u32 slot_len = 32;
        for (usize fi = 0; fi < n_fields; ++fi) {
            const usize needed = fnames[fi].size() + 1;
            if (needed > as<usize>(slot_len)) {
                slot_len = as<u32>((needed + 3u) & ~usize{3u});
            }
        }
        const i32 slot_len_i32 = as<i32>(slot_len);
        inner.write_tag(kMiInt32, &slot_len_i32, sizeof(i32));

        Array<u8> name_table(n_fields * as<usize>(slot_len), u8{0}, scratch_alloc);
        for (usize fi = 0; fi < n_fields; ++fi) {
            const usize copy_len = keel::min(fnames[fi].size(), as<usize>(slot_len) - 1);
            if (copy_len > 0) {
                keel::mem_copy(name_table.data() + fi * as<usize>(slot_len), fnames[fi].data(), copy_len);
            }
        }
        inner.write_tag(kMiInt8, name_table.data(), as<u32>(name_table.size()));

        MatArray empty_placeholder(scratch_alloc);
        for (usize ei = 0; ei < n_elems; ++ei) {
            for (usize fi = 0; fi < n_fields; ++fi) {
                const Optional<const MatArray&> fv = arr.field(ei, fi);
                const Error err = encode_mat5_matrix(inner, StringRef(), fv ? *fv : empty_placeholder, scratch_alloc);
                if (!err.is_ok()) return err;
            }
        }
    } else if (arr.kind == MatClass::Sparse) {
        if (!arr.composite) return ErrorCode::InvalidArgument;
        const auto& ir = arr.composite->sparse_ir;
        const auto& jc = arr.composite->sparse_jc;
        const usize expected_jc = arr.cols() + 1;
        if (jc.size() != expected_jc) return ErrorCode::InvalidArgument;
        inner.write_tag(kMiInt32, ir.data(), as<u32>(ir.size() * sizeof(u32)));
        inner.write_tag(kMiInt32, jc.data(), as<u32>(jc.size() * sizeof(u32)));
        inner.write_tag(kMiDouble, arr.data.data(), as<u32>(arr.data.size()));
        if (arr.is_complex) {
            inner.write_tag(kMiDouble, arr.imag_data.data(), as<u32>(arr.imag_data.size()));
        }
    } else if (arr.kind == MatClass::Char) {
        if (arr.data.size() > as<usize>(Limits<u32>::kMax)) return ErrorCode::OutOfRange;
        inner.write_tag(kMiUtf16, arr.data.data(), as<u32>(arr.data.size()));
    } else {
        // Dense numeric or logical.
        const Mat5DataType dt = mat_class_to_mi(arr.kind);
        if (arr.data.size() > as<usize>(Limits<u32>::kMax)) return ErrorCode::OutOfRange;
        inner.write_tag(dt, arr.data.data(), as<u32>(arr.data.size()));
        if (arr.is_complex) {
            if (arr.imag_data.size() > as<usize>(Limits<u32>::kMax)) return ErrorCode::OutOfRange;
            inner.write_tag(dt, arr.imag_data.data(), as<u32>(arr.imag_data.size()));
        }
    }

    if (inner.bytes.size() > as<usize>(Limits<u32>::kMax)) return ErrorCode::OutOfRange;
    mw.write_tag(kMiMatrix, inner.bytes.data(), as<u32>(inner.bytes.size()));
    return Error::ok();
}

// ============================================================================
// MAT5 Decoding
// ============================================================================

[[nodiscard]] Result<f64> read_tag_elem_as_f64(const MatReader& ir, const MatTag& tag, usize idx) noexcept {
    if (tag.payload == nullptr) return ErrorCode::EndOfFile;
    const usize avail = as<usize>(tag.byte_count);
    auto check_bounds = [avail](usize idx0, usize sz) noexcept -> bool {
        return idx0 <= avail / sz && (avail - idx0 * sz) >= sz;
    };

    switch (tag.type) {
        case kMiDouble: {
            if (!check_bounds(idx, 8)) return ErrorCode::EndOfFile;
            f64 v = 0.0;
            ir.read_scalar_bytes(tag.payload + idx * 8, 8, &v);
            return v;
        }
        case kMiSingle: {
            if (!check_bounds(idx, 4)) return ErrorCode::EndOfFile;
            f32 v = 0.0f;
            ir.read_scalar_bytes(tag.payload + idx * 4, 4, &v);
            return as<f64>(v);
        }
        case kMiInt8: {
            if (!check_bounds(idx, 1)) return ErrorCode::EndOfFile;
            return as<f64>(reinterpret_cast<const i8*>(tag.payload)[idx]);
        }
        case kMiUint8: {
            if (!check_bounds(idx, 1)) return ErrorCode::EndOfFile;
            return as<f64>(tag.payload[idx]);
        }
        case kMiInt16: {
            if (!check_bounds(idx, 2)) return ErrorCode::EndOfFile;
            i16 v = 0;
            ir.read_scalar_bytes(tag.payload + idx * 2, 2, &v);
            return as<f64>(v);
        }
        case kMiUint16: {
            if (!check_bounds(idx, 2)) return ErrorCode::EndOfFile;
            u16 v = 0;
            ir.read_scalar_bytes(tag.payload + idx * 2, 2, &v);
            return as<f64>(v);
        }
        case kMiInt32: {
            if (!check_bounds(idx, 4)) return ErrorCode::EndOfFile;
            i32 v = 0;
            ir.read_scalar_bytes(tag.payload + idx * 4, 4, &v);
            return as<f64>(v);
        }
        case kMiUint32: {
            if (!check_bounds(idx, 4)) return ErrorCode::EndOfFile;
            u32 v = 0;
            ir.read_scalar_bytes(tag.payload + idx * 4, 4, &v);
            return as<f64>(v);
        }
        case kMiInt64: {
            if (!check_bounds(idx, 8)) return ErrorCode::EndOfFile;
            i64 v = 0;
            ir.read_scalar_bytes(tag.payload + idx * 8, 8, &v);
            return as<f64>(v);
        }
        case kMiUint64: {
            if (!check_bounds(idx, 8)) return ErrorCode::EndOfFile;
            u64 v = 0;
            ir.read_scalar_bytes(tag.payload + idx * 8, 8, &v);
            return as<f64>(v);
        }
        default:
            return ErrorCode::InvalidData;
    }
}

[[nodiscard]] Error decode_numeric_buffer(const MatReader& ir, const MatTag& tag, MatClass kind, usize n_elems,
                                          Array<u8>& dst) {
    const usize elem_sz = class_element_bytes(kind);
    usize total_bytes = 0;
    if (!checked_mul(n_elems, elem_sz, total_bytes)) return ErrorCode::OutOfRange;
    if (total_bytes == 0) {
        dst.clear();
        return Error::ok();
    }
    if (tag.payload == nullptr) return ErrorCode::EndOfFile;

    // Validate source payload contains at least `n_elems` items BEFORE allocating `dst` (OOM defense).
    const usize src_elem_sz = mat5_type_element_bytes(tag.type);
    if (src_elem_sz == 0) return ErrorCode::InvalidData;
    usize required_src_bytes = 0;
    if (!checked_mul(n_elems, src_elem_sz, required_src_bytes) || as<usize>(tag.byte_count) < required_src_bytes) {
        return ErrorCode::EndOfFile;
    }

    dst.resize(total_bytes);

    const bool exact_le_match =
        !ir.big_endian &&
        ((kind == MatClass::Double && tag.type == kMiDouble) || (kind == MatClass::Single && tag.type == kMiSingle) ||
         (kind == MatClass::Int8 && tag.type == kMiInt8) || (kind == MatClass::Uint8 && tag.type == kMiUint8) ||
         (kind == MatClass::Int16 && tag.type == kMiInt16) || (kind == MatClass::Uint16 && tag.type == kMiUint16) ||
         (kind == MatClass::Int32 && tag.type == kMiInt32) || (kind == MatClass::Uint32 && tag.type == kMiUint32) ||
         (kind == MatClass::Int64 && tag.type == kMiInt64) || (kind == MatClass::Uint64 && tag.type == kMiUint64) ||
         (kind == MatClass::Logical && (tag.type == kMiUint8 || tag.type == kMiInt8)));

    if (exact_le_match) {
        keel::mem_copy(dst.data(), tag.payload, total_bytes);
        if (kind == MatClass::Logical) {
            for (usize i = 0; i < n_elems; ++i) dst[i] = (dst[i] != 0) ? u8{1} : u8{0};
        }
        return Error::ok();
    }

    // Exact big-endian byte-swap path (avoids precision loss for i64/u64 and handles 1-byte exact).
    const bool exact_be_match =
        ir.big_endian &&
        ((kind == MatClass::Double && tag.type == kMiDouble) || (kind == MatClass::Single && tag.type == kMiSingle) ||
         (kind == MatClass::Int8 && tag.type == kMiInt8) || (kind == MatClass::Uint8 && tag.type == kMiUint8) ||
         (kind == MatClass::Int16 && tag.type == kMiInt16) || (kind == MatClass::Uint16 && tag.type == kMiUint16) ||
         (kind == MatClass::Int32 && tag.type == kMiInt32) || (kind == MatClass::Uint32 && tag.type == kMiUint32) ||
         (kind == MatClass::Int64 && tag.type == kMiInt64) || (kind == MatClass::Uint64 && tag.type == kMiUint64) ||
         (kind == MatClass::Logical && (tag.type == kMiUint8 || tag.type == kMiInt8)));
    if (exact_be_match) {
        if (elem_sz == 1) {
            keel::mem_copy(dst.data(), tag.payload, total_bytes);
            if (kind == MatClass::Logical) {
                for (usize i = 0; i < n_elems; ++i) dst[i] = (dst[i] != 0) ? u8{1} : u8{0};
            }
        } else {
            for (usize i = 0; i < n_elems; ++i) {
                ir.read_scalar_bytes(tag.payload + i * elem_sz, elem_sz, dst.data() + i * elem_sz);
            }
        }
        return Error::ok();
    }

    // General MAT5 automatic numeric compression widening/conversion path (UB-free).
    for (usize i = 0; i < n_elems; ++i) {
        auto val_res = read_tag_elem_as_f64(ir, tag, i);
        if (!val_res.is_ok()) return val_res.error();
        const f64 v = val_res.value();
        switch (kind) {
            case MatClass::Double: {
                const f64 x = v;
                keel::mem_copy(dst.data() + i * 8, &x, 8);
                break;
            }
            case MatClass::Single: {
                const f32 x = as<f32>(v);
                keel::mem_copy(dst.data() + i * 4, &x, 4);
                break;
            }
            case MatClass::Logical: {
                dst[i] = (v != 0.0) ? u8{1} : u8{0};
                break;
            }
            case MatClass::Int8: {
                const i8 x = safe_f64_to_int<i8>(v);
                keel::mem_copy(dst.data() + i, &x, 1);
                break;
            }
            case MatClass::Uint8: {
                dst[i] = safe_f64_to_int<u8>(v);
                break;
            }
            case MatClass::Int16: {
                const i16 x = safe_f64_to_int<i16>(v);
                keel::mem_copy(dst.data() + i * 2, &x, 2);
                break;
            }
            case MatClass::Uint16: {
                const u16 x = safe_f64_to_int<u16>(v);
                keel::mem_copy(dst.data() + i * 2, &x, 2);
                break;
            }
            case MatClass::Int32: {
                const i32 x = safe_f64_to_int<i32>(v);
                keel::mem_copy(dst.data() + i * 4, &x, 4);
                break;
            }
            case MatClass::Uint32: {
                const u32 x = safe_f64_to_int<u32>(v);
                keel::mem_copy(dst.data() + i * 4, &x, 4);
                break;
            }
            case MatClass::Int64: {
                const i64 x = safe_f64_to_int<i64>(v);
                keel::mem_copy(dst.data() + i * 8, &x, 8);
                break;
            }
            case MatClass::Uint64: {
                const u64 x = safe_f64_to_int<u64>(v);
                keel::mem_copy(dst.data() + i * 8, &x, 8);
                break;
            }
            default:
                break;
        }
    }
    return Error::ok();
}

[[nodiscard]] Result<MatVar> decode_mat5_matrix_payload(const u8* payload, usize byte_count, bool big_endian,
                                                        const MatReadOptions& opts, Allocator* alloc,
                                                        usize depth);

[[nodiscard]] Result<MatVar> decode_mat5_matrix(MatReader& mr, const MatReadOptions& opts, Allocator* alloc,
                                                usize depth) {
    if (depth > opts.max_nesting_depth) return ErrorCode::InvalidData;

    auto matrix_tag_res = mr.read_tag();
    if (!matrix_tag_res.is_ok()) return matrix_tag_res.error();
    const MatTag matrix_tag = matrix_tag_res.value();
    if (matrix_tag.type != kMiMatrix) return ErrorCode::InvalidData;
    return decode_mat5_matrix_payload(matrix_tag.payload, matrix_tag.byte_count, mr.big_endian, opts, alloc, depth);
}

[[nodiscard]] Result<MatVar> decode_mat5_matrix_payload(const u8* payload, usize byte_count, bool big_endian,
                                                        const MatReadOptions& opts, Allocator* alloc,
                                                        usize depth) {
    if (depth > opts.max_nesting_depth) return ErrorCode::InvalidData;
    if (payload == nullptr && byte_count > 0) return ErrorCode::InvalidData;

    // Empty miMATRIX placeholder (byte_count == 0) is valid inside empty cell/struct slots in MATLAB.
    if (byte_count == 0) {
        MatVar empty_var(alloc);
        const usize zdims[2] = {0, 0};
        empty_var.value = MatArray::make_dense(MatClass::Double, ArrayRef<usize>(zdims, 2), false, alloc);
        return empty_var;
    }

    MatReader ir(payload, byte_count, big_endian);

    // 1. Array Flags
    auto flags_tag_res = ir.read_tag();
    if (!flags_tag_res.is_ok()) return flags_tag_res.error();
    const MatTag flags_tag = flags_tag_res.value();
    if (flags_tag.byte_count < 4u || flags_tag.payload == nullptr) return ErrorCode::InvalidData;
    const u32 flags_word = ir.peek_u32(flags_tag.payload);
    const u32 nzmax_word = (flags_tag.byte_count >= 8u) ? ir.peek_u32(flags_tag.payload + 4) : 0u;
    const u8 array_class = as<u8>(flags_word & 0xFFu);
    const u8 flags = as<u8>((flags_word >> 8) & 0xFFu);
    const bool is_logical = (flags & kMat5FlagLogical) != 0u;
    const bool is_complex = (flags & kMat5FlagComplex) != 0u;

    // Special MAT5 mxOPAQUE_CLASS (17, MCOS / Java / Handle): omits Dimensions subtag!
    if (array_class == kMxOpaqueClass) {
        MatVar var(alloc);
        KEEL_TRY_ASSIGN(MatTag name_tag, ir.read_tag());
        if (name_tag.byte_count > 0u && name_tag.payload != nullptr) {
            var.name = String::from(
                StringRef(reinterpret_cast<const char*>(name_tag.payload), name_tag.byte_count), alloc);
            while (!var.name.empty() && var.name.back() == '\0') var.name.pop_back();
        }
        KEEL_TRY_ASSIGN(MatTag sys_tag, ir.read_tag());
        StringRef sys_str{};
        if (sys_tag.byte_count > 0u && sys_tag.payload != nullptr) {
            usize slen = sys_tag.byte_count;
            while (slen > 0u && sys_tag.payload[slen - 1u] == 0u) --slen;
            sys_str = StringRef(reinterpret_cast<const char*>(sys_tag.payload), slen);
        }
        KEEL_TRY_ASSIGN(MatTag cname_tag, ir.read_tag());
        String cls_name(alloc);
        if (cname_tag.byte_count > 0u && cname_tag.payload != nullptr) {
            cls_name = String::from(
                StringRef(reinterpret_cast<const char*>(cname_tag.payload), cname_tag.byte_count), alloc);
            while (!cls_name.empty() && cls_name.back() == '\0') cls_name.pop_back();
        }
        KEEL_TRY_ASSIGN(MatVar meta_var, decode_mat5_matrix(ir, opts, alloc, depth + 1u));
        if (cls_name.as_ref() == "FileWrapper__" && meta_var.value.kind == MatClass::Cell) {
            meta_var.name = keel::move(var.name);
            return meta_var;
        }

        var.value.kind = MatClass::Object;
        var.value.composite = make_unique_in<MatComposite>(alloc, alloc);
        var.value.composite->class_name = keel::move(cls_name);

        if (sys_str == "MCOS" && meta_var.value.data.size() >= 24u && (meta_var.value.data.size() & 3u) == 0u) {
            ArenaTemp scratch = get_scratch(alloc);
            const usize wcount = meta_var.value.data.size() / 4u;
            Array<u32> words(wcount, 0u, scratch.allocator());
            for (usize i = 0u; i < wcount; ++i) {
                mem_copy(&words[i], meta_var.value.data.data() + i * 4u, 4u);
            }
            if (!detail::parse_mcos_ref_dims(words.as_ref(), opts.max_rank, var.value.dims)) {
                var.value.dims.push_back(1u);
                var.value.dims.push_back(1u);
            }
            var.value.data = keel::move(meta_var.value.data);
            return var;
        }

        var.value.dims.push_back(1u);
        var.value.dims.push_back(1u);
        var.value.composite->field_names.push_back(String::from("__opaque_data", alloc));
        var.value.composite->items.push_back(keel::move(meta_var.value));
        return var;
    }

    // 2. Dimensions Array
    auto dims_tag_res = ir.read_tag();
    if (!dims_tag_res.is_ok()) return dims_tag_res.error();
    const MatTag dims_tag = dims_tag_res.value();
    const usize raw_nd = as<usize>(dims_tag.byte_count) / sizeof(i32);
    if (raw_nd > opts.max_rank) return ErrorCode::OutOfRange;
    const usize nd = (raw_nd < 2) ? 2 : raw_nd;

    MatVar var(alloc);
    var.value.dims.resize(nd);
    usize n_elems = 1;
    for (usize i = 0; i < nd; ++i) {
        usize di = 1;
        if (i < raw_nd) {
            if (dims_tag.payload == nullptr) return ErrorCode::InvalidData;
            const i32 raw_dim = as<i32>(ir.peek_u32(dims_tag.payload + i * 4));
            if (raw_dim < 0) return ErrorCode::InvalidData;
            di = as<usize>(raw_dim);
        }
        var.value.dims[i] = di;
        if (!checked_mul(n_elems, di, n_elems)) return ErrorCode::OutOfRange;
    }

    // 3. Array Name
    auto name_tag_res = ir.read_tag();
    if (!name_tag_res.is_ok()) return name_tag_res.error();
    const MatTag name_tag = name_tag_res.value();
    if (name_tag.byte_count > 0 && name_tag.payload != nullptr) {
        var.name = String::from(StringRef(reinterpret_cast<const char*>(name_tag.payload), name_tag.byte_count), alloc);
        while (!var.name.empty() && var.name.back() == '\0') var.name.pop_back();
    }

    // 4. Data Sub-elements
    if (array_class == kMxCellClass) {
        // Each child miMATRIX requires at least an 8-byte tag in `ir.remaining()`.
        if (n_elems > ir.remaining() / 8u) return ErrorCode::EndOfFile;
        var.value.kind = MatClass::Cell;
        var.value.composite = make_unique_in<MatComposite>(alloc, alloc);
        var.value.composite->items.reserve(n_elems);
        for (usize i = 0; i < n_elems; ++i) {
            auto child = decode_mat5_matrix(ir, opts, alloc, depth + 1);
            if (!child.is_ok()) return child.error();
            var.value.composite->items.push_back(keel::move(child.value().value));
        }
    } else if (array_class == kMxStructClass || array_class == kMxObjectClass) {
        var.value.kind = (array_class == kMxObjectClass) ? MatClass::Object : MatClass::Struct;
        var.value.composite = make_unique_in<MatComposite>(alloc, alloc);

        if (array_class == kMxObjectClass) {
            auto cname_tag_res = ir.read_tag();
            if (!cname_tag_res.is_ok()) return cname_tag_res.error();
            const MatTag cname_tag = cname_tag_res.value();
            if (cname_tag.payload != nullptr && cname_tag.byte_count > 0) {
                var.value.composite->class_name = String::from(
                    StringRef(reinterpret_cast<const char*>(cname_tag.payload), cname_tag.byte_count), alloc);
                while (!var.value.composite->class_name.empty() && var.value.composite->class_name.back() == '\0') {
                    var.value.composite->class_name.pop_back();
                }
            }
        }

        auto fnamelen_tag_res = ir.read_tag();
        if (!fnamelen_tag_res.is_ok()) return fnamelen_tag_res.error();
        const MatTag fnamelen_tag = fnamelen_tag_res.value();
        i32 fn_len_signed = 32;
        if (fnamelen_tag.byte_count >= 4 && fnamelen_tag.payload != nullptr) {
            fn_len_signed = as<i32>(ir.peek_u32(fnamelen_tag.payload));
        }
        if (fn_len_signed <= 0 || fn_len_signed > 65536) return ErrorCode::InvalidData;
        const usize fn_len = as<usize>(fn_len_signed);

        auto fnames_tag_res = ir.read_tag();
        if (!fnames_tag_res.is_ok()) return fnames_tag_res.error();
        const MatTag fnames_tag = fnames_tag_res.value();
        const usize num_fields = as<usize>(fnames_tag.byte_count) / fn_len;
        if (num_fields > 0 && fnames_tag.payload == nullptr) return ErrorCode::InvalidData;

        // Guard against OOM bombs before allocating items.
        usize total_slots = 0;
        if (!checked_mul(num_fields, n_elems, total_slots)) return ErrorCode::OutOfRange;
        if (total_slots > ir.remaining() / 8u) return ErrorCode::EndOfFile;

        var.value.composite->field_names.reserve(num_fields);
        for (usize fi = 0; fi < num_fields; ++fi) {
            const char* fn_ptr = reinterpret_cast<const char*>(fnames_tag.payload + fi * fn_len);
            usize cur_len = 0;
            while (cur_len < fn_len && fn_ptr[cur_len] != '\0') ++cur_len;
            var.value.composite->field_names.push_back(String::from(StringRef(fn_ptr, cur_len), alloc));
        }

        var.value.composite->items.reserve(total_slots);
        for (usize i = 0; i < total_slots; ++i) {
            var.value.composite->items.push_back(MatArray(alloc));
        }
        for (usize ei = 0; ei < n_elems; ++ei) {
            for (usize fi = 0; fi < num_fields; ++fi) {
                auto child = decode_mat5_matrix(ir, opts, alloc, depth + 1);
                if (!child.is_ok()) return child.error();
                var.value.composite->items[fi * n_elems + ei] = keel::move(child.value().value);
            }
        }
    } else if (array_class == kMxSparseClass) {
        var.value.kind = MatClass::Sparse;
        var.value.is_complex = is_complex;
        var.value.composite = make_unique_in<MatComposite>(alloc, alloc);
        var.value.composite->sparse_nzmax = as<usize>(nzmax_word);

        auto ir_tag_res = ir.read_tag();
        if (!ir_tag_res.is_ok()) return ir_tag_res.error();
        const MatTag ir_tag = ir_tag_res.value();
        const usize ir_count = as<usize>(ir_tag.byte_count) / sizeof(u32);
        if (ir_count > 0 && ir_tag.payload == nullptr) return ErrorCode::InvalidData;
        var.value.composite->sparse_ir.resize(ir_count);
        for (usize i = 0; i < ir_count; ++i) {
            var.value.composite->sparse_ir[i] = ir.peek_u32(ir_tag.payload + i * 4);
        }

        auto jc_tag_res = ir.read_tag();
        if (!jc_tag_res.is_ok()) return jc_tag_res.error();
        const MatTag jc_tag = jc_tag_res.value();
        const usize jc_count = as<usize>(jc_tag.byte_count) / sizeof(u32);
        if (jc_count > 0 && jc_tag.payload == nullptr) return ErrorCode::InvalidData;
        const usize ncols = var.value.cols();
        const usize nrows = var.value.rows();
        if (jc_count != ncols + 1) return ErrorCode::InvalidData;
        var.value.composite->sparse_jc.resize(jc_count);
        for (usize i = 0; i < jc_count; ++i) {
            var.value.composite->sparse_jc[i] = ir.peek_u32(jc_tag.payload + i * 4);
            if (i > 0 && var.value.composite->sparse_jc[i] < var.value.composite->sparse_jc[i - 1]) {
                return ErrorCode::InvalidData;
            }
        }

        const usize nnz = as<usize>(var.value.composite->sparse_jc[jc_count - 1]);
        if (nnz > ir_count) return ErrorCode::InvalidData;
        for (usize i = 0; i < nnz; ++i) {
            if (as<usize>(var.value.composite->sparse_ir[i]) >= nrows) return ErrorCode::InvalidData;
        }
        // Trim any MATLAB trailing nzmax padding beyond actual nnz in sparse_ir.
        var.value.composite->sparse_ir.resize(nnz);

        const MatClass val_kind = is_logical ? MatClass::Logical : MatClass::Double;

        auto pr_tag_res = ir.read_tag();
        if (!pr_tag_res.is_ok()) return pr_tag_res.error();
        const Error pr_err = decode_numeric_buffer(ir, pr_tag_res.value(), val_kind, nnz, var.value.data);
        if (!pr_err.is_ok()) return pr_err;

        if (is_complex) {
            auto pi_tag_res = ir.read_tag();
            if (!pi_tag_res.is_ok()) return pi_tag_res.error();
            const Error pi_err = decode_numeric_buffer(ir, pi_tag_res.value(), val_kind, nnz, var.value.imag_data);
            if (!pi_err.is_ok()) return pi_err;
        }
    } else if (array_class == kMxCharClass) {
        var.value.kind = MatClass::Char;
        auto data_tag_res = ir.read_tag();
        if (!data_tag_res.is_ok()) return data_tag_res.error();
        const MatTag data_tag = data_tag_res.value();

        // Validate against OOM before allocating `n_elems * 2`.
        if (n_elems > 0 && data_tag.byte_count == 0) return ErrorCode::EndOfFile;
        if (n_elems > as<usize>(data_tag.byte_count)) return ErrorCode::EndOfFile;

        usize total_bytes = 0;
        if (!checked_mul(n_elems, usize{2}, total_bytes)) return ErrorCode::OutOfRange;
        var.value.data.assign(total_bytes, u8{0});
        auto* out_u16 = reinterpret_cast<u16*>(var.value.data.data());

        if (data_tag.type == kMiUint16 || data_tag.type == kMiUtf16) {
            const usize char_count = keel::min(n_elems, as<usize>(data_tag.byte_count) / 2);
            if (char_count > 0 && data_tag.payload != nullptr) {
                for (usize i = 0; i < char_count; ++i) {
                    out_u16[i] = ir.peek_u16(data_tag.payload + i * 2);
                }
            }
        } else if (data_tag.type == kMiUtf8) {
            if (data_tag.payload != nullptr && data_tag.byte_count > 0) {
                ArenaTemp scratch = get_scratch(alloc);
                Array<u16> decoded(scratch.allocator());
                decode_utf8_to_utf16(data_tag.payload, as<usize>(data_tag.byte_count), decoded);
                const usize copy_n = keel::min(n_elems, decoded.size());
                if (copy_n > 0) {
                    keel::mem_copy(out_u16, decoded.data(), copy_n * sizeof(u16));
                }
            }
        } else if (data_tag.type == kMiUtf32) {
            const usize cp_count = as<usize>(data_tag.byte_count) / 4;
            usize out_idx = 0;
            if (data_tag.payload != nullptr) {
                for (usize i = 0; i < cp_count && out_idx < n_elems; ++i) {
                    const u32 cp = ir.peek_u32(data_tag.payload + i * 4);
                    if (cp <= 0xFFFFu) {
                        out_u16[out_idx++] = as<u16>(cp);
                    } else if (cp <= 0x10FFFFu && out_idx + 1 < n_elems) {
                        const u32 v = cp - 0x10000u;
                        out_u16[out_idx++] = as<u16>(0xD800u | (v >> 10));
                        out_u16[out_idx++] = as<u16>(0xDC00u | (v & 0x3FFu));
                    }
                }
            }
        } else if (data_tag.type == kMiUint8 || data_tag.type == kMiInt8) {
            const usize char_count = keel::min(n_elems, as<usize>(data_tag.byte_count));
            if (char_count > 0 && data_tag.payload != nullptr) {
                for (usize i = 0; i < char_count; ++i) {
                    out_u16[i] = as<u16>(data_tag.payload[i]);
                }
            }
        } else if (n_elems > 0) {
            return ErrorCode::InvalidData;
        }
    } else if (array_class == kMxFunctionClass) {
        KEEL_TRY_ASSIGN(MatVar fn_inner, decode_mat5_matrix(ir, opts, alloc, depth + 1u));
        var.value = keel::move(fn_inner.value);
        var.value.kind = MatClass::Object;
        if (var.value.composite == nullptr) {
            var.value.composite = make_unique_in<MatComposite>(alloc, alloc);
        }
        var.value.composite->class_name = String::from("function_handle", alloc);
    } else {
        MatClass kind = MatClass::Double;
        if (is_logical) {
            kind = MatClass::Logical;
        } else {
            switch (array_class) {
                case kMxDoubleClass: kind = MatClass::Double; break;
                case kMxSingleClass: kind = MatClass::Single; break;
                case kMxInt8Class: kind = MatClass::Int8; break;
                case kMxUint8Class: kind = MatClass::Uint8; break;
                case kMxInt16Class: kind = MatClass::Int16; break;
                case kMxUint16Class: kind = MatClass::Uint16; break;
                case kMxInt32Class: kind = MatClass::Int32; break;
                case kMxUint32Class: kind = MatClass::Uint32; break;
                case kMxInt64Class: kind = MatClass::Int64; break;
                case kMxUint64Class: kind = MatClass::Uint64; break;
                default: return ErrorCode::InvalidData;
            }
        }
        var.value.kind = kind;
        var.value.is_complex = is_complex;

        auto real_tag_res = ir.read_tag();
        if (!real_tag_res.is_ok()) return real_tag_res.error();
        const Error re_err = decode_numeric_buffer(ir, real_tag_res.value(), kind, n_elems, var.value.data);
        if (!re_err.is_ok()) return re_err;

        if (is_complex) {
            auto imag_tag_res = ir.read_tag();
            if (!imag_tag_res.is_ok()) return imag_tag_res.error();
            const Error im_err = decode_numeric_buffer(ir, imag_tag_res.value(), kind, n_elems, var.value.imag_data);
            if (!im_err.is_ok()) return im_err;
        }
    }

    return var;
}

// ============================================================================
// MAT4 Codec
// ============================================================================

void write_mat4_plane_as_f64(MatWriter& mw, MatClass kind, const Array<u8>& src, usize n_elems) {
    const usize elem_sz = class_element_bytes(kind);
    const usize avail = (elem_sz > 0) ? (src.size() / elem_sz) : 0;
    for (usize i = 0; i < n_elems; ++i) {
        f64 v = 0.0;
        if (i < avail) {
            switch (kind) {
                case MatClass::Double: keel::mem_copy(&v, src.data() + i * 8, 8); break;
                case MatClass::Single: { f32 t = 0.0f; keel::mem_copy(&t, src.data() + i * 4, 4); v = as<f64>(t); break; }
                case MatClass::Int8: v = as<f64>(reinterpret_cast<const i8*>(src.data())[i]); break;
                case MatClass::Uint8:
                case MatClass::Logical: v = as<f64>(src[i]); break;
                case MatClass::Int16: { i16 t = 0; keel::mem_copy(&t, src.data() + i * 2, 2); v = as<f64>(t); break; }
                case MatClass::Uint16: { u16 t = 0; keel::mem_copy(&t, src.data() + i * 2, 2); v = as<f64>(t); break; }
                case MatClass::Int32: { i32 t = 0; keel::mem_copy(&t, src.data() + i * 4, 4); v = as<f64>(t); break; }
                case MatClass::Uint32: { u32 t = 0; keel::mem_copy(&t, src.data() + i * 4, 4); v = as<f64>(t); break; }
                case MatClass::Int64: { i64 t = 0; keel::mem_copy(&t, src.data() + i * 8, 8); v = as<f64>(t); break; }
                case MatClass::Uint64: { u64 t = 0; keel::mem_copy(&t, src.data() + i * 8, 8); v = as<f64>(t); break; }
                default: break;
            }
        }
        mw.write_bytes(&v, sizeof(f64));
    }
}

[[nodiscard]] Result<Array<u8>> encode_mat4(ArrayRef<MatVar> vars, Allocator* alloc) {
    MatWriter mw(alloc);
    for (usize vi = 0; vi < vars.size(); ++vi) {
        const MatVar& entry = vars[vi];
        const MatArray& arr = entry.value;
        if (!arr.is_numeric() && arr.kind != MatClass::Char && arr.kind != MatClass::Logical) continue;

        // MAT4 supports 2D matrices only (reject rank > 2 with non-singleton trailing dims).
        for (usize d = 2; d < arr.dims.size(); ++d) {
            if (arr.dims[d] != 1) return ErrorCode::InvalidArgument;
        }

        const usize r = arr.rows();
        const usize c = arr.cols();
        if (r > as<usize>(Limits<i32>::kMax) || c > as<usize>(Limits<i32>::kMax)) {
            return ErrorCode::OutOfRange;
        }
        usize n_elems = 0;
        if (!checked_mul(r, c, n_elems)) return ErrorCode::OutOfRange;

        bool widen_to_f64 = false;
        i32 p_type = 0;
        if (arr.kind == MatClass::Double) p_type = 0;
        else if (arr.kind == MatClass::Single) p_type = 1;
        else if (arr.kind == MatClass::Int32) p_type = 2;
        else if (arr.kind == MatClass::Int16) p_type = 3;
        else if (arr.kind == MatClass::Uint16) p_type = 4;
        else if (arr.kind == MatClass::Uint8 || arr.kind == MatClass::Char) p_type = 5;
        else {
            // Int8, Uint32, Int64, Uint64, Logical have no native MAT4 precision code -> widen to f64.
            p_type = 0;
            widen_to_f64 = true;
        }

        const i32 t_type = (arr.kind == MatClass::Char) ? 1 : 0;
        const i32 m_type = p_type * 10 + t_type;
        const i32 imagf = (arr.is_complex && arr.kind != MatClass::Char) ? 1 : 0;
        const usize namlen_u = entry.name.size() + 1;
        if (namlen_u > 256) return ErrorCode::OutOfRange;

        mw.write_u32_le(as<u32>(m_type));
        mw.write_u32_le(as<u32>(r));
        mw.write_u32_le(as<u32>(c));
        mw.write_u32_le(as<u32>(imagf));
        mw.write_u32_le(as<u32>(namlen_u));
        mw.write_bytes(entry.name.c_str(), namlen_u);

        if (arr.kind == MatClass::Char) {
            const ArrayRef<u16> u16s = arr.as_utf16();
            for (usize i = 0; i < n_elems; ++i) {
                const u16 ch = (i < u16s.size()) ? u16s[i] : u16{0};
                mw.write_u8(as<u8>(ch & 0xFFu));
            }
        } else if (widen_to_f64) {
            write_mat4_plane_as_f64(mw, arr.kind, arr.data, n_elems);
            if (imagf == 1) {
                write_mat4_plane_as_f64(mw, arr.kind, arr.imag_data, n_elems);
            }
        } else {
            const usize elem_sz = class_element_bytes(arr.kind);
            usize plane_bytes = 0;
            if (!checked_mul(n_elems, elem_sz, plane_bytes)) return ErrorCode::OutOfRange;
            if (arr.data.size() < plane_bytes) return ErrorCode::InvalidArgument;
            mw.write_bytes(arr.data.data(), plane_bytes);
            if (imagf == 1) {
                if (arr.imag_data.size() < plane_bytes) return ErrorCode::InvalidArgument;
                mw.write_bytes(arr.imag_data.data(), plane_bytes);
            }
        }
    }
    return keel::move(mw.bytes);
}

[[nodiscard]] bool looks_like_mat4_header(ArrayRef<u8> bytes, bool& out_be) noexcept {
    if (bytes.size() < 20) return false;
    const u8* p = bytes.data();
    auto check_endian = [&](bool be) noexcept -> bool {
        auto rd = [be](const u8* src) noexcept -> i32 {
            const u32 u = be ? ((as<u32>(src[0]) << 24) | (as<u32>(src[1]) << 16) | (as<u32>(src[2]) << 8) | as<u32>(src[3]))
                             : (as<u32>(src[0]) | (as<u32>(src[1]) << 8) | (as<u32>(src[2]) << 16) | (as<u32>(src[3]) << 24));
            return as<i32>(u);
        };
        const i32 m_type = rd(p);
        const i32 rows = rd(p + 4);
        const i32 cols = rd(p + 8);
        const i32 imagf = rd(p + 12);
        const i32 namlen = rd(p + 16);
        if (m_type < 0 || m_type > 1999) return false;
        const i32 m_endian = m_type / 1000;
        const i32 m_format = (m_type / 100) % 10;
        const i32 p_type = (m_type / 10) % 10;
        const i32 t_type = m_type % 10;
        if (m_endian != (be ? 1 : 0) || m_format != 0 || p_type > 5 || t_type > 2) {
            return false;
        }
        if (rows < 0 || cols < 0 || (imagf != 0 && imagf != 1) || namlen <= 1 || namlen > 256) return false;
        if (20u + as<usize>(namlen) > bytes.size()) return false;
        if (p[20u + as<usize>(namlen) - 1u] != 0u) return false;
        for (usize i = 0; i + 1 < as<usize>(namlen); ++i) {
            const u8 ch = p[20u + i];
            if (ch == 0u) break;
            if (ch < 0x20u || ch > 0x7Eu) return false;
        }
        return true;
    };
    if (check_endian(false)) {
        out_be = false;
        return true;
    }
    if (check_endian(true)) {
        out_be = true;
        return true;
    }
    return false;
}

[[nodiscard]] Result<MatFile> decode_mat4(ArrayRef<u8> bytes, Allocator* alloc) {
    MatFile file(alloc);
    file.version = MatVersion::V4;
    file.big_endian = false;

    const u8* p = bytes.data();
    const usize len = bytes.size();
    usize pos = 0;

    bool is_be = false;
    if (!looks_like_mat4_header(bytes, is_be)) {
        return ErrorCode::InvalidData;
    }
    file.big_endian = is_be;

    auto read_i32 = [is_be](const u8* src) noexcept -> i32 {
        const u32 u = is_be ? ((as<u32>(src[0]) << 24) | (as<u32>(src[1]) << 16) | (as<u32>(src[2]) << 8) | as<u32>(src[3]))
                            : (as<u32>(src[0]) | (as<u32>(src[1]) << 8) | (as<u32>(src[2]) << 16) | (as<u32>(src[3]) << 24));
        return as<i32>(u);
    };
    auto copy_elems = [is_be](const u8* src, u8* dst, usize n_elems, usize elem_sz) noexcept {
        if (!is_be || elem_sz == 1) {
            keel::mem_copy(dst, src, n_elems * elem_sz);
        } else {
            for (usize i = 0; i < n_elems; ++i) {
                for (usize k = 0; k < elem_sz; ++k) {
                    dst[i * elem_sz + k] = src[i * elem_sz + (elem_sz - 1 - k)];
                }
            }
        }
    };

    while (pos < len) {
        if (len - pos < 20) return ErrorCode::EndOfFile;
        const i32 m_type = read_i32(p + pos);
        const i32 rows = read_i32(p + pos + 4);
        const i32 cols = read_i32(p + pos + 8);
        const i32 imagf = read_i32(p + pos + 12);
        const i32 namlen = read_i32(p + pos + 16);
        pos += 20;

        if (m_type < 0) return ErrorCode::InvalidData;
        const i32 m_endian = m_type / 1000;
        const i32 m_format = (m_type / 100) % 10;
        const i32 p_type = (m_type / 10) % 10;
        const i32 t_type = m_type % 10;

        if (m_endian != (is_be ? 1 : 0)) return ErrorCode::NotSupported;
        if (m_format != 0 || p_type > 5 || t_type > 2) {
            return ErrorCode::InvalidData;
        }
        if (t_type == 2) return ErrorCode::NotSupported; // MAT4 sparse triplets not yet decoded
        if (rows < 0 || cols < 0 || (imagf != 0 && imagf != 1) || namlen <= 0 || namlen > 256) {
            return ErrorCode::InvalidData;
        }

        const usize name_bytes = as<usize>(namlen);
        if (name_bytes > len - pos) return ErrorCode::EndOfFile;

        usize actual_name_len = name_bytes;
        for (usize i = 0; i < name_bytes; ++i) {
            if (p[pos + i] == 0u) {
                actual_name_len = i;
                break;
            }
        }
        if (actual_name_len == name_bytes) return ErrorCode::InvalidData; // Missing NUL terminator.
        String name = String::from(StringRef(reinterpret_cast<const char*>(p + pos), actual_name_len), alloc);
        pos += name_bytes;

        const usize r_sz = as<usize>(rows);
        const usize c_sz = as<usize>(cols);
        usize n_elems = 0;
        if (!checked_mul(r_sz, c_sz, n_elems)) return ErrorCode::OutOfRange;

        MatClass kind = MatClass::Double;
        usize src_elem_sz = 8;
        if (p_type == 1) {
            kind = MatClass::Single;
            src_elem_sz = 4;
        } else if (p_type == 2) {
            kind = MatClass::Int32;
            src_elem_sz = 4;
        } else if (p_type == 3) {
            kind = MatClass::Int16;
            src_elem_sz = 2;
        } else if (p_type == 4) {
            kind = MatClass::Uint16;
            src_elem_sz = 2;
        } else if (p_type == 5) {
            kind = MatClass::Uint8;
            src_elem_sz = 1;
        }
        if (t_type == 1) kind = MatClass::Char;

        // Validate payload size BEFORE allocating `MatArray` (OOM defense).
        usize plane_bytes = 0;
        if (!checked_mul(n_elems, src_elem_sz, plane_bytes)) return ErrorCode::OutOfRange;
        usize req_bytes = plane_bytes;
        if (kind != MatClass::Char && imagf == 1) {
            if (!checked_mul(plane_bytes, usize{2}, req_bytes)) return ErrorCode::OutOfRange;
        }
        if (req_bytes > len - pos) return ErrorCode::EndOfFile;

        const usize dims_arr[2] = {r_sz, c_sz};
        MatArray arr = MatArray::make_dense(kind, ArrayRef<usize>(dims_arr, 2), (kind != MatClass::Char && imagf == 1), alloc);

        if (kind == MatClass::Char) {
            auto* out_u16 = reinterpret_cast<u16*>(arr.data.data());
            if (src_elem_sz == 1) {
                for (usize i = 0; i < n_elems; ++i) out_u16[i] = as<u16>(p[pos + i]);
            } else if (src_elem_sz == 8) {
                for (usize i = 0; i < n_elems; ++i) {
                    f64 v = 0.0;
                    copy_elems(p + pos + i * 8, reinterpret_cast<u8*>(&v), 1, 8);
                    out_u16[i] = safe_f64_to_int<u16>(v);
                }
            } else if (src_elem_sz == 2) {
                copy_elems(p + pos, reinterpret_cast<u8*>(out_u16), n_elems, 2);
            } else if (src_elem_sz == 4) {
                for (usize i = 0; i < n_elems; ++i) {
                    u32 v = 0;
                    copy_elems(p + pos + i * 4, reinterpret_cast<u8*>(&v), 1, 4);
                    out_u16[i] = as<u16>(v & 0xFFFFu);
                }
            }
            pos += plane_bytes;
        } else if (imagf == 1) {
            if (plane_bytes > 0) {
                copy_elems(p + pos, arr.data.data(), n_elems, src_elem_sz);
                copy_elems(p + pos + plane_bytes, arr.imag_data.data(), n_elems, src_elem_sz);
            }
            pos += req_bytes;
        } else {
            if (plane_bytes > 0) {
                copy_elems(p + pos, arr.data.data(), n_elems, src_elem_sz);
            }
            pos += plane_bytes;
        }

        if (!name.empty()) {
            file.vars.push_back(MatVar(keel::move(name), keel::move(arr)));
        }
    }

    if (file.vars.empty() && len > 0) return ErrorCode::InvalidData;
    return file;
}

} // namespace

// ============================================================================
// MatArray & MatFile Methods
// ============================================================================

usize MatArray::numel() const noexcept {
    usize n = 0;
    return checked_numel(ArrayRef<usize>(dims.data(), dims.size()), n) ? n : 0;
}

ArrayRef<f64> MatArray::as_f64() const noexcept {
    if (kind != MatClass::Double && kind != MatClass::Sparse) return {};
    return ArrayRef<f64>(reinterpret_cast<const f64*>(data.data()), data.size() / sizeof(f64));
}

MutArrayRef<f64> MatArray::as_f64_mut() noexcept {
    if (kind != MatClass::Double && kind != MatClass::Sparse) return {};
    return MutArrayRef<f64>(reinterpret_cast<f64*>(data.data()), data.size() / sizeof(f64));
}

ArrayRef<f32> MatArray::as_f32() const noexcept {
    if (kind != MatClass::Single) return {};
    return ArrayRef<f32>(reinterpret_cast<const f32*>(data.data()), data.size() / sizeof(f32));
}

MutArrayRef<f32> MatArray::as_f32_mut() noexcept {
    if (kind != MatClass::Single) return {};
    return MutArrayRef<f32>(reinterpret_cast<f32*>(data.data()), data.size() / sizeof(f32));
}

ArrayRef<i8> MatArray::as_i8() const noexcept {
    if (kind != MatClass::Int8) return {};
    return ArrayRef<i8>(reinterpret_cast<const i8*>(data.data()), data.size());
}

MutArrayRef<i8> MatArray::as_i8_mut() noexcept {
    if (kind != MatClass::Int8) return {};
    return MutArrayRef<i8>(reinterpret_cast<i8*>(data.data()), data.size());
}

ArrayRef<u8> MatArray::as_u8() const noexcept {
    if (kind != MatClass::Uint8) return {};
    return ArrayRef<u8>(data.data(), data.size());
}

MutArrayRef<u8> MatArray::as_u8_mut() noexcept {
    if (kind != MatClass::Uint8) return {};
    return MutArrayRef<u8>(data.data(), data.size());
}

ArrayRef<i16> MatArray::as_i16() const noexcept {
    if (kind != MatClass::Int16) return {};
    return ArrayRef<i16>(reinterpret_cast<const i16*>(data.data()), data.size() / sizeof(i16));
}

MutArrayRef<i16> MatArray::as_i16_mut() noexcept {
    if (kind != MatClass::Int16) return {};
    return MutArrayRef<i16>(reinterpret_cast<i16*>(data.data()), data.size() / sizeof(i16));
}

ArrayRef<u16> MatArray::as_u16() const noexcept {
    if (kind != MatClass::Uint16) return {};
    return ArrayRef<u16>(reinterpret_cast<const u16*>(data.data()), data.size() / sizeof(u16));
}

MutArrayRef<u16> MatArray::as_u16_mut() noexcept {
    if (kind != MatClass::Uint16) return {};
    return MutArrayRef<u16>(reinterpret_cast<u16*>(data.data()), data.size() / sizeof(u16));
}

ArrayRef<i32> MatArray::as_i32() const noexcept {
    if (kind != MatClass::Int32) return {};
    return ArrayRef<i32>(reinterpret_cast<const i32*>(data.data()), data.size() / sizeof(i32));
}

MutArrayRef<i32> MatArray::as_i32_mut() noexcept {
    if (kind != MatClass::Int32) return {};
    return MutArrayRef<i32>(reinterpret_cast<i32*>(data.data()), data.size() / sizeof(i32));
}

ArrayRef<u32> MatArray::as_u32() const noexcept {
    if (kind != MatClass::Uint32) return {};
    return ArrayRef<u32>(reinterpret_cast<const u32*>(data.data()), data.size() / sizeof(u32));
}

MutArrayRef<u32> MatArray::as_u32_mut() noexcept {
    if (kind != MatClass::Uint32) return {};
    return MutArrayRef<u32>(reinterpret_cast<u32*>(data.data()), data.size() / sizeof(u32));
}

ArrayRef<i64> MatArray::as_i64() const noexcept {
    if (kind != MatClass::Int64) return {};
    return ArrayRef<i64>(reinterpret_cast<const i64*>(data.data()), data.size() / sizeof(i64));
}

MutArrayRef<i64> MatArray::as_i64_mut() noexcept {
    if (kind != MatClass::Int64) return {};
    return MutArrayRef<i64>(reinterpret_cast<i64*>(data.data()), data.size() / sizeof(i64));
}

ArrayRef<u64> MatArray::as_u64() const noexcept {
    if (kind != MatClass::Uint64) return {};
    return ArrayRef<u64>(reinterpret_cast<const u64*>(data.data()), data.size() / sizeof(u64));
}

MutArrayRef<u64> MatArray::as_u64_mut() noexcept {
    if (kind != MatClass::Uint64) return {};
    return MutArrayRef<u64>(reinterpret_cast<u64*>(data.data()), data.size() / sizeof(u64));
}

ArrayRef<u8> MatArray::as_logical() const noexcept {
    if (kind != MatClass::Logical) return {};
    return ArrayRef<u8>(data.data(), data.size());
}

MutArrayRef<u8> MatArray::as_logical_mut() noexcept {
    if (kind != MatClass::Logical) return {};
    return MutArrayRef<u8>(data.data(), data.size());
}

ArrayRef<u16> MatArray::as_utf16() const noexcept {
    if (kind != MatClass::Char) return {};
    return ArrayRef<u16>(reinterpret_cast<const u16*>(data.data()), data.size() / sizeof(u16));
}

MutArrayRef<u16> MatArray::as_utf16_mut() noexcept {
    if (kind != MatClass::Char) return {};
    return MutArrayRef<u16>(reinterpret_cast<u16*>(data.data()), data.size() / sizeof(u16));
}

MatRef<f64> MatArray::as_mat_f64() const noexcept {
    if (kind != MatClass::Double) return {};
    const usize r = rows();
    const usize c = cols();
    if (r == 0 || c == 0 || numel() != r * c) return {};
    const ArrayRef<f64> vals = as_f64();
    if (vals.size() < r * c) return {};
    return MatRef<f64>(vals, r, c);
}

MutMatRef<f64> MatArray::as_mat_f64_mut() noexcept {
    if (kind != MatClass::Double) return {};
    const usize r = rows();
    const usize c = cols();
    if (r == 0 || c == 0 || numel() != r * c) return {};
    const MutArrayRef<f64> vals = as_f64_mut();
    if (vals.size() < r * c) return {};
    return MutMatRef<f64>(vals, r, c);
}

MatRef<f32> MatArray::as_mat_f32() const noexcept {
    if (kind != MatClass::Single) return {};
    const usize r = rows();
    const usize c = cols();
    if (r == 0 || c == 0 || numel() != r * c) return {};
    const ArrayRef<f32> vals = as_f32();
    if (vals.size() < r * c) return {};
    return MatRef<f32>(vals, r, c);
}

MutMatRef<f32> MatArray::as_mat_f32_mut() noexcept {
    if (kind != MatClass::Single) return {};
    const usize r = rows();
    const usize c = cols();
    if (r == 0 || c == 0 || numel() != r * c) return {};
    const MutArrayRef<f32> vals = as_f32_mut();
    if (vals.size() < r * c) return {};
    return MutMatRef<f32>(vals, r, c);
}

ArrayRef<f64> MatArray::imag_f64() const noexcept {
    if (!is_complex || (kind != MatClass::Double && kind != MatClass::Sparse)) return {};
    return ArrayRef<f64>(reinterpret_cast<const f64*>(imag_data.data()), imag_data.size() / sizeof(f64));
}

MutArrayRef<f64> MatArray::imag_f64_mut() noexcept {
    if (!is_complex || (kind != MatClass::Double && kind != MatClass::Sparse)) return {};
    return MutArrayRef<f64>(reinterpret_cast<f64*>(imag_data.data()), imag_data.size() / sizeof(f64));
}

ArrayRef<f32> MatArray::imag_f32() const noexcept {
    if (!is_complex || kind != MatClass::Single) return {};
    return ArrayRef<f32>(reinterpret_cast<const f32*>(imag_data.data()), imag_data.size() / sizeof(f32));
}

MutArrayRef<f32> MatArray::imag_f32_mut() noexcept {
    if (!is_complex || kind != MatClass::Single) return {};
    return MutArrayRef<f32>(reinterpret_cast<f32*>(imag_data.data()), imag_data.size() / sizeof(f32));
}

Error MatArray::to_c64_into(MutArrayRef<c64> out) const noexcept {
    if (kind != MatClass::Double && kind != MatClass::Sparse) {
        return ErrorCode::InvalidArgument;
    }
    const ArrayRef<f64> re = as_f64();
    if (out.size() < re.size()) {
        return ErrorCode::InvalidArgument;
    }
    if (is_complex) {
        const ArrayRef<f64> im = imag_f64();
        for (usize i = 0; i < re.size(); ++i) {
            out[i] = c64(re[i], (i < im.size()) ? im[i] : 0.0);
        }
    } else {
        for (usize i = 0; i < re.size(); ++i) {
            out[i] = c64(re[i], 0.0);
        }
    }
    return Error::ok();
}

Result<Array<c64>> MatArray::to_c64(Allocator* alloc) const {
    if (kind != MatClass::Double && kind != MatClass::Sparse) {
        return ErrorCode::InvalidArgument;
    }
    Allocator* dst_alloc = alloc ? alloc : data.allocator();
    Array<c64> out(as_f64().size(), c64{}, dst_alloc);
    KEEL_TRY(to_c64_into(out));
    return out;
}

Error MatArray::to_c32_into(MutArrayRef<c32> out) const noexcept {
    if (kind != MatClass::Single) {
        return ErrorCode::InvalidArgument;
    }
    const ArrayRef<f32> re = as_f32();
    if (out.size() < re.size()) {
        return ErrorCode::InvalidArgument;
    }
    if (is_complex) {
        const ArrayRef<f32> im = imag_f32();
        for (usize i = 0; i < re.size(); ++i) {
            out[i] = c32(re[i], (i < im.size()) ? im[i] : 0.0f);
        }
    } else {
        for (usize i = 0; i < re.size(); ++i) {
            out[i] = c32(re[i], 0.0f);
        }
    }
    return Error::ok();
}

Result<Array<c32>> MatArray::to_c32(Allocator* alloc) const {
    if (kind != MatClass::Single) {
        return ErrorCode::InvalidArgument;
    }
    Allocator* dst_alloc = alloc ? alloc : data.allocator();
    Array<c32> out(as_f32().size(), c32{}, dst_alloc);
    KEEL_TRY(to_c32_into(out));
    return out;
}

String MatArray::to_ascii(Allocator* alloc) const {
    const ArrayRef<u16> u16s = as_utf16();
    Allocator* dst_alloc = alloc ? alloc : data.allocator();
    String out(dst_alloc);
    out.reserve(u16s.size());
    for (usize i = 0; i < u16s.size(); ++i) {
        out.push_back(as<char>(u16s[i] & 0xFFu));
    }
    return out;
}

String MatArray::to_utf8(Allocator* alloc) const {
    const ArrayRef<u16> u16s = as_utf16();
    Allocator* dst_alloc = alloc ? alloc : data.allocator();
    String out(dst_alloc);
    out.reserve(u16s.size());
    encode_utf16_to_utf8(u16s, out);
    return out;
}

usize MatArray::num_cells() const noexcept {
    return (kind == MatClass::Cell && composite) ? composite->items.size() : 0;
}

Optional<const MatArray&> MatArray::cell(usize idx) const noexcept {
    if (kind != MatClass::Cell || !composite || idx >= composite->items.size()) return kNullOpt;
    return composite->items[idx];
}

Optional<MatArray&> MatArray::cell_mut(usize idx) noexcept {
    if (kind != MatClass::Cell || !composite || idx >= composite->items.size()) return kNullOpt;
    return composite->items[idx];
}

StringRef MatArray::object_class_name() const noexcept {
    return (kind == MatClass::Object && composite) ? composite->class_name.as_ref() : StringRef();
}

usize MatArray::num_fields() const noexcept {
    return ((kind == MatClass::Struct || kind == MatClass::Object) && composite) ? composite->field_names.size() : 0;
}

ArrayRef<String> MatArray::field_names() const noexcept {
    if ((kind != MatClass::Struct && kind != MatClass::Object) || !composite) return {};
    return ArrayRef<String>(composite->field_names.data(), composite->field_names.size());
}

Optional<usize> MatArray::find_field(StringRef name) const noexcept {
    const ArrayRef<String> names = field_names();
    for (usize i = 0; i < names.size(); ++i) {
        if (names[i].as_ref() == name) return i;
    }
    return {};
}

Optional<const MatArray&> MatArray::field(usize elem_idx, usize field_idx) const noexcept {
    if ((kind != MatClass::Struct && kind != MatClass::Object) || !composite) return kNullOpt;
    const usize n = numel();
    if (elem_idx >= n || field_idx >= composite->field_names.size()) return kNullOpt;
    const usize slot = field_idx * n + elem_idx;
    if (slot >= composite->items.size()) return kNullOpt;
    return composite->items[slot];
}

Optional<MatArray&> MatArray::field_mut(usize elem_idx, usize field_idx) noexcept {
    if ((kind != MatClass::Struct && kind != MatClass::Object) || !composite) return kNullOpt;
    const usize n = numel();
    if (elem_idx >= n || field_idx >= composite->field_names.size()) return kNullOpt;
    const usize slot = field_idx * n + elem_idx;
    if (slot >= composite->items.size()) return kNullOpt;
    return composite->items[slot];
}

Optional<const MatArray&> MatArray::field(StringRef name, usize elem_idx) const noexcept {
    const Optional<usize> idx = find_field(name);
    if (!idx.has_value()) return kNullOpt;
    return field(elem_idx, idx.value());
}

Optional<MatArray&> MatArray::field_mut(StringRef name, usize elem_idx) noexcept {
    const Optional<usize> idx = find_field(name);
    if (!idx.has_value()) return kNullOpt;
    return field_mut(elem_idx, idx.value());
}

MatArray MatArray::make_dense(MatClass kind, ArrayRef<usize> dims, bool complex, Allocator* alloc) {
    Allocator* a = resolve_alloc(alloc);
    MatArray arr(a);
    arr.kind = kind;
    arr.is_complex = complex;
    arr.dims = normalize_dims(dims, a);
    const usize elem_sz = class_element_bytes(kind);
    const usize n = arr.numel();
    usize total_bytes = 0;
    if (checked_mul(n, elem_sz, total_bytes)) {
        arr.data.assign(total_bytes, u8{0});
        if (complex) arr.imag_data.assign(total_bytes, u8{0});
    }
    return arr;
}

MatArray MatArray::from_f64(ArrayRef<usize> dims, ArrayRef<f64> vals, Allocator* alloc) {
    MatArray arr = make_dense(MatClass::Double, dims, false, alloc);
    const usize count = keel::min(arr.numel(), vals.size());
    if (count > 0) keel::mem_copy(arr.data.data(), vals.data(), count * sizeof(f64));
    return arr;
}

MatArray MatArray::from_mat_f64(MatRef<f64> mat, Allocator* alloc) {
    const usize d[2] = {mat.rows(), mat.cols()};
    return from_f64(ArrayRef<usize>(d, 2), mat.flat(), alloc);
}

MatArray MatArray::from_c64(ArrayRef<usize> dims, ArrayRef<c64> vals, Allocator* alloc) {
    MatArray arr = make_dense(MatClass::Double, dims, true, alloc);
    const usize count = keel::min(arr.numel(), vals.size());
    MutArrayRef<f64> re = arr.as_f64_mut();
    MutArrayRef<f64> im = arr.imag_f64_mut();
    for (usize i = 0; i < count; ++i) {
        re[i] = vals[i].real();
        im[i] = vals[i].imag();
    }
    return arr;
}

MatArray MatArray::from_f32(ArrayRef<usize> dims, ArrayRef<f32> vals, Allocator* alloc) {
    MatArray arr = make_dense(MatClass::Single, dims, false, alloc);
    const usize count = keel::min(arr.numel(), vals.size());
    if (count > 0) keel::mem_copy(arr.data.data(), vals.data(), count * sizeof(f32));
    return arr;
}

MatArray MatArray::from_mat_f32(MatRef<f32> mat, Allocator* alloc) {
    const usize d[2] = {mat.rows(), mat.cols()};
    return from_f32(ArrayRef<usize>(d, 2), mat.flat(), alloc);
}

MatArray MatArray::from_c32(ArrayRef<usize> dims, ArrayRef<c32> vals, Allocator* alloc) {
    MatArray arr = make_dense(MatClass::Single, dims, true, alloc);
    const usize count = keel::min(arr.numel(), vals.size());
    MutArrayRef<f32> re = arr.as_f32_mut();
    MutArrayRef<f32> im = arr.imag_f32_mut();
    for (usize i = 0; i < count; ++i) {
        re[i] = vals[i].real();
        im[i] = vals[i].imag();
    }
    return arr;
}

MatArray MatArray::from_logical(ArrayRef<usize> dims, ArrayRef<u8> vals, Allocator* alloc) {
    MatArray arr = make_dense(MatClass::Logical, dims, false, alloc);
    const usize count = keel::min(arr.numel(), vals.size());
    for (usize i = 0; i < count; ++i) arr.data[i] = (vals[i] != 0) ? u8{1} : u8{0};
    return arr;
}

MatArray MatArray::from_ascii(ArrayRef<usize> dims, StringRef chars, Allocator* alloc) {
    MatArray arr = make_dense(MatClass::Char, dims, false, alloc);
    const usize count = keel::min(arr.numel(), chars.size());
    auto* dst = reinterpret_cast<u16*>(arr.data.data());
    for (usize i = 0; i < count; ++i) dst[i] = as<u8>(chars[i]);
    return arr;
}

MatArray MatArray::from_string(StringRef str, Allocator* alloc) {
    const usize d[2] = {str.empty() ? usize{0} : usize{1}, str.size()};
    return from_ascii(ArrayRef<usize>(d, 2), str, alloc);
}

MatArray MatArray::from_utf8(StringRef utf8_str, Allocator* alloc) {
    Allocator* a = resolve_alloc(alloc);
    ArenaTemp scratch = get_scratch(a);
    Array<u16> u16s(scratch.allocator());
    if (!utf8_str.empty()) {
        decode_utf8_to_utf16(reinterpret_cast<const u8*>(utf8_str.data()), utf8_str.size(), u16s);
    }
    const usize d[2] = {u16s.empty() ? usize{0} : usize{1}, u16s.size()};
    MatArray arr = make_dense(MatClass::Char, ArrayRef<usize>(d, 2), false, a);
    if (!u16s.empty()) {
        keel::mem_copy(arr.data.data(), u16s.data(), u16s.size() * sizeof(u16));
    }
    return arr;
}

MatArray MatArray::make_cell(ArrayRef<usize> dims, Allocator* alloc) {
    Allocator* a = resolve_alloc(alloc);
    MatArray arr(a);
    arr.kind = MatClass::Cell;
    arr.dims = normalize_dims(dims, a);
    arr.composite = make_unique_in<MatComposite>(a, a);
    const usize n = arr.numel();
    arr.composite->items.reserve(n);
    for (usize i = 0; i < n; ++i) arr.composite->items.push_back(MatArray(a));
    return arr;
}

MatArray MatArray::make_struct(ArrayRef<usize> dims, ArrayRef<StringRef> names, Allocator* alloc) {
    Allocator* a = resolve_alloc(alloc);
    MatArray arr(a);
    arr.kind = MatClass::Struct;
    arr.dims = normalize_dims(dims, a);
    arr.composite = make_unique_in<MatComposite>(a, a);
    arr.composite->field_names.reserve(names.size());
    for (usize i = 0; i < names.size(); ++i) arr.composite->field_names.push_back(String::from(names[i], a));
    const usize n = arr.numel();
    usize slots = 0;
    if (checked_mul(names.size(), n, slots)) {
        arr.composite->items.reserve(slots);
        for (usize i = 0; i < slots; ++i) arr.composite->items.push_back(MatArray(a));
    }
    return arr;
}

MatArray MatArray::make_object(StringRef class_name, ArrayRef<usize> dims, ArrayRef<StringRef> names,
                               Allocator* alloc) {
    MatArray arr = make_struct(dims, names, alloc);
    arr.kind = MatClass::Object;
    arr.composite->class_name = String::from(class_name, resolve_alloc(alloc));
    return arr;
}

Optional<const MatArray&> MatFile::find(StringRef name) const noexcept {
    for (usize i = 0; i < vars.size(); ++i) {
        if (vars[i].name.as_ref() == name) return vars[i].value;
    }
    return kNullOpt;
}

Optional<MatArray&> MatFile::find_mut(StringRef name) noexcept {
    for (usize i = 0; i < vars.size(); ++i) {
        if (vars[i].name.as_ref() == name) return vars[i].value;
    }
    return kNullOpt;
}

usize MatVarTocEntry::numel() const noexcept {
    usize n = 0;
    return checked_numel(ArrayRef<usize>(dims.data(), dims.size()), n) ? n : 0;
}

Optional<const MatVarTocEntry&> MatToc::find(StringRef name) const noexcept {
    for (usize i = 0; i < vars.size(); ++i) {
        if (vars[i].name.as_ref() == name) return vars[i];
    }
    return kNullOpt;
}

namespace detail {
[[nodiscard]] bool is_mat73_bytes(ByteRef bytes) noexcept;
[[nodiscard]] bool is_mat73_reader(const ByteReader& reader) noexcept;
[[nodiscard]] Result<MatToc> read_mat73_toc(const ByteReader& reader, const MatReadOptions& opts, Allocator* alloc);
[[nodiscard]] Result<MatVar> read_mat73_variable(const ByteReader& reader, StringRef name,
                                                 const MatReadOptions& opts, Allocator* alloc);
[[nodiscard]] Result<MatFile> decode_mat73(ByteRef bytes, const MatReadOptions& opts, Allocator* alloc);
[[nodiscard]] Optional<Result<MatFile>> try_read_mat73_file(StringRef path, const MatReadOptions& opts,
                                                            Allocator* alloc);
[[nodiscard]] Result<Array<u8>> encode_mat73(ArrayRef<MatVar> vars, const MatWriteOptions& opts, Allocator* alloc);
[[nodiscard]] Error write_mat73_file(StringRef path, ArrayRef<MatVar> vars, const MatWriteOptions& opts);
} // namespace detail

namespace {

inline constexpr usize kMat5TocInitialPrefixBytes = 512u;
inline constexpr usize kMat5TocMaxHeaderBytes = 32768u;
inline constexpr usize kMat7TocCompressedChunkBytes = 256u;

[[nodiscard]] u32 peek_u32_endian(const u8* p, bool big_endian) noexcept {
    if (big_endian) {
        return (as<u32>(p[0]) << 24) | (as<u32>(p[1]) << 16) |
               (as<u32>(p[2]) << 8) | as<u32>(p[3]);
    }
    return as<u32>(p[0]) | (as<u32>(p[1]) << 8) |
           (as<u32>(p[2]) << 16) | (as<u32>(p[3]) << 24);
}

[[nodiscard]] Optional<MatClass> mx_class_to_mat_class(u8 array_class, bool is_logical) noexcept {
    if (array_class == kMxCellClass) return MatClass::Cell;
    if (array_class == kMxStructClass) return MatClass::Struct;
    if (array_class == kMxObjectClass || array_class == kMxFunctionClass || array_class == kMxOpaqueClass) {
        return MatClass::Object;
    }
    if (array_class == kMxSparseClass) return MatClass::Sparse;
    if (array_class == kMxCharClass) return MatClass::Char;
    if (is_logical) {
        switch (array_class) {
            case kMxDoubleClass:
            case kMxSingleClass:
            case kMxInt8Class:
            case kMxUint8Class:
            case kMxInt16Class:
            case kMxUint16Class:
            case kMxInt32Class:
            case kMxUint32Class:
            case kMxInt64Class:
            case kMxUint64Class:
                return MatClass::Logical;
            default:
                return kNullOpt;
        }
    }
    switch (array_class) {
        case kMxDoubleClass: return MatClass::Double;
        case kMxSingleClass: return MatClass::Single;
        case kMxInt8Class:   return MatClass::Int8;
        case kMxUint8Class:  return MatClass::Uint8;
        case kMxInt16Class:  return MatClass::Int16;
        case kMxUint16Class: return MatClass::Uint16;
        case kMxInt32Class:  return MatClass::Int32;
        case kMxUint32Class: return MatClass::Uint32;
        case kMxInt64Class:  return MatClass::Int64;
        case kMxUint64Class: return MatClass::Uint64;
        default:             return kNullOpt;
    }
}

enum class HeaderParseStatus : u8 {
    Ok = 0,
    NeedMoreBytes = 1,
    Error = 2,
};

[[nodiscard]] HeaderParseStatus parse_mat5_header_prefix(const u8* body, usize avail_body, usize full_matrix_bc,
                                                         bool big_endian, const MatReadOptions& opts,
                                                         MatVarTocEntry& out, Allocator* alloc, Error& out_err) {
    if (full_matrix_bc == 0u) {
        out.name.clear();
        out.kind = MatClass::Double;
        out.is_complex = false;
        out.dims.clear();
        out.dims.push_back(0u);
        out.dims.push_back(0u);
        out.approx_uncompressed_bytes = 0u;
        return HeaderParseStatus::Ok;
    }

    usize cur = 0u;
    auto next_subtag = [&](u32& out_type, u32& out_bc, const u8*& out_payload) noexcept -> HeaderParseStatus {
        if (cur > full_matrix_bc || full_matrix_bc - cur < 8u) {
            out_err = ErrorCode::EndOfFile;
            return HeaderParseStatus::Error;
        }
        if (cur > avail_body || avail_body - cur < 8u) {
            return HeaderParseStatus::NeedMoreBytes;
        }
        const u32 tag0 = peek_u32_endian(body + cur, big_endian);
        if ((tag0 >> 16) != 0u) {
            out_type = tag0 & 0xFFFFu;
            out_bc = (tag0 >> 16) & 0xFFFFu;
            if (out_bc > 4u) {
                out_err = ErrorCode::InvalidData;
                return HeaderParseStatus::Error;
            }
            out_payload = body + cur + 4u;
            cur += 8u;
            return HeaderParseStatus::Ok;
        }
        out_type = tag0;
        out_bc = peek_u32_endian(body + cur + 4u, big_endian);
        const usize rem_full = full_matrix_bc - cur - 8u;
        if (as<usize>(out_bc) > rem_full) {
            out_err = ErrorCode::InvalidData;
            return HeaderParseStatus::Error;
        }
        if (as<usize>(out_bc) > avail_body - cur - 8u) {
            return HeaderParseStatus::NeedMoreBytes;
        }
        out_payload = body + cur + 8u;
        usize padded = (as<usize>(out_bc) + 7u) & ~usize{7u};
        if (padded > rem_full) padded = as<usize>(out_bc);
        cur += 8u + padded;
        return HeaderParseStatus::Ok;
    };

    // 1. Array Flags
    u32 flags_type = 0u, flags_bc = 0u;
    const u8* flags_payload = nullptr;
    if (const auto st = next_subtag(flags_type, flags_bc, flags_payload); st != HeaderParseStatus::Ok) return st;
    if (flags_bc < 4u || flags_payload == nullptr) {
        out_err = ErrorCode::InvalidData;
        return HeaderParseStatus::Error;
    }
    const u32 flags_word = peek_u32_endian(flags_payload, big_endian);
    const u32 nzmax_word = (flags_bc >= 8u) ? peek_u32_endian(flags_payload + 4u, big_endian) : 0u;
    const u8 array_class = as<u8>(flags_word & 0xFFu);
    const u8 flags = as<u8>((flags_word >> 8) & 0xFFu);
    const bool is_logical = (flags & kMat5FlagLogical) != 0u;
    const bool is_complex = (flags & kMat5FlagComplex) != 0u;

    const auto kind_opt = mx_class_to_mat_class(array_class, is_logical);
    if (!kind_opt.has_value()) {
        out_err = ErrorCode::InvalidData;
        return HeaderParseStatus::Error;
    }

    if (array_class == kMxOpaqueClass) {
        u32 name_type = 0u, name_bc = 0u;
        const u8* name_payload = nullptr;
        if (const auto st = next_subtag(name_type, name_bc, name_payload); st != HeaderParseStatus::Ok) return st;
        out.name.clear();
        if (name_bc > 0u && name_payload != nullptr) {
            out.name = String::from(StringRef(reinterpret_cast<const char*>(name_payload), name_bc), alloc);
            while (!out.name.empty() && out.name.back() == '\0') out.name.pop_back();
        }
        u32 sys_type = 0u, sys_bc = 0u;
        const u8* sys_payload = nullptr;
        if (const auto st = next_subtag(sys_type, sys_bc, sys_payload); st != HeaderParseStatus::Ok) return st;
        u32 cname_type = 0u, cname_bc = 0u;
        const u8* cname_payload = nullptr;
        if (const auto st = next_subtag(cname_type, cname_bc, cname_payload); st != HeaderParseStatus::Ok) return st;
        out.class_name.clear();
        if (cname_bc > 0u && cname_payload != nullptr) {
            out.class_name = String::from(StringRef(reinterpret_cast<const char*>(cname_payload), cname_bc), alloc);
            while (!out.class_name.empty() && out.class_name.back() == '\0') out.class_name.pop_back();
        }
        out.kind = MatClass::Object;
        out.is_complex = false;
        out.dims.clear();
        out.dims.push_back(1u);
        out.dims.push_back(1u);
        out.approx_uncompressed_bytes = (full_matrix_bc > cur) ? (full_matrix_bc - cur) : 0u;
        return HeaderParseStatus::Ok;
    }

    // 2. Dimensions Array
    u32 dims_type = 0u, dims_bc = 0u;
    const u8* dims_payload = nullptr;
    if (const auto st = next_subtag(dims_type, dims_bc, dims_payload); st != HeaderParseStatus::Ok) return st;
    const usize raw_nd = as<usize>(dims_bc) / sizeof(i32);
    if (raw_nd > opts.max_rank) {
        out_err = ErrorCode::OutOfRange;
        return HeaderParseStatus::Error;
    }
    const usize nd = (raw_nd < 2u) ? 2u : raw_nd;

    out.dims.clear();
    out.dims.resize(nd);
    usize n_elems = 1u;
    for (usize i = 0u; i < nd; ++i) {
        usize di = 1u;
        if (i < raw_nd) {
            if (dims_payload == nullptr) {
                out_err = ErrorCode::InvalidData;
                return HeaderParseStatus::Error;
            }
            const i32 raw_dim = as<i32>(peek_u32_endian(dims_payload + i * 4u, big_endian));
            if (raw_dim < 0) {
                out_err = ErrorCode::InvalidData;
                return HeaderParseStatus::Error;
            }
            di = as<usize>(raw_dim);
        }
        out.dims[i] = di;
        if (!checked_mul(n_elems, di, n_elems)) {
            out_err = ErrorCode::OutOfRange;
            return HeaderParseStatus::Error;
        }
    }

    // 3. Array Name
    u32 name_type = 0u, name_bc = 0u;
    const u8* name_payload = nullptr;
    if (const auto st = next_subtag(name_type, name_bc, name_payload); st != HeaderParseStatus::Ok) return st;
    out.name.clear();
    if (name_bc > 0u && name_payload != nullptr) {
        out.name = String::from(StringRef(reinterpret_cast<const char*>(name_payload), name_bc), alloc);
        while (!out.name.empty() && out.name.back() == '\0') out.name.pop_back();
    }

    // 4. Optional Object Class Name
    out.class_name.clear();
    if (array_class == kMxObjectClass) {
        u32 cname_type = 0u, cname_bc = 0u;
        const u8* cname_payload = nullptr;
        if (const auto st = next_subtag(cname_type, cname_bc, cname_payload); st != HeaderParseStatus::Ok) return st;
        if (cname_bc > 0u && cname_payload != nullptr) {
            out.class_name = String::from(StringRef(reinterpret_cast<const char*>(cname_payload), cname_bc), alloc);
            while (!out.class_name.empty() && out.class_name.back() == '\0') out.class_name.pop_back();
        }
    }

    out.kind = *kind_opt;
    out.is_complex = (out.kind != MatClass::Char && out.kind != MatClass::Cell &&
                      out.kind != MatClass::Struct && out.kind != MatClass::Object)
                         ? is_complex
                         : false;

    const usize elem_sz = class_element_bytes(out.kind);
    if (elem_sz > 0u) {
        usize plane_bytes = 0u;
        if (checked_mul(n_elems, elem_sz, plane_bytes)) {
            usize total_bytes = plane_bytes;
            if (out.is_complex && !checked_mul(plane_bytes, usize{2u}, total_bytes)) {
                total_bytes = plane_bytes;
            }
            out.approx_uncompressed_bytes = total_bytes;
        }
    } else if (out.kind == MatClass::Sparse) {
        const usize nz = as<usize>(nzmax_word);
        const usize val_sz = (is_logical ? usize{1u} : usize{8u}) * (out.is_complex ? usize{2u} : usize{1u});
        usize nz_bytes = 0u;
        if (checked_mul(nz, val_sz + 4u, nz_bytes)) {
            out.approx_uncompressed_bytes = nz_bytes + (out.cols() + 1u) * 4u;
        }
    } else {
        out.approx_uncompressed_bytes = (full_matrix_bc > cur) ? (full_matrix_bc - cur) : 0u;
    }
    return HeaderParseStatus::Ok;
}

struct StreamMat5TopTag {
    u32 type = 0u;
    u32 byte_count = 0u;
    u64 payload_offset = 0u;
    u64 next_pos = 0u;
};

[[nodiscard]] Result<StreamMat5TopTag> read_mat5_top_tag_stream(const ByteReader& reader, u64 pos, u64 file_len,
                                                                bool big_endian) {
    if (pos > file_len || file_len - pos < 8u) return ErrorCode::EndOfFile;
    u8 hdr8[8] = {};
    KEEL_TRY(reader.read_exact(pos, MutByteRef(hdr8, 8u)));
    const u32 tag0 = peek_u32_endian(hdr8, big_endian);

    StreamMat5TopTag t;
    if ((tag0 >> 16) != 0u) {
        t.type = tag0 & 0xFFFFu;
        t.byte_count = (tag0 >> 16) & 0xFFFFu;
        if (t.byte_count > 4u) return ErrorCode::InvalidData;
        t.payload_offset = pos + 4u;
        t.next_pos = pos + 8u;
        return t;
    }

    t.type = tag0;
    t.byte_count = peek_u32_endian(hdr8 + 4u, big_endian);
    const u64 bc = as<u64>(t.byte_count);
    const u64 avail_after_hdr = file_len - pos - 8u;
    if (bc > avail_after_hdr) return ErrorCode::InvalidData;
    t.payload_offset = pos + 8u;

    u64 padded = (bc + 7u) & ~u64{7u};
    if (t.type == kMiCompressed) {
        const u64 unpadded_end = pos + 8u + bc;
        if (unpadded_end == file_len) {
            padded = bc;
        } else if (file_len - unpadded_end >= 8u) {
            u8 peek4[4] = {};
            if (reader.read_exact(unpadded_end, MutByteRef(peek4, 4u)).is_ok()) {
                const u32 next_type = peek_u32_endian(peek4, big_endian);
                if (next_type == kMiCompressed || next_type == kMiMatrix) {
                    padded = bc;
                }
            }
        }
    }
    if (padded > avail_after_hdr) padded = bc;
    t.next_pos = pos + 8u + padded;
    return t;
}

[[nodiscard]] Result<MatVarTocEntry> inspect_mat5_top_tag_toc(const ByteReader& reader, u64 tag_pos,
                                                              const StreamMat5TopTag& top, bool big_endian,
                                                              const MatReadOptions& opts, Allocator* dst_alloc) {
    MatVarTocEntry entry(dst_alloc);
    entry.file_offset = tag_pos;
    entry.byte_len = top.next_pos - tag_pos;

    ArenaTemp scratch = get_scratch(dst_alloc);
    if (top.type == kMiMatrix) {
        const usize full_bc = as<usize>(top.byte_count);
        usize fetch_n = keel::min(full_bc, kMat5TocInitialPrefixBytes);
        Array<u8> buf(scratch.allocator());
        while (true) {
            buf.resize(fetch_n);
            if (fetch_n > 0u) {
                KEEL_TRY(reader.read_exact(top.payload_offset, buf.as_mut_ref()));
            }
            Error perr = Error::ok();
            const HeaderParseStatus st =
                parse_mat5_header_prefix(buf.data(), buf.size(), full_bc, big_endian, opts, entry, dst_alloc, perr);
            if (st == HeaderParseStatus::Ok) return entry;
            if (st == HeaderParseStatus::Error) return perr;
            if (fetch_n >= full_bc || fetch_n >= kMat5TocMaxHeaderBytes) return ErrorCode::InvalidData;
            fetch_n = keel::min(full_bc, kMat5TocMaxHeaderBytes);
        }
    }

    if (top.type == kMiCompressed) {
        if (top.byte_count == 0u) return ErrorCode::InvalidData;
        keel::compress::InflateOptions iopts;
        iopts.max_output_bytes = kMat5TocMaxHeaderBytes + 512u;
        keel::compress::InflateStream infl(keel::compress::StreamFormat::Zlib, iopts, scratch.allocator());

        Array<u8> prefix(scratch.allocator());
        prefix.reserve(kMat5TocInitialPrefixBytes);
        u8 cchunk[kMat7TocCompressedChunkBytes];
        u64 c_rem = as<u64>(top.byte_count);
        u64 c_off = top.payload_offset;
        bool hit_cap = false;

        while (c_rem > 0u && !hit_cap) {
            const usize step = as<usize>(keel::min<u64>(c_rem, kMat7TocCompressedChunkBytes));
            KEEL_TRY(reader.read_exact(c_off, MutByteRef(cchunk, step)));
            c_off += step;
            c_rem -= step;

            const Error uerr = infl.update(ByteRef(cchunk, step));
            if (!uerr.is_ok()) {
                if (uerr.code == ErrorCode::OutOfRange) {
                    hit_cap = true;
                } else {
                    return uerr;
                }
            }
            Array<u8> piece = infl.take_output();
            if (!piece.empty()) prefix.append(piece.as_ref());

            if (prefix.size() >= 8u) {
                const u32 inner_type = peek_u32_endian(prefix.data(), big_endian);
                if (inner_type != kMiMatrix) return ErrorCode::InvalidData;
                const usize inner_bc = as<usize>(peek_u32_endian(prefix.data() + 4u, big_endian));
                if (opts.max_decompress_bytes > 0u && inner_bc > opts.max_decompress_bytes) {
                    return ErrorCode::OutOfRange;
                }
                Error perr = Error::ok();
                const HeaderParseStatus st = parse_mat5_header_prefix(
                    prefix.data() + 8u, prefix.size() - 8u, inner_bc, big_endian, opts, entry, dst_alloc, perr);
                if (st == HeaderParseStatus::Ok) return entry;
                if (st == HeaderParseStatus::Error) return perr;
            }
        }

        if (prefix.size() < 8u) return ErrorCode::EndOfFile;
        const u32 inner_type = peek_u32_endian(prefix.data(), big_endian);
        if (inner_type != kMiMatrix) return ErrorCode::InvalidData;
        const usize inner_bc = as<usize>(peek_u32_endian(prefix.data() + 4u, big_endian));
        Error perr = Error::ok();
        const HeaderParseStatus st = parse_mat5_header_prefix(
            prefix.data() + 8u, prefix.size() - 8u, inner_bc, big_endian, opts, entry, dst_alloc, perr);
        if (st == HeaderParseStatus::Ok) return entry;
        return (st == HeaderParseStatus::Error) ? perr : Error{ErrorCode::EndOfFile, 0};
    }

    return entry;
}

[[nodiscard]] Result<MatToc> read_mat4_toc(const ByteReader& reader, Allocator* dst_alloc) {
    const u64 file_len = reader.size();
    if (file_len < 20u) return ErrorCode::EndOfFile;

    u8 probe[280] = {};
    KEEL_TRY_ASSIGN(usize probe_n, reader.read_at(0u, MutByteRef(probe, sizeof(probe))));
    bool is_be = false;
    if (!looks_like_mat4_header(ArrayRef<u8>(probe, probe_n), is_be)) {
        return ErrorCode::InvalidData;
    }

    auto read_i32 = [is_be](const u8* src) noexcept -> i32 {
        return as<i32>(peek_u32_endian(src, is_be));
    };

    MatToc toc(dst_alloc);
    toc.version = MatVersion::V4;
    toc.big_endian = is_be;

    u64 pos = 0u;
    while (pos < file_len) {
        if (file_len - pos < 20u) return ErrorCode::EndOfFile;
        u8 hdr20[20] = {};
        KEEL_TRY(reader.read_exact(pos, MutByteRef(hdr20, 20u)));

        const i32 m_type = read_i32(hdr20);
        const i32 rows = read_i32(hdr20 + 4);
        const i32 cols = read_i32(hdr20 + 8);
        const i32 imagf = read_i32(hdr20 + 12);
        const i32 namlen = read_i32(hdr20 + 16);

        if (m_type < 0) return ErrorCode::InvalidData;
        const i32 m_endian = m_type / 1000;
        const i32 m_format = (m_type / 100) % 10;
        const i32 p_type = (m_type / 10) % 10;
        const i32 t_type = m_type % 10;

        if (m_endian != (is_be ? 1 : 0)) return ErrorCode::NotSupported;
        if (m_format != 0 || p_type > 5 || t_type > 2) return ErrorCode::InvalidData;
        if (t_type == 2) return ErrorCode::NotSupported;
        if (rows < 0 || cols < 0 || (imagf != 0 && imagf != 1) || namlen <= 0 || namlen > 256) {
            return ErrorCode::InvalidData;
        }

        const usize name_bytes = as<usize>(namlen);
        if (as<u64>(name_bytes) > file_len - pos - 20u) return ErrorCode::EndOfFile;
        u8 name_buf[256] = {};
        KEEL_TRY(reader.read_exact(pos + 20u, MutByteRef(name_buf, name_bytes)));

        usize actual_name_len = name_bytes;
        for (usize i = 0u; i < name_bytes; ++i) {
            if (name_buf[i] == 0u) {
                actual_name_len = i;
                break;
            }
        }
        if (actual_name_len == name_bytes) return ErrorCode::InvalidData;

        const usize r_sz = as<usize>(rows);
        const usize c_sz = as<usize>(cols);
        usize n_elems = 0u;
        if (!checked_mul(r_sz, c_sz, n_elems)) return ErrorCode::OutOfRange;

        MatClass kind = MatClass::Double;
        usize src_elem_sz = 8u;
        if (p_type == 1) { kind = MatClass::Single; src_elem_sz = 4u; }
        else if (p_type == 2) { kind = MatClass::Int32; src_elem_sz = 4u; }
        else if (p_type == 3) { kind = MatClass::Int16; src_elem_sz = 2u; }
        else if (p_type == 4) { kind = MatClass::Uint16; src_elem_sz = 2u; }
        else if (p_type == 5) { kind = MatClass::Uint8; src_elem_sz = 1u; }
        if (t_type == 1) kind = MatClass::Char;

        usize plane_bytes = 0u;
        if (!checked_mul(n_elems, src_elem_sz, plane_bytes)) return ErrorCode::OutOfRange;
        usize req_bytes = plane_bytes;
        const bool is_complex = (kind != MatClass::Char && imagf == 1);
        if (is_complex && !checked_mul(plane_bytes, usize{2u}, req_bytes)) return ErrorCode::OutOfRange;

        const u64 hdr_and_name = 20u + as<u64>(name_bytes);
        if (as<u64>(req_bytes) > file_len - pos - hdr_and_name) return ErrorCode::EndOfFile;
        const u64 rec_len = hdr_and_name + as<u64>(req_bytes);

        if (actual_name_len > 0u) {
            MatVarTocEntry entry(dst_alloc);
            entry.name = String::from(StringRef(reinterpret_cast<const char*>(name_buf), actual_name_len), dst_alloc);
            entry.kind = kind;
            entry.is_complex = is_complex;
            entry.dims.push_back(r_sz);
            entry.dims.push_back(c_sz);
            const usize mem_elem_sz = class_element_bytes(kind);
            usize approx = 0u;
            if (checked_mul(n_elems, mem_elem_sz * (is_complex ? 2u : 1u), approx)) {
                entry.approx_uncompressed_bytes = approx;
            }
            entry.file_offset = pos;
            entry.byte_len = rec_len;
            toc.vars.push_back(keel::move(entry));
        }

        pos += rec_len;
    }

    if (toc.vars.empty()) return ErrorCode::InvalidData;
    return toc;
}

[[nodiscard]] Result<MatVar> decode_mat5_single_record(const ByteReader& reader, u64 file_offset, u64 byte_len,
                                                       bool big_endian, StringRef target_name,
                                                       const MatReadOptions& opts, Allocator* dst_alloc) {
    if (byte_len < 8u || byte_len > as<u64>(Limits<usize>::kMax)) return ErrorCode::InvalidArgument;
    if (file_offset > reader.size() || byte_len > reader.size() - file_offset) return ErrorCode::EndOfFile;

    ArenaTemp scratch = get_scratch(dst_alloc);
    ByteRef slice{};
    Array<u8> owned_buf(scratch.allocator());
    const ByteRef contig = reader.contiguous_view();
    if (!contig.empty() && as<usize>(file_offset) + as<usize>(byte_len) <= contig.size()) {
        slice = ByteRef(contig.data() + as<usize>(file_offset), as<usize>(byte_len));
    } else {
        owned_buf.resize(as<usize>(byte_len));
        KEEL_TRY(reader.read_exact(file_offset, owned_buf.as_mut_ref()));
        slice = owned_buf.as_ref();
    }

    MatReader mr(slice.data(), slice.size(), big_endian);
    KEEL_TRY_ASSIGN(MatTag tag, mr.read_tag());

    if (tag.type == kMiCompressed) {
        keel::compress::InflateOptions iopts;
        iopts.max_output_bytes = opts.max_decompress_bytes;
        const usize cap_bound = (opts.max_decompress_bytes > 0u)
                                    ? opts.max_decompress_bytes
                                    : keel::compress::kDefaultMaxDecompressBytes;
        iopts.expected_size_hint =
            keel::min(cap_bound, keel::max<usize>(as<usize>(tag.byte_count) * 4u, usize{256u}));
        KEEL_TRY_ASSIGN(Array<u8> decomp,
                        keel::compress::zlib_decompress(ArrayRef<u8>(tag.payload, tag.byte_count), iopts,
                                                        scratch.allocator()));
        MatReader dr(decomp.data(), decomp.size(), big_endian);
        while (!dr.eof()) {
            if (dr.remaining() < 8u) break;
            KEEL_TRY_ASSIGN(MatVar item, decode_mat5_matrix(dr, opts, dst_alloc, 0u));
            if (target_name.empty() || item.name.as_ref() == target_name) {
                return item;
            }
        }
        return ErrorCode::NotFound;
    }

    if (tag.type == kMiMatrix) {
        KEEL_TRY_ASSIGN(MatVar item,
                        decode_mat5_matrix_payload(tag.payload, tag.byte_count, big_endian, opts, dst_alloc, 0u));
        if (!target_name.empty() && item.name.as_ref() != target_name) {
            return ErrorCode::NotFound;
        }
        return item;
    }

    return ErrorCode::InvalidData;
}

} // namespace

// ============================================================================
// Public Codec Entry Points
// ============================================================================

Optional<MatVersion> detect_version(ByteRef bytes) noexcept {
    if (bytes.size() < 8) return {};
    if (detail::is_mat73_bytes(bytes)) return MatVersion::V73;
    if (bytes.size() < 20) return {};
    if (bytes.size() >= 128 &&
        ((bytes[126] == as<u8>('I') && bytes[127] == as<u8>('M')) ||
         (bytes[126] == as<u8>('M') && bytes[127] == as<u8>('I')))) {
        const bool be = (bytes[126] == as<u8>('M'));
        if (bytes.size() >= 136) {
            const MatReader mr(bytes.data() + 128, bytes.size() - 128, be);
            const u32 first_type = mr.peek_u32(bytes.data() + 128);
            if (first_type == kMiCompressed) return MatVersion::V7;
        }
        return MatVersion::V6;
    }
    bool mat4_be = false;
    if (looks_like_mat4_header(bytes, mat4_be)) return MatVersion::V4;
    return {};
}

Result<MatToc> read_toc(const ByteReader& reader, const MatReadOptions& opts, Allocator* alloc) {
    Allocator* dst_alloc = resolve_alloc(alloc);
    const u64 file_len = reader.size();
    if (file_len < 8u) return ErrorCode::EndOfFile;
    if (detail::is_mat73_reader(reader)) {
        return detail::read_mat73_toc(reader, opts, dst_alloc);
    }
    if (file_len < 16u) return ErrorCode::EndOfFile;

    if (file_len >= 128u) {
        u8 hdr128[128] = {};
        KEEL_TRY(reader.read_exact(0u, MutByteRef(hdr128, 128u)));
        if ((hdr128[126] == as<u8>('I') && hdr128[127] == as<u8>('M')) ||
            (hdr128[126] == as<u8>('M') && hdr128[127] == as<u8>('I'))) {
            const bool is_be = (hdr128[126] == as<u8>('M') && hdr128[127] == as<u8>('I'));
            const u64 raw_subsys = is_be ? read_be64(hdr128 + 116u) : read_le64(hdr128 + 116u);
            const u64 subsys_off =
                (raw_subsys >= 128ULL && raw_subsys < file_len && raw_subsys != 0x2020202020202020ULL)
                    ? raw_subsys
                    : 0ULL;

            MatToc toc(dst_alloc);
            toc.big_endian = is_be;
            toc.version = MatVersion::V6;
            {
                usize hlen = 116u;
                while (hlen > 0u && (hdr128[hlen - 1u] == 0u || hdr128[hlen - 1u] == as<u8>(' '))) --hlen;
                toc.header_text = String::from(StringRef(reinterpret_cast<const char*>(hdr128), hlen), dst_alloc);
            }

            u64 pos = 128u;
            while (pos < file_len) {
                if (file_len - pos < 8u) break;
                KEEL_TRY_ASSIGN(StreamMat5TopTag top, read_mat5_top_tag_stream(reader, pos, file_len, is_be));
                if (top.type == kMiCompressed) {
                    toc.version = MatVersion::V7;
                }
                if (subsys_off != 0ULL && pos == subsys_off) {
                    pos = top.next_pos;
                    continue;
                }
                if (top.type == kMiCompressed || top.type == kMiMatrix) {
                    KEEL_TRY_ASSIGN(MatVarTocEntry entry,
                                    inspect_mat5_top_tag_toc(reader, pos, top, is_be, opts, dst_alloc));
                    if (!entry.name.empty()) {
                        toc.vars.push_back(keel::move(entry));
                    }
                }
                pos = top.next_pos;
            }

            if (toc.vars.empty()) return ErrorCode::InvalidData;
            return toc;
        }
    }

    return read_mat4_toc(reader, dst_alloc);
}

Result<MatToc> decode_toc(ByteRef bytes, const MatReadOptions& opts, Allocator* alloc) {
    MemoryReader mr(bytes);
    return read_toc(mr, opts, alloc);
}

Result<MatToc> read_file_toc(StringRef path, const MatReadOptions& opts, Allocator* alloc) {
    KEEL_TRY_ASSIGN(FileReader fr, FileReader::open(path));
    return read_toc(fr, opts, alloc);
}

Result<MatVar> read_variable(const ByteReader& reader, const MatToc& toc, const MatVarTocEntry& entry,
                             const MatReadOptions& opts, Allocator* alloc) {
    Allocator* dst_alloc = resolve_alloc(alloc);
    if (toc.version == MatVersion::V73) {
        return detail::read_mat73_variable(reader, entry.name.as_ref(), opts, dst_alloc);
    }
    if (toc.version == MatVersion::V4) {
        if (entry.byte_len < 20u || entry.byte_len > as<u64>(Limits<usize>::kMax)) {
            return ErrorCode::InvalidArgument;
        }
        if (entry.file_offset > reader.size() || entry.byte_len > reader.size() - entry.file_offset) {
            return ErrorCode::EndOfFile;
        }
        ArenaTemp scratch = get_scratch(dst_alloc);
        Array<u8> rec(scratch.allocator());
        rec.resize(as<usize>(entry.byte_len));
        KEEL_TRY(reader.read_exact(entry.file_offset, rec.as_mut_ref()));
        KEEL_TRY_ASSIGN(MatFile mf, decode_mat4(rec.as_ref(), dst_alloc));
        if (mf.vars.empty()) return ErrorCode::NotFound;
        return keel::move(mf.vars[0]);
    }
    KEEL_TRY_ASSIGN(MatVar var,
                    decode_mat5_single_record(reader, entry.file_offset, entry.byte_len, toc.big_endian,
                                              entry.name.as_ref(), opts, dst_alloc));
    if (reader.size() >= 128u) {
        u8 hdr128[128] = {};
        if (reader.read_exact(0u, MutByteRef(hdr128, 128u)).is_ok()) {
            const u64 raw_subsys = toc.big_endian ? read_be64(hdr128 + 116u) : read_le64(hdr128 + 116u);
            if (raw_subsys >= 128ULL && raw_subsys < reader.size() && raw_subsys != 0x2020202020202020ULL) {
                if (auto top_sub = read_mat5_top_tag_stream(reader, raw_subsys, reader.size(), toc.big_endian);
                    top_sub.is_ok()) {
                    ArenaTemp scratch = get_scratch(dst_alloc);
                    if (auto sub_var = decode_mat5_single_record(
                            reader, raw_subsys, top_sub->next_pos - raw_subsys, toc.big_endian,
                            StringRef{}, opts, scratch.allocator());
                        sub_var.is_ok()) {
                        const MatArray* fw_cells = nullptr;
                        if (sub_var->value.kind == MatClass::Cell) {
                            fw_cells = &sub_var->value;
                        } else if (const auto mcos_f = sub_var->value.field("MCOS"); mcos_f.has_value() &&
                                   mcos_f->kind == MatClass::Cell) {
                            fw_cells = &(*mcos_f);
                        }
                        if (fw_cells != nullptr) {
                            detail::resolve_mcos_tree(var.value, *fw_cells, toc.big_endian,
                                                      opts.max_nesting_depth, dst_alloc);
                        }
                    }
                }
            }
        }
    }
    return var;
}

Result<MatVar> read_variable(const ByteReader& reader, StringRef name, const MatReadOptions& opts,
                             Allocator* alloc) {
    if (name.empty()) return ErrorCode::NotFound;
    Allocator* dst_alloc = resolve_alloc(alloc);
    if (reader.size() < 8u) return ErrorCode::EndOfFile;
    if (detail::is_mat73_reader(reader)) {
        return detail::read_mat73_variable(reader, name, opts, dst_alloc);
    }
    ArenaTemp scratch = get_scratch(dst_alloc);
    KEEL_TRY_ASSIGN(MatToc toc, read_toc(reader, opts, scratch.allocator()));
    const MatVarTocEntry* found = nullptr;
    for (usize i = 0u; i < toc.vars.size(); ++i) {
        if (toc.vars[i].name.as_ref() == name) {
            found = &toc.vars[i]; // MATLAB load semantics: last occurrence wins if duplicate names exist
        }
    }
    if (found == nullptr) return ErrorCode::NotFound;
    return read_variable(reader, toc, *found, opts, dst_alloc);
}

Result<MatVar> decode_variable(ByteRef bytes, StringRef name, const MatReadOptions& opts, Allocator* alloc) {
    MemoryReader mr(bytes);
    return read_variable(mr, name, opts, alloc);
}

Result<MatVar> read_file_variable(StringRef path, StringRef name, const MatReadOptions& opts, Allocator* alloc) {
    KEEL_TRY_ASSIGN(FileReader fr, FileReader::open(path));
    return read_variable(fr, name, opts, alloc);
}

Result<MatFile> decode(ByteRef bytes, const MatReadOptions& opts, Allocator* alloc) {
    Allocator* dst_alloc = resolve_alloc(alloc);
    if (bytes.size() < 8) return ErrorCode::EndOfFile;
    if (detail::is_mat73_bytes(bytes)) {
        return detail::decode_mat73(bytes, opts, dst_alloc);
    }
    if (bytes.size() < 16) return ErrorCode::EndOfFile;

    // MAT5 header check: bytes 126..127 == 'IM' (LE) or 'MI' (BE).
    if (bytes.size() >= 128 &&
        ((bytes[126] == as<u8>('I') && bytes[127] == as<u8>('M')) ||
         (bytes[126] == as<u8>('M') && bytes[127] == as<u8>('I')))) {
        const bool is_be = (bytes[126] == as<u8>('M') && bytes[127] == as<u8>('I'));
        const u64 raw_subsys = is_be ? read_be64(bytes.data() + 116u) : read_le64(bytes.data() + 116u);
        const u64 subsys_off =
            (raw_subsys >= 128ULL && raw_subsys < as<u64>(bytes.size()) && raw_subsys != 0x2020202020202020ULL)
                ? raw_subsys
                : 0ULL;

        MatFile file(dst_alloc);
        file.big_endian = is_be;
        file.version = MatVersion::V6;
        {
            usize hlen = 116;
            while (hlen > 0 && (bytes[hlen - 1] == 0u || bytes[hlen - 1] == as<u8>(' '))) --hlen;
            file.header_text = String::from(StringRef(reinterpret_cast<const char*>(bytes.data()), hlen), dst_alloc);
        }

        ArenaTemp subsys_scratch = get_scratch(dst_alloc);
        Optional<MatVar> subsys_holder;

        MatReader mr(bytes.data() + 128, bytes.size() - 128, is_be);
        while (!mr.eof()) {
            if (mr.remaining() < 8) break;
            const u64 rec_file_off = 128ULL + as<u64>(bytes.size() - 128u - mr.remaining());
            const bool is_subsys_rec = (subsys_off != 0ULL && rec_file_off == subsys_off);
            Allocator* rec_alloc = is_subsys_rec ? subsys_scratch.allocator() : dst_alloc;

            auto tag_res = mr.read_tag();
            if (!tag_res.is_ok()) return tag_res.error();
            const MatTag tag = tag_res.value();

            if (tag.type == kMiCompressed) {
                file.version = MatVersion::V7;
                ArenaTemp scratch = get_scratch(rec_alloc);
                keel::compress::InflateOptions iopts;
                iopts.max_output_bytes = opts.max_decompress_bytes;
                const usize cap_bound = (opts.max_decompress_bytes > 0u)
                                            ? opts.max_decompress_bytes
                                            : keel::compress::kDefaultMaxDecompressBytes;
                iopts.expected_size_hint = keel::min(cap_bound, keel::max<usize>(as<usize>(tag.byte_count) * 4u, usize{256u}));
                auto decomp =
                    keel::compress::zlib_decompress(ArrayRef<u8>(tag.payload, tag.byte_count), iopts, scratch.allocator());
                if (!decomp.is_ok()) return decomp.error();

                const Array<u8>& buf = decomp.value();
                MatReader decomp_reader(buf.data(), buf.size(), is_be);
                while (!decomp_reader.eof()) {
                    if (decomp_reader.remaining() < 8) break;
                    auto item_res = decode_mat5_matrix(decomp_reader, opts, rec_alloc, 0);
                    if (!item_res.is_ok()) return item_res.error();
                    if (is_subsys_rec) {
                        subsys_holder = keel::move(item_res.value());
                    } else if (!item_res.value().name.empty()) {
                        file.vars.push_back(keel::move(item_res.value()));
                    }
                }
            } else if (tag.type == kMiMatrix) {
                auto item_res = decode_mat5_matrix_payload(tag.payload, tag.byte_count, is_be, opts, rec_alloc, 0);
                if (!item_res.is_ok()) return item_res.error();
                if (is_subsys_rec) {
                    subsys_holder = keel::move(item_res.value());
                } else if (!item_res.value().name.empty()) {
                    file.vars.push_back(keel::move(item_res.value()));
                }
            }
        }

        if (subsys_holder.has_value()) {
            const MatArray* fw_cells = nullptr;
            if (subsys_holder->value.kind == MatClass::Cell) {
                fw_cells = &subsys_holder->value;
            } else if (const auto mcos_f = subsys_holder->value.field("MCOS");
                       mcos_f.has_value() && mcos_f->kind == MatClass::Cell) {
                fw_cells = &(*mcos_f);
            }
            if (fw_cells != nullptr) {
                for (usize vi = 0u; vi < file.vars.size(); ++vi) {
                    detail::resolve_mcos_tree(file.vars[vi].value, *fw_cells, is_be,
                                              opts.max_nesting_depth, dst_alloc);
                }
            }
        }

        if (file.vars.empty()) return ErrorCode::InvalidData;
        return file;
    }

    return decode_mat4(bytes, dst_alloc);
}

Result<Array<u8>> encode(ArrayRef<MatVar> vars, const MatWriteOptions& opts, Allocator* alloc) {
    Allocator* dst_alloc = resolve_alloc(alloc);
    if (opts.version == MatVersion::V73) {
        return detail::encode_mat73(vars, opts, dst_alloc);
    }
    if (opts.version == MatVersion::V4) {
        return encode_mat4(vars, dst_alloc);
    }

    MatWriter mw(dst_alloc);

    // Level 5 128-byte header (standard format prefix for MAT5 interoperability).
    const StringRef default_hdr("MATLAB 5.0 MAT-file, Platform: keel::matfile, Created by keel::matfile");
    const StringRef hdr_src = opts.header_text.empty() ? default_hdr : opts.header_text;
    u8 hdr_buf[116];
    for (usize i = 0; i < 116; ++i) hdr_buf[i] = as<u8>(' ');
    const usize copy_len = keel::min(hdr_src.size(), usize{116});
    if (copy_len > 0) keel::mem_copy(hdr_buf, hdr_src.data(), copy_len);
    mw.write_bytes(hdr_buf, 116);

    const u8 zero_subsys[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    mw.write_bytes(zero_subsys, 8);
    mw.write_u16_le(0x0100u);
    mw.write_u8(as<u8>('I'));
    mw.write_u8(as<u8>('M'));

    for (usize i = 0; i < vars.size(); ++i) {
        ArenaTemp item_scratch = get_scratch(dst_alloc);
        MatWriter item_writer(item_scratch.allocator());
        const Error err = encode_mat5_matrix(item_writer, vars[i].name.as_ref(), vars[i].value, item_scratch.allocator());
        if (!err.is_ok()) return err;

        if (opts.version == MatVersion::V7) {
            Array<u8> comp = keel::compress::zlib_compress(
                ArrayRef<u8>(item_writer.bytes.data(), item_writer.bytes.size()),
                opts.compression_level, item_scratch.allocator());
            if (comp.size() > as<usize>(Limits<u32>::kMax)) return ErrorCode::OutOfRange;
            mw.write_tag(kMiCompressed, comp.data(), as<u32>(comp.size()));
        } else {
            mw.write_bytes(item_writer.bytes.data(), item_writer.bytes.size());
        }
    }

    return keel::move(mw.bytes);
}

Result<MatFile> read_file(StringRef path, const MatReadOptions& opts, Allocator* alloc) {
    Allocator* dst_alloc = resolve_alloc(alloc);
    if (auto v73 = detail::try_read_mat73_file(path, opts, dst_alloc); v73.has_value()) {
        return keel::move(*v73);
    }
    ArenaTemp scratch = get_scratch(dst_alloc);
    auto raw = fs_read_file(path, scratch.allocator());
    if (!raw.is_ok()) return raw.error();
    return decode(ByteRef(raw.value().data(), raw.value().size()), opts, dst_alloc);
}

Error write_file(StringRef path, ArrayRef<MatVar> vars, const MatWriteOptions& opts) {
    if (opts.version == MatVersion::V73) {
        return detail::write_mat73_file(path, vars, opts);
    }
    ArenaTemp scratch = get_scratch();
    auto encoded = encode(vars, opts, scratch.allocator());
    if (!encoded.is_ok()) return encoded.error();
    return fs_write_file(path, ByteRef(encoded.value().data(), encoded.value().size()));
}

} // namespace keel::matfile
