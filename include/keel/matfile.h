#pragma once

#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/io.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/optional.h"
#include "keel/ref.h"
#include "keel/result.h"
#include "keel/smart_ptr.h"
#include "keel/string.h"

namespace keel::matfile {

// ============================================================================
// 1. MAT Format Enums & Constants
// ============================================================================

/// Supported MAT binary container versions.
enum class MatVersion : u8 {
    V4 = 4,   // Level 4 (uncompressed 2D numeric/char matrices)
    V6 = 6,   // Level 5 uncompressed
    V7 = 7,   // Level 5 with per-variable ZLIB compression
    V73 = 73, // Level 7.3 HDF5-backed container (512-byte MAT header + HDF5)
};

/// Logical array class carried by a `MatArray`.
enum class MatClass : u8 {
    Double = 0,
    Single = 1,
    Int8 = 2,
    Uint8 = 3,
    Int16 = 4,
    Uint16 = 5,
    Int32 = 6,
    Uint32 = 7,
    Int64 = 8,
    Uint64 = 9,
    Logical = 10,
    Char = 11,   // Stored as UTF-16 code units (`u16`) in `data`
    Cell = 12,   // Child arrays stored in `composite->items`
    Struct = 13, // Field names + field arrays in `composite`
    Object = 14, // Class name + property names + values in `composite`
    Sparse = 15, // CSC sparse matrix (`data`, optional `imag_data`, `composite->sparse_ir`/`sparse_jc`)
};

inline constexpr usize kDefaultMaxMatDecompressBytes = 512ULL * 1024ULL * 1024ULL;
inline constexpr usize kDefaultMaxMatNestingDepth = 64;
inline constexpr usize kDefaultMaxMatRank = 32;

/// Element byte width for dense classes (returns 0 for Cell/Struct/Object/Sparse).
[[nodiscard]] constexpr usize class_element_bytes(MatClass kind) noexcept {
    switch (kind) {
        case MatClass::Double:
        case MatClass::Int64:
        case MatClass::Uint64:
            return 8;
        case MatClass::Single:
        case MatClass::Int32:
        case MatClass::Uint32:
            return 4;
        case MatClass::Int16:
        case MatClass::Uint16:
        case MatClass::Char:
            return 2;
        case MatClass::Int8:
        case MatClass::Uint8:
        case MatClass::Logical:
            return 1;
        case MatClass::Cell:
        case MatClass::Struct:
        case MatClass::Object:
        case MatClass::Sparse:
            return 0;
    }
    return 0;
}

[[nodiscard]] constexpr bool class_is_numeric(MatClass kind) noexcept {
    switch (kind) {
        case MatClass::Double:
        case MatClass::Single:
        case MatClass::Int8:
        case MatClass::Uint8:
        case MatClass::Int16:
        case MatClass::Uint16:
        case MatClass::Int32:
        case MatClass::Uint32:
        case MatClass::Int64:
        case MatClass::Uint64:
            return true;
        default:
            return false;
    }
}

// ============================================================================
// 2. Neutral MAT Data Model (Column-Major ND Arrays, Cells, Structs, Sparse)
// ============================================================================

struct MatComposite;

/// Value-neutral MAT array node (move-only, allocator-aware).
struct MatArray {
    MatClass kind = MatClass::Double;
    bool is_complex = false;
    Array<usize> dims;
    Array<u8> data;
    Array<u8> imag_data;
    UniquePtr<MatComposite> composite;

    MatArray() noexcept = default;
    explicit MatArray(Allocator* alloc) noexcept
        : dims(alloc), data(alloc), imag_data(alloc), composite(nullptr) {}

    MatArray(MatArray&&) noexcept = default;
    MatArray& operator=(MatArray&&) noexcept = default;
    MatArray(const MatArray&) = delete;
    MatArray& operator=(const MatArray&) = delete;
    ~MatArray() noexcept = default;

    [[nodiscard]] usize rank() const noexcept { return dims.size(); }
    [[nodiscard]] usize rows() const noexcept { return dims.size() >= 1 ? dims[0] : 0; }
    [[nodiscard]] usize cols() const noexcept { return dims.size() >= 2 ? dims[1] : (dims.size() == 1 ? 1 : 0); }
    [[nodiscard]] usize numel() const noexcept;
    [[nodiscard]] bool is_numeric() const noexcept { return class_is_numeric(kind); }
    [[nodiscard]] bool is_empty() const noexcept { return numel() == 0; }

    // Typed views over dense real/value buffer `data`.
    [[nodiscard]] ArrayRef<f64> as_f64() const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] MutArrayRef<f64> as_f64_mut() noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] ArrayRef<f32> as_f32() const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] MutArrayRef<f32> as_f32_mut() noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] ArrayRef<i8> as_i8() const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] MutArrayRef<i8> as_i8_mut() noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] ArrayRef<u8> as_u8() const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] MutArrayRef<u8> as_u8_mut() noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] ArrayRef<i16> as_i16() const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] MutArrayRef<i16> as_i16_mut() noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] ArrayRef<u16> as_u16() const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] MutArrayRef<u16> as_u16_mut() noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] ArrayRef<i32> as_i32() const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] MutArrayRef<i32> as_i32_mut() noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] ArrayRef<u32> as_u32() const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] MutArrayRef<u32> as_u32_mut() noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] ArrayRef<i64> as_i64() const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] MutArrayRef<i64> as_i64_mut() noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] ArrayRef<u64> as_u64() const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] MutArrayRef<u64> as_u64_mut() noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] ArrayRef<u8> as_logical() const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] MutArrayRef<u8> as_logical_mut() noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] ArrayRef<u16> as_utf16() const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] MutArrayRef<u16> as_utf16_mut() noexcept KEEL_LIFETIMEBOUND;

    // Column-major 2D matrix views (`MatRef<T>` / `MutMatRef<T>`) for 2D dense real matrices.
    [[nodiscard]] MatRef<f64> as_mat_f64() const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] MutMatRef<f64> as_mat_f64_mut() noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] MatRef<f32> as_mat_f32() const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] MutMatRef<f32> as_mat_f32_mut() noexcept KEEL_LIFETIMEBOUND;

    // Typed views over dense imaginary buffer `imag_data` (valid when `is_complex == true`).
    [[nodiscard]] ArrayRef<f64> imag_f64() const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] MutArrayRef<f64> imag_f64_mut() noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] ArrayRef<f32> imag_f32() const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] MutArrayRef<f32> imag_f32_mut() noexcept KEEL_LIFETIMEBOUND;

    // Interleaved complex extraction from split real/imag MAT planes.
    [[nodiscard]] Error to_c64_into(MutArrayRef<c64> out) const noexcept;
    [[nodiscard]] Result<Array<c64>> to_c64(Allocator* alloc = nullptr) const;
    [[nodiscard]] Error to_c32_into(MutArrayRef<c32> out) const noexcept;
    [[nodiscard]] Result<Array<c32>> to_c32(Allocator* alloc = nullptr) const;

    /// Convert `MatClass::Char` (UTF-16 code units) to an ASCII/Latin-1 byte string.
    [[nodiscard]] String to_ascii(Allocator* alloc = nullptr) const;

    /// Convert `MatClass::Char` (UTF-16 code units) to a UTF-8 string.
    [[nodiscard]] String to_utf8(Allocator* alloc = nullptr) const;

    // Composite accessors (Cell / Struct / Object).
    [[nodiscard]] usize num_cells() const noexcept;
    [[nodiscard]] Optional<const MatArray&> cell(usize idx) const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] Optional<MatArray&> cell_mut(usize idx) noexcept KEEL_LIFETIMEBOUND;

    [[nodiscard]] StringRef object_class_name() const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] usize num_fields() const noexcept;
    [[nodiscard]] ArrayRef<String> field_names() const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] Optional<usize> find_field(StringRef name) const noexcept;
    [[nodiscard]] Optional<const MatArray&> field(usize elem_idx, usize field_idx) const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] Optional<MatArray&> field_mut(usize elem_idx, usize field_idx) noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] Optional<const MatArray&> field(StringRef name, usize elem_idx = 0) const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] Optional<MatArray&> field_mut(StringRef name, usize elem_idx = 0) noexcept KEEL_LIFETIMEBOUND;

    // Factories.
    [[nodiscard]] static MatArray make_dense(MatClass kind, ArrayRef<usize> dims, bool complex = false,
                                             Allocator* alloc = nullptr);
    [[nodiscard]] static MatArray from_f64(ArrayRef<usize> dims, ArrayRef<f64> vals,
                                           Allocator* alloc = nullptr);
    [[nodiscard]] static MatArray from_mat_f64(MatRef<f64> mat, Allocator* alloc = nullptr);
    [[nodiscard]] static MatArray from_c64(ArrayRef<usize> dims, ArrayRef<c64> vals,
                                           Allocator* alloc = nullptr);
    [[nodiscard]] static MatArray from_f32(ArrayRef<usize> dims, ArrayRef<f32> vals,
                                           Allocator* alloc = nullptr);
    [[nodiscard]] static MatArray from_mat_f32(MatRef<f32> mat, Allocator* alloc = nullptr);
    [[nodiscard]] static MatArray from_c32(ArrayRef<usize> dims, ArrayRef<c32> vals,
                                           Allocator* alloc = nullptr);
    [[nodiscard]] static MatArray from_logical(ArrayRef<usize> dims, ArrayRef<u8> vals,
                                               Allocator* alloc = nullptr);
    [[nodiscard]] static MatArray from_ascii(ArrayRef<usize> dims, StringRef chars,
                                             Allocator* alloc = nullptr);
    [[nodiscard]] static MatArray from_string(StringRef str, Allocator* alloc = nullptr);
    [[nodiscard]] static MatArray from_utf8(StringRef utf8_str, Allocator* alloc = nullptr);
    [[nodiscard]] static MatArray make_cell(ArrayRef<usize> dims, Allocator* alloc = nullptr);
    [[nodiscard]] static MatArray make_struct(ArrayRef<usize> dims, ArrayRef<StringRef> field_names,
                                              Allocator* alloc = nullptr);
    [[nodiscard]] static MatArray make_object(StringRef class_name, ArrayRef<usize> dims,
                                              ArrayRef<StringRef> field_names, Allocator* alloc = nullptr);
};

/// Auxiliary storage for Cell, Struct, Object, and Sparse `MatArray` instances.
struct MatComposite {
    String class_name;
    Array<String> field_names;
    Array<MatArray> items; // Cell elements, or Struct/Object fields[field_idx * numel + elem_idx]
    usize sparse_nzmax = 0;
    Array<u32> sparse_ir;
    Array<u32> sparse_jc;

    MatComposite() noexcept = default;
    explicit MatComposite(Allocator* alloc) noexcept
        : class_name(alloc), field_names(alloc), items(alloc), sparse_ir(alloc), sparse_jc(alloc) {}
};

/// Named variable stored in a MAT file.
struct MatVar {
    String name;
    MatArray value;

    MatVar() noexcept = default;
    explicit MatVar(Allocator* alloc) noexcept : name(alloc), value(alloc) {}
    MatVar(String var_name, MatArray var_val) noexcept : name(keel::move(var_name)), value(keel::move(var_val)) {}
};

/// Decoded MAT file container.
struct MatFile {
    String header_text;
    MatVersion version = MatVersion::V7;
    bool big_endian = false;
    Array<MatVar> vars;

    MatFile() noexcept = default;
    explicit MatFile(Allocator* alloc) noexcept : header_text(alloc), vars(alloc) {}

    [[nodiscard]] Optional<const MatArray&> find(StringRef name) const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] Optional<MatArray&> find_mut(StringRef name) noexcept KEEL_LIFETIMEBOUND;
};

/// Metadata entry for a top-level variable in a MAT file Table of Contents (`MatToc`).
struct MatVarTocEntry {
    String name;
    MatClass kind = MatClass::Double;
    bool is_complex = false;
    String class_name; // Populated when `kind == MatClass::Object`
    Array<usize> dims;
    usize approx_uncompressed_bytes = 0;
    u64 file_offset = 0; // Top-level record offset in stream (v4/v6/v7; 0 for v7.3 HDF5)
    u64 byte_len = 0;    // Top-level record byte length in stream (v4/v6/v7; 0 for v7.3 HDF5)

    MatVarTocEntry() noexcept = default;
    explicit MatVarTocEntry(Allocator* alloc) noexcept
        : name(alloc), class_name(alloc), dims(alloc) {}

    [[nodiscard]] usize rank() const noexcept { return dims.size(); }
    [[nodiscard]] usize rows() const noexcept { return dims.size() >= 1 ? dims[0] : 0; }
    [[nodiscard]] usize cols() const noexcept { return dims.size() >= 2 ? dims[1] : (dims.size() == 1 ? 1 : 0); }
    [[nodiscard]] usize numel() const noexcept;
};

/// Fast Table of Contents of a MAT container (v4, v6, v7, or v7.3) decoded without loading matrix payloads.
struct MatToc {
    String header_text;
    MatVersion version = MatVersion::V7;
    bool big_endian = false;
    Array<MatVarTocEntry> vars;

    MatToc() noexcept = default;
    explicit MatToc(Allocator* alloc) noexcept : header_text(alloc), vars(alloc) {}

    [[nodiscard]] Optional<const MatVarTocEntry&> find(StringRef name) const noexcept KEEL_LIFETIMEBOUND;
};

// ============================================================================
// 3. Codec Options & Public API
// ============================================================================

struct MatReadOptions {
    usize max_decompress_bytes = kDefaultMaxMatDecompressBytes;
    usize max_nesting_depth = kDefaultMaxMatNestingDepth;
    usize max_rank = kDefaultMaxMatRank;
};

struct MatWriteOptions {
    MatVersion version = MatVersion::V7;
    i32 compression_level = 6;
    StringRef header_text = {};
};

/// Inspect raw bytes and detect whether they look like a MAT Level-5, Level-7.3, or Level-4 file.
[[nodiscard]] Optional<MatVersion> detect_version(ByteRef bytes) noexcept;

/// Read the Table of Contents of a MAT stream (v4, v6, v7, or v7.3) without decoding variable payloads.
[[nodiscard]] Result<MatToc> read_toc(const ByteReader& reader, const MatReadOptions& opts = {},
                                      Allocator* alloc = nullptr);

/// Decode the Table of Contents of an in-memory MAT buffer without decoding variable payloads.
[[nodiscard]] Result<MatToc> decode_toc(ByteRef bytes, const MatReadOptions& opts = {},
                                        Allocator* alloc = nullptr);

/// Read the Table of Contents of a `.mat` file on disk via streaming `keel::FileReader`.
[[nodiscard]] Result<MatToc> read_file_toc(StringRef path, const MatReadOptions& opts = {},
                                           Allocator* alloc = nullptr);

/// Selectively read and decode a single top-level variable using a pre-parsed `MatToc` entry (O(1) offset jump on v4/v6/v7).
[[nodiscard]] Result<MatVar> read_variable(const ByteReader& reader, const MatToc& toc,
                                           const MatVarTocEntry& entry, const MatReadOptions& opts = {},
                                           Allocator* alloc = nullptr);

/// Selectively read and decode a single top-level variable by name (`ErrorCode::NotFound` if absent).
[[nodiscard]] Result<MatVar> read_variable(const ByteReader& reader, StringRef name,
                                           const MatReadOptions& opts = {}, Allocator* alloc = nullptr);

/// Selectively decode a single top-level variable by name from an in-memory MAT buffer.
[[nodiscard]] Result<MatVar> decode_variable(ByteRef bytes, StringRef name,
                                             const MatReadOptions& opts = {}, Allocator* alloc = nullptr);

/// Selectively read and decode a single top-level variable by name from a `.mat` file on disk.
[[nodiscard]] Result<MatVar> read_file_variable(StringRef path, StringRef name,
                                                const MatReadOptions& opts = {}, Allocator* alloc = nullptr);

/// Decode a MAT Level-4 or Level-5 (v6/v7) binary buffer into a `MatFile`.
[[nodiscard]] Result<MatFile> decode(ByteRef bytes, const MatReadOptions& opts = {},
                                     Allocator* alloc = nullptr);

/// Encode a list of named variables into a MAT binary buffer (v4, v6, or v7).
[[nodiscard]] Result<Array<u8>> encode(ArrayRef<MatVar> vars, const MatWriteOptions& opts = {},
                                       Allocator* alloc = nullptr);

/// Read and decode a `.mat` file from disk via `keel::fs_read_file`.
[[nodiscard]] Result<MatFile> read_file(StringRef path, const MatReadOptions& opts = {},
                                        Allocator* alloc = nullptr);

/// Encode and write a `.mat` file to disk via `keel::fs_write_file`.
[[nodiscard]] Error write_file(StringRef path, ArrayRef<MatVar> vars,
                               const MatWriteOptions& opts = {});

} // namespace keel::matfile
