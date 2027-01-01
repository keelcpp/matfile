#include "keel/matfile.h"

#include "keel/bits.h"
#include "keel/format.h"
#include "keel/fs.h"
#include "keel/math.h"

namespace {

keel::i32 g_failures = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            keel::eprintln("FAIL [line {}]: {}", __LINE__, #cond);                                 \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

keel::String bytes_to_hex(keel::ArrayRef<keel::u8> data) {
    static constexpr char kHex[16] = {'0', '1', '2', '3', '4', '5', '6', '7',
                                      '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'};
    keel::String out;
    out.reserve(data.size() * 2);
    for (keel::usize i = 0; i < data.size(); ++i) {
        out.push_back(kHex[(data[i] >> 4) & 0xFu]);
        out.push_back(kHex[data[i] & 0xFu]);
    }
    return out;
}

keel::StringRef class_to_str(keel::matfile::MatClass k) noexcept {
    using keel::matfile::MatClass;
    switch (k) {
        case MatClass::Double: return "double";
        case MatClass::Single: return "single";
        case MatClass::Int8: return "int8";
        case MatClass::Uint8: return "uint8";
        case MatClass::Int16: return "int16";
        case MatClass::Uint16: return "uint16";
        case MatClass::Int32: return "int32";
        case MatClass::Uint32: return "uint32";
        case MatClass::Int64: return "int64";
        case MatClass::Uint64: return "uint64";
        case MatClass::Logical: return "logical";
        case MatClass::Char: return "char";
        case MatClass::Cell: return "cell";
        case MatClass::Struct: return "struct";
        case MatClass::Object: return "object";
        case MatClass::Sparse: return "sparse";
    }
    return "unknown";
}

void json_escape_append(keel::String& out, keel::StringRef s) {
    out.push_back('"');
    for (keel::usize i = 0; i < s.size(); ++i) {
        const keel::u8 c = keel::as<keel::u8>(s[i]);
        if (c == '"') out.append("\\\"");
        else if (c == '\\') out.append("\\\\");
        else if (c == '\n') out.append("\\n");
        else if (c == '\r') out.append("\\r");
        else if (c == '\t') out.append("\\t");
        else if (c < 0x20u) {
            char buf[8];
            const keel::StringRef r = keel::format_buf(buf, "\\u%04x", keel::as<keel::u32>(c));
            out.append(r);
        } else {
            out.push_back(s[i]);
        }
    }
    out.push_back('"');
}

void dump_array_json(keel::String& out, const keel::matfile::MatArray& a) {
    using keel::matfile::MatClass;
    out.append("{\"class\":");
    json_escape_append(out, class_to_str(a.kind));
    out.append(",\"complex\":");
    out.append(a.is_complex ? "true" : "false");
    out.append(",\"dims\":[");
    for (keel::usize i = 0; i < a.dims.size(); ++i) {
        if (i > 0) out.push_back(',');
        char buf[32];
        const keel::usize n = keel::format_u64(keel::as<keel::u64>(a.dims[i]), buf, sizeof(buf));
        out.append(keel::StringRef(buf, n));
    }
    out.push_back(']');

    if (a.kind == MatClass::Cell) {
        out.append(",\"cells\":[");
        const keel::usize nc = a.num_cells();
        for (keel::usize i = 0; i < nc; ++i) {
            if (i > 0) out.push_back(',');
            dump_array_json(out, *a.cell(i));
        }
        out.push_back(']');
    } else if (a.kind == MatClass::Struct || a.kind == MatClass::Object) {
        if (a.kind == MatClass::Object) {
            out.append(",\"object_class\":");
            json_escape_append(out, a.object_class_name());
        }
        out.append(",\"fields\":[");
        const auto fnames = a.field_names();
        for (keel::usize fi = 0; fi < fnames.size(); ++fi) {
            if (fi > 0) out.push_back(',');
            json_escape_append(out, fnames[fi].as_ref());
        }
        out.append("],\"values\":[");
        const keel::usize n = a.numel();
        for (keel::usize ei = 0; ei < n; ++ei) {
            if (ei > 0) out.push_back(',');
            out.push_back('[');
            for (keel::usize fi = 0; fi < fnames.size(); ++fi) {
                if (fi > 0) out.push_back(',');
                dump_array_json(out, *a.field(ei, fi));
            }
            out.push_back(']');
        }
        out.push_back(']');
    } else if (a.kind == MatClass::Sparse) {
        out.append(",\"ir\":[");
        if (a.composite) {
            for (keel::usize i = 0; i < a.composite->sparse_ir.size(); ++i) {
                if (i > 0) out.push_back(',');
                char buf[32];
                const keel::usize n = keel::format_u64(a.composite->sparse_ir[i], buf, sizeof(buf));
                out.append(keel::StringRef(buf, n));
            }
        }
        out.append("],\"jc\":[");
        if (a.composite) {
            for (keel::usize i = 0; i < a.composite->sparse_jc.size(); ++i) {
                if (i > 0) out.push_back(',');
                char buf[32];
                const keel::usize n = keel::format_u64(a.composite->sparse_jc[i], buf, sizeof(buf));
                out.append(keel::StringRef(buf, n));
            }
        }
        out.append("],\"data_hex\":");
        json_escape_append(out, bytes_to_hex(keel::ArrayRef<keel::u8>(a.data)).as_ref());
        if (a.is_complex) {
            out.append(",\"imag_hex\":");
            json_escape_append(out, bytes_to_hex(keel::ArrayRef<keel::u8>(a.imag_data)).as_ref());
        }
    } else if (a.kind == MatClass::Char) {
        out.append(",\"utf8\":");
        json_escape_append(out, a.to_utf8().as_ref());
        out.append(",\"data_hex\":");
        json_escape_append(out, bytes_to_hex(keel::ArrayRef<keel::u8>(a.data)).as_ref());
    } else {
        out.append(",\"data_hex\":");
        json_escape_append(out, bytes_to_hex(keel::ArrayRef<keel::u8>(a.data)).as_ref());
        if (a.is_complex) {
            out.append(",\"imag_hex\":");
            json_escape_append(out, bytes_to_hex(keel::ArrayRef<keel::u8>(a.imag_data)).as_ref());
        }
    }
    out.push_back('}');
}

keel::i32 cli_inspect(keel::StringRef path) {
    auto res = keel::matfile::read_file(path);
    if (!res.is_ok()) {
        keel::eprintln("mat_read_file failed");
        return 2;
    }
    const keel::matfile::MatFile& f = res.value();
    keel::String out;
    out.append("{\"version\":");
    char vbuf[16];
    const keel::usize vn = keel::format_u64(keel::as<keel::u64>(keel::to_underlying(f.version)), vbuf, sizeof(vbuf));
    out.append(keel::StringRef(vbuf, vn));
    out.append(",\"big_endian\":");
    out.append(f.big_endian ? "true" : "false");
    out.append(",\"vars\":{");
    for (keel::usize i = 0; i < f.vars.size(); ++i) {
        if (i > 0) out.push_back(',');
        json_escape_append(out, f.vars[i].name.as_ref());
        out.push_back(':');
        dump_array_json(out, f.vars[i].value);
    }
    out.append("}}");
    keel::println("{}", out);
    return 0;
}

keel::i32 cli_generate(keel::StringRef ver_str, keel::StringRef out_path) {
    using namespace keel::matfile;
    MatVersion ver = MatVersion::V7;
    if (ver_str == "v4") ver = MatVersion::V4;
    else if (ver_str == "v6") ver = MatVersion::V6;
    else if (ver_str == "v7") ver = MatVersion::V7;
    else if (ver_str == "v73" || ver_str == "v7.3") ver = MatVersion::V73;
    else return 2;

    keel::Array<MatVar> vars;
    // Double 2x3
    {
        const keel::usize d[2] = {2, 3};
        const keel::f64 v[6] = {1.5, -2.25, 3.0, 4.75, 0.0, 99.125};
        vars.push_back(MatVar(keel::String::from("dbl"),
                              MatArray::from_f64(keel::ArrayRef<keel::usize>(d, 2), keel::ArrayRef<keel::f64>(v, 6))));
    }
    // Single 2x2
    {
        const keel::usize d[2] = {2, 2};
        const keel::f32 v[4] = {-1.25f, 0.5f, 3.5f, 16.0f};
        vars.push_back(MatVar(keel::String::from("sgl"),
                              MatArray::from_f32(keel::ArrayRef<keel::usize>(d, 2), keel::ArrayRef<keel::f32>(v, 4))));
    }
    // Complex double 2x2
    {
        const keel::usize d[2] = {2, 2};
        const keel::c64 v[4] = {{1.0, 2.0}, {-3.5, 0.5}, {0.0, -4.0}, {7.0, 8.0}};
        vars.push_back(MatVar(keel::String::from("cx"),
                              MatArray::from_c64(keel::ArrayRef<keel::usize>(d, 2), keel::ArrayRef<keel::c64>(v, 4))));
    }
    // Int32 & Uint8 & Char
    {
        const keel::usize d[2] = {1, 3};
        MatArray i32a = MatArray::make_dense(MatClass::Int32, keel::ArrayRef<keel::usize>(d, 2));
        const keel::i32 iv[3] = {-100000, 0, 100000};
        keel::mem_copy(i32a.data.data(), iv, sizeof(iv));
        vars.push_back(MatVar(keel::String::from("i32v"), keel::move(i32a)));

        MatArray u8a = MatArray::make_dense(MatClass::Uint8, keel::ArrayRef<keel::usize>(d, 2));
        u8a.data[0] = 0; u8a.data[1] = 127; u8a.data[2] = 255;
        vars.push_back(MatVar(keel::String::from("u8v"), keel::move(u8a)));

        vars.push_back(MatVar(keel::String::from("txt"), MatArray::from_string("Hello MAT!")));
    }

    if (ver != MatVersion::V4) {
        // 3D array
        {
            const keel::usize d[3] = {2, 2, 2};
            const keel::f64 v[8] = {1, 2, 3, 4, 5, 6, 7, 8};
            vars.push_back(MatVar(keel::String::from("nd3"),
                                  MatArray::from_f64(keel::ArrayRef<keel::usize>(d, 3), keel::ArrayRef<keel::f64>(v, 8))));
        }
        // Int64 (> 2^53 precision check) & Uint64 & Logical
        {
            const keel::usize d[2] = {1, 2};
            MatArray i64a = MatArray::make_dense(MatClass::Int64, keel::ArrayRef<keel::usize>(d, 2));
            const keel::i64 iv[2] = {-9007199254740995LL, 9007199254740997LL};
            keel::mem_copy(i64a.data.data(), iv, sizeof(iv));
            vars.push_back(MatVar(keel::String::from("i64v"), keel::move(i64a)));

            MatArray u64a = MatArray::make_dense(MatClass::Uint64, keel::ArrayRef<keel::usize>(d, 2));
            const keel::u64 uv[2] = {18014398509481987ULL, 42ULL};
            keel::mem_copy(u64a.data.data(), uv, sizeof(uv));
            vars.push_back(MatVar(keel::String::from("u64v"), keel::move(u64a)));

            const keel::u8 lv[2] = {1, 0};
            vars.push_back(MatVar(keel::String::from("flag"),
                                  MatArray::from_logical(keel::ArrayRef<keel::usize>(d, 2), keel::ArrayRef<keel::u8>(lv, 2))));
        }
        // Unicode UTF-8 text (Cyrillic "Привет")
        {
            const char utf8_cyr[] = "\xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82";
            vars.push_back(MatVar(keel::String::from("utxt"), MatArray::from_utf8(keel::StringRef(utf8_cyr, sizeof(utf8_cyr) - 1))));
        }
        // Cell & Struct
        {
            const keel::usize cd[2] = {1, 2};
            const keel::usize sd[2] = {1, 1};
            MatArray cell = MatArray::make_cell(keel::ArrayRef<keel::usize>(cd, 2));
            const keel::f64 sv = 3.25;
            *cell.cell_mut(0) = MatArray::from_f64(keel::ArrayRef<keel::usize>(sd, 2), keel::ArrayRef<keel::f64>(&sv, 1));
            *cell.cell_mut(1) = MatArray::from_string("inside");
            vars.push_back(MatVar(keel::String::from("c"), keel::move(cell)));

            const keel::StringRef fnames[2] = {"a", "b"};
            MatArray st = MatArray::make_struct(keel::ArrayRef<keel::usize>(cd, 2), keel::ArrayRef<keel::StringRef>(fnames, 2));
            const keel::f64 v0 = 10.0, v1 = 20.0;
            *st.field_mut(0, 0) = MatArray::from_f64(keel::ArrayRef<keel::usize>(sd, 2), keel::ArrayRef<keel::f64>(&v0, 1));
            *st.field_mut(0, 1) = MatArray::from_string("r0");
            *st.field_mut(1, 0) = MatArray::from_f64(keel::ArrayRef<keel::usize>(sd, 2), keel::ArrayRef<keel::f64>(&v1, 1));
            *st.field_mut(1, 1) = MatArray::from_string("r1");
            vars.push_back(MatVar(keel::String::from("st"), keel::move(st)));
        }
        // Real & Complex Sparse 3x3
        {
            MatArray sp;
            sp.kind = MatClass::Sparse;
            sp.dims.push_back(3); sp.dims.push_back(3);
            sp.composite = keel::make_unique_in<MatComposite>(nullptr, nullptr);
            sp.composite->sparse_nzmax = 2;
            sp.composite->sparse_ir.push_back(0);
            sp.composite->sparse_ir.push_back(2);
            sp.composite->sparse_jc.push_back(0);
            sp.composite->sparse_jc.push_back(1);
            sp.composite->sparse_jc.push_back(1);
            sp.composite->sparse_jc.push_back(2);
            sp.data.resize(2 * sizeof(keel::f64));
            const keel::f64 nz[2] = {10.5, -20.25};
            keel::mem_copy(sp.data.data(), nz, sizeof(nz));
            vars.push_back(MatVar(keel::String::from("sp"), keel::move(sp)));
        }
    }

    MatWriteOptions wopts;
    wopts.version = ver;
    const keel::Error err = write_file(out_path, keel::ArrayRef<MatVar>(vars.data(), vars.size()), wopts);
    return err.is_ok() ? 0 : 2;
}

keel::i32 cli_fuzz_dir(keel::StringRef dir_path) {
    keel::usize count = 0;
    keel::matfile::MatReadOptions ropts;
    ropts.max_decompress_bytes = 2ULL * 1024ULL * 1024ULL;
    ropts.max_nesting_depth = 16;

    const keel::Error err = keel::fs_read_dir(dir_path, [&](const keel::DirEntry& e) -> bool {
        if (!e.is_file) return true;
        auto raw = keel::fs_read_file(e.full_path);
        if (raw.is_ok()) {
            const auto ref = keel::ArrayRef<keel::u8>(raw.value().data(), raw.value().size());
            keel::discard(keel::matfile::detect_version(ref));
            keel::discard(keel::matfile::decode(ref, ropts));
            ++count;
        }
        return true;
    });
    if (err.is_err()) return 2;
    keel::println("fuzzed {} files cleanly", count);
    return 0;
}

void test_matfile5_roundtrip(keel::matfile::MatVersion ver) {
    keel::Array<keel::matfile::MatVar> vars;

    // 1. 2x3 double
    {
        const keel::usize d[2] = {2, 3};
        const keel::f64 vals[6] = {1.5, -2.25, 3.0, 4.75, 0.0, 99.125};
        vars.push_back(keel::matfile::MatVar(keel::String::from("dbl"),
                                    keel::matfile::MatArray::from_f64(keel::ArrayRef<keel::usize>(d, 2),
                                                             keel::ArrayRef<keel::f64>(vals, 6))));
    }

    // 2. 2x2x2 3D single
    {
        const keel::usize d[3] = {2, 2, 2};
        const keel::f32 vals[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
        vars.push_back(keel::matfile::MatVar(keel::String::from("nd3"),
                                    keel::matfile::MatArray::from_f32(keel::ArrayRef<keel::usize>(d, 3),
                                                             keel::ArrayRef<keel::f32>(vals, 8))));
    }

    // 3. Complex 2x2
    {
        const keel::usize d[2] = {2, 2};
        const keel::c64 vals[4] = {{1.0, 2.0}, {-3.5, 0.5}, {0.0, -4.0}, {7.0, 8.0}};
        vars.push_back(keel::matfile::MatVar(keel::String::from("cx"),
                                    keel::matfile::MatArray::from_c64(keel::ArrayRef<keel::usize>(d, 2),
                                                             keel::ArrayRef<keel::c64>(vals, 4))));
    }

    // 4. Int64 & Logical & Char (ASCII + UTF-8 Cyrillic/Emoji)
    {
        const keel::usize d[2] = {1, 3};
        keel::matfile::MatArray i64_arr = keel::matfile::MatArray::make_dense(keel::matfile::MatClass::Int64, keel::ArrayRef<keel::usize>(d, 2));
        const keel::i64 raw[3] = {-9000000000000LL, 42LL, 9000000000000LL};
        keel::mem_copy(i64_arr.data.data(), raw, sizeof(raw));
        vars.push_back(keel::matfile::MatVar(keel::String::from("i64v"), keel::move(i64_arr)));

        const keel::u8 log_vals[3] = {1, 0, 1};
        vars.push_back(keel::matfile::MatVar(keel::String::from("flag"),
                                    keel::matfile::MatArray::from_logical(keel::ArrayRef<keel::usize>(d, 2),
                                                                 keel::ArrayRef<keel::u8>(log_vals, 3))));

        vars.push_back(keel::matfile::MatVar(keel::String::from("txt"), keel::matfile::MatArray::from_string("Hello, keel::matfile!")));

        const char utf8_mix[] = "\xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82 \xF0\x9F\x9A\x80";
        vars.push_back(keel::matfile::MatVar(keel::String::from("utxt"),
                                    keel::matfile::MatArray::from_utf8(keel::StringRef(utf8_mix, sizeof(utf8_mix) - 1))));
    }

    // 5. Nested Cell + Struct + Object
    {
        const keel::usize cd[2] = {1, 2};
        keel::matfile::MatArray cell = keel::matfile::MatArray::make_cell(keel::ArrayRef<keel::usize>(cd, 2));
        const keel::usize sd[2] = {1, 1};
        const keel::f64 sv = 123.5;
        *cell.cell_mut(0) =
            keel::matfile::MatArray::from_f64(keel::ArrayRef<keel::usize>(sd, 2), keel::ArrayRef<keel::f64>(&sv, 1));
        *cell.cell_mut(1) = keel::matfile::MatArray::from_string("nested");
        vars.push_back(keel::matfile::MatVar(keel::String::from("c"), keel::move(cell)));

        const keel::StringRef fnames[2] = {"alpha", "beta"};
        keel::matfile::MatArray st =
            keel::matfile::MatArray::make_struct(keel::ArrayRef<keel::usize>(cd, 2), keel::ArrayRef<keel::StringRef>(fnames, 2));
        const keel::f64 v0 = 10.0, v1 = 20.0;
        *st.field_mut(0, 0) =
            keel::matfile::MatArray::from_f64(keel::ArrayRef<keel::usize>(sd, 2), keel::ArrayRef<keel::f64>(&v0, 1));
        *st.field_mut(0, 1) = keel::matfile::MatArray::from_string("row0");
        *st.field_mut(1, 0) =
            keel::matfile::MatArray::from_f64(keel::ArrayRef<keel::usize>(sd, 2), keel::ArrayRef<keel::f64>(&v1, 1));
        *st.field_mut(1, 1) = keel::matfile::MatArray::from_string("row1");
        vars.push_back(keel::matfile::MatVar(keel::String::from("st"), keel::move(st)));

        const keel::StringRef pnames[1] = {"gain"};
        keel::matfile::MatArray obj = keel::matfile::MatArray::make_object("MyFilter", keel::ArrayRef<keel::usize>(sd, 2),
                                                         keel::ArrayRef<keel::StringRef>(pnames, 1));
        const keel::f64 g = 2.5;
        *obj.field_mut(0, 0) =
            keel::matfile::MatArray::from_f64(keel::ArrayRef<keel::usize>(sd, 2), keel::ArrayRef<keel::f64>(&g, 1));
        vars.push_back(keel::matfile::MatVar(keel::String::from("obj"), keel::move(obj)));
    }

    // 6. Sparse 3x3 CSC matrix (diagonal [10, 20] at (0,0) and (2,2))
    {
        keel::matfile::MatArray sp;
        sp.kind = keel::matfile::MatClass::Sparse;
        sp.dims.push_back(3);
        sp.dims.push_back(3);
        sp.composite = keel::make_unique_in<keel::matfile::MatComposite>(nullptr, nullptr);
        sp.composite->sparse_nzmax = 2;
        sp.composite->sparse_ir.push_back(0);
        sp.composite->sparse_ir.push_back(2);
        sp.composite->sparse_jc.push_back(0);
        sp.composite->sparse_jc.push_back(1);
        sp.composite->sparse_jc.push_back(1);
        sp.composite->sparse_jc.push_back(2);
        sp.data.resize(2 * sizeof(keel::f64));
        const keel::f64 nz[2] = {10.0, 20.0};
        keel::mem_copy(sp.data.data(), nz, sizeof(nz));
        vars.push_back(keel::matfile::MatVar(keel::String::from("sp"), keel::move(sp)));
    }

    keel::matfile::MatWriteOptions wopts;
    wopts.version = ver;
    auto enc = keel::matfile::encode(keel::ArrayRef<keel::matfile::MatVar>(vars.data(), vars.size()), wopts);
    CHECK(enc.is_ok());
    if (!enc.is_ok()) return;

    auto det = keel::matfile::detect_version(keel::ArrayRef<keel::u8>(enc.value().data(), enc.value().size()));
    CHECK(det.has_value() && det.value() == ver);

    auto dec = keel::matfile::decode(keel::ArrayRef<keel::u8>(enc.value().data(), enc.value().size()));
    CHECK(dec.is_ok());
    if (!dec.is_ok()) return;

    const keel::matfile::MatFile& file = dec.value();
    CHECK(file.version == ver);
    CHECK(!file.big_endian);
    CHECK(file.vars.size() == vars.size());

    auto dbl = file.find("dbl");
    CHECK(dbl.has_value() && dbl->kind == keel::matfile::MatClass::Double && dbl->rows() == 2 && dbl->cols() == 3);
    CHECK(dbl->as_f64()[0] == 1.5 && dbl->as_f64()[5] == 99.125);
    const keel::MatRef<keel::f64> dbl_mat = dbl->as_mat_f64();
    CHECK(dbl_mat.rows() == 2 && dbl_mat.cols() == 3 && dbl_mat(0, 0) == 1.5 && dbl_mat(1, 2) == 99.125);

    auto nd3 = file.find("nd3");
    CHECK(nd3.has_value() && nd3->rank() == 3 && nd3->dims[2] == 2 && nd3->as_f32()[7] == 8.0f);
    CHECK(nd3->as_mat_f32().empty());

    auto cx = file.find("cx");
    CHECK(cx.has_value() && cx->is_complex && cx->as_f64()[1] == -3.5 && cx->imag_f64()[1] == 0.5);
    if (cx.has_value()) {
        auto cx_vec = cx->to_c64();
        CHECK(cx_vec.is_ok() && cx_vec.value().size() == 4u);
        CHECK(cx_vec.value()[0].real() == 1.0 && cx_vec.value()[0].imag() == 2.0);
        CHECK(cx_vec.value()[1].real() == -3.5 && cx_vec.value()[1].imag() == 0.5);
    }

    // Verify from_c32 / to_c32 round-trip
    {
        const keel::usize d32[2] = {1u, 2u};
        const keel::c32 c32_vals[2] = {{1.25f, -2.5f}, {3.75f, 0.5f}};
        keel::Array<keel::matfile::MatVar> c32_vars;
        c32_vars.push_back(keel::matfile::MatVar(
            keel::String::from("cx32"),
            keel::matfile::MatArray::from_c32(d32, c32_vals)));
        auto enc32 = keel::matfile::encode(c32_vars, wopts);
        CHECK(enc32.is_ok());
        auto dec32 = keel::matfile::decode(*enc32);
        CHECK(dec32.is_ok());
        auto cx32 = dec32.value().find("cx32");
        CHECK(cx32.has_value() && cx32->is_complex && cx32->kind == keel::matfile::MatClass::Single);
        if (cx32.has_value()) {
            auto out32 = cx32->to_c32();
            CHECK(out32.is_ok() && out32.value().size() == 2u);
            CHECK(out32.value()[0].real() == 1.25f && out32.value()[0].imag() == -2.5f);
            CHECK(out32.value()[1].real() == 3.75f && out32.value()[1].imag() == 0.5f);
        }
    }

    auto i64v = file.find("i64v");
    CHECK(i64v.has_value() && i64v->kind == keel::matfile::MatClass::Int64 && i64v->as_i64()[0] == -9000000000000LL);

    auto flag = file.find("flag");
    CHECK(flag.has_value() && flag->kind == keel::matfile::MatClass::Logical && flag->as_logical()[0] == 1 &&
          flag->as_logical()[1] == 0);

    auto txt = file.find("txt");
    CHECK(txt.has_value() && txt->kind == keel::matfile::MatClass::Char && txt->to_ascii().as_ref() == "Hello, keel::matfile!");

    auto utxt = file.find("utxt");
    const char expected_utf8[] = "\xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82 \xF0\x9F\x9A\x80";
    CHECK(utxt.has_value() && utxt->to_utf8().as_ref() == keel::StringRef(expected_utf8, sizeof(expected_utf8) - 1));

    auto c = file.find("c");
    CHECK(c.has_value() && c->num_cells() == 2 && c->cell(0)->as_f64()[0] == 123.5 &&
          c->cell(1)->to_ascii().as_ref() == "nested");

    auto st = file.find("st");
    CHECK(st.has_value() && st->num_fields() == 2 && st->field("alpha", 0)->as_f64()[0] == 10.0 &&
          st->field("beta", 1)->to_ascii().as_ref() == "row1");

    auto obj = file.find("obj");
    CHECK(obj.has_value() && obj->kind == keel::matfile::MatClass::Object && obj->object_class_name() == "MyFilter" &&
          obj->field("gain", 0)->as_f64()[0] == 2.5);

    auto sp = file.find("sp");
    CHECK(sp.has_value() && sp->kind == keel::matfile::MatClass::Sparse && sp->composite && sp->composite->sparse_ir.size() == 2 &&
          sp->composite->sparse_ir[1] == 2 && sp->as_f64()[1] == 20.0);
}

void test_matfile4_roundtrip() {
    keel::Array<keel::matfile::MatVar> vars;
    const keel::usize d[2] = {2, 2};
    const keel::f64 rv[4] = {1.0, 2.0, 3.0, 4.0};
    const keel::c64 cv[4] = {{1.0, -1.0}, {2.0, -2.0}, {3.0, -3.0}, {4.0, -4.0}};
    vars.push_back(keel::matfile::MatVar(keel::String::from("A"),
                                keel::matfile::MatArray::from_f64(keel::ArrayRef<keel::usize>(d, 2),
                                                         keel::ArrayRef<keel::f64>(rv, 4))));
    vars.push_back(keel::matfile::MatVar(keel::String::from("Z"),
                                keel::matfile::MatArray::from_c64(keel::ArrayRef<keel::usize>(d, 2),
                                                         keel::ArrayRef<keel::c64>(cv, 4))));
    vars.push_back(keel::matfile::MatVar(keel::String::from("S"), keel::matfile::MatArray::from_string("mat4!")));

    // Int64 widened to f64 cleanly in MAT4.
    {
        const keel::usize d1[2] = {1, 2};
        keel::matfile::MatArray i64a = keel::matfile::MatArray::make_dense(keel::matfile::MatClass::Int64, keel::ArrayRef<keel::usize>(d1, 2));
        const keel::i64 iv[2] = {-123456LL, 789012LL};
        keel::mem_copy(i64a.data.data(), iv, sizeof(iv));
        vars.push_back(keel::matfile::MatVar(keel::String::from("W"), keel::move(i64a)));
    }

    keel::matfile::MatWriteOptions wopts;
    wopts.version = keel::matfile::MatVersion::V4;
    auto enc = keel::matfile::encode(keel::ArrayRef<keel::matfile::MatVar>(vars.data(), vars.size()), wopts);
    CHECK(enc.is_ok());
    if (!enc.is_ok()) return;

    auto dec = keel::matfile::decode(keel::ArrayRef<keel::u8>(enc.value().data(), enc.value().size()));
    CHECK(dec.is_ok());
    if (!dec.is_ok()) return;

    CHECK(dec.value().version == keel::matfile::MatVersion::V4);
    CHECK(dec.value().find("A")->as_f64()[3] == 4.0);
    CHECK(dec.value().find("Z")->imag_f64()[2] == -3.0);
    CHECK(dec.value().find("S")->to_ascii().as_ref() == "mat4!");
    CHECK(dec.value().find("W")->as_f64()[0] == -123456.0 && dec.value().find("W")->as_f64()[1] == 789012.0);
}

void test_big_endian_and_file_io() {
    // Minimal big-endian ('MI') MAT5 file containing a 1x2 double matrix [3.5, -7.25] named "be".
    keel::Array<keel::u8> bytes(128, keel::as<keel::u8>(' '));
    bytes[124] = 0x01;
    bytes[125] = 0x00;
    bytes[126] = keel::as<keel::u8>('M');
    bytes[127] = keel::as<keel::u8>('I');

    auto push_u32_be = [](keel::Array<keel::u8>& out, keel::u32 v) {
        out.push_back(keel::as<keel::u8>((v >> 24) & 0xFFu));
        out.push_back(keel::as<keel::u8>((v >> 16) & 0xFFu));
        out.push_back(keel::as<keel::u8>((v >> 8) & 0xFFu));
        out.push_back(keel::as<keel::u8>(v & 0xFFu));
    };
    auto push_f64_be = [](keel::Array<keel::u8>& out, keel::f64 v) {
        keel::u8 raw[8];
        keel::mem_copy(raw, &v, 8);
        for (keel::usize k = 0; k < 8; ++k) out.push_back(raw[7 - k]);
    };

    keel::Array<keel::u8> inner;
    push_u32_be(inner, 6); push_u32_be(inner, 8); push_u32_be(inner, 6); push_u32_be(inner, 0);
    push_u32_be(inner, 5); push_u32_be(inner, 8); push_u32_be(inner, 1); push_u32_be(inner, 2);
    push_u32_be(inner, (2u << 16) | 1u);
    inner.push_back(keel::as<keel::u8>('b'));
    inner.push_back(keel::as<keel::u8>('e'));
    inner.push_back(0); inner.push_back(0);
    push_u32_be(inner, 9); push_u32_be(inner, 16);
    push_f64_be(inner, 3.5);
    push_f64_be(inner, -7.25);

    push_u32_be(bytes, 14);
    push_u32_be(bytes, keel::as<keel::u32>(inner.size()));
    bytes.append(keel::ArrayRef<keel::u8>(inner.data(), inner.size()));

    auto dec = keel::matfile::decode(keel::ArrayRef<keel::u8>(bytes.data(), bytes.size()));
    CHECK(dec.is_ok());
    if (dec.is_ok()) {
        CHECK(dec.value().big_endian);
        auto be = dec.value().find("be");
        CHECK(be.has_value() && be->as_f64().size() == 2 && be->as_f64()[0] == 3.5 && be->as_f64()[1] == -7.25);
    }

    // Big-endian MAT4 file (m_type=1000 -> IEEE BE double)
    {
        keel::Array<keel::u8> be4;
        push_u32_be(be4, 1000u); // BE double
        push_u32_be(be4, 1u);
        push_u32_be(be4, 2u);
        push_u32_be(be4, 0u);
        push_u32_be(be4, 3u); // "x4\0"
        be4.push_back(keel::as<keel::u8>('x'));
        be4.push_back(keel::as<keel::u8>('4'));
        be4.push_back(0u);
        push_f64_be(be4, 11.25);
        push_f64_be(be4, -4.5);
        auto det4 = keel::matfile::detect_version(keel::ArrayRef<keel::u8>(be4));
        CHECK(det4.has_value() && *det4 == keel::matfile::MatVersion::V4);
        auto d4 = keel::matfile::decode(keel::ArrayRef<keel::u8>(be4));
        CHECK(d4.is_ok() && d4.value().big_endian);
        if (d4.is_ok()) {
            auto v = d4.value().find("x4");
            CHECK(v.has_value() && v->as_f64()[0] == 11.25 && v->as_f64()[1] == -4.5);
        }
    }

    // Disk write/read round-trip
    auto tmp_res = keel::fs_temp_dir();
    CHECK(tmp_res.is_ok());
    if (tmp_res.is_ok()) {
        const keel::String path = keel::path_join(tmp_res.value(), "keel_matfile_unit_test.mat");
        keel::Array<keel::matfile::MatVar> vars;
        const keel::usize d[2] = {1, 2};
        const keel::f64 vals[2] = {42.0, -0.5};
        vars.push_back(keel::matfile::MatVar(keel::String::from("diskv"),
                                    keel::matfile::MatArray::from_f64(keel::ArrayRef<keel::usize>(d, 2),
                                                             keel::ArrayRef<keel::f64>(vals, 2))));
        const keel::Error werr = keel::matfile::write_file(path, keel::ArrayRef<keel::matfile::MatVar>(vars.data(), vars.size()));
        CHECK(werr.is_ok());
        auto rd = keel::matfile::read_file(path);
        CHECK(rd.is_ok());
        if (rd.is_ok()) {
            auto dv = rd.value().find("diskv");
            CHECK(dv.has_value() && dv->as_f64()[0] == 42.0 && dv->as_f64()[1] == -0.5);
        }
        keel::discard(keel::fs_remove(path));
    }
}

void test_malformed_and_safety_guards() {
    // 1. MAT5 32-bit padding wraparound (0xFFFFFFFC byte count)
    {
        keel::Array<keel::u8> bytes(128, keel::as<keel::u8>(' '));
        bytes[126] = keel::as<keel::u8>('I');
        bytes[127] = keel::as<keel::u8>('M');
        const keel::u8 tag[8] = {0x0E, 0x00, 0x00, 0x00, 0xFC, 0xFF, 0xFF, 0xFF};
        bytes.append(keel::ArrayRef<keel::u8>(tag, 8));
        auto res = keel::matfile::decode(keel::ArrayRef<keel::u8>(bytes.data(), bytes.size()));
        CHECK(!res.is_ok());
    }

    // 2. Top-level SDEF miMATRIX (regression test for payload - 8 underflow!)
    {
        keel::Array<keel::u8> bytes(128, keel::as<keel::u8>(' '));
        bytes[126] = keel::as<keel::u8>('I');
        bytes[127] = keel::as<keel::u8>('M');
        // SDEF: type=14 (miMATRIX), byte_count=4 in upper 16 bits -> 0x0004000E
        const keel::u8 sdef[8] = {0x0E, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00};
        bytes.append(keel::ArrayRef<keel::u8>(sdef, 8));
        auto res = keel::matfile::decode(keel::ArrayRef<keel::u8>(bytes.data(), bytes.size()));
        CHECK(!res.is_ok());
    }

    // 3. Random non-MAT bytes must NOT be detected as MAT4.
    {
        const keel::u8 png_sig[24] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A,
                                      0, 0, 0, 13, 'I', 'H', 'D', 'R', 0, 0, 0, 1, 0, 0, 0, 1};
        CHECK(!keel::matfile::detect_version(keel::ArrayRef<keel::u8>(png_sig, 24)).has_value());
    }

    // 4. MAT4 missing NUL terminator in variable name
    {
        keel::Array<keel::u8> bytes(24, 0);
        bytes[4] = 1;
        bytes[8] = 1;
        bytes[16] = 4;
        bytes[20] = 'a';
        bytes[21] = 'b';
        bytes[22] = 'c';
        bytes[23] = 'd';
        auto res = keel::matfile::decode(keel::ArrayRef<keel::u8>(bytes.data(), bytes.size()));
        CHECK(!res.is_ok());
    }

    // 5. Decompression cap guard on v7 compressed file
    {
        keel::Array<keel::matfile::MatVar> vars;
        const keel::usize d[2] = {1, 2000};
        keel::matfile::MatArray zeros = keel::matfile::MatArray::make_dense(keel::matfile::MatClass::Double, keel::ArrayRef<keel::usize>(d, 2));
        vars.push_back(keel::matfile::MatVar(keel::String::from("big"), keel::move(zeros)));
        auto enc = keel::matfile::encode(keel::ArrayRef<keel::matfile::MatVar>(vars.data(), vars.size()));
        CHECK(enc.is_ok());
        if (enc.is_ok()) {
            keel::matfile::MatReadOptions ropts;
            ropts.max_decompress_bytes = 512;
            auto dec = keel::matfile::decode(keel::ArrayRef<keel::u8>(enc.value().data(), enc.value().size()), ropts);
            CHECK(!dec.is_ok());
        }
    }
}

void test_matfile73_edge_cases_and_file_io() {
    using namespace keel::matfile;
    keel::Array<MatVar> vars;

    // 1. Empty shapes: 0x0, 0x5, 3x0x4, empty cell, empty struct with fields, 1x1 struct with 0 fields
    {
        const keel::usize d00[2] = {0u, 0u};
        vars.push_back(MatVar(keel::String::from("e00"), MatArray::make_dense(MatClass::Double, d00)));

        const keel::usize d05[2] = {0u, 5u};
        vars.push_back(MatVar(keel::String::from("e05"), MatArray::make_dense(MatClass::Int16, d05)));

        const keel::usize d304[3] = {3u, 0u, 4u};
        vars.push_back(MatVar(keel::String::from("e304"), MatArray::make_dense(MatClass::Single, d304)));

        vars.push_back(MatVar(keel::String::from("ecell"), MatArray::make_cell(d05)));

        const keel::StringRef fns[2] = {"f1", "f2"};
        vars.push_back(MatVar(keel::String::from("est"), MatArray::make_struct(d00, fns)));

        const keel::usize d11[2] = {1u, 1u};
        vars.push_back(MatVar(keel::String::from("st_nofld"), MatArray::make_struct(d11, {})));
    }

    // 2. Scalar 1x1 struct whose first field is a cell array (disambiguates scalar struct from multi-struct!)
    {
        const keel::usize d11[2] = {1u, 1u};
        const keel::StringRef fns[2] = {"items", "tag"};
        MatArray s1 = MatArray::make_struct(d11, fns);
        const keel::usize dc[2] = {1u, 2u};
        MatArray inner_c = MatArray::make_cell(dc);
        const keel::f64 v9 = 9.5;
        *inner_c.cell_mut(0u) = MatArray::from_f64(d11, keel::ArrayRef<const keel::f64>(&v9, 1u));
        *inner_c.cell_mut(1u) = MatArray::from_string("ok");
        *s1.field_mut(0u, 0u) = keel::move(inner_c);
        *s1.field_mut(0u, 1u) = MatArray::from_string("scalar_struct");
        vars.push_back(MatVar(keel::String::from("s_with_cell"), keel::move(s1)));
    }

    // 3. Empty sparse (3x5, nnz=0), logical sparse (2x2), and complex sparse (2x2)
    {
        MatArray sp0;
        sp0.kind = MatClass::Sparse;
        sp0.dims.push_back(3u);
        sp0.dims.push_back(5u);
        sp0.composite = keel::make_unique_in<MatComposite>(nullptr, nullptr);
        for (keel::usize j = 0u; j <= 5u; ++j) sp0.composite->sparse_jc.push_back(0u);
        vars.push_back(MatVar(keel::String::from("sp0"), keel::move(sp0)));

        MatArray spL;
        spL.kind = MatClass::Sparse;
        spL.dims.push_back(2u);
        spL.dims.push_back(2u);
        spL.composite = keel::make_unique_in<MatComposite>(nullptr, nullptr);
        spL.composite->sparse_nzmax = 1u;
        spL.composite->sparse_ir.push_back(1u);
        spL.composite->sparse_jc.push_back(0u);
        spL.composite->sparse_jc.push_back(1u);
        spL.composite->sparse_jc.push_back(1u);
        spL.data.push_back(1u);
        vars.push_back(MatVar(keel::String::from("spL"), keel::move(spL)));

        MatArray spC;
        spC.kind = MatClass::Sparse;
        spC.is_complex = true;
        spC.dims.push_back(2u);
        spC.dims.push_back(2u);
        spC.composite = keel::make_unique_in<MatComposite>(nullptr, nullptr);
        spC.composite->sparse_nzmax = 1u;
        spC.composite->sparse_ir.push_back(0u);
        spC.composite->sparse_jc.push_back(0u);
        spC.composite->sparse_jc.push_back(0u);
        spC.composite->sparse_jc.push_back(1u);
        const keel::f64 re = 3.25;
        const keel::f64 im = -4.75;
        spC.data.resize(8u);
        spC.imag_data.resize(8u);
        keel::mem_copy(spC.data.data(), &re, 8u);
        keel::mem_copy(spC.imag_data.data(), &im, 8u);
        vars.push_back(MatVar(keel::String::from("spC"), keel::move(spC)));
    }

    // 4. Large compressible matrix (200x50 double = 80,000 bytes raw) -> verifies Shuffle+Deflate chunking + decompression cap
    {
        const keel::usize dbig[2] = {200u, 50u};
        MatArray big = MatArray::make_dense(MatClass::Double, dbig);
        for (keel::usize i = 0u; i < 10000u; ++i) big.as_f64_mut()[i] = keel::as<keel::f64>(i % 7u) * 0.25;
        vars.push_back(MatVar(keel::String::from("big73"), keel::move(big)));
    }

    MatWriteOptions wopts;
    wopts.version = MatVersion::V73;
    auto enc = encode(vars.as_ref(), wopts);
    CHECK(enc.is_ok());
    if (!enc.is_ok()) return;
    CHECK(enc->size() < 60000u); // 10000 * 8 = 80000 bytes raw -> compressed file must be much smaller!

    // Decompression cap guard on V73
    {
        MatReadOptions small_cap;
        small_cap.max_decompress_bytes = 256u;
        CHECK(!decode(enc->as_ref(), small_cap).is_ok());
    }

    // Disk streaming write_file + read_file
    auto tmp_res = keel::fs_temp_dir();
    CHECK(tmp_res.is_ok());
    if (!tmp_res.is_ok()) return;
    const keel::String path = keel::path_join(tmp_res.value(), "keel_matfile_v73_unit.mat");
    CHECK(write_file(path, vars.as_ref(), wopts).is_ok());

    auto rd = read_file(path);
    CHECK(rd.is_ok());
    if (rd.is_ok()) {
        const MatFile& f = rd.value();
        CHECK(f.version == MatVersion::V73);
        CHECK(f.find("e00")->rows() == 0u && f.find("e00")->cols() == 0u);
        CHECK(f.find("e05")->rows() == 0u && f.find("e05")->cols() == 5u && f.find("e05")->kind == MatClass::Int16);
        CHECK(f.find("e304")->rank() == 3u && f.find("e304")->dims[0] == 3u && f.find("e304")->dims[1] == 0u && f.find("e304")->dims[2] == 4u);
        CHECK(f.find("ecell")->kind == MatClass::Cell && f.find("ecell")->cols() == 5u && f.find("ecell")->is_empty());
        CHECK(f.find("est")->kind == MatClass::Struct && f.find("est")->num_fields() == 2u && f.find("est")->is_empty());
        CHECK(f.find("st_nofld")->kind == MatClass::Struct && f.find("st_nofld")->numel() == 1u && f.find("st_nofld")->num_fields() == 0u);
        CHECK(f.find("s_with_cell")->numel() == 1u && f.find("s_with_cell")->field("items")->cell(0u)->as_f64()[0] == 9.5);
        CHECK(f.find("sp0")->kind == MatClass::Sparse && f.find("sp0")->rows() == 3u && f.find("sp0")->cols() == 5u && f.find("sp0")->composite->sparse_ir.empty());
        CHECK(f.find("spL")->kind == MatClass::Sparse && f.find("spL")->data.size() == 1u && f.find("spL")->data[0] == 1u);
        CHECK(f.find("spC")->kind == MatClass::Sparse && f.find("spC")->is_complex && f.find("spC")->as_f64()[0] == 3.25 && f.find("spC")->imag_f64()[0] == -4.75);
        CHECK(f.find("big73")->numel() == 10000u && f.find("big73")->as_f64()[9999] == keel::as<keel::f64>(9999u % 7u) * 0.25);
    }
    keel::discard(keel::fs_remove(path));
}

class CountingByteReader final : public keel::ByteReader {
public:
    explicit CountingByteReader(keel::ByteRef bytes) noexcept : m_bytes(bytes) {}

    [[nodiscard]] keel::u64 size() const noexcept override { return keel::as<keel::u64>(m_bytes.size()); }

    [[nodiscard]] keel::Result<keel::usize> read_at(keel::u64 offset, keel::MutByteRef buf) const noexcept override {
        if (buf.empty() || offset >= keel::as<keel::u64>(m_bytes.size())) return keel::usize{0};
        const keel::usize off = keel::as<keel::usize>(offset);
        const keel::usize avail = m_bytes.size() - off;
        const keel::usize n = (buf.size() < avail) ? buf.size() : avail;
        keel::mem_copy(buf.data(), m_bytes.data() + off, n);
        bytes_read += n;
        ++read_calls;
        return n;
    }

    mutable keel::usize bytes_read = 0u;
    mutable keel::usize read_calls = 0u;

private:
    keel::ByteRef m_bytes;
};

void test_toc_and_selective_variable_reader() {
    using namespace keel::matfile;

    // 1. MAT v4 TOC + selective read
    {
        keel::Array<MatVar> v4vars;
        const keel::f64 a_vals[4] = {1.0, 2.0, 3.0, 4.0};
        const keel::usize d22[2] = {2u, 2u};
        v4vars.push_back(MatVar(keel::String::from("A"), MatArray::from_f64(d22, a_vals)));
        const keel::c64 z_vals[2] = {keel::c64(5.0, -1.0), keel::c64(6.0, 2.5)};
        const keel::usize d12[2] = {1u, 2u};
        v4vars.push_back(MatVar(keel::String::from("Z"), MatArray::from_c64(d12, z_vals)));
        v4vars.push_back(MatVar(keel::String::from("msg"), MatArray::from_string("hello_v4")));

        MatWriteOptions w4;
        w4.version = MatVersion::V4;
        auto enc4 = encode(v4vars.as_ref(), w4);
        CHECK(enc4.is_ok());
        if (enc4.is_ok()) {
            auto toc4 = decode_toc(enc4->as_ref());
            CHECK(toc4.is_ok());
            if (toc4.is_ok()) {
                CHECK(toc4->version == MatVersion::V4);
                CHECK(toc4->vars.size() == 3u);
                CHECK(toc4->find("A")->kind == MatClass::Double && toc4->find("A")->rows() == 2u && toc4->find("A")->cols() == 2u);
                CHECK(toc4->find("Z")->is_complex && toc4->find("Z")->approx_uncompressed_bytes == 32u);
                CHECK(toc4->find("msg")->kind == MatClass::Char && toc4->find("msg")->cols() == 8u);

                auto z_only = decode_variable(enc4->as_ref(), "Z");
                CHECK(z_only.is_ok() && z_only->value.is_complex && z_only->value.imag_f64()[1] == 2.5);
                auto missing = decode_variable(enc4->as_ref(), "nope");
                CHECK(missing.is_err() && missing.error().code == keel::ErrorCode::NotFound);
            }
        }
    }

    // 2. MAT v6, v7, v7.3 TOC + streaming ByteReader + O(1) selective read
    const MatVersion versions[3] = {MatVersion::V6, MatVersion::V7, MatVersion::V73};
    auto tmp_res = keel::fs_temp_dir();
    CHECK(tmp_res.is_ok());
    if (!tmp_res.is_ok()) return;

    for (keel::usize vi = 0u; vi < 3u; ++vi) {
        const MatVersion ver = versions[vi];
        keel::Array<MatVar> vars;

        // Large numeric matrix (64,000 doubles = 512 KiB uncompressed) with pseudo-random non-trivial compressed payload
        const keel::usize big_n = 64000u;
        keel::Array<keel::f64> big_data(big_n, 0.0);
        keel::u64 rng = 0x123456789ABCDEF0ULL;
        for (keel::usize i = 0u; i < big_n; ++i) {
            rng ^= rng << 13u;
            rng ^= rng >> 7u;
            rng ^= rng << 17u;
            big_data[i] = keel::as<keel::f64>(rng & 0xFFFFFFULL) * 0.001;
        }
        const keel::usize big_dims[2] = {320u, 200u};
        vars.push_back(MatVar(keel::String::from("huge"), MatArray::from_f64(big_dims, big_data.as_ref())));

        // Complex single
        const keel::c32 cf[3] = {keel::c32(1.5f, -2.0f), keel::c32(3.0f, 4.0f), keel::c32(-0.5f, 0.25f)};
        const keel::usize d31[2] = {3u, 1u};
        vars.push_back(MatVar(keel::String::from("csig"), MatArray::from_c32(d31, cf)));

        // Custom object
        const keel::StringRef obj_fields[2] = {"gain", "label"};
        const keel::usize d11[2] = {1u, 1u};
        MatArray obj = MatArray::make_object("FilterSpec", d11, obj_fields);
        const keel::f64 gain_v[1] = {42.5};
        *obj.field_mut("gain") = MatArray::from_f64(d11, gain_v);
        *obj.field_mut("label") = MatArray::from_string("butter");
        vars.push_back(MatVar(keel::String::from("filt"), keel::move(obj)));

        // Multi-element struct array (1x3)
        const keel::StringRef st_fields[1] = {"id"};
        const keel::usize d13[2] = {1u, 3u};
        MatArray st = MatArray::make_struct(d13, st_fields);
        for (keel::usize k = 0u; k < 3u; ++k) {
            const keel::f64 kv[1] = {keel::as<keel::f64>(k + 10u)};
            *st.field_mut(k, 0u) = MatArray::from_f64(d11, kv);
        }
        vars.push_back(MatVar(keel::String::from("records"), keel::move(st)));

        // Sparse matrix (4x5 with 2 nonzeros)
        MatArray sp;
        sp.kind = MatClass::Sparse;
        sp.dims.push_back(4u);
        sp.dims.push_back(5u);
        sp.composite = keel::make_unique<MatComposite>();
        sp.composite->sparse_nzmax = 2u;
        sp.composite->sparse_ir.push_back(1u);
        sp.composite->sparse_ir.push_back(3u);
        const keel::u32 jc[6] = {0u, 1u, 1u, 1u, 2u, 2u};
        for (keel::usize j = 0u; j < 6u; ++j) sp.composite->sparse_jc.push_back(jc[j]);
        sp.data.resize(16u);
        const keel::f64 spv[2] = {7.25, -9.5};
        keel::mem_copy(sp.data.data(), spv, 16u);
        vars.push_back(MatVar(keel::String::from("K"), keel::move(sp)));

        MatWriteOptions wopts;
        wopts.version = ver;
        auto enc = encode(vars.as_ref(), wopts);
        CHECK(enc.is_ok());
        if (!enc.is_ok()) continue;

        CountingByteReader creader(enc->as_ref());
        auto toc_res = read_toc(creader);
        CHECK(toc_res.is_ok());
        if (!toc_res.is_ok()) continue;

        const MatToc& toc = toc_res.value();
        CHECK(toc.version == ver);
        CHECK(toc.vars.size() == 5u);

        // Verify streaming TOC skipped the ~512 KiB `huge` payload on v6 and v7!
        if (ver == MatVersion::V6 || ver == MatVersion::V7) {
            CHECK(creader.bytes_read < 8192u);
        }

        const auto huge_e = toc.find("huge");
        CHECK(huge_e.has_value() && huge_e->kind == MatClass::Double && !huge_e->is_complex);
        CHECK(huge_e.has_value() && huge_e->rows() == 320u && huge_e->cols() == 200u);
        CHECK(huge_e.has_value() && huge_e->approx_uncompressed_bytes == big_n * 8u);

        const auto csig_e = toc.find("csig");
        CHECK(csig_e.has_value() && csig_e->kind == MatClass::Single && csig_e->is_complex);
        CHECK(csig_e.has_value() && csig_e->approx_uncompressed_bytes == 3u * 4u * 2u);

        const auto filt_e = toc.find("filt");
        CHECK(filt_e.has_value() && filt_e->kind == MatClass::Object && filt_e->class_name.as_ref() == "FilterSpec");

        const auto rec_e = toc.find("records");
        CHECK(rec_e.has_value() && rec_e->kind == MatClass::Struct && rec_e->rows() == 1u && rec_e->cols() == 3u);

        const auto k_e = toc.find("K");
        CHECK(k_e.has_value() && k_e->kind == MatClass::Sparse && k_e->rows() == 4u && k_e->cols() == 5u);

        // Selective O(1) read of `filt` via TOC entry without reading `huge`
        creader.bytes_read = 0u;
        if (filt_e.has_value()) {
            auto filt_var = read_variable(creader, toc, *filt_e);
            CHECK(filt_var.is_ok());
            if (filt_var.is_ok()) {
                CHECK(filt_var->value.kind == MatClass::Object);
                CHECK(filt_var->value.object_class_name() == "FilterSpec");
                CHECK(filt_var->value.field("gain")->as_f64()[0] == 42.5);
                CHECK(filt_var->value.field("label")->to_ascii().as_ref() == "butter");
            }
            if (ver == MatVersion::V6 || ver == MatVersion::V7) {
                CHECK(creader.bytes_read < 4096u);
            }
        }

        // Disk file TOC + selective file variable read
        const keel::String fpath = keel::path_join(tmp_res.value(), "keel_matfile_toc_selective.mat");
        CHECK(write_file(fpath, vars.as_ref(), wopts).is_ok());
        auto ftoc = read_file_toc(fpath);
        CHECK(ftoc.is_ok() && ftoc->vars.size() == 5u);
        auto fcsig = read_file_variable(fpath, "csig");
        CHECK(fcsig.is_ok() && fcsig->value.is_complex && fcsig->value.as_f32()[0] == 1.5f && fcsig->value.imag_f32()[0] == -2.0f);
        auto fmiss = read_file_variable(fpath, "does_not_exist");
        CHECK(fmiss.is_err() && fmiss.error().code == keel::ErrorCode::NotFound);
        keel::discard(keel::fs_remove(fpath));
    }
}

void test_mcos_subsystem_and_cyclic_handles() {
    using namespace keel;
    using namespace keel::matfile;

    // Build an authentic MAT5 binary buffer containing:
    //   1. Top-level variable `hgM_070000` (struct with field `GraphicsObjects` = mxOPAQUE_CLASS MCOS ref to Figure #1)
    //   2. Subsystem record at header offset 116..123 containing `MCOS` = mxOPAQUE_CLASS `FileWrapper__` cell array
    //      where Figure #1 (`matlab.ui.Figure`) has `Name = "Demo"` and `Children = Axes #2`,
    //      and Axes #2 (`matlab.graphics.axis.Axes`) has `XLim = [0, 10]` and cyclic `Parent = Figure #1`!
    auto append_u32 = [](Array<u8>& b, u32 v) {
        u8 t[4];
        write_le32(t, v);
        b.append(ByteRef(t, 4u));
    };
    auto append_u64 = [](Array<u8>& b, u64 v) {
        u8 t[8];
        write_le64(t, v);
        b.append(ByteRef(t, 8u));
    };
    auto pad8 = [](Array<u8>& b) {
        while ((b.size() & 7u) != 0u) b.push_back(0u);
    };
    auto write_tag_bytes = [&](Array<u8>& b, u32 dtype, ByteRef payload) {
        append_u32(b, dtype);
        append_u32(b, as<u32>(payload.size()));
        b.append(payload);
        pad8(b);
    };
    auto make_opaque_matrix = [&](StringRef var_name, StringRef sys_name, StringRef cls_name, ByteRef inner_matrix) {
        Array<u8> body;
        u8 flags[8] = {17u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}; // kMxOpaqueClass = 17
        write_tag_bytes(body, 6u, ByteRef(flags, 8u));   // miUINT32 flags
        write_tag_bytes(body, 1u, ByteRef(reinterpret_cast<const u8*>(var_name.data()), var_name.size()));
        write_tag_bytes(body, 1u, ByteRef(reinterpret_cast<const u8*>(sys_name.data()), sys_name.size()));
        write_tag_bytes(body, 1u, ByteRef(reinterpret_cast<const u8*>(cls_name.data()), cls_name.size()));
        body.append(inner_matrix);

        Array<u8> mat;
        append_u32(mat, 14u); // miMATRIX
        append_u32(mat, as<u32>(body.size()));
        mat.append(body.as_ref());
        return mat;
    };
    auto encode_single_mat5_element = [&](StringRef nm, MatArray&& val) {
        MatVar mv(String::from(nm), keel::move(val));
        MatWriteOptions wo{};
        wo.version = MatVersion::V6;
        auto enc = encode(ArrayRef<MatVar>(&mv, 1u), wo);
        CHECK(enc.is_ok() && enc->size() > 128u);
        Array<u8> elem;
        if (enc.is_ok() && enc->size() > 128u) {
            elem.append(enc->as_ref().slice(128u));
        }
        return elem;
    };

    // Build MCOS metadata blob `cell[0]` (v3, 7 strings, 2 classes, 2 objects with cyclic Parent)
    // Strings (1..7):
    //   1: "matlab.ui"
    //   2: "Figure"
    //   3: "matlab.graphics.axis"
    //   4: "Axes"
    //   5: "Name"
    //   6: "Children"
    //   7: "Parent"
    //   8: "XLim"
    //   9: "DemoFig"
    Array<u8> meta;
    append_u32(meta, 3u); // version = 3
    append_u32(meta, 9u); // num_strings = 9
    const usize offs_pos = meta.size();
    for (usize i = 0u; i < 8u; ++i) append_u64(meta, 0ULL); // placeholder 8 u64 offsets (bytes 8..71)

    const StringRef strs[9] = {
        "matlab.ui", "Figure", "matlab.graphics.axis", "Axes",
        "Name", "Children", "Parent", "XLim", "DemoFig"
    };
    for (usize i = 0u; i < 9u; ++i) {
        meta.append(ByteRef(reinterpret_cast<const u8*>(strs[i].data()), strs[i].size()));
        meta.push_back(0u);
    }
    pad8(meta);
    const u64 off0_classes = as<u64>(meta.size());

    // Region 1: Class table (index 0 dummy + class 1 Figure + class 2 Axes, 16B each)
    for (usize k = 0u; k < 4u; ++k) append_u32(meta, 0u); // class 0
    append_u32(meta, 1u); append_u32(meta, 2u); append_u32(meta, 0u); append_u32(meta, 0u); // class 1: matlab.ui.Figure
    append_u32(meta, 3u); append_u32(meta, 4u); append_u32(meta, 0u); append_u32(meta, 0u); // class 2: matlab.graphics.axis.Axes
    const u64 off1_save_props = as<u64>(meta.size());

    // Region 2: Saved props (empty dummy block 0)
    append_u32(meta, 0u); append_u32(meta, 0u);
    const u64 off2_objects = as<u64>(meta.size());

    // Region 3: Object table (index 0 dummy + obj 1 Figure + obj 2 Axes, 24B each)
    for (usize k = 0u; k < 6u; ++k) append_u32(meta, 0u); // obj 0
    append_u32(meta, 1u); append_u32(meta, 0u); append_u32(meta, 0u); append_u32(meta, 0u); append_u32(meta, 1u); append_u32(meta, 0u); // obj 1 -> normal_props 1
    append_u32(meta, 2u); append_u32(meta, 0u); append_u32(meta, 0u); append_u32(meta, 0u); append_u32(meta, 2u); append_u32(meta, 0u); // obj 2 -> normal_props 2
    const u64 off3_norm_props = as<u64>(meta.size());

    // Region 4: Normal property blocks
    // Block 0 (dummy): count = 0 + pad
    append_u32(meta, 0u); append_u32(meta, 0u);
    // Block 1 (Figure #1): Name = string #9 ("DemoFig", flags=0), Children = cell[2 + 0] (Axes #2 handle, flags=1)
    append_u32(meta, 2u);
    append_u32(meta, 5u); append_u32(meta, 0u); append_u32(meta, 9u); // Name -> "DemoFig"
    append_u32(meta, 6u); append_u32(meta, 1u); append_u32(meta, 0u); // Children -> cell[2]
    pad8(meta);
    // Block 2 (Axes #2): Parent = cell[2 + 1] (cyclic Figure #1 handle, flags=1), XLim = cell[2 + 2] ([0, 10], flags=1)
    append_u32(meta, 2u);
    append_u32(meta, 7u); append_u32(meta, 1u); append_u32(meta, 1u); // Parent -> cell[3] (cyclic!)
    append_u32(meta, 8u); append_u32(meta, 1u); append_u32(meta, 2u); // XLim -> cell[4]
    pad8(meta);
    const u64 off4_dyn_props = as<u64>(meta.size());

    // Region 5..7 empty
    append_u32(meta, 0u); append_u32(meta, 0u);
    const u64 off_end = as<u64>(meta.size());

    const u64 hdr_offs[8] = {
        off0_classes, off1_save_props, off2_objects, off3_norm_props,
        off4_dyn_props, off_end, off_end, off_end
    };
    for (usize i = 0u; i < 8u; ++i) {
        write_le64(meta.data() + offs_pos + i * 8u, hdr_offs[i]);
    }

    auto make_ref_u32_array = [&](u32 obj_id, u32 cls_id) {
        const usize d61[2] = {6u, 1u};
        MatArray arr = MatArray::make_dense(MatClass::Uint32, ArrayRef<usize>(d61, 2u));
        const u32 words[6] = {0xDD000000u, 2u, 1u, 1u, obj_id, cls_id};
        mem_copy(arr.data.data(), words, sizeof(words));
        return arr;
    };

    // Build nested opaque elements for cell[2] (Axes #2) and cell[3] (Figure #1) via decode
    const Array<u8> axes_ref_elem = encode_single_mat5_element("", make_ref_u32_array(2u, 2u));
    const Array<u8> axes_opaque = make_opaque_matrix("", "MCOS", "matlab.graphics.axis.Axes", axes_ref_elem.as_ref());
    const Array<u8> fig_ref_elem = encode_single_mat5_element("GraphicsObjects", make_ref_u32_array(1u, 1u));
    const Array<u8> fig_opaque = make_opaque_matrix("GraphicsObjects", "MCOS", "matlab.ui.Figure", fig_ref_elem.as_ref());
    const Array<u8> fig_parent_opaque = make_opaque_matrix("", "MCOS", "matlab.ui.Figure",
                                                           encode_single_mat5_element("", make_ref_u32_array(1u, 1u)).as_ref());

    // Build FileWrapper__ cell array manually in MAT5
    Array<u8> fw_cell_body;
    {
        const u8 cflags[8] = {1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}; // kMxCellClass = 1
        write_tag_bytes(fw_cell_body, 6u, ByteRef(cflags, 8u));
        u8 cdims[8];
        write_le32(cdims, 5u);
        write_le32(cdims + 4u, 1u);
        write_tag_bytes(fw_cell_body, 5u, ByteRef(cdims, 8u)); // 5x1 cell
        write_tag_bytes(fw_cell_body, 1u, ByteRef{});          // unnamed

        const usize meta_dims[2] = {meta.size(), 1u};
        MatArray c0_arr = MatArray::make_dense(MatClass::Uint8, ArrayRef<usize>(meta_dims, 2u));
        mem_copy(c0_arr.data.data(), meta.data(), meta.size());
        fw_cell_body.append(encode_single_mat5_element("", keel::move(c0_arr)).as_ref());

        const usize zdims[2] = {0u, 0u};
        fw_cell_body.append(encode_single_mat5_element("", MatArray::make_dense(MatClass::Double, ArrayRef<usize>(zdims, 2u))).as_ref());
        fw_cell_body.append(axes_opaque.as_ref());       // cell[2]: val_idx 0 -> Axes #2
        fw_cell_body.append(fig_parent_opaque.as_ref()); // cell[3]: val_idx 1 -> cyclic Figure #1
        const usize d12[2] = {1u, 2u};
        const f64 xlim_vals[2] = {0.0, 10.0};
        fw_cell_body.append(encode_single_mat5_element("", MatArray::from_f64(ArrayRef<usize>(d12, 2u), ArrayRef<f64>(xlim_vals, 2u))).as_ref());
    }
    Array<u8> fw_cell_mat;
    append_u32(fw_cell_mat, 14u);
    append_u32(fw_cell_mat, as<u32>(fw_cell_body.size()));
    fw_cell_mat.append(fw_cell_body.as_ref());

    const Array<u8> subsys_mcos_opaque = make_opaque_matrix("MCOS", "MCOS", "FileWrapper__", fw_cell_mat.as_ref());

    // Assemble complete MAT5 file: 128-byte header + top-level `fig` opaque var + subsystem record
    Array<u8> full_mat(128u, as<u8>(' '));
    const StringRef hdr_txt = "MATLAB 5.0 MAT-file, MCOS test";
    mem_copy(full_mat.data(), hdr_txt.data(), hdr_txt.size());
    write_le16(full_mat.data() + 124u, 0x0100u);
    full_mat[126] = as<u8>('I');
    full_mat[127] = as<u8>('M');

    full_mat.append(fig_opaque.as_ref());
    const u64 subsys_offset = as<u64>(full_mat.size());
    write_le64(full_mat.data() + 116u, subsys_offset);
    full_mat.append(subsys_mcos_opaque.as_ref());

    // 1. TOC must list only `GraphicsObjects` (skipping the internal subsystem record!)
    auto toc_res = decode_toc(full_mat.as_ref());
    CHECK(toc_res.is_ok() && toc_res->vars.size() == 1u);
    if (toc_res.is_ok() && !toc_res->vars.empty()) {
        CHECK(toc_res->vars[0].name == "GraphicsObjects");
        CHECK(toc_res->vars[0].kind == MatClass::Object);
        CHECK(toc_res->vars[0].class_name == "matlab.ui.Figure");
    }

    // 2. Full decode must expand Figure -> Axes -> XLim and break the Parent cycle cleanly
    auto mf_res = decode(full_mat.as_ref());
    CHECK(mf_res.is_ok() && mf_res->vars.size() == 1u);
    if (mf_res.is_ok() && !mf_res->vars.empty()) {
        const MatArray& fig = mf_res->vars[0].value;
        CHECK(fig.kind == MatClass::Object && fig.object_class_name() == "matlab.ui.Figure");
        const auto name_f = fig.field("Name");
        CHECK(name_f.has_value() && name_f->to_utf8() == "DemoFig");
        const auto kids_f = fig.field("Children");
        CHECK(kids_f.has_value() && kids_f->kind == MatClass::Object &&
              kids_f->object_class_name() == "matlab.graphics.axis.Axes");
        if (kids_f.has_value()) {
            const auto xlim_f = kids_f->field("XLim");
            CHECK(xlim_f.has_value() && xlim_f->numel() == 2u &&
                  xlim_f->as_f64()[0] == 0.0 && xlim_f->as_f64()[1] == 10.0);
            const auto parent_f = kids_f->field("Parent");
            CHECK(parent_f.has_value() && parent_f->find_field("__mcos_cyclic_id").has_value());
        }
    }

    // 3. Selective variable decode must also resolve MCOS via subsystem offset
    auto sel_res = decode_variable(full_mat.as_ref(), "GraphicsObjects");
    CHECK(sel_res.is_ok());
    if (sel_res.is_ok()) {
        CHECK(sel_res->value.field("Name").has_value() && sel_res->value.field("Name")->to_utf8() == "DemoFig");
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && keel::StringRef(argv[1]) == "--inspect") {
        return cli_inspect(keel::StringRef(argv[2]));
    }
    if (argc == 4 && keel::StringRef(argv[1]) == "--generate") {
        return cli_generate(keel::StringRef(argv[2]), keel::StringRef(argv[3]));
    }
    if (argc == 3 && keel::StringRef(argv[2 - 1]) == "--fuzz") {
        return cli_fuzz_dir(keel::StringRef(argv[2]));
    }

    test_matfile5_roundtrip(keel::matfile::MatVersion::V6);
    test_matfile5_roundtrip(keel::matfile::MatVersion::V7);
    test_matfile5_roundtrip(keel::matfile::MatVersion::V73);
    test_matfile73_edge_cases_and_file_io();
    test_matfile4_roundtrip();
    test_big_endian_and_file_io();
    test_malformed_and_safety_guards();
    test_toc_and_selective_variable_reader();
    test_mcos_subsystem_and_cyclic_handles();

    if (g_failures == 0) {
        keel::println("All keel::matfile tests passed.");
        return 0;
    }
    keel::eprintln("{} test failure(s).", g_failures);
    return 1;
}
