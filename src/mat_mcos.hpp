#pragma once

#include "keel/matfile.h"

namespace keel::matfile::detail {

inline constexpr u32 kMcosRefMagic = 0xDD000000u;

/// Parses a `0xDD000000` MCOS reference u32 array (`[magic, ndims, dims..., obj_ids..., class_id]`),
/// populating `out_dims` when valid. Returns true if `words` is a valid MCOS reference header.
[[nodiscard]] bool parse_mcos_ref_dims(
    ArrayRef<u32> words,
    usize max_rank,
    Array<usize>& out_dims
);

/// Recursively resolves all `MatClass::Object` nodes carrying raw `0xDD000000` MCOS reference words in `data`
/// against the MAT `FileWrapper__` cell array (`fw_cells`), breaking handle cycles (`Parent` back-pointers) safely.
void resolve_mcos_tree(
    MatArray& node,
    const MatArray& fw_cells,
    bool big_endian,
    usize max_depth,
    Allocator* alloc
);

} // namespace keel::matfile::detail
