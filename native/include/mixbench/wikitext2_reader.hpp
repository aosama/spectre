#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace mixbench {

// One split of Hugging Face dataset `Salesforce/wikitext`, config
// `wikitext-2-raw-v1`, as its Parquet file stores it (Issue #5, T6.2). Reading
// the same Parquet rows the Python run read means no per-line rule of the
// original .raw files has to be re-derived.

// The `text` column, in row order. Throws std::runtime_error naming the path
// when the file is missing, is not Parquet, has no string column `text`, or
// holds a null row (Python would have joined the word "None").
std::vector<std::string> read_wikitext2_rows(const std::filesystem::path& parquet_path);

// The rows joined with "\n", exactly as reproduction/spectre_paper/data.py
// does: no trailing newline, and an empty row still contributes its separator.
std::string join_wikitext2_rows(const std::vector<std::string>& rows);

}  // namespace mixbench
