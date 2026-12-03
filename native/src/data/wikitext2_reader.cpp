#include "mixbench/wikitext2_reader.hpp"

#include <memory>
#include <stdexcept>

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <parquet/arrow/reader.h>
#include <parquet/exception.h>

namespace mixbench {

namespace {

constexpr const char* kTextColumnName = "text";

[[noreturn]] void fail_to_read(const std::filesystem::path& parquet_path, const std::string& reason) {
  throw std::runtime_error("cannot read WikiText-2 Parquet file " + parquet_path.string() + ": " + reason);
}

std::shared_ptr<arrow::Table> read_parquet_table(const std::filesystem::path& parquet_path) {
  if (!std::filesystem::is_regular_file(parquet_path)) {
    fail_to_read(parquet_path, "no such file");
  }
  // The Parquet layer reports some corruption by throwing instead of by Status,
  // so both paths end in the same error that names the file.
  try {
    auto opened_file = arrow::io::ReadableFile::Open(parquet_path.string());
    if (!opened_file.ok()) {
      fail_to_read(parquet_path, opened_file.status().ToString());
    }
    auto file_reader = parquet::arrow::OpenFile(*opened_file, arrow::default_memory_pool());
    if (!file_reader.ok()) {
      fail_to_read(parquet_path, file_reader.status().ToString());
    }
    auto table = (*file_reader)->ReadTable();
    if (!table.ok()) {
      fail_to_read(parquet_path, table.status().ToString());
    }
    return *table;
  } catch (const parquet::ParquetException& parquet_error) {
    fail_to_read(parquet_path, parquet_error.what());
  }
}

// Arrow stores the column as `string` or `large_string` depending on the
// writer; the two differ only in offset width.
template <typename StringArrayType>
void append_string_rows(const arrow::Array& column_chunk, const std::filesystem::path& parquet_path,
                        std::vector<std::string>& rows) {
  const auto& string_chunk = static_cast<const StringArrayType&>(column_chunk);
  for (std::int64_t chunk_row = 0; chunk_row < string_chunk.length(); ++chunk_row) {
    if (string_chunk.IsNull(chunk_row)) {
      fail_to_read(parquet_path, "row " + std::to_string(rows.size()) + " of column 'text' is null");
    }
    rows.emplace_back(string_chunk.GetView(chunk_row));
  }
}

}  // namespace

std::vector<std::string> read_wikitext2_rows(const std::filesystem::path& parquet_path) {
  const std::shared_ptr<arrow::Table> table = read_parquet_table(parquet_path);
  const std::shared_ptr<arrow::ChunkedArray> text_column = table->GetColumnByName(kTextColumnName);
  if (text_column == nullptr) {
    fail_to_read(parquet_path, "no column 'text'");
  }
  std::vector<std::string> rows;
  rows.reserve(static_cast<std::size_t>(text_column->length()));
  for (const std::shared_ptr<arrow::Array>& column_chunk : text_column->chunks()) {
    if (column_chunk->type_id() == arrow::Type::STRING) {
      append_string_rows<arrow::StringArray>(*column_chunk, parquet_path, rows);
    } else if (column_chunk->type_id() == arrow::Type::LARGE_STRING) {
      append_string_rows<arrow::LargeStringArray>(*column_chunk, parquet_path, rows);
    } else {
      fail_to_read(parquet_path, "column 'text' has type " + column_chunk->type()->ToString() + ", not string");
    }
  }
  return rows;
}

std::string join_wikitext2_rows(const std::vector<std::string>& rows) {
  std::size_t joined_byte_count = rows.empty() ? 0 : rows.size() - 1;
  for (const std::string& row : rows) {
    joined_byte_count += row.size();
  }
  std::string joined_text;
  joined_text.reserve(joined_byte_count);
  for (std::size_t row_index = 0; row_index < rows.size(); ++row_index) {
    if (row_index > 0) {
      joined_text.push_back('\n');
    }
    joined_text += rows[row_index];
  }
  return joined_text;
}

}  // namespace mixbench
