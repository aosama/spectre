#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <parquet/arrow/writer.h>

namespace mixbench::testing {

// Small Parquet files for the WikiText-2 reader tests (T6.2), written with the
// same Arrow library the reader uses. `rows_per_row_group` below the row count
// splits the column into several chunks, as a large real file would be.
inline void write_parquet_table(const std::filesystem::path& parquet_path, const std::shared_ptr<arrow::Table>& table,
                                std::int64_t rows_per_row_group) {
  auto output_file = arrow::io::FileOutputStream::Open(parquet_path.string());
  if (!output_file.ok()) {
    throw std::runtime_error(output_file.status().ToString());
  }
  const arrow::Status write_status =
      parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), *output_file, rows_per_row_group);
  if (!write_status.ok()) {
    throw std::runtime_error(write_status.ToString());
  }
}

// A one-column string table; std::nullopt rows become nulls.
inline void write_string_parquet(const std::filesystem::path& parquet_path, const std::string& column_name,
                                 const std::vector<std::optional<std::string>>& rows,
                                 std::int64_t rows_per_row_group = 1024) {
  arrow::StringBuilder column_builder;
  for (const std::optional<std::string>& row : rows) {
    const arrow::Status append_status = row ? column_builder.Append(*row) : column_builder.AppendNull();
    if (!append_status.ok()) {
      throw std::runtime_error(append_status.ToString());
    }
  }
  std::shared_ptr<arrow::Array> column_values;
  if (!column_builder.Finish(&column_values).ok()) {
    throw std::runtime_error("cannot build the test string column");
  }
  const auto schema = arrow::schema({arrow::field(column_name, arrow::utf8())});
  write_parquet_table(parquet_path, arrow::Table::Make(schema, {column_values}), rows_per_row_group);
}

// A one-column int64 table, for the wrong-type case.
inline void write_int64_parquet(const std::filesystem::path& parquet_path, const std::string& column_name,
                                const std::vector<std::int64_t>& rows) {
  arrow::Int64Builder column_builder;
  if (!column_builder.AppendValues(rows).ok()) {
    throw std::runtime_error("cannot build the test int64 column");
  }
  std::shared_ptr<arrow::Array> column_values;
  if (!column_builder.Finish(&column_values).ok()) {
    throw std::runtime_error("cannot build the test int64 column");
  }
  const auto schema = arrow::schema({arrow::field(column_name, arrow::int64())});
  write_parquet_table(parquet_path, arrow::Table::Make(schema, {column_values}), 1024);
}

}  // namespace mixbench::testing
