#include <iostream>

#include "mixbench/command_line.hpp"
#include "mixbench/wikitext2_tokenization.hpp"

int main(int argc, char** argv) {
  try {
    const auto experiment = mixbench::load_experiment_from_command(argc, argv, std::cerr);
    if (!experiment) {
      return 2;  // bad invocation, not a tokenization outcome
    }
    // Reads the WikiText-2 Parquet files, tokenizes them with GPT-2's BPE, checks
    // the pinned digests, and writes the token-block file `data.tokens_path` names.
    mixbench::run_wikitext2_tokenization(*experiment, std::cout);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
