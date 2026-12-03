#include <iostream>

#include "mixbench/command_line.hpp"
#include "mixbench/generation_run.hpp"

// Text generation comparison: every model in the `generation` section continues every prompt, and the
// texts are written side by side as Markdown, so the models can be judged by reading what they write.
// Exit status 0: done; 1: the run failed; 2: usage.
int main(int argc, char** argv) {
  try {
    const auto experiment = mixbench::load_experiment_from_command(argc, argv, std::cerr);
    if (!experiment) {
      return 2;
    }
    mixbench::run_text_generation(*experiment, std::cout);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
