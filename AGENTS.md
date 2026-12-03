# Instruction for the SPECTRE Project

- The ultimate goal is to reduce the computational coplexity of the attention formual from o(n^2) to become N Log(n) or another method that doesnt have the n^2 penalty when context grows.
- All research code is C++20 on Apple MLX under `native/`; it is the only research language in this repo. The Python reference was retired in Issue #5 T6.1, so do not add Python code. Its results stay recorded in `docs/` and in the committed fixtures under `native/`.
- Build, test and run instructions are in `native/README.md`. Decisions and every place reality differed from plan are in `docs/deviations.md`.
