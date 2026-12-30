# Upstream Benchmark Attribution

`benchmarks/reference/sollya_device_bf16.json` is an unmodified copy of the published BF16 activation comparison file from Robert Hu's companion artifact for *Fast Polynomial Transcendentals for LLMs* (`arXiv:2610.00049`, Sept. 2026):

- **Upstream repository:** `https://github.com/MrHuff/fast-polynomial-transcendentals`
- **Upstream path:** `autonumerics_zero/cuda_benchmarks/analysis_results/sollya_device_bf16.json`
- **SHA-256:** `6c51affbb0ba593e21ad456c967bc9afe4d486d0a3e9eb9370ece9710c30b918`
- **Upstream license:** Apache License, Version 2.0 (see [LICENSE-APACHE-2.0.txt](LICENSE-APACHE-2.0.txt))
- **Usage in FMA-Exact:** Used strictly as a read-only reference baseline for apples-to-apples native `fma.rn.bf16` evaluation in Suite A. All other code, proof certificates, Lean 4 formalizations, and generated kernels in `fma-exact` are original and licensed under the MIT License (see root `LICENSE`).
