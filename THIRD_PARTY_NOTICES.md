# Third-party notices

The [MIT License](LICENSE) covers the code written for this project. It does
not cover the third-party files listed here, which remain under their owners'
copyright and terms.

## Dart: dart_style, analyzer, _fe_analyzer_shared

- Files: `benchmarks/frontier-swe/dart-haskell/tasks/dart-style-haskell/reference/`
- Sources: <https://github.com/dart-lang/dart_style>, and `pkg/analyzer`
  (10.2.0) and `pkg/_fe_analyzer_shared` (96.0.0) in
  <https://github.com/dart-lang/sdk>, obtained through FrontierSWE
- License: BSD 3-Clause, reproduced below

The three packages use the same license text with these copyright lines:

- dart_style: Copyright 2014, the Dart project authors.
- analyzer: Copyright 2013, the Dart project authors.
- _fe_analyzer_shared: Copyright 2019, the Dart project authors.

```text
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above
      copyright notice, this list of conditions and the following
      disclaimer in the documentation and/or other materials provided
      with the distribution.
    * Neither the name of Google LLC nor the names of its
      contributors may be used to endorse or promote products derived
      from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Anthropic original performance take-home

- Files: `benchmarks/anthropic-takehome/original_performance_takehome/`,
  `benchmarks/anthropic-takehome/perf_takehome.py`, and
  `benchmarks/anthropic-takehome/evaluator/frozen_problem.py`
- Source: <https://github.com/anthropics/original_performance_takehome> at
  commit `5452f74bd977807ac2e74f3d29432b9df6f25197`
- License: the upstream repository had no license file when checked on
  2026-12-20. The files are included for research reproducibility; this
  project grants no rights to them.

## FrontierSWE

- Files: `benchmarks/frontier-swe/*/tasks/*/upstream/` and
  `benchmarks/frontier-swe/git-to-zig/public_starter/`
- Source: <https://github.com/Proximal-Labs/frontier-swe> at commit
  `111464af7933002a9192240798cbcf65d2790296`
- License: the upstream repository had no top-level license file when checked
  on 2026-12-20. The files are included for research reproducibility; this
  project grants no rights to them.

## NVIDIA SOL-ExecBench

- Files: `benchmarks/sol-execbench/`. The kernel specifications, workload
  shapes, and baseline and speed-of-light times come from SOL-ExecBench.
- Source: <https://github.com/NVIDIA/SOL-ExecBench> and
  <https://huggingface.co/datasets/nvidia/SOL-ExecBench>
- License: the GitHub repository is under the
  [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The
  dataset is under the separate
  [NVIDIA Evaluation Dataset License Agreement](https://huggingface.co/datasets/nvidia/SOL-ExecBench/blob/main/LICENSE),
  which limits use to evaluation and benchmarking and restricts
  redistribution. This project grants no rights to dataset material.

## Downloaded separately

Setup scripts and evaluators also fetch software that is not included in this
repository, such as Git, Zig, GHC, Lua, libexpat, Frontier-CS, the FrontierSWE verifier tests,
and Pumpkin. Each is subject to its own terms.

If you own any of this material and have a concern, please open an issue.
