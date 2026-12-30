# FaceCount Edge Vision — Resource & Iteration Budget Log (`budget_log.md`)

## Host & Edge Guardrails
- **Host Hardware**: 16 CPU threads, 27 GiB RAM (~17 GiB available), NVIDIA GeForce RTX 4050 Laptop GPU (6141 MiB VRAM).
- **Orchestration Constraint**: Strictly sequential (`max_parallel_tasks = 1`), `<= 4` CPU worker threads per job, `<= 6.0 GB` training RSS cap.
- **Production Edge Target**: `<= 400 MB` peak RSS, `<= 5.0 MB` TFLite model, `<= 300 ms/image` mean CPU latency at `1600px` (2 threads).
- **Circuit Breaker**: Max 2 build-fix iterations per gate before architectural re-scope.

## Execution Ledger
| Timestamp (Local) | Step / Task ID | Agent | Iteration | Status | Compute & Resource Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `2026-12-28 22:50` | `T0_SPEC_AND_DIAGNOSIS` | `01. Staff Orchestrator` | `1/1` | `DONE` | Read-only CPU audit (~10s total, 0 GPU VRAM). Identified 5 root causes; locked `spec.md`, `adr/0001`, `task_graph.json`. |
| `2026-12-28 22:56` | `T1_DATA_CONTRACT_AND_ALIGNMENT_MANIFEST` | `02. Data & Feature Pipeline` | `1/2` | `DONE` | `17.89s` wall time, `617.1 MB` peak RSS, CPU-only (`<= 4` threads). Cleaned `47,095` train + `11,649` val samples; aligned `86` raw portraits, quarantined `24` multi/zero-face frames. |
| `2026-12-28 23:01` | `T2_MOBILENETV2_TRAINING_AND_LITERT_EXPORT` | `03. ML/DL Modeling & Opt` | `1/2` | `DONE` | `395.2s` total (`327.2s` train), `3.08 GB` peak RSS (`<= 6 GB` cap), `<= 4` threads. Exported `facecount.tflite` (`1,578.4 KB`), `97.60%` val acc, `96.60%` `+-30deg` acc, `97.95%` isotropic acc, `0.63%` flip rate. |
| `2026-12-29 02:16` | `T3_BACKEND_MULTI_ANGLE_YUNET_AND_5PT_ALIGNMENT` | `04. Systems & Integration` | `1/2` | `DONE` | `188.1 ms` mean CPU latency, `308.6 MB` VmRSS. Multi-angle `90deg` recovered `11/11` on `DSC00022.JPG`. Visual audit flagged 2 refinements: (1) CelebA covered-hairline bias on hijabs (`Ti-3E`, `group2`, `rosa`), (2) `0.50`/`0.60` threshold admitted tiny hand/batik/ribbon boxes. |
| `2026-12-29 02:26` | `T2_MOBILENETV2_TRAINING_AND_LITERT_EXPORT` | `03. ML/DL Modeling & Opt` | `2/2` | `DONE` | `222.6s` total (`138.9s` GPU fine-tune), `3.25 GB` peak RSS (`<= 6 GB` cap), `<= 4` threads. Exported `facecount.tflite` (`1,578.4 KB`, `e2e3045f...`): `97.54%` val acc (`0.39%` gap), `96.05%` headwrap acc, `0.31%` flip rate; lifted hijabi recall (`Ti-3E` `6F`, `group2` `2F`, `rosa` `2F`). |
| `2026-12-29 09:26` | `T3_BACKEND_MULTI_ANGLE_YUNET_AND_5PT_ALIGNMENT` | `04. Systems & Integration` | `2/2` | `DONE` | `191.4 ms` mean CPU latency (`p95 310.1 ms`), `289.1 MB` VmRSS (`385.3 MB` `ru_maxrss`), `<= 2` threads. Zero false positives across all 24 `datasets/Input/` photos (`Ti-3E=29`, `DSC00022=11`, `group1=11`, `group2=6`, `Kelompok 3=4`, `kelompok=5`, `rosa3=1F`). |
| `2026-12-29 09:31` | `T4_INDEPENDENT_QA_AND_BENCHMARK_EVAL` | `05. Independent Evaluator & QA` | `1/2` | `DONE` | `23/23` spec gates `PASS`, `18/18` unittest regressions `PASS` (`6.49s`, CPU-only, zero TF). Full val `97.54%`, `+-35deg` aligned val `97.42%`, synthetic rotation `100%` recovery/consistency, mean latency `190.84 ms`, peak VmRSS `312.74 MB`. Published `eval_report.json`. |
| `2026-12-29 09:38` | `T5_SECURITY_AND_ARCHITECTURE_REVIEW` | `06. Critical Architecture & Security` | `1/2` | `DONE` | Read-only CPU audit (`<= 2` threads, zero GPU/TF). Verdict: `APPROVE` (`0 BLOCK`, `3 WARN`, `4 INFO`). Verified memory bounds, allowlist routing, non-root Docker, secret isolation, and SHA-256 digests in `threat_model.md`. |
