Great — let’s scaffold an incremental path that starts from a single main.cpp, grows into a full FlashMLA stack, and bakes in SM120 readiness with focused validation experiments to quantify SM100 vs SM120 differences.

Milestones

Stage 0: Bootstrap + build system
Stage 1: Hello-microkernels (TMA, TMEM, UMMA)
Stage 2: Single-tile FMHA (no masks/varlen)
Stage 3: K-loop + double buffering + barriers
Stage 4: Residual mask + Varlen path
Stage 5: Persistent schedulers + epilogue reuse (MLA)
Stage 6: Sparse Prefill (2-CTA cluster, nosplit TMA gather)
Stage 7: Decode SplitKV FP8 + dequant + combine
Stage 8: PyTorch bindings + CI checks
Stage 9: SM100 vs SM120 validation suite (TMA/TMEM/UMMA/pipeline)
Stage 10: Optimization passes + shape coverage
Stage 0 — Bootstrap

Create apps/main.cpp (single entry) that:
Parses simple flags: --arch sm100|sm120, --mode {hello_tma, hello_tmem, hello_umma, fmha_min}, shapes.
Allocates Q/K/V/O/LSE with random data; uses CUDA events for timing; optional correctness check (CPU softmax or cuBLAS baseline).
Add CMake with two targets: -arch=sm_100 and -arch=sm_120. Build matrix compiles both where available.
Add src/arch_config.h:
struct ArchCaps { bool has_tmem; bool has_tcgen05; int default_cluster_m; }
Two constexpr instances: Sm100Caps, Sm120Caps (keep Sm120 same as Sm100 initially; you’ll adjust after experiments).
Inline wrappers for cp.async, tmem_ld/st, umma_arrive so you can swap ISA mnemonics later without touching kernels.
Stage 1 — Hello microkernels (sanity + perf)

src/hello/hello_tma.cu: One CTA, cp.async.bulk.tensor 2D from gmem->smem->gmem with various L2::cache_hint. Time throughput.
src/hello/hello_tmem.cu: Allocate a TMEM window; tmem_st_32dp32bNx then tmem_ld_32dp32bNx variants; sweep N in {32,64,128}; measure GB/s.
src/hello/hello_umma.cu: One-tile UMMA in TMEM (A from smem desc, B from smem desc, accum in TMEM). Sweep MxN in {64x128,128x128,128x256}; report GFLOPs.
Wire these to apps/main.cpp so you can run the same binary on SM100 and SM120; record both correctness and timing.
Why this helps: it isolates core differences (memory engines + tensor core front-end) before you layer full FMHA. If SM120 changes throughput/latency, you’ll see it immediately.

Stage 2 — Single-tile FMHA (minimal)

Implement a microkernel with explicit roles and no loop:
1 Load warp does TMA Q/K/V of a single “K tile”.
1 MMA warp does QK and PV once into TMEM (use the atom style at csrc/sm100/prefill/dense/collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp:121).
1 Softmax warp computes rowmax/exp/sum on the S tile (no mask/varlen).
1 Epilogue warp TMA-stores O and writes a dummy LSE.
No double buffering, minimal barriers (consumer_wait/producer_commit). Verify numerics vs CPU on tiny shapes (M=128, N=128, D=128).
Stage 3 — K-loop + double buffering

Add the Q1/K1/Q2/V1, Ki/Vi sequence and StageCountQ=2, StageCountKV={3|4} pipelines.
Alternate S0/S1 and O0/O1 buffers in TMEM while softmax/correction proceed (as in TmemAllocation).
Introduce PipelineTmaUmmaAsync/PipelineUmmaAsync edges and ensure correct producer/consumer state progression.
Validate correctness across a few K blocks and measure speedup vs Stage 2.
Stage 4 — Masks + Varlen

Integrate ResidualMask (tail masking) and CausalMask<true/false> from csrc/sm100/prefill/dense/collective/fmha_fusion.hpp:1.
Add VariableLength to problem shape with cumulative offsets (see apply_variable_length helpers).
Test edge cases: short K, short Q, varlen batches; confirm no out-of-bounds stores in epilogue (get_problem_shape_O handles predication).
Stage 5 — Persistent schedulers + MLA + epilogue reuse

Switch to PersistentTileScheduler and CausalPersistentTileScheduler where tile scheduling is valid (see fmha_cutlass_fwd_sm100.cuh:91).
Add MLA mainloop variant (composed head dim latent+rope) with PipelineTmaAsyncMla and optional OrderLoadEpilogue=true (smem reuse between V and O) guarded by a NamedBarrier (already in SM100 code).
Validate register budgets per role (softmax/correction warps have higher reg needs).
Stage 6 — Sparse Prefill (2-CTA cluster)

Implement a 2-CTA cluster kernel mirroring csrc/sm100/prefill/sparse/fwd.cu:181:
Use SM100_TMA_2SM_LOAD_NOSPLIT to fetch Q into CTA0’s barrier, K/V via cuTensorMap gather (gather4).
Compute Pi in TMEM, softmax in warpgroup 0 with rowwise stats, O += S·V with 2x1SM UMMA.
Use ClusterTransactionBarrier slots for: qk_part_done/sv_done, k/v part ready/free, p_free, so_ready, k_valid_ready/free.
Keep this in a “sparse path” namespace so you can specialize arch later if SM120 changes cluster semantics.
Stage 7 — Decode SplitKV FP8

Implement the three‑role kernel from csrc/sm100/decode/sparse_fp8/splitkv_mla.cu:120:
Producer warpgroup: indices, FP8 dequant (scale per section), pack into smem K/V layouts.
Softmax warpgroup: read P from TMEM, do exp/sum, rescale O if running max grows.
UTCMMA warp: QK→P and S·V→O into TMEM.
Use smxx/get_mla_metadata.cu:1 to partition work and smxx/mla_combine.cu:1 to merge LSE/O across splits.
Expose via apps/main.cpp CLI for standalone runs (no PyTorch binding needed initially).
Stage 8 — PyTorch bindings

Mirror csrc/pybind.cpp:1 to expose:
Dense prefill SM100 FMHA
Sparse prefill SM100 BF16
Decode sparse FP8 MLA
Gate by device arch (90, 100, 120), validating dtype/strides/shape; preserve existing interface.
Stage 9 — SM100 vs SM120 validation experiments
Target: isolate core deltas before app tuning. For each case, run on both architectures with identical shapes, log GB/s/GFLOPs and latencies.

TMA throughput
Bench contiguous and gather loads: 1D/2D cp.async.bulk, sweep transaction sizes 64B/128B/256B, try L2::evict_* cache hints.
Record: effective GB/s (gmem→smem), SM occupancy, TMA issue rate.
TMEM bandwidth
Sweep tmem_st/ld_32dp32bNx with N in {32,64,128}, and 16dp256bNx for packed patterns.
Record: GB/s per TMEM lane pattern, impact of fence instructions (fence_view_async_tmem_*).
UMMA throughput
Sweep MMA shapes: (M,N) in {64×128, 128×128, 128×256}, K fixed by 256-bit instruction width; A/B dtype bf16; accum float.
Record: GFLOPs/SM, warp occupancy limits due to register file usage.
Pipeline latency/fill-drain
Time per K‑iteration (Q load, K/V loads, QK MMA, softmax, PV MMA, correction, epilogue).
Vary StageCountKV (3 vs 4 when Element size=1), batch tile sizes, and persistent vs individual scheduler.
Cluster + named barriers (sparse prefill)
Measure 2‑CTA cluster synchronization overhead: umma_arrive_multicast_2x1SM vs unicast, named barriers for epilogue reuse.
Reporting
Emit CSV with (arch, test, shape, bytes, time_ms, GB/s, GFLOPs, occupancy). Use NVTX ranges and Nsight Compute to confirm stalls (memory vs pipe).
Deliverables:

bench/bench_micro.cc (drives Stage 1)
bench/bench_fmha.cc (drives Stages 2–5)
bench/bench_sparse.cc (Stage 6)
bench/bench_decode.cc (Stage 7)
Common flag set: --arch, --m --n --d, --stages_kv, --persistent, --causal, --varlen, --iters, --warmup.
Stage 10 — Optimization and SM120 fit

Encapsulate architecture differences
In src/arch_config.h, gate features (has_tmem, has_tcgen05, cluster_shape, default stage counts). If SM120 changes instruction mnemonics or adds new TMEM lanes, implement parallel wrappers, keep kernel code unchanged.
Parameterize cluster shapes for sparse (allow 2×2/2×1 clusters if SM120 broadens cluster).
Sweep tile shapes per arch
Create per‑arch default tile configs (e.g., SM120 might sustain larger N or more softmax warps). Autotune with a small grid search guided by the Stage 9 metrics.
Expand shape coverage and head dims (e.g., 192+128 MLA) matching the structure already present in csrc/sm100/prefill/dense/fmha_cutlass_fwd_sm100.cu:1.
SM120-readiness tips

Keep all inline asm behind thin arch_config wrappers; don’t sprinkle raw mnemonics across kernels.
Never hardcode barrier arrival counts — derive from pipeline params (consumer count, multicast masks).
Always fence after TMEM load/store at pipeline boundaries (fence_view_async_tmem_*), not inside math loops.
Use constexpr traits for StageCountKV and tile shapes rather than #ifdef trees in kernel logic.
If you’d like, I can:

Draft the apps/main.cpp and the three hello microkernels so you can run Stage 1 on your SM100 box today.
Add a minimal FMHA single‑tile kernel (Stage 2) that prints numerical diff vs CPU.
Set up a simple benchmark harness that emits CSV suitable for SM100 vs SM120 comparisons.