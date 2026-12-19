# Remaining Reviewer 1 batch

Run in the original Linux checkout with the v2 results, original GGUFs, registered conversion venv and shared llama.cpp build, g++ and two idle GPUs. Leave room for one temporary FP16 GGUF. Source server_env.sh first.

    python -B reviewer1/remaining.py
    python -B -u reviewer1/remaining.py --execute

Default archive is experiments/deployment_gguf/outputs. Use --archive, --repo, --python and --artifacts for relocated inputs as in timing.py. The batch holds a nonblocking Linux lock. It serializes conversions and independent model loads on device 0 before parallel FP16 inference. One excluded warmup and three measured fresh processes per operation. Calibration, screening, prior MCQ outputs, throughput and service tests are untouched. Failed timings do not prevent the independent FP16 part. Only ALL VERIFIED indicates success. Reissue the same command after interruption. Completed model/stage timing receipts are checked and skipped. An incomplete timing series restarts in a new attempt directory, preserving prior logs. MCQ resumes by validated batch.

## Exploratory candidate-content control

Reuse v2 FP16 choice predictions for all four models. Only the three incorrect values change. Keep test question, gold value and slot, demonstrations, token budget, greedy decoding, batch size and final choice mask. For each question form equally spaced numeric options at the precision of the target, avoiding sign reversal and all original distractors. Assign the most constrained questions first, choosing among least represented feasible sorted gold ranks with seeded tie breaking. Draw uniformly among up to three smallest feasible steps (multipliers 1 through 12). Shuffle wrong slots only. Seeds 2026121901 (dev diagnostic only) and 2026121902 (test). No generated responses used in construction. Design follows inspection of v2 and is exploratory. Numeric grids can change difficulty and plausibility. A near-chance nearest-mean result does not rule out other shortcuts.

Report paired accuracy change, FP16-original correct and wrong subsets, A-D switch and numeric switch with paired item bootstrap. Since all distractors change, numeric stability requires two correct choices. Do not extrapolate to quantized variants. No new quantization interaction is estimated.

Keep reviewer1_phase2/v2/grid_v1.json and grid_v1/ including report, plus reviewer1_phase2/remaining_v1/ including timing.csv, receipts, environment and raw logs. Preserve the v2 archive as reference. Do not package binaries or temporary GGUFs.
