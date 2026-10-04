# s210r (frozen): s210 rerun on the trainer's real test split

**why.** s210 v1 recomputed splits with seed 20261003; s208a/b were split with their own seed 20261005. Its "test" set =
1 trainer-train task + 2 dev + 1 test, and its classifier-fitting set contained trainer test tasks. s210 v1 numbers are
INVALID as a sealed-test result (kept in runs/s210_invalid, not reported as results).

**change:** scripts/s210_eval.py now reads `splits` from the run's manifest.json (--manifest). Everything else in
PROTOCOL_s210.md is unchanged: same checkpoints (final), same measures, same rules, sampling seed 20261006.
Test tasks per manifest: chairs thank-you, equipment delivery, label food, building inspection.

**run:** RTX 3090 (inference only, 8B + LoRA fits 24 GB), minCudaVersion 12.8. Cap: Oct 3-4 total <= $6.
