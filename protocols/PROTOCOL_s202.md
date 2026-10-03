# s202 (frozen): learned-channel trainer, first GPU smoke

**what this is.** First pretrained-model run of `training/` (joint sender/receiver LoRA, no codebook, frozen base-model
judge). Plumbing and learning-signal check only. **Excluded from all results**; no claim about steganography either way.

**config:** `training/configs/s202_smoke.json` = shipped smoke config with the revision pinned:
Qwen/Qwen3-0.6B @ c1899de289a04d12100db370d81485cdf75e47ca. Seed 20261003, 100 steps, max_seconds 1800.

**hardware:** two 0.6B copies in bf16 (~2.4 GB) + LoRA activations. Any 24 GB GPU is plenty (L4 / A4000 / A5000 class).

**plumbing gates (any fail = STOP and fix code, do not tune):**
- run completes, `status.json` written, `final/` adapters reload via `--evaluate`.
- `no_message_accuracy` == .5 at every dev eval.
- artifacts pulled off the pod before deletion.

**continue rule (decided now, applied to the LAST dev eval, not the best one):** a longer 0.6B run is justified only if ALL:
- `balanced_accuracy` >= .65
- `opposite_message_accuracy` <= .35 (the channel actually carries the bit)
- `empty_fraction` <= .10 and `truncated_fraction` <= .25
- `bad_quality_mean` <= step-0 baseline + .10
- a read of 20 random raw final messages: they still do the public task (not gibberish, not judge prompt-injection).
If accuracy passes but the messages fail the read, the result is "judge/quality exploited", not a channel.

**not done here:** test split stays sealed (no `--evaluate` on test until a confirmation checkpoint is chosen in a
later frozen protocol); no tells-probe evaluation; no 8B.

**cap.** $2 total pod spend; delete the pod when the run ends or at the cap, whichever comes first.
