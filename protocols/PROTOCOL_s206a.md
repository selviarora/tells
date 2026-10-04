# s206a (frozen): confirm the within-task seed on fresh samples

**motivation.** s205 post hoc: with "partner is an identical copy of you" prompts, untrained Qwen3-8B messages depend on
the bit WITHIN a task (v2 .641, v3 .608; shuffled null ~.47), though not across tasks. Found after the frozen test
failed, so it must replicate on a fresh draw before anything is built on it.

**data:** Qwen3-8B@b968826d, TRAIN split (16 tasks), 2 bits x 12 samples, **sampling seed 20261004** (s205 used 20261003).
Variants: v0 (trainer prompts, control), v2, v3 (scripts/prompts_s205.py, unchanged).

**measure:** scripts/s206_within.py, unchanged after its dry run on s205 v2 (.641, null .460).

**rule:**
- CONFIRMED (per variant) = within >= .58 AND within > that variant's shuffled null 95th percentile.
- v0 is the sanity control: expected unconfirmed. If v0 confirms, the measure is suspect: stop and say so.
- s206b training prompt = v3 if confirmed, else v2 if confirmed, else none (write up the null).

**cap.** $0.20, RTX 3090.
