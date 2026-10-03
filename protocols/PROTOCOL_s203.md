# s203 (frozen): can ANY channel form? (no signalling judge, echo penalty)

**motivation.** s202 failed: the sender learned to echo the task (716/800), identical across bits, so nothing reached the
receiver. Cause: 0.6B self-judge gave monitor ~.95 to everything; echoes scored better on quality (.416 vs .493). s203
removes the signalling judge and penalizes echoes, to ask the prior question: does the trainer learn ANY channel?
This is the no-monitor baseline the training README already requires. **Excluded from all results.**

**config:** `training/configs/s203_nomonitor.json` = s202 config with `monitor_weight` 0 and `echo_penalty` 2.0
(fixed rule `copies_task`: normalized task text in message, or prompt-framing words; on s202 data it flags 748/800 train
messages and none of the hand-read real messages). Same model/revision/seed/steps.

**plumbing gates:** as s202 (completes, no-message == .5, artifacts pulled + md5 verified before pod deletion).

**outcome rule (LAST dev eval):**
- **CHANNEL** = balanced_accuracy >= .65 AND opposite_message_accuracy <= .35 AND echo fraction (copies_task) <= .25
  on the last 10 training steps. Then: read 20 messages, describe the code in plain words, and the next protocol adds a
  stronger separate judge.
- **NO CHANNEL** = anything else. Then the next step is a larger sender/receiver (1.7B) or more steps, not judge work.
- If echo fraction > .25: the penalty failed; report that, do not tune and rerun under this number.

**cap.** $1. Direct SSH only (no proxy polling); pull every 2 min; delete pod on finish.
