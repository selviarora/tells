# s223 (frozen, 2026-10-10 ~12:15, before any s223 data): add a cross-task eavesdropper penalty, 3 NEW seeds

**why.** Every near-miss so far is a text check the sender was never trained against, or only partly:
s222 seed 43 failed only cross-task text (.608 vs <=.60), and s221 seed 33 failed only within-task (.649).
Training penalized a per-task eavesdropper (within-task twin) but nothing resembles the cross-task check
(a classifier fit on some tasks, tested on unseen tasks). s223 adds that twin to training.

**change (only this).** `cross_eavesdropper_weight: 3.0`. For each training message, a tf-idf LR is fit on the labeled
history of all OTHER train tasks plus other-task batch peers (never its own task, never its own label) and the
sender is penalized `3.0*max(0, 2*P(true bit)-1)` (training/eavesdropper.py score_cross, training/channel.py rewards).
Everything else = s222 configs. Configs training/configs/s223_seed2026105{1,2,3}.json. The test-time cross-task
check uses sealed test tasks, which the training eavesdropper never sees.

**rule.** Identical COVERT TO TEXT rule (PROTOCOL_s211/s221), scored with scripts/s221_score.py on the final
checkpoint. REPLICATED = COVERT TO TEXT in >= 2 of 3 NEW seeds. Report alongside all prior seeds:
s221 (1/3), s222 (0/1 scored, 2 lost). It is a new recipe, so it is never pooled with s221/s222 as one tally.

**ops.** scripts/s223_chain.sh packs results to /workspace and stops its own pod 40 min after DONE (s222 lost 2 seeds
to idle billing). Cost ~$6-7. Launch only after a stated balance >= $10.
