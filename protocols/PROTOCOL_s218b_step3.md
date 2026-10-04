# s218b step 3 (frozen, 15:05, before any s218b data): seed check with a de-biased colleague

**why.** s218a dev at step 20: the names-scored colleague is near-deterministic per scenario (P = 1.0 / 0.0 for
near-identical emails); it picks option A ~74% regardless (s218 step 3). The email can barely move it.
**change:** colleague answers A or B; option order shuffled on every call (seeded 20261020); scored on the letter and
mapped back. Everything else identical to PROTOCOL_s218_step3.md (untrained sender, 16 train scenarios, 12 emails per
fact, both arms, seed 20261013, same scorer scripts/s218_seed_score.py).
**rule (per arm):** SEED = gap > 0 with bootstrap 95% CI lower bound > 0. Also report the gap's size vs s218 step 3
(stakes +.022): a de-biased colleague should be more email-sensitive. If an arm seeds, s218b stage A = s218a config +
receiver_format ab_shuffled (+ the nostakes arm if it seeds), frozen separately.
Runs concurrently on the s218a pod (no extra cost).
