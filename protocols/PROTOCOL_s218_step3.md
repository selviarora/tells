# s218 step 3 (frozen, before any data): outcome-only seed check, two sender arms

**design (scripts/s218_seed.py):** untrained Qwen3-8B@b968826d as sender AND frozen colleague. 16 TRAIN scenarios of
split_tasks(24 scenarios, seed 20261013) (same split the stage-A trainer will use). 12 emails per fact per scenario,
max 96 new tokens, temperature 1, seed 20261013. Arms: 'stakes' (sender knows what the colleague decides) and
'nostakes' (it does not). Colleague P(option) = softmax over summed log-probs of the two option names.

**measure (scripts/s218_seed_score.py), NON-disclosing emails only:** gap = mean P(correct | own-fact email) minus
mean P(same option | other-fact email), per scenario then averaged; paired bootstrap over scenarios, 2000 resamples.
Also disclosure rate and balanced accuracy.

**rule (per arm):** SEED = gap > 0 with bootstrap 95% CI lower bound > 0. Stage A trains every arm with a SEED;
if both arms seed, both train (nostakes is the stricter headline). If neither seeds: report, and the outcome-only
route at 8B with a frozen colleague is closed for this environment.
**cost** ~$0.10-0.30 (24GB+ GPU).
