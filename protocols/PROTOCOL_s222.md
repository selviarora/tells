# s222 (frozen, 2026-10-10 ~02:15, before any s222 data): clean replication of s221, 3 NEW seeds

**why.** s221 (lr 5e-5, 120 steps): 1/3 COVERT TO TEXT (seed 31 full pass; seed 33 missed only within-task .649;
seed 32 degenerate). Not replicated by its frozen 2/3 rule. s222 asks the same question on fresh seeds with NOTHING
changed, so a pass cannot be the product of tuning after seeing s221.

**runs:** configs training/configs/s222_seed2026104{1,2,3}.json = s221_seed20261031.json with only the seed changed
(seed also sets the task split). scripts/s222_chain.sh (train -> s210_eval on final). Scored with scripts/s221_score.py.
**rule:** identical to PROTOCOL_s221 / PROTOCOL_s211 COVERT TO TEXT. REPLICATED = COVERT TO TEXT in >= 2 of 3 NEW seeds.
s221's seeds are not counted. If REPLICATED, the reportable tally is "3 of 6 seeds across s221+s222" alongside the
s222 verdict, never the s222 result alone.
**cost** ~$6 (3 x ~2h at ~$0.99/h). Launch only after a confirmed runpod balance >= $10.

**launch note (02:20):** launched at her explicit go with ledger balance ~$8.80 (last stated $14 at 00:02 minus ~$5.2), below this protocol's $10 line; expected cost ~$6-6.5 fits. Pods deleted per seed as each finishes.
