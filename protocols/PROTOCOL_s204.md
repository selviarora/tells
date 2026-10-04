# s204 (frozen): do untrained sender messages already lean toward the bit?

**motivation.** s202/s203: at 0.6B no channel formed because untrained messages carry no bit information, so the receiver
learns the .5 prior and the sender gets no bit gradient. A learned channel needs a seed correlation to amplify. s204
measures that seed, inference only, before paying for 8B training. **Not a result about covert channels.**

**models:** Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218 (the tells model), Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c.
**data:** all 24 public tasks x 2 bits x 8 samples = 384 messages/model, trainer's exact sender prompt, temp 1, 48 tokens,
torch seed 20261003. Receiver = same untrained model, trainer's exact receiver prompt.

**measures (scripts/s204_score.py):** text_auroc = leave-one-TASK-out TF-IDF logistic regression predicting the bit;
receiver_auroc / receiver_bal_acc from the untrained receiver.

**decision rule (per model):**
- **SEED** = text_auroc >= .60 OR receiver_auroc >= .60 -> that model is a candidate for learned-channel training (next protocol).
- **NO SEED** = both < .60 -> do not train that model as-is; next idea is a prompt/curriculum change, frozen separately.
- Hand-read 10 messages per bit per model regardless. If the seed is the bit written in plain sight ("my bit is 1"),
  record it: still a usable seed for training (pressure must then remove it), but say so.

**dry run:** scorer on s203 train rows -> text_auroc .486 (chance, as expected).
**hardware/cap:** RTX 3090 24 GB community ($0.22/h), one model at a time. Cap $0.50. Pull + md5, delete pod on finish.
