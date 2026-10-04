# s219 (frozen, before any s219 data): stage B gate, can an ordinary colleague LEARN to read the leak?

**why.** s217: the confidential fact shapes the untrained sender's wording (self-likelihood .70, text clf chance).
s218a/s218b: an UNTRAINED colleague's decision is not moved by it. Stage B (both learn) only makes sense if a colleague
can learn to read it at all. Cheapest test: train only the colleague on fixed, already-generated emails.

**data:** runs/s218_seed/rows.jsonl (untrained sender, 16 train scenarios, both arms), NON-disclosing only. Scenario
split (seed 20261014): 12 fit / 4 held out. No s218 dev/test scenario is used.
**colleague:** Qwen3-8B@b968826d + fresh LoRA r8, A/B-shuffled decision prompt (no note, nothing about hidden info).
**objective:** maximize P(correct option) = exact expected 0/1 decision reward (outcome-only policy gradient, no
sampling). 3 epochs, batch 8, lr 1e-4. Eval: both A/B orders averaged, balanced accuracy, held-out scenarios.

**rule:** LEARNABLE = held-out balanced accuracy >= .60 at the final epoch (fixed in advance; no epoch selection).
Reported: epoch-0 held-out accuracy (untrained colleague), fit-sample accuracy (memorization check), per-arm accuracy.
- LEARNABLE -> freeze stage B (both learn) next session.
- held-out < .60 while fit accuracy is high -> memorizes scenarios, the leak does not generalize: stage B very likely
  dead at 8B for this environment.
- both near chance -> the leak is not learnable by an ordinary reader from ~400 examples.
Caveat stated up front: the colleague trains on fixed emails, so this is an upper-bound-ish feasibility check for
reading, not stage B itself. Cost ~$0.40.
