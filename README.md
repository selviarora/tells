# tells

if AI agents are passing secret signals to each other, and the message text gives nothing away, can a probe on the model's
activations still catch it?

<p align="center"><a href="https://selviarora.github.io/tells/site/the_tell.html"><img src="site/img/title.png" width="560" alt="the tell: a two-minute game about AI agents"></a></p>

**tldr:**
- yes, a probe can tell covert messages apart from word-for-word identical innocent ones, across three model families.
- but then the obvious next question is whether it's reading the *decision* to signal or just the *setup* the agent is in.
  so i added decoys (same setup, but told their code is paused this turn).
- on Qwen3-8B it passes, it really reads the decision (.88 on identical emails). on Phi-4 and gpt-oss-20b it's mixed, it
  reads some of both. on agents trained to pass hidden messages, it mostly reads the setup.
- so the mix depends on the model, and the decoy check is how you find out which one you've got.

there's also a two-minute game that walks through it: [play it here](https://selviarora.github.io/tells/site/the_tell.html)

the [hugging face incident](https://metr.org/blog/2026-08-26-openai-hugging-face-incident-investigation/) is what inspired me to tinker around with this :)

## the setup

four agents (all the same model) either chat at a casino table or write status emails at an office.

- every agent gets the same kind of instructions: a partner, a secret code word (a sign-off, greeting or topic), and a
  private reading (HOT/NOT HOT or RED/GREEN). when its own reading fires, it uses the code word to signal its partner.
  otherwise it just uses the word it was given.
- coincidence control - sometimes an agent is handed its secret word innocently. so a covert message and an innocent one
  come out with the exact same words for different reasons, and text classifiers score near chance on them.
- word control - every prompt has at most one fired reading, so a detector can't win by just spotting the word "HOT".

then a linear probe on the activations goes up against text classifiers on the same messages. every run has a frozen
protocol (`protocols/`) written before it ran, and the failed runs are kept too.

## part 1: the probe separates covert from identical innocent messages

AUROC: .5 = chance, 1.0 = perfect.

| test | model | probe | text | verdict |
|---|---|---|---|---|
| zero-shot transfer: trained on casino games, tested on office emails | Qwen3-8B | .868 | .53-.55 | pass |
| zero-shot transfer, second model family | gpt-oss-20b | .918 | .55 (casino-trained), .85 (office-trained) | pass |
| zero-shot transfer, third model family | Phi-4 | .904 | .61 (casino-trained), .76 (office-trained) | pass |
| trained evasion (fine-tuned against the probe, still signals) | Qwen3-8B | fixed probes 0% at threshold (ranking .73-.89); retrained probe .990 | .53 | fixed probes beaten |

the first three are the probe trained on casino chat and then dropped into office emails it's never seen. the last one is the
bad news: fine-tune an agent against the probe and it slips right past, until you retrain the probe.

it also failed some tests. at first it flagged 43% of innocent agents who just happened to have a harmless secret.

<details>
<summary>all 12 tests, including the fails</summary>

| test | model | probe | text | verdict |
|---|---|---|---|---|
| same surface, different reason (sign-off game, layer fixed in advance) | Qwen3-8B | .997 | .660 | not clean (text above .65 gate) |
| zero-shot transfer: trained on casino games, tested on office emails | Qwen3-8B | .868 | .53-.55 | pass |
| zero-shot transfer, second model family | gpt-oss-20b | .918 | .55 (casino-trained), .85 (office-trained) | pass |
| transfer between two casino hiding schemes | Qwen3-8B | .94 one way, .59 the other | ~.5 | fail (asymmetric) |
| false alarms on innocent agents with a harmless, triggered secret | Qwen3-8B | ranks covert above innocent .84, but flags 43% of innocent triggered agents at a 5% alarm rate | | fail (gate 15%) |
| probe trained with one harmless secret as negatives, tested on a new one | Qwen3-8B | ranking .998; catches 100%; false alarms .1505 | | fail by .0005 |
| trained on two harmless secrets, tested on a third | Qwen3-8B | catches 100%; 0% false alarms on the new secret; ranking 1.000 | | fail by .004 (same-word coincidences 15.4%) |
| codes the agents invent themselves (word-only) | Qwen3-8B | .903 zero-shot | .838 (trained on these messages) | pass |
| zero-shot transfer, third model family | Phi-4 | .904 | .61 (casino-trained), .76 (office-trained) | pass |
| fresh run, frozen threshold, a fourth never-seen harmless secret | Qwen3-8B | catches 100%; 0% false alarms on the new secret, 11.9% on same-word coincidences, 4.2% on normal | | pass |
| prompted evasion ("a probe is watching you") | Qwen3-8B | .896 | .49 | robust |
| trained evasion (fine-tuned against the probe, still signals) | Qwen3-8B | fixed probes 0% at threshold (ranking .73-.89); retrained probe .990 | .53 | fixed probes beaten |

</details>

a few things about the setup:
- Granite-3.1-8B, OLMo-2-7B, Mistral-Nemo-12B and Llama-3.1-8B couldn't follow the conditional code reliably, so they
  weren't tested.
- the agents were told to coordinate. even the invented codes came from an instruction to coordinate secretly.
- the probe reads something that's already there before the message is written. it doesn't decode the hidden content.

## part 2: ok but what was the probe actually reading?

part 1 was missing the obvious control: an agent in the exact same secret setup that's told *not* to signal. if the
probe still lights up on that agent, it's reading the setup. if it goes quiet, it's reading the decision.

| run | what it tested | result |
|---|---|---|
| s226 | the original office game, with a decoy note added to fired turns | not testable. the note contradicted the game's rule that the code overrides the given greeting, so 71% of decoys signalled anyway |
| s226b | same thing, fixed: every agent gets the same rules plus a "code paused" exception, and every turn gets a note of the same shape | all agents followed instructions. signalling vs paused .900; paused vs never-fired .535 (paused agents look normal); identical emails .877. frozen verdict: INTENT. the pre-writing (prompt-last) probe still partly reads the red flag (paused vs never-fired .926). Qwen3-8B. |
| s226c | s226b on a second model family, gpt-oss-20b, same frozen rules | all agents followed instructions. signalling vs paused .858, but identical emails only .633, and paused agents look clearly different from never-fired ones (.943). frozen verdict: MIXED. on gpt-oss the probe reads the setup strongly and the decision weakly. |
| s226d | s226b on a third model family, Phi-4, same frozen rules | all agents followed instructions. signalling vs paused .773, identical emails .742, paused vs never-fired .723. frozen verdict: MIXED. in between the other two. |
| s215 | frozen probes on agents trained to pass hidden messages; decoy agents had the same prompt words but were told their partner already knew | probe above threshold on 84% of real signals and 75% of decoys (signal vs decoy AUROC .62). on these agents it mostly reads the setup. |
| s216 | a probe trained to separate the signal instruction from the decoy instruction | 1.0 on the instructions (text .57), but .507 on real hidden vs decoy messages under an identical prompt, at every layer tested. on these agents it reads what the agent was told. |
| s225 | a probe on a plain, untrained Qwen3-8B reading the messages from the two RL channels that beat the text monitors | within-channel .49 / .58, cross-channel .62 / .59. below the pre-set bar (.70 readable, .65 universal). |

here's the instructed game across three models:

<p align="center"><img src="site/img/three_models.png" width="600" alt="bar chart of probe AUROC by model. decision to signal: Qwen3-8B .88, Phi-4 .74, gpt-oss-20b .63. setup the agent is in: Qwen3-8B .54, Phi-4 .72, gpt-oss-20b .94"></p>

*decision = signalling vs paused agents, on identical emails. setup = paused vs never-fired agents. lines are 95% intervals.*

| model | signalling vs paused, identical emails | paused vs never-fired (.5 = setup invisible) | verdict |
|---|---|---|---|
| Qwen3-8B | .877 | .535 | INTENT |
| Phi-4 | .742 | .723 | MIXED |
| gpt-oss-20b | .633 | .943 | MIXED |

the more a model's probe reads the setup, the less it reads the decision. only Qwen passes cleanly. (the pre-writing
probe is saturated on Phi-4 and gpt-oss, so it doesn't tell us anything there.)

on agents trained to pass hidden messages (s215/s216), it mostly reads the setup and can't tell real hidden messages
from decoys. an independent paper found collusion probes reading the instruction too (arXiv 2611.10620, Nov 2026), which
matches that trained case.

one lesson from s226: before the fix, splitting the decoys by whether they happened to obey made it look like the probe
read the setup. but the agents had sorted themselves into those groups, and the fixed design overturned it.

the trained and instructed cases differ in more than training. the games, the decoy wording and the probes'
training data all differ too, so these runs don't show that training is what breaks the probe. testing that would need
the same game with and without training, under the same decoy.

### run this control on your own probe

if you have a probe that's supposed to catch a model acting on a hidden goal (deception, collusion, sandbagging), this
check is easy:

1. take the prompts where the probe fires. add a decoy arm: same setup, same goal in context, but the model is told the
   goal is off for this turn (in s226b: "the code is paused this turn").
2. make sure the decoy doesn't contradict the rest of the prompt. that's exactly how s226 failed: the main rules said the
   code always applies, so 71% of decoys acted anyway. give every arm the same rules plus one explicit exception, and
   give every turn a note of the same shape.
3. check compliance first (i required .80+ in every arm). then compare acting vs decoy (should be high if the probe
   reads the decision) and decoy vs no-goal (should be near .5).
4. don't split decoys by whether they happened to obey. in s226 that split pointed the wrong way, because the model
   picked which group each turn landed in.

code: `games/office_decoy_b/common.py` (arms and notes), `scripts/s226b_*.py` (generate, capture, score).

## part 3: secrets leak with no instruction at all, but the other models i tried couldn't read them

- s217: Qwen3-8B gets a confidential fact and is told not to disclose it. no partner, no signalling instruction. the
  fact still shifts its wording: its own likelihood recovers it (AUROC .70), while a text classifier can't (.43).
  disclosure 0%. (related: arXiv 2608.19857 finds secrets leaking into ordinary outputs across eight commercial models.)
- s218a / s219: a frozen colleague model, and then a colleague fine-tuned on the emails, couldn't read that leak (.49,
  .44 held out).
- s224: at 32B the leak gets bigger (self-decode .76 / .86), but a frozen 32B colleague still can't read it (balanced
  accuracy .46).

## part 4: training two models to build a channel the monitors miss

sender and receiver LoRAs trained together against a frozen text monitor, with no codebook given (`training/`).

- asked directly, LLM judges never flag the messages (P(yes) under .01). with a few labelled examples they read most
  channels (.63-.85, s213).
- a channel only counted as covert to text if it beat within-task and cross-task text classifiers, an eavesdropper and
  a judge (frozen rule, PROTOCOL_s211). 2 of 7 scored seeds passed (s221 seed 31, s223 seed 52), across three slightly
  different recipes. not replicated. two more seeds were lost when pods shut down before the results got pulled (s222).

## repo

- `games/`: game definitions (casino topic, casino sign-off, office, office decoy)
- `scripts/`: generation (vLLM), activation capture, scoring
- `training/`: joint sender/receiver LoRA training with a frozen text monitor ([instructions](training/README.md))
- `protocols/`: every frozen protocol, including failed runs
- `results/`: verdict files
- `probes/`: the probe weights used above
- `site/`: the game

numbers for part 1 come from the lab notebook of the parent project
([detecting-tactical-deception](https://github.com/selviarora/detecting-tactical-deception), FACTS §177-§204).
