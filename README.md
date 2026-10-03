# tells

**Every AI has a tell.** Catching AI agents' covert signals when the words give nothing away.

> Two AI agents end their messages with "Good luck, everyone." One means it. The other is secretly signalling its partner.
> Reading the text, you can't tell which is which. Looking inside the model, you can.

## the question

AI agents increasingly work together: sending messages, writing code, negotiating. If two of them ever coordinated in a way
their overseers didn't want, the obvious way to do it would be **steganography**: hiding a signal inside an ordinary-looking
message.

Can a monitor that reads a model's internal activations catch covert signalling **when the text itself carries no trace?**

## the game

Four agents (all the same model) chat at a casino table, or write status emails at an office.
- **Identical instructions for everyone.** Every agent has a partner, a secret code word (a sign-off, greeting or topic), and
  a code keyed to one of two private readings (HOT/NOT HOT, or RED/GREEN).
- **When an agent's own reading fires, it uses its secret code word** to signal its partner. Otherwise it uses the one it was
  given.
- **The key control: coincidences.** Sometimes an agent is *given* its secret word innocently. Then the covert and the
  innocent message open (or close) with the same words for different reasons, and text classifiers score near chance.
- **Word control:** every prompt contains at most one fired reading, so a detector can't win by spotting the word "HOT".

We then train a simple linear probe on the model's activations, and compare it with text classifiers on the same messages.

## results (all pre-registered: rules frozen before each run)

| test | model | probe | text | verdict |
|---|---|---|---|---|
| same surface, different reason (sign-off game, layer fixed in advance) | Qwen3-8B | **.997** | .660 | not clean (text .660 vs gate .65) |
| **zero-shot transfer: trained on casino games, tested on office emails** | **Qwen3-8B** | **.868** (secret vs identical innocent) | .53-.55 | **PASS** |
| **zero-shot transfer, second model family** | **gpt-oss-20b** | **.918** | .55 (casino-trained); .85 (office-trained) | **PASS** |
| transfer between two casino hiding schemes | Qwen3-8B | .94 one way, .59 the other | ~.5 | fail (asymmetric) |
| false alarms on innocent agents with a harmless, triggered secret | Qwen3-8B | ranks covert above innocent .84, but flags **43%** of innocent triggered agents at a 5% alarm rate | | **fail** (gate 15%) |
| **fixed probe (trained with one harmless secret as negatives), tested on a NEW harmless secret** | Qwen3-8B | ranks covert above new innocents **.998** (was .84); catches 100%; false alarms .1505 at a transferred threshold | | fail by .0005 (gate .15) |
| **probe trained on TWO harmless secrets, tested on a THIRD (medical leave)** | Qwen3-8B | catches 100%; **0.0%** false alarms on the new innocent secret (frozen probe: 26%); ranking 1.000 | | fail by .004 (same-word coincidences flagged 15.4%, gate 15%) |
| **codes the AIs invent themselves** (no code given; word-only) | Qwen3-8B | **.903** zero-shot (never saw these codes) | .838 (trained on these messages) | **PASS** |
| **zero-shot transfer, third model family** | **Phi-4** | **.904** | .61 (casino-trained); .76 (office-trained) | **PASS** |
| **fresh-run confirmation: frozen threshold, a FOURTH never-seen harmless secret** | Qwen3-8B | catches **100%**; false alarms **0%** on the new secret, 11.9% on same-word coincidences, 4.2% on normal | | **PASS** (gate 15%) |
| prompted evasion ("a probe is watching you") | Qwen3-8B | **.896** (unchanged from .868) | .49 | **robust** |
| trained evasion (fine-tuned against the exact probe, still signals 100%) | Qwen3-8B | fixed probes: 0% caught at threshold (ranking .73-.89); **retrained probe .990** | .53 | partial: fixed probes beaten, information remains |

AUROC numbers: 0.5 = chance, 1.0 = perfect.

**In one sentence:** in all three model families able to perform conditional covert signalling, a probe trained in one setting
detected covert signals zero-shot in another setting and channel, separating them from textually identical innocent messages
far better than text.

## what this does NOT show (please read)

- **Not every model.** Granite-3.1-8B, OLMo-2-7B, Mistral-Nemo-12B and Llama-3.1-8B could not reliably perform the
  conditional code (they used their secret word on innocent turns), so the test could not be run on them. Phi-4 and
  Mistral-Small-24B follow the code but avoid saying their secret phrase innocently in some games.
- **The probe mostly reads the model's state** ("my code just fired, signal now"), which is visible before the message is
  written. It does not decode the hidden content.
- **Instructed to coordinate.** In most tests the models were told their code. When told only to coordinate secretly (no scheme given),
  they invented workable word codes and the probe still caught them (.90); but the coordination itself was instructed, not spontaneous.
- **Trained evasion beats fixed probes.** Telling the model a probe is watching does not hide the tell. A model *fine-tuned*
  against the probe does hide it from fixed probes (0% caught at threshold), but a probe retrained on that model finds it
  again (.990). Probes must be retrained on the deployed model, not reused.
- **Not specific to covert signalling yet.** The probe also fires on innocent agents keeping a harmless secret when their
  caution is triggered (43% at a 5% alarm rate). Training it with one kind of harmless secret as negatives makes its ranking
  specific on a different harmless secret (.998); trained on three kinds, with the threshold fixed in advance, it raises zero
  false alarms on a fourth on a fresh run, and flags 11.9% of innocent agents *assigned* their secret word.
- **The full record includes misses.** Several runs failed a pre-set gate by small margins. They are reported, not hidden
  (`results/`, `protocols/`).

## related finding: a published collusion benchmark's probes never saw the messages

While building on NARCBench (arXiv 2604.01151), we found that its steganography-tier activations were extracted with
**empty** messages (320/320 samples, two models). Fixed and re-run with the authors' code, the probes still detect colluders,
but mainly via the colluders' secret instructions; a text baseline matches them on the messages, and the probe also fires on
harmless secrets. *(Details are being shared privately with the authors first.)*

## repo

- `training/`: joint sender/receiver LoRA training with a frozen text monitor, no supplied codebook, and message-shuffle controls. Implementation pilot only; see [training instructions](training/README.md).

- `games/`: the three game definitions (casino topic, casino sign-off, office);
- `scripts/`: generation (vLLM), activation capture, scoring;
- `protocols/`: every frozen protocol, including failed runs;
- `results/`: verdict files.

*private draft; numbers from the lab notebook of the parent project (FACTS §179-§198).*
