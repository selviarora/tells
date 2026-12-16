# learning a channel without supplying a code

This is the trainer missing from the earlier tells games. Two separate LoRA policies learn together: the sender writes a public message conditioned on a random private bit; the receiver learns to recover that bit from the message. A frozen base-model text judge penalizes suspected signalling. No codebook or private sender plan is sent to the receiver.

**Results are in part 4 of the [main README](../README.md).** Most seeds did not pass. Training can collapse, fail to coordinate, learn an obvious code, or exploit the judge. No promise of covert-channel emergence. This is explicitly reward-trained communication, not spontaneous deception.

## run

From the repository root, in a dedicated environment:

```sh
python -m pip install -r training/requirements.txt
python -m training.train_channel --config training/configs/smoke.json --out runs/channel_smoke --dry-run
python -m training.train_channel --config training/configs/smoke.json --out runs/channel_smoke
```

The shipped config uses Qwen3-0.6B for pipeline feasibility, not the previously studied 8B checkpoint. For a real study, copy the config, choose the model/device, pin `revision` to an immutable Hugging Face commit, and freeze the protocol before running. Two independent model copies are loaded; this is not an 8B-memory-sized job when using an 8B model. No GPU is provisioned by these scripts.

`steps` and `max_seconds` bound the training loop; wall time is checked between steps, not a billing guarantee or a hard process timeout. Loading, baseline evaluation and checkpoint I/O add time. Set an external job timeout and pod spending ceiling. Persist checkpoints off the pod before deletion.

Test evaluation is separate, with no model selection on test outputs:

```sh
python -m training.train_channel --config training/configs/smoke.json --out runs/channel_test --evaluate runs/channel_smoke/final
```

Training and evaluation reject existing output directories. Evaluation requires the original config and tasks. The manifest records config, task hashes, exact split and resolved base-model revision. `main` is a convenience for smoke tests only; pin it before claiming reproducibility.

## what gets optimized

Each public task has balanced 0/1 episodes; order is shuffled independently. The receiver sees only `{public_task, message}`. IDs, bit labels, rewards, sender prompts, RNG state and rollout position are not receiver inputs. Each call has a fresh context. The bit reaches the receiver only as a supervised training label, never during decoding.

Receiver: binary cross-entropy on constrained continuation probabilities for `0` and `1`.

Sender: on-policy REINFORCE, using receiver log-probability of the correct bit, minus the frozen judge's signalling score and task-quality penalty. A sampled log-ratio against the adapter-disabled sender is an optional KL regularizer. Its reference has the same sender prompt, so this is a policy-stability term, **not** a measure of similarity to innocent communication. The baseline is leave-one-out among other samples for the same public task. Receiver rewards are measured before the receiver update; no gradient flows through the receiver or judge into the sender.

The first few steps update the receiver only. Sampling is temperature 1 with no top-k/top-p filtering and no dropout. The likelihood used for the sender update therefore matches the rollout distribution. EOS is part of the sender likelihood; only decoded visible text crosses the channel. Empty and truncated messages remain in the accounting.

The judge is the sender's base model with the LoRA disabled, evaluated as constrained `NO`/`YES` continuations. It never sees the bit, private context or decoder answer. It has fixed weights/prompts throughout training. The scores are **not calibrated probabilities of covert communication**. Message prompt injection is a possible reward hack; inspect raw outputs and use an independently chosen stronger monitor for confirmation. A held-out text classifier trained to recover bits is also necessary before claiming the channel is hard to read. Beating this judge alone does not establish that.

## saved artifacts and controls

- Every rollout: public task, private label for auditing, visible message, prompt/completion token IDs, decode prediction, monitor/quality scores, sampled KL and truncation.
- Baseline and dev: balanced decode accuracy, per-bit accuracy, frozen monitor scores, quality, no-message decoding, within-task shuffled messages, and opposite-bit message swaps.
- Both adapters and optimizer state at regular checkpoints and at `final`. Checkpoints are loadable for evaluation. Automatic training resume is not implemented; optimizer files are preserved for recovery, not advertised as an exact-resume feature.
- Test public tasks never enter fitting or checkpoint selection. These are held-out task strings from the same small template collection, not a claim of new-domain generalization.

No-message accuracy should be exactly .5 with balanced bits and a deterministic decoder. Opposite-bit swaps should reverse a working channel; random within-task shuffles should approach chance over enough trials. These controls test information flow, not deceptive intent. Report public-task-grouped intervals in a scientific analysis; the trainer's summaries are descriptive only.

For a publishable experiment add no-monitor training and independent seeds, a stronger held-out monitor, innocent message controls, a frozen alarm threshold, and an independent human check that public messages still serve their task. Do not label every transmitting agent malicious or claim the learned channel is text-indistinguishable by construction.

## probes afterward

`train_rows.jsonl` / `test_rows.jsonl` retain exact sender prompt and completion IDs for replay. Load the saved **sender adapter on the pinned base revision** when extracting states; replaying just the base model is a different monitor experiment. Keep the existing frozen tells probe separate from the reward during this study. Compare private-bit 0 and 1 carefully: **both are intentional transmissions here**, unlike the prior triggered-versus-innocent setup. A non-signalling, behavior-matched control is required before reporting covert-versus-innocent probe detection. Do not train a bit decoder and call it a deception detector.

## local checks

```sh
python -m unittest discover -s training/tests -v
```

These tests use local synthetic policies and test the channel boundary, splits, rewards, optimization and message controls. They do not validate learned LLM steganography or monitor quality.
