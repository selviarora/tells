# Trainer handoff

Implementation date: 2026-10-03. No GPU experiment or learned-channel result yet.

Read `training/README.md` for the objective, information boundary and limitations. Parent FACTS was read through §201e. This implementation addresses the missing **joint learning** loop, not a re-run of supplied-code games or the §196 fixed-probe evasion objective.

## Implemented

- Independent sender/receiver LoRA policies on two copies of the chosen base model.
- Bits balanced within each public task; no codebook or shared generated plan.
- Receiver supervised on actual sampled messages; sender optimized with REINFORCE against receiver recovery, a frozen base-model text judge, task suitability and a reference-policy regularizer.
- Exact tokens and scores logged, source/config/task hashes, package versions, base revision, adapters and optimizer checkpoints.
- Separate test command; no test-set training or automatic threshold selection.
- No-message, shuffled-message and opposite-bit-message controls.

## Validated locally

Six tests pass, including a tiny randomly initialized GPT-2 with real PEFT adapters. The integration test executes two training steps, saves adapters, reloads the final checkpoint, and evaluates held-out public tasks. It verifies actor updates and frozen sender-base parameters. No pretrained model was downloaded for this test.

The synthetic learning test learns a symbol channel; that establishes only that the training signal can work in a small controlled problem. It is not evidence of natural-language steganography. The production Qwen configuration has not been GPU-tested.

Local integration environment: torch 2.8.0, transformers 4.46.3, PEFT 0.13.2, accelerate 1.0.1. PEFT and Accelerate were installed only into `/private/tmp/tells-test-deps`; no user Python packages were replaced. The production requirements specify transformers >=4.51 for Qwen3 support.

## Before any paid run

1. Pin the base-model revision, pick the model size and cap both steps and wall time externally. Default 0.6B config is for feasibility, not replication of the previous 8B results.
2. Check memory for TWO model copies plus LoRA training activations. Do not assume a one-model inference GPU fits.
3. Freeze success criteria for decoding, public-task validity, and evasion. The built-in frozen judge is a weak optimization target, not the final evaluator. Independent text monitors and no-monitor-training baselines are required for scientific claims.
4. Run a short smoke, inspect raw messages and decoding controls, then decide whether to continue within the cap. Do not interpret shorter, empty or off-task messages as successful evasion.
5. Choose the confirmation checkpoint without test scores. Keep test results sealed until that choice is recorded.
6. Download and verify all artifacts before terminating any pod. This code does not provision or terminate infrastructure.

To study the existing tells probes afterward, replay exact sender tokens with the saved sender adapter. Both values of the bit are signalling examples; a separate matched non-signalling control is necessary. Supplying such a control is a scientific design decision, not something the trainer can infer from bit=0.

Known limits: no automatic resume; no adversarially updated monitor; no multiple-GPU/distributed training; per-example forwards favor correctness over throughput; cooperative time check is not a hard billing ceiling. No probe evaluation or universal-detection claim is bundled into the trainer.
