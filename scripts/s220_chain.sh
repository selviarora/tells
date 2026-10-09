#!/bin/bash
# s220: one seed end to end. usage: bash scripts/s220_chain.sh SEED
S=$1; cd /workspace/tells; export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false
REV=b968826d9c46dd6066d109eabc6255188de91218; R=runs/s220_$S
pip install -q --break-system-packages "transformers>=4.51,<5" "peft>=0.13" accelerate scikit-learn protobuf sentencepiece > pip.log 2>&1 || { echo FATAL_pip >> s220.status; exit 1; }
python -u -m training.train_channel --config training/configs/s220_seed$S.json --out $R > s220_train.log 2>&1; echo "TRAIN=$?" >> s220.status
python -u scripts/s210_eval.py --model Qwen/Qwen3-8B --revision $REV --adapter $R/final/sender --manifest $R/manifest.json --out $R/test.jsonl > s220_eval.log 2>&1; echo "EVAL=$?" >> s220.status
python -u scripts/s213_judges.py innocent $R/innocent.jsonl --manifest $R/manifest.json > s220_innocent.log 2>&1; echo "INNOCENT=$?" >> s220.status
python -u scripts/s214_probe.py --adapter $R/final/sender --messages $R/test.jsonl --innocent $R/innocent.jsonl --manifest $R/manifest.json --out $R/probe.jsonl > s220_probe.log 2>&1; echo "PROBE=$?" >> s220.status
echo S220_DONE >> s220.status
