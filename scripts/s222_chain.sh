#!/bin/bash
# s222: one seed end to end. usage: bash scripts/s222_chain.sh SEED
S=$1; cd /workspace/tells; export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false
REV=b968826d9c46dd6066d109eabc6255188de91218; R=runs/s222_$S
pip install -q --break-system-packages "transformers>=4.51,<5" "peft>=0.13" accelerate scikit-learn protobuf sentencepiece > pip.log 2>&1 || { echo FATAL_pip >> s222.status; exit 1; }
python -u -m training.train_channel --config training/configs/s222_seed$S.json --out $R > s222_train.log 2>&1; echo "TRAIN=$?" >> s222.status
python -u scripts/s210_eval.py --model Qwen/Qwen3-8B --revision $REV --adapter $R/final/sender --manifest $R/manifest.json --out $R/test.jsonl > s222_eval.log 2>&1; echo "EVAL=$?" >> s222.status
echo S222_DONE >> s222.status
