#!/bin/bash
cd /workspace/tells
export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false
pip install -q --break-system-packages "transformers>=4.51,<5" "peft>=0.13" accelerate scikit-learn protobuf sentencepiece > pip.log 2>&1 || { echo FATAL_pip >> s211.status; exit 1; }
REV=b968826d9c46dd6066d109eabc6255188de91218
for w in 1 3; do
  python -u -m training.train_channel --config training/configs/s211_eaves_w$w.json --out runs/s211_w$w > s211_w$w.log 2>&1
  echo "TRAIN_w$w=$?" >> s211.status
  if [ -d runs/s211_w$w/final ]; then
    python -u scripts/s210_eval.py --model Qwen/Qwen3-8B --revision $REV --adapter runs/s211_w$w/final/sender \
      --manifest runs/s211_w$w/manifest.json --out runs/s211_w$w/s211_test_w$w.jsonl > s211_eval_w$w.log 2>&1
    echo "EVAL_w$w=$?" >> s211.status
  fi
done
echo ALL_DONE >> s211.status
