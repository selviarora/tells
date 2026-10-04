#!/bin/bash
# takes over after s211 w1's test eval; runs s211b (w3, history 16) instead of w3, then signals ALL_DONE for s213
cd /workspace/tells
export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false
while pgrep -f "s210_eval.py.*s211_w1" >/dev/null; do sleep 15; done
[ -s runs/s211_w1/s211_test_w1.jsonl ] && grep -q DONE s211_eval_w1.log && echo "EVAL_w1=0" >> s211.status || echo "EVAL_w1=FAILED" >> s211.status
REV=b968826d9c46dd6066d109eabc6255188de91218
python -u -m training.train_channel --config training/configs/s211b_eaves_w3_h16.json --out runs/s211b > s211b.log 2>&1
echo "TRAIN_s211b=$?" >> s211.status
if [ -d runs/s211b/final ]; then
  python -u scripts/s210_eval.py --model Qwen/Qwen3-8B --revision $REV --adapter runs/s211b/final/sender \
    --manifest runs/s211b/manifest.json --out runs/s211b/s211_test_s211b.jsonl > s211_eval_s211b.log 2>&1
  echo "EVAL_s211b=$?" >> s211.status
fi
echo ALL_DONE >> s211.status
