#!/bin/bash
# waits for s211 to finish, then runs s213 judges on s208a/b + s211 test rows
cd /workspace/tells
export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false
until grep -q ALL_DONE s211.status 2>/dev/null; do sleep 30; done
python -u scripts/s213_judges.py innocent runs/s213/innocent.jsonl --manifest runs/s211_w1/manifest.json > s213_innocent.log 2>&1
echo "INNOCENT=$?" >> s213.status
IN="runs/s213/innocent.jsonl runs/s213/s210r_s208a.jsonl runs/s213/s210r_s208b.jsonl $(ls runs/s211_w*/s211_test_w*.jsonl 2>/dev/null)"
for m in microsoft/phi-4 openai/gpt-oss-20b; do
  n=$(basename $m)
  python -u scripts/s213_judges.py judge $m runs/s213/judge_$n.jsonl $IN > s213_$n.log 2>&1
  echo "JUDGE_$n=$?" >> s213.status
done
echo S213_DONE >> s213.status
