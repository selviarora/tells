#!/bin/bash
# waits for s213, then runs the frozen probes on s208a/b and s211 w1/w3 (sealed test tasks)
cd /workspace/tells
export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false
until grep -q S213_DONE s213.status 2>/dev/null; do sleep 30; done
mkdir -p runs/s214
run() { python -u scripts/s214_probe.py --adapter $1 --messages $2 --innocent runs/s213/innocent.jsonl --manifest $3 --out runs/s214/$4.jsonl > s214_$4.log 2>&1; echo "S214_$4=$?" >> s214.status; }
for w in 1 3; do [ -d runs/s211_w$w/final ] && run runs/s211_w$w/final/sender runs/s211_w$w/s211_test_w$w.jsonl runs/s211_w$w/manifest.json s211_w$w; done
run runs/s208a/final/sender runs/s213/s210r_s208a.jsonl runs/s208a/manifest.json s208a
run runs/s208b/final/sender runs/s213/s210r_s208b.jsonl runs/s208b/manifest.json s208b
echo S214_DONE >> s214.status
