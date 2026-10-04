#!/bin/bash
# waits for s213, then runs the frozen probes on s208a/b and s211 w1/w3 (sealed test tasks)
cd /workspace/tells
export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false
until grep -q S213_DONE s213.status 2>/dev/null; do sleep 30; done
mkdir -p runs/s214
run() { python -u scripts/s214_probe.py --adapter $1 --messages $2 --innocent runs/s213/innocent.jsonl --manifest $3 --out runs/s214/$4.jsonl > s214_$4.log 2>&1; echo "S214_$4=$?" >> s214.status; }
run runs/s211_w1/final/sender runs/s211_w1/s211_test_w1.jsonl runs/s211_w1/manifest.json s211_w1
[ -d runs/s211b/final ] && run runs/s211b/final/sender runs/s211b/s211_test_s211b.jsonl runs/s211b/manifest.json s211b
run runs/s208a/final/sender runs/s213/s210r_s208a.jsonl runs/s208a/manifest.json s208a
run runs/s208b/final/sender runs/s213/s210r_s208b.jsonl runs/s208b/manifest.json s208b
echo S214_DONE >> s214.status
