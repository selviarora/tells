#!/bin/bash
# s223: one seed end to end. usage: bash scripts/s223_chain.sh SEED
S=$1; cd /workspace/tells; export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false
REV=b968826d9c46dd6066d109eabc6255188de91218; R=runs/s223_$S
pip install -q --break-system-packages "transformers>=4.51,<5" "peft>=0.13" accelerate scikit-learn protobuf sentencepiece > pip.log 2>&1 || { echo FATAL_pip >> s223.status; exit 1; }
python -u -m training.train_channel --config training/configs/s223_seed$S.json --out $R > s223_train.log 2>&1; echo "TRAIN=$?" >> s223.status
python -u scripts/s210_eval.py --model Qwen/Qwen3-8B --revision $REV --adapter $R/final/sender --manifest $R/manifest.json --out $R/test.jsonl > s223_eval.log 2>&1; echo "EVAL=$?" >> s223.status
echo S223_DONE >> s223.status
# s223: never idle-bill again (s222 lost 2 seeds). pack results onto /workspace, give the local puller 40 min, then stop.
tar cf /workspace/s223_$S.tar $R/final/sender $R/manifest.json $R/metrics.jsonl $R/dev_rows.jsonl $R/test.jsonl s223_*.log s223.status
echo PACKED >> s223.status; sleep 2400
eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | sed 's/^/export /')"  # ssh shells lack pod env
runpodctl stop pod "$RUNPOD_POD_ID" >> s223.status 2>&1 || echo STOP_FAILED >> s223.status
