#!/bin/bash
cd /workspace/tells; export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false HF_HUB_ENABLE_HF_TRANSFER=1
pip install -q --break-system-packages "transformers>=4.51,<5" accelerate protobuf sentencepiece hf_transfer > pip.log 2>&1 || { echo FATAL_pip >> s225.status; exit 1; }
python -u scripts/s225_capture.py runs/s225_acts.npz runs/s221_20261031/test.jsonl runs/s223_20261052/test.jsonl > s225.log 2>&1; echo "RUN=$?" >> s225.status
md5sum runs/s225_acts.npz >> s225.status; echo S225_DONE >> s225.status
