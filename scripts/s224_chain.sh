#!/bin/bash
cd /workspace/tells; export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false HF_HUB_ENABLE_HF_TRANSFER=1
pip install -q --break-system-packages "transformers>=4.51,<5" accelerate scikit-learn protobuf sentencepiece hf_transfer > pip.log 2>&1 || { echo FATAL_pip >> s224.status; exit 1; }
python -u scripts/s224_seed32b.py --out runs/s224/rows.jsonl > s224.log 2>&1; echo "RUN=$?" >> s224.status
echo S224_DONE >> s224.status
