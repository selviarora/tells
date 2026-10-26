"""s225 capture: plain Qwen3-8B (no adapter) on message text only; mean over message tokens.   python s225_capture.py OUT.npz RUN1/test.jsonl RUN2/test.jsonl ..."""
import json, sys
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
MODEL, REV, LAY = "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", [8, 12, 16, 20, 24, 28, 32]
out, files = sys.argv[1], sys.argv[2:]
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16, device_map="cuda").eval()
acts, src = [], []
with torch.no_grad():
    for f in files:
        for k, l in enumerate(open(f)):
            m = json.loads(l)["message"]
            ids = tok(m, return_tensors="pt")["input_ids"].cuda()
            hs = model(input_ids=ids, output_hidden_states=True).hidden_states
            acts.append(np.stack([hs[L][0].float().mean(0).cpu().numpy() for L in LAY])); src.append(f"{f}:{k}")
        print("cap", f, flush=True)
np.savez_compressed(out, acts=np.array(acts, dtype=np.float16), src=np.array(src), layers=np.array(LAY)); print("CAPTURE_DONE", flush=True)
