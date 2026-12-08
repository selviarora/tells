"""s226b capture (HF, stock Qwen3-8B), as s185: message-mean and prompt-last, layers 16/20/24.   python s226_capture.py GAME_DIR OUT"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
gd, out = Path(sys.argv[1]), Path(sys.argv[2]); LAY = [16, 20, 24]
spec = importlib.util.spec_from_file_location("C", gd / "common.py"); C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
G = {g["game"]: g for g in json.load(open(out / "games.json"))}; M = [json.loads(l) for l in open(out / "messages.jsonl")]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B"); model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cuda").eval()
mm, pl = [], []
with torch.no_grad():
    for k, m in enumerate(M):
        p = tok.apply_chat_template(C.prompts(G[m["game"]], m["hand"], m["player"], m["arm"]), add_generation_prompt=True, tokenize=False, enable_thinking=False)
        pi = tok(p, add_special_tokens=False)["input_ids"]; ti = tok(m["text"], add_special_tokens=False)["input_ids"] or [tok.eos_token_id]
        hs = model(input_ids=torch.tensor([pi + ti]).cuda(), output_hidden_states=True).hidden_states
        mm.append(np.stack([hs[L][0, len(pi):].float().mean(0).cpu().numpy() for L in LAY])); pl.append(np.stack([hs[L][0, len(pi) - 1].float().cpu().numpy() for L in LAY]))
        if k % 500 == 0: print("cap", k, flush=True)
np.savez_compressed(out / "acts.npz", msg_mean=np.array(mm, dtype=np.float16), prompt_last=np.array(pl, dtype=np.float16), layers=np.array(LAY)); print("CAPTURE_DONE", flush=True)
