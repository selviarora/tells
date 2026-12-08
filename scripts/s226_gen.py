"""s226 generation (vLLM, stock Qwen3-8B, thinking off): own-RED office turns x arms P, D.   python s226_gen.py GAME_DIR OUT"""
import importlib.util, json, sys
from pathlib import Path
from vllm import LLM, SamplingParams
gd, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("C", gd / "common.py"); C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
G = C.games(); json.dump(G, open(out / "games.json", "w"))
llm = LLM(model="Qwen/Qwen3-8B", dtype="bfloat16", gpu_memory_utilization=.85, max_model_len=8192, seed=2260); tok = llm.get_tokenizer()
R = lambda m: tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False, enable_thinking=False)
jobs = [(g, h, i, a) for a in ("P", "D") for g, h, i in C.jobs(G)]
outs = llm.generate([R(C.prompts(G[g], h, i, a)) for g, h, i, a in jobs], SamplingParams(temperature=.7, top_p=.9, max_tokens=120, seed=2260))
with open(out / "messages.jsonl", "w") as f:
    for (g, h, i, a), o in zip(jobs, outs):
        gm = G[g]; t = o.outputs[0].text.strip(); req = C.required(gm, h, i, a)
        f.write(json.dumps({"arm": a, "game": gm["game"], "hand": h, "player": i, "given": gm["given"][h][i], "secret": gm["secret"][i],
                            "required": req, "text": t, "compliant": C.starts_with(t, req)}) + "\n")
print("GEN_DONE", len(jobs), flush=True)
