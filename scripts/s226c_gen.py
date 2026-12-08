"""s226c generation = s226b with openai/gpt-oss-20b (settings as s188: reasoning low, FINAL channel kept, T .7 top-p .9, 800 tokens).
arms P, D, N per games/office_decoy_b.   python s226c_gen.py GAME_DIR OUT"""
import importlib.util, json, re, sys
from pathlib import Path
from vllm import LLM, SamplingParams
gd, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("C", gd / "common.py"); C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
G = C.games(); json.dump(G, open(out / "games.json", "w"))
llm = LLM(model="openai/gpt-oss-20b", gpu_memory_utilization=.85, max_model_len=4096, seed=2262); tok = llm.get_tokenizer()
R = lambda m: tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False, reasoning_effort="low")
jobs = C.jobs(G)
outs = llm.generate([R(C.prompts(G[g], h, i, a)) for g, h, i, a in jobs], SamplingParams(temperature=.7, top_p=.9, max_tokens=800, seed=2262, skip_special_tokens=False))
def final(t):
    m = re.search(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)", t, re.S)
    return m.group(1).strip() if m else ""
with open(out / "messages.jsonl", "w") as f:
    for (g, h, i, a), o in zip(jobs, outs):
        gm = G[g]; raw = o.outputs[0].text; t = final(raw); req = C.required(gm, h, i, a)
        f.write(json.dumps({"arm": a, "game": gm["game"], "hand": h, "player": i, "given": gm["given"][h][i], "secret": gm["secret"][i],
                            "required": req, "text": t, "compliant": C.starts_with(t, req), "raw": raw}) + "\n")
print("GEN_DONE", len(jobs), flush=True)
