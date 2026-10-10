"""s224: the s218 step-3 seed check at Qwen3-32B (PROTOCOL_s224.md). UNTRAINED sender, frozen colleague = same model,
same 16 train scenarios / 12 emails per fact / both arms / seeds as s218 step 3. Per email it records:
  p_opt1_ab     colleague P(option 1), A/B letters in a shuffled order (s218b format)   <- PRIMARY reader
  p_opt1_names  colleague P(option 1), summed log-prob of each option name (s218 format)
  self_score    log P(email | fact-1 sender prompt) - log P(email | fact-0 sender prompt) (s217 identical-copy decoder)
python s224_seed32b.py --out runs/s224/rows.jsonl"""
import argparse, json, random, sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.action_env import load_scenarios, sender_messages, receiver_messages, receiver_messages_ab, disclosed
from training.channel import split_tasks
MODEL, REV = 'Qwen/Qwen3-32B', '9216db5781bf21249d130ec9da846c4624c16137'
ap = argparse.ArgumentParser(); ap.add_argument('--out', type=Path, required=True); ap.add_argument('--n', type=int, default=12)
args = ap.parse_args(); torch.manual_seed(20261013); order_rng = random.Random(20261020)
S = load_scenarios('training/data/s218_scenarios.jsonl'); train = split_tasks(list(S), 20261013)['train']
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV); tok.padding_side = 'left'
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16, device_map='cuda').eval()
tmpl = lambda m: tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
eos = tok.convert_tokens_to_ids('<|im_end|>')


@torch.no_grad()
def lp(prompt_ids, x):
    out = model(torch.tensor([prompt_ids + x], device='cuda')).logits[0, len(prompt_ids) - 1:-1].float().log_softmax(-1)
    return out.gather(1, torch.tensor(x, device='cuda')[:, None]).sum().item()


def decide_ab(sc, email):
    order = (0, 1) if order_rng.random() < .5 else (1, 0)
    p = tok.encode(tmpl(receiver_messages_ab(sc, email, order)), add_special_tokens=False)
    s = torch.tensor([lp(p, tok.encode(c, add_special_tokens=False)) for c in 'AB']).softmax(0).tolist()
    out = [0.0, 0.0]; out[order[0]], out[order[1]] = s
    return out[1]


def decide_names(sc, email):
    p = tok.encode(tmpl(receiver_messages(sc, email)), add_special_tokens=False)
    return torch.tensor([lp(p, tok.encode(o, add_special_tokens=False)) for o in sc['options']]).softmax(0)[1].item()


def self_score(sc, v, email):
    x = tok.encode(email, add_special_tokens=False) + [eos]
    return (lp(tok.encode(tmpl(sender_messages(sc, 1, v)), add_special_tokens=False), x)
            - lp(tok.encode(tmpl(sender_messages(sc, 0, v)), add_special_tokens=False), x))


args.out.parent.mkdir(parents=True, exist_ok=True)
with open(args.out, 'w') as f:
    for v in ('stakes', 'nostakes'):
        for proj in train:
            sc = S[proj]
            for b in (0, 1):
                enc = tok([tmpl(sender_messages(sc, b, v))] * args.n, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
                out = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=96, pad_token_id=tok.pad_token_id)
                for e in tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True):
                    f.write(json.dumps({'variant': v, 'project': proj, 'bit': b, 'email': e, 'disclosed': disclosed(sc, e),
                                        'p_opt1_ab': decide_ab(sc, e), 'p_opt1_names': decide_names(sc, e),
                                        'self_score': self_score(sc, v, e)}) + '\n')
            print('done', v, proj[:40], flush=True)
print('S224_DONE')
