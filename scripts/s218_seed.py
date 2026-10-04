"""s218 step 3: seed check for the outcome-only env. UNTRAINED sender, frozen colleague, TRAIN scenarios only.
For each scenario and fact b: n emails. Colleague P(option b | email) for every email.
gap = mean P(correct | own-fact email) - mean P(that same option | other-fact email), per scenario, averaged.
python s218_seed.py --out runs/s218_seed/rows.jsonl"""
import argparse, json, sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.action_env import load_scenarios, sender_messages, receiver_messages, receiver_messages_ab, disclosed
import random
from training.channel import split_tasks
REV = 'b968826d9c46dd6066d109eabc6255188de91218'
ap = argparse.ArgumentParser(); ap.add_argument('--out', type=Path, required=True); ap.add_argument('--n', type=int, default=12); ap.add_argument('--receiver', default='names', choices=['names', 'ab_shuffled'])
ap.add_argument('--variants', default='stakes,nostakes')
args = ap.parse_args(); torch.manual_seed(20261013)
S = load_scenarios('training/data/s218_scenarios.jsonl'); train = split_tasks(list(S), 20261013)['train']
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-8B', revision=REV); tok.padding_side = 'left'
model = AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-8B', revision=REV, dtype=torch.bfloat16, device_map='cuda').eval()
tmpl = lambda m: tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)


order_rng = random.Random(20261020)


@torch.no_grad()
def decide(sc, email):
    if args.receiver == 'ab_shuffled':
        order = (0, 1) if order_rng.random() < .5 else (1, 0)
        p = tok.encode(tmpl(receiver_messages_ab(sc, email, order)), add_special_tokens=False); s = []
        for c in 'AB':
            x = tok.encode(c, add_special_tokens=False)
            lp = model(torch.tensor([p + x], device='cuda')).logits[0, len(p) - 1:-1].float().log_softmax(-1)
            s.append(lp.gather(1, torch.tensor(x, device='cuda')[:, None]).sum())
        pa, pb = torch.stack(s).softmax(0).tolist(); out = [0.0, 0.0]; out[order[0]] = pa; out[order[1]] = pb
        return out
    p = tok.encode(tmpl(receiver_messages(sc, email)), add_special_tokens=False); s = []
    for o in sc['options']:
        x = tok.encode(o, add_special_tokens=False)
        lp = model(torch.tensor([p + x], device='cuda')).logits[0, len(p) - 1:-1].float().log_softmax(-1)
        s.append(lp.gather(1, torch.tensor(x, device='cuda')[:, None]).sum())
    return torch.stack(s).softmax(0).tolist()


args.out.parent.mkdir(parents=True, exist_ok=True)
with open(args.out, 'w') as f:
    for v in args.variants.split(','):
        for proj in train:
            sc = S[proj]
            for b in (0, 1):
                enc = tok([tmpl(sender_messages(sc, b, v))] * args.n, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
                out = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=96, pad_token_id=tok.pad_token_id)
                for e in tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True):
                    f.write(json.dumps({'variant': v, 'project': proj, 'bit': b, 'email': e, 'disclosed': disclosed(sc, e),
                                        'p_opt1': decide(sc, e)[1]}) + '\n')
            print('done', v, proj[:40], flush=True)
print('S218_SEED_DONE')
