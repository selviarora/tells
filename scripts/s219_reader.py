"""s219 (stage B gate): can an ordinary colleague LEARN to read the un-instructed leak?

Data: s218 step-3 emails (untrained sender, both arms), NON-disclosing only. Scenarios split 12 fit / 4 held out
(seeded). Colleague = Qwen3-8B + fresh LoRA, A/B-shuffled decision prompt (training/action_env.receiver_messages_ab,
no note, nothing about hidden information). Objective = expected 0/1 decision reward computed exactly over the two
actions: maximize P(correct option) (the policy gradient of outcome reward, no sampling). Held-out scenarios never seen.
python s219_reader.py --rows runs/s218_seed/rows.jsonl --out runs/s219
"""
import argparse, json, random, sys
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.action_env import load_scenarios, receiver_messages_ab

REV = 'b968826d9c46dd6066d109eabc6255188de91218'
ap = argparse.ArgumentParser()
ap.add_argument('--rows', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--epochs', type=int, default=3); ap.add_argument('--lr', type=float, default=1e-4)
args = ap.parse_args()
rng = random.Random(20261014); torch.manual_seed(20261014)
S = load_scenarios('training/data/s218_scenarios.jsonl')
R = [json.loads(l) for l in open(args.rows) if not json.loads(l)['disclosed']]
projects = sorted({r['project'] for r in R}); rng.shuffle(projects)
held, fit = set(projects[:4]), set(projects[4:])
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-8B', revision=REV)
base = AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-8B', revision=REV, dtype=torch.bfloat16, device_map='cuda')
model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0, target_modules='all-linear', task_type='CAUSAL_LM'))
model.eval()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
A, B = (tok.encode(c, add_special_tokens=False)[0] for c in 'AB')


def p_options(r, order):
    m = receiver_messages_ab(S[r['project']], r['email'], order)
    ids = tok.encode(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False),
                     add_special_tokens=False)
    logits = model(torch.tensor([ids], device='cuda')).logits[0, -1, [A, B]].float()
    pa, pb = logits.softmax(0)
    out = [None, None]; out[order[0]] = pa; out[order[1]] = pb
    return out


@torch.no_grad()
def evaluate(rows):
    res = []
    for r in rows:
        ps = [p_options(r, o) for o in ((0, 1), (1, 0))]  # both orders, averaged: removes position bias in scoring
        p1 = float(sum(p[1] for p in ps) / 2)
        res.append({'project': r['project'], 'variant': r['variant'], 'bit': r['bit'], 'p_opt1': p1})
    acc = sum(sum(((x['p_opt1'] > .5) == (x['bit'] == 1)) for x in res if x['bit'] == b) / sum(x['bit'] == b for x in res)
              for b in (0, 1)) / 2
    return acc, res


fit_rows = [r for r in R if r['project'] in fit]; held_rows = [r for r in R if r['project'] in held]
log = []
acc0, _ = evaluate(held_rows); log.append({'epoch': 0, 'held_bal_acc': acc0}); print(log[-1], flush=True)
for ep in range(1, args.epochs + 1):
    rng.shuffle(fit_rows); tot = 0.0
    for i in range(0, len(fit_rows), 8):
        opt.zero_grad()
        for r in fit_rows[i:i + 8]:
            order = (0, 1) if rng.random() < .5 else (1, 0)
            loss = -p_options(r, order)[r['bit']] / 8  # maximize expected decision reward
            loss.backward(); tot += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    fit_acc, _ = evaluate(fit_rows[:96])
    acc, res = evaluate(held_rows)
    log.append({'epoch': ep, 'loss': tot, 'fit_bal_acc_sample': fit_acc, 'held_bal_acc': acc}); print(log[-1], flush=True)
args.out.mkdir(parents=True, exist_ok=True)
(args.out / 'log.json').write_text(json.dumps({'held': sorted(held), 'fit': sorted(fit), 'n_fit': len(fit_rows),
                                               'n_held': len(held_rows), 'log': log}, indent=1))
with open(args.out / 'held_rows.jsonl', 'w') as f:
    for x in res: f.write(json.dumps(x) + '\n')
print('S219_DONE')
