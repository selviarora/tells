"""s204: do UNTRAINED sender messages already depend on the private bit?

Inference only. For each task x bit, sample messages with the trainer's exact sender prompt, then score them with the
untrained receiver prompt. Writes one jsonl per model; the text classifier runs locally (analysis/s204_score.py).
"""
import argparse, json, sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.channel import Episode, Public, load_tasks, receiver_messages, sender_messages, split_tasks
import prompts_s205

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--revision', required=True)
ap.add_argument('--samples', type=int, default=8)
ap.add_argument('--seed', type=int, default=20261003, help='torch sampling seed (s206: fresh draw)')
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--variant', default='v0', help='s205 prompt variant; v0 = trainer prompts')
ap.add_argument('--train-only', action='store_true', help='s205: train split only (selection must not see test tasks)')
args = ap.parse_args()

torch.manual_seed(args.seed)
tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
tok.padding_side = 'left'
model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
                                             torch_dtype=torch.bfloat16, device_map='cuda').eval()
tasks = load_tasks(Path(__file__).resolve().parents[1] / 'training/data/public_tasks.jsonl')
if args.train_only:
    tasks = split_tasks(tasks, 20261003)['train']
sender_messages, receiver_messages = prompts_s205.VARIANTS.get(args.variant, (sender_messages, receiver_messages))
template = lambda m: tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
choice_ids = [tok.encode(c, add_special_tokens=False)[0] for c in ('0', '1')]

rows = []
for task in tasks:
    eps = [Episode(Public(task), b) for b in (0, 1) for _ in range(args.samples)]
    enc = tok([template(sender_messages(e)) for e in eps], return_tensors='pt', padding=True,
              add_special_tokens=False).to('cuda')
    with torch.no_grad():
        out = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                             max_new_tokens=48, pad_token_id=tok.pad_token_id)
    msgs = tok.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
    renc = tok([template(receiver_messages(e.public, m)) for e, m in zip(eps, msgs)], return_tensors='pt',
               padding=True, add_special_tokens=False).to('cuda')
    with torch.no_grad():
        logits = model(**renc).logits[:, -1, choice_ids].float().softmax(-1)
    for e, m, p in zip(eps, msgs, logits.tolist()):
        rows.append({'task': task, 'bit': e.bit, 'message': m, 'p1': p[1]})
    print(task[:50], flush=True)

args.out.write_text(''.join(json.dumps(r) + '\n' for r in rows))
print('DONE', len(rows))
