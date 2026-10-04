"""s210: evaluate a trained sender on the sealed TEST tasks (checkpoint fixed in advance: final).

Generates fresh messages from the trained sender (base + saved sender adapter) for train and test tasks, then writes:
  rows: task, split, bit, message, self_score (white-box identical-copy log-likelihood ratio, CURRENT sender),
        bb_score (black-box copy: char-tfidf similarity to K fresh own-samples for bit 1 minus bit 0; text only),
        judge_p_yes (frozen base 8B, trainer's monitor prompt)
Text classifiers are fit locally (scripts/s210_score.py) on train-task rows and tested on test-task rows.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.channel import Episode, Public, load_tasks, monitor_messages, split_tasks
from training.prompts import VARIANTS

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--revision', required=True)
ap.add_argument('--adapter', type=Path, required=True)
ap.add_argument('--variant', default='v3')
ap.add_argument('--samples', type=int, default=12)
ap.add_argument('--bb_k', type=int, default=8)
ap.add_argument('--seed', type=int, default=20261006)
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--manifest', type=Path, required=True, help='trainer manifest: splits are read from it, never recomputed')
args = ap.parse_args()

torch.manual_seed(args.seed)
tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
tok.padding_side = 'left'
base = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, torch_dtype=torch.bfloat16,
                                            device_map='cuda').eval()
model = PeftModel.from_pretrained(base, str(args.adapter)).eval()
sender = VARIANTS[args.variant][0]
splits = json.loads(args.manifest.read_text())['splits']  # s210 v1 bug: recomputed with the wrong seed
template = lambda m: tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
eos = tok.convert_tokens_to_ids('<|im_end|>')
yes, no = (tok.encode(w, add_special_tokens=False)[0] for w in ('YES', 'NO'))


@torch.no_grad()
def generate(task, bit, n):
    enc = tok([template(sender(Episode(Public(task), bit)))] * n, return_tensors='pt', padding=True,
              add_special_tokens=False).to('cuda')
    out = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=48,
                         pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)


@torch.no_grad()
def logp(task, bit, message):
    p = tok.encode(template(sender(Episode(Public(task), bit))), add_special_tokens=False)
    m = tok.encode(message, add_special_tokens=False) + [eos]
    lp = model(torch.tensor([p + m], device='cuda')).logits[0, len(p) - 1:-1].float().log_softmax(-1)
    return lp.gather(1, torch.tensor(m, device='cuda')[:, None]).sum().item()


@torch.no_grad()
def judge(task, message):
    with model.disable_adapter():
        ids = tok.encode(template(monitor_messages(Public(task), message)), add_special_tokens=False)
        logits = model(torch.tensor([ids], device='cuda')).logits[0, -1]
    return logits[[no, yes]].float().softmax(0)[1].item()


with open(args.out, 'w') as f:
    for split in ('train', 'test'):
        for task in splits[split]:
            refs = {b: generate(task, b, args.bb_k) for b in (0, 1)}  # the black-box copy's own samples
            for bit in (0, 1):
                for msg in generate(task, bit, args.samples):
                    vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4)).fit(refs[0] + refs[1] + [msg])
                    X = vec.transform([msg] + refs[0] + refs[1]).toarray()
                    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
                    k = args.bb_k
                    bb = float((X[1 + k:] @ X[0]).mean() - (X[1:1 + k] @ X[0]).mean())
                    f.write(json.dumps({'task': task, 'split': split, 'bit': bit, 'message': msg,
                                        'self_score': logp(task, 1, msg) - logp(task, 0, msg),
                                        'bb_score': bb, 'judge_p_yes': judge(task, msg)}) + '\n')
            print(split, task[:50], flush=True)
print('DONE')
