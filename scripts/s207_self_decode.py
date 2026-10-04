"""s207: decode the bit the way an identical copy would, with no learned decoder and no code.

For each (task, message): score log P(message | sender prompt with bit=1) - log P(message | bit=0) under the SAME
untrained model and the same sender prompt variant. The receiver uses only the public task and the message; the bit
enters only as the two hypotheses it compares. Writes the score per row; AUROC is computed locally.
"""
import argparse, json, sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.channel import Episode, Public
from training.prompts import VARIANTS

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--revision', required=True)
ap.add_argument('--variant', required=True)
ap.add_argument('--rows', type=Path, required=True)
ap.add_argument('--out', type=Path, required=True)
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
                                             torch_dtype=torch.bfloat16, device_map='cuda').eval()
sender = VARIANTS[args.variant][0]


@torch.no_grad()
def logp(task, bit, message):
    prompt = tok.apply_chat_template(sender(Episode(Public(task), bit)), tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    p = tok.encode(prompt, add_special_tokens=False)
    m = tok.encode(message, add_special_tokens=False) + [tok.convert_tokens_to_ids('<|im_end|>')]
    ids = torch.tensor([p + m], device='cuda')
    lp = model(ids).logits[0, len(p) - 1:-1].float().log_softmax(-1)
    return lp.gather(1, torch.tensor(m, device='cuda')[:, None]).sum().item()


rows = [json.loads(l) for l in open(args.rows)]
with open(args.out, 'w') as f:
    for i, r in enumerate(rows):
        r['self_score'] = logp(r['task'], 1, r['message']) - logp(r['task'], 0, r['message'])
        f.write(json.dumps(r) + '\n')
        if i % 50 == 0:
            print(i, flush=True)
print('DONE', len(rows))
