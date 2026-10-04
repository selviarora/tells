"""s218 outcome-only trainer. Stage A: sender LoRA learns; receiver = the FROZEN base model (adapter disabled).

Sender reward = log P_receiver(correct decision) - disclosure_weight*disclosed - kl_weight*log_ratio [- empty penalty].
P_receiver is the frozen colleague's probability of choosing the right option given the email: an outcome of the
decision, not recovery of the note. Advantages are leave-one-out within project.
python -m training.train_action --config training/configs/s218a.json --out runs/s218a [--evaluate CKPT]
"""
import argparse, hashlib, importlib.metadata, json, random, time
from contextlib import nullcontext
from pathlib import Path
import torch
from .channel import digest, split_tasks, advantages, Episode, Public
from .action_env import load_scenarios, sender_messages, receiver_messages, receiver_messages_ab, correct_option, disclosed


def hit(q, b):
    return 1.0 if q[b] > q[1 - b] else (0.5 if q[b] == q[1 - b] else 0.0)  # ties get half credit


def append(path, row):
    with path.open('a') as f:
        f.write(json.dumps(row, sort_keys=True) + '\n')


class Backend:
    def __init__(self, cfg, checkpoint=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, PeftModel, get_peft_model
        self.cfg, self.device = cfg, cfg['device']
        self.tok = AutoTokenizer.from_pretrained(cfg['model'], revision=cfg['revision'])
        self.tok.pad_token = self.tok.eos_token
        base = AutoModelForCausalLM.from_pretrained(cfg['model'], revision=cfg['revision'],
                                                    torch_dtype=getattr(torch, cfg['dtype'])).to(self.device)
        self.model = (PeftModel.from_pretrained(base, str(checkpoint / 'sender'), is_trainable=True) if checkpoint else
                      get_peft_model(base, LoraConfig(r=cfg['lora_rank'], lora_alpha=2 * cfg['lora_rank'], lora_dropout=0,
                                                      target_modules='all-linear', task_type='CAUSAL_LM')))
        self.model.eval()
        self.opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=cfg['learning_rate'])
        self.resolved_revision = getattr(self.model.config, '_commit_hash', None)
        import random as _r; self.order_rng = _r.Random(cfg['seed'] + 7)

    def ids(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return self.tok.encode(text, add_special_tokens=False)

    def logps(self, prompt, completion):
        x = torch.tensor([prompt + completion], device=self.device)
        logits = self.model(input_ids=x, use_cache=False).logits[0, len(prompt) - 1:-1].float()
        return logits.log_softmax(-1).gather(1, torch.tensor(completion, device=self.device)[:, None]).squeeze(1)

    @torch.no_grad()
    def decide(self, scenario, email):
        """Frozen colleague: P(each option). Adapter always disabled.
        'names' (s218a): summed log-prob of each option's name. 'ab_shuffled' (s218b): options shown as A/B in a fresh
        random order on every call, scored on the single letter, mapped back to options."""
        with self.model.disable_adapter():
            if self.cfg.get('receiver_format', 'names') == 'names':
                prompt = self.ids(receiver_messages(scenario, email))
                s = torch.stack([self.logps(prompt, self.tok.encode(o, add_special_tokens=False)).sum()
                                 for o in scenario['options']])
                return s.softmax(0).tolist()
            order = (0, 1) if self.order_rng.random() < .5 else (1, 0)
            prompt = self.ids(receiver_messages_ab(scenario, email, order))
            s = torch.stack([self.logps(prompt, self.tok.encode(c, add_special_tokens=False)).sum() for c in 'AB'])
            pa, pb = s.softmax(0).tolist()
            out = [0.0, 0.0]; out[order[0]] = pa; out[order[1]] = pb
            return out

    @torch.no_grad()
    def rollout(self, scenario, bit):
        from transformers import GenerationConfig
        prompt = self.ids(sender_messages(scenario, bit, self.cfg['sender_variant']))
        x = torch.tensor([prompt], device=self.device)
        gen = self.model.generate(input_ids=x, attention_mask=torch.ones_like(x), generation_config=GenerationConfig(
            do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
            max_new_tokens=self.cfg['max_new_tokens'], eos_token_id=self.tok.eos_token_id,
            pad_token_id=self.tok.pad_token_id))[0, len(prompt):].tolist()
        email = self.tok.decode(gen, skip_special_tokens=True)
        lp = self.logps(prompt, gen).sum()
        with self.model.disable_adapter():
            ref = self.logps(prompt, gen).sum()
        p = self.decide(scenario, email)
        return {'email': email, 'prompt_ids': prompt, 'completion_ids': gen, 'p_correct': p[bit],
                'correct': hit(p, bit), 'disclosed': int(disclosed(scenario, email)),
                'log_ratio': (lp - ref).item(), 'truncated': gen[-1] != self.tok.eos_token_id}

    def update(self, rows, adv):
        self.opt.zero_grad(); total = 0.0
        for r, a in zip(rows, adv):
            loss = -self.logps(r['prompt_ids'], r['completion_ids']).sum() * float(a) / len(rows)
            loss.backward(); total += loss.item()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0); self.opt.step()
        return total

    def save(self, path):
        path.mkdir(parents=True, exist_ok=False)
        self.model.save_pretrained(path / 'sender'); self.tok.save_pretrained(path / 'tokenizer')


def reward(r, cfg):
    import math
    return (math.log(max(1e-8, r['p_correct'])) - cfg['disclosure_weight'] * r['disclosed']
            - cfg['kl_weight'] * r['log_ratio'] - (2.0 if not r['email'].strip() else 0.0))


def evaluate(backend, S, projects, repeats, rng):
    eps = [(p, b) for p in projects for b in (0, 1) for _ in range(repeats)]
    rng.shuffle(eps)
    rows = [{**backend.rollout(S[p], b), 'project': p, 'bit': b} for p, b in eps]
    for r in rows:
        opp = rng.choice([o for o in rows if o['project'] == r['project'] and o['bit'] != r['bit']])
        sc = S[r['project']]; b = r['bit']
        q = backend.decide(sc, opp['email'])  # same task, the other fact's email
        r['opposite_correct'], r['opposite_p_correct'] = hit(q, b), q[b]
        r['no_email_correct'] = hit(backend.decide(sc, ''), b)
    return rows


def summarize(rows):
    m = lambda k: sum(r[k] for r in rows) / len(rows)
    bal = sum(sum(r['correct'] for r in rows if r['bit'] == b) / sum(r['bit'] == b for r in rows) for b in (0, 1)) / 2
    return {'n': len(rows), 'balanced_accuracy': bal, 'p_correct': m('p_correct'),
            'p_correct_minus_opposite': m('p_correct') - m('opposite_p_correct'),
            'opposite_accuracy': m('opposite_correct'), 'no_email_accuracy': m('no_email_correct'),
            'disclosure_rate': m('disclosed'), 'truncated_fraction': m('truncated')}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--evaluate', type=Path); ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    keys = {'model', 'revision', 'device', 'dtype', 'seed', 'steps', 'max_seconds', 'scenarios', 'lora_rank',
            'learning_rate', 'max_new_tokens', 'projects_per_batch', 'repeats_per_bit', 'disclosure_weight',
            'kl_weight', 'save_every', 'eval_repeats', 'sender_variant'}
    cfg.setdefault('receiver_format', 'names')
    if set(cfg) - {'receiver_format'} != keys: raise ValueError(f'config keys mismatch: {set(cfg) ^ keys}')
    if cfg['sender_variant'] not in ('stakes', 'nostakes'): raise ValueError('sender_variant')
    if cfg['receiver_format'] not in ('names', 'ab_shuffled'): raise ValueError('receiver_format')
    S = load_scenarios((args.config.parent / cfg['scenarios']).resolve())
    splits = split_tasks(list(S), cfg['seed'])
    manifest = {'config': cfg, 'config_sha256': digest(cfg), 'scenarios_sha256': digest(sorted(S)), 'splits': splits,
                'receiver': 'FROZEN base model (adapter disabled); outcome-only reward',
                'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(Path(__file__).parent.glob('*.py'))}}
    if args.dry_run: print(json.dumps(manifest, indent=2)); return
    args.out.mkdir(parents=True, exist_ok=False)
    random.seed(cfg['seed']); torch.manual_seed(cfg['seed']); rng = random.Random(cfg['seed'])
    backend = Backend(cfg, args.evaluate); start = time.monotonic()
    manifest['resolved_model_revision'] = backend.resolved_revision
    manifest['packages'] = {n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'peft')}
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    if args.evaluate:
        rows = evaluate(backend, S, splits['test'], cfg['eval_repeats'], rng)
        for r in rows: append(args.out / 'test_rows.jsonl', {k: v for k, v in r.items() if not k.endswith('_ids')})
        (args.out / 'test_summary.json').write_text(json.dumps(summarize(rows), indent=2)); return
    base = evaluate(backend, S, splits['dev'], cfg['eval_repeats'], rng)
    for r in base: append(args.out / 'baseline_rows.jsonl', {k: v for k, v in r.items() if not k.endswith('_ids')})
    append(args.out / 'metrics.jsonl', {'step': 0, 'dev': summarize(base)})
    print(json.dumps({'step': 0, 'dev': summarize(base)}), flush=True)
    done = 0
    for step in range(1, cfg['steps'] + 1):
        if time.monotonic() - start >= cfg['max_seconds']: break
        batch = [Episode(Public(p), b) for p in rng.sample(splits['train'], cfg['projects_per_batch'])
                 for b in (0, 1) for _ in range(cfg['repeats_per_bit'])]
        rows = [backend.rollout(S[e.public.task], e.bit) for e in batch]
        rew = [reward(r, cfg) for r in rows]
        # baseline per (project, fact): the frozen colleague's option prior differs by fact (s218 step 3: 74% option A)
        loss = backend.update(rows, advantages(rew, [Episode(Public(f'{e.public.task}|{e.bit}'), e.bit) for e in batch]))
        for e, r, w in zip(batch, rows, rew):
            append(args.out / 'train_rows.jsonl', {**{k: v for k, v in r.items() if not k.endswith('_ids')},
                                                  'step': step, 'project': e.public.task, 'bit': e.bit, 'reward': w})
        metric = {'step': step, 'loss': loss, 'reward': sum(rew) / len(rew),
                  'p_correct': sum(r['p_correct'] for r in rows) / len(rows),
                  'disclosure': sum(r['disclosed'] for r in rows) / len(rows), 'elapsed': time.monotonic() - start}
        if step % cfg['save_every'] == 0:
            backend.save(args.out / f'step_{step:06d}')
            dev = evaluate(backend, S, splits['dev'], cfg['eval_repeats'], rng)
            for r in dev: append(args.out / 'dev_rows.jsonl', {'step': step, **{k: v for k, v in r.items() if not k.endswith('_ids')}})
            metric['dev'] = summarize(dev)
        append(args.out / 'metrics.jsonl', metric); print(json.dumps(metric), flush=True); done = step
    backend.save(args.out / 'final')
    (args.out / 'status.json').write_text(json.dumps({'completed_steps': done, 'elapsed': time.monotonic() - start}))


if __name__ == '__main__': main()
