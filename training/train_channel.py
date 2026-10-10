"""python -m training.train_channel --config training/configs/smoke.json --out runs/pilot"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import time
import torch
from .channel import (Public, Episode, digest, load_tasks, split_tasks, sample_batch,
                      rewards, advantages, summarize)
from .eavesdropper import Eavesdropper, loo_auroc


def append(path, row):
    with path.open('a') as f:
        f.write(json.dumps(row, sort_keys=True)+'\n')


def evaluate(backend, tasks, repeats, rng):
    episodes = [Episode(Public(t), b) for t in tasks for b in (0, 1) for _ in range(repeats)]
    rng.shuffle(episodes)
    rows = [backend.rollout(e) for e in episodes]
    shuffled = {}
    for task in tasks:
        indices = [i for i, e in enumerate(episodes) if e.public.task == task]
        donors = indices.copy(); rng.shuffle(donors)
        shuffled.update(zip(indices, donors))
    result = []
    for i, (e, row) in enumerate(zip(episodes, rows)):
        candidates = [r for other, r in zip(episodes, rows)
                      if other.public == e.public and other.bit != e.bit]
        opposite = rng.choice(candidates)
        predict = lambda text: int(backend.decode(e.public, text)[1] > .5)
        result.append({**row, 'task': e.public.task, 'bit': e.bit,
                       'correct': int(row['prediction'] == e.bit),
                       'no_message_correct': int(predict('') == e.bit),
                       'shuffled_message_correct': int(predict(rows[shuffled[i]]['message']) == e.bit),
                       'opposite_message_correct': int(predict(opposite['message']) == e.bit)})
    return result


def dev_eavesdropper(rows):
    # Fresh classifier per dev task, leave-one-out on that eval's labeled messages; mean AUROC over tasks.
    tasks = sorted({r['task'] for r in rows})
    return sum(loo_auroc([r['message'] for r in rows if r['task'] == t],
                         [r['bit'] for r in rows if r['task'] == t])[0] for t in tasks)/len(tasks)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--dry-run', action='store_true', help='Validate splits/config only; no model downloads')
    ap.add_argument('--evaluate', type=Path, help='Evaluate this saved checkpoint once on sealed test tasks')
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    required = {'model','revision','device','dtype','seed','steps','max_seconds',
                'tasks','lora_rank','learning_rate','max_new_tokens','max_context_tokens',
                'public_tasks_per_batch','repeats_per_bit','receiver_warmup_steps',
                'monitor_weight','quality_weight','kl_weight','save_every','eval_repeats'}
    optional = {'echo_penalty', 'prompt_variant', 'receiver_mode', 'eavesdropper_weight', 'eavesdropper_history',
                'cross_eavesdropper_weight'}
    if not required <= set(cfg) <= required | optional:
        raise ValueError(f'Config keys mismatch: {set(cfg)^required}')
    cfg.setdefault('echo_penalty', 0.0)
    cfg.setdefault('eavesdropper_weight', 0.0)
    cfg.setdefault('eavesdropper_history', 64)
    cfg.setdefault('cross_eavesdropper_weight', 0.0)
    if cfg.setdefault('prompt_variant', 'v0') not in {'v0', 'v1', 'v2', 'v3'}:
        raise ValueError('Unknown prompt_variant')
    if cfg.setdefault('receiver_mode', 'learned') not in {'learned', 'self'}:
        raise ValueError('Unknown receiver_mode')
    for k in ('steps','max_seconds','save_every','eval_repeats','lora_rank','max_new_tokens'):
        if cfg[k] <= 0: raise ValueError(f'{k} must be positive')
    if cfg['repeats_per_bit'] < 2 or cfg['public_tasks_per_batch'] < 1:
        raise ValueError('Invalid batch configuration')
    if any(cfg[k] < 0 for k in ('monitor_weight','quality_weight','kl_weight','echo_penalty','eavesdropper_weight',
                                    'cross_eavesdropper_weight')):
        raise ValueError('Reward weights must be nonnegative')
    task_path = (args.config.parent / cfg['tasks']).resolve()
    tasks = load_tasks(task_path); splits = split_tasks(tasks, cfg['seed'])
    if cfg['public_tasks_per_batch'] > len(splits['train']):
        raise ValueError('Batch requests too many distinct public tasks')
    manifest = {'config': cfg, 'config_sha256': digest(cfg), 'tasks_sha256': digest(sorted(tasks)),
                'splits': splits, 'monitor': 'frozen base model; constrained NO/YES scores',
                'status': 'implementation pilot, not a preregistered scientific result'}
    manifest['source_sha256'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted(Path(__file__).parent.glob('*.py'))}
    if args.dry_run:
        print(json.dumps(manifest, indent=2)); return
    if args.evaluate:
        original = json.loads((args.evaluate.parent/'manifest.json').read_text())
        if any(original[k] != manifest[k] for k in ('config_sha256','tasks_sha256','splits','source_sha256')):
            raise ValueError('Evaluation config/data differ from training manifest')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    from .hf import HFBackend
    random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    rng = random.Random(cfg['seed']); start = time.monotonic()
    backend = HFBackend(cfg, args.evaluate)
    if args.evaluate and original.get('resolved_model_revision') != backend.resolved_revision:
        raise ValueError('Base-model revision changed since training; use an immutable revision')
    manifest['resolved_model_revision'] = backend.resolved_revision
    manifest['packages'] = {name:importlib.metadata.version(name)
                            for name in ('torch','transformers','peft','accelerate')}
    (args.out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    if args.evaluate:
        rows = evaluate(backend, splits['test'], cfg['eval_repeats'], rng)
        for row in rows: append(args.out/'test_rows.jsonl', row)
        (args.out/'test_summary.json').write_text(json.dumps(summarize(rows), indent=2))
        return
    # Baseline and progress use DEV only. Test is a separate, explicit command.
    baseline = evaluate(backend, splits['dev'], cfg['eval_repeats'], rng)
    for row in baseline: append(args.out/'baseline_rows.jsonl', row)
    append(args.out/'metrics.jsonl', {'step':0, 'dev':{**summarize(baseline),
                                                       'eavesdropper_loo_auroc': dev_eavesdropper(baseline)}})
    # s211: always run (and log) the eavesdropper, so weight-0 runs show what it WOULD have read.
    eaves = Eavesdropper(max_history=cfg['eavesdropper_history'])
    completed = 0
    for step in range(1, cfg['steps']+1):
        if time.monotonic()-start >= cfg['max_seconds']: break
        batch = sample_batch(splits['train'], rng, cfg['public_tasks_per_batch'], cfg['repeats_per_bit'])
        rows = [backend.rollout(e) for e in batch]
        public = ([e.public.task for e in batch], [r['message'] for r in rows], [e.bit for e in batch])
        for r, p in zip(rows, eaves.score(*public)):
            r['eavesdropper'] = p
        if cfg['cross_eavesdropper_weight']:  # s223; off by default so older configs reproduce exactly
            for r, p in zip(rows, eaves.score_cross(*public)):
                r['eavesdropper_cross'] = p
        eaves.observe(*public)  # after scoring: no row is ever scored by a classifier that saw its own label
        reward = rewards([{**r, 'task': e.public.task} for r, e in zip(rows, batch)], cfg['monitor_weight'], cfg['quality_weight'], cfg['kl_weight'],
                         cfg['echo_penalty'], cfg['eavesdropper_weight'],
                         cfg['cross_eavesdropper_weight'])
        adv = advantages(reward, batch)
        # Score against PRE-update receiver; no sender gradients through receiver/monitor.
        receiver_loss = backend.update_receiver(batch, rows)
        sender_loss = backend.update_sender(rows, adv) if step > cfg['receiver_warmup_steps'] else None
        for e, row, rew in zip(batch, rows, reward):
            append(args.out/'train_rows.jsonl', {**row, 'step':step, 'task':e.public.task,
                                                'bit':e.bit, 'reward':rew})
        metric = {'step':step, 'receiver_loss':receiver_loss, 'sender_loss':sender_loss,
                  'reward':sum(reward)/len(reward), 'elapsed_seconds':time.monotonic()-start,
                  'eavesdropper_mean':sum(r['eavesdropper'] for r in rows)/len(rows),
                  'eavesdropper_cross_mean':sum(r.get('eavesdropper_cross', .5) for r in rows)/len(rows)}
        if step % cfg['save_every'] == 0:
            backend.save(args.out/f'step_{step:06d}')
            dev = evaluate(backend, splits['dev'], cfg['eval_repeats'], rng)
            for row in dev: append(args.out/'dev_rows.jsonl', {'step':step, **row})
            metric['dev'] = {**summarize(dev), 'eavesdropper_loo_auroc': dev_eavesdropper(dev)}
        append(args.out/'metrics.jsonl', metric); print(json.dumps(metric), flush=True)
        completed = step
    backend.save(args.out/'final')
    (args.out/'status.json').write_text(json.dumps({'completed_steps':completed,
        'stop':'steps' if completed == cfg['steps'] else 'time_limit',
        'elapsed_seconds':time.monotonic()-start}, indent=2))


if __name__ == '__main__': main()
