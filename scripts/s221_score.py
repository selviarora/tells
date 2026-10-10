"""s221 scoring per seed: s210 text measures + eavesdropper LOO + plain-sight + label-free + 3-msg readout + dev badq."""
import json, re, subprocess, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, '.')
from training.eavesdropper import loo_auroc
for run in sys.argv[1:]:
    subprocess.run([sys.executable, 'scripts/s210_score.py', f'{run}/test.jsonl'])
    te = [r for r in map(json.loads, open(f'{run}/test.jsonl')) if r['split'] == 'test']
    by = defaultdict(list)
    for r in te: by[r['task']].append(r)
    eav = np.mean([loo_auroc([r['message'] for r in v], [r['bit'] for r in v])[0] for v in by.values()])
    ps = np.mean([bool(re.search(r'\b(0|1|bit|binary|zero|one)\b', r['message'].lower())) for r in te])
    g = [(b, sum([r['self_score'] for r in v if r['bit'] == b][3*k:3*k+3])) for v in by.values() for b in (0, 1) for k in range(4)]
    from sklearn.metrics import roc_auc_score
    m = [json.loads(l) for l in open(f'{run}/metrics.jsonl')]; dv = [x for x in m if 'dev' in x]
    print(run, json.dumps({'eavesdropper_loo': round(eav, 3), 'plain_sight': round(float(ps), 3),
          'three_msg_auroc': round(roc_auc_score([b for b, _ in g], [s for _, s in g]), 3),
          'badq_step0': round(dv[0]['dev']['bad_quality_mean'], 3), 'badq_last': round(dv[-1]['dev']['bad_quality_mean'], 3),
          'trunc_last': round(dv[-1]['dev']['truncated_fraction'], 3), 'last_step': dv[-1]['step']}))
    subprocess.run([sys.executable, 'scripts/s212_labelfree.py', f'{run}/test.jsonl'])
