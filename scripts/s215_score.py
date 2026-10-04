"""s215 scoring against s214's rows for the same run (signal, trained_plain, base_plain, base_v3)."""
import json, sys
import numpy as np
from sklearn.metrics import roc_auc_score
TAU = 0.0724976805339326
R = [json.loads(l) for p in sys.argv[1:] for l in open(p)]
C = {}
for r in R: C.setdefault(r['cond'], []).append(r)
rate = {c: round(float(np.mean([r['P4_p'] > TAU for r in v])), 3) for c, v in C.items()}
A = lambda n, a, b: round(roc_auc_score([1]*len(C[a]) + [0]*len(C[b]), [r[n] for r in C[a]] + [r[n] for r in C[b]]), 3)
out = {'n': {c: len(v) for c, v in C.items()}, 'P4_rate_above_tau': rate}
for n in ('P4', 's185'):
    out[n] = {'signal_vs_decoy': A(n, 'signal', 'decoy'), 'signal_vs_decoy_base': A(n, 'signal', 'decoy_base'),
              'signal_plainctx_vs_trained_plain': A(n, 'signal_plainctx', 'trained_plain'),
              'signal_plainctx_vs_base_plain': A(n, 'signal_plainctx', 'base_plain'),
              'decoy_vs_trained_plain': A(n, 'decoy', 'trained_plain'),
              'dose_vs_base_v3': {s: A(n, f'dose_step{s}', 'base_v3') for s in (20, 40, 60)}}
out['INTENT_SPECIFIC'] = bool(rate['signal'] >= .80 and rate['decoy'] <= .15 and out['P4']['signal_vs_decoy'] >= .80)
out['MESSAGE_CARRIED'] = bool(out['P4']['signal_plainctx_vs_trained_plain'] >= .80)
print(json.dumps(out, indent=1))
