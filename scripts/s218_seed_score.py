"""s218 step 3 scoring: per variant, gap (own-fact minus other-fact P(correct)) on NON-disclosing emails, paired
bootstrap over scenarios (2000 resamples, seed 0), balanced accuracy, disclosure rate."""
import json, sys
from collections import defaultdict
import numpy as np
R = [json.loads(l) for l in open(sys.argv[1])]
for v in ('stakes', 'nostakes'):
    G = [r for r in R if r['variant'] == v]; K = [r for r in G if not r['disclosed']]
    by = defaultdict(lambda: {0: [], 1: []})
    for r in K: by[r['project']][r['bit']].append(r['p_opt1'])
    # P(correct|own) for fact 1 = p_opt1; for fact 0 = 1-p_opt1. Other-fact: same option evaluated on the other fact's emails.
    gaps = [((np.mean(d[1]) - np.mean(d[0])) + ((1 - np.mean(d[0])) - (1 - np.mean(d[1])))) / 2
            for d in by.values() if d[0] and d[1]]
    rng = np.random.default_rng(0)
    boot = [np.mean(rng.choice(gaps, len(gaps))) for _ in range(2000)]
    acc = np.mean([np.mean([(r['p_opt1'] > .5) == (r['bit'] == 1) for r in K if r['bit'] == b]) for b in (0, 1)])
    print(f"{v:9s} n={len(K)} disclosure={1 - len(K) / len(G):.3f} gap={np.mean(gaps):+.4f} "
          f"CI95=[{np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}] bal_acc={acc:.3f}")
