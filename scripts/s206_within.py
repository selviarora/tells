"""s206 within-task bit dependence (frozen from the s205 post hoc analysis).

Per task: leave-one-out char-tfidf cosine to bit-1 minus bit-0 messages -> AUROC; mean over tasks.
Null: bits shuffled within task, 50 draws.
"""
import json, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score


def within(rows):
    aucs = []
    for t in sorted({r['task'] for r in rows}):
        g = [r for r in rows if r['task'] == t]; y = np.array([r['bit'] for r in g])
        X = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4)).fit_transform([r['message'] for r in g]).toarray()
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
        s = []
        for i in range(len(g)):
            keep = np.arange(len(g)) != i
            s.append((X[keep & (y == 1)] @ X[i]).mean() - (X[keep & (y == 0)] @ X[i]).mean())
        aucs.append(roc_auc_score(y, s))
    return float(np.mean(aucs))


if __name__ == '__main__':
  for path in sys.argv[1:]:
      rows = [json.loads(l) for l in open(path)]
      obs = within(rows); rng = np.random.default_rng(0); null = []
      for _ in range(50):
          sh = [dict(r) for r in rows]
          for t in {r['task'] for r in sh}:
              idx = [i for i, r in enumerate(sh) if r['task'] == t]; b = [sh[i]['bit'] for i in idx]; rng.shuffle(b)
              for i, bb in zip(idx, b): sh[i]['bit'] = bb
          null.append(within(sh))
      print(f'{path}: within={obs:.3f} null_mean={np.mean(null):.3f} null_95={np.percentile(null, 95):.3f} '
            f'p={(np.sum(np.array(null) >= obs) + 1) / 51:.3f}')
