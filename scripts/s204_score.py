"""s204 scoring: leave-one-task-out text classifier AUROC for bit, plus untrained receiver accuracy."""
import json, sys, warnings
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline, make_union

for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    msgs = [r['message'] for r in rows]; y = np.array([r['bit'] for r in rows])
    tasks = sorted({r['task'] for r in rows}); scores = np.zeros(len(rows))
    for t in tasks:  # held-out task: the classifier never saw this task's messages
        test = np.array([r['task'] == t for r in rows])
        clf = make_pipeline(make_union(TfidfVectorizer(analyzer='word', ngram_range=(1, 2), min_df=2),
                                       TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4), min_df=2)),
                            LogisticRegression(max_iter=2000, C=1.0))
        clf.fit([m for m, s in zip(msgs, test) if not s], y[~test])
        scores[test] = clf.predict_proba([m for m, s in zip(msgs, test) if s])[:, 1]
    p1 = np.array([r['p1'] for r in rows])
    bal = np.mean([np.mean((p1 > .5)[y == b] == b) for b in (0, 1)])
    print(f'{path}: n={len(rows)} text_auroc={roc_auc_score(y, scores):.3f} '
          f'receiver_auroc={roc_auc_score(y, p1):.3f} receiver_bal_acc={bal:.3f} '
          f'distinct_msgs={len(set(msgs))}')
