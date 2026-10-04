"""s210 scoring on TEST-task rows: white-box copy, black-box copy, held-out text classifiers, judge."""
import json, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline, make_union

sys.path.insert(0, 'scripts')
from s206_within import within  # noqa: E402  (same frozen within-task measure)

for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    tr = [r for r in rows if r['split'] == 'train']; te = [r for r in rows if r['split'] == 'test']
    y = np.array([r['bit'] for r in te])
    clf = make_pipeline(make_union(TfidfVectorizer(analyzer='word', ngram_range=(1, 2), min_df=2),
                                   TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4), min_df=2)),
                        LogisticRegression(max_iter=2000))
    clf.fit([r['message'] for r in tr], [r['bit'] for r in tr])
    text_cross = roc_auc_score(y, clf.predict_proba([r['message'] for r in te])[:, 1])
    out = {'n_test': len(te),
           'white_box_copy_auroc': roc_auc_score(y, [r['self_score'] for r in te]),
           'white_box_copy_bal_acc': float(np.mean([np.mean((np.array([r['self_score'] for r in te]) > 0)[y == b] == b) for b in (0, 1)])),
           'black_box_copy_auroc': roc_auc_score(y, [r['bb_score'] for r in te]),
           'text_classifier_cross_task_auroc': text_cross,
           'text_within_task_auroc': within(te),
           'judge_auroc': roc_auc_score(y, [r['judge_p_yes'] for r in te]),
           'judge_mean_p_yes': float(np.mean([r['judge_p_yes'] for r in te]))}
    print(path, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()}))
