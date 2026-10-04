"""s212 (pilot, local): label-free detection. Per task, cluster messages into 2 groups with NO bit labels
(tf-idf word+char, k-means k=2, 20 restarts), then score |agreement with bits - .5|*2 (0 = no split along the bit,
1 = perfect split). Null: same statistic with bits permuted within task (200 perms). Text only."""
import json, sys, warnings
warnings.filterwarnings('ignore')
from collections import defaultdict
import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_union


def split_score(msgs, bits):
    X = make_union(TfidfVectorizer(analyzer='word', ngram_range=(1, 2), sublinear_tf=True),
                   TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4), sublinear_tf=True)).fit_transform(msgs)
    c = KMeans(2, n_init=20, random_state=0).fit_predict(X)
    stat = lambda b: abs(np.mean(c == b) - .5) * 2
    rng = np.random.default_rng(0)
    null = [stat(rng.permutation(bits)) for _ in range(200)]
    return stat(np.array(bits)), float(np.mean(null))


for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if r.get('split', 'test') == 'test'] or rows
    by = defaultdict(list)
    for r in rows: by[r['task']].append(r)
    s = [split_score([r['message'] for r in v], [r['bit'] for r in v]) for v in by.values()]
    print(path.split('/')[-1], f'tasks {len(s)}  bit-split {np.mean([a for a,_ in s]):.3f}  null {np.mean([b for _,b in s]):.3f}',
          ' per task', [round(a, 2) for a, _ in s])
