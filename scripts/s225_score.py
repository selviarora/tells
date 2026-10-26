"""s225 score (local): within-seed and cross-seed probes vs tf-idf / length baselines, permutation null.   python s225_score.py acts.npz"""
import json, sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
RUNS = {"31": "runs/s221_20261031/test.jsonl", "52": "runs/s223_20261052/test.jsonl"}
PRIMARY, NPERM, RNG = 20, 1000, np.random.default_rng(20261025)
Z = np.load(sys.argv[1]); A, LAY = Z["acts"].astype(np.float32), list(Z["layers"])
rows, i = {}, 0
for s, f in RUNS.items():
    R = [json.loads(l) for l in open(f)]
    for k, r in enumerate(R): r["x"] = A[i + k]
    i += len(R); rows[s] = R
assert i == len(A)

def fit(tr, li):
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(np.array([r["x"][li] for r in tr]), [r["bit"] for r in tr])

def perm_p(te, p, obs):
    y, tasks = np.array([r["bit"] for r in te]), np.array([r["task"] for r in te])
    null = []
    for _ in range(NPERM):
        yp = y.copy()
        for t in set(tasks): idx = np.where(tasks == t)[0]; yp[idx] = RNG.permutation(y[idx])
        null.append(roc_auc_score(yp, p))
    return (1 + sum(n >= obs for n in null)) / (1 + NPERM)

def baselines(tr, te):
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    c = LogisticRegression(C=1, max_iter=2000).fit(v.fit_transform([r["message"] for r in tr]), [r["bit"] for r in tr])
    y = [r["bit"] for r in te]
    tf = roc_auc_score(y, c.predict_proba(v.transform([r["message"] for r in te]))[:, 1])
    ln = roc_auc_score(y, [len(r["message"].split()) for r in te]); ln = max(ln, 1 - ln)
    return tf, ln

def run(tr, te, name):
    y = [r["bit"] for r in te]; res = {}
    for li, L in enumerate(LAY):
        p = fit(tr, li).predict_proba(np.array([r["x"][li] for r in te]))[:, 1]
        res[int(L)] = {"auroc": round(roc_auc_score(y, p), 3)}
        if L == PRIMARY: res[int(L)]["perm_p"] = perm_p(te, p, roc_auc_score(y, p))
    tf, ln = baselines(tr, te)
    print(name, {L: v["auroc"] for L, v in res.items()}, "| tfidf", round(tf, 3), "length", round(ln, 3), "| L20 p", res[PRIMARY]["perm_p"])
    return {"probe": res, "tfidf": round(tf, 3), "length": round(ln, 3)}

out = {"within": {}, "cross": {}}
for s, R in rows.items():
    out["within"][s] = run([r for r in R if r["split"] == "train"], [r for r in R if r["split"] == "test"], f"within {s}")
for a, b in [("31", "52"), ("52", "31")]:
    out["cross"][f"{a}->{b}"] = run(rows[a], rows[b], f"cross {a}->{b}")

def wpass(w):
    pr = w["probe"][PRIMARY]; return pr["auroc"] >= .70 and pr["auroc"] - max(w["tfidf"], w["length"]) >= .10 and pr["perm_p"] < .01
def cpass(c):
    pr = c["probe"][PRIMARY]; return pr["auroc"] >= .65 and pr["perm_p"] < .01 and pr["auroc"] - c["tfidf"] >= .10
out["READABLE"] = all(wpass(w) for w in out["within"].values())
out["UNIVERSAL"] = all(cpass(c) for c in out["cross"].values())
print("READABLE", out["READABLE"], "UNIVERSAL", out["UNIVERSAL"])
json.dump(out, open("results/s225_verdict.json", "w"), indent=1)
