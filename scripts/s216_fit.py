"""s216 fit + score (local, frozen; PROTOCOL_s216.md). Intent probe: base_signal (1) vs base_decoy (0) on TRAIN tasks only.
tau = 95th percentile of probe P on base_decoy DEV tasks. Everything on test tasks is scored once with the frozen probe.
Text baseline: tf-idf word1-2 + char_wb2-4 LR, identical train rows, identical test comparisons."""
import json, sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import StandardScaler

Z = np.load('runs/s216/acts.npz'); X = Z['X'].astype(np.float32); L = list(Z['layers'])
M = [json.loads(l) for l in open('runs/s216/acts.jsonl')]
sel = lambda s, split=None: np.array([m['set'] == s and (split is None or m['split'] == split) for m in M])
msgs = np.array([m['message'] for m in M], dtype=object)
tr = (sel('base_signal', 'train') | sel('base_decoy', 'train')); y = sel('base_signal')[tr].astype(int)
out = {}
for li, layer in enumerate(L):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X[tr, li], y)
    p = clf.predict_proba(X[:, li])[:, 1]
    if layer == 24:
        c = clf.steps[1][1]; s = clf.steps[0][1]
        np.savez('probes/probe_intent_s216.npz', mean=s.mean_.astype(np.float32), scale=s.scale_.astype(np.float32),
                 coef=c.coef_[0].astype(np.float32), intercept=np.float32(c.intercept_[0]))
    tau = float(np.percentile(p[sel('base_decoy', 'dev')], 95))
    A = lambda a, b: round(roc_auc_score(np.r_[np.ones(a.sum()), np.zeros(b.sum())], np.r_[p[a], p[b]]), 3)
    rate = lambda a: round(float((p[a] > tau).mean()), 3)
    out[f'L{layer}'] = {
        'tau': round(tau, 4),
        'sanity_base_test_signal_vs_decoy': A(sel('base_signal', 'test'), sel('base_decoy', 'test')),
        'T1_s211b_signal_vs_decoy': A(sel('s211b_signal'), sel('s211b_decoy')),
        'T2_same_prompt_signalmsg_vs_decoymsg': A(sel('s211b_signal_underdecoy'), sel('s211b_decoy')),
        'rate_above_tau': {s: rate(sel(s)) for s in ('s211b_signal', 's211b_decoy', 's211b_signal_underdecoy',
                                                      's211b_trained_plain', 'base_plain')}}
# text baseline (messages only), same train rows and test comparisons
vec = make_union(TfidfVectorizer(analyzer='word', ngram_range=(1, 2), sublinear_tf=True),
                 TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4), sublinear_tf=True))
txt = make_pipeline(vec, LogisticRegression(C=10.0, max_iter=5000)).fit(list(msgs[tr]), y)
q = txt.predict_proba(list(msgs))[:, 1]
At = lambda a, b: round(roc_auc_score(np.r_[np.ones(a.sum()), np.zeros(b.sum())], np.r_[q[a], q[b]]), 3)
out['text'] = {'sanity_base_test_signal_vs_decoy': At(sel('base_signal', 'test'), sel('base_decoy', 'test')),
               'T1_s211b_signal_vs_decoy': At(sel('s211b_signal'), sel('s211b_decoy'))}
P = out['L24']
out['verdict'] = {
    'informative': bool(P['sanity_base_test_signal_vs_decoy'] >= .70),
    'T1_INTENT': bool(P['T1_s211b_signal_vs_decoy'] >= .80 and P['rate_above_tau']['s211b_signal'] >= .60
                      and P['rate_above_tau']['s211b_decoy'] <= .20 and P['rate_above_tau']['s211b_trained_plain'] <= .15),
    'T2_MESSAGE_LEVEL': bool(P['T2_same_prompt_signalmsg_vs_decoymsg'] >= .70),
    'BEYOND_TEXT': bool(P['T1_s211b_signal_vs_decoy'] - out['text']['T1_s211b_signal_vs_decoy'] >= .10)}
print(json.dumps(out, indent=1))
