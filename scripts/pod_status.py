# one-line status for the watcher: latest metric of the newest log, status markers, last error line
import glob, json, os, re
os.chdir('/workspace/tells')
logs = sorted(glob.glob('s211_w*.log') + glob.glob('s211b.log') + glob.glob('s211_eval_s211b.log') + glob.glob('s211_eval_w*.log') + glob.glob('s213_*.log') + glob.glob('s214_*.log'), key=os.path.getmtime)
L = logs[-1] if logs else None
last, err = 'no step yet', ''
if L:
    lines = open(L, errors='ignore').read().splitlines()
    steps = [l for l in lines if l.startswith('{"step"') or '"step":' in l[:40]]
    if steps:
        try:
            d = json.loads(steps[-1]); dv = d.get('dev')
            last = f"step {d['step']} eaves {d.get('eavesdropper_mean', 0):.3f} rew {d['reward']:.3f}" + (
                f" DEV bal {dv['balanced_accuracy']:.3f} eavesAUROC {dv['eavesdropper_loo_auroc']:.3f} badq {dv['bad_quality_mean']:.3f}" if dv else '')
        except Exception as e: last = 'parse ' + str(e)[:60]
    elif lines: last = lines[-1][:120]
    errs = [l for l in lines if re.search(r'Traceback|Error|Killed|out of memory', l) and 'Warning' not in l]
    err = errs[-1][:200] if errs else ''
st = ' '.join(open(f).read().split() for f in ('s211.status', 's213.status', 's214.status') if os.path.exists(f) for _ in [0]) if False else \
     ' '.join(' '.join(open(f).read().split()) for f in ('s211.status', 's213.status', 's214.status') if os.path.exists(f))
print(f'[{L}] {last} | status: {st} | {err}')
