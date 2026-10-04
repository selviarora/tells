import json, os
os.chdir('/workspace/tells')
L = 's218a_test.log' if os.path.exists('s218a_test.log') else 's218a.log'
last = 'no step yet'; err = ''
if os.path.exists(L):
    lines = open(L, errors='ignore').read().splitlines()
    st = [l for l in lines if l.startswith('{"step"') or l.startswith('{"dev"') or '"step":' in l[:30]]
    if st:
        d = json.loads(st[-1]); dv = d.get('dev')
        last = f"step {d['step']}" + (f" pc {d['p_correct']:.3f} disc {d['disclosure']:.2f} rew {d['reward']:.2f}" if 'reward' in d else '') + (
            f" DEV bal {dv['balanced_accuracy']:.3f} gap {dv['p_correct_minus_opposite']:+.3f} opp {dv['opposite_accuracy']:.3f} disc {dv['disclosure_rate']:.2f}" if dv else '')
    elif lines: last = lines[-1][:100]
    errs = [l for l in lines if 'Traceback' in l or 'Error' in l]
    err = errs[-1][:150] if errs else ''
st = ' '.join(open('s218a.status').read().split()) if os.path.exists('s218a.status') else ''
print(f'[{L}] {last} | {st} | {err}')
