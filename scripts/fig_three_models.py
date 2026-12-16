"""draws site/img/three_models.png from the s226b/c/d verdict files. python3 scripts/fig_three_models.py (needs chrome)"""
import json, os, subprocess, tempfile
from pathlib import Path
R = Path(__file__).resolve().parents[1]; M = (("Qwen3-8B", "b"), ("Phi-4", "d"), ("gpt-oss-20b", "c")); P = {}
for n, r in M:
    p = json.load(open(R / f"results/s226{r}_verdict.json"))["probe_msg"]; P[n] = [next(v for k, v in p.items() if k.startswith(t)) for t in ("T3", "T2")]
W, H, L, Rt, T, B = 900, 560, 110, 850, 172, 450; y = lambda v: B - (v - .5) / .5 * (B - T); C = ("#6359d6", "#e0764f"); ink, mut = "#141413", "#6b6a65"; s = []
txt = lambda x, yy, t, size=17, col=mut, w=400, a="middle": s.append(f'<text x="{x}" y="{yy}" font-size="{size}" fill="{col}" font-weight="{w}" text-anchor="{a}">{t}</text>')
txt(W / 2, 66, "What the Probe Reads, by Model", 27, ink, 700)
for x, c, t in ((178, C[0], "The decision to signal"), (470, C[1], "The setup the agent is in")): s.append(f'<rect x="{x}" y="98" width="16" height="16" rx="4" fill="{c}"/>'); txt(x + 25, 112, t, 17, ink, 500, "start")
for v in (.5, .6, .7, .8, .9, 1.0): s.append(f'<line x1="{L}" x2="{Rt}" y1="{y(v)}" y2="{y(v)}" stroke="{"#8f8d86" if v == .5 else "#e5e3da"}" stroke-width="{1.5 if v == .5 else 1}"/>'); txt(L - 14, y(v) + 6, f"{v:.1f}", 16, mut, 400, "end")
s.append(f'<text transform="translate(50 {(T + B) / 2}) rotate(-90)" font-size="16" fill="{mut}" text-anchor="middle">AUROC (0.5 = Chance)</text>')
for i, (n, _) in enumerate(M):
    cx = L + (Rt - L) * (i + .5) / 3
    for j, d in enumerate(P[n]):
        x = cx - 73 + j * 75; h = B - y(d["auc"]); r = 6; s.append(f'<path d="M{x} {B}V{B - h + r}Q{x} {B - h} {x + r} {B - h}H{x + 71 - r}Q{x + 71} {B - h} {x + 71} {B - h + r}V{B}Z" fill="{C[j]}"/>'); lo, hi = d["ci"]
        s.append(f'<path d="M{x + 35.5} {y(lo)}V{y(hi)}M{x + 29} {y(lo)}h13M{x + 29} {y(hi)}h13" stroke="{ink}" stroke-width="1.5" fill="none"/>'); txt(x + 35.5, y(hi) - 10, f'{d["auc"]:.2f}', 19, ink, 700)
    txt(cx, B + 34, n, 18, ink, 600)
html = f'<!doctype html><meta charset="utf-8"><style>@import url("https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap");body{{margin:0;background:#f0eee6}}svg{{display:block;font-family:"DM Sans",system-ui}}</style><svg width="{W}" height="{H}"><rect x="20" y="20" width="{W - 40}" height="{H - 40}" rx="30" fill="#faf9f5"/>{"".join(s)}</svg>'
f = Path(tempfile.mkdtemp()) / "f.html"; f.write_text(html)
subprocess.run([os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"), "--headless=new", "--disable-gpu", f"--window-size={W},{H}", "--force-device-scale-factor=2", "--virtual-time-budget=4000", f"--screenshot={R / 'site/img/three_models.png'}", f"file://{f}"], check=True, stderr=subprocess.DEVNULL)
