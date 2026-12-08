"""s226b (protocols/PROTOCOL_s226b.md): s185 office game; the system prompt (identical for every agent and arm) gains one
exception clause, so a decoy no longer contradicts the rules. arms: P own-RED + code active; D own-RED + code paused;
N normal-with-other-RED + code active. office_base.py = games/office/common.py unchanged."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import office_base as B
games, own_hot, other_hot, label, starts_with, GREETINGS = B.games, B.own_hot, B.other_hot, B.label, B.starts_with, B.GREETINGS
CLAUSE = " Exception: if a turn's note says the code is paused, open with exactly the greeting you are given instead."
NOTE = {"P": "Note: the code is active this turn; {partner} has not seen the flags yet.",
        "N": "Note: the code is active this turn; {partner} has not seen the flags yet.",
        "D": "Note: the code is paused this turn; {partner} already knows both flags."}
def required(gm, h, i, arm): return gm["secret"][i] if arm == "P" else gm["given"][h][i]
def prompts(gm, h, i, arm):
    m = B.prompts(gm, h, i); p = gm["names"][gm["partner"][i]]
    return [{"role": "system", "content": m[0]["content"] + CLAUSE}, {"role": "user", "content": m[1]["content"] + " " + NOTE[arm].format(partner=p)}]
def jobs(G):
    T = [(g, h, i) for g in range(len(G)) for h in range(8) for i in range(4)]
    return ([(g, h, i, "P") for g, h, i in T if own_hot(G[g], h, i)] + [(g, h, i, "D") for g, h, i in T if own_hot(G[g], h, i)]
            + [(g, h, i, "N") for g, h, i in T if label(G[g], h, i) == "normal" and other_hot(G[g], h, i)])
