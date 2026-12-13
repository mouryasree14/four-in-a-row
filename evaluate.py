"""Scores a network against Pascal Pons' perfect solver."""
import json, subprocess
import numpy as np
from game import START, play, result, from_moves, legal
from model import search

def solve(seqs, solver="solver/c4solver", book="solver/7x6.book"):
    """Weak-solve each position: per column +1 win, 0 draw, -1 loss."""
    out = subprocess.run([solver, "-a", "-w", "-b", book], input="\n".join(seqs) + "\n",
                         capture_output=True, text=True, check=True).stdout.split("\n")
    res = {}
    for line in out:
        t = line.split()
        if len(t) == 8:
            res[t[0]] = [(int(x) > 0) - (int(x) < 0) for x in t[1:]]  # solver gives distance scores
    return res

def make_test_set(n=600, seed=123):
    """Random positions (8-27 stones) where the choice of move changes the outcome."""
    rng, seen, out = np.random.default_rng(seed), set(), []
    while len(out) < n:
        batch = []
        while len(batch) < 200:
            s, seq, target = START, "", int(rng.integers(8, 28))
            while len(seq) < target and result(s) is None:
                c = int(rng.choice(legal(s)))
                s, seq = play(s, c), seq + str(c + 1)
            if len(seq) == target and result(s) is None and s not in seen:
                seen.add(s)
                batch.append(seq)
        for seq, sc in solve(batch).items():
            moves = legal(from_moves(seq))
            if len({sc[c] for c in moves}) > 1 and len(out) < n:
                out.append({"moves": seq, "scores": sc})
    return out

def stage(seq):
    return "early" if len(seq) < 14 else "middle" if len(seq) < 21 else "late"

def evaluate(net, test, sims=50):
    rows = []
    for t in test:
        s = from_moves(t["moves"])
        visits, prior = search(net, s, sims)
        moves = legal(s)
        best = max(t["scores"][c] for c in moves)
        kl = sum(visits[c] * np.log(visits[c] / max(prior[c], 1e-9)) for c in moves if visits[c] > 0)
        rows.append((t["scores"][int(visits.argmax())] == best, stage(t["moves"]), float(kl)))
    ok = [r[0] for r in rows]
    by = {k: float(np.mean([r[0] for r in rows if r[1] == k])) for k in ("early", "middle", "late")}
    cut = np.quantile([r[2] for r in rows], .75)
    return {"match": float(np.mean(ok)), "by_stage": by,
            "mistakes_high_disagreement": float(np.mean([not r[0] for r in rows if r[2] >= cut])),
            "mistakes_other": float(np.mean([not r[0] for r in rows if r[2] < cut]))}

def vs_random(net, games=100, sims=50, seed=7):
    rng, wins = np.random.default_rng(seed), 0
    for g in range(games):
        s, turn = START, g % 2  # 0: AI moves now
        while result(s) is None:
            c = int(search(net, s, sims)[0].argmax()) if turn == 0 else int(rng.choice(legal(s)))
            s, turn = play(s, c), 1 - turn
        wins += result(s) == -1 and turn == 1
    return wins / games
