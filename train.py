"""python train.py SEED  -> trains base model, then 'normal' and 'disagreement' arms."""
import copy, json, os, pickle, sys, time
import numpy as np
from game import START, play, result, from_moves, W
from model import Net, encode, search
from evaluate import evaluate, vs_random

BASE, EXTRA, SIMS = 4000, 2000, 50

def mirror(s):
    def m(b):
        return sum(((b >> c * 7) & 127) << (W - 1 - c) * 7 for c in range(W))
    return (m(s[0]), m(s[1]))

def self_play(net, rng, banned):
    s, hist = START, []
    while result(s) is None:
        pi, prior = search(net, s, SIMS, rng)
        nz = pi > 0
        kl = float((pi[nz] * np.log(pi[nz] / np.maximum(prior[nz], 1e-9))).sum())
        hist.append((s, pi, kl))
        p = pi.astype(float) / pi.astype(float).sum()
        c = int(rng.choice(7, p=p)) if len(hist) <= 10 else int(p.argmax())
        s = play(s, c)
    z, out = result(s), []
    for st, pi, kl in reversed(hist):
        z = -z
        if st not in banned:  # never train on test positions
            x = encode(st)
            out.append((x, pi, z, kl))
            fx = x.reshape(2, 7, 6)[:, ::-1].reshape(-1).copy()
            out.append((fx, pi[::-1].copy(), z, kl))
    return out

def run(net, buf, games, rng, banned, weighted):
    for g in range(1, games + 1):
        buf += self_play(net, rng, banned)
        del buf[:-20000]
        if g % 10 == 0 and len(buf) >= 256:
            p = None
            if weighted:  # half uniform, half proportional to disagreement
                k = np.array([b[3] for b in buf]) + 1e-8
                p = .5 / len(buf) + .5 * k / k.sum()
            for _ in range(60):
                idx = rng.choice(len(buf), 128, p=p)
                net.step(np.stack([buf[i][0] for i in idx]), np.stack([buf[i][1] for i in idx]),
                         np.array([buf[i][2] for i in idx], np.float32))

if __name__ == "__main__":
    seed, t0 = int(sys.argv[1]), time.time()
    test = json.load(open("results/test_set.json"))
    banned = {from_moves(t["moves"]) for t in test}
    banned |= {mirror(s) for s in banned}
    ck = f"results/base_{seed}.pkl"
    if not os.path.exists(ck):
        net, buf, rng = Net(seed), [], np.random.default_rng(seed)
        run(net, buf, BASE, rng, banned, False)
        pickle.dump((net, buf, rng), open(ck, "wb"))
        print("base done", time.time() - t0, evaluate(net, test)["match"], flush=True)
    else:
        out = {"base": None}
        for arm in ("base", "normal", "disagreement"):
            net, buf, rng = pickle.load(open(ck, "rb"))
            if arm != "base":
                run(net, buf, EXTRA, rng, banned, arm == "disagreement")
                pickle.dump(net, open(f"results/{arm}_{seed}.pkl", "wb"))
            out[arm] = {**evaluate(net, test), "vs_random": vs_random(net)}
            print(arm, out[arm], time.time() - t0, flush=True)
        json.dump(out, open(f"results/seed_{seed}.json", "w"), indent=1)
