"""Small policy+value network in NumPy, plus PUCT search."""
import numpy as np
from game import legal, play, result

BITS = np.array([c * 7 + r for c in range(7) for r in range(6)], dtype=np.uint64)

def encode(s):
    a = (np.uint64(s[0]) >> BITS) & np.uint64(1)
    b = (np.uint64(s[0] ^ s[1]) >> BITS) & np.uint64(1)
    return np.concatenate([a, b]).astype(np.float32)

class Net:
    def __init__(self, seed=0, h=128):
        r = np.random.default_rng(seed)
        shapes = [(84, h), (h, h), (h, 8)]
        self.p = []
        for i, o in shapes:
            self.p += [(r.standard_normal((i, o)) * np.sqrt(2 / i)).astype(np.float32), np.zeros(o, np.float32)]
        self.m = [np.zeros_like(x) for x in self.p]
        self.v = [np.zeros_like(x) for x in self.p]
        self.t = 0

    def forward(self, x):
        w1, b1, w2, b2, w3, b3 = self.p
        a = np.maximum(x @ w1 + b1, 0)
        b = np.maximum(a @ w2 + b2, 0)
        return a, b, b @ w3 + b3

    def predict(self, s):
        o = self.forward(encode(s))[2]
        moves = legal(s)
        l = o[moves]
        e = np.exp(l - l.max())
        return moves, e / e.sum(), float(np.tanh(o[7]))

    def step(self, x, pi, z, lr=1e-3):
        w1, b1, w2, b2, w3, b3 = self.p
        a, b, o = self.forward(x)
        e = np.exp(o[:, :7] - o[:, :7].max(1, keepdims=True))
        val = np.tanh(o[:, 7])
        d = np.empty_like(o)
        d[:, :7] = e / e.sum(1, keepdims=True) - pi
        d[:, 7] = 2 * (val - z) * (1 - val ** 2)
        d /= len(x)
        db = (d @ w3.T) * (b > 0)
        da = (db @ w2.T) * (a > 0)
        grads = [x.T @ da, da.sum(0), a.T @ db, db.sum(0), b.T @ d, d.sum(0)]
        self.t += 1
        for i, g in enumerate(grads):
            g = g + 1e-4 * self.p[i]
            self.m[i] = .9 * self.m[i] + .1 * g
            self.v[i] = .999 * self.v[i] + .001 * g * g
            self.p[i] -= lr * (self.m[i] / (1 - .9 ** self.t)) / (np.sqrt(self.v[i] / (1 - .999 ** self.t)) + 1e-8)

class Node:
    __slots__ = "s", "prior", "n", "w", "kids"
    def __init__(self, s, prior=1.0):
        self.s, self.prior, self.n, self.w, self.kids = s, prior, 0, 0.0, None

def expand(node, net):
    moves, p, v = net.predict(node.s)
    node.kids = {c: Node(play(node.s, c), float(q)) for c, q in zip(moves, p)}
    return v

def search(net, s, sims, rng=None):
    """Returns visit share and network prior for each of the 7 columns."""
    root = Node(s)
    expand(root, net)
    prior = np.zeros(7, np.float32)
    for c, k in root.kids.items():
        prior[c] = k.prior
    if rng is not None:  # exploration noise in self-play
        for k, n in zip(root.kids.values(), rng.dirichlet([1.0] * len(root.kids))):
            k.prior = .75 * k.prior + .25 * n
    for _ in range(sims):
        node, path = root, [root]
        while node.kids:
            sq = 1.5 * (node.n + 1) ** .5
            node = max(node.kids.values(), key=lambda k: (-k.w / k.n if k.n else 0) + sq * k.prior / (1 + k.n))
            path.append(node)
        r = result(node.s)
        v = r if r is not None else expand(node, net)
        for x in reversed(path):
            x.n += 1
            x.w += v
            v = -v
    visits = np.zeros(7, np.float32)
    for c, k in root.kids.items():
        visits[c] = k.n
    return visits / visits.sum(), prior
