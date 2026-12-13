"""Connect Four on bitboards. A state is (stones of side to move, all stones)."""
W, H = 7, 6
START = (0, 0)

def legal(s):
    return [c for c in range(W) if not s[1] >> (c * 7 + H - 1) & 1]

def play(s, c):
    cur, mask = s
    assert c in legal(s), "illegal move"
    new = mask | (mask + (1 << c * 7))
    return (cur ^ mask, new)

def won(stones):
    for d in (1, 7, 6, 8):
        m = stones & (stones >> d)
        if m & (m >> 2 * d):
            return True
    return False

def result(s):
    """For the side to move: -1 lost, 0 draw, None not over."""
    if won(s[0] ^ s[1]):
        return -1
    return None if legal(s) else 0

def from_moves(moves):
    s = START
    for ch in moves:
        s = play(s, int(ch) - 1)
    return s
