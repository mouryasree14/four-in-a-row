"""Play against the trained AI: python play.py"""
from game import START, play, result, legal
from search_model import load
from model import search

def show(s, ai_turn):
    ai = s[0] if ai_turn else s[0] ^ s[1]
    for r in range(5, -1, -1):
        print(" ".join(("O" if ai >> (c * 7 + r) & 1 else "X") if s[1] >> (c * 7 + r) & 1 else "." for c in range(7)))
    print("1 2 3 4 5 6 7\n")

net, s, ai_turn = load(), START, False
while result(s) is None:
    show(s, ai_turn)
    if ai_turn:
        c = int(search(net, s, 400)[0].argmax())
    else:
        t = input("Your column (1-7): ").strip()
        if not t.isdigit() or int(t) - 1 not in legal(s):
            print("Invalid or full column. Choose another.\n")
            continue
        c = int(t) - 1
    s, ai_turn = play(s, c), not ai_turn
show(s, ai_turn)
print("Draw" if result(s) == 0 else "You win!" if ai_turn else "AI wins")
