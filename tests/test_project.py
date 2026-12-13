import os
import numpy as np, pytest
from game import START, play, result, legal, from_moves
from model import Net, search, encode
from evaluate import solve

def test_start(): assert legal(START) == list(range(7)) and result(START) is None
def test_vertical_win(): assert result(from_moves("1212121")) == -1
def test_horizontal_win(): assert result(from_moves("1122334")) == -1
def test_diagonal_win(): assert result(from_moves("12233434454")) == -1
def test_full_column():
    s = from_moves("111111")
    assert 0 not in legal(s)
    with pytest.raises(AssertionError): play(s, 0)
def test_encode(): assert encode(from_moves("44")).sum() == 2
def test_search_takes_win():
    assert search(Net(0), from_moves("121212"), 200)[0].argmax() == 0
@pytest.mark.skipif(not os.path.exists("solver/c4solver"), reason="run setup.sh")
def test_solver_sees_win():
    assert solve(["121212"])["121212"][0] == 1
