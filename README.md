# Four in a Row AI Lab

A retro pixel-style Four in a Row game where you play a friend or a self-trained neural network, plus a small research experiment on how that AI learns.

**Play online:** https://mouryasree14.github.io/four-in-a-row/

## Features
- Play against the AI (Easy, Medium, Hard) or a friend on the same device
- Custom player names and colours
- Points, win streaks and flashing winning pieces
- Undo, and an optional view of the AI's search

## Play offline
Open `index.html` in any modern browser. No installation is needed.

## Research question
Does extra training on positions where the network and its search disagree reduce mistakes, compared with the same amount of normal training?

## Method
- Small NumPy network with 50 search simulations per move
- 4,000 self-play games, then 2,000 more for each training method
- Tested on 600 positions against a perfect solver
- 3 random seeds

## Results

| Model | Correct moves (mean of 3 seeds) |
|---|---|
| Base | 80.4% |
| Normal extra training | 78.8% |
| Disagreement retraining | 79.3% |

Disagreement retraining showed **no clear benefit**. Neither kind of extra training beat the base model, and high-disagreement positions had fewer mistakes, not more.


## Run the Python version
Needs Python 3.9+.

```bash
pip install -r requirements.txt
python play.py       # play in the terminal
python report.py     # results table and graph
python -m pytest -q  # tests (solver test is skipped without the solver)
```

## Retrain the models
Needs Linux, macOS or WSL, with git, make, g++ and curl.

```bash
sh setup.sh                          # downloads and builds the solver
OMP_NUM_THREADS=1 python train.py 0  # first run: base model
OMP_NUM_THREADS=1 python train.py 0  # second run: compare both methods
```

Repeat for seeds 1 and 2. To start again from zero, delete `results/base_*.pkl`. Only load `.pkl` files you trust.

## Project structure

| File | Purpose |
|---|---|
| `index.html` | Web game |
| `game.py` | Game rules |
| `model.py` | Neural network and search |
| `train.py` | Self-play and training |
| `evaluate.py` | Scoring against the solver |
| `play.py` | Terminal game |
| `results/` | Scores, models and graph |

## Limitations
The network is small, and there are only 3 seeds. Test positions come from random play.

## Related work
- Silver et al. (2018), AlphaZero
- Wu (2019), [KataGo](https://arxiv.org/abs/1902.10565)

## Credits
Perfect solver by [Pascal Pons](https://github.com/PascalPons/connect4) (AGPL-3.0), downloaded separately. Built with AI assistance.
