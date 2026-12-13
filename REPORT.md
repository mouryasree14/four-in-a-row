# Report

## Question
Does extra training that favours positions where search disagrees with the network
reduce mistakes, compared with the same amount of normal training?

## Method
- 84-128-128-8 NumPy network, 50 search simulations per move.
- 4000 base self-play games, then 2000 more per arm from the same checkpoint.
- Disagreement: KL(search policy || network prior). The weighted arm samples half
  uniformly and half in proportion to it. Both arms take the same number of training steps.
- Test: 600 random positions (8-27 stones) where move choice changes the outcome,
  excluded (with mirrors) from training. A move is correct if it keeps the best win/draw/loss.
- 3 seeds.

## Results (mean of 3 seeds)
| Model | Correct moves | Std |
|---|---|---|
| Base | 80.4% | 1.3 |
| Normal extra training | 78.8% | 1.4 |
| Disagreement retraining | 79.3% | 2.1 |

Disagreement minus normal, per seed: +1.0, +1.0, -0.5 points.
Mistake rate in the top quarter by disagreement: 2-4%. Other positions: about 26%.

![Mistake map](results/mistake_map.png)

## Conclusion
- No clear benefit from disagreement retraining.
- Extra training of either kind did not beat the base model.
- High disagreement marked positions the search got right, not ones it got wrong.
  A possible reason is that search corrects the network there; this was not tested.

## Limitations
Small network, few games and seeds. Test positions come from random play.
Disagreement is measured on the final move choice with the same search.
Retraining reweights stored positions; it does not generate new games from them.
