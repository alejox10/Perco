# Perco

Perco simulates Bernoulli bond percolation on an open square lattice with
`L` vertices per side. Each nearest-neighbor bond is independently open with
probability `p`. The crossing label is the maximum number of vertex-disjoint
open paths from the left boundary to the right boundary. For `L = 1` the
single vertex counts as a length-zero crossing.

Run these commands from the repository root with Python 3.9 or later.

```sh
python -m simulation.bonds --size 6 --p 0.5 --samples 5
python -m simulation.bonds --size 6 --p 0.5 --samples 5 | python -m simulation.crossings
python -m training.linear train --size 6 --p 0.35 0.5 0.65 --model model.json
python -m simulation.bonds --size 6 --p 0.5 --samples 5 | python -m training.linear predict --model model.json | python -m simulation.crossings
```

Each line is a JSON realization. The horizontal and vertical arrays store
binary bond states in row-major order, indexed by the left and upper endpoint
respectively. Both arrays have `L * (L - 1)` entries. The exact checker
appends `crossings`. Prediction appends `predicted_crossings` and expects the
same lattice size used for training.

The checker uses max flow with capacity one per vertex, including boundary
vertices. The baseline uses multinomial logistic regression on the raw bond
states. Training generates exact labels and reports held-out exact-count
accuracy, mean absolute error, and the accuracy of always predicting the
most frequent training label. Each example uses a uniformly chosen supplied
probability. Use different sizes and probability ranges to assess performance
in the regimes you care about.
