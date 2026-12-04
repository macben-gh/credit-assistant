# Week 7: MLP, backpropagation and gradient check (mlp.py, gradcheck.py)

**What it does.** One tanh hidden layer and a sigmoid output; cross-entropy plus L2; hand-derived backpropagation; Xavier initialisation; hand-written Adam with mini-batches and early stopping on validation loss.

**Why it was designed this way.** The smallest network that can model interactions; early stopping and L2 limit overfitting on 600 rows.

**How it was verified.** Central-difference gradient check (eps 1e-5, float64, L2 on); grid over hidden units {4, 8, 16} and lambda {0, 0.001, 0.01} by validation cost; comparison with all models over five seeds.

**Key result.** Worst max relative error 2.42e-07 (W1; above the 1e-7 aim, below 1e-5), norm-relative 7.5e-11; test cost 0.576 (0.063), no better than logistic regression.

**Likely examiner questions**

- *Derive dL/dz2.* For sigmoid output with cross-entropy, dL/dz2 = (p - y)/n.
- *Why tanh?* Zero-centred and smooth, which suits Xavier initialisation and the gradient check.
- *Would you deploy the MLP?* No: no measurable gain, less transparent, and no admissible A* bound.
