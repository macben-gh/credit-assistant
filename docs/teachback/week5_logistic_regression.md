# Week 5: Logistic regression and thresholds (logistic.py, metrics.py)

**What it does.** Batch gradient descent on cross-entropy plus L2 (bias unpenalised), fixed step 1/L, stop at gradient norm 1e-6; thresholds compared: theoretical 1/6 and the validation-optimal sweep 0.01 to 0.99.

**Why it was designed this way.** The model is transparent and additive, which also makes the A* heuristic exact. A step of 1/L guarantees a non-increasing loss without tuning.

**How it was verified.** Monotone loss test, gradient check (max relative error 3.0e-08), and scikit-learn agreement to 1.6e-06.

**Key result.** lambda = 1, 353 epochs, validation cost 0.355 at threshold 0.3; 1/6 gave 0.700 (rejects all).

**Likely examiner questions**

- *Why not use 1/6?* It assumes calibrated probabilities; the regularised scores were compressed.
- *Why was lambda so large?* Validation cost chose it; the grid was extended so the optimum is interior.
- *How would you calibrate?* Fit Platt scaling or isotonic regression on a held-out calibration set.
