# Week 6: Perceptron and separability (perceptron.py)

**What it does.** Rosenblatt perceptron with labels +/-1, seeded shuffling each epoch and a pocket copy of the best weights; separability assessed by training errors and a linear-programming feasibility test.

**Why it was designed this way.** Two independent pieces of evidence avoid presuming the answer; the pocket variant gives usable weights on non-separable data.

**How it was verified.** Unit tests on a separable toy problem (converges) and a non-separable one (pocket keeps the best); scipy linprog cross-check.

**Key result.** Not separable: best 131 of 600 errors in 1,000 epochs, LP infeasible; test cost 0.662, the worst model.

**Likely examiner questions**

- *Why are the errors per epoch so noisy?* On non-separable data the update rule never settles; every misclassified row moves the weights.
- *How is a threshold set without probabilities?* By sweeping midpoints of the validation scores for minimum cost.
- *What does the LP test check?* Whether weights exist with y(w.x + b) >= 1 for every row.
