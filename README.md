# SE4050 – Deep Learning · Lab Exercise 2

**Introduction to Backpropagation and Feed-Forward Neural Networks**

Registration number: **IT23212572**

All three notebooks in this repository are committed **with their outputs saved**, so
every table, plot and accuracy figure is visible without re-running anything.

---

## Repository contents

| File | Lab sheet task | What it contains |
|---|---|---|
| `Ex1_Backprop.ipynb` | Task 1 | The step-by-step backpropagation example, plus a study of what happens when the number of iterations (epochs) is increased |
| `Ex2_NN_sample.ipynb` | Task 2 | The one-hidden-layer classifier, plus the required text cell and code cell for the hidden-layer-size sweep, the decision boundaries, and the answers to the two questions |
| `Ex2_Answers.txt` | Task 2 | The answers to the two questions, as a separate text file |
| `Ex3_MLP_with_MNIST_dataset.ipynb` | Task 3 | The MNIST MLP, plus (a) hyper-parameter tuning, (b) L1 and L2 regularization, (c) the class-wise confusion matrix |
| `planar_utils.py`, `testCases.py` | – | Helper modules required by `Ex2_NN_sample.ipynb` |
| `image.png` | – | Figure displayed by the first cell of `Ex1_Backprop.ipynb` |
| `MNIST_WEIGHTS_V1.weights.h5`, `MNIST_WEIGHTS_BEST.weights.h5` | – | Weights saved by `Ex3_MLP_with_MNIST_dataset.ipynb` (baseline and best model) |
| `IT23212572.txt` | Submission | Registration number file containing the repository link — this is the file uploaded to the lab 2 submission link |

> Task 4 (TensorFlow Playground) is marked *optional / no need to submit anything* in
> the lab sheet, so nothing is submitted for it.

---

## Results summary

### Exercise 1 — increasing the number of iterations

Training the 2-2-2 network of Matt Mazur's worked example for longer **does** improve
the prediction, monotonically but with sharply diminishing returns:

| Iterations | Output (target `[0.01, 0.99]`) | Squared error `E` | Accuracy |
|---|---|---|---|
| 1 | `[0.7421, 0.7753]` | 0.29104809 | 52.66 % |
| **100 (original)** | `[0.1768, 0.8776]` | **0.02022598** | **86.04 %** |
| 1 000 | `[0.0446, 0.9569]` | 0.00114635 | 96.62 % |
| 10 000 | `[0.0162, 0.9839]` | 0.00003792 | 99.38 % |
| **50 000** | `[0.0107, 0.9893]` | **0.00000049** | **99.93 %** |

Going from 100 to 50 000 epochs makes the error **≈ 41 000× smaller**. The curve
flattens because the sigmoid saturates — its derivative `a(1−a)` shrinks exactly where
more progress is needed, so the weights have to grow without bound (`W2` goes from
about ±1.8 to ±4.3). Note that this example has a single training example and no test
set, so more epochs can never overfit here — that is *not* true in general, as
Exercise 3 shows.

### Exercise 2 — increasing the number of hidden nodes

| `n_h` | 1 | 2 | 3 | 4 | **5** | 20 | 50 |
|---|---|---|---|---|---|---|---|
| Training accuracy | 67.50 % | 67.25 % | 90.75 % | 90.50 % | **91.25 %** | 90.00 % | 90.75 % |
| Training cost | 0.6328 | 0.5754 | 0.2591 | 0.2226 | 0.2507 | **0.1714** | 0.1735 |
| Held-out test accuracy | 55.00 % | 55.83 % | 80.83 % | 80.83 % | 81.67 % | 80.83 % | 81.67 % |

Three regimes: **underfitting** at 1–2 units (~67 %, the boundary is almost a straight
line), a **sharp jump** at 3 units (+23 pp), then a **plateau with mild overfitting**
from 20 units up — where the training cost keeps falling while accuracy does not
improve. Full answers are in `Ex2_Answers.txt` and in the notebook.

### Exercise 3 — MNIST MLP

| | Test accuracy | Errors / 10 000 |
|---|---|---|
| Original notebook (64-64-32, 10 epochs, batch 32) | 97.31 % | 269 |
| **(a)** best hyper-parameters — 512-256-128 + Dropout 0.3 + BatchNorm + LR schedule | **98.47 %** | **153** |
| **(b)** best with a weight penalty — L1 (λ = 1e-5) | 98.30 % | 170 |

* **(a)** **+1.16 percentage points**, i.e. **43 % of the baseline's errors removed**.
  Width and dropout *together* did the work — width alone mostly increased overfitting
  (the train−test gap grew from 1.26 to 1.49 pp before dropout was added).
* **(b)** L1 and L2 halved the mean weight magnitude (0.0526 → 0.0248), pushed up to
  **61.7 %** of the weights to exactly zero (L1, λ = 1e-4) and cut the overfitting gap
  from 1.33 pp to as little as 0.60 pp — but they did **not** improve accuracy, because
  dropout, batch-norm and early stopping had already dealt with the overfitting. Large
  λ visibly underfits (L2 at 1e-3 drops to 97.19 %).
* **(c)** The confusion matrix shows errors are far from uniform: `1` and `0` reach
  99.2 % recall while `5` and `8` sit at 97.8 %. The biggest single confusion is
  **4 → 9 (10 cases)**, followed by 9 → 4, 5 → 3 and 2 → 7 — all pairs that differ only
  by whether a loop is closed. No class fails systematically.

---

## Environment

The notebooks were executed end-to-end on:

| Package | Version |
|---|---|
| Python | 3.12 |
| NumPy | 2.4 |
| Matplotlib | 3.11 |
| scikit-learn | 1.9 |
| TensorFlow / Keras | 2.20 |

### Running them yourself

```bash
pip install numpy pandas matplotlib scikit-learn tensorflow jupyter
jupyter notebook
```

Then open the notebooks and run **Cell → Run All**. `planar_utils.py`, `testCases.py`
and `image.png` must be in the same directory as the notebooks (they already are in
this repository).

### Notes on the two changes made to the given code

The original notebooks were written for older library versions. Two mechanical changes
were needed to make them run on the versions above; both are marked with a `NOTE`
comment in the notebooks and neither changes any of the mathematics:

1. **NumPy ≥ 2.0** no longer converts a `(1, 1)` array with `float()`, so `.item()` is
   used to extract the scalar in the accuracy calculations of `Ex2_NN_sample.ipynb`.
2. **Keras 3** deprecates `input_shape=` on a layer (an explicit `Input` layer is used
   instead) and requires weight files to end in `.weights.h5`.
