# Machine learning the Kosterlitz–Thouless transition of the 2D XY model

This repository contains the code for Project 2 of the ML Primer, WiSe 26/27.
The code simulates the 2D XY model with the Metropolis algorithm [1].
It then uses SVMs and neural networks to find the Kosterlitz–Thouless temperature T_KT ≈ 0.893 [2, 3].
Task 3 compares the neural networks with the results of Beach et al. [4].

## Requirements

You must have Python 3.13 and these packages:

- numpy
- scipy
- matplotlib
- scikit-learn
- torch

To install the packages, type this command:

```
pip install numpy scipy matplotlib scikit-learn torch
```

If a CUDA GPU is available, `task3_nn.py` uses it. If not, it uses the CPU.

## Folders

| Folder | Contents |
|---|---|
| `src/` | The Python scripts and the figure style |
| `data/` | The dataset. Git does not keep this folder. |
| `results/` | The results of Task 2 and Task 3 (`.json` and `.npz`) |
| `figures/` | The figures. Git does not keep this folder. |

The scripts find these folders themselves. You can start them from any folder.

## Scripts

| Script | Task | Output |
|---|---|---|
| `src/code3.py` | 1 | Simulation and figures for L = 16, 32, 64 |
| `src/code3.py dataset` | 1 | Training set and test set in `data/` |
| `src/task2_tune.py` | 2 | The best C and gamma for each SVM kernel (shown on the screen) |
| `src/task2_svm.py` | 2 | SVMs with linear, polynomial and RBF kernel |
| `src/task3_nn.py` | 3 | Fully connected network and CNN in PyTorch |
| `src/cover.py` | 4 | The background image of the title slide |

These files do not make output themselves:

| File | Contents |
|---|---|
| `src/analysis.py` | Functions for Task 2 and Task 3: load the data, encode the input, estimate T_KT |
| `src/paths.py` | The paths of the folders |
| `src/figures.mplstyle` | The style of all figures |

## Procedure

Type the commands in the repository folder. Do the steps in this sequence.

1. Make the figures of Task 1 (approximately 4 minutes):

   ```
   python src/code3.py
   ```

2. Make the dataset (approximately 7 minutes):

   ```
   python src/code3.py dataset
   ```

3. Train the SVMs (approximately 13 minutes):

   ```
   python src/task2_svm.py
   ```

4. Train the neural networks (approximately 1 minute on a GPU):

   ```
   python src/task3_nn.py
   ```

5. Make the title image:

   ```
   python src/cover.py
   ```

Steps 3 to 5 need the dataset from step 2. Step 4 also needs the results of step 3.
Step 1 is independent. You can do it at any time.

`task2_tune.py` is not necessary for these steps. Its results are already in `task2_svm.py`.
To do the tuning again (approximately 6 minutes), type this command:

```
python src/task2_tune.py
```

To draw the figures again without new training, add `plot`:

```
python src/task2_svm.py plot
python src/task3_nn.py plot
```

The simulation uses random numbers without a fixed seed. Thus a new dataset gives results that are a little different.

## References

1. N. Metropolis, A. W. Rosenbluth, M. N. Rosenbluth, A. H. Teller and E. Teller,
   "Equation of state calculations by fast computing machines", J. Chem. Phys. **21**, 1087 (1953).
   https://doi.org/10.1063/1.1699114
2. J. M. Kosterlitz and D. J. Thouless, "Ordering, metastability and phase transitions in two-dimensional systems",
   J. Phys. C: Solid State Phys. **6**, 1181 (1973). https://doi.org/10.1088/0022-3719/6/7/010
3. M. Hasenbusch, "The two-dimensional XY model at the transition temperature: a high-precision Monte Carlo study",
   J. Phys. A: Math. Gen. **38**, 5869 (2005). https://arxiv.org/abs/cond-mat/0502556 (source of T_KT = 1/1.1199 = 0.8929)
4. M. J. S. Beach, A. Golubeva and R. G. Melko, "Machine learning vortices at the Kosterlitz–Thouless transition",
   Phys. Rev. B **97**, 045207 (2018). https://doi.org/10.1103/PhysRevB.97.045207

## License

MIT. Refer to the file `LICENSE`.
