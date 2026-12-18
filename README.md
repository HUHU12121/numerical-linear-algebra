# Numerical linear algebra

A small QR library and a least-squares experiment. The Python routines use SciPy's BLAS wrappers for modified Gram–Schmidt (MGS), projection and triangular solution. The C++ header implements Householder reflections.

## When a small residual is misleading

Take 80 equally spaced points on [0, 1]. Build a Vandermonde matrix with ascending powers and use coefficients 1, −1, 1, −1, … to generate observations. There is no added noise. The exact coefficients are known, so we can measure what the fit gets wrong.

![Orthogonality and coefficient errors with increasing polynomial degree](conditioning.png)

At degree 12, the matrix has a 2-norm condition number of about 6.82 × 10⁸. A single MGS pass gives a relative residual below 10⁻⁸ yet has a relative coefficient error of 1.02.

| Degree 12 | Relative reconstruction error | Orthogonality error | Relative residual | Relative coefficient error |
| --- | ---: | ---: | ---: | ---: |
| MGS | 7.84e-17 | 1.41e-8 | 9.80e-9 | 1.02 |
| MGS twice | 7.26e-17 | 1.56e-15 | 3.37e-16 | 4.34e-9 |
| Householder | 5.81e-16 | 2.30e-15 | 5.81e-16 | 1.11e-9 |

The first factorisation still reconstructs A closely. The trouble shows up when Qᵀ is used to project the data. The columns have lost orthogonality, and solving with an ill-conditioned R amplifies that error. A second pass corrects the projections. Its corrections must also be added to R.

Reconstruction uses the Frobenius norm, orthogonality uses ‖QᵀQ − I‖₂, and the last two columns use vector 2-norms. Exact numbers can vary with floating-point and BLAS implementations.

## Use the Python routines

```python
import numpy as np
from qr import least_squares, factor, diagnostics

x = np.linspace(-1, 1, 20)
A = np.column_stack([np.ones_like(x), x, x*x])
b = 1 + 2*x - 3*x*x
print(least_squares(A, b))   # [1, 2, -3]
Q, R = factor(A, passes=2)
print(diagnostics(A, Q, R))
```

## Run the experiment

```sh
python -m pip install -r requirements.txt
c++ -std=c++17 -O2 factor.cpp -o factor
python -m unittest -v
python condition.py
```

On Windows compile with `cl /std:c++17 /EHsc /O2 factor.cpp` from the x64 developer prompt. The cross-language test skips if the binary is missing. The experiment requires it.

To use the C++ implementation separately, include `householder.hpp` and call `qr::householder(A)` with a row-major vector of rows. It returns a thin Q and a square R. The executable reads the row and column counts followed by the matrix entries, then prints Q followed by R.

Both implementations assume finite, real matrices with at least as many rows as columns. They reject small pivots relative to the largest input column norm. This unpivoted test is sensitive to column scaling. For a rank-deficient fit use a rank-revealing solver.
