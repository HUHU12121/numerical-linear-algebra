"""Thin QR and least squares for real, full-column-rank matrices."""
import numpy as np
from scipy.linalg.blas import daxpy, ddot, dnrm2, dscal, dtrsv, dgemv


def factor(A, passes=1):
    """Modified Gram-Schmidt. A second pass reorthogonalises each new column."""
    if passes not in (1, 2):
        raise ValueError("use one or two passes")
    if np.iscomplexobj(A):
        raise ValueError("real inputs only")
    Q = np.array(A, dtype=float, order="F", copy=True)
    if Q.ndim != 2 or Q.shape[0] < Q.shape[1] or Q.shape[1] == 0:
        raise ValueError("expected a non-empty tall or square matrix")
    if not np.isfinite(Q).all():
        raise ValueError("non-finite input")
    m, n = Q.shape
    R = np.zeros((n, n), order="F")
    scale = max(dnrm2(Q[:, j]) for j in range(n))
    tolerance = np.finfo(float).eps * m * scale
    for j in range(n):
        v = Q[:, j]
        for _ in range(passes):
            for i in range(j):
                projection = ddot(Q[:, i], v)
                R[i, j] += projection
                v = daxpy(Q[:, i], v, a=-projection)
        R[j, j] = dnrm2(v)
        if R[j, j] <= tolerance:
            raise np.linalg.LinAlgError(f"column {j} is numerically dependent")
        Q[:, j] = dscal(1 / R[j, j], v)
    return Q, R


def least_squares(A, b, passes=2):
    """Solve min ||Ax - b||_2 for one right-hand side."""
    Q, R = factor(A, passes)
    if np.iscomplexobj(b):
        raise ValueError("real inputs only")
    b = np.asarray(b, dtype=float)
    if b.shape != (Q.shape[0],) or not np.isfinite(b).all():
        raise ValueError("invalid right-hand side")
    return dtrsv(R, dgemv(1, Q, b, trans=1))


def diagnostics(A, Q, R):
    reconstruction = np.linalg.norm(A - Q @ R, "fro") / np.linalg.norm(A, "fro")
    orthogonality = np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1]), 2)
    return reconstruction, orthogonality
