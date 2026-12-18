"""How much does the residual tell us about errors in the coefficients?"""
import os
from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
import numpy as np
from qr import factor, diagnostics

EXE = Path(__file__).resolve().with_name("factor.exe" if os.name == "nt" else "factor")


def householder(A):
    m, n = A.shape
    data = f"{m} {n}\n" + " ".join(map(str, A.ravel()))
    out = subprocess.check_output([str(EXE)], input=data, text=True)
    rows = np.fromstring(out, sep=" ").reshape(m+n, n)
    return rows[:m], rows[m:]


def experiment():
    methods = {"MGS": lambda a: factor(a, 1), "MGS twice": lambda a: factor(a, 2),
               "Householder": householder}
    results = {name: [] for name in methods}
    degrees = range(2, 16)
    x = np.linspace(0, 1, 80)
    print("degree  condition     method         reconstruction  orthogonality  residual    coeff_error")
    for d in degrees:
        A = np.vander(x, d+1, increasing=True)
        truth = (-1.)**np.arange(d+1)
        b = A @ truth
        for name, method in methods.items():
            Q, R = method(A)
            recon, orth = diagnostics(A, Q, R)
            c = np.linalg.solve(R, Q.T @ b)
            results[name].append((orth, np.linalg.norm(c-truth)/np.linalg.norm(truth)))
            res = np.linalg.norm(A@c-b)/np.linalg.norm(b)
            print(f"{d:3}   {np.linalg.cond(A):11.3e}   {name:13}  {recon:11.3e}    {orth:11.3e}"
                  f"     {res:11.3e} {results[name][-1][1]:11.3e}")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for (name, values), color, marker in zip(results.items(), ["#b44a2c", "#00766d", "#3d4883"], "o^s"):
        for j, ax in enumerate(axes):
            ax.semilogy(degrees, np.array(values)[:, j], marker+"-", ms=4, color=color, label=name)
    for ax, title in zip(axes, ["Loss of orthogonality", "Relative coefficient error"]):
        ax.set(xlabel="Polynomial degree", title=title)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False)
    fig.savefig("conditioning.png", dpi=160)


if __name__ == "__main__":
    experiment()
