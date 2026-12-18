import subprocess
import unittest
import numpy as np

from qr import diagnostics, factor, least_squares
from condition import EXE, householder


class QRTests(unittest.TestCase):
    def test_shapes_and_reconstruction(self):
        rng = np.random.default_rng(1)
        for m, n in [(1, 1), (6, 6), (50, 4)]:
            A = rng.normal(size=(m, n))
            original = A.copy()
            Q, R = factor(A)
            self.assertEqual(Q.shape, (m, n))
            self.assertEqual(R.shape, (n, n))
            np.testing.assert_equal(A, original)
            np.testing.assert_equal(np.tril(R, -1), 0)
            self.assertLess(max(diagnostics(A, Q, R)), 1e-13)

    def test_noisy_fit(self):
        rng = np.random.default_rng(2)
        A = rng.normal(size=(30, 5))
        b = rng.normal(size=30)
        expected = np.linalg.lstsq(A, b, rcond=None)[0]
        np.testing.assert_allclose(least_squares(A, b), expected, atol=1e-14)

    def test_second_pass(self):
        A = np.vander(np.linspace(0, 1, 60), 12)
        _, once = diagnostics(A, *factor(A))
        recon, twice = diagnostics(A, *factor(A, 2))
        self.assertLess(twice, once * 1e-4)
        self.assertLess(max(recon, twice), 1e-13)

    def test_invalid_inputs(self):
        for A in (np.ones((3, 2)), np.zeros((3, 1))):
            with self.assertRaises(np.linalg.LinAlgError):
                factor(A)
        for A in ([[1, 2]], [[float("nan")]], [[1j]]):
            with self.assertRaises(ValueError):
                factor(A)

    @unittest.skipUnless(EXE.exists(), "compile factor.cpp first")
    def test_cpp(self):
        rng = np.random.default_rng(3)
        for A in [np.eye(4), np.array([[0.], [-1.]]), rng.normal(size=(41, 7)),
                  np.vander(np.linspace(0, 1, 80), 16)]:
            Q, R = householder(A)
            np.testing.assert_equal(np.tril(R, -1), 0)
            self.assertLess(max(diagnostics(A, Q, R)), 1e-13)
        bad = subprocess.run([str(EXE)], input="2 2\n1 2 1 2", text=True, capture_output=True)
        self.assertNotEqual(bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
