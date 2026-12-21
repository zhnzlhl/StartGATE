"""Local CPU unit tests for exact Shapley, antithetic permutation SHAP, and Spearman helpers."""
from __future__ import annotations

import itertools
import math
import pathlib
import sys
import unittest

import numpy as np

PKG = pathlib.Path(__file__).resolve().parents[1]
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

import src.shap877_attribution as mod


def _nonlinear_game(z: np.ndarray) -> float:
    """Synthetic 5-variable game with pairwise & 3-way nonlinear interactions."""
    return float(
        1.7 * z[0]
        - 0.9 * z[1]
        + 0.4 * z[2]
        + 2.1 * z[0] * z[1]
        - 1.3 * z[1] * z[3]
        + 0.8 * z[0] * z[2] * z[4]
        + 0.5 * math.sin(z[3] + 0.7 * z[4])
    )


class TestShapMath(unittest.TestCase):
    def test_exact_shapley_weights_sum_to_one(self):
        for m in range(1, 7):
            w = mod.exact_shapley_weights(m)
            # Each feature j has C(m-1, s) subsets of size s
            total = sum(math.comb(m - 1, s) * w[s] for s in range(m))
            self.assertAlmostEqual(total, 1.0, places=12)

    def test_exact_shapley_5_modalities_against_permutations(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(5,))
        bgs = rng.normal(size=(4, 5))
        values_2m = np.empty((4, 32), dtype=np.float64)
        for bi in range(4):
            for mask in range(32):
                vec = np.array([x[j] if (mask & (1 << j)) else bgs[bi, j] for j in range(5)])
                values_2m[bi, mask] = _nonlinear_game(vec)

        phi_exact = mod.compute_exact_shapley_from_coalitions(values_2m, 5)

        # Brute force average over all 5! = 120 permutations
        phi_perm = np.zeros(5, dtype=np.float64)
        all_perms = list(itertools.permutations(range(5)))
        for bi in range(4):
            for perm in all_perms:
                prev = _nonlinear_game(bgs[bi])
                cur = bgs[bi].copy()
                for j in perm:
                    cur[j] = x[j]
                    nxt = _nonlinear_game(cur)
                    phi_perm[j] += (nxt - prev) / (4 * len(all_perms))
                    prev = nxt

        np.testing.assert_allclose(phi_exact, phi_perm, rtol=1e-12, atol=1e-12)
        expected_diff = float((values_2m[:, 31] - values_2m[:, 0]).mean())
        self.assertAlmostEqual(float(phi_exact.sum()), expected_diff, places=12)

    def test_antithetic_permutation_shap_telescoping_and_unbiased(self):
        # 6 features total: column 2 inactive, 5 active features
        active_cols = [0, 1, 3, 4, 5]
        rng = np.random.default_rng(7)
        x = rng.normal(size=(6,))
        b = rng.normal(size=(6,))

        def game6(v: np.ndarray) -> float:
            # Col 2 is intentionally ignored (inactive)
            return _nonlinear_game(np.array([v[0], v[1], v[3], v[4], v[5]]))

        perms = mod.build_antithetic_permutations(active_cols, n_pairs=60, seed=123)
        self.assertEqual(len(perms), 120)
        # Verify antithetic pairing
        for k in range(0, len(perms), 2):
            self.assertEqual(perms[k + 1], list(reversed(perms[k])))

        v_start = game6(b)
        v_end = game6(x)
        inter = np.empty((len(perms), len(active_cols) - 1), dtype=np.float64)
        for pi, perm in enumerate(perms):
            cur = b.copy()
            for step, col in enumerate(perm[:-1]):
                cur[col] = x[col]
                inter[pi, step] = game6(cur)

        phi, h1, h2 = mod.aggregate_permutation_shap(v_start, v_end, inter, perms, n_cols=6)
        self.assertEqual(phi[2], 0.0)
        self.assertEqual(h1[2], 0.0)
        self.assertEqual(h2[2], 0.0)
        self.assertAlmostEqual(float(phi.sum()), v_end - v_start, places=12)
        self.assertAlmostEqual(float(h1.sum()), v_end - v_start, places=12)
        self.assertAlmostEqual(float(h2.sum()), v_end - v_start, places=12)

        # Compare against exact 2^5 Shapley on active features
        values_2m = np.empty(32, dtype=np.float64)
        for mask in range(32):
            vec = b.copy()
            for j, col in enumerate(active_cols):
                if mask & (1 << j):
                    vec[col] = x[col]
            values_2m[mask] = game6(vec)
        exact_active = mod.compute_exact_shapley_from_coalitions(values_2m, 5)
        np.testing.assert_allclose(phi[active_cols], exact_active, rtol=0.05, atol=0.05)

    def test_spearman_corr(self):
        x = np.array([1.0, 2.0, 2.0, 4.0, np.nan])
        y = np.array([10.0, 20.0, 20.0, 40.0, 99.0])
        r = mod.spearman_corr(x, y)
        self.assertIsNotNone(r)
        self.assertAlmostEqual(r, 1.0, places=12)
        self.assertIsNone(mod.spearman_corr(np.ones(5), y))


if __name__ == '__main__':
    unittest.main(verbosity=2)
