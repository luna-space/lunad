# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The Python package: Dual's arithmetic and functions against analytic derivatives and differences, values bitwise those
of floats, numpy on arrays of duals, and the derivatives in one call."""

import math
import unittest

import numpy as np

import lunad
from lunad import Dual


def mixed(x, y):
    """Every arithmetic form and most functions, smooth for x in [0.5, 4], y in [-2, 2] (generic: floats or duals)."""
    r = lunad.sqrt(lunad.square(x) + lunad.square(y))
    f = r * lunad.sin(x) / lunad.exp(y) - lunad.atan2(y, x)
    f = f + 2.0 * lunad.log(lunad.abs(x)) - lunad.cos(y) / 3.0
    f = f - (lunad.pow(r, 1.5) + 1.0 / (2.0 + lunad.atan(x * y)))
    f = f * (0.5 - lunad.cbrt(y + 3.0))
    f = f / (2.0 + lunad.tan(0.1 * x))
    return f + (4.0 - lunad.asin(0.1 * y) * lunad.acos(0.2 * x))


def central(f, x, h=1e-4):
    return (-f(x + 2 * h) + 8 * f(x + h) - 8 * f(x - h) + f(x - 2 * h)) / (12 * h)


class TestDual(unittest.TestCase):
    def test_variable_and_parts(self):
        x = Dual.variable(1.5, 1, 3)
        self.assertEqual(x.value, 1.5)
        self.assertEqual(list(x.derivatives), [0.0, 1.0, 0.0])
        self.assertEqual(x.columns, 3)
        self.assertEqual(repr(x), "Dual(1.5, [0.0, 1.0, 0.0])")
        self.assertEqual(str(Dual(1.5, [1.0, 0.0])), "1.5 [1, 0]")
        self.assertEqual(format(Dual(1.5, [1.0]), ".2f"), "1.50 [1.00]")
        self.assertEqual(Dual(2.0).columns, 0)
        with self.assertRaises(ValueError):
            Dual.variable(1.0, 3, 3)

    def test_arithmetic(self):
        x, y = Dual.variable(1.5, 0, 2), Dual.variable(-0.5, 1, 2)
        for f, dx, dy in (
            (x + y, 1.0, 1.0),
            (x - y, 1.0, -1.0),
            (x * y, -0.5, 1.5),
            (x / y, 1.0 / -0.5, -1.5 / 0.25),
            (2.0 * x + 1, 2.0, 0.0),
            (3 - x, -1.0, 0.0),
            (1.0 / x, -1.0 / 2.25, 0.0),
            (-x, -1.0, 0.0),
            (x**2, 3.0, 0.0),
            (2.0**x, math.log(2.0) * 2.0**1.5, 0.0),
        ):
            self.assertAlmostEqual(f.derivatives[0], dx, places=14)
            self.assertAlmostEqual(f.derivatives[1], dy, places=14)

    def test_functions_against_differences(self):
        for x0, y0 in ((0.7, -1.3), (2.5, 0.4), (3.9, 1.8)):
            x, y = Dual.variable(x0, 0, 2), Dual.variable(y0, 1, 2)
            f = mixed(x, y)
            self.assertAlmostEqual(f.derivatives[0], central(lambda t: mixed(t, y0), x0), places=7)
            self.assertAlmostEqual(f.derivatives[1], central(lambda t: mixed(x0, t), y0), places=7)

    def test_hyperbolic_and_variable_exponent(self):
        x, y = Dual.variable(0.7, 0, 2), Dual.variable(-1.2, 1, 2)
        for f, value, slope in (
            (lunad.sinh, math.sinh, math.cosh),
            (lunad.cosh, math.cosh, math.sinh),
            (lunad.tanh, math.tanh, lambda t: 1.0 - math.tanh(t) ** 2),
        ):
            self.assertEqual(f(x).value, value(0.7))
            self.assertEqual(f(0.7), value(0.7))
            self.assertAlmostEqual(f(x).derivatives[0], slope(0.7), places=15)
        r = lunad.seed([0.5, 2.0])
        np.testing.assert_allclose(lunad.derivatives(np.tanh(r)), np.diag(1.0 - np.tanh([0.5, 2.0]) ** 2), rtol=1e-15)
        np.testing.assert_allclose(lunad.derivatives(np.sinh(r) + np.cosh(r)), np.diag(np.exp([0.5, 2.0])), rtol=1e-15)
        p = x**y  # a variable exponent: x > 0
        self.assertEqual(p.value, 0.7**-1.2)
        np.testing.assert_allclose(p.derivatives, [-1.2 * 0.7**-2.2, 0.7**-1.2 * math.log(0.7)], rtol=1e-15)
        self.assertEqual(lunad.pow(x, y).derivatives.tolist(), p.derivatives.tolist())
        q = lunad.pow(2.0, y)
        self.assertEqual(q.value, 2.0**-1.2)
        np.testing.assert_allclose(q.derivatives, [0.0, math.log(2.0) * 2.0**-1.2], rtol=1e-15)

    def test_values_bitwise(self):
        for x0, y0 in ((0.7, -1.3), (2.5, 0.4), (3.9, 1.8)):
            self.assertEqual(mixed(Dual.variable(x0, 0, 2), Dual.variable(y0, 1, 2)).value, mixed(x0, y0))
            # Python's own operators and math functions give the same values as lunad's on floats.
            self.assertEqual(lunad.sin(x0) * lunad.exp(y0), math.sin(x0) * math.exp(y0))
            self.assertEqual((Dual.variable(x0, 0, 1) ** 1.5).value, x0**1.5)

    def test_comparisons_on_values(self):
        x, y = Dual.variable(1.0, 0, 1), Dual(2.0)
        self.assertTrue(x < y and y > 1.5 and 0.5 < x and x <= 1.0 and x == 1.0 and x != y)
        self.assertEqual(max(x, y).value, 2.0)
        self.assertEqual(abs(Dual.variable(-2.0, 0, 1)).derivatives[0], -1.0)
        self.assertEqual(abs(Dual.variable(0.0, 0, 1)).derivatives[0], 1.0)

    def test_columns_of_different_counts(self):
        a, b = Dual(1.0, [1.0]), Dual(2.0, [0.0, 0.0, 3.0])
        self.assertEqual(list((a + b).derivatives), [1.0, 0.0, 3.0])
        self.assertEqual(list((a * 2.0 + 5.0).derivatives), [2.0])

    def test_no_silent_float(self):
        with self.assertRaises(TypeError):
            math.sin(Dual.variable(1.0, 0, 1))  # a float function would drop the derivatives


class TestNumpy(unittest.TestCase):
    def test_arrays_of_duals(self):
        r = lunad.seed([3.0, 4.0, 12.0])
        n = np.sqrt(np.sum(r * r))  # numpy calls Dual.sqrt on an object
        self.assertEqual(n.value, 13.0)
        np.testing.assert_allclose(n.derivatives, [3.0 / 13, 4.0 / 13, 12.0 / 13], rtol=1e-15)
        u = np.sin(r) + np.exp(-r) * np.arctan(r)
        self.assertEqual(lunad.derivatives(u).shape, (3, 3))
        np.testing.assert_array_equal(lunad.values(u), np.sin([3.0, 4.0, 12.0]) + np.exp(-np.array([3.0, 4.0, 12.0])) *
                                      np.arctan([3.0, 4.0, 12.0]))
        m = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, -1.0]])
        y = m @ r
        np.testing.assert_array_equal(lunad.derivatives(y), m)

    def test_seed_values_derivatives(self):
        x = lunad.seed([1.0, 2.0], first=1, columns=4)
        np.testing.assert_array_equal(lunad.derivatives(x), [[0, 1, 0, 0], [0, 0, 1, 0]])
        np.testing.assert_array_equal(lunad.values(x), [1.0, 2.0])
        self.assertEqual(lunad.values(2.5), 2.5)
        np.testing.assert_array_equal(lunad.derivatives([Dual(1.0, [2.0]), 3.0]), [[2.0], [0.0]])
        with self.assertRaises(ValueError):
            lunad.seed([1.0, 2.0], first=3, columns=4)


def acceleration(r, mu):
    r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2]
    return -mu / (r2 * lunad.sqrt(r2)) * np.asarray(r)


class TestJacobian(unittest.TestCase):
    def test_blocks_and_shapes(self):
        r, mu = np.array([7000.0, 1000.0, -500.0]), 398600.4415
        a, da_dr, da_dmu = lunad.jacobian(acceleration, r, mu)
        n2 = r @ r
        expected = -mu / n2**1.5 * (np.eye(3) - 3.0 * np.outer(r, r) / n2)
        np.testing.assert_allclose(da_dr, expected, rtol=1e-13, atol=1e-20)
        np.testing.assert_allclose(da_dmu, a / mu, rtol=1e-15)
        np.testing.assert_array_equal(a, acceleration(r, mu))  # the value bitwise the float computation's
        self.assertEqual(da_dr.shape, (3, 3))
        self.assertEqual(da_dmu.shape, (3,))
        a2, da_dr2 = lunad.jacobian(acceleration, r, lunad.constant(mu))
        np.testing.assert_array_equal(da_dr2, da_dr)
        np.testing.assert_array_equal(a2, a)

    def test_gradient_and_derivative(self):
        u, du = lunad.gradient(lambda r: 398600.4415 / lunad.sqrt(r[0] * r[0] + r[1] * r[1]), [3.0, 4.0])
        self.assertEqual(u, 398600.4415 / 5.0)
        np.testing.assert_allclose(du, -398600.4415 / 125.0 * np.array([3.0, 4.0]), rtol=1e-15)
        y, dy = lunad.derivative(lambda t: lunad.sin(t) * lunad.exp(t), 0.5)
        self.assertEqual(y, math.sin(0.5) * math.exp(0.5))
        self.assertAlmostEqual(dy, (math.cos(0.5) + math.sin(0.5)) * math.exp(0.5), places=15)
        self.assertIsInstance(dy, float)
        p, dp = lunad.derivative(lambda t: [lunad.cos(t), lunad.sin(t), 1.0], 0.3)
        np.testing.assert_array_equal(dp, [-math.sin(0.3), math.cos(0.3), 0.0])
        _, dx, dy2 = lunad.jacobian(lambda x, y: x * y + lunad.sin(x), 2.0, 3.0)
        self.assertAlmostEqual(dx, 3.0 + math.cos(2.0), places=15)
        self.assertEqual(dy2, 2.0)

    def test_errors(self):
        with self.assertRaises(ValueError):
            lunad.jacobian(lambda c: c, lunad.constant(1.0))
        with self.assertRaises(ValueError):
            lunad.jacobian(lambda m: m, np.eye(2))


if __name__ == "__main__":
    unittest.main()
