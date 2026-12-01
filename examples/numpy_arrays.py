# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The guide's Python with numpy (docs/guide/python.md): a function of arrays run on arrays of duals, its Jacobian in
one call with a constant input, and seeding by hand. Run by the tests."""

import sys

import numpy as np

import lunad

# [function]
# The two-body acceleration with J2, numpy on arrays: floats, or duals (an object array; numpy calls each dual's
# sqrt, and the operators).
J2, RADIUS = 1.0826261738522e-3, 6378.1363


def acceleration(r, mu):
    r2 = np.sum(r * r)
    z2 = r[2] * r[2] / r2
    k = 1.5 * J2 * RADIUS**2 / r2
    central = -mu / (r2 * np.sqrt(r2))
    return central * r * (1.0 + k * (1.0 - 5.0 * z2) + np.array([0.0, 0.0, 2.0 * k]))
# [function]


r0 = np.array([7000.0, 1000.0, -500.0])
mu = 398600.4415

# [jacobian]
# The value, da/dr ( 3 x 3 ) and da/dmu ( 3 ); with lunad.constant( mu ), da/dr alone.
a, da_dr, da_dmu = lunad.jacobian(acceleration, r0, mu)
a2, da_dr2 = lunad.jacobian(acceleration, r0, lunad.constant(mu))
# [jacobian]

# [by-hand]
# By hand: r as variables 0 .. 2 of 4 and mu as variable 3, then values and derivatives read back.
r = lunad.seed(r0, first=0, columns=4)
m = lunad.Dual.variable(mu, 3, 4)
y = acceleration(r, m)
print(lunad.values(y))
print(lunad.derivatives(y))  # 3 x 4: [ da/dr | da/dmu ]
# [by-hand]

h = 1e-3
fd = np.column_stack([(acceleration(r0 + h * e, mu) - acceleration(r0 - h * e, mu)) / (2 * h) for e in np.eye(3)])
right = np.allclose(da_dr, fd, rtol=1e-8, atol=0) and np.array_equal(a, acceleration(r0, mu))
right = right and np.allclose(da_dmu, a / mu, rtol=1e-15) and np.array_equal(da_dr2, da_dr)
right = right and np.array_equal(lunad.derivatives(y), np.column_stack([da_dr, da_dmu]))
sys.exit(0 if right else 1)
