# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The guide's first program in Python (docs/guide/getting-started.md): a function written once, run on floats and on
duals; a derivative by hand, the gradient in one call. Run by the tests."""

import math
import sys

import lunad


# [function]
# f( x, y ) = x sin( y ) + sqrt( x^2 + y^2 ), with lunad's functions: on floats or on duals.
def f(x, y):
    return x * lunad.sin(y) + lunad.sqrt(x * x + y * y)
# [function]


# [by-hand]
# x and y as variables 0 and 1 of 2.
x = lunad.Dual.variable(3.0, 0, 2)
y = lunad.Dual.variable(4.0, 1, 2)
z = f(x, y)
print(f"f = {z.value:.6f}, df/dx = {z.derivatives[0]:.6f}, df/dy = {z.derivatives[1]:.6f}")
assert z.value == f(3.0, 4.0)  # the float computation's value, to the bit
# [by-hand]

# [one-call]
# The same in one call: the value, then one block per input.
value, df_dx, df_dy = lunad.jacobian(f, 3.0, 4.0)
# [one-call]

right = abs(df_dx - (math.sin(4.0) + 0.6)) < 1e-15 and abs(df_dy - (3.0 * math.cos(4.0) + 0.8)) < 1e-15
sys.exit(0 if right and value == z.value and df_dx == z.derivatives[0] else 1)
