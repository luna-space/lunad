# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""lunad: forward-mode automatic differentiation by dual numbers (Luna Space).

A `Dual` is a value and its derivatives with respect to the independent variables, one column each. A Python function
written with lunad's functions (`lunad.sqrt`, `lunad.sin`, ...) or numpy's (on arrays of duals) and the arithmetic
operators runs on floats and on duals alike, and in duals its value is bitwise the float one.

    import lunad
    value, df_dx, df_dy = lunad.jacobian(f, x, y)   # f's value and a derivative block for each input
    value, grad = lunad.gradient(g, x)
    value, slope = lunad.derivative(h, 0.5)

By hand: `Dual.variable(value, i, n)` is variable i of n, `seed(x)` a vector of variables, and `values(y)` and
`derivatives(y)` read a result back.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ._lunad import (
    Dual,
    __version__,
    abs,  # noqa: A004 (lunad's, for duals and floats)
    acos,
    asin,
    atan,
    atan2,
    cbrt,
    cos,
    cosh,
    cube,
    exp,
    log,
    pow,  # noqa: A004 (lunad's, for duals and floats)
    sin,
    sinh,
    sqrt,
    square,
    tan,
    tanh,
)

__all__ = [
    "Constant",
    "Dual",
    "__version__",
    "abs",
    "acos",
    "asin",
    "atan",
    "atan2",
    "cbrt",
    "constant",
    "cos",
    "cosh",
    "cube",
    "derivative",
    "derivatives",
    "exp",
    "gradient",
    "jacobian",
    "log",
    "pow",
    "seed",
    "sin",
    "sinh",
    "sqrt",
    "square",
    "tan",
    "tanh",
    "values",
]


class Constant:
    """An input of `jacobian` passed to the function as it is, not differentiated (`constant( x )`)."""

    def __init__(self, value: Any):
        self.value = value


def constant(x: Any) -> Constant:
    """x passed to the function unchanged and not differentiated, in `jacobian`, `gradient` and `derivative`."""
    return Constant(x)


def seed(x, first: int = 0, columns: int | None = None) -> np.ndarray:
    """The values x as independent variables: element i a `Dual` with derivative 1 in column first + i, as a numpy
    array of duals (dtype object). `columns`: the number of derivative columns, first + len( x ) by default."""
    x = np.asarray(x, dtype=float).reshape(-1)
    n = first + len(x) if columns is None else columns
    if first + len(x) > n:
        raise ValueError(f"{len(x)} variables from column {first} do not fit in {n} columns")
    return np.array([Dual.variable(float(v), first + i, n) for i, v in enumerate(x)], dtype=object)


def values(y):
    """The value of a dual, or the values of an array or sequence of duals (floats in it pass as they are)."""
    if isinstance(y, Dual):
        return y.value
    if np.ndim(y) == 0:
        return float(y)
    return np.array([e.value if isinstance(e, Dual) else float(e) for e in np.asarray(y, dtype=object).reshape(-1)])


def derivatives(y, columns: int | None = None) -> np.ndarray:
    """The derivative columns of a dual (a vector), or of an array or sequence of duals (a matrix, row i the derivatives
    of y[i]); missing columns, and those of floats, are zero. `columns`: the number of columns, the largest
    otherwise."""
    if isinstance(y, Dual) or np.ndim(y) == 0:
        return _row(y, columns if columns is not None else _columns(y))
    elements = list(np.asarray(y, dtype=object).reshape(-1))
    n = columns if columns is not None else max((_columns(e) for e in elements), default=0)
    return np.array([_row(e, n) for e in elements]).reshape(len(elements), n)


def jacobian(f: Callable[..., Any], *x) -> tuple:
    """f's value at x and its derivative block with respect to each input that is not a `constant`, in one call of f.

    The inputs are floats or one-dimensional arrays of floats; each is seeded with columns of its own, and f, written
    with lunad's or numpy's functions and the operators, is called once with the duals. f returns a scalar or a
    sequence (an array) of scalars. The blocks, for an input of size n and an output of size m: a float for a scalar
    output and a scalar input, a vector of n (the gradient) for a scalar output and a vector input, a vector of m for a
    vector output and a scalar input, an m x n matrix for a vector output and a vector input.

        value, da_dr, da_dmu = lunad.jacobian(acceleration, r, mu)
        value, da_dr = lunad.jacobian(acceleration, r, lunad.constant(mu))
    """
    shapes = [_shape(a) for a in x]
    n = sum(0 if s is None else max(s, 1) for s in shapes)
    if n == 0:
        raise ValueError("lunad.jacobian: nothing to differentiate (every input is a constant)")
    seeded, first, firsts = [], 0, []
    for a, s in zip(x, shapes, strict=True):
        firsts.append(first)
        if s is None:
            seeded.append(a.value)
        elif s == 0:
            seeded.append(Dual.variable(float(a), first, n))
            first += 1
        else:
            seeded.append(seed(a, first, n))
            first += s
    y = f(*seeded)
    scalar = isinstance(y, Dual) or np.ndim(y) == 0
    value = values(y)
    d = derivatives(y, n)
    blocks = []
    for s, c in zip(shapes, firsts, strict=True):
        if s is None:
            continue
        width = max(s, 1)
        block = d[..., c : c + width]
        if s == 0:
            block = float(block[0]) if scalar else block[:, 0].copy()
        blocks.append(block)
    return (value, *blocks)


def gradient(f: Callable[..., Any], *x) -> tuple:
    """A scalar function's value and its gradient blocks (vectors for vector inputs): `jacobian`."""
    return jacobian(f, *x)


def derivative(f: Callable[..., Any], x: float) -> tuple:
    """f( x )'s value and its derivative, for a scalar input: `jacobian( f, x )`."""
    return jacobian(f, x)


def _shape(a) -> int | None:
    """None for a constant, 0 for a scalar, the size of a vector."""
    if isinstance(a, Constant):
        return None
    if np.ndim(a) == 0:
        return 0
    if np.ndim(a) != 1 or len(a) == 0:
        raise ValueError(f"lunad.jacobian: an input of shape {np.shape(a)}: a float or a non-empty one-dimensional array")
    return len(a)


def _columns(e) -> int:
    return e.columns if isinstance(e, Dual) else 0


def _row(e, n: int) -> np.ndarray:
    row = np.zeros(n)
    if isinstance(e, Dual):
        d = e.derivatives[:n]
        row[: len(d)] = d
    return row
