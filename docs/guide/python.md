# Python

## `lunad.Dual`

`lunad.Dual` is a value and its derivative columns, any number of them (lunad's `Dynamic` storage). Make variables with
`Dual.variable( value, i, n )` (variable `i` of `n`), or a constant or any dual with `Dual( value, derivatives )`. A dual
has `value`, `derivatives` (a numpy array, a copy) and `columns`.

- **Arithmetic**: `+ - * /` between duals and with numbers; `x ** p` for a constant exponent, `x ** y` for a dual
  one (`x > 0`) and `c ** x` for a constant base; `-x`, `abs( x )`.
- **Comparisons** compare values and give a `bool`, so `if`, `min` and `max` work; they choose a branch, and the
  derivatives are those of the branch taken.
- **Functions**: `lunad.sqrt`, `cbrt`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `exp`, `log`, `abs`, `pow`,
  `sinh`, `cosh`, `tanh`, `square` and `cube` take a dual or a float, so that one function runs on both. Python's `math` functions refuse duals
  (a `TypeError`): they would take the value and drop the derivatives.
- **Formatting**: `repr( x )` is `Dual(1.5, [1.0, 0.0])`, `str( x )` is `1.5 [1, 0]`, and `format( x, ".3f" )` is
  `1.500 [1.000, 0.000]`, the spec applied to every number.

The value of a dual computation is the float computation's, to the bit, for the same operations.

## numpy

numpy arrays of duals (`dtype=object`) work with numpy's arithmetic, sums and products (`np.sum`, `@`, `np.dot`) and its
functions `np.sqrt`, `np.cbrt`, `np.sin`, `np.cos`, `np.tan`, `np.arcsin`, `np.arccos`, `np.arctan`, `np.arctan2`,
`np.exp`, `np.log`, `np.sinh`, `np.cosh`, `np.tanh`, `np.abs`, `np.square` and `np.power`, which call each dual's method or operator of that name. So a function of numpy arrays runs on
arrays of duals unchanged:

<!-- example: examples/numpy_arrays.py#function -->
```python
# The two-body acceleration with J2, numpy on arrays: floats, or duals (an object array; numpy calls each dual's
# sqrt, and the operators).
J2, RADIUS = 1.0826261738522e-3, 6378.1363


def acceleration(r, mu):
    r2 = np.sum(r * r)
    z2 = r[2] * r[2] / r2
    k = 1.5 * J2 * RADIUS**2 / r2
    central = -mu / (r2 * np.sqrt(r2))
    return central * r * (1.0 + k * (1.0 - 5.0 * z2) + np.array([0.0, 0.0, 2.0 * k]))
```

Not numpy's linear algebra (`np.linalg`): it calls LAPACK, which takes floats alone.

## Jacobians in one call

`lunad.jacobian( f, *x )` seeds each input (a float, or a one-dimensional array of floats) in columns of its own, calls
`f` once and returns the value and one block per input: a float for a scalar output and a scalar input, a vector for a
scalar output and a vector input (the gradient) or for a vector output and a scalar input, a matrix for a vector output
and a vector input. `lunad.constant( x )` passes an input through undifferentiated (any object: a float, an array, a
table of coefficients).

<!-- example: examples/numpy_arrays.py#jacobian -->
```python
# The value, da/dr ( 3 x 3 ) and da/dmu ( 3 ); with lunad.constant( mu ), da/dr alone.
a, da_dr, da_dmu = lunad.jacobian(acceleration, r0, mu)
a2, da_dr2 = lunad.jacobian(acceleration, r0, lunad.constant(mu))
```

`lunad.gradient( f, *x )` is the same call, named for a scalar function; `lunad.derivative( f, x )` for a scalar input.

## By hand

`lunad.seed( x, first=0, columns=None )` makes an array of variables in columns `first ...`; `lunad.values( y )` and
`lunad.derivatives( y, columns=None )` read a dual, or an array of them, back (floats in it read as constants):

<!-- example: examples/numpy_arrays.py#by-hand -->
```python
# By hand: r as variables 0 .. 2 of 4 and mu as variable 3, then values and derivatives read back.
r = lunad.seed(r0, first=0, columns=4)
m = lunad.Dual.variable(mu, 3, 4)
y = acceleration(r, m)
print(lunad.values(y))
print(lunad.derivatives(y))  # 3 x 4: [ da/dr | da/dmu ]
```

## Speed

Each operation on a dual is a call into the compiled module: about 90 ns with a few columns, about 1 µs with three
hundred (a float operation in Python: under 10 ns; measured on one core of an x86-64 workstation). That is quick enough
for functions of tens to thousands of operations (a force model, a constraint, a cost); for derivatives inside long
loops, write the loop in C++ with `Static` duals, where an operation is the arithmetic on its columns, inlined, with no
call and no allocation.
