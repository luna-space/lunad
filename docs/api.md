# Python API

The package `lunad`'s functions, from their docstrings. `lunad.Dual` and lunad's elementary functions (`lunad.sqrt`,
`lunad.sin`, ...) are the compiled module's: they are described in the guide's [Python](guide/python.md) page and its
[reference](guide/reference.md). The C++ API is documented in its headers (`include/lunad/`) and the same reference.

## Derivatives in one call

```{eval-rst}
.. autofunction:: lunad.jacobian

.. autofunction:: lunad.gradient

.. autofunction:: lunad.derivative

.. autofunction:: lunad.constant
```

## Seeding and reading back

```{eval-rst}
.. autofunction:: lunad.seed

.. autofunction:: lunad.values

.. autofunction:: lunad.derivatives
```
