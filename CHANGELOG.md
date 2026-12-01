# Changelog

Every version of lunad, the newest first. The equations and rules are those of [docs/design.md](docs/design.md).

## 0.1.0 (2026-12-01)

The first release: the automatic differentiation of Luna Space's flight dynamics engine, as a library of its own.

- `Dual< V, G >`: forward-mode duals with the storage policies `Static< N >`, `Bounded< Max >` and `Dynamic`; the
  chain rule (1) to (4) for the arithmetic and the elementary functions (`sqrt`, `cbrt`, `sin`, `cos`, `tan`, `asin`,
  `acos`, `atan`, `atan2`, `exp`, `log`, `abs`, `pow`, `square`, `cube`), values bitwise those of the plain computation
  (rule 1), comparisons on values and `select` (rule 2), `primal` (rule 3); nested duals for higher derivatives.
- The `Real` concept and `RealTraits`, by which a user's own scalar type joins.
- Vector duals (`VectorDual`): a value vector and one contiguous Jacobian, linear maps (7), `to_elements` and
  `from_elements`; Eigen's `NumTraits` for duals; `seed`, `values`, `jacobian` and `gradient` (5), (6).
- Derivatives in one call: `jacobian( f, x... )`, `gradient( f, x... )`, `derivative( f, x )`, `constant( x )`.
- `std::format` for duals (`format.hpp`).
- Device code (`LUNAD_HD`): the scalar duals checked on a CUDA device against the host, bit for bit (the `cuda`
  preset).
