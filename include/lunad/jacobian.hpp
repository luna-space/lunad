// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// Vectors of duals (Vector< Dual< S, G >, M >): seeding independent variables, and reading value parts, Jacobians and
// gradients back (docs/design.md, (5), (6)). Callable on a CUDA device with Static and Bounded storage.
//
//   const auto x = seed< Dual< double, Static< 6 > > >( x0 ); // x0 as variables 0 .. 5
//   const auto y = f( x );
//   const Eigen::Matrix< double, 6, 6 > phi = jacobian( y ); // row i: derivatives of y[i]
#include <cstddef>

#include "lunad/config.hpp"
#include "lunad/dual.hpp"
#include "lunad/eigen.hpp"
#include "lunad/real.hpp"
#include "lunad/storage.hpp"
#include "lunad/vector_dual.hpp"

namespace lunad
{

namespace detail
{

template< class D >
struct DualParts;

template< HasRealTraits S, DerivativePolicy G >
struct DualParts< Dual< S, G > >
{
    using Scalar = S;
    using Policy = G;
};

} // namespace detail

// x as independent variables (docs/design.md, (5)): element i has value x[i] and derivative column first + i.
// D = Dual< S, Static< N > > has N columns. For Bounded and Dynamic storage, `columns` sets the column count
// (0: first + M).
template< class D, int M >
[[nodiscard]] LUNAD_HD Vector< D, M > seed(
    const Vector< typename detail::DualParts< D >::Scalar, M >& x, std::size_t first = 0, std::size_t columns = 0 )
{
    using G = detail::DualParts< D >::Policy;
    const std::size_t n = columns != 0 ? columns : first + static_cast< std::size_t >( M );
    Vector< D, M > y;
    for ( int i = 0; i < M; ++i )
    {
        const std::size_t column = first + static_cast< std::size_t >( i );
        if constexpr ( G::is_static )
        {
            y[i] = D::variable( x[i], column );
        }
        else
        {
            y[i] = D::variable( x[i], column, n );
        }
    }
    return y;
}

// Value parts: bitwise the result of the same computation in S (docs/design.md, rule 1).
template< HasRealTraits S, DerivativePolicy G, int M >
[[nodiscard]] LUNAD_HD Vector< S, M > values( const Vector< Dual< S, G >, M >& y )
{
    return from_elements( y ).v;
}

// Derivative parts as a matrix: row i holds the derivative columns of y[i] (docs/design.md, (6); with y = x( t ) and
// x0 seeded, the state transition matrix). M x N for Static< N >; for Bounded and Dynamic storage, as many columns as
// the element with the most.
template< HasRealTraits S, DerivativePolicy G, int M >
[[nodiscard]] LUNAD_HD auto jacobian( const Vector< Dual< S, G >, M >& y )
{
    return from_elements( y ).d;
}

// The derivative columns of a scalar as a column vector (the gradient when the variables were seeded with
// seed()).
template< HasRealTraits S, std::size_t N >
[[nodiscard]] LUNAD_HD Vector< S, static_cast< int >( N ) > gradient( const Dual< S, Static< N > >& y )
{
    Vector< S, static_cast< int >( N ) > g;
    for ( std::size_t i = 0; i < N; ++i )
    {
        g[static_cast< Eigen::Index >( i )] = y.d[i];
    }
    return g;
}

} // namespace lunad
