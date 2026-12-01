// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// Eigen with duals (docs/design.md, "Eigen"): Eigen::NumTraits for scalar duals, so that Eigen's fixed-size vectors
// and matrices of duals work, products and sums of duals with their primal type, and the vector and matrix aliases
// lunad's own signatures use. Callable on a CUDA device with fixed-size Eigen types.
//
// Eigen's reductions (dot, squaredNorm) may evaluate in another order for duals than for double (vectorised), so
// their values may differ in the last bits; code that needs the values bitwise equal writes its sums out.

#include <Eigen/Core>

#include "lunad/dual.hpp"
#include "lunad/real.hpp"
#include "lunad/storage.hpp"

namespace lunad
{

template< class T, int N >
using Vector = Eigen::Matrix< T, N, 1 >;

template< class T, int R, int C >
using Matrix = Eigen::Matrix< T, R, C >;

} // namespace lunad

namespace Eigen
{

template< lunad::HasRealTraits T, lunad::DerivativePolicy G >
struct NumTraits< lunad::Dual< T, G > > : NumTraits< T >
{
    using D = lunad::Dual< T, G >;
    using Real = D;
    using NonInteger = D;
    using Nested = D;
    using Literal = D;

    // Costs guide Eigen's unrolling: one value plus the columns (estimated for run-time sizes).
    static constexpr int columns_estimate = []
    {
        if constexpr ( G::is_static )
        {
            return static_cast< int >( G::capacity );
        }
        else
        {
            return 16;
        }
    }();

    enum // NOLINT(cppcoreguidelines-use-enum-class): Eigen requires an unscoped enum here
    {
        IsComplex = 0,
        IsInteger = 0,
        IsSigned = 1,
        RequireInitialization = 1,
        ReadCost = ( columns_estimate + 1 ) * NumTraits< T >::ReadCost,
        AddCost = ( columns_estimate + 1 ) * NumTraits< T >::AddCost,
        MulCost = ( 2 * columns_estimate + 1 ) * NumTraits< T >::MulCost
    };

    static D epsilon() { return D{ NumTraits< T >::epsilon() }; }

    static D dummy_precision() { return D{ NumTraits< T >::dummy_precision() }; }

    static D highest() { return D{ NumTraits< T >::highest() }; }

    static D lowest() { return D{ NumTraits< T >::lowest() }; }
};

// Products and sums of duals with their primal type (Matrix3d * Vector3< Dual >, 2.0 * Vector3< Dual >).
template< lunad::HasRealTraits T, lunad::DerivativePolicy G, class BinaryOp >
struct ScalarBinaryOpTraits< lunad::Dual< T, G >, lunad::PrimalOf< T >, BinaryOp >
{
    using ReturnType = lunad::Dual< T, G >;
};

template< lunad::HasRealTraits T, lunad::DerivativePolicy G, class BinaryOp >
struct ScalarBinaryOpTraits< lunad::PrimalOf< T >, lunad::Dual< T, G >, BinaryOp >
{
    using ReturnType = lunad::Dual< T, G >;
};

} // namespace Eigen
