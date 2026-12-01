// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The guide's generic C++ (docs/guide/cpp.md): a branch-free conditional, storage chosen at run time, a Hessian by
// nested duals, and Jacobians through vector duals. Compiled and run by the tests.
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <print>

#include <Eigen/Core>

#include "lunad/dual.hpp"
#include "lunad/dynamic.hpp"
#include "lunad/eigen.hpp"
#include "lunad/jacobian.hpp"
#include "lunad/real.hpp"
#include "lunad/storage.hpp"
#include "lunad/vector_dual.hpp"

namespace
{

// [select]
// A soft-clipped value: x below 1, 2 - 1 / x above. The comparison gives a mask (bool for double and duals), and
// select keeps the derivative of the branch taken: no `if` on the data.
template< lunad::Real T >
T clipped( const T& x )
{
    return lunad::select( x < 1.0, x, 2.0 - 1.0 / x );
}
// [select]

template< lunad::Real T >
T f( const T& x, const T& y )
{
    return x * lunad::sin( y ) + lunad::sqrt( lunad::square( x ) + lunad::square( y ) );
}

bool close( double a, double b )
{
    return std::abs( a - b ) <= 1e-14 * ( 1.0 + std::abs( b ) );
}

int run()
{
    bool right = true;

    {
        using D = lunad::Dual< double, lunad::Static< 1 > >;
        const D below = clipped( D::variable( 0.5, 0 ) );
        const D above = clipped( D::variable( 2.0, 0 ) );
        right = right && below.d[0] == 1.0 && close( above.d[0], 0.25 ); // 1 / x^2
    }

    // [storage]
    // The number of variables known at run time only: Bounded< 8 > (no allocation, up to 8) or Dynamic (the heap).
    using B = lunad::Dual< double, lunad::Bounded< 8 > >;
    using H = lunad::Dual< double, lunad::Dynamic >;
    const std::size_t n = 2;
    const B zb = f( B::variable( 3.0, 0, n ), B::variable( 4.0, 1, n ) );
    const H zh = f( H::variable( 3.0, 0, n ), H::variable( 4.0, 1, n ) );
    // Every policy gives the same bits.
    const bool same = zb.v == zh.v && zb.d[0] == zh.d[0] && zb.d[1] == zh.d[1];
    // [storage]
    right = right && same;

    // [hessian]
    // Duals of duals: the inner level's columns are the gradient, the outer level's the gradient again, and the
    // outer derivatives of the inner ones the Hessian. Both levels seeded with the same variables.
    using D1 = lunad::Dual< double, lunad::Static< 2 > >;
    using D2 = lunad::Dual< D1, lunad::Static< 2 > >;
    const D2 x = D2::variable( D1::variable( 3.0, 0 ), 0 );
    const D2 y = D2::variable( D1::variable( 4.0, 1 ), 1 );
    const D2 z = f( x, y );
    const double value = lunad::primal( z ); // z.v.v
    const double f_x = z.v.d[0];
    const double f_xx = z.d[0].d[0];
    const double f_xy = z.d[0].d[1]; // = z.d[1].d[0]
    const double f_yy = z.d[1].d[1];
    std::println( "f = {:.6f}, f_x = {:.6f}, Hessian [[{:.6f}, {:.6f}], [., {:.6f}]]", value, f_x, f_xx, f_xy, f_yy );
    // [hessian]
    // f_xx = y^2 / r^3, f_xy = cos( y ) - x y / r^3, f_yy = -x sin( y ) + x^2 / r^3; r = 5.
    right = right && close( f_xx, 16.0 / 125.0 ) && close( f_xy, std::cos( 4.0 ) - 12.0 / 125.0 ) &&
            close( f_yy, -3.0 * std::sin( 4.0 ) + 9.0 / 125.0 ) && z.d[0].d[1] == z.d[1].d[0];

    // [vector]
    // A function of a vector, its Jacobian read back: seed, then jacobian( y ) (row i: the derivatives of y[i]).
    using D3 = lunad::Dual< double, lunad::Static< 3 > >;
    const lunad::Vector< double, 3 > r0{ 1.0, 2.0, 2.0 };
    const auto r = lunad::seed< D3 >( r0 );
    const lunad::Vector< D3, 3 > unit =
        r / lunad::sqrt( lunad::square( r[0] ) + lunad::square( r[1] ) + lunad::square( r[2] ) );
    const Eigen::Matrix3d d_unit = lunad::jacobian( unit ); // ( I - u u^T ) / |r|

    // A vector dual: one value vector and one contiguous Jacobian; a linear map acts on both by one product each.
    const lunad::VectorDual< double, 3, lunad::Static< 3 > > u = lunad::from_elements( unit );
    const Eigen::Matrix3d rotation{ { 0.0, -1.0, 0.0 }, { 1.0, 0.0, 0.0 }, { 0.0, 0.0, 1.0 } };
    const auto turned = rotation * u; // turned.v = A u.v, turned.d = A u.d
    // [vector]
    const Eigen::Vector3d u0 = r0 / 3.0;
    const Eigen::Matrix3d expected = ( Eigen::Matrix3d::Identity() - u0 * u0.transpose() ) / 3.0;
    right = right && ( d_unit - expected ).cwiseAbs().maxCoeff() < 1e-15 &&
            ( turned.d - rotation * expected ).cwiseAbs().maxCoeff() < 1e-15;
    return right ? 0 : 1;
}

} // namespace

int main()
{
    try
    {
        return run();
    }
    catch ( const std::exception& e )
    {
        std::fputs( e.what(), stderr );
        return 2;
    }
}
