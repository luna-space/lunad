// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The README's example, checked: a function's Jacobian in one call, and a derivative by seeding a dual by hand.
#include <cmath>
#include <cstdio>
#include <exception>
#include <print>
#include <type_traits>

#include "lunad/derivatives.hpp"
#include "lunad/dual.hpp"
#include "lunad/eigen.hpp"
#include "lunad/real.hpp"
#include "lunad/storage.hpp"

// [readme]
// A function generic over its scalar type: the two-body acceleration a = -mu r / |r|^3.
const auto acceleration = []( const auto& r, const auto& mu )
{
    using T = std::remove_cvref_t< decltype( r[0] ) >;
    const T r2 = lunad::square( r[0] ) + lunad::square( r[1] ) + lunad::square( r[2] );
    return lunad::Vector< T, 3 >{ ( -mu / ( r2 * lunad::sqrt( r2 ) ) ) * r };
};

namespace
{

int run()
{
    // The value and one derivative block per input: da/dr ( 3 x 3 ) and da/dmu ( 3 ).
    const lunad::Vector< double, 3 > r{ 7000.0, 1000.0, -500.0 };
    const double mu = 398600.4415;
    const auto [a, da_dr, da_dmu] = lunad::jacobian( acceleration, r, mu );

    // By hand: x as variable 0 of 1, then any expression of it.
    using D = lunad::Dual< double, lunad::Static< 1 > >;
    const D x = D::variable( 0.5, 0 );
    const D y = lunad::sin( x ) * lunad::exp( x ); // y.v = sin( 0.5 ) e^0.5, y.d[0] = ( cos + sin )( 0.5 ) e^0.5
    // [readme]

    // da/dr = -mu / |r|^3 ( I - 3 r r^T / |r|^2 ); da/dmu = a / mu.
    const double n2 = r.squaredNorm();
    const Eigen::Matrix3d expected =
        -mu / ( n2 * std::sqrt( n2 ) ) * ( Eigen::Matrix3d::Identity() - 3.0 * r * r.transpose() / n2 );
    const bool jacobian_right = ( da_dr - expected ).cwiseAbs().maxCoeff() <= 1e-12 * expected.cwiseAbs().maxCoeff();
    const bool parameter_right = ( da_dmu - a / mu ).cwiseAbs().maxCoeff() <= 1e-15 * a.cwiseAbs().maxCoeff() / mu;
    const double slope = ( std::cos( 0.5 ) + std::sin( 0.5 ) ) * std::exp( 0.5 );
    const bool derivative_right =
        std::abs( y.d[0] - slope ) <= 1e-15 * slope && y.v == std::sin( 0.5 ) * std::exp( 0.5 );
    std::println( "da/dr[0][0] = {:.6e}, da/dmu[0] = {:.6e}, y' = {:.15f}", da_dr( 0, 0 ), da_dmu[0], y.d[0] );
    return jacobian_right && parameter_right && derivative_right ? 0 : 1;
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
