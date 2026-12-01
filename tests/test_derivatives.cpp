// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Derivatives in one call (lunad/derivatives.hpp): every result equals seeding by hand, bitwise.
#include <cmath>

#include <catch2/catch_test_macros.hpp>

#include "lunad/derivatives.hpp"
#include "lunad/dual.hpp"
#include "lunad/eigen.hpp"
#include "lunad/jacobian.hpp"
#include "lunad/real.hpp"

namespace
{

using Mat3d = Eigen::Matrix3d;
using Vec3d = Eigen::Vector3d;
template< class T >
using Vec3 = lunad::Vector< T, 3 >;

// |r|^2 in one fixed order for every scalar type (Eigen's squaredNorm may vectorise for double alone).
template< class T >
T squared_norm( const Vec3< T >& r )
{
    return lunad::square( r[0] ) + lunad::square( r[1] ) + lunad::square( r[2] );
}

const auto f = []( const auto& x ) { return lunad::sin( x ) * lunad::exp( 0.5 * x ); };

const auto acceleration = []( const auto& r, const auto& mu )
{
    using T = std::remove_cvref_t< decltype( r[0] ) >;
    const T r2 = squared_norm( Vec3< T >{ r } );
    const T k = -mu / ( r2 * lunad::sqrt( r2 ) );
    return Vec3< T >{ k * r };
};

const auto potential = []( const auto& r )
{
    using T = std::remove_cvref_t< decltype( r[0] ) >;
    return 398600.4415 / lunad::sqrt( squared_norm( Vec3< T >{ r } ) );
};

Vec3d r0()
{
    return Vec3d{ 7000.0, 1000.0, -500.0 };
}
constexpr double mu0 = 398600.4415;

} // namespace

TEST_CASE( "lunad::derivative: scalar function", "[derivatives]" )
{
    const auto [y, dy] = lunad::derivative( f, 0.7 );
    using D1 = lunad::Dual< double, lunad::Static< 1 > >;
    const D1 manual = f( D1::variable( 0.7, 0 ) );
    CHECK( y == manual.v );
    CHECK( dy == manual.d[0] );
    CHECK( std::fabs( dy - ( std::cos( 0.7 ) + 0.5 * std::sin( 0.7 ) ) * std::exp( 0.35 ) ) < 1e-15 );
}

TEST_CASE( "lunad::jacobian: blocks per input, constants, bitwise equal to seeding by hand", "[derivatives]" )
{
    using D4 = lunad::Dual< double, lunad::Static< 4 > >;
    const auto manual = acceleration( lunad::seed< D4 >( r0() ), D4::variable( mu0, 3 ) );
    const auto j = lunad::jacobian( manual );

    const auto [a, da_dr, da_dmu] = lunad::jacobian( acceleration, r0(), mu0 );
    static_assert( std::is_same_v< std::remove_cvref_t< decltype( da_dr ) >, Mat3d > );
    static_assert( std::is_same_v< std::remove_cvref_t< decltype( da_dmu ) >, Vec3d > );
    CHECK( a == lunad::values( manual ) );
    CHECK( da_dr == j.leftCols< 3 >() );
    CHECK( da_dmu == j.col( 3 ) );

    // mu as a constant: three columns only.
    using D3 = lunad::Dual< double, lunad::Static< 3 > >;
    const auto manual3 = acceleration( lunad::seed< D3 >( r0() ), mu0 );
    const auto [a3, da_dr3] = lunad::jacobian( acceleration, r0(), lunad::constant( mu0 ) );
    CHECK( a3 == a );
    CHECK( da_dr3 == lunad::jacobian( manual3 ) );
}

TEST_CASE( "lunad::gradient and mixed shapes", "[derivatives]" )
{
    const auto [u, du] = lunad::gradient( potential, r0() );
    static_assert( std::is_same_v< std::remove_cvref_t< decltype( du ) >, Vec3d > );
    CHECK( u == potential( r0() ) );
    CHECK( ( du - acceleration( r0(), mu0 ) ).cwiseAbs().maxCoeff() <= 1e-15 * du.cwiseAbs().maxCoeff() );

    // Two scalar inputs, scalar output: two doubles.
    const auto [z, dz_dx, dz_dy] =
        lunad::gradient( []( const auto& x, const auto& y ) { return x * y + lunad::sin( x ); }, 2.0, 3.0 );
    CHECK( z == 6.0 + std::sin( 2.0 ) );
    CHECK( dz_dx == 3.0 + std::cos( 2.0 ) );
    CHECK( dz_dy == 2.0 );

    // Scalar input, vector output: a column.
    const auto [p, dp] = lunad::jacobian(
        []( const auto& t )
        { return lunad::Vector< std::remove_cvref_t< decltype( t ) >, 2 >{ lunad::cos( t ), lunad::sin( t ) }; }, 0.3 );
    static_assert( std::is_same_v< std::remove_cvref_t< decltype( dp ) >, lunad::Vector< double, 2 > > );
    CHECK( p[0] == std::cos( 0.3 ) );
    CHECK( dp[0] == -std::sin( 0.3 ) );
    CHECK( dp[1] == std::cos( 0.3 ) );

    // An Eigen expression of the inputs is evaluated while the inputs exist.
    const auto [twice, d_twice] = lunad::jacobian( []( const auto& r ) { return 2.0 * r; }, r0() );
    CHECK( twice == 2.0 * r0() );
    CHECK( d_twice == 2.0 * Mat3d::Identity() );
}
