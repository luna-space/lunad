// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Vector-valued duals, a structure of arrays (lunad/vector_dual.hpp; docs/design.md, "Vector duals").
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "lunad/dual.hpp"
#include "lunad/dynamic.hpp"
#include "lunad/eigen.hpp"
#include "lunad/vector_dual.hpp"

using Catch::Matchers::WithinAbs;
using lunad::Bounded;
using lunad::Dynamic;
using lunad::Static;
using lunad::VectorDual;

namespace
{

using Vec3d = Eigen::Vector3d;
using Vec6d = Eigen::Matrix< double, 6, 1 >;
using Mat3d = Eigen::Matrix3d;
using Mat6d = Eigen::Matrix< double, 6, 6 >;

bool same_bits( double a, double b )
{
    return std::bit_cast< std::uint64_t >( a ) == std::bit_cast< std::uint64_t >( b );
}

Mat3d rotation( double angle )
{
    const double c{ std::cos( angle ) };
    const double s{ std::sin( angle ) };
    return Mat3d{ { c, -s, 0.0 }, { s, c, 0.0 }, { 0.0, 0.0, 1.0 } };
}

} // namespace

TEST_CASE( "Seeding a vector variable gives an identity block", "[vector_dual]" )
{
    using V = VectorDual< double, 6, Static< 7 > >;
    const Vec6d x0{ 7000.0, 0.0, 0.0, 0.0, 7.5, 0.0 };
    const V x{ V::seed( x0, 0, 7 ) };
    CHECK( x.columns() == 7 );
    CHECK( x.v == x0 );
    CHECK( x.d.leftCols< 6 >() == Mat6d::Identity() );
    CHECK( x.d.col( 6 ).isZero() );

    // Bounded and Dynamic: the column count is chosen at run time.
    using B = VectorDual< double, 6, Bounded< 32 > >;
    const B b{ B::seed( x0, 10, 20 ) };
    CHECK( b.columns() == 20 );
    CHECK( b.d.block< 6, 6 >( 0, 10 ) == Mat6d::Identity() );
    CHECK( b.d.leftCols( 10 ).isZero() );
}

TEST_CASE( "Element access and conversion to and from arrays of duals are exact", "[vector_dual]" )
{
    using V = VectorDual< double, 3, Dynamic >;
    std::mt19937_64 rng{ 29 };
    std::uniform_real_distribution< double > u{ -1.0, 1.0 };
    V x{ Vec3d{ u( rng ), u( rng ), u( rng ) }, V::zero_jacobian( 11 ) };
    for ( Eigen::Index c{ 0 }; c < 11; ++c )
    {
        x.d.col( c ) = Vec3d{ u( rng ), u( rng ), u( rng ) };
    }

    const auto e = lunad::to_elements( x );
    for ( int i{ 0 }; i < 3; ++i )
    {
        CHECK( e[i].v == x.v[i] );
        REQUIRE( e[i].columns() == 11 );
        for ( std::size_t c{ 0 }; c < 11; ++c )
        {
            CHECK( e[i].d[c] == x.d( i, static_cast< Eigen::Index >( c ) ) );
        }
    }
    const V back{ lunad::from_elements( e ) };
    CHECK( back.v == x.v );
    CHECK( back.d == x.d );
}

TEST_CASE( "Linear maps act on value and Jacobian; values equal the plain product", "[vector_dual]" )
{
    using V = VectorDual< double, 3, Static< 7 > >;
    using A = Eigen::Matrix< lunad::Dual< double, Static< 7 > >, 3, 1 >;
    std::mt19937_64 rng{ 31 };
    std::uniform_real_distribution< double > u{ -1e4, 1e4 };
    for ( int i{ 0 }; i < 200; ++i )
    {
        const Mat3d r{ rotation( u( rng ) ) };
        const Vec3d p{ u( rng ), u( rng ), u( rng ) };
        V x{ V::seed( p, 2, 7 ) };
        x.d.col( 6 ) = Vec3d{ u( rng ), u( rng ), u( rng ) }; // a parameter column
        const V y{ r * x };
        const Vec3d plain{ r * p };
        for ( int k{ 0 }; k < 3; ++k )
        {
            CHECK( same_bits( y.v[k], plain[k] ) );
        }
        CHECK( y.d.block< 3, 3 >( 0, 2 ) == r );
        // Same result as the array-of-duals route, up to rounding.
        const A ya{ r * lunad::to_elements( x ) };
        for ( int k{ 0 }; k < 3; ++k )
        {
            for ( int c{ 0 }; c < 7; ++c )
            {
                CHECK_THAT( ya[k].d[static_cast< std::size_t >( c )], WithinAbs( y.d( k, c ), 1e-11 ) );
            }
        }
    }
}

TEST_CASE( "Sums with different column counts and scalar operations", "[vector_dual]" )
{
    using V = VectorDual< double, 3, Bounded< 16 > >;
    const Vec3d p{ 1.0, 2.0, 3.0 };
    const V a{ V::seed( p, 0, 3 ) };
    const V b{ V::seed( p, 5, 8 ) };
    const V s{ a + 2.0 * b - b / 2.0 };
    REQUIRE( s.columns() == 8 );
    CHECK( s.v == 2.5 * p );
    CHECK( s.d.block< 3, 3 >( 0, 0 ) == Mat3d::Identity() );
    CHECK( s.d.block< 3, 3 >( 0, 5 ) == 1.5 * Mat3d::Identity() );
    CHECK( ( -s ).d( 0, 0 ) == -1.0 );
    const V c{ Vec3d{ 1.0, 1.0, 1.0 } }; // constant, no columns
    CHECK( ( s - c ).columns() == 8 );
    CHECK( ( s - c ).v[2] == 6.5 );
}
