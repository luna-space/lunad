// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The derivative storage policies of scalar duals: Static, Bounded, Dynamic (docs/design.md, "Storage").
#include <bit>
#include <cstddef>
#include <cstdint>
#include <random>

#include <catch2/catch_test_macros.hpp>

#include "lunad/dual.hpp"
#include "lunad/dynamic.hpp"
#include "lunad/real.hpp"
#include "lunad/storage.hpp"

#include "test_functions.hpp"

using lunad::Bounded;
using lunad::Dual;
using lunad::Dynamic;
using lunad::Real;
using lunad::Static;
using lunad::test::mixed_expression;

namespace
{

bool same_bits( double a, double b )
{
    return std::bit_cast< std::uint64_t >( a ) == std::bit_cast< std::uint64_t >( b );
}

using DS = Dual< double, Static< 2 > >;
using DB = Dual< double, Bounded< 8 > >;
using DD = Dual< double, Dynamic >;

} // namespace

static_assert( Real< DB > );
static_assert( Real< DD > );
static_assert( Real< Dual< DB, Bounded< 4 > > > );
static_assert( Real< Dual< DD, Dynamic > > );

TEST_CASE( "Static, Bounded and Dynamic storage give bitwise identical results", "[dual][storage]" )
{
    std::mt19937_64 rng{ 17 };
    std::uniform_real_distribution< double > ux{ 0.5, 4.0 };
    std::uniform_real_distribution< double > uy{ -2.0, 2.0 };
    for ( int i{ 0 }; i < 500; ++i )
    {
        const double x{ ux( rng ) };
        const double y{ uy( rng ) };
        const DS s{ mixed_expression( DS::variable( x, 0 ), DS::variable( y, 1 ) ) };
        const DB b{ mixed_expression( DB::variable( x, 0, 2 ), DB::variable( y, 1, 2 ) ) };
        const DD d{ mixed_expression( DD::variable( x, 0, 2 ), DD::variable( y, 1, 2 ) ) };
        REQUIRE( b.columns() == 2 );
        REQUIRE( d.columns() == 2 );
        CHECK( same_bits( b.v, s.v ) );
        CHECK( same_bits( d.v, s.v ) );
        for ( std::size_t c{ 0 }; c < 2; ++c )
        {
            CHECK( same_bits( b.d[c], s.d[c] ) );
            CHECK( same_bits( d.d[c], s.d[c] ) );
        }
    }
}

TEST_CASE( "Operands with different column counts: missing columns are zero", "[dual][storage]" )
{
    // Constants have no columns; variables of different layouts have 2 and 4.
    const DB a{ DB::variable( 2.0, 1, 2 ) };
    const DB b{ DB::variable( 3.0, 3, 4 ) };
    const DB k{ 5.0 };
    CHECK( k.columns() == 0 );

    const DB s{ a + b };
    REQUIRE( s.columns() == 4 );
    CHECK( s.d[1] == 1.0 );
    CHECK( s.d[3] == 1.0 );
    CHECK( s.d[0] == 0.0 );

    const DB p{ a * b }; // d = b.v a.d + a.v b.d
    REQUIRE( p.columns() == 4 );
    CHECK( p.d[1] == 3.0 );
    CHECK( p.d[3] == 2.0 );

    const DB q{ k * a }; // constant as a Dual with zero columns
    REQUIRE( q.columns() == 2 );
    CHECK( q.d[1] == 5.0 );

    const DD e{ DD::variable( 2.0, 1, 2 ) * DD{ 5.0 } + DD::variable( 1.0, 4, 6 ) };
    REQUIRE( e.columns() == 6 );
    CHECK( e.d[1] == 5.0 );
    CHECK( e.d[4] == 1.0 );
}

TEST_CASE( "Bounded storage keeps unused columns zero", "[dual][storage]" )
{
    DB x{ DB::variable( 1.0, 3, 5 ) };
    x.d.resize( 2 ); // drops column 3
    x.d.resize( 5 );
    CHECK( x.d[3] == 0.0 );
    CHECK( lunad::sqrt( x ).d[3] == 0.0 );
}

TEST_CASE( "Nested duals with run-time storage give second derivatives", "[dual][storage]" )
{
    // f = x^2 y: f_xx = 2 y, f_xy = 2 x.
    using Inner = DD;
    using Outer = Dual< Inner, Bounded< 4 > >;
    const Outer x{ Outer::variable( Inner::variable( 3.0, 0, 2 ), 0, 2 ) };
    const Outer y{ Outer::variable( Inner::variable( 5.0, 1, 2 ), 1, 2 ) };
    const Outer f{ lunad::square( x ) * y };
    CHECK( f.v.v == 45.0 );
    CHECK( f.d[0].d[0] == 10.0 );
    CHECK( f.d[0].d[1] == 6.0 );
    CHECK( f.d[1].d[0] == 6.0 );
    CHECK( f.d[1].d[1] == 0.0 );
}
