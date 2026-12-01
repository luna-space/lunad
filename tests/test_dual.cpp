// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Tests of lunad/real.hpp and lunad/dual.hpp (docs/design.md, (1) to (4), rules 1 and 2).
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <random>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "lunad/dual.hpp"
#include "lunad/real.hpp"

#include "test_functions.hpp"
#include "two_body_dual.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using lunad::Dual;
using lunad::Real;
using lunad::Static;
using lunad::test::mixed_expression;

namespace
{

using D1 = Dual< double, Static< 1 > >;
using D2 = Dual< double, Static< 2 > >;
using D3 = Dual< double, Static< 3 > >;

bool same_bits( double a, double b )
{
    return std::bit_cast< std::uint64_t >( a ) == std::bit_cast< std::uint64_t >( b );
}

// Complex-step derivative: Im f(x + i h) / h, exact to rounding for analytic f (h = 1e-200).
template< class F >
double complex_step( F f, double x )
{
    constexpr double h{ 1e-200 };
    return std::imag( f( std::complex< double >{ x, h } ) ) / h;
}

// Fourth-order central difference, h = 1e-3: truncation ~h^4 f^(5), rounding ~1e-16 / h.
template< class F >
double central_difference( F f, double x )
{
    constexpr double h{ 1e-3 };
    return ( -f( x + 2.0 * h ) + 8.0 * f( x + h ) - 8.0 * f( x - h ) + f( x - 2.0 * h ) ) / ( 12.0 * h );
}

} // namespace

// ---- concept -------------------------------------------------------------------------------------

static_assert( Real< double > );
static_assert( Real< float > );
static_assert( Real< D1 > );
static_assert( Real< Dual< double, Static< 6 > > > );
static_assert( Real< Dual< float, Static< 3 > > > );
static_assert( Real< Dual< Dual< double, Static< 2 > >, Static< 2 > > > );
static_assert( !Real< int > );
static_assert( !Real< long double* > );
static_assert( std::same_as< lunad::PrimalOf< Dual< Dual< double, Static< 2 > >, Static< 3 > > >, double > );
static_assert( std::same_as< lunad::MaskOf< Dual< Dual< double, Static< 2 > >, Static< 3 > > >, bool > );
// No conversion from integers, so x * 2 does not compile (write 2.0).
static_assert( !std::convertible_to< int, D2 > ); // explicit only: D2{ 0 } works, x * 2 does not
template< class D, class C >
concept MultipliesBy = requires( D x, C c ) { x * c; };
static_assert( !MultipliesBy< D2, int > );
static_assert( MultipliesBy< D2, double > );
static_assert( !MultipliesBy< Dual< float, Static< 2 > >, double > ); // double constants do not narrow silently
static_assert( MultipliesBy< Dual< float, Static< 2 > >, float > );
// The optional functions (real.hpp): the built-in types and the duals have them, at every level of nesting.
template< class T >
concept HasHyperbolic = requires( const T x ) {
    lunad::sinh( x );
    lunad::cosh( x );
    lunad::tanh( x );
};
template< class T >
concept HasVariablePow = requires( const T x ) { lunad::pow( x, x ); };
static_assert( HasHyperbolic< double > && HasHyperbolic< float > && HasHyperbolic< D1 > );
static_assert( HasHyperbolic< Dual< Dual< double, Static< 2 > >, Static< 2 > > > );
static_assert( HasVariablePow< D1 > && HasVariablePow< Dual< Dual< double, Static< 2 > >, Static< 2 > > > );

// ---- arithmetic, (1) to (3) ------------------------------------------------------------------------

TEST_CASE( "Dual arithmetic follows the chain rule (docs/design.md (1) to (3))", "[dual]" )
{
    constexpr D2 u{ D2::variable( 3.0, 0 ) };
    constexpr D2 w{ D2::variable( 4.0, 1 ) };

    constexpr D2 sum{ u + w };
    STATIC_CHECK( sum.v == 7.0 );
    STATIC_CHECK( sum.d[0] == 1.0 );
    STATIC_CHECK( sum.d[1] == 1.0 );

    constexpr D2 diff{ u - w };
    STATIC_CHECK( diff.v == -1.0 );
    STATIC_CHECK( diff.d[1] == -1.0 );

    constexpr D2 prod{ u * w };
    STATIC_CHECK( prod.v == 12.0 );
    STATIC_CHECK( prod.d[0] == 4.0 );
    STATIC_CHECK( prod.d[1] == 3.0 );

    constexpr D2 quot{ u / w }; // d/du = 1/w, d/dw = -u/w^2
    STATIC_CHECK( quot.v == 0.75 );
    STATIC_CHECK( quot.d[0] == 0.25 );
    STATIC_CHECK( quot.d[1] == -3.0 / 16.0 );

    constexpr D2 neg{ -u };
    STATIC_CHECK( neg.v == -3.0 );
    STATIC_CHECK( neg.d[0] == -1.0 );

    // Constants: derivative parts scale or pass through.
    constexpr D2 c1{ 2.0 * u + 1.0 };
    STATIC_CHECK( c1.v == 7.0 );
    STATIC_CHECK( c1.d[0] == 2.0 );
    STATIC_CHECK( c1.d[1] == 0.0 );
    constexpr D2 c2{ 1.0 - u / 2.0 };
    STATIC_CHECK( c2.v == -0.5 );
    STATIC_CHECK( c2.d[0] == -0.5 );
    constexpr D2 c3{ 6.0 / u }; // d = -6/u^2
    STATIC_CHECK( c3.v == 2.0 );
    STATIC_CHECK( c3.d[0] == -6.0 / 9.0 );
}

TEST_CASE( "Compound assignment equals the binary operators", "[dual]" )
{
    const D2 u{ D2::variable( 1.25, 0 ) };
    const D2 w{ D2::variable( -0.5, 1 ) };
    D2 r{ u };
    r += w;
    r *= u;
    r -= 0.25;
    r /= w;
    r *= 3.0;
    const D2 e{ ( ( ( u + w ) * u ) - 0.25 ) / w * 3.0 };
    CHECK( same_bits( r.v, e.v ) );
    CHECK( same_bits( r.d[0], e.d[0] ) );
    CHECK( same_bits( r.d[1], e.d[1] ) );
}

// ---- elementary functions, (4) -----------------------------------------------------------------

namespace
{

using Complex = std::complex< double >;

// Value bitwise equal to the double function (rule 1) and derivative equal to the complex
// step, on 500 random points in [lo, hi].
template< class FD, class FR, class FC >
void check_elementary( const char* name, FD dual_f, FR real_f, FC complex_f, double lo, double hi )
{
    INFO( name );
    std::mt19937_64 rng{ 20261105 };
    std::uniform_real_distribution< double > u{ lo, hi };
    for ( int i{ 0 }; i < 500; ++i )
    {
        const double x{ u( rng ) };
        const D1 r{ dual_f( D1::variable( x, 0 ) ) };
        CHECK( same_bits( r.v, real_f( x ) ) );
        CHECK_THAT( r.d[0], WithinRel( complex_step( complex_f, x ), 4e-15 ) || WithinAbs( 0.0, 1e-300 ) );
    }
}

} // namespace

TEST_CASE( "Elementary function derivatives match the complex step", "[dual]" )
{
    namespace m = lunad;
    // clang-format off
    check_elementary( "sqrt", m::sqrt< D1 >, m::sqrt< double >, []( Complex z ) { return std::sqrt( z ); }, 1e-3, 1e3 );
    check_elementary( "sin", m::sin< D1 >, m::sin< double >, []( Complex z ) { return std::sin( z ); }, -10.0, 10.0 );
    check_elementary( "cos", m::cos< D1 >, m::cos< double >, []( Complex z ) { return std::cos( z ); }, -10.0, 10.0 );
    check_elementary( "tan", m::tan< D1 >, m::tan< double >, []( Complex z ) { return std::tan( z ); }, -1.5, 1.5 );
    check_elementary( "asin", m::asin< D1 >, m::asin< double >, []( Complex z ) { return std::asin( z ); }, -0.99, 0.99 );
    check_elementary( "acos", m::acos< D1 >, m::acos< double >, []( Complex z ) { return std::acos( z ); }, -0.99, 0.99 );
    check_elementary( "atan", m::atan< D1 >, m::atan< double >, []( Complex z ) { return std::atan( z ); }, -50.0, 50.0 );
    check_elementary( "exp", m::exp< D1 >, m::exp< double >, []( Complex z ) { return std::exp( z ); }, -20.0, 20.0 );
    check_elementary( "log", m::log< D1 >, m::log< double >, []( Complex z ) { return std::log( z ); }, 1e-6, 1e6 );
    check_elementary( "sinh", m::sinh< D1 >, m::sinh< double >, []( Complex z ) { return std::sinh( z ); }, -10.0, 10.0 );
    check_elementary( "cosh", m::cosh< D1 >, m::cosh< double >, []( Complex z ) { return std::cosh( z ); }, -10.0, 10.0 );
    check_elementary( "tanh", m::tanh< D1 >, m::tanh< double >, []( Complex z ) { return std::tanh( z ); }, -1.5, 1.5 );
    // clang-format on
}

TEST_CASE( "square and cube", "[dual]" )
{
    namespace m = lunad;
    STATIC_CHECK( m::square( 3.0 ) == 9.0 );
    STATIC_CHECK( m::cube( -2.0F ) == -8.0F );
    constexpr D1 s{ m::square( D1::variable( 3.0, 0 ) ) };
    STATIC_CHECK( s.v == 9.0 );
    STATIC_CHECK( s.d[0] == 6.0 );
    constexpr D1 c{ m::cube( D1::variable( -2.0, 0 ) ) };
    STATIC_CHECK( c.v == -8.0 );
    STATIC_CHECK( c.d[0] == 12.0 );

    std::mt19937_64 rng{ 3 };
    std::uniform_real_distribution< double > u{ -1e3, 1e3 };
    for ( int i{ 0 }; i < 1000; ++i )
    {
        const double x{ u( rng ) };
        const D2 xd{ D2::variable( x, 0 ) * u( rng ) + D2::variable( u( rng ), 1 ) }; // general derivative part
        const D2 sq{ m::square( xd ) };
        const D2 sq_product{ xd * xd };
        CHECK( same_bits( m::square( x ), x * x ) );
        CHECK( same_bits( m::cube( x ), x * x * x ) );
        // Square: value and derivatives bitwise equal to the product rule (scaling by 2 is exact).
        CHECK( same_bits( sq.v, sq_product.v ) );
        CHECK( same_bits( sq.d[0], sq_product.d[0] ) );
        CHECK( same_bits( sq.d[1], sq_product.d[1] ) );
        // Cube: value bitwise equal to the product, derivatives to rounding (3 u^2 vs product rule twice).
        const D2 cb{ m::cube( xd ) };
        const D2 cb_product{ xd * xd * xd };
        CHECK( same_bits( cb.v, cb_product.v ) );
        CHECK_THAT( cb.d[0], WithinRel( cb_product.d[0], 1e-15 ) );
        CHECK_THAT( cb.d[1], WithinRel( cb_product.d[1], 1e-15 ) );
    }

    // Second derivatives by nesting: square'' = 2, cube'' = 6 x.
    using DD = Dual< D1, Static< 1 > >;
    const DD x{ DD::variable( D1::variable( 1.5, 0 ), 0 ) };
    CHECK( m::square( x ).d[0].d[0] == 2.0 );
    CHECK( m::cube( x ).d[0].d[0] == 9.0 );
    CHECK( m::cube( x ).v.d[0] == 3.0 * 1.5 * 1.5 );
}

TEST_CASE( "pow, cbrt, atan2 and abs derivatives", "[dual]" )
{
    namespace m = lunad;
    std::mt19937_64 rng{ 7 };
    std::uniform_real_distribution< double > pos{ 1e-3, 1e3 };
    std::uniform_real_distribution< double > any{ -5.0, 5.0 };
    for ( int i{ 0 }; i < 500; ++i )
    {
        const double x{ pos( rng ) };
        const double p{ any( rng ) };
        const D1 pw{ m::pow( D1::variable( x, 0 ), p ) };
        CHECK( same_bits( pw.v, m::pow( x, p ) ) );
        CHECK_THAT(
            pw.d[0],
            WithinRel( complex_step( [p]( std::complex< double > z ) { return std::pow( z, p ); }, x ), 1e-14 ) );

        // cbrt: complex cbrt does not exist; d/dx x^(1/3) = x^(-2/3) / 3 (for x > 0 and, by symmetry, x < 0).
        const double s{ any( rng ) };
        const D1 cb{ m::cbrt( D1::variable( s, 0 ) ) };
        CHECK( same_bits( cb.v, std::cbrt( s ) ) );
        CHECK_THAT( cb.d[0], WithinRel( 1.0 / ( 3.0 * std::cbrt( s * s ) ), 1e-14 ) );

        // atan2 on all four quadrants against d/dy = x / r^2, d/dx = -y / r^2.
        const double yv{ any( rng ) };
        const double xv{ any( rng ) };
        const D2 a{ m::atan2( D2::variable( yv, 0 ), D2::variable( xv, 1 ) ) };
        CHECK( same_bits( a.v, std::atan2( yv, xv ) ) );
        const double r2{ xv * xv + yv * yv };
        CHECK_THAT( a.d[0], WithinRel( xv / r2, 1e-15 ) );
        CHECK_THAT( a.d[1], WithinRel( -yv / r2, 1e-15 ) );

        const D1 ab{ m::abs( D1::variable( s, 0 ) ) };
        CHECK( ab.v == std::fabs( s ) );
        CHECK( ab.d[0] == ( s < 0.0 ? -1.0 : 1.0 ) );
    }
}

TEST_CASE( "pow with a variable exponent, first and second derivatives", "[dual]" )
{
    namespace m = lunad;
    using DD = Dual< D2, Static< 2 > >;
    std::mt19937_64 rng{ 11 };
    std::uniform_real_distribution< double > pos{ 1e-2, 1e2 };
    std::uniform_real_distribution< double > any{ -3.0, 3.0 };
    for ( int i{ 0 }; i < 500; ++i )
    {
        // x^y: d/dx = y x^(y - 1), d/dy = x^y log x.
        const double x{ pos( rng ) };
        const double y{ any( rng ) };
        const D2 p{ m::pow( D2::variable( x, 0 ), D2::variable( y, 1 ) ) };
        CHECK( same_bits( p.v, std::pow( x, y ) ) );
        CHECK_THAT(
            p.d[0],
            WithinRel( complex_step( [y]( std::complex< double > z ) { return std::pow( z, y ); }, x ), 1e-14 ) );
        CHECK_THAT(
            p.d[1],
            WithinRel( complex_step( [x]( std::complex< double > z ) { return std::pow( x, z ); }, y ), 1e-14 ) );
        // A constant exponent as a dual gives the constant exponent's derivative, bitwise.
        CHECK( same_bits( m::pow( D2::variable( x, 0 ), D2{ y } ).d[0], m::pow( D2::variable( x, 0 ), y ).d[0] ) );

        // Nested: d2/dx dy = x^(y - 1) ( 1 + y log x ), both ways round.
        const DD h{ m::pow( DD::variable( D2::variable( x, 0 ), 0 ), DD::variable( D2::variable( y, 1 ), 1 ) ) };
        const double mixed{ std::pow( x, y - 1.0 ) * ( 1.0 + y * std::log( x ) ) };
        const double scale{ std::pow( x, y - 1.0 ) * ( 1.0 + std::fabs( y * std::log( x ) ) ) };
        CHECK( std::fabs( h.d[0].d[1] - mixed ) <= 1e-14 * scale );
        CHECK( std::fabs( h.d[1].d[0] - mixed ) <= 1e-14 * scale );
    }
}

TEST_CASE( "Near-singular arguments give finite, accurate derivatives", "[dual]" )
{
    namespace m = lunad;
    const auto sq{ m::sqrt( D1::variable( 1e-300, 0 ) ) }; // d = 0.5e150
    CHECK_THAT( sq.d[0], WithinRel( 0.5 / std::sqrt( 1e-300 ), 1e-15 ) );

    const double near_one{ 1.0 - 1e-12 };
    const auto as{ m::asin( D1::variable( near_one, 0 ) ) };
    CHECK( std::isfinite( as.d[0] ) );
    CHECK_THAT(
        as.d[0],
        WithinRel( complex_step( []( std::complex< double > z ) { return std::asin( z ); }, near_one ), 1e-9 ) );

    const auto lg{ m::log( D1::variable( 1e-300, 0 ) ) };
    CHECK_THAT( lg.d[0], WithinRel( 1e300, 1e-15 ) );

    // atan2 just either side of the negative x axis (branch cut of the value, derivative continuous).
    const auto above{ m::atan2( D2::variable( 1e-15, 0 ), D2::variable( -1.0, 1 ) ) };
    const auto below{ m::atan2( D2::variable( -1e-15, 0 ), D2::variable( -1.0, 1 ) ) };
    CHECK_THAT( above.d[0], WithinRel( below.d[0], 1e-14 ) );
    CHECK_THAT( above.d[0], WithinRel( -1.0, 1e-14 ) );

    // Exact singular points: value computed, derivative non-finite (docs/design.md, rule 5).
    const auto sq0{ m::sqrt( D1::variable( 0.0, 0 ) ) };
    CHECK( sq0.v == 0.0 );
    CHECK( !std::isfinite( sq0.d[0] ) );

    // abs(-0.0) keeps the plain value bits (+0.0) and the +1 derivative.
    const auto ab{ m::abs( D1::variable( -0.0, 0 ) ) };
    CHECK( same_bits( ab.v, 0.0 ) );
    CHECK( ab.d[0] == 1.0 );
}

// ---- composite expressions, rule 1 -------------------------------------------------------------

TEST_CASE( "Value parts are bitwise equal to the double computation", "[dual]" )
{
    std::mt19937_64 rng{ 11 };
    std::uniform_real_distribution< double > ux{ 0.5, 4.0 };
    std::uniform_real_distribution< double > uy{ -2.0, 2.0 };
    for ( int i{ 0 }; i < 1000; ++i )
    {
        const double x{ ux( rng ) };
        const double y{ uy( rng ) };
        const double f{ mixed_expression( x, y ) };
        const D2 fd{ mixed_expression( D2::variable( x, 0 ), D2::variable( y, 1 ) ) };
        REQUIRE( same_bits( fd.v, f ) );

        const double fx{ central_difference( [y]( double t ) { return mixed_expression( t, y ); }, x ) };
        const double fy{ central_difference( [x]( double t ) { return mixed_expression( x, t ); }, y ) };
        CHECK_THAT( fd.d[0], WithinAbs( fx, 1e-9 * ( 1.0 + std::fabs( fx ) ) ) );
        CHECK_THAT( fd.d[1], WithinAbs( fy, 1e-9 * ( 1.0 + std::fabs( fy ) ) ) );
    }
}

TEST_CASE( "Nested duals give second derivatives", "[dual]" )
{
    using DD = Dual< D2, Static< 2 > >;
    std::mt19937_64 rng{ 13 };
    std::uniform_real_distribution< double > ux{ 0.5, 4.0 };
    std::uniform_real_distribution< double > uy{ -2.0, 2.0 };
    for ( int i{ 0 }; i < 200; ++i )
    {
        const double x{ ux( rng ) };
        const double y{ uy( rng ) };
        const DD xx{ DD::variable( D2::variable( x, 0 ), 0 ) };
        const DD yy{ DD::variable( D2::variable( y, 1 ), 1 ) };
        const DD f{ mixed_expression( xx, yy ) };
        const D2 g{ mixed_expression( D2::variable( x, 0 ), D2::variable( y, 1 ) ) };

        // Value and inner gradient use exactly the D2 operations.
        REQUIRE( same_bits( lunad::primal( f ), g.v ) );
        CHECK( same_bits( f.v.d[0], g.d[0] ) );
        CHECK( same_bits( f.v.d[1], g.d[1] ) );
        // Outer gradient: same quantity by a different operation order.
        CHECK_THAT( f.d[0].v, WithinRel( g.d[0], 1e-13 ) || WithinAbs( g.d[0], 1e-13 ) );
        CHECK_THAT( f.d[1].v, WithinRel( g.d[1], 1e-13 ) || WithinAbs( g.d[1], 1e-13 ) );
        // Hessian: symmetric, and the central difference of the gradient.
        CHECK_THAT( f.d[0].d[1], WithinRel( f.d[1].d[0], 1e-12 ) || WithinAbs( f.d[1].d[0], 1e-12 ) );
        const auto grad_x{ [y]( std::size_t k )
                           {
                               return [y, k]( double t )
                               { return mixed_expression( D2::variable( t, 0 ), D2::variable( y, 1 ) ).d[k]; };
                           } };
        const double hxx{ central_difference( grad_x( 0 ), x ) };
        const double hxy{ central_difference( grad_x( 1 ), x ) };
        CHECK_THAT( f.d[0].d[0], WithinAbs( hxx, 1e-8 * ( 1.0 + std::fabs( hxx ) ) ) );
        CHECK_THAT( f.d[0].d[1], WithinAbs( hxy, 1e-8 * ( 1.0 + std::fabs( hxy ) ) ) );
    }
}

TEST_CASE( "Two-body acceleration Jacobian matches the analytic form", "[dual]" )
{
    // da/dr = -mu / r^3 (I - 3 rhat rhat^T).
    const double mu{ 398600.4415 };
    const std::array< double, 3 > r0{ 6778.0, -1234.5, 2500.25 };
    std::array< D3, 3 > r{};
    for ( std::size_t i{ 0 }; i < 3; ++i )
    {
        r[i] = D3::variable( r0[i], i );
    }
    const auto a = lunad::test::two_body( r, mu );

    const auto a0 = lunad::test::two_body( r0, mu );
    const double rn{ std::sqrt( r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2] ) };
    for ( std::size_t i{ 0 }; i < 3; ++i )
    {
        CHECK( same_bits( a[i].v, a0[i] ) );
        for ( std::size_t j{ 0 }; j < 3; ++j )
        {
            const double delta{ i == j ? 1.0 : 0.0 };
            const double expected{ -mu / ( rn * rn * rn ) * ( delta - 3.0 * r0[i] * r0[j] / ( rn * rn ) ) };
            CHECK_THAT( a[i].d[j], WithinRel( expected, 1e-14 ) );
        }
    }
}

// ---- comparisons and select ----------------------------------------------------------------------

TEST_CASE( "Comparisons use value parts; select chooses whole duals", "[dual]" )
{
    const D2 a{ D2::variable( 1.0, 0 ) };
    D2 b{ D2::variable( 1.0, 1 ) };
    CHECK( a == b ); // value parts only
    CHECK( !( a < b ) );
    CHECK( a <= b );
    CHECK( a < 2.0 );
    CHECK( 0.0 < a );
    b += 1.0;
    CHECK( a < b );
    CHECK( a != b );

    const D2 s{ lunad::select( a < b, a, b ) };
    CHECK( s.v == 1.0 );
    CHECK( s.d[0] == 1.0 );
    CHECK( s.d[1] == 0.0 );
    const D2 t{ lunad::select( a > b, a, b ) };
    CHECK( t.v == 2.0 );
    CHECK( t.d[1] == 1.0 );

    // Mixed nesting: Dual< D2, Static< 1 > > compared with its underlying D2 and with double.
    using DD = Dual< D2, Static< 1 > >;
    const DD n{ DD::variable( a, 0 ) };
    CHECK( n < b );
    CHECK( n >= 1.0 );
}

TEST_CASE( "float-based duals", "[dual]" )
{
    using F2 = Dual< float, Static< 2 > >;
    const F2 x{ F2::variable( 2.0F, 0 ) };
    const F2 y{ lunad::sqrt( x ) * 3.0F };
    CHECK( y.v == std::sqrt( 2.0F ) * 3.0F );
    CHECK_THAT( static_cast< double >( y.d[0] ), WithinRel( 1.5 / std::sqrt( 2.0 ), 1e-6 ) );
}
