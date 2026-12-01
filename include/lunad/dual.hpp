// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// Forward-mode automatic differentiation: Dual< V, G > with a scalar value type (docs/design.md, (1) to (4)).
// Header-only, no exceptions, callable on a CUDA device; no allocation with the Static and Bounded storage policies
// (storage.hpp). Vector-valued duals: vector_dual.hpp.

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

#include "lunad/config.hpp"
#include "lunad/real.hpp"
#include "lunad/storage.hpp"

namespace lunad
{

// V: value type (a Real scalar here; fixed-size vectors in vector_dual.hpp). G: derivative storage
// policy (Static< N >, Bounded< Max >, Dynamic).
template< class V, class G >
struct Dual;

namespace detail
{

template< class S, class T >
struct IsConstantOf : std::false_type
{
};

} // namespace detail

// S is a constant operand for Dual< T, G >: the underlying type T itself, or the primal type
// (double for any double-based Dual). Mixed operations with constants skip the derivative products
// with zero that converting the constant to a Dual would cost.
template< class S, class D >
concept ConstantOf = detail::IsConstantOf< S, D >::value;

namespace detail
{

template< class S, HasRealTraits T, class G >
struct IsConstantOf< S, Dual< T, G > > : std::bool_constant< std::same_as< S, T > || std::same_as< S, PrimalOf< T > > >
{
};

} // namespace detail

// Value v and derivative columns d (one per independent variable; count and storage set by G).
//
// - Value parts are computed with exactly the operations of the plain T computation, so the value of
//   a Dual result is bitwise equal to the T result (docs/design.md, rule 1).
// - Comparisons compare value parts only and return MaskOf< T >; use select() to choose between
//   whole Duals.
// - Nesting (Dual< Dual< double, Static< M > >, Static< N > >) gives second derivatives.
// - Operands may have different column counts (Bounded, Dynamic); missing columns are zero.
// - Implicit conversion from T and from the primal type (exact: zero derivative part); explicit only
//   from integers; none from other floating-point types (double for float-based Duals).
template< HasRealTraits T, DerivativePolicy G >
struct Dual< T, G >
{
    using Primal = PrimalOf< T >;
    using Storage = G::template Storage< T >;

    T v{};
    Storage d{};

    constexpr Dual() = default;

    // Implicit on purpose: exact conversions from T and from the primal type. Templates constrained to
    // the exact type, so that no other type (int, float for double-based duals) converts implicitly
    // through a standard conversion first.
    template< std::same_as< T > U >
    LUNAD_HD constexpr Dual( U value ) noexcept
        : v{ std::move( value ) }
    {
    }

    template< std::same_as< Primal > P >
        requires( !std::same_as< T, Primal > )
    LUNAD_HD constexpr Dual( P value ) noexcept
        : v{ std::move( value ) }
    {
    }

    // Integers: explicit construction only (Eigen writes Scalar( 0 )); no implicit conversion, so x * 2
    // does not compile instead of silently becoming a full Dual product (write 2.0).
    template< std::integral I >
    LUNAD_HD explicit constexpr Dual( I value ) noexcept
        : v{ static_cast< Primal >( value ) }
    {
    }

    // Other floating-point types are rejected: x * 2.0 on a float-based Dual would hide a narrowing
    // conversion.
    template< std::floating_point U >
        requires( !std::same_as< U, Primal > )
    Dual( U ) = delete;

    // Independent variable number i of n: value `value`, derivative e_i (docs/design.md, (5)).
    // Preconditions (unchecked): i < n; n == N for Static< N >, n <= Max for Bounded< Max >.
    LUNAD_HD static constexpr Dual variable( const T& value, std::size_t i, std::size_t n ) noexcept
    {
        Dual r{ value };
        r.d.resize( n );
        r.d[i] = T{ Primal{ 1.0 } };
        return r;
    }

    // Static< N > only: variable number i of N.
    LUNAD_HD static constexpr Dual variable( const T& value, std::size_t i ) noexcept
        requires( G::is_static )
    {
        return variable( value, i, G::capacity );
    }

    // Number of derivative columns.
    [[nodiscard]] LUNAD_HD constexpr std::size_t columns() const noexcept { return d.size(); }

    // ---- arithmetic, docs/design.md (1) to (3) -----------------------------------------------------

    LUNAD_HD friend constexpr Dual operator-( const Dual& a ) noexcept
    {
        Dual r{ -a.v };
        r.d.resize( a.d.size() );
        for ( std::size_t i{ 0 }; i < a.d.size(); ++i )
        {
            r.d[i] = -a.d[i];
        }
        return r;
    }

    LUNAD_HD friend constexpr Dual operator+( const Dual& a, const Dual& b ) noexcept
    {
        Dual r{ a.v + b.v };
        const std::size_t n{ Storage::merged_size( a.d, b.d ) };
        r.d.resize( n );
        for ( std::size_t i{ 0 }; i < n; ++i )
        {
            r.d[i] = a.d.get( i ) + b.d.get( i );
        }
        return r;
    }

    LUNAD_HD friend constexpr Dual operator-( const Dual& a, const Dual& b ) noexcept
    {
        Dual r{ a.v - b.v };
        const std::size_t n{ Storage::merged_size( a.d, b.d ) };
        r.d.resize( n );
        for ( std::size_t i{ 0 }; i < n; ++i )
        {
            r.d[i] = a.d.get( i ) - b.d.get( i );
        }
        return r;
    }

    LUNAD_HD friend constexpr Dual operator*( const Dual& a, const Dual& b ) noexcept
    {
        Dual r{ a.v * b.v };
        const std::size_t n{ Storage::merged_size( a.d, b.d ) };
        r.d.resize( n );
        for ( std::size_t i{ 0 }; i < n; ++i )
        {
            r.d[i] = a.v * b.d.get( i ) + b.v * a.d.get( i );
        }
        return r;
    }

    LUNAD_HD friend constexpr Dual operator/( const Dual& a, const Dual& b ) noexcept
    {
        const T q{ a.v / b.v };
        Dual r{ q };
        const std::size_t n{ Storage::merged_size( a.d, b.d ) };
        r.d.resize( n );
        for ( std::size_t i{ 0 }; i < n; ++i )
        {
            r.d[i] = ( a.d.get( i ) - q * b.d.get( i ) ) / b.v;
        }
        return r;
    }

    // ---- arithmetic with constants -----------------------------------------------------------------

    template< ConstantOf< Dual > S >
    LUNAD_HD friend constexpr Dual operator+( const Dual& a, const S& c ) noexcept
    {
        Dual r{ a };
        r.v = a.v + c;
        return r;
    }

    template< ConstantOf< Dual > S >
    LUNAD_HD friend constexpr Dual operator+( const S& c, const Dual& a ) noexcept
    {
        Dual r{ a };
        r.v = c + a.v;
        return r;
    }

    template< ConstantOf< Dual > S >
    LUNAD_HD friend constexpr Dual operator-( const Dual& a, const S& c ) noexcept
    {
        Dual r{ a };
        r.v = a.v - c;
        return r;
    }

    template< ConstantOf< Dual > S >
    LUNAD_HD friend constexpr Dual operator-( const S& c, const Dual& a ) noexcept
    {
        Dual r{ -a };
        r.v = c - a.v;
        return r;
    }

    template< ConstantOf< Dual > S >
    LUNAD_HD friend constexpr Dual operator*( const Dual& a, const S& c ) noexcept
    {
        Dual r{ a.v * c };
        r.d.resize( a.d.size() );
        for ( std::size_t i{ 0 }; i < a.d.size(); ++i )
        {
            r.d[i] = a.d[i] * c;
        }
        return r;
    }

    template< ConstantOf< Dual > S >
    LUNAD_HD friend constexpr Dual operator*( const S& c, const Dual& a ) noexcept
    {
        Dual r{ c * a.v };
        r.d.resize( a.d.size() );
        for ( std::size_t i{ 0 }; i < a.d.size(); ++i )
        {
            r.d[i] = c * a.d[i];
        }
        return r;
    }

    template< ConstantOf< Dual > S >
    LUNAD_HD friend constexpr Dual operator/( const Dual& a, const S& c ) noexcept
    {
        Dual r{ a.v / c };
        r.d.resize( a.d.size() );
        for ( std::size_t i{ 0 }; i < a.d.size(); ++i )
        {
            r.d[i] = a.d[i] / c;
        }
        return r;
    }

    // Eq. (3) with u.d = 0: d = -q w.d / w.v.
    template< ConstantOf< Dual > S >
    LUNAD_HD friend constexpr Dual operator/( const S& c, const Dual& b ) noexcept
    {
        const T q{ c / b.v };
        Dual r{ q };
        r.d.resize( b.d.size() );
        for ( std::size_t i{ 0 }; i < b.d.size(); ++i )
        {
            r.d[i] = -( q * b.d[i] ) / b.v;
        }
        return r;
    }

    // ---- compound assignment -----------------------------------------------------------------------

    LUNAD_HD constexpr Dual& operator+=( const Dual& b ) noexcept { return *this = *this + b; }

    LUNAD_HD constexpr Dual& operator-=( const Dual& b ) noexcept { return *this = *this - b; }

    LUNAD_HD constexpr Dual& operator*=( const Dual& b ) noexcept { return *this = *this * b; }

    LUNAD_HD constexpr Dual& operator/=( const Dual& b ) noexcept { return *this = *this / b; }

    template< ConstantOf< Dual > S >
    LUNAD_HD constexpr Dual& operator+=( const S& c ) noexcept
    {
        return *this = *this + c;
    }

    template< ConstantOf< Dual > S >
    LUNAD_HD constexpr Dual& operator-=( const S& c ) noexcept
    {
        return *this = *this - c;
    }

    template< ConstantOf< Dual > S >
    LUNAD_HD constexpr Dual& operator*=( const S& c ) noexcept
    {
        return *this = *this * c;
    }

    template< ConstantOf< Dual > S >
    LUNAD_HD constexpr Dual& operator/=( const S& c ) noexcept
    {
        return *this = *this / c;
    }

    // ---- comparisons: value parts only -------------------------------------------------------------

    // clang-format off
    LUNAD_HD friend constexpr MaskOf< T > operator<( const Dual& a, const Dual& b ) noexcept { return a.v < b.v; }
    LUNAD_HD friend constexpr MaskOf< T > operator<=( const Dual& a, const Dual& b ) noexcept { return a.v <= b.v; }
    LUNAD_HD friend constexpr MaskOf< T > operator>( const Dual& a, const Dual& b ) noexcept { return a.v > b.v; }
    LUNAD_HD friend constexpr MaskOf< T > operator>=( const Dual& a, const Dual& b ) noexcept { return a.v >= b.v; }
    LUNAD_HD friend constexpr MaskOf< T > operator==( const Dual& a, const Dual& b ) noexcept { return a.v == b.v; }
    LUNAD_HD friend constexpr MaskOf< T > operator!=( const Dual& a, const Dual& b ) noexcept { return a.v != b.v; }

    template< ConstantOf< Dual > S > LUNAD_HD friend constexpr MaskOf< T > operator<( const Dual& a, const S& c ) noexcept { return a.v < c; }
    template< ConstantOf< Dual > S > LUNAD_HD friend constexpr MaskOf< T > operator<=( const Dual& a, const S& c ) noexcept { return a.v <= c; }
    template< ConstantOf< Dual > S > LUNAD_HD friend constexpr MaskOf< T > operator>( const Dual& a, const S& c ) noexcept { return a.v > c; }
    template< ConstantOf< Dual > S > LUNAD_HD friend constexpr MaskOf< T > operator>=( const Dual& a, const S& c ) noexcept { return a.v >= c; }
    template< ConstantOf< Dual > S > LUNAD_HD friend constexpr MaskOf< T > operator==( const Dual& a, const S& c ) noexcept { return a.v == c; }
    template< ConstantOf< Dual > S > LUNAD_HD friend constexpr MaskOf< T > operator!=( const Dual& a, const S& c ) noexcept { return a.v != c; }

    template< ConstantOf< Dual > S > LUNAD_HD friend constexpr MaskOf< T > operator<( const S& c, const Dual& a ) noexcept { return c < a.v; }
    template< ConstantOf< Dual > S > LUNAD_HD friend constexpr MaskOf< T > operator<=( const S& c, const Dual& a ) noexcept { return c <= a.v; }
    template< ConstantOf< Dual > S > LUNAD_HD friend constexpr MaskOf< T > operator>( const S& c, const Dual& a ) noexcept { return c > a.v; }
    template< ConstantOf< Dual > S > LUNAD_HD friend constexpr MaskOf< T > operator>=( const S& c, const Dual& a ) noexcept { return c >= a.v; }
    // clang-format on
};

// Elementary functions, docs/design.md (4): g(u).d = g'(u.v) u.d.
template< HasRealTraits T, DerivativePolicy G >
struct RealTraits< Dual< T, G > >
{
    using D = Dual< T, G >;

    static constexpr bool is_real = true;
    using Primal = PrimalOf< T >;
    using Mask = MaskOf< T >;

    LUNAD_HD static constexpr Primal primal( const D& x ) noexcept { return lunad::primal( x.v ); }

    LUNAD_HD static constexpr D select( const Mask& mask, const D& a, const D& b ) noexcept
    {
        D r{ lunad::select( mask, a.v, b.v ) };
        const std::size_t n{ D::Storage::merged_size( a.d, b.d ) };
        r.d.resize( n );
        for ( std::size_t i{ 0 }; i < n; ++i )
        {
            r.d[i] = lunad::select( mask, a.d.get( i ), b.d.get( i ) );
        }
        return r;
    }

    // square' = 2 u: one product per derivative instead of the product rule's two and a sum. For double,
    // the same bits: u d + u d and (u + u) d are both 2 (u d), as scaling by 2 is exact.
    LUNAD_HD static constexpr D square( const D& x ) noexcept { return chain( x, lunad::square( x.v ), x.v + x.v ); }

    // cube' = 3 u^2; the value is ( u u ) u like the plain computation.
    LUNAD_HD static constexpr D cube( const D& x ) noexcept
    {
        return chain( x, lunad::cube( x.v ), Primal{ 3.0 } * lunad::square( x.v ) );
    }

    // sqrt' = 1 / (2 sqrt(u)), written 0.5 / s (identical: scaling by 2 is exact).
    LUNAD_HD static D sqrt( const D& x ) noexcept
    {
        const T s{ lunad::sqrt( x.v ) };
        return chain( x, s, Primal{ 0.5 } / s );
    }

    // cbrt' = 1 / (3 cbrt(u)^2).
    LUNAD_HD static D cbrt( const D& x ) noexcept
    {
        const T c{ lunad::cbrt( x.v ) };
        return chain( x, c, Primal{ 1.0 } / ( Primal{ 3.0 } * lunad::square( c ) ) );
    }

    LUNAD_HD static D sin( const D& x ) noexcept { return chain( x, lunad::sin( x.v ), lunad::cos( x.v ) ); }

    LUNAD_HD static D cos( const D& x ) noexcept { return chain( x, lunad::cos( x.v ), -lunad::sin( x.v ) ); }

    // tan' = 1 + tan(u)^2.
    LUNAD_HD static D tan( const D& x ) noexcept
    {
        const T t{ lunad::tan( x.v ) };
        return chain( x, t, Primal{ 1.0 } + lunad::square( t ) );
    }

    LUNAD_HD static D asin( const D& x ) noexcept
    {
        return chain( x, lunad::asin( x.v ), Primal{ 1.0 } / lunad::sqrt( Primal{ 1.0 } - lunad::square( x.v ) ) );
    }

    LUNAD_HD static D acos( const D& x ) noexcept
    {
        return chain( x, lunad::acos( x.v ), -( Primal{ 1.0 } / lunad::sqrt( Primal{ 1.0 } - lunad::square( x.v ) ) ) );
    }

    LUNAD_HD static D atan( const D& x ) noexcept
    {
        return chain( x, lunad::atan( x.v ), Primal{ 1.0 } / ( Primal{ 1.0 } + lunad::square( x.v ) ) );
    }

    LUNAD_HD static D exp( const D& x ) noexcept
    {
        const T e{ lunad::exp( x.v ) };
        return chain( x, e, e );
    }

    LUNAD_HD static D log( const D& x ) noexcept { return chain( x, lunad::log( x.v ), Primal{ 1.0 } / x.v ); }

    // Derivative sign from the value: +1 at u = 0 (and at -0.0). The value is abs(u.v), so it stays
    // bitwise equal to the plain computation.
    LUNAD_HD static D abs( const D& x ) noexcept
    {
        const Mask negative{ x.v < Primal{ 0.0 } };
        D r{ lunad::abs( x.v ) };
        r.d.resize( x.d.size() );
        for ( std::size_t i{ 0 }; i < x.d.size(); ++i )
        {
            r.d[i] = lunad::select( negative, -x.d[i], x.d[i] );
        }
        return r;
    }

    // atan2(y, x)' = (x dy - y dx) / (x^2 + y^2).
    LUNAD_HD static D atan2( const D& y, const D& x ) noexcept
    {
        const T r2{ lunad::square( x.v ) + lunad::square( y.v ) };
        D r{ lunad::atan2( y.v, x.v ) };
        const std::size_t n{ D::Storage::merged_size( x.d, y.d ) };
        r.d.resize( n );
        for ( std::size_t i{ 0 }; i < n; ++i )
        {
            r.d[i] = ( x.v * y.d.get( i ) - y.v * x.d.get( i ) ) / r2;
        }
        return r;
    }

    // pow(u, p)' = p u^(p - 1) for constant p.
    LUNAD_HD static D pow( const D& x, const Primal& p ) noexcept
    {
        return chain( x, lunad::pow( x.v, p ), p * lunad::pow( x.v, p - Primal{ 1.0 } ) );
    }

    // pow(u, w) for a variable exponent w, u > 0: d = w u^(w - 1) u.d + u^w log(u) w.d.
    LUNAD_HD static D pow( const D& x, const D& y ) noexcept
        requires requires( const T& u ) {
            lunad::pow( u, u );
            lunad::log( u );
        }
    {
        const T value{ lunad::pow( x.v, y.v ) };
        const T dx{ y.v * lunad::pow( x.v, y.v - Primal{ 1.0 } ) };
        const T dy{ value * lunad::log( x.v ) };
        D r{ value };
        const std::size_t n{ D::Storage::merged_size( x.d, y.d ) };
        r.d.resize( n );
        for ( std::size_t i{ 0 }; i < n; ++i )
        {
            r.d[i] = dx * x.d.get( i ) + dy * y.d.get( i );
        }
        return r;
    }

    // sinh' = cosh(u), cosh' = sinh(u), tanh' = 1 - tanh(u)^2; where T has them.
    LUNAD_HD static D sinh( const D& x ) noexcept
        requires requires( const T& u ) { lunad::sinh( u ); }
    {
        return chain( x, lunad::sinh( x.v ), lunad::cosh( x.v ) );
    }

    LUNAD_HD static D cosh( const D& x ) noexcept
        requires requires( const T& u ) { lunad::cosh( u ); }
    {
        return chain( x, lunad::cosh( x.v ), lunad::sinh( x.v ) );
    }

    LUNAD_HD static D tanh( const D& x ) noexcept
        requires requires( const T& u ) { lunad::tanh( u ); }
    {
        const T t{ lunad::tanh( x.v ) };
        return chain( x, t, Primal{ 1.0 } - lunad::square( t ) );
    }

private:
    LUNAD_HD static constexpr D chain( const D& x, const T& value, const T& slope ) noexcept
    {
        D r{ value };
        r.d.resize( x.d.size() );
        for ( std::size_t i{ 0 }; i < x.d.size(); ++i )
        {
            r.d[i] = slope * x.d[i];
        }
        return r;
    }
};

} // namespace lunad
