// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// The Real concept and the elementary functions of lunad's scalar types (docs/design.md, "Scalar types"):
// header-only, no allocation, no exceptions, callable on a CUDA device.
//
// Every scalar type T (double, float, Dual< T, G >, and a user's own) specialises RealTraits< T >. Code generic over
// the scalar calls the function templates below, never the std:: functions and never RealTraits directly:
// - qualified, lunad::sqrt( x ), or unqualified inside a namespace that has using-declarations of them
//   (`using lunad::sqrt;`), where unqualified lookup finds them before the C library's global ::sqrt( double ), also
//   for double, which has no associated namespace for argument-dependent lookup. A using-directive (`using namespace
//   lunad;`) is not enough: the C library's non-template ::sqrt( double ) then wins for double.
// - Inside a class with members of the same names (RealTraits specialisations), calls are qualified (lunad::sqrt), or
//   the member would be found.
//
// Why a traits class and not overloads per scalar type: a call in a template only sees the overloads declared before
// the template's definition, so scalar types defined in later headers would be missed. A class template's
// specialisation is found when the template is instantiated, whatever the include order. (Scalar types still provide
// operators found by argument-dependent lookup, which Eigen needs.)

#include <cmath>
#include <concepts>

#include "lunad/config.hpp"

namespace lunad
{

// Primary template: not a lunad scalar. A specialisation for scalar type T provides
//
//   static constexpr bool is_real = true;
//   using Primal = ...;  innermost floating-point type (double or float)
//   using Mask = ...;    result type of comparisons (bool, or a lane mask)
//   static Primal primal( const T& );                       innermost value part
//   static T select( const Mask&, const T&, const T& );     branch-free choice
//   static T square, cube ( const T& );                     x * x and x * x * x, bitwise
//   static T sqrt, cbrt, sin, cos, tan, asin, acos, atan, exp, log, abs ( const T& );
//   static T atan2( const T& y, const T& x );
//   static T pow( const T&, const Primal& p );              constant exponent p
//
// and, optionally (not in the concept Real: a type without them is still a scalar, and lunad's functions of these
// names need them),
//
//   static T sinh, cosh, tanh ( const T& );
//   static T pow( const T& x, const T& y );                 variable exponent y (T other than its primal type)
//
// all LUNAD_HD and noexcept.
template< class T >
struct RealTraits
{
    static constexpr bool is_real = false;
};

template< class T >
concept HasRealTraits = RealTraits< T >::is_real;

template< HasRealTraits T >
using PrimalOf = RealTraits< T >::Primal;

template< HasRealTraits T >
using MaskOf = RealTraits< T >::Mask;

// Built-in floating-point types. The elementary functions are the platform's (the C library on the host, libdevice
// under nvcc), so results may differ in the last bit between host and device, but for the correctly rounded sqrt.
template< std::floating_point F >
struct RealTraits< F >
{
    static constexpr bool is_real = true;
    using Primal = F;
    using Mask = bool;

    LUNAD_HD static constexpr F primal( const F& x ) noexcept { return x; }

    LUNAD_HD static constexpr F select( bool mask, const F& a, const F& b ) noexcept { return mask ? a : b; }

    LUNAD_HD static constexpr F square( const F& x ) noexcept { return x * x; }

    LUNAD_HD static constexpr F cube( const F& x ) noexcept { return x * x * x; }

    // clang-format off
    LUNAD_HD static F sqrt( const F& x ) noexcept { return std::sqrt( x ); }
    LUNAD_HD static F cbrt( const F& x ) noexcept { return std::cbrt( x ); }
    LUNAD_HD static F sin( const F& x ) noexcept { return std::sin( x ); }
    LUNAD_HD static F cos( const F& x ) noexcept { return std::cos( x ); }
    LUNAD_HD static F tan( const F& x ) noexcept { return std::tan( x ); }
    LUNAD_HD static F asin( const F& x ) noexcept { return std::asin( x ); }
    LUNAD_HD static F acos( const F& x ) noexcept { return std::acos( x ); }
    LUNAD_HD static F atan( const F& x ) noexcept { return std::atan( x ); }
    LUNAD_HD static F exp( const F& x ) noexcept { return std::exp( x ); }
    LUNAD_HD static F log( const F& x ) noexcept { return std::log( x ); }
    LUNAD_HD static F abs( const F& x ) noexcept { return std::fabs( x ); }
    LUNAD_HD static F atan2( const F& y, const F& x ) noexcept { return std::atan2( y, x ); }
    LUNAD_HD static F pow( const F& x, const F& p ) noexcept { return std::pow( x, p ); }
    LUNAD_HD static F sinh( const F& x ) noexcept { return std::sinh( x ); }
    LUNAD_HD static F cosh( const F& x ) noexcept { return std::cosh( x ); }
    LUNAD_HD static F tanh( const F& x ) noexcept { return std::tanh( x ); }
    // clang-format on
};

// The innermost value part, e.g. the double inside Dual< Dual< double, Static< 3 > >, Static< 6 > >: for a decision
// that must not depend on derivatives (an integrator's step-size control; docs/design.md, rule 3).
template< HasRealTraits T >
LUNAD_HD constexpr PrimalOf< T > primal( const T& x ) noexcept
{
    return RealTraits< T >::primal( x );
}

// Branch-free conditional: a where mask is set, b elsewhere (per lane for SIMD types). Both a and b are evaluated by
// the caller; use it instead of `if` on data values (docs/design.md, rule 2).
template< HasRealTraits T >
LUNAD_HD constexpr T select( const MaskOf< T >& mask, const T& a, const T& b ) noexcept
{
    return RealTraits< T >::select( mask, a, b );
}

// x^2 and x^3, bitwise equal to x * x and ( x * x ) * x; prefer them to products and to pow. Scalar
// types may compute derivative parts more cheaply than the product rule would.
template< HasRealTraits T >
LUNAD_HD constexpr T square( const T& x ) noexcept
{
    return RealTraits< T >::square( x );
}

template< HasRealTraits T >
LUNAD_HD constexpr T cube( const T& x ) noexcept
{
    return RealTraits< T >::cube( x );
}

// clang-format off
template< HasRealTraits T > LUNAD_HD T sqrt( const T& x ) noexcept { return RealTraits< T >::sqrt( x ); }
template< HasRealTraits T > LUNAD_HD T cbrt( const T& x ) noexcept { return RealTraits< T >::cbrt( x ); }
template< HasRealTraits T > LUNAD_HD T sin( const T& x ) noexcept { return RealTraits< T >::sin( x ); }
template< HasRealTraits T > LUNAD_HD T cos( const T& x ) noexcept { return RealTraits< T >::cos( x ); }
template< HasRealTraits T > LUNAD_HD T tan( const T& x ) noexcept { return RealTraits< T >::tan( x ); }
template< HasRealTraits T > LUNAD_HD T asin( const T& x ) noexcept { return RealTraits< T >::asin( x ); }
template< HasRealTraits T > LUNAD_HD T acos( const T& x ) noexcept { return RealTraits< T >::acos( x ); }
template< HasRealTraits T > LUNAD_HD T atan( const T& x ) noexcept { return RealTraits< T >::atan( x ); }
template< HasRealTraits T > LUNAD_HD T exp( const T& x ) noexcept { return RealTraits< T >::exp( x ); }
template< HasRealTraits T > LUNAD_HD T log( const T& x ) noexcept { return RealTraits< T >::log( x ); }
template< HasRealTraits T > LUNAD_HD T abs( const T& x ) noexcept { return RealTraits< T >::abs( x ); }
// clang-format on

template< HasRealTraits T >
LUNAD_HD T atan2( const T& y, const T& x ) noexcept
{
    return RealTraits< T >::atan2( y, x );
}

// x^p for a constant exponent p. For x^2 and x^3 use square and cube: pow is slower and not bitwise
// equal to the products.
template< HasRealTraits T >
LUNAD_HD T pow( const T& x, const PrimalOf< T >& p ) noexcept
{
    return RealTraits< T >::pow( x, p );
}

// The hyperbolic functions, and x^y for a variable exponent y: optional members of RealTraits, which the built-in
// types and the duals provide.
template< HasRealTraits T >
    requires requires( const T& x ) { RealTraits< T >::sinh( x ); }
LUNAD_HD T sinh( const T& x ) noexcept
{
    return RealTraits< T >::sinh( x );
}

template< HasRealTraits T >
    requires requires( const T& x ) { RealTraits< T >::cosh( x ); }
LUNAD_HD T cosh( const T& x ) noexcept
{
    return RealTraits< T >::cosh( x );
}

template< HasRealTraits T >
    requires requires( const T& x ) { RealTraits< T >::tanh( x ); }
LUNAD_HD T tanh( const T& x ) noexcept
{
    return RealTraits< T >::tanh( x );
}

// x^y for a variable exponent y, x > 0: the derivative of exp( y log x ), so the logarithm's domain. For a constant
// exponent use pow( x, p ), which holds for any x. For the primal type itself, pow( x, p ) above.
template< HasRealTraits T >
    requires( !std::same_as< T, PrimalOf< T > > ) && requires( const T& x ) { RealTraits< T >::pow( x, x ); }
LUNAD_HD T pow( const T& x, const T& y ) noexcept
{
    return RealTraits< T >::pow( x, y );
}

// A lunad scalar type (docs/design.md, "Scalar types"): what code generic over its scalar type T may assume of it.
// Arithmetic with T and with the primal type (double literals for double-based types), comparisons giving
// MaskOf< T >, and lunad's functions. No implicit conversion from integers: write 2.0, not 2.
template< class T >
concept Real = HasRealTraits< T > && std::copyable< T > && std::constructible_from< T, PrimalOf< T > > &&
               requires( const T a, const T b, const PrimalOf< T > c, const MaskOf< T > m, T& r ) {
                   { -a } -> std::convertible_to< T >;
                   { a + b } -> std::convertible_to< T >;
                   { a - b } -> std::convertible_to< T >;
                   { a * b } -> std::convertible_to< T >;
                   { a / b } -> std::convertible_to< T >;
                   { a + c } -> std::convertible_to< T >;
                   { a - c } -> std::convertible_to< T >;
                   { a * c } -> std::convertible_to< T >;
                   { a / c } -> std::convertible_to< T >;
                   { c + a } -> std::convertible_to< T >;
                   { c - a } -> std::convertible_to< T >;
                   { c * a } -> std::convertible_to< T >;
                   { c / a } -> std::convertible_to< T >;
                   r += a;
                   r -= a;
                   r *= a;
                   r /= a;
                   r += c;
                   r -= c;
                   r *= c;
                   r /= c;
                   { a < b } -> std::same_as< MaskOf< T > >;
                   { a <= b } -> std::same_as< MaskOf< T > >;
                   { a > b } -> std::same_as< MaskOf< T > >;
                   { a >= b } -> std::same_as< MaskOf< T > >;
                   { a < c } -> std::same_as< MaskOf< T > >;
                   { a > c } -> std::same_as< MaskOf< T > >;
                   { c < a } -> std::same_as< MaskOf< T > >;
                   { c > a } -> std::same_as< MaskOf< T > >;
                   { RealTraits< T >::primal( a ) } -> std::same_as< PrimalOf< T > >;
                   { RealTraits< T >::select( m, a, b ) } -> std::same_as< T >;
                   { RealTraits< T >::square( a ) } -> std::same_as< T >;
                   { RealTraits< T >::cube( a ) } -> std::same_as< T >;
                   { RealTraits< T >::sqrt( a ) } -> std::same_as< T >;
                   { RealTraits< T >::cbrt( a ) } -> std::same_as< T >;
                   { RealTraits< T >::sin( a ) } -> std::same_as< T >;
                   { RealTraits< T >::cos( a ) } -> std::same_as< T >;
                   { RealTraits< T >::tan( a ) } -> std::same_as< T >;
                   { RealTraits< T >::asin( a ) } -> std::same_as< T >;
                   { RealTraits< T >::acos( a ) } -> std::same_as< T >;
                   { RealTraits< T >::atan( a ) } -> std::same_as< T >;
                   { RealTraits< T >::exp( a ) } -> std::same_as< T >;
                   { RealTraits< T >::log( a ) } -> std::same_as< T >;
                   { RealTraits< T >::abs( a ) } -> std::same_as< T >;
                   { RealTraits< T >::atan2( a, b ) } -> std::same_as< T >;
                   { RealTraits< T >::pow( a, c ) } -> std::same_as< T >;
               };

} // namespace lunad
