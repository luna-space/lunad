// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// Derivatives of a function in one call (docs/design.md, "Derivatives in one call"); host code:
//
//   const auto accel = []( const auto& r, const auto& mu ) { return acceleration( r, mu ); };
//   const auto [a, da_dr, da_dmu] = lunad::jacobian( accel, r, mu );   // the value, then one block per input
//   const auto [a2, da_dr2] = lunad::jacobian( accel, r, lunad::constant( mu ) );
//   const auto [u, du_dr] = lunad::gradient( potential, r );
//   const auto [y, dy] = lunad::derivative( f, 0.7 );
//
// The inputs are doubles or fixed-size vectors of doubles (Vector< double, N >); constant( x ) passes x unchanged and
// is not differentiated. Each differentiated input gets its own columns of a Dual< double, Static< K > >, K the
// total input size, so there is no heap and the cost is that of seeding by hand. The function is called once, with
// the seeded inputs; it must be generic over the scalar type and return a scalar or a fixed-size vector (not an Eigen
// expression that refers to its locals).
//
// Block shapes, for an input of size n and an output of size m:
//   scalar output, scalar input: double               scalar output, vector input: Vector< double, n > (gradient)
//   vector output, scalar input: Vector< double, m >  vector output, vector input: Matrix< double, m, n >
//
// jacobian( f, x... ) and gradient( f, x... ) overload jacobian( y ) and gradient( y ) of jacobian.hpp, which read a
// result's derivatives back: a call with one argument that is a vector of duals (a dual) is the latter's.
#include <array>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include <Eigen/Core>

#include "lunad/dual.hpp"
#include "lunad/eigen.hpp"
#include "lunad/jacobian.hpp"
#include "lunad/real.hpp"
#include "lunad/storage.hpp"

namespace lunad
{

// An input that is passed through and not differentiated.
template< class T >
struct Constant
{
    T value;
};

template< class T >
[[nodiscard]] constexpr Constant< T > constant( const T& x )
{
    return Constant< T >{ x };
}

namespace detail
{

// Number of derivative columns of an input: 1 for a double, N for a Vector< double, N >, 0 for a constant.
template< class X >
struct InputSize;

template<>
struct InputSize< double >
{
    static constexpr int value = 1;
};

template< int N >
struct InputSize< Vector< double, N > >
{
    static constexpr int value = N;
};

template< class T >
struct InputSize< Constant< T > >
{
    static constexpr int value = 0;
};

template< class X >
inline constexpr int input_size = InputSize< std::remove_cvref_t< X > >::value;

// First column of each input: the sizes of the inputs before it.
template< class... X >
constexpr std::array< int, sizeof...( X ) > offsets() noexcept
{
    constexpr std::array< int, sizeof...( X ) > sizes{ input_size< X >... };
    std::array< int, sizeof...( X ) > o{};
    int sum = 0;
    for ( std::size_t i = 0; i < sizes.size(); ++i )
    {
        o[i] = sum;
        sum += sizes[i];
    }
    return o;
}

template< class D, class X >
auto seed_input( const X& x, int first )
{
    if constexpr ( std::is_same_v< X, double > )
    {
        return D::variable( x, static_cast< std::size_t >( first ) );
    }
    else if constexpr ( input_size< X > == 0 )
    {
        return x.value;
    }
    else
    {
        return lunad::seed< D >( x, static_cast< std::size_t >( first ) );
    }
}

// A plain value from f's result: Eigen expressions are evaluated while the seeded arguments they may refer to
// still exist (within the call's full-expression).
template< class Y >
auto evaluate( const Y& y )
{
    if constexpr ( requires { y.eval(); } )
    {
        return y.eval();
    }
    else
    {
        return y;
    }
}

template< class Y >
struct IsDualVector : std::false_type
{
};

template< class D, int M >
struct IsDualVector< Vector< D, M > > : std::true_type
{
};

// The derivative block of output y for the input with columns [First, First + Size).
template< int First, int Size, class D, int M >
auto block( const Vector< D, M >& y )
{
    const auto j = lunad::jacobian( y );
    if constexpr ( Size == 1 )
    {
        return Vector< double, M >{ j.col( First ) };
    }
    else
    {
        return Matrix< double, M, Size >{ j.template middleCols< Size >( First ) };
    }
}

template< int First, int Size, class D >
auto block( const D& y )
{
    if constexpr ( Size == 1 )
    {
        return y.d[First];
    }
    else
    {
        Vector< double, Size > g;
        for ( Eigen::Index i = 0; i < Size; ++i )
        {
            g[i] = y.d[static_cast< std::size_t >( First + i )];
        }
        return g;
    }
}

template< class D, class Y, class... X, std::size_t... I >
auto value_and_blocks( const Y& y, std::index_sequence< I... > /*inputs*/ )
{
    constexpr auto first = offsets< X... >();
    constexpr std::array< int, sizeof...( X ) > size{ input_size< X >... };
    auto value = [&]
    {
        if constexpr ( IsDualVector< Y >::value )
        {
            return lunad::values( y );
        }
        else
        {
            return y.v;
        }
    }();
    // One block per differentiated input, in order.
    return std::tuple_cat(
        std::tuple{ value },
        [&]
        {
            if constexpr ( size[I] == 0 )
            {
                return std::tuple<>{};
            }
            else
            {
                return std::tuple{ block< first[I], size[I] >( y ) };
            }
        }()... );
}

} // namespace detail

// The value of f( x... ) and its derivative blocks with respect to each input that is not a constant().
template< class F, class... X >
[[nodiscard]] auto jacobian( const F& f, const X&... x )
{
    constexpr int columns = ( detail::input_size< X > + ... + 0 );
    static_assert( columns > 0, "lunad::jacobian: nothing to differentiate (all inputs are constant)" );
    using D = lunad::Dual< double, lunad::Static< static_cast< std::size_t >( columns ) > >;
    constexpr auto first = detail::offsets< X... >();
    const auto call = [&]< std::size_t... I >( std::index_sequence< I... > )
    { return detail::evaluate( f( detail::seed_input< D >( x, first[I] )... ) ); };
    const auto y = call( std::index_sequence_for< X... >{} ); // a dual, or a vector of duals
    return detail::value_and_blocks< D, std::remove_cvref_t< decltype( y ) >, X... >(
        y, std::index_sequence_for< X... >{} );
}

// The value of a scalar function and its gradient blocks (vectors for vector inputs).
template< class F, class... X >
[[nodiscard]] auto gradient( const F& f, const X&... x )
{
    return jacobian( f, x... );
}

// The value of f( x ) and its derivative, for a scalar input.
template< class F >
[[nodiscard]] auto derivative( const F& f, double x )
{
    return jacobian( f, x );
}

} // namespace lunad
