// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// Vector-valued duals (docs/design.md, "Vector duals"): Dual< Eigen::Matrix< S, M, 1 >, G > holds a value vector
// and one contiguous M x columns Jacobian (a structure of arrays): for integrators, linear maps and the composition of
// Jacobians (state transition matrices), where a whole Jacobian is an operand. Functions of the elements work on
// Vector< Dual< S, G >, M > (an array of structures) and convert with to_elements and from_elements. Callable on a
// CUDA device with Static and Bounded storage; Dynamic storage is host only.

#include <cstddef>
#include <utility>

#include <Eigen/Core>

#include "lunad/dual.hpp"
#include "lunad/real.hpp"
#include "lunad/storage.hpp"

namespace lunad
{

struct Dynamic; // host/dynamic.hpp

namespace detail
{

// Row vectors with more than one column must be row-major in Eigen.
constexpr int jacobian_options( int rows ) noexcept
{
    return rows == 1 ? Eigen::RowMajor : Eigen::ColMajor;
}

template< class S, int M, class G >
struct JacobianType;

template< class S, int M, std::size_t N >
struct JacobianType< S, M, Static< N > >
{
    using Type = Eigen::Matrix< S, M, static_cast< int >( N ), jacobian_options( M ) >;
};

// Fixed capacity, run-time column count: Eigen's MaxCols keeps it on the stack.
template< class S, int M, std::size_t Max >
struct JacobianType< S, M, Bounded< Max > >
{
    using Type = Eigen::Matrix< S, M, Eigen::Dynamic, jacobian_options( M ), M, static_cast< int >( Max ) >;
};

template< class S, int M >
struct JacobianType< S, M, Dynamic >
{
    using Type = Eigen::Matrix< S, M, Eigen::Dynamic, jacobian_options( M ) >;
};

} // namespace detail

template< HasRealTraits S, int M, DerivativePolicy G >
    requires( M >= 1 )
struct Dual< Eigen::Matrix< S, M, 1 >, G >
{
    using Value = Eigen::Matrix< S, M, 1 >;
    using Jacobian = detail::JacobianType< S, M, G >::Type;
    using Element = Dual< S, G >;

    Value v{ Value::Zero() };
    Jacobian d{ zero_jacobian( default_columns() ) };

    Dual() = default;

    // Constant: zero Jacobian with the default column count (N for Static< N >, 0 otherwise).
    LUNAD_HD explicit Dual( Value value )
        : v{ std::move( value ) }
    {
    }

    LUNAD_HD Dual( Value value, Jacobian jacobian )
        : v{ std::move( value ) }
        , d{ std::move( jacobian ) }
    {
    }

    // Independent vector variable occupying columns first .. first + M - 1 of n (docs/design.md, (5)).
    // Preconditions (unchecked): first + M <= n; n == N for Static< N >; n <= Max for Bounded< Max >.
    LUNAD_HD static Dual seed( const Value& value, std::size_t first, std::size_t n )
    {
        Dual r{ value, zero_jacobian( n ) };
        for ( int i{ 0 }; i < M; ++i )
        {
            r.d( i, static_cast< Eigen::Index >( first ) + i ) = S{ PrimalOf< S >{ 1.0 } };
        }
        return r;
    }

    [[nodiscard]] LUNAD_HD std::size_t columns() const { return static_cast< std::size_t >( d.cols() ); }

    // Element i as a scalar dual (copy of value i and Jacobian row i).
    LUNAD_HD Element operator[]( int i ) const
    {
        Element e{ v[i] };
        e.d.resize( columns() );
        for ( std::size_t c{ 0 }; c < columns(); ++c )
        {
            e.d[c] = d( i, static_cast< Eigen::Index >( c ) );
        }
        return e;
    }

    // Sets element i from a scalar dual. Precondition: e.columns() <= columns().
    LUNAD_HD void set( int i, const Element& e )
    {
        v[i] = e.v;
        for ( std::size_t c{ 0 }; c < columns(); ++c )
        {
            d( i, static_cast< Eigen::Index >( c ) ) = e.d.get( c );
        }
    }

    // ---- linear operations: value and Jacobian alike ----------------------------------------------

    LUNAD_HD friend Dual operator-( const Dual& a ) { return Dual{ -a.v, -a.d }; }

    LUNAD_HD friend Dual operator+( const Dual& a, const Dual& b ) { return Dual{ a.v + b.v, merged( a.d, b.d, 1 ) }; }

    LUNAD_HD friend Dual operator-( const Dual& a, const Dual& b ) { return Dual{ a.v - b.v, merged( a.d, b.d, -1 ) }; }

    LUNAD_HD friend Dual operator*( const S& c, const Dual& a ) { return Dual{ c * a.v, c * a.d }; }

    LUNAD_HD friend Dual operator*( const Dual& a, const S& c ) { return Dual{ a.v * c, a.d * c }; }

    LUNAD_HD friend Dual operator/( const Dual& a, const S& c ) { return Dual{ a.v / c, a.d / c }; }

    // Linear map A u: (A u).v = A u.v, (A u).d = A u.d (docs/design.md, (7)). The value is computed by the same
    // Eigen product as for a plain vector.
    template< int K >
    LUNAD_HD friend Dual< Eigen::Matrix< S, K, 1 >, G > operator*( const Eigen::Matrix< S, K, M >& A, const Dual& a )
    {
        using R = Dual< Eigen::Matrix< S, K, 1 >, G >;
        return R{ ( A * a.v ).eval(), ( A * a.d ).eval() };
    }

    LUNAD_HD static Jacobian zero_jacobian( std::size_t n )
    {
        if constexpr ( G::is_static )
        {
            static_cast< void >( n );
            return Jacobian::Zero();
        }
        else
        {
            return Jacobian::Zero( M, static_cast< Eigen::Index >( n ) );
        }
    }

private:
    LUNAD_HD static constexpr std::size_t default_columns()
    {
        if constexpr ( G::is_static )
        {
            return G::capacity;
        }
        else
        {
            return 0;
        }
    }

    // a + sign b for Jacobians whose column counts may differ (missing columns are zero).
    LUNAD_HD static Jacobian merged( const Jacobian& a, const Jacobian& b, int sign )
    {
        if ( a.cols() == b.cols() )
        {
            return sign > 0 ? Jacobian{ a + b } : Jacobian{ a - b };
        }
        const Eigen::Index n{ a.cols() < b.cols() ? b.cols() : a.cols() };
        Jacobian r{ Jacobian::Zero( M, n ) };
        r.leftCols( a.cols() ) = a;
        if ( sign > 0 )
        {
            r.leftCols( b.cols() ) += b;
        }
        else
        {
            r.leftCols( b.cols() ) -= b;
        }
        return r;
    }
};

template< HasRealTraits S, int M, DerivativePolicy G >
using VectorDual = Dual< Eigen::Matrix< S, M, 1 >, G >;

// Structure of arrays -> array of structures (exact copy).
template< HasRealTraits S, int M, DerivativePolicy G >
LUNAD_HD Eigen::Matrix< Dual< S, G >, M, 1 > to_elements( const VectorDual< S, M, G >& x )
{
    Eigen::Matrix< Dual< S, G >, M, 1 > e;
    for ( int i{ 0 }; i < M; ++i )
    {
        e[i] = x[i];
    }
    return e;
}

// Array of structures -> structure of arrays (exact copy); the column count is the largest of the
// elements' (missing columns are zero). Static: N.
template< HasRealTraits S, int M, DerivativePolicy G >
LUNAD_HD VectorDual< S, M, G > from_elements( const Eigen::Matrix< Dual< S, G >, M, 1 >& e )
{
    using R = VectorDual< S, M, G >;
    std::size_t n{ 0 };
    for ( int i{ 0 }; i < M; ++i )
    {
        n = e[i].columns() < n ? n : e[i].columns();
    }
    R r{ typename R::Value{}, R::zero_jacobian( n ) };
    for ( int i{ 0 }; i < M; ++i )
    {
        r.set( i, e[i] );
    }
    return r;
}

} // namespace lunad
