// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// The derivative storage policies of Dual< V, G > (docs/design.md, "Storage"): Static< N > and Bounded< Max >, without
// allocation, callable on a CUDA device. The host-only Dynamic policy is in lunad/dynamic.hpp.
//
// A policy G provides `template< class T > using Storage = ...`, a container of derivative columns
// with:
//   size()                 number of columns
//   resize( n )            set the number of columns; new columns are zero
//   operator[]( i )        column i, i < size()
//   get( i )               column i, or zero for i >= size() (operands of different sizes)
//   merged_size( a, b )    number of columns of a result with operands a and b
// and `is_static` (column count fixed at compile time).
//
// Columns beyond size() read as zero, so a constant (zero columns) combines with a variable (n
// columns) without special cases.

#include <array>
#include <concepts>
#include <cstddef>

#include "lunad/config.hpp"

namespace lunad
{

template< class T, std::size_t N >
struct StaticStorage
{
    std::array< T, N > data{};

    [[nodiscard]] LUNAD_HD static constexpr std::size_t size() noexcept { return N; }

    // Precondition n == N (unchecked); kept so that generic code can call it for every policy.
    LUNAD_HD constexpr void resize( std::size_t /*n*/ ) noexcept {}

    LUNAD_HD constexpr T& operator[]( std::size_t i ) noexcept { return data[i]; }

    LUNAD_HD constexpr const T& operator[]( std::size_t i ) const noexcept { return data[i]; }

    [[nodiscard]] LUNAD_HD constexpr const T& get( std::size_t i ) const noexcept { return data[i]; }

    LUNAD_HD static constexpr std::size_t merged_size( const StaticStorage& /*a*/, const StaticStorage& /*b*/ ) noexcept
    {
        return N;
    }
};

// Capacity Max, run-time column count n <= Max. Invariant: entries n..Max-1 are zero, so get( i ) needs
// no branch. No heap: usable on a GPU and in embedded code.
template< class T, std::size_t Max >
struct BoundedStorage
{
    std::array< T, Max > data{};
    std::size_t n{ 0 };

    [[nodiscard]] LUNAD_HD constexpr std::size_t size() const noexcept { return n; }

    // Precondition m <= Max (unchecked). Shrinking zeroes the dropped columns (invariant).
    LUNAD_HD constexpr void resize( std::size_t m ) noexcept
    {
        for ( std::size_t i{ m }; i < n; ++i )
        {
            data[i] = T{};
        }
        n = m;
    }

    LUNAD_HD constexpr T& operator[]( std::size_t i ) noexcept { return data[i]; }

    LUNAD_HD constexpr const T& operator[]( std::size_t i ) const noexcept { return data[i]; }

    [[nodiscard]] LUNAD_HD constexpr const T& get( std::size_t i ) const noexcept { return data[i]; }

    LUNAD_HD static constexpr std::size_t merged_size( const BoundedStorage& a, const BoundedStorage& b ) noexcept
    {
        return a.n < b.n ? b.n : a.n;
    }
};

// N columns, fixed at compile time.
template< std::size_t N >
    requires( N >= 1 )
struct Static
{
    static constexpr bool is_static = true;
    static constexpr std::size_t capacity = N;

    template< class T >
    using Storage = StaticStorage< T, N >;
};

// Up to Max columns, the count chosen at run time (e.g. once a problem's size is known).
template< std::size_t Max >
    requires( Max >= 1 )
struct Bounded
{
    static constexpr bool is_static = false;
    static constexpr std::size_t capacity = Max;

    template< class T >
    using Storage = BoundedStorage< T, Max >;
};

template< class G >
concept DerivativePolicy = requires { typename G::template Storage< double >; } && requires {
    { G::is_static } -> std::convertible_to< bool >;
};

} // namespace lunad
