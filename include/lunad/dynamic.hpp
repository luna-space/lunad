// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// Dynamic derivative storage (docs/design.md, "Storage"): any number of columns, on the heap; host only. For
// derivatives with many columns where their count is known at run time alone, not for code that runs in a loop of
// small functions (Static or Bounded storage is far faster there). An allocation that fails terminates: Dual's
// operations are noexcept.

#include <cstddef>
#include <vector>

#include "lunad/storage.hpp"

namespace lunad
{

template< class T >
struct DynamicStorage
{
    std::vector< T > data;

    [[nodiscard]] std::size_t size() const noexcept { return data.size(); }

    void resize( std::size_t m ) noexcept { data.resize( m ); }

    T& operator[]( std::size_t i ) noexcept { return data[i]; }

    const T& operator[]( std::size_t i ) const noexcept { return data[i]; }

    [[nodiscard]] T get( std::size_t i ) const noexcept { return i < data.size() ? data[i] : T{}; }

    static std::size_t merged_size( const DynamicStorage& a, const DynamicStorage& b ) noexcept
    {
        return a.size() < b.size() ? b.size() : a.size();
    }
};

struct Dynamic
{
    static constexpr bool is_static = false;

    template< class T >
    using Storage = DynamicStorage< T >;
};

} // namespace lunad
