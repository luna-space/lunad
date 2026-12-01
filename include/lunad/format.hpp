// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// std::format for scalar duals (host code): "value [d0, d1, ...]".
//
//   std::println( "{:.3f}", y );   // 0.914 [1.542, -0.250]
//
// The format spec applies to every element, value and derivative parts alike; any spec of the element type works
// ({:>12.3e}, ...).

#include <cstddef>
#include <format>

#include "lunad/dual.hpp"
#include "lunad/real.hpp"
#include "lunad/storage.hpp"

template< lunad::HasRealTraits T, lunad::DerivativePolicy G >
// NOLINTNEXTLINE(bugprone-std-namespace-modification): allowed for program-defined types ([format.formatter.spec])
struct std::formatter< lunad::Dual< T, G >, char >
{
    std::formatter< T, char > element;

    constexpr auto parse( std::format_parse_context& ctx ) { return element.parse( ctx ); }

    auto format( const lunad::Dual< T, G >& x, std::format_context& ctx ) const
    {
        auto out = element.format( x.v, ctx );
        out = std::format_to( out, " [" );
        for ( std::size_t i = 0; i < x.columns(); ++i )
        {
            if ( i > 0 )
            {
                out = std::format_to( out, ", " );
            }
            ctx.advance_to( out );
            out = element.format( x.d[i], ctx );
        }
        return std::format_to( out, "]" );
    }
};
