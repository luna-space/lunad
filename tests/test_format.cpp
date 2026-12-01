// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// std::format for duals (lunad/format.hpp).
#include <format>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "lunad/dual.hpp"
#include "lunad/format.hpp"

namespace
{

using D2 = lunad::Dual< double, lunad::Static< 2 > >;

} // namespace

TEST_CASE( "std::format: dual numbers", "[format]" )
{
    const D2 x = D2::variable( 1.5, 0 );
    CHECK( std::format( "{}", x ) == "1.5 [1, 0]" );
    CHECK( std::format( "{:.2f}", x ) == "1.50 [1.00, 0.00]" );
    CHECK( std::format( "{:>6.1f}", x ) == "   1.5 [   1.0,    0.0]" );

    using Inner = lunad::Dual< double, lunad::Static< 1 > >;
    using Outer = lunad::Dual< Inner, lunad::Static< 1 > >;
    const Outer y = Outer::variable( Inner::variable( 0.5, 0 ), 0 );
    CHECK( std::format( "{}", y ) == "0.5 [1] [1 [0]]" );

    using DB = lunad::Dual< double, lunad::Bounded< 4 > >;
    CHECK( std::format( "{}", DB::variable( 2.0, 1, 3 ) ) == "2 [0, 1, 0]" );
    CHECK( std::format( "{}", DB{ 2.0 } ) == "2 []" );
}
