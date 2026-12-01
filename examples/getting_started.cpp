// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The guide's first program (docs/guide/getting-started.md): a function written once for any scalar, run in double
// and in duals; a derivative by hand, a gradient in one call. Compiled and run by the tests.
#include <cmath>
#include <cstdio>
#include <exception>
#include <print>

#include "lunad/derivatives.hpp"
#include "lunad/dual.hpp"
#include "lunad/eigen.hpp"
#include "lunad/real.hpp"
#include "lunad/storage.hpp"

namespace
{

// [function]
// f( x, y ) = x sin( y ) + sqrt( x^2 + y^2 ), for any scalar type T: double, a dual, a dual of duals.
template< lunad::Real T >
T f( const T& x, const T& y )
{
    return x * lunad::sin( y ) + lunad::sqrt( lunad::square( x ) + lunad::square( y ) );
}
// [function]

int run()
{
    // [by-hand]
    // x and y as variables 0 and 1 of 2: derivative columns e_0 and e_1.
    using D = lunad::Dual< double, lunad::Static< 2 > >;
    const D x = D::variable( 3.0, 0 );
    const D y = D::variable( 4.0, 1 );
    const D z = f( x, y );
    std::println( "f = {:.6f}, df/dx = {:.6f}, df/dy = {:.6f}", z.v, z.d[0], z.d[1] );
    // The value is the double computation's, to the bit.
    const bool same = z.v == f( 3.0, 4.0 );
    // [by-hand]

    // [one-call]
    // The same in one call: the value, then one block per input (here scalars: df/dx, df/dy).
    const auto [value, df_dx, df_dy] =
        lunad::jacobian( []( const auto& a, const auto& b ) { return f( a, b ); }, 3.0, 4.0 );
    // [one-call]

    // df/dx = sin( y ) + x / r, df/dy = x cos( y ) + y / r, r = 5.
    const bool right = std::abs( z.d[0] - ( std::sin( 4.0 ) + 0.6 ) ) < 1e-15 &&
                       std::abs( z.d[1] - ( 3.0 * std::cos( 4.0 ) + 0.8 ) ) < 1e-15 && value == z.v &&
                       df_dx == z.d[0] && df_dy == z.d[1];
    return same && right ? 0 : 1;
}

} // namespace

int main()
{
    try
    {
        return run();
    }
    catch ( const std::exception& e )
    {
        std::fputs( e.what(), stderr );
        return 2;
    }
}
