// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// Generic test functions shared by the tests, on the host and the device.

#include "lunad/config.hpp"
#include "lunad/real.hpp"

namespace lunad::test
{

// A generic expression using every arithmetic form and most elementary functions (two inputs), smooth for x in
// [0.5, 4], y in [-2, 2] so that finite differences are a usable oracle.
template< Real T >
LUNAD_HD T mixed_expression( const T& x, const T& y )
{
    namespace m = lunad;
    const T r{ m::sqrt( m::square( x ) + m::square( y ) ) };
    T f{ r * m::sin( x ) / m::exp( y ) - m::atan2( y, x ) };
    f += 2.0 * m::log( m::abs( x ) ) - m::cos( y ) / 3.0;
    f -= m::pow( r, 1.5 ) + 1.0 / ( 2.0 + m::atan( x * y ) ); // atan > -pi/2: no pole
    f *= 0.5 - m::cbrt( y + 3.0 );                            // away from cbrt's infinite slope at 0
    f /= 2.0 + m::tan( 0.1 * x );
    return f + ( 4.0 - m::asin( 0.1 * y ) * m::acos( 0.2 * x ) );
}

// mixed_expression and the optional functions (the hyperbolic ones, pow with a variable exponent): every function of
// real.hpp, for the device's test against the host. The same domain.
template< Real T >
LUNAD_HD T every_function( const T& x, const T& y )
{
    namespace m = lunad;
    return mixed_expression( x, y ) + m::sinh( 0.3 * x ) * m::cosh( 0.2 * y ) - m::tanh( x - y ) +
           m::pow( x, 0.25 * y );
}

} // namespace lunad::test
