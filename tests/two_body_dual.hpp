// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// A test function shared by the host and CUDA tests: the two-body acceleration a = -mu r / |r|^3, with its Jacobian
// da/dr by a dual of three columns; callable on a CUDA device. Only + - * / and the correctly rounded sqrt: with FMA
// contraction off, host and device results are bitwise equal.
#include <array>
#include <cstddef>

#include "lunad/config.hpp"
#include "lunad/dual.hpp"
#include "lunad/real.hpp"
#include "lunad/storage.hpp"

namespace lunad::test
{

template< Real T >
LUNAD_HD std::array< T, 3 > two_body( const std::array< T, 3 >& r, double mu ) noexcept
{
    const T rn2{ square( r[0] ) + square( r[1] ) + square( r[2] ) };
    const T k{ -mu / ( rn2 * sqrt( rn2 ) ) };
    return { k * r[0], k * r[1], k * r[2] };
}

// r0 = position[0..2]; writes accel[0..2] and the row-major 3x3 Jacobian da/dr. D: Dual< double, Static< 3 > >, or a
// run-time storage (Bounded) with three columns.
template< class D = Dual< double, Static< 3 > > >
LUNAD_HD void two_body_jacobian( const double* r0, double mu, double* accel, double* jacobian ) noexcept
{
    std::array< D, 3 > r{};
    for ( std::size_t i{ 0 }; i < 3; ++i )
    {
        r[i] = D::variable( r0[i], i, 3 );
    }
    const auto a = two_body( r, mu );
    for ( std::size_t i{ 0 }; i < 3; ++i )
    {
        accel[i] = a[i].v;
        for ( std::size_t j{ 0 }; j < 3; ++j )
        {
            jacobian[3 * i + j] = a[i].d[j];
        }
    }
}

} // namespace lunad::test
