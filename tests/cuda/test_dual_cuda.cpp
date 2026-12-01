// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Scalar duals on a CUDA device against the host (docs/design.md, "Device code"). The two-body Jacobian uses only
// + - * / and the correctly rounded sqrt; with FMA contraction off on both sides, the device's results are bitwise
// the host's, with Static and with Bounded storage. Every elementary function runs on the device too, to the last
// bits the device's and the host's libraries differ by.
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "lunad/dual.hpp"
#include "lunad/storage.hpp"

#include "../test_functions.hpp"
#include "../two_body_dual.hpp"
#include "dual_kernels.hpp"

TEST_CASE( "A dual's two-body Jacobian on a CUDA device is bitwise the host's", "[dual][cuda]" )
{
    if ( lunad::cuda_test::device_count() == 0 )
    {
        SKIP( "no CUDA device" );
    }
    const double mu{ 398600.4415 };
    const std::size_t n{ 50000 };
    std::mt19937_64 rng{ 5 };
    std::uniform_real_distribution< double > u{ -42000.0, 42000.0 };
    std::vector< double > pos( 3 * n ); // ( n ): n elements; { n } would be one element
    for ( auto& x : pos )
    {
        x = u( rng );
    }
    for ( const bool bounded : { false, true } )
    {
        std::vector< double > acc( 3 * n );
        std::vector< double > jac( 9 * n );
        const auto r =
            lunad::cuda_test::two_body_jacobian_on_device( pos.data(), mu, acc.data(), jac.data(), n, bounded );
        INFO( r.message );
        REQUIRE( r.ok );

        std::size_t mismatches{ 0 };
        for ( std::size_t i{ 0 }; i < n; ++i )
        {
            std::array< double, 3 > a{};
            std::array< double, 9 > j{};
            lunad::test::two_body_jacobian( pos.data() + 3 * i, mu, a.data(), j.data() );
            for ( std::size_t k{ 0 }; k < 3; ++k )
            {
                mismatches += a[k] != acc[3 * i + k] ? 1U : 0U;
            }
            for ( std::size_t k{ 0 }; k < 9; ++k )
            {
                mismatches += j[k] != jac[9 * i + k] ? 1U : 0U;
            }
        }
        INFO( ( bounded ? "Bounded< 8 >" : "Static< 3 >" ) );
        CHECK( mismatches == 0 );
    }
}

TEST_CASE( "Every elementary function of a dual on a CUDA device, against the host", "[dual][cuda]" )
{
    if ( lunad::cuda_test::device_count() == 0 )
    {
        SKIP( "no CUDA device" );
    }
    using D = lunad::Dual< double, lunad::Static< 2 > >;
    const std::size_t n{ 10000 };
    std::mt19937_64 rng{ 17 };
    std::uniform_real_distribution< double > ux{ 0.5, 4.0 };
    std::uniform_real_distribution< double > uy{ -2.0, 2.0 };
    std::vector< double > x( n );
    std::vector< double > y( n );
    for ( std::size_t i{ 0 }; i < n; ++i )
    {
        x[i] = ux( rng );
        y[i] = uy( rng );
    }
    std::vector< double > out( 3 * n );
    const auto r = lunad::cuda_test::every_function_on_device( x.data(), y.data(), out.data(), n );
    INFO( r.message );
    REQUIRE( r.ok );

    // The device's elementary functions (libdevice) and the host's (the C library) differ in the last bits.
    double worst{ 0.0 };
    for ( std::size_t i{ 0 }; i < n; ++i )
    {
        const D h{ lunad::test::every_function( D::variable( x[i], 0 ), D::variable( y[i], 1 ) ) };
        const std::array< double, 3 > host{ h.v, h.d[0], h.d[1] };
        for ( std::size_t k{ 0 }; k < 3; ++k )
        {
            const double scale{ 1.0 + std::fabs( host[k] ) };
            const double error{ std::fabs( out[3 * i + k] - host[k] ) / scale };
            worst = error > worst ? error : worst;
        }
    }
    INFO( "the largest difference, relative: " << worst );
    CHECK( worst < 1e-13 );
}
