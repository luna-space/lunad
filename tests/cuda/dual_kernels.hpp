// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// The host's launcher of the CUDA test kernels: a plain C++ interface, so that the test itself never goes through
// nvcc.
#include <cstddef>
#include <string>

namespace lunad::cuda_test
{

struct LaunchResult
{
    bool ok{ false };
    std::string message;
};

// The number of CUDA devices; 0 without a driver or a device.
int device_count() noexcept;

// For each point i, r = positions[3i .. 3i+2]: the two-body acceleration a = -mu r / |r|^3 evaluated with a dual of
// three columns seeded on r, Static< 3 > storage or (bounded) Bounded< 8 >. Writes the 3 values to accel[3i ..] and
// the 3x3 Jacobian da/dr (row-major) to jacobian[9i ..].
LaunchResult two_body_jacobian_on_device(
    const double* positions, double mu, double* accel, double* jacobian, std::size_t n_points, bool bounded );

// For each point i, test::every_function( x[i], y[i] ) (test_functions.hpp) with a dual of two columns seeded on
// ( x, y ): the value and the two derivatives to out[3i .. 3i+2].
LaunchResult every_function_on_device( const double* x, const double* y, double* out, std::size_t n_points );

} // namespace lunad::cuda_test
