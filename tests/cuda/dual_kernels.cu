// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// The CUDA test kernels: scalar duals and the Real functions instantiated in device code.
#include <cstddef>
#include <string>

#include <cuda_runtime.h>

#include "lunad/dual.hpp"
#include "lunad/storage.hpp"

#include "../two_body_dual.hpp"
#include "dual_kernels.hpp"

namespace lunad::cuda_test
{
namespace
{

template< class D >
__global__ void two_body_kernel(
    const double* positions, double mu, double* accel, double* jacobian, std::size_t n_points )
{
    const std::size_t i{ blockIdx.x * static_cast< std::size_t >( blockDim.x ) + threadIdx.x };
    if ( i < n_points )
    {
        test::two_body_jacobian< D >( positions + 3 * i, mu, accel + 3 * i, jacobian + 9 * i );
    }
}

} // namespace

int device_count() noexcept
{
    int n{ 0 };
    return cudaGetDeviceCount( &n ) == cudaSuccess ? n : 0;
}

LaunchResult two_body_jacobian_on_device(
    const double* positions, double mu, double* accel, double* jacobian, std::size_t n_points, bool bounded )
{
    double* d_pos{ nullptr };
    double* d_acc{ nullptr };
    double* d_jac{ nullptr };
    const std::size_t b3{ 3 * n_points * sizeof( double ) };
    const std::size_t b9{ 9 * n_points * sizeof( double ) };
    LaunchResult r{};
    cudaError_t e{ cudaSuccess };
    if ( ( e = cudaMalloc( &d_pos, b3 ) ) != cudaSuccess || ( e = cudaMalloc( &d_acc, b3 ) ) != cudaSuccess ||
         ( e = cudaMalloc( &d_jac, b9 ) ) != cudaSuccess )
    {
        r.message = std::string{ "cudaMalloc: " } + cudaGetErrorString( e );
    }
    else if ( ( e = cudaMemcpy( d_pos, positions, b3, cudaMemcpyHostToDevice ) ) != cudaSuccess )
    {
        r.message = std::string{ "cudaMemcpy H2D: " } + cudaGetErrorString( e );
    }
    else
    {
        const unsigned block{ 128 };
        const auto grid{ static_cast< unsigned >( ( n_points + block - 1 ) / block ) };
        // SpacesInAngles would split the launch chevrons.
        // clang-format off
        if ( bounded )
        {
            two_body_kernel< Dual< double, Bounded< 8 > > ><<<grid, block>>>( d_pos, mu, d_acc, d_jac, n_points );
        }
        else
        {
            two_body_kernel< Dual< double, Static< 3 > > ><<<grid, block>>>( d_pos, mu, d_acc, d_jac, n_points );
        }
        // clang-format on
        if ( ( e = cudaGetLastError() ) != cudaSuccess || ( e = cudaDeviceSynchronize() ) != cudaSuccess )
        {
            r.message = std::string{ "kernel: " } + cudaGetErrorString( e );
        }
        else if (
            ( e = cudaMemcpy( accel, d_acc, b3, cudaMemcpyDeviceToHost ) ) != cudaSuccess ||
            ( e = cudaMemcpy( jacobian, d_jac, b9, cudaMemcpyDeviceToHost ) ) != cudaSuccess )
        {
            r.message = std::string{ "cudaMemcpy D2H: " } + cudaGetErrorString( e );
        }
        else
        {
            r.ok = true;
        }
    }
    cudaFree( d_pos );
    cudaFree( d_acc );
    cudaFree( d_jac );
    return r;
}

} // namespace lunad::cuda_test
