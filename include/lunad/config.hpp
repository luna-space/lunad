// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
// not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#pragma once
// LUNAD_HD marks the functions callable from host and CUDA device code (docs/design.md, "Device code").

#ifdef __CUDACC__
#define LUNAD_HD __host__ __device__
#else
#define LUNAD_HD
#endif
