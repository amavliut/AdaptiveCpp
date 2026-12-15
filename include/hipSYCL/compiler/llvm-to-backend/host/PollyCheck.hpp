/*
 * This file is part of AdaptiveCpp, an implementation of SYCL and C++ standard
 * parallelism for CPUs and GPUs.
 *
 * Copyright The AdaptiveCpp Contributors
 *
 * AdaptiveCpp is released under the BSD 2-Clause "Simplified" License.
 * See file LICENSE in the project root for full license details.
 */
// SPDX-License-Identifier: BSD-2-Clause
#ifndef ACPP_HOST_POLLY_CHECK_HPP
#define ACPP_HOST_POLLY_CHECK_HPP

#include <llvm/IR/Module.h>

namespace hipsycl {
namespace compiler {

// Reports, on stderr, each loop around barriers of the kernels in M (a loop that contains a
// work-item loop): whether SCEV knows its trip count, and whether it lies in a SCoP that Polly
// builds, by default and with -polly-ignore-aliasing. Works on copies of M: M is not changed.
// Verbose: also Polly's remarks on the SCoPs it builds.
void reportScops(const llvm::Module &M, bool Verbose = false);

} // namespace compiler
} // namespace hipsycl

#endif
