//===- PoolAllocations.h - Retained per-thread pool for derivative memory -===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// If using this code in an academic setting, please cite the following:
// @incollection{enzymeNeurips,
// title = {Instead of Rewriting Foreign Code for Machine Learning,
//          Automatically Synthesize Fast Gradients},
// author = {Moses, William S. and Churavy, Valentin},
// booktitle = {Advances in Neural Information Processing Systems 33},
// year = {2020},
// note = {To appear in},
// }
//
//===----------------------------------------------------------------------===//
//
// A derivative allocates its caches, shadows and growing buffers on every
// call and frees them before it returns or in its reverse pass. With
// -enzyme-pool-allocations, the calls to malloc, calloc, realloc and free
// that Enzyme emits for that memory are marked while derivatives are built,
// and once all derivatives of a module exist they are replaced by calls to a
// small per-thread pool emitted into the module. A freed block stays with
// the thread, up to -enzyme-pool-thread-bytes, and serves the next request of
// its size class, so a repeated gradient makes no system allocator call once
// a gradient has run on that thread.
//
// Every pooled block is a block malloc allocated, found by its usable size,
// so a block may leave or join the pool through plain free and malloc: a
// shadow the program frees itself needs no bookkeeping. The functions are
// private to each module; the per-thread state is one symbol, so every module
// of a process that carries the pool shares one pool per thread.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_POOL_ALLOCATIONS_H
#define ENZYME_POOL_ALLOCATIONS_H

#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CommandLine.h"

extern llvm::cl::opt<bool> EnzymePoolAllocations;

/// Whether the derivatives of this module take the memory they own from the
/// pool: the option is on, the target is one the pool's runtime supports, and
/// the module is not one whose derivatives another derivative differentiates
/// again.
bool canUsePoolAllocations(const llvm::Module &M);

/// Mark a call to malloc, calloc, realloc or free that Enzyme emitted for
/// memory a derivative owns, so that lowerPoolAllocations sends it to the
/// pool. Does nothing unless canUsePoolAllocations holds for its module.
void markPoolAllocation(llvm::CallInst *CI);

/// Whether I carries the mark of markPoolAllocation. Enzyme frees such an
/// allocation through the pool too, wherever it frees it.
bool hasPoolMark(const llvm::Instruction *I);

/// Replace every marked call with the pool's function, defining the pool's
/// runtime in the module where it is not defined yet. Runs once all
/// derivatives of the module are built. Returns whether it changed the module.
bool lowerPoolAllocations(llvm::Module &M);

#endif // ENZYME_POOL_ALLOCATIONS_H
