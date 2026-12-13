//===- ConstantPlaces.h - Memory that only holds constant-argument data ---===//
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
// This file declares the analysis that follows pointers to data of
// enzyme_const arguments, and the proof that a slot of stack or heap memory
// only ever holds such pointers, which lets static activity analysis treat
// what is read back from the slot as constant.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_CONSTANT_PLACES_H
#define ENZYME_CONSTANT_PLACES_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/Function.h"

#include "Utils.h"

/// Activity is decided per argument at a call. A function that keeps an
/// enzyme_const pointer in a slot which it passes on by reference beside
/// active pointers (a C++ lambda capturing by reference, a context struct)
/// therefore hands its callees a pointer they must treat as active, and the
/// only derivative storage Enzyme has for it is the constant data itself.
/// The same holds for a pointer chosen at run time between constant and other
/// data, the constant data of a global included.
///
/// Starting from \p Root and the activities of its arguments, follow the
/// pointers to data of constant arguments through \p Root and the functions
/// it reaches by direct calls. \p ConstantData receives the pointer arguments
/// of those functions that may refer to such data.
///
/// If \p Prove, also find the slots of memory allocated in those functions
/// that only ever receive pointers derived from constant arguments, stored
/// there or copied in with the bytes of constant data, and whose every read
/// and write is visible. If there are any, return a copy of \p Root, calling
/// copies of the functions concerned, in which loads from those slots are
/// marked "enzyme_inactive", pointer stores into them and copies of constant
/// data whose pointers are only read back from such slots are marked
/// ConstantPlaceStoreMD. In the copies, a read through a pointer chosen between
/// constant and other data also becomes a branch that reads either through a
/// pointer of its own.
///
/// The arguments in \p ConstantData, and the loads and calls that give back a
/// pointer to constant data kept in memory, carry ConstantArgumentDataAttr in
/// the copies, and instructions that move the address of such memory carry
/// ConstantArgumentAddressMD. The copies are appended to \p Clones; the
/// original functions are not changed. Returns nullptr if the copies would not
/// differ.
llvm::Function *specializeConstantPlaces(
    llvm::Function &Root, llvm::ArrayRef<DIFFE_TYPE> ArgActivity,
    llvm::function_ref<const llvm::TargetLibraryInfo &(llvm::Function &)>
        GetTLI,
    bool Prove, llvm::SmallVectorImpl<llvm::Function *> &Clones,
    llvm::SmallPtrSetImpl<llvm::Argument *> &ConstantData);

#endif // ENZYME_CONSTANT_PLACES_H
