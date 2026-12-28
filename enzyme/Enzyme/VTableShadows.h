//===- VTableShadows.h - Shadow vtables of inactive C++ objects -----------===//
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
// An object that only inactive code constructs still has a shadow where Enzyme
// cannot prove that the pointer to it is inactive, for example because a
// std::unique_ptr holds it. The constructor runs on the primal object alone and
// leaves the shadow zero. A virtual call through the owner then takes the
// derivative of the method from the shadow's vtable, as for any other object,
// and reads it through a null pointer.
//
// The functions here say which vtable pointers such a call leaves in the
// shadow. A standard library class is compiled elsewhere, and its methods have
// no derivative to find. Its shadow vtable holds the derivatives of wrappers,
// which call the method of the primal object and treat it as inactive. A class
// whose vtable the module defines uses the same shadow vtable as an object that
// differentiated code constructs.
//
// All of this follows the Itanium C++ ABI.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_VTABLE_SHADOWS_H
#define ENZYME_VTABLE_SHADOWS_H

#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/InstrTypes.h"

#include "EnzymeLogic.h"

/// What the derivatives of a function that is called through a pointer are for,
/// as part of a name: a mode, and the number of derivatives if there are
/// several. A shadow that holds such derivatives serves no other purpose.
std::string getShadowPurpose(DerivativeMode mode, unsigned width,
                             bool runtimeActivity = false);

/// Whether the program itself gives GV a shadow.
bool hasShadowFromProgram(const llvm::GlobalVariable &GV);

/// LLVM can store a constant table of addresses as distances from the table,
/// which llvm.load.relative reads. Turn such tables back into tables of
/// addresses, which can have a shadow. Return whether M changed.
bool expandRelativeTables(llvm::Module &M);

/// If a call through Callee loads the function from a constant that this module
/// only declares, return that constant. The derivatives of the functions in it
/// are not known, unless the program gives the constant a shadow. Certain is
/// set to whether the function cannot come from anywhere else.
llvm::GlobalVariable *getUnknownFunctionTable(llvm::Value *Callee,
                                              bool &Certain);

/// What GradientUtils::GetOrCreateShadowFunction needs to create a derivative.
struct ShadowFunctionOptions {
  RequestContext context;
  EnzymeLogic &Logic;
  llvm::TargetLibraryInfo &TLI;
  TypeAnalysis &TA;
  DerivativeMode mode;
  bool runtimeActivity;
  bool strongZero;
  unsigned width;
  bool AtomicAdd;
};

/// A vtable pointer in the shadow of an object, Offset bytes into it.
struct ShadowVTablePointer {
  uint64_t Offset;
  llvm::Constant *AddressPoint;
};

/// If call is a constructor of a standard exception or stream class, return the
/// vtable pointers that belong in the shadow of the object it constructs, which
/// is its first argument. Otherwise return none.
llvm::SmallVector<ShadowVTablePointer, 2>
getStdShadowVTablePointers(const llvm::CallBase &call,
                           const ShadowFunctionOptions &options);

/// If vtable is the vtable of a standard exception class, which this module
/// only declares, return its shadow. Otherwise return null.
llvm::Constant *
getStdExceptionShadowVTable(llvm::GlobalVariable &vtable,
                            const ShadowFunctionOptions &options);

/// Return the vtable pointers that call may leave at the start of the memory
/// its argument argNo points to, as constants of this module, without those
/// whose shadow vtable Enzyme may be unable to create.
///
/// The result is empty unless the call certainly stores one, and certainly does
/// not free the memory: the caller may then read it after the call.
llvm::SmallSetVector<llvm::Constant *, 2>
getStoredVTablePointers(const llvm::CallBase &call, unsigned argNo,
                        llvm::TargetLibraryInfo &TLI);

#endif // ENZYME_VTABLE_SHADOWS_H
