//===- ReturnedAddresses.h - Addresses from calls through pointers --------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the analysis that finds where a function that is called
// through a pointer can give its caller the address of constant memory.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_RETURNED_ADDRESSES_H
#define ENZYME_RETURNED_ADDRESSES_H

#include <memory>
#include <vector>

#include "llvm/ADT/STLExtras.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/IR/ValueMap.h"

class GradientUtils;

/// Constant memory is its own shadow. Where a direct call mixes the address of
/// constant memory with others, activity analysis sees it and reports it. The
/// function that a pointer leads to is not known there, and neither is what it
/// returns, or stores for its caller. The caller has to compare the address and
/// its shadow when the program runs.
///
/// This looks at all functions of the module that a pointer can lead to, and
/// keeps what it finds out about each function.
class ReturnedAddresses {
public:
  /// Whether an address that the function of \p gutils uses as active can be
  /// that of constant memory, because a function that is called through a
  /// pointer gave it back, here or in a function that this one calls.
  bool canBeConstant(const GradientUtils &gutils);

  void clear();

private:
  struct Summary {
    /// Returns an address.
    bool Returns = false;
    /// Stores an address where its caller can find it.
    bool Stores = false;
    /// Returns the address of a global variable.
    bool ReturnsGlobal = false;
    /// Gets an address back from a call through a pointer that can be one of
    /// its own arguments, or one that it found behind them.
    bool GetsArgument = false;
    /// The same for the address of a global variable.
    bool GetsGlobal = false;

    bool operator!=(const Summary &O) const {
      return Returns != O.Returns || Stores != O.Stores ||
             ReturnsGlobal != O.ReturnsGlobal ||
             GetsArgument != O.GetsArgument || GetsGlobal != O.GetsGlobal;
    }
  };

  /// Where an address can come from.
  struct Origins {
    bool Argument = false, Global = false;
    /// Whether an integer holds an address at all.
    bool Address = false;
  };

  using SummaryMap = llvm::ValueMap<const llvm::Function *, Summary>;
  /// Behind a pointer, because a pass has to be movable and this map is not.
  std::unique_ptr<SummaryMap> Known = std::make_unique<SummaryMap>();
  /// The functions that a pointer can lead to.
  std::vector<llvm::WeakVH> Targets;
  bool HasTargets = false;

  /// Call \p Use with each function that \p Call can lead to.
  void forEachTarget(llvm::CallBase &Call,
                     llvm::function_ref<void(llvm::Function &)> Use);
  /// Fill in what is not known yet of the functions that \p Call leads to.
  void learn(llvm::CallBase &Call);
  /// What the functions together do that \p Call can lead to.
  Summary summaryOf(llvm::CallBase &Call);
  Summary summarize(llvm::Function &F);
  Origins origins(llvm::Value *V);
};

#endif // ENZYME_RETURNED_ADDRESSES_H
