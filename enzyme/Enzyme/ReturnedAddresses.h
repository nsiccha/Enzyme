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

#include <cstdint>
#include <memory>
#include <vector>

#include "llvm/ADT/DenseMap.h"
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

  /// Note that \p C takes the addresses of functions that Enzyme has made. A
  /// derivative of a derivative can call them.
  void addTargets(llvm::Constant *C);

  /// Whether the function or a callee can read data through an address
  /// loaded from memory behind an argument.
  bool loadsAddress(llvm::Function &F);

  void clear();

private:
  struct Summary {
    /// Returns an address.
    bool Returns = false;
    /// Stores an address where its caller can find it.
    bool Stores = false;
    bool Loads = false;
    /// Returns the address of a global variable.
    bool ReturnsGlobal = false;
    /// Gets an address back from a call through a pointer that can be one of
    /// its own arguments, or one that it found behind them.
    bool GetsArgument = false;
    /// The same for the address of a global variable.
    bool GetsGlobal = false;
    /// How many arguments the calls through pointers have that it leads to, as
    /// one bit for each number.
    uint64_t PointerArities = 0;

    bool operator!=(const Summary &O) const {
      return Returns != O.Returns || Stores != O.Stores ||
             Loads != O.Loads || ReturnsGlobal != O.ReturnsGlobal ||
             GetsArgument != O.GetsArgument || GetsGlobal != O.GetsGlobal ||
             PointerArities != O.PointerArities;
    }
  };

  /// Where the values in a function come from.
  class Flow {
  public:
    enum : uint8_t {
      /// An argument of the function, or memory behind one.
      FromArgument = 1,
      /// A global variable, or memory behind one.
      FromGlobal = 2,
      /// An integer that is computed from an address.
      Address = 4,
      /// An integer as it was in memory, which can be a pointer.
      Copied = 8,
      /// A value read from memory behind an argument, rather than a spill.
      FromField = 16
    };

    Flow(llvm::Function &F, ReturnedAddresses &Known);
    uint8_t of(llvm::Value *V);
    /// Whether the integer \p V can be an address.
    bool isAddress(llvm::Value *V) { return of(V) & (Address | Copied); }

  private:
    llvm::DenseMap<const llvm::Value *, uint8_t> Bits;
    uint8_t through(llvm::Instruction &I, ReturnedAddresses &Known);
  };

  using SummaryMap = llvm::ValueMap<const llvm::Function *, Summary>;
  /// Behind a pointer, because a pass has to be movable and this map is not.
  std::unique_ptr<SummaryMap> Known = std::make_unique<SummaryMap>();
  /// The functions that a pointer can lead to.
  std::vector<llvm::WeakVH> Targets;
  bool HasTargets = false;
  /// The PointerArities of all that is known.
  uint64_t PointerArities = 0;

  /// Call \p Use with each function that \p Call can lead to.
  void forEachTarget(llvm::CallBase &Call,
                     llvm::function_ref<void(llvm::Function &)> Use);
  /// Fill in the summaries of a function or the targets of a call.
  void learn(llvm::Value &Root);
  /// What the functions together do that \p Call can lead to.
  Summary summaryOf(llvm::CallBase &Call);
  Summary summarize(llvm::Function &F);
};

#endif // ENZYME_RETURNED_ADDRESSES_H
