//===- ActivityAnalysis.h - Declaration of Activity Analysis  -----------===//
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
// This file contains the declaration of Activity Analysis -- an AD-specific
// analysis that deduces if a given instruction or value can impact the
// calculation of a derivative. This file consists of two mutually recursive
// functions that compute this for values and instructions, respectively.
//
//===----------------------------------------------------------------------===//
#ifndef ENZYME_ACTIVE_VAR_H
#define ENZYME_ACTIVE_VAR_H 1

#include <cassert>
#include <cstdint>
#include <deque>
#include <memory>

#include <llvm/Config/llvm-config.h>
#define private public
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Transforms/Utils/ScalarEvolutionExpander.h"
#undef private

#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Value.h"

#include "llvm/Support/CommandLine.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/IR/InstVisitor.h"

#include "ActivityReEvaluation.h"
#include "PersistentPtrSet.h"
#include "ScopedPtrSet.h"
#include "TypeAnalysis/TypeAnalysis.h"
#include "Utils.h"

extern "C" {
extern llvm::cl::opt<bool> EnzymePrintActivity;
extern llvm::cl::opt<bool> EnzymeNonmarkedGlobalsInactive;
extern llvm::cl::opt<bool> EnzymeGlobalActivity;
extern llvm::cl::opt<bool> EnzymeEmptyFnInactive;
extern llvm::cl::opt<bool> EnzymeEnableRecursiveHypotheses;
}

class PreProcessCache;

// A map of MPI comm allocators (otherwise inactive) to the
// argument of the Comm* they allocate into.
extern const llvm::StringMap<size_t> MPIInactiveCommAllocators;

/// Return whether the call is always inactive by definition.
bool isInactiveCall(llvm::CallBase &CI);

/// Helper class to analyze the differential activity
class ActivityAnalyzer {
  PreProcessCache &PPC;

  /// Aliasing Information
  llvm::AAResults &AA;

  // Blocks not to be analyzed
  const llvm::SmallPtrSetImpl<llvm::BasicBlock *> &notForAnalysis;

  /// Library Information
  llvm::TargetLibraryInfo &TLI;

public:
  /// Whether the returns of the function being analyzed are active
  const DIFFE_TYPE ActiveReturns;

private:
  /// Direction of current analysis
  const uint8_t directions;
  /// Analyze up based off of operands
  static constexpr uint8_t UP = 1;
  /// Analyze down based off uses
  static constexpr uint8_t DOWN = 2;

  // A hypothesis starts from a snapshot of what its creator knows, and every
  // value and instruction of a function can pass through these sets. They share
  // their structure across copies, so that the cost of a hypothesis follows
  // what it learns and not the size of the function.

  /// Instructions that don't propagate adjoints
  /// These instructions could return an active pointer, but
  /// do not propagate adjoints themselves
  PersistentPtrSet<llvm::Instruction> ConstantInstructions;

  /// Instructions that could propagate adjoints
  PersistentPtrSet<llvm::Instruction> ActiveInstructions;

  /// Values that do not contain derivative information, either
  /// directly or as a pointer to
  PersistentPtrSet<llvm::Value> ConstantValues;

  /// Values that may contain derivative information
  PersistentPtrSet<llvm::Value> ActiveValues;

  /// Values currently assumed active by this or an enclosing hypothesis.
  /// They must not be erased from ActiveValues and re-evaluated until the
  /// hypothesis finishes and merges back into its parent.
  ScopedPtrSet<llvm::Value *, 2> AssumedActiveValues;

  /// Intermediate pointers which are created by inactive instructions
  /// but are marked as active values to inductively determine their
  /// activity.
  llvm::SmallPtrSet<llvm::Value *, 1> DeducingPointers;

public:
  /// Construct the analyzer from the a previous set of constant and active
  /// values and whether returns are active. The all arguments of the functions
  /// being analyzed must be in the set of constant and active values, lest an
  /// error occur during analysis
  ActivityAnalyzer(
      PreProcessCache &PPC, llvm::AAResults &AA_,
      const llvm::SmallPtrSetImpl<llvm::BasicBlock *> &notForAnalysis_,
      llvm::TargetLibraryInfo &TLI_,
      const llvm::SmallPtrSetImpl<llvm::Value *> &ConstantValues,
      const llvm::SmallPtrSetImpl<llvm::Value *> &ActiveValues,
      DIFFE_TYPE ActiveReturns)
      : PPC(PPC), AA(AA_), notForAnalysis(notForAnalysis_), TLI(TLI_),
        ActiveReturns(ActiveReturns), directions(UP | DOWN),
        MemorySearch(std::make_shared<MemorySearchCandidates>()) {
    for (auto V : ConstantValues)
      this->ConstantValues.insert(V);
    for (auto V : ActiveValues)
      this->ActiveValues.insert(V);
    InsertConstValueRecursionHandler = nullptr;
  }

  /// Return whether this instruction is known not to propagate adjoints
  /// Note that instructions could return an active pointer, but
  /// do not propagate adjoints themselves
  bool isConstantInstruction(TypeResults const &TR, llvm::Instruction *inst);

  /// Return whether this values is known not to contain derivative
  // information, either directly or as a pointer to
  bool isConstantValue(TypeResults const &TR, llvm::Value *val);

private:
  /// Advances only on a newly proved inactive value or instruction, not on
  /// repeated notifications or tentative inductive assumptions. Hypotheses
  /// start with empty re-evaluation maps, so their versions are independent.
  uint64_t InactiveFactsVersion = 0;

  enzyme_detail::ActivityReEvaluationMap<llvm::Instruction, llvm::Value>
      ReEvaluateValueIfInactiveInst;
  enzyme_detail::ActivityReEvaluationMap<llvm::Value, llvm::Value>
      ReEvaluateValueIfInactiveValue;
  enzyme_detail::ActivityReEvaluationMap<llvm::Value, llvm::Instruction>
      ReEvaluateInstIfInactiveValue;

  /// The one fact that a conclusion of activity rests on: either this
  /// instruction or this value is active. The two are not interchangeable. A
  /// load of a pointer is an inactive instruction whose value may be active.
  /// What waits for such an instruction to become inactive is due from the
  /// start, and is evaluated again, for nothing, after every new fact.
  struct ActivityCause {
    llvm::Instruction *Inst = nullptr;
    llvm::Value *Val = nullptr;
    static ActivityCause instruction(llvm::Instruction *I) {
      return ActivityCause{I, nullptr};
    }
    static ActivityCause value(llvm::Value *V) {
      return ActivityCause{nullptr, V};
    }
  };
  /// Evaluates V again once Cause is shown to be inactive.
  void reEvaluateValueIfInactive(ActivityCause Cause, llvm::Value *V);

  /// The instructions that a search of memory has to consider. Which ones those
  /// are depends only on the function, so an analyzer and its hypotheses share
  /// one list, built the first time a search runs.
  struct MemorySearchCandidates {
    bool Built = false;
    /// In the order of the function's blocks and of each block.
    llvm::SmallVector<llvm::Instruction *, 0> Instructions;
    /// The range of Instructions that belongs to a block.
    llvm::DenseMap<llvm::BasicBlock *, std::pair<unsigned, unsigned>> Blocks;
  };
  std::shared_ptr<MemorySearchCandidates> MemorySearch;

  /// Whether a search of memory can learn anything from this instruction,
  /// whichever value it searches for.
  bool isMemorySearchCandidate(llvm::Instruction *I);
  const MemorySearchCandidates &
  getMemorySearchCandidates(TypeResults const &TR);
  /// Calls F for the candidates that can run after Inst, in the order
  /// allFollowersOf visits them.
  void
  forEachMemorySearchFollower(TypeResults const &TR, llvm::Instruction *Inst,
                              llvm::function_ref<bool(llvm::Instruction *)> F);

  /// Runs the entries whose key this analyzer already knows to be inactive,
  /// when the hypothesis being imported knows it too.
  void runDeferredReEvaluations(TypeResults const &TR,
                                ActivityAnalyzer &Hypothesis);

  void InsertConstantInstruction(TypeResults const &TR, llvm::Instruction *I);
  llvm::SmallVector<llvm::Value *, 1> *InsertConstValueRecursionHandler;
  void InsertConstantValue(TypeResults const &TR, llvm::Value *V);

  /// Create a new analyzer starting from an existing Analyzer
  /// This is used to perform inductive assumptions
  ActivityAnalyzer(ActivityAnalyzer &Other, uint8_t directions)
      : PPC(Other.PPC), AA(Other.AA), notForAnalysis(Other.notForAnalysis),
        TLI(Other.TLI), ActiveReturns(Other.ActiveReturns),
        directions(directions),
        ConstantInstructions(Other.ConstantInstructions),
        ActiveInstructions(Other.ActiveInstructions),
        ConstantValues(Other.ConstantValues), ActiveValues(Other.ActiveValues),
        AssumedActiveValues(Other.AssumedActiveValues),
        DeducingPointers(Other.DeducingPointers),
        MemorySearch(Other.MemorySearch) {
    assert(directions != 0);
    assert((directions & Other.directions) == directions);
    assert((directions & Other.directions) != 0);
    InsertConstValueRecursionHandler = nullptr;
  }

  /// Import known constants from an existing analyzer
  void insertConstantsFrom(TypeResults const &TR,
                           ActivityAnalyzer &Hypothesis) {
    Hypothesis.ConstantInstructions.forEachMissingFrom(
        ConstantInstructions,
        [&](llvm::Instruction *I) { InsertConstantInstruction(TR, I); });
    Hypothesis.ConstantValues.forEachMissingFrom(
        ConstantValues, [&](llvm::Value *V) { InsertConstantValue(TR, V); });
    runDeferredReEvaluations(TR, Hypothesis);
  }

  /// Import known data from an existing analyzer
  void insertAllFrom(TypeResults const &TR, ActivityAnalyzer &Hypothesis,
                     llvm::Value *Orig, llvm::Value *Orig2 = nullptr) {
    // Record what the hypothesis found active before importing its constants.
    // Importing a constant re-evaluates whatever was waiting on it, but only
    // if that is already recorded as active. In the other order, a value the
    // hypothesis found active is recorded as active after the constant it was
    // waiting on has been imported, and is never re-evaluated.
    Hypothesis.ActiveInstructions.forEachMissingFrom(
        ActiveInstructions, [&](llvm::Instruction *I) {
          ActiveInstructions.insert(I);
          if (directions == 3 && EnzymeEnableRecursiveHypotheses) {
            ReEvaluateInstIfInactiveValue[Orig].insert(I);
            if (Orig2 && Orig2 != Orig)
              ReEvaluateInstIfInactiveValue[Orig2].insert(I);
          }
        });
    Hypothesis.ActiveValues.forEachMissingFrom(
        ActiveValues, [&](llvm::Value *V) {
          ActiveValues.insert(V);
          if (directions == 3 && EnzymeEnableRecursiveHypotheses) {
            ReEvaluateValueIfInactiveValue[Orig].insert(V);
            if (Orig2 && Orig2 != Orig)
              ReEvaluateValueIfInactiveValue[Orig2].insert(V);
          }
        });
    insertConstantsFrom(TR, Hypothesis);

    for (auto &pair : Hypothesis.ReEvaluateValueIfInactiveInst) {
      ReEvaluateValueIfInactiveInst[pair.first].insert(pair.second.begin(),
                                                       pair.second.end());
      if (ConstantInstructions.count(pair.first)) {
        InsertConstantInstruction(TR, pair.first);
      }
    }
    for (auto &pair : Hypothesis.ReEvaluateInstIfInactiveValue) {
      ReEvaluateInstIfInactiveValue[pair.first].insert(pair.second.begin(),
                                                       pair.second.end());
      if (ConstantValues.count(pair.first)) {
        InsertConstantValue(TR, pair.first);
      }
    }
    for (auto &pair : Hypothesis.ReEvaluateValueIfInactiveValue) {
      ReEvaluateValueIfInactiveValue[pair.first].insert(pair.second.begin(),
                                                        pair.second.end());
      if (ConstantValues.count(pair.first)) {
        InsertConstantValue(TR, pair.first);
      }
    }
  }

  /// Is the use of value val as an argument of call CI known to be inactive
  bool isFunctionArgumentConstant(llvm::CallInst *CI, llvm::Value *val);

  /// Is the instruction guaranteed to be inactive because of its operands.
  /// \p considerValue specifies that we ask whether the returned value, rather
  /// than the instruction itself is active.
  bool isInstructionInactiveFromOrigin(TypeResults const &TR, llvm::Value *val,
                                       bool considerValue);

  /// Can a local buffer passed to this call receive active data elsewhere?
  bool isLocalMemoryInactiveForCall(TypeResults const &TR, llvm::Value *val,
                                    llvm::CallInst *call);

  /// Return whether all inputs of call \p CI (its arguments, and globals under
  /// EnzymeGlobalActivity) are constant. When \p OnlyReadableArgs is true,
  /// nocapture write-only / return-like out-parameters are skipped.
  bool isCallInactiveFromInputs(TypeResults const &TR, llvm::CallInst *CI,
                                bool OnlyReadableArgs = false,
                                llvm::Value **ActiveArg = nullptr);

public:
  enum class UseActivity {
    // No Additional use activity info
    None = 0,

    // Recursively consider loads to identify a potential active load.
    // Intermediate stores into local allocations will be looked through.
    OnlyLoads = 1,

    // Only consider active stores into
    OnlyStores = 2,

    // Only consider active stores and pointer-style loads
    OnlyNonPointerStores = 3,

    // Only consider any (active or not) stores into
    AllStores = 4
  };
  /// Is the value free of any active uses
  bool isValueInactiveFromUsers(TypeResults const &TR, llvm::Value *val,
                                UseActivity UA,
                                llvm::Instruction **FoundInst = nullptr,
                                llvm::Value **FoundValue = nullptr);

  /// Is the value potentially actively returned or stored
  bool isValueActivelyStoredOrReturned(TypeResults const &TR, llvm::Value *val,
                                       bool outside = false);

private:
  /// StoredOrReturnedCache acts as an inductive cache of results for
  /// isValueActivelyStoredOrReturned
  std::map<std::pair<bool, llvm::Value *>, bool> StoredOrReturnedCache;
};

constexpr inline const char *to_string(ActivityAnalyzer::UseActivity UA) {
  switch (UA) {
  case ActivityAnalyzer::UseActivity::None:
    return "None";
  case ActivityAnalyzer::UseActivity::OnlyLoads:
    return "OnlyLoads";
  case ActivityAnalyzer::UseActivity::OnlyStores:
    return "OnlyStores";
  case ActivityAnalyzer::UseActivity::OnlyNonPointerStores:
    return "OnlyNonPointerStores";
  case ActivityAnalyzer::UseActivity::AllStores:
    return "AllStores";
  }
  return "<IllegaluseActivity>";
}
#endif
