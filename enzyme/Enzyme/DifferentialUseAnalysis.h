//===- DifferentialUseAnalysis.h - Determine values needed in reverse pass-===//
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
// This file contains the declaration of Differential USe Analysis -- an
// AD-specific analysis that deduces if a given value is needed in the reverse
// pass.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_DIFFERENTIALUSEANALYSIS_H_
#define ENZYME_DIFFERENTIALUSEANALYSIS_H_

#include <deque>
#include <memory>
#include <map>
#include <set>

#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Instruction.h"
#include "llvm/Support/Compiler.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"

#include "DiffeGradientUtils.h"
#include "GradientUtils.h"
#include "LibraryFuncs.h"

extern "C" {
extern llvm::cl::opt<bool> EnzymePrintDiffUse;
}

extern llvm::StringMap<
    std::function<bool(const llvm::CallInst *, const GradientUtils *,
                       const llvm::Value *, bool, DerivativeMode, bool &)>>
    customDiffUseHandlers;

static inline std::string to_string(QueryType mode) {
  switch (mode) {
  case QueryType::Primal:
    return "Primal";
  case QueryType::Shadow:
    return "Shadow";
  case QueryType::ShadowByConstPrimal:
    return "ShadowByConstPrimal";
  }
  llvm_unreachable("illegal QueryType");
}

namespace DifferentialUseAnalysis {

/// Determine if a value is needed directly to compute the adjoint
/// of the given instruction user. `shadow` denotes whether we are considering
/// the shadow of the value (shadow=true) or the primal of the value
/// (shadow=false).
/// Recursive use is only usable in shadow mode.
bool is_use_directly_needed_in_reverse(
    const GradientUtils *gutils, const llvm::Value *val, DerivativeMode mode,
    const llvm::Instruction *user,
    const llvm::SmallPtrSetImpl<llvm::BasicBlock *> &oldUnreachable,
    QueryType shadow, bool *recursiveUse = nullptr);

/// Whether the reverse pass of \p F that runs after a separate augmented
/// forward pass never reads the primal of its argument \p argno, whatever the
/// activity of the arguments. This holds for an argument of floating-point type
/// that only reaches operations with an adjoint that needs none of their
/// operands (a sum, a product with a constant, a merge, a store, a return),
/// in F and in the functions F passes it to. A cycle of calls adds no use of
/// its own, so the answer also covers functions that call themselves or each
/// other. The answer depends on the code of F and of what it calls alone, and
/// is the same for every call of F in the module. \p known holds the answers
/// already found, and gets those this call finds.
bool reverseIgnoresPrimalArgument(const llvm::Function &F, unsigned argno,
                                  IgnoredPrimalMap &known);

/// Whether \p gutils, which makes one pass of a split derivative, passes no
/// primal for argument \p argno to the reverse pass of the callee of \p call,
/// because that reverse pass ignores it (reverseIgnoresPrimalArgument). Never
/// true for a combined derivative: there the call itself may move into the
/// reverse pass, with all its arguments.
bool callIgnoresPrimalInReverse(const GradientUtils *gutils,
                                const llvm::CallInst &call, unsigned argno);
/// Whether the derivative of the BLAS call `CI` reads the value `CI` itself
/// returned, rather than computing it again.
bool is_blas_return_needed_in_reverse(const GradientUtils *gutils,
                                      const llvm::CallInst *CI,
                                      DerivativeMode mode);

bool checkLoopyReductionPHI(const GradientUtils *gutils,
                            const llvm::PHINode *P0,
                            const llvm::Value *incomingVal);

void pushLoopyPHIPreheader(const GradientUtils *gutils, llvm::Value *V,
                           llvm::SetVector<llvm::Value *> &Intermediates,
                           std::deque<llvm::Value *> &todo);

/// Bookkeeping for the cyclic memoization of is_value_needed_in_reverse.
/// A query records itself in `seen` as not needed before it looks at its
/// users (an inductive claim), so a sub-query that reaches it through a cycle
/// reads that provisional entry. For a shadow query such a sub-query must not
/// be memoized as a final "not needed" when the key it read later turns out
/// to be needed: a loop-header phi whose shadow is needed through a value
/// extracted from it made its latch phi, whose only user it is, read as never
/// needed, and the primal its shadow is built from was dropped (Illegal
/// replace ficticious phi for a loop counter inserted into an iterator
/// state). Shadows are built structurally, from every operand, so a missed
/// shadow need has no later repair. Primal queries keep the inductive answer:
/// for a loop-carried value it is what lets the cache min-cut treat the phi
/// as the cut, and a primal that turns out needed is reached through a cache
/// or a recomputation.
struct UseCycleState {
  std::set<UsageKey> inProgress;
  std::set<UsageKey> tentativeSet;
  llvm::SmallVector<UsageKey, 16> tentative;
  bool consultedProvisional = false;
};

/// The `seen` map of a query of is_value_needed_in_reverse that starts from
/// what the choice of the values to cache settled: it behaves like the map
/// GradientUtils::populateSeenFromKnownRecompute returns, but looks up whether
/// a value is settled when the query first asks for it. A function has as many
/// settled values as instructions, and one such query for many of its loads and
/// calls, each of which reads few of them.
class SettledUses {
  const GradientUtils &gutils;
  std::map<UsageKey, bool> entries;
  // Keys erased although their value is settled
  std::set<UsageKey> forgotten;

public:
  using iterator = std::map<UsageKey, bool>::iterator;

  explicit SettledUses(const GradientUtils &gutils) : gutils(gutils) {}

  iterator find(const UsageKey &key) {
    auto found = entries.find(key);
    if (found == entries.end() && key.second == QueryType::Primal &&
        gutils.isPrimalUseSettled(key.first) && !forgotten.count(key))
      return entries.emplace(key, false).first;
    return found;
  }
  iterator end() { return entries.end(); }
  size_t count(const UsageKey &key) { return find(key) != end(); }
  bool &operator[](const UsageKey &key) { return entries[key]; }
  void erase(const UsageKey &key) {
    entries.erase(key);
    forgotten.insert(key);
  }
  void erase(iterator it) {
    UsageKey key = it->first;
    erase(key);
  }
};

/// Whether `user` is a phi of a loop header which cannot be recomputed in the
/// reverse pass, and `val` is the value an iteration of that loop computes for
/// the next one.
bool isBackedgeOfNonRecomputableLoopPHI(const GradientUtils *gutils,
                                        const llvm::Instruction *user,
                                        const llvm::Value *val);

/// `CachedPHIs` denotes that the caller itself asks about (or treats as
/// available, such as the canonical induction variable) each loop phi which
/// cannot be recomputed in the reverse pass, and caches it or what it is needed
/// for.
///
/// `seen` is a std::map<UsageKey, bool> or a SettledUses.
template <QueryType VT, bool OneLevel = false, bool CachedPHIs = false,
          typename SeenT>
inline bool is_value_needed_in_reverse(
    const GradientUtils *gutils, const llvm::Value *inst, DerivativeMode mode,
    SeenT &seen,
    const llvm::SmallPtrSetImpl<llvm::BasicBlock *> &oldUnreachable,
    UseCycleState *cs = nullptr);

template <QueryType VT, bool OneLevel = false, bool CachedPHIs = false,
          typename SeenT>
LLVM_ATTRIBUTE_ALWAYS_INLINE bool is_value_needed_in_reverse_impl(
    const GradientUtils *gutils, const llvm::Value *inst, DerivativeMode mode,
    SeenT &seen,
    const llvm::SmallPtrSetImpl<llvm::BasicBlock *> &oldUnreachable,
    UseCycleState &cs) {
  using namespace llvm;

  TypeResults const &TR = gutils->TR;
  static_assert(VT == QueryType::Primal || VT == QueryType::Shadow ||
                VT == QueryType::ShadowByConstPrimal);
  auto idx = UsageKey(inst, VT);
  if (auto ainst = dyn_cast<Instruction>(inst)) {
    assert(ainst->getParent()->getParent() == gutils->oldFunc);
  }

  if (VT == QueryType::Primal) {
    if (auto op = dyn_cast<BinaryOperator>(inst)) {
      if (op->getOpcode() == Instruction::FDiv) {
        if (!gutils->isConstantValue(const_cast<Value *>(inst)) &&
            !gutils->isConstantValue(op->getOperand(1))) {
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need: " << to_string(VT) << " of " << *inst
                         << " in reverse as is active div\n";
          return seen[idx] = true;
        }
      }
    }
    if (auto CI = dyn_cast<CallInst>(inst)) {
      if (is_blas_return_needed_in_reverse(gutils, CI, mode)) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need: " << to_string(VT) << " of " << *inst
                       << " in reverse as its derivative reads it\n";
        return seen[idx] = true;
      }
    }
    if (gutils->mode == DerivativeMode::ForwardModeError &&
        !gutils->isConstantValue(const_cast<Value *>(inst))) {
      if (EnzymePrintDiffUse)
        llvm::errs()
            << " Need: " << to_string(VT) << " of " << *inst
            << " in reverse as forward mode error always needs result\n";
      return seen[idx] = true;
    }
  }

  if (auto CI = dyn_cast<CallInst>(inst)) {
    StringRef funcName = getFuncNameFromCall(const_cast<CallInst *>(CI));
    if (funcName == "julia.get_pgcstack" || funcName == "julia.ptls_states")
      return seen[idx] = true;
  }

  bool inst_cv = gutils->isConstantValue(const_cast<Value *>(inst));

  // Consider all users of this value, do any of them need this in the reverse?
  for (auto use : inst->users()) {
    if (use == inst)
      continue;

    const Instruction *user = dyn_cast<Instruction>(use);

    // A shadow value is only needed in reverse if it or one of its descendants
    // is used in an active instruction.
    // If inst is a constant value, the primal may be used in its place and
    // thus required.
    if (VT == QueryType::Shadow || VT == QueryType::ShadowByConstPrimal ||
        inst_cv) {
      bool recursiveUse = false;
      if (is_use_directly_needed_in_reverse(
              gutils, inst, mode, user, oldUnreachable,
              (VT == QueryType::Shadow) ? QueryType::Shadow
                                        : QueryType::ShadowByConstPrimal,
              &recursiveUse)) {
        return seen[idx] = true;
      }

      if (recursiveUse && !OneLevel) {
        bool val;
        if (VT == QueryType::Shadow)
          val = is_value_needed_in_reverse<QueryType::Shadow>(
              gutils, user, mode, seen, oldUnreachable, &cs);
        else
          val = is_value_needed_in_reverse<QueryType::ShadowByConstPrimal>(
              gutils, user, mode, seen, oldUnreachable, &cs);
        if (val) {
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need: " << to_string(VT) << " of " << *inst
                         << " in reverse as shadow sub-need " << *user << "\n";
          return seen[idx] = true;
        }
      }

      if (!TR.allFloat(const_cast<Value *>(inst)))
        if (auto IVI = dyn_cast<Instruction>(user)) {
          bool inserted = false;
          if (auto II = dyn_cast<InsertValueInst>(IVI))
            inserted = II->getInsertedValueOperand() == inst ||
                       II->getAggregateOperand() == inst;
          if (auto II = dyn_cast<ExtractValueInst>(IVI))
            inserted = II->getAggregateOperand() == inst;
          if (auto II = dyn_cast<InsertElementInst>(IVI))
            inserted = II->getOperand(1) == inst || II->getOperand(0) == inst;
          if (auto II = dyn_cast<ExtractElementInst>(IVI))
            inserted = II->getOperand(0) == inst;
          if (inserted) {
            SmallVector<const Instruction *, 1> todo;
            todo.push_back(IVI);
            while (todo.size()) {
              auto cur = todo.pop_back_val();
              for (auto u : cur->users()) {
                if (auto IVI2 = dyn_cast<InsertValueInst>(u)) {
                  todo.push_back(IVI2);
                  continue;
                }
                if (auto IVI2 = dyn_cast<ExtractValueInst>(u)) {
                  todo.push_back(IVI2);
                  continue;
                }
                if (auto IVI2 = dyn_cast<InsertElementInst>(u)) {
                  todo.push_back(IVI2);
                  continue;
                }
                if (auto IVI2 = dyn_cast<ExtractElementInst>(u)) {
                  todo.push_back(IVI2);
                  continue;
                }

                bool partial = false;
                if (auto UI = dyn_cast<Instruction>(u)) {
                  if (!gutils->isConstantValue(
                          const_cast<Instruction *>(cur))) {
                    bool recursiveUse = false;
                    if (is_use_directly_needed_in_reverse(
                            gutils, cur, mode, UI, oldUnreachable,
                            QueryType::Shadow, &recursiveUse)) {
                      partial = true;
                    } else if (recursiveUse && !OneLevel) {
                      partial = is_value_needed_in_reverse<QueryType::Shadow>(
                          gutils, UI, mode, seen, oldUnreachable, &cs);
                    }
                  } else if (VT == QueryType::Shadow) {
                    bool recursiveUse = false;
                    if (is_use_directly_needed_in_reverse(
                            gutils, cur, mode, UI, oldUnreachable,
                            QueryType::ShadowByConstPrimal, &recursiveUse)) {
                      partial = true;
                    } else if (recursiveUse && !OneLevel) {
                      partial = is_value_needed_in_reverse<
                          QueryType::ShadowByConstPrimal>(gutils, UI, mode,
                                                          seen, oldUnreachable, &cs);
                    }
                  }
                }

                if (partial) {

                  if (EnzymePrintDiffUse)
                    llvm::errs()
                        << " Need (partial) direct " << to_string(VT) << " of "
                        << *inst << " in reverse from insertelem " << *user
                        << " via " << *cur << " in " << *u << "\n";
                  return seen[idx] = true;
                }
              }
            }
          }
        }

      if (VT != QueryType::Primal)
        continue;
    }

    assert(VT == QueryType::Primal);

    if (auto P0 = dyn_cast<PHINode>(user)) {
      if (checkLoopyReductionPHI(gutils, P0, inst)) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need: " << to_string(VT) << "(" << mode << ") of "
                       << *inst
                       << " in reverse as loopy reduction preheader of "
                       << *user << "\n";
        return seen[idx] = true;
      }
      if (P0->getNumIncomingValues() == 1) {
        for (auto u2 : P0->users()) {
          if (auto P1 = dyn_cast<PHINode>(u2)) {
            if (checkLoopyReductionPHI(gutils, P1, inst) ||
                checkLoopyReductionPHI(gutils, P1, P0)) {
              if (EnzymePrintDiffUse)
                llvm::errs()
                    << " Need: " << to_string(VT) << "(" << mode << ") of "
                    << *inst
                    << " in reverse via LCSSA loopy reduction preheader of "
                    << *P1 << "\n";
              return seen[idx] = true;
            }
          }
        }
      }
    }

    // With `CachedPHIs`, a loop phi which cannot be recomputed is never
    // recomputed from `inst`, the value of its previous iteration. Do not
    // start the query of such a phi from here: it may reach back to a query
    // still in progress, whose inductive `false` would then be recorded for
    // the phi.
    bool startsLoopPHIQuery =
        CachedPHIs && isa<PHINode>(user) && !seen.count(UsageKey(user, VT)) &&
        isBackedgeOfNonRecomputableLoopPHI(gutils, user, inst);

    // If a sub user needs, we need
    if (!OneLevel && !startsLoopPHIQuery &&
        is_value_needed_in_reverse<VT, OneLevel, CachedPHIs>(
            gutils, user, mode, seen, oldUnreachable, &cs)) {
      if (EnzymePrintDiffUse)
        llvm::errs() << " Need: " << to_string(VT) << "(" << mode << ") of "
                     << *inst << " in reverse as sub-need " << *user << "\n";
      return seen[idx] = true;
    }

    // One may need to this value in the computation of loop
    // bounds/comparisons/etc (which even though not active -- will be used for
    // the reverse pass)
    //   We could potentially optimize this to avoid caching if in combined mode
    //   and the instruction dominates all returns
    //   otherwise it will use the local cache (rather than save for a separate
    //   backwards cache)
    //   We also don't need this if looking at the shadow rather than primal
    {
      // Proving that none of the uses (or uses' uses) are used in control flow
      // allows us to safely not do this load

      // TODO save loop bounds for dynamic loop

      // TODO make this more aggressive and dont need to save loop latch
      if (isAnyBranch(use) || isa<SwitchInst>(use)) {
        size_t num = 0;
        for (auto suc : successors(cast<Instruction>(use)->getParent())) {
          if (!oldUnreachable.count(suc)) {
            num++;
          }
        }
        if (num <= 1)
          continue;
        // The reverse function replays the loop this latch exits only once
        // (replayLatchesOnce), so it needs no condition for the latch.
        if (gutils->isReplayedOnceLatch(cast<Instruction>(use), mode))
          continue;
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need: " << to_string(VT) << " of " << *inst
                       << " in reverse as control-flow " << *user << "\n";
        return seen[idx] = true;
      }

      if (auto CI = dyn_cast<CallInst>(use)) {
        if (auto F = CI->getCalledFunction()) {
          if (F->getName() == "__kmpc_for_static_init_4" ||
              F->getName() == "__kmpc_for_static_init_4u" ||
              F->getName() == "__kmpc_for_static_init_8" ||
              F->getName() == "__kmpc_for_static_init_8u") {
            if (EnzymePrintDiffUse)
              llvm::errs() << " Need: " << to_string(VT) << " of " << *inst
                           << " in reverse as omp init " << *user << "\n";
            return seen[idx] = true;
          }
        }
      }
    }

    // The following are types we know we don't need to compute adjoints

    // If a primal value is needed to compute a shadow pointer (e.g. int offset
    // in gep), it needs preserving.
    bool primalUsedInShadowPointer = true;
    if (isa<CastInst>(user) || isa<LoadInst>(user))
      primalUsedInShadowPointer = false;
    if (auto CI = dyn_cast<CallInst>(user)) {
      auto funcName = getFuncNameFromCall(CI);
      if (funcName == "julia.pointer_from_objref") {
        primalUsedInShadowPointer = false;
      }
      if (funcName == "julia.gc_loaded") {
        primalUsedInShadowPointer = false;
      }
      if (funcName.contains("__enzyme_todense")) {
        primalUsedInShadowPointer = false;
      }
      if (funcName.contains("__enzyme_ignore_derivatives")) {
        primalUsedInShadowPointer = false;
      }
    }
    if (auto GEP = dyn_cast<GetElementPtrInst>(user)) {
      bool idxUsed = false;
      for (auto &idx : GEP->indices()) {
        if (idx.get() == inst)
          idxUsed = true;
      }
      if (!idxUsed)
        primalUsedInShadowPointer = false;
    }
    if (auto II = dyn_cast<IntrinsicInst>(user)) {
      if (isIntelSubscriptIntrinsic(*II)) {
        const std::array<size_t, 4> idxArgsIndices{{0, 1, 2, 4}};
        bool idxUsed = false;
        for (auto i : idxArgsIndices) {
          if (II->getOperand(i) == inst)
            idxUsed = true;
        }
        if (!idxUsed)
          primalUsedInShadowPointer = false;
      }
    }
    // No need for insert/extractvalue since indices are unsigned
    //  not llvm runtime values
    if (isa<InsertValueInst>(user) || isa<ExtractValueInst>(user))
      primalUsedInShadowPointer = false;
    // The shadow of a phi or select is made of the shadows of the values it
    // chooses between, which for an active value does not involve its primal.
    if (isa<PHINode>(user) || (isa<SelectInst>(user) &&
                               cast<SelectInst>(user)->getCondition() != inst))
      if (!gutils->isConstantValue(const_cast<Value *>(inst)))
        primalUsedInShadowPointer = false;

    if (primalUsedInShadowPointer)
      if (!user->getType()->isVoidTy() &&
          TR.anyPointer(const_cast<Instruction *>(user))) {
        if (is_value_needed_in_reverse<QueryType::Shadow>(
                gutils, user, mode, seen, oldUnreachable, &cs)) {
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need: " << to_string(VT) << " of " << *inst
                         << " in reverse as used to compute shadow ptr "
                         << *user << "\n";
          return seen[idx] = true;
        }
      }

    bool direct = is_use_directly_needed_in_reverse(
        gutils, inst, mode, user, oldUnreachable, QueryType::Primal);
    if (!direct)
      continue;

    if (inst->getType()->isTokenTy()) {
      llvm::errs() << " need " << *inst << " via " << *user << "\n";
    }
    assert(!inst->getType()->isTokenTy());

    return seen[idx] = true;
  }

  // Anything we may try to rematerialize requires its store operands for
  // the reverse pass, including the address a store writes to. Check this
  // after direct and regular user uses above: a store's address is derived
  // from its allocation, so recursing to the allocation first can cycle back
  // to `inst` while `seen[idx]` is still false and record the allocation as
  // unneeded before a direct or regular user (such as a runtime activity check
  // on the store) marks `inst` needed.
  if (VT == QueryType::Primal && !OneLevel &&
      !gutils->rematerializableAllocations.empty()) {
    for (auto use : inst->users()) {
      if (use == inst)
        continue;
      const Instruction *user = dyn_cast<Instruction>(use);
      if (!user)
        continue;

      bool isStored = false;
      if (auto SI = dyn_cast<StoreInst>(user)) {
        isStored =
            inst == SI->getValueOperand() || inst == SI->getPointerOperand();
      } else if (auto MTI = dyn_cast<MemTransferInst>(user)) {
        isStored = inst == MTI->getSource() || inst == MTI->getLength() ||
                   inst == MTI->getDest();
      } else if (auto MS = dyn_cast<MemSetInst>(user)) {
        isStored = inst == MS->getLength() || inst == MS->getValue() ||
                   inst == MS->getDest();
      } else if (auto CB = dyn_cast<CallBase>(user)) {
        auto name = getFuncNameFromCall(CB);
        if (isJuliaWriteBarrier(name)) {
          auto sz = CB->arg_size();
          // First pointer is the destination
          for (size_t i = 1; i < sz; i++)
            isStored |= inst == CB->getArgOperand(i);
        }
      }
      if (!isStored)
        continue;

      for (const auto &pair : gutils->rematerializableAllocations) {
        if (!pair.second.stores.count(user))
          continue;

        // If already decided to cache the whole allocation, ignore
        if (gutils->needsCacheWholeAllocation(pair.first)) {
          continue;
        }

        // If the min cut already decided that this allocation is not needed
        // in the reverse pass, its stores are not replayed. This must be
        // read from the decision itself and not from `seen`: an allocation
        // whose query is still in progress is also unneeded in `seen`, but
        // only as the inductive assumption. Skipping the allocation then
        // would record the address of a store into it (which is derived
        // from the allocation, so reached from its users) as unneeded, and
        // that answer would outlive the assumption once a load is found to
        // need the allocation.
        if (auto AI = dyn_cast<Instruction>(pair.first))
          if (gutils->unnecessaryIntermediates.count(AI)) {
            continue;
          }

        // Directly consider all the load uses to avoid an illegal inductive
        // recurrence. Specifically if we're asking if the alloca is used,
        // we'll set it to unused, then check the gep, then here we'll
        // directly say unused by induction instead of checking the final
        // loads.
        for (LoadInst *L : pair.second.loads)
          if (is_value_needed_in_reverse<VT, OneLevel, CachedPHIs>(
                  gutils, L, mode, seen, oldUnreachable, &cs)) {
            if (EnzymePrintDiffUse)
              llvm::errs() << " Need: " << to_string(VT) << " of " << *inst
                           << " in reverse as rematload " << *L << '\n';
            return seen[idx] = true;
          }
        for (const auto &lpair : pair.second.loadLikeCalls)
          if (is_use_directly_needed_in_reverse(gutils, lpair.operand, mode,
                                                lpair.loadCall, oldUnreachable,
                                                QueryType::Primal) ||
              is_value_needed_in_reverse<VT, OneLevel, CachedPHIs>(
                  gutils, lpair.loadCall, mode, seen, oldUnreachable, &cs)) {
            if (EnzymePrintDiffUse)
              llvm::errs() << " Need: " << to_string(VT) << " of " << *inst
                           << " in reverse as rematloadcall " << *lpair.loadCall
                           << '\n';
            return seen[idx] = true;
          }

        if (is_value_needed_in_reverse<VT, OneLevel, CachedPHIs>(
                gutils, pair.first, mode, seen, oldUnreachable, &cs)) {
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need: " << to_string(VT) << " of " << *inst
                         << " in reverse as rematalloc " << *pair.first << '\n';
          return seen[idx] = true;
        }
      }
    }
  }
  return false;
}

template <QueryType VT, bool OneLevel, bool CachedPHIs, typename SeenT>
inline bool is_value_needed_in_reverse(
    const GradientUtils *gutils, const llvm::Value *inst, DerivativeMode mode,
    SeenT &seen,
    const llvm::SmallPtrSetImpl<llvm::BasicBlock *> &oldUnreachable,
    UseCycleState *cs) {
  auto idx = UsageKey(inst, VT);
  auto found = seen.find(idx);
  if (found != seen.end()) {
    // A provisional "not needed" (the key is still being evaluated, or was
    // memoized while one was) makes the reader provisional too.
    if (cs && !found->second &&
        (cs->inProgress.count(idx) || cs->tentativeSet.count(idx)))
      cs->consultedProvisional = true;
    return found->second;
  }
  // The root query owns the state; a frame must not hold one itself, since
  // this recursion goes as deep as a def-use chain and every byte of frame
  // is paid per level.
  std::unique_ptr<UseCycleState> owned;
  if (!cs) {
    owned = std::make_unique<UseCycleState>();
    cs = owned.get();
  }
  // Only a shadow query's inductive claim is provisional (see UseCycleState).
  constexpr bool Provisional = VT != QueryType::Primal;

  // Inductively claim we aren't needed (and try to find contradiction)
  seen[idx] = false;
  if (Provisional)
    cs->inProgress.insert(idx);
  bool outerConsulted = cs->consultedProvisional;
  cs->consultedProvisional = false;
  size_t mark = cs->tentative.size();

  bool needed = is_value_needed_in_reverse_impl<VT, OneLevel, CachedPHIs>(
      gutils, inst, mode, seen, oldUnreachable, *cs);

  if (Provisional)
    cs->inProgress.erase(idx);
  bool consulted = cs->consultedProvisional;
  if (needed) {
    seen[idx] = true;
    if (Provisional) {
      // Every "not needed" memoized since this query began may rest on the
      // claim that this key is not needed. Forget them; a later query
      // recomputes them against the final answer.
      for (size_t i = mark, e = cs->tentative.size(); i < e; ++i) {
        auto k = cs->tentative[i];
        auto f = seen.find(k);
        if (f != seen.end() && !f->second)
          seen.erase(f);
        cs->tentativeSet.erase(k);
      }
      cs->tentative.resize(mark);
    }
  } else if (consulted) {
    // Final only once every key it read provisionally is final; until then a
    // reader of this entry is provisional as well.
    cs->tentative.push_back(idx);
    cs->tentativeSet.insert(idx);
  }
  cs->consultedProvisional = outerConsulted || consulted;
  return needed;
}

template <QueryType VT>
static inline bool is_value_needed_in_reverse(
    const GradientUtils *gutils, const llvm::Value *inst, DerivativeMode mode,
    const llvm::SmallPtrSetImpl<llvm::BasicBlock *> &oldUnreachable) {
  static_assert(VT == QueryType::Primal || VT == QueryType::Shadow);
  std::map<UsageKey, bool> seen;
  return is_value_needed_in_reverse<VT>(gutils, inst, mode, seen,
                                        oldUnreachable);
}

/// The positions of the values of the function minCut works on: arguments by
/// number, then instructions in program order. While minCut runs, nodes are
/// ordered by these positions rather than by their addresses, because the
/// order of the graph decides which of several minimum cuts it takes, and so
/// which values are cached.
inline thread_local const llvm::DenseMap<const llvm::Value *, unsigned>
    *MinCutPositions = nullptr;

struct Node {
  llvm::Value *V;
  bool outgoing;
  Node(llvm::Value *V, bool outgoing) : V(V), outgoing(outgoing){};
  bool operator<(const Node N) const {
    if (V != N.V && MinCutPositions) {
      auto a = MinCutPositions->find(V), b = MinCutPositions->find(N.V);
      if (a != MinCutPositions->end() && b != MinCutPositions->end())
        return a->second < b->second;
      if (a != MinCutPositions->end() || b != MinCutPositions->end())
        return a != MinCutPositions->end();
    }
    if (V < N.V)
      return true;
    return !(N.V < V) && outgoing < N.outgoing;
  }
  void dump() {
    if (V)
      llvm::errs() << "[" << *V << ", " << (int)outgoing << "]\n";
    else
      llvm::errs() << "[" << V << ", " << (int)outgoing << "]\n";
  }
};

using Graph = std::map<Node, std::set<Node>>;

void dump(std::map<Node, std::set<Node>> &G);

// Return 1 if next is better
// 0 if equal
// -1 if prev is better, or unknown
int cmpLoopNest(llvm::Loop *prev, llvm::Loop *next);

void minCut(const llvm::DataLayout &DL, llvm::LoopInfo &OrigLI,
            const llvm::SetVector<llvm::Value *> &Recomputes,
            const llvm::SetVector<llvm::Value *> &Intermediates,
            llvm::SetVector<llvm::Value *> &Required,
            llvm::SetVector<llvm::Value *> &MinReq, const GradientUtils *gutils,
            llvm::TargetLibraryInfo &TLI);

LLVM_ATTRIBUTE_ALWAYS_INLINE static void
forEachDirectInsertUser(llvm::function_ref<void(llvm::Instruction *)> f,
                        const GradientUtils *gutils, llvm::Instruction *IVI,
                        llvm::Value *val, bool useCheck) {
  using namespace llvm;
  if (!gutils->isConstantValue(IVI))
    return;
  bool inserted = false;
  if (auto II = dyn_cast<InsertValueInst>(IVI))
    inserted = II->getInsertedValueOperand() == val ||
               II->getAggregateOperand() == val;
  if (auto II = dyn_cast<ExtractValueInst>(IVI))
    inserted = II->getAggregateOperand() == val;
  if (auto II = dyn_cast<InsertElementInst>(IVI))
    inserted = II->getOperand(1) == val || II->getOperand(0) == val;
  if (auto II = dyn_cast<ExtractElementInst>(IVI))
    inserted = II->getOperand(0) == val;
  if (inserted) {
    SmallVector<Instruction *, 1> todo;
    todo.push_back(IVI);
    while (todo.size()) {
      auto cur = todo.pop_back_val();
      for (auto u : cur->users()) {
        if (isa<InsertValueInst>(u) || isa<InsertElementInst>(u) ||
            isa<ExtractValueInst>(u) || isa<ExtractElementInst>(u)) {
          auto I2 = cast<Instruction>(u);
          bool subCheck = useCheck;
          if (!subCheck) {
            subCheck = is_value_needed_in_reverse<QueryType::Shadow>(
                gutils, I2, gutils->mode, gutils->notForAnalysis);
          }
          if (subCheck)
            f(I2);
          todo.push_back(I2);
          continue;
        }
      }
    }
  }
}

LLVM_ATTRIBUTE_ALWAYS_INLINE static void
forEachDifferentialUser(llvm::function_ref<void(llvm::Value *)> f,
                        const GradientUtils *gutils, llvm::Value *V,
                        bool useCheck = false) {
  for (auto V2 : V->users()) {
    if (auto Inst = llvm::dyn_cast<llvm::Instruction>(V2)) {
      for (const auto &pair : gutils->rematerializableAllocations) {
        if (pair.second.stores.count(Inst)) {
          f(llvm::cast<llvm::Instruction>(pair.first));
        }
      }
      f(Inst);
      forEachDirectInsertUser(f, gutils, Inst, V, useCheck);
    }
  }
}

//! Return whether or not this is a constant and should use reverse pass
bool callShouldNotUseDerivative(const GradientUtils *gutils,
                                llvm::CallBase &orig, QueryType qtype,
                                const llvm::Value *val);

//! Whether the reverse pass may read the memory of `alloc` through a cached
//! pointer. Once a pointer is cached, no use of `alloc` itself is left in the
//! reverse pass, and is_value_needed_in_reverse says that it is not needed. But
//! the cached pointer still leads to its memory, which must not be freed yet.
bool isReadThroughCachedPointer(
    const GradientUtils *gutils, const llvm::CallInst *alloc,
    DerivativeMode mode,
    const llvm::SmallPtrSetImpl<llvm::BasicBlock *> &oldUnreachable);

//! Whether `call` is an inactive instruction whose reverse, if it is called at
//! all, may use the shadows of the arguments. It does not if the callee only
//! loads pointers and stores nothing.
bool inactiveCallMayUseShadowsInReverse(const GradientUtils *gutils,
                                        llvm::CallBase &call);

}; // namespace DifferentialUseAnalysis

//! Whether `T` holds floating-point values and nothing else.
bool isOnlyFloatingPoint(llvm::Type *T);

//! Whether `T` holds floating-point values, perhaps among others.
bool holdsFloatingPoint(llvm::Type *T);

//! Adds the indices of each floating-point value in `T` to `parts`. `path`
//! holds the indices of `T` itself.
void floatingPointParts(llvm::Type *T, std::vector<unsigned> &path,
                        llvm::SmallVectorImpl<std::vector<unsigned>> &parts);

//! The same for each integer in `T`, which may hold the bits of a number.
void integerParts(llvm::Type *T, std::vector<unsigned> &path,
                  llvm::SmallVectorImpl<std::vector<unsigned>> &parts);

//! The bits of the part at `path` of a value of type `T` that belong to a
//! floating-point number (`numbers`) or to an integer according to `TT`.
llvm::APInt bitsOfKnownType(const TypeTree &TT, llvm::Type *T,
                            llvm::ArrayRef<unsigned> path, bool numbers,
                            const llvm::DataLayout &DL);

//! The bits of the result of `I` that may come from `bits` of its operand
//! number `operand`. None if `I` uses the value of an integer, for example as
//! an index or in a conversion to a number, instead of its bits.
llvm::APInt bitsMovedBy(const llvm::Instruction &I, unsigned operand,
                        const llvm::APInt &bits, const llvm::DataLayout &DL);

//! Whether `I` only goes into what the function returns with activity
//! `retType`, and the callers pass no adjoint of that, because it holds an
//! address, too. Nothing adds to the adjoint of `I` then, whatever its type is.
//! Type analysis may not know the type if the function is called through a
//! pointer: only its callers use the result.
bool isReturnedWithoutAdjoint(const llvm::Instruction &I, DIFFE_TYPE retType);

//! Gives each floating-point value in `T`, which lies at `offset`, its LLVM
//! type where `TT` does not know its type.
void setUnknownFloats(TypeTree &TT, llvm::Type *T, const llvm::DataLayout &DL,
                      size_t offset = 0);

//! The same for the addresses in `T`: a value of pointer type holds no number.
void setUnknownPointers(TypeTree &TT, llvm::Type *T, const llvm::DataLayout &DL,
                        size_t offset = 0);

#endif
