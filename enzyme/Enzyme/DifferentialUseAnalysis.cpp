//===- DifferentialUseAnalysis.cpp - Determine values needed in reverse
// pass-===//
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

#include <algorithm>
#include <deque>
#include <limits>
#include <map>
#include <set>
#include <vector>

#include "DifferentialUseAnalysis.h"
#include "FunctionUtils.h"
#include "Utils.h"

#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsX86.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"

#include "CApi.h"
#include "DiffeGradientUtils.h"
#include "GradientUtils.h"
#include "LibraryFuncs.h"

using namespace llvm;

extern "C" {
extern cl::opt<bool> EnzymeInline;
extern cl::opt<bool> EnzymeLowerGlobals;
}

StringMap<std::function<bool(const CallInst *, const GradientUtils *,
                             const Value *, bool, DerivativeMode, bool &)>>
    customDiffUseHandlers;

static bool allocationNeededInReverse(const GradientUtils *gutils,
                                      CallBase &call, QueryType qtype,
                                      const Value *val);

static bool hasRuleInstead(const CallBase &call, const TargetLibraryInfo &TLI);
/// With runtime activity, the reverse pass compares the pointer of a floating
/// point store or load with its shadow, unless the pointer is into an
/// allocation of this function, which always differs from its shadow (see
/// visitCommonStore and addToInvertedPtrDiffe).
static bool differsFromShadowInReverse(const GradientUtils *gutils,
                                       const Value *ptr, DerivativeMode mode) {
  if (mode != DerivativeMode::ReverseModePrimal &&
      mode != DerivativeMode::ReverseModeGradient &&
      mode != DerivativeMode::ReverseModeCombined)
    return false;
  auto base = getBaseObject(ptr);
  return isa<AllocaInst>(base) || isAllocationCall(base, gutils->TLI);
}

bool DifferentialUseAnalysis::is_use_directly_needed_in_reverse(
    const GradientUtils *gutils, const Value *val, DerivativeMode mode,
    const Instruction *user,
    const SmallPtrSetImpl<BasicBlock *> &oldUnreachable, QueryType qtype,
    bool *recursiveUse) {
  TypeResults const &TR = gutils->TR;
#ifndef NDEBUG
  if (auto ainst = dyn_cast<Instruction>(val)) {
    assert(ainst->getParent()->getParent() == gutils->oldFunc);
  }
#endif

  bool shadow =
      qtype == QueryType::Shadow || qtype == QueryType::ShadowByConstPrimal;

  /// Recursive use is only usable in shadow mode.
  if (!shadow)
    assert(recursiveUse == nullptr);
  else
    assert(recursiveUse != nullptr);

  if (!shadow && isPointerArithmeticInst(user, /*includephi*/ true,
                                         /*includebin*/ false)) {
    return false;
  }

  // Floating point numbers cannot be used as a shadow pointer/etc
  if (qtype == QueryType::ShadowByConstPrimal)
    if (TR.queryOrTrueType(const_cast<Value *>(val))[{-1}].isFloat())
      return false;

  if (!user) {
    if (EnzymePrintDiffUse)
      llvm::errs() << " Need: of " << *val << " in reverse as nullptr user\n";
    return true;
  }

  assert(user->getParent()->getParent() == gutils->oldFunc);

  if (oldUnreachable.count(user->getParent()))
    return false;

  if (auto SI = dyn_cast<StoreInst>(user)) {
    if (!shadow) {

      // We don't need any of the input operands to compute the adjoint of a
      // store instance The one exception to this is stores to the loop bounds.
      if (SI->getValueOperand() == val &&
          !isa<ConstantPointerNull, UndefValue, PoisonValue>(
              SI->getPointerOperand())) {
        for (auto U : SI->getPointerOperand()->users()) {
          if (auto CI = dyn_cast<CallInst>(U)) {
            if (auto F = CI->getCalledFunction()) {
              if (F->getName() == "__kmpc_for_static_init_4" ||
                  F->getName() == "__kmpc_for_static_init_4u" ||
                  F->getName() == "__kmpc_for_static_init_8" ||
                  F->getName() == "__kmpc_for_static_init_8u") {
                if (CI->getArgOperand(4) == val ||
                    CI->getArgOperand(5) == val || CI->getArgOperand(6)) {
                  if (EnzymePrintDiffUse)
                    llvm::errs() << " Need direct primal of " << *val
                                 << " in reverse from omp " << *user << "\n";
                  return true;
                }
              }
            }
          }
        }
      }

      // A custom rule that finds the address where it is stored may access the
      // memory there in the reverse pass.
      if (SI->getValueOperand() == val && !val->getType()->isFPOrFPVectorTy() &&
          TR.anyPointer(const_cast<Value *>(val)) &&
          gutils->Logic.PPC.RuleArgs.findsPrimal(SI->getOperandUse(0))) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need direct primal of " << *val
                       << " in reverse as a rule may load it from " << *user
                       << "\n";
        return true;
      }

      // And runtime activity updates
      if (gutils->runtimeActivity && SI->getPointerOperand() == val &&
          !differsFromShadowInReverse(gutils, val, mode)) {
        auto &DL = gutils->newFunc->getParent()->getDataLayout();
        auto ET = SI->getValueOperand()->getType();
        auto storeSize = (DL.getTypeSizeInBits(ET) + 7) / 8;
        auto vd = TR.query(const_cast<Value *>(SI->getPointerOperand()))
                      .Lookup(storeSize, DL);
        if (!vd.isKnown()) {
          // It verbatim needs to replicate the same behavior as
          // adjointgenerator. From reverse mode type analysis
          // (https://github.com/EnzymeAD/Enzyme/blob/194875cbccd73d63cacfefbfa85c1f583c2fa1fe/enzyme/Enzyme/AdjointGenerator.h#L556)
          if (looseTypeAnalysis || true) {
            vd = defaultTypeTreeForLLVM(ET, const_cast<StoreInst *>(SI));
          }
        }
        bool hasFloat = false;
        for (ssize_t i = -1; i < (ssize_t)storeSize; ++i) {
          if (vd[{(int)i}].isFloat()) {
            hasFloat = true;
            break;
          }
        }
        if (hasFloat && !gutils->isConstantValue(const_cast<llvm::Value *>(
                            SI->getPointerOperand()))) {
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need direct primal of " << *val
                         << " in reverse from runtime active store " << *user
                         << "\n";
          return true;
        }
      }
    } else {
      bool backwardsShadow = false;
      bool forwardsShadow = true;
      for (const auto &pair : gutils->backwardsOnlyShadows) {
        if (pair.second.stores.count(SI) &&
            !gutils->isConstantValue(pair.first)) {
          backwardsShadow = true;
          forwardsShadow = pair.second.primalInitialize;
        }
      }

      // Preserve any non-floating point values that are stored in an active
      // backwards creation shadow.

      if (SI->getValueOperand() == val) {
        // storing an active pointer into a location
        // doesn't require the shadow pointer for the
        // reverse pass
        // Unless the store is into a backwards store, which would
        // would then be performed in the reverse if the stored value was
        // a possible pointer.

        if (!((mode == DerivativeMode::ReverseModePrimal && forwardsShadow) ||
              (mode == DerivativeMode::ReverseModeGradient &&
               backwardsShadow) ||
              (mode == DerivativeMode::ForwardModeSplit && backwardsShadow) ||
              (mode == DerivativeMode::ReverseModeCombined &&
               (forwardsShadow || backwardsShadow)) ||
              mode == DerivativeMode::ForwardMode ||
              mode == DerivativeMode::ForwardModeError))
          return false;
      } else {
        // Likewise, if not rematerializing in reverse pass, you
        // don't need to keep the pointer operand for known pointers

        if (!TR.anyFloat(const_cast<StoreInst *>(SI))) {

          if (!((mode == DerivativeMode::ReverseModePrimal && forwardsShadow) ||
                (mode == DerivativeMode::ReverseModeGradient &&
                 backwardsShadow) ||
                (mode == DerivativeMode::ForwardModeSplit && backwardsShadow) ||
                (mode == DerivativeMode::ReverseModeCombined &&
                 (forwardsShadow || backwardsShadow)) ||
                mode == DerivativeMode::ForwardMode ||
                mode == DerivativeMode::ForwardModeError))
            return false;
        }
      }

      if (!gutils->isConstantValue(
              const_cast<Value *>(SI->getPointerOperand()))) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need: shadow of " << *val
                       << " in reverse as shadow store  " << *SI << "\n";
        return true;
      } else
        return false;
    }
    return false;
  }

  if (!shadow)
    if (auto LI = dyn_cast<LoadInst>(user)) {
      if (gutils->runtimeActivity &&
          !differsFromShadowInReverse(gutils, LI->getPointerOperand(), mode)) {
        auto vd = TR.queryOrTrueType(const_cast<llvm::Instruction *>(user));
        if (!vd.isKnown()) {
          auto ET = LI->getType();
          // It verbatim needs to replicate the same behavior as
          // adjointgenerator. From reverse mode type analysis
          // (https://github.com/EnzymeAD/Enzyme/blob/194875cbccd73d63cacfefbfa85c1f583c2fa1fe/enzyme/Enzyme/AdjointGenerator.h#L556)
          if (looseTypeAnalysis || true) {
            vd = defaultTypeTreeForLLVM(ET, const_cast<LoadInst *>(LI));
          }
        }
        auto &DL = gutils->newFunc->getParent()->getDataLayout();
        auto LoadSize = (DL.getTypeSizeInBits(LI->getType()) + 1) / 8;
        bool hasFloat = false;
        for (ssize_t i = -1; i < (ssize_t)LoadSize; ++i) {
          if (vd[{(int)i}].isFloat()) {
            hasFloat = true;
            break;
          }
        }
        if (hasFloat && !gutils->isConstantInstruction(
                            const_cast<llvm::Instruction *>(user))) {
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need direct primal of " << *val
                         << " in reverse from runtime active load " << *user
                         << "\n";
          return true;
        }
      }
      return false;
    }

  if (auto MTI = dyn_cast<MemTransferInst>(user)) {
    // If memtransfer, only the primal of the size is needed reverse pass
    if (!shadow) {
      // Unless we're storing into a backwards only shadow store
      if (MTI->getArgOperand(1) == val || MTI->getArgOperand(2) == val) {
        for (const auto &pair : gutils->backwardsOnlyShadows)
          if (pair.second.stores.count(MTI)) {
            if (EnzymePrintDiffUse)
              llvm::errs() << " Need direct primal of " << *val
                           << " in reverse from remat memtransfer " << *user
                           << "\n";
            return true;
          }
      }
      // we also need the primal of all values if runtime activity is true
      if (!gutils->runtimeActivity && MTI->getArgOperand(2) != val)
        return false;
      bool res = !gutils->isConstantValue(MTI->getArgOperand(0));
      if (res) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need direct primal of " << *val
                       << " in reverse from memtransfer " << *user << "\n";
      }
      return res;
    } else {

      if (MTI->getArgOperand(0) != val && MTI->getArgOperand(1) != val)
        return false;

      if (!gutils->isConstantValue(
              const_cast<Value *>(MTI->getArgOperand(0)))) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need: shadow of " << *val
                       << " in reverse as shadow MTI  " << *MTI << "\n";
        return true;
      } else
        return false;
    }
  }

  if (auto MS = dyn_cast<MemSetInst>(user)) {
    if (!shadow) {
      // Preserve the primal of length of memsets of backward creation shadows,
      // or if float-like and non constant value.
      if (MS->getArgOperand(1) == val || MS->getArgOperand(2) == val) {
        for (const auto &pair : gutils->backwardsOnlyShadows)
          if (pair.second.stores.count(MS)) {
            if (EnzymePrintDiffUse)
              llvm::errs() << " Need direct primal of " << *val
                           << " in reverse from remat memset " << *user << "\n";
            return true;
          }
        bool res = !gutils->isConstantValue(MS->getArgOperand(0));
        if (res) {
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need direct primal of " << *val
                         << " in reverse from memset " << *user << "\n";
        }
        return res;
      }
      // With runtime activity the reverse pass compares the memory with its
      // shadow.
      if (gutils->runtimeActivity && MS->getArgOperand(0) == val &&
          !gutils->isConstantValue(MS->getArgOperand(0))) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need direct primal of " << *val
                       << " in reverse from runtime active memset " << *user
                       << "\n";
        return true;
      }
    } else {

      if (MS->getArgOperand(0) != val)
        return false;

      if (!gutils->isConstantValue(const_cast<Value *>(MS->getArgOperand(0)))) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need: shadow of " << *val
                       << " in reverse as shadow MS  " << *MS << "\n";
        return true;
      } else
        return false;
    }
  }

  if (!shadow)
    if (isa<CmpInst>(user) || isAnyBranch(user) || isa<ReturnInst>(user) ||
        isa<FPExtInst>(user) || isa<FPTruncInst>(user)
        // isa<ExtractElement>(use) ||
        // isa<InsertElementInst>(use) || isa<ShuffleVectorInst>(use) ||
        // isa<ExtractValueInst>(use) || isa<AllocaInst>(use)
        // || isa<StoreInst>(use)
    ) {
      return false;
    }

  if (!shadow)
    if (auto IEI = dyn_cast<InsertElementInst>(user)) {
      // Only need the index in the reverse, so if the value is not
      // the index, short circuit and say we don't need
      if (IEI->getOperand(2) != val) {
        return false;
      }
      // The index is only needed in the reverse if the value being inserted
      // is a possible active floating point value
      if (gutils->isConstantValue(const_cast<InsertElementInst *>(IEI)) ||
          TR.query(const_cast<InsertElementInst *>(IEI))[{-1}] ==
              BaseType::Pointer)
        return false;
      // Otherwise, we need the value.
      if (EnzymePrintDiffUse)
        llvm::errs() << " Need direct primal of " << *val
                     << " in reverse from non-pointer insertelem " << *user
                     << " "
                     << TR.query(const_cast<InsertElementInst *>(IEI)).str()
                     << "\n";
      return true;
    }

  if (!shadow)
    if (auto EEI = dyn_cast<ExtractElementInst>(user)) {
      // Only need the index in the reverse, so if the value is not
      // the index, short circuit and say we don't need
      if (EEI->getIndexOperand() != val) {
        return false;
      }
      // The index is only needed in the reverse if the value being inserted
      // is a possible active floating point value
      if (gutils->isConstantValue(const_cast<ExtractElementInst *>(EEI)) ||
          TR.query(const_cast<ExtractElementInst *>(EEI))[{-1}] ==
              BaseType::Pointer)
        return false;
      // Otherwise, we need the value.
      if (EnzymePrintDiffUse)
        llvm::errs() << " Need direct primal of " << *val
                     << " in reverse from non-pointer extractelem " << *user
                     << " "
                     << TR.query(const_cast<ExtractElementInst *>(EEI)).str()
                     << "\n";
      return true;
    }

  if (!shadow)
    if (auto IVI = dyn_cast<InsertValueInst>(user)) {
      // Only need the index in the reverse, so if the value is not
      // the index, short circuit and say we don't need
      bool valueIsIndex = false;
      for (unsigned i = 2; i < IVI->getNumOperands(); ++i) {
        if (IVI->getOperand(i) == val) {
          valueIsIndex = true;
        }
      }

      if (!valueIsIndex)
        return false;

      // The index is only needed in the reverse if the value being inserted
      // is a possible active floating point value
      if (gutils->isConstantValue(const_cast<InsertValueInst *>(IVI)) ||
          TR.query(const_cast<InsertValueInst *>(IVI))[{-1}] ==
              BaseType::Pointer)
        return false;
      // Otherwise, we need the value.
      if (EnzymePrintDiffUse)
        llvm::errs() << " Need direct primal of " << *val
                     << " in reverse from non-pointer insertval " << *user
                     << " "
                     << TR.query(const_cast<InsertValueInst *>(IVI)).str()
                     << "\n";
      return true;
    }

  if (!shadow)
    if (auto EVI = dyn_cast<ExtractValueInst>(user)) {
      // Only need the index in the reverse, so if the value is not
      // the index, short circuit and say we don't need
      bool valueIsIndex = false;
      for (unsigned i = 2; i < EVI->getNumOperands(); ++i) {
        if (EVI->getOperand(i) == val) {
          valueIsIndex = true;
        }
      }

      if (!valueIsIndex)
        return false;

      // The index is only needed in the reverse if the value being inserted
      // is a possible active floating point value
      if (gutils->isConstantValue(const_cast<ExtractValueInst *>(EVI)) ||
          TR.query(const_cast<ExtractValueInst *>(EVI))[{-1}] ==
              BaseType::Pointer)
        return false;
      // Otherwise, we need the value.
      if (EnzymePrintDiffUse)
        llvm::errs() << " Need direct primal of " << *val
                     << " in reverse from non-pointer extractval " << *user
                     << " "
                     << TR.query(const_cast<ExtractValueInst *>(EVI)).str()
                     << "\n";
      return true;
    }

  Intrinsic::ID ID = Intrinsic::not_intrinsic;
  if (auto II = dyn_cast<IntrinsicInst>(user)) {
    ID = II->getIntrinsicID();
  } else if (auto CI = dyn_cast<CallInst>(user)) {
    StringRef funcName = getFuncNameFromCall(const_cast<CallInst *>(CI));
    isMemFreeLibMFunction(funcName, &ID);
  }

  if (ID != Intrinsic::not_intrinsic) {
    if (ID == Intrinsic::lifetime_start || ID == Intrinsic::lifetime_end ||
        ID == Intrinsic::stacksave || ID == Intrinsic::stackrestore
#if LLVM_VERSION_MAJOR >= 20
        || ID == Intrinsic::fake_use
#endif
    ) {
      return false;
    }
#if LLVM_VERSION_MAJOR > 20
    // Adjoint barriers replay the original barrier ID and thread count in the
    // reverse pass even though the barrier instruction itself is inactive.
    if (!shadow) {
      const auto *CB = cast<CallBase>(user);
      bool needed = false;
      switch (ID) {
      case Intrinsic::nvvm_barrier_cta_sync_aligned_all:
#if LLVM_VERSION_MAJOR >= 22 && !defined(ENZYME_LLVM22_PRERELEASE)
      case Intrinsic::nvvm_barrier_cta_red_and_aligned_all:
      case Intrinsic::nvvm_barrier_cta_red_or_aligned_all:
      case Intrinsic::nvvm_barrier_cta_red_popc_aligned_all:
#endif
        needed = (val == CB->getArgOperand(0));
        break;
      case Intrinsic::nvvm_barrier_cta_sync_aligned_count:
#if LLVM_VERSION_MAJOR >= 22 && !defined(ENZYME_LLVM22_PRERELEASE)
      case Intrinsic::nvvm_barrier_cta_red_and_aligned_count:
      case Intrinsic::nvvm_barrier_cta_red_or_aligned_count:
      case Intrinsic::nvvm_barrier_cta_red_popc_aligned_count:
#endif
        needed = (val == CB->getArgOperand(0) || val == CB->getArgOperand(1));
        break;
      default:
        break;
      }
      if (needed) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need direct primal of " << *val
                       << " in reverse from barrier " << *user << '\n';
        return true;
      }
    }
#endif
  }

  if (!shadow)
    if (auto si = dyn_cast<SelectInst>(user)) {
      // Only would potentially need the condition
      if (si->getCondition() != val) {
        return false;
      }

      // only need the condition if select is active
      bool needed = !gutils->isConstantValue(const_cast<SelectInst *>(si));
      if (needed) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need direct primal of " << *val
                       << " in reverse from select " << *user << "\n";
      }
      return needed;
    }

  // The generated rules describe how a derivative flows through
  // floating-point values, and in reverse mode their freeze rule needs no
  // shadow of the operand. A freeze that may hold a pointer (a pointer, or an
  // aggregate holding one, such as a returned {data, length} pair) instead
  // carries its operand's shadow: invertPointerM builds the freeze's shadow by
  // freezing the operand's. That operand shadow is then needed whenever the
  // freeze's own shadow is, which the shadow handling below decides as a
  // recursive use.
  bool shadowThroughFreeze = shadow && isa<FreezeInst>(user) &&
                             TR.anyPointer(const_cast<Instruction *>(user)) &&
                             mode != DerivativeMode::ForwardMode &&
                             mode != DerivativeMode::ForwardModeSplit &&
                             mode != DerivativeMode::ForwardModeError;
  if (!shadowThroughFreeze) {
#include "BlasDiffUse.inc"
  }

  if (auto CI = dyn_cast<CallInst>(user)) {

    {
      SmallVector<OperandBundleDef, 2> OrigDefs;
      CI->getOperandBundlesAsDefs(OrigDefs);
      SmallVector<OperandBundleDef, 2> Defs;
      for (auto bund : OrigDefs) {
        for (auto inp : bund.inputs()) {
          if (inp == val)
            return true;
        }
      }
    }

    auto funcName = getFuncNameFromCall(CI);

    {
      auto found = customDiffUseHandlers.find(funcName);
      if (found != customDiffUseHandlers.end()) {
        bool useDefault = false;
        bool result = found->second(CI, gutils, val, shadow, mode, useDefault);
        if (!useDefault) {
          if (result) {
            if (EnzymePrintDiffUse)
              llvm::errs() << " Need: " << to_string(qtype) << " of " << *val
                           << " from custom diff use handler of " << *CI
                           << "\n";
          }
          return result;
        }
      }
    }

    // Don't need shadow inputs for alloc function
    if (shadow && isAllocationFunction(funcName, gutils->TLI))
      return false;

    // Even though inactive, keep the shadow pointer around in forward mode
    // to perform the same memory free behavior on the shadow.
    if (shadow &&
        (mode == DerivativeMode::ForwardMode ||
         mode == DerivativeMode::ForwardModeError) &&
        isDeallocationFunction(funcName, gutils->TLI)) {
      if (EnzymePrintDiffUse)
        llvm::errs() << " Need: shadow of " << *val
                     << " in reverse as shadow free " << *CI << "\n";
      return true;
    }

    // Only need primal (and shadow) request for reverse, or shadow buffer
    if (funcName == "MPI_Isend" || funcName == "MPI_Irecv" ||
        funcName == "PMPI_Isend" || funcName == "PMPI_Irecv") {
      if (gutils->isConstantInstruction(const_cast<Instruction *>(user)))
        return false;

      if (val == CI->getArgOperand(6)) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need: " << to_string(qtype) << " request " << *val
                       << " in reverse for MPI " << *CI << "\n";
        return true;
      }
      if (shadow && val == CI->getArgOperand(0)) {
        if ((funcName == "MPI_Irecv" || funcName == "PMPI_Irecv") &&
            mode != DerivativeMode::ReverseModeGradient) {
          // Need shadow buffer for forward pass of ireceive
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need: shadow(" << to_string(qtype) << ") of "
                         << *val << " in reverse as shadow MPI " << *CI << "\n";
          return true;
        }
        if (funcName == "MPI_Isend" || funcName == "PMPI_Isend") {
          // Need shadow buffer for forward or reverse pass of isend
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need: shadow(" << to_string(qtype) << ") of "
                         << *val << " in reverse as shadow MPI " << *CI << "\n";
          return true;
        }
      }

      return false;
    }

    if (!shadow) {

      // Need the primal request in reverse.
      if (funcName == "cuStreamSynchronize")
        if (val == CI->getArgOperand(0)) {
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need: primal(" << to_string(qtype) << ") of "
                         << *val << " in reverse for cuda sync " << *CI << "\n";
          return true;
        }

      // Only need the primal request.
      if (funcName == "MPI_Wait" || funcName == "PMPI_Wait")
        if (val != CI->getArgOperand(0))
          return false;

      // Only need element count for reverse of waitall
      if (funcName == "MPI_Waitall" || funcName == "PMPI_Waitall")
        if (val != CI->getArgOperand(0) || val != CI->getOperand(1))
          return false;

    } else {
      // Don't need shadow of anything (all via cache for reverse),
      // but need shadow of request for primal.
      if (funcName == "MPI_Wait" || funcName == "PMPI_Wait") {
        if (gutils->isConstantInstruction(const_cast<Instruction *>(user)))
          return false;
        // Need shadow request in forward pass only
        if (mode != DerivativeMode::ReverseModeGradient)
          if (val == CI->getArgOperand(0)) {
            if (EnzymePrintDiffUse)
              llvm::errs() << " Need: shadow of " << *val
                           << " in reverse as shadow MPI " << *CI << "\n";
            return true;
          }
        return false;
      }
    }

    // Since adjoint of barrier is another barrier in reverse
    // we still need even if instruction is inactive
    if (!shadow)
      if (funcName == "__kmpc_barrier" || funcName == "MPI_Barrier") {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need direct primal of " << *val
                       << " in reverse from barrier " << *user << "\n";
        return true;
      }

    // Since adjoint of GC preserve is another preserve in reverse
    // we still need even if instruction is inactive
    if (!shadow)
      if (funcName == "llvm.julia.gc_preserve_begin") {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need direct primal of " << *val
                       << " in reverse from gc " << *CI << "\n";
        return true;
      }

    if (isJuliaWriteBarrier(funcName)) {
      // Use in a write barrier requires the shadow in the forward, even
      // though the instruction is active.
      if (shadow && (mode != DerivativeMode::ReverseModeGradient &&
                     mode != DerivativeMode::ForwardModeSplit)) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need: shadow of " << *val
                       << " in forward as shadow write_barrier " << *CI << "\n";
        return true;
      }
      if (shadow) {
        auto sz = CI->arg_size();
        bool isStored = false;
        // First pointer is the destination
        for (size_t i = 1; i < sz; i++)
          isStored |= val == CI->getArgOperand(i);
        bool rematerialized = false;
        if (isStored)
          for (const auto &pair : gutils->backwardsOnlyShadows)
            if (pair.second.stores.count(CI) &&
                !gutils->isConstantValue(pair.first)) {
              rematerialized = true;
              break;
            }

        if (rematerialized) {
          if (EnzymePrintDiffUse)
            llvm::errs()
                << " Need: shadow of " << *val
                << " in rematerialized reverse as shadow write_barrier " << *CI
                << "\n";
          return true;
        }
      }
    }

    bool writeOnlyNoCapture = true;

    if (shouldDisableNoWrite(CI)) {
      writeOnlyNoCapture = false;
    }
    // Outside of forward mode, we don't need to keep a primal around in reverse
    // just for the deallocation
    bool isDealloc = !(mode == DerivativeMode::ForwardMode ||
                       mode == DerivativeMode::ForwardModeError) &&
                     isDeallocationFunction(funcName, gutils->TLI);
    if (!isDealloc) {
      for (size_t i = 0; i < CI->arg_size(); i++) {
        if (val == CI->getArgOperand(i)) {
          if (!isNoCapture(CI, i)) {
            writeOnlyNoCapture = false;
            break;
          }
          if (!isWriteOnly(CI, i) ||
              gutils->Logic.PPC.RuleArgs.usesPrimal(*CI, i)) {
            writeOnlyNoCapture = false;
            break;
          }
          if (!shadow && mayWriteToUntracedAddress(CI, i)) {
            writeOnlyNoCapture = false;
            break;
          }
        }
      }
    }

    // Don't need the primal argument if it is write only and not captured.
    // With runtime activity the reverse of the callee compares a pointer
    // argument with its shadow, so there the primal of an argument that may be
    // active is needed. A deallocation compares nothing.
    if (!shadow)
      if (writeOnlyNoCapture &&
          (!gutils->runtimeActivity || isDealloc ||
           gutils->isConstantValue(const_cast<Value *>(val)))) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " No Need: primal of " << *val
                       << " per write-only no-capture use in " << *CI << "\n";
        return false;
      }

    if (shadow) {
      // Don't need the shadow argument if it is a pointer to pointers, which
      // is only written since the shadow pointer store will have been
      // completed in the forward pass.
      if (writeOnlyNoCapture &&
          TR.query(const_cast<Value *>(val))[{-1, -1}] == BaseType::Pointer &&
          mode == DerivativeMode::ReverseModeGradient)
        return false;

      const Value *FV = CI->getCalledOperand();
      if (FV == val) {
        if (!gutils->isConstantInstruction(const_cast<Instruction *>(user)) ||
            !gutils->isConstantValue(const_cast<Value *>((Value *)user))) {
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need: shadow of " << *val
                         << " in reverse as shadow call " << *CI << "\n";
          return true;
        }
      }
    }
  }

  if (shadow) {
    if (isa<ReturnInst>(user)) {
      bool notrev = mode != DerivativeMode::ReverseModeGradient;
      if (gutils->shadowReturnUsed && notrev) {

        bool inst_cv = gutils->isConstantValue(const_cast<Value *>(val));

        if ((qtype == QueryType::ShadowByConstPrimal && inst_cv) ||
            (qtype == QueryType::Shadow && !inst_cv)) {
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need: shadow(qtype=" << (int)qtype
                         << ",cv=" << inst_cv << ") of " << *val
                         << " in reverse as shadow return " << *user << "\n";
          return true;
        }
      }
      return false;
    }

    // With certain exceptions, assume active instructions require the
    // shadow of the operand.
    if (mode == DerivativeMode::ForwardMode ||
        mode == DerivativeMode::ForwardModeSplit ||
        mode == DerivativeMode::ForwardModeError ||
        (!isa<ExtractValueInst>(user) && !isa<ExtractElementInst>(user) &&
         !isa<InsertValueInst>(user) && !isa<InsertElementInst>(user) &&
         !isPointerArithmeticInst(user, /*includephi*/ false,
                                  /*includebin*/ false))) {

      bool inst_cv = gutils->isConstantValue(const_cast<Value *>(val));

      if (!inst_cv &&
          !gutils->isConstantInstruction(const_cast<Instruction *>(user))) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need: shadow of " << *val
                       << " in reverse as shadow inst " << *user << "\n";
        return true;
      }

      // The augmented primal and the reverse of a call that is an inactive
      // instruction are still called, with the shadows of its arguments, if the
      // shadow of what the call returns is used or to free what the callee
      // allocates. For the forward pass, the use of the returned shadow is
      // asked for below.
      auto CB = dyn_cast<CallBase>(const_cast<Instruction *>(user));
      bool forward = mode == DerivativeMode::ReverseModePrimal ||
                     mode == DerivativeMode::ReverseModeCombined;
      if (!inst_cv && CB && !hasRuleInstead(*CB, gutils->TLI) &&
          ((forward && allocationNeededInReverse(gutils, *CB, qtype, val)) ||
           (mode == DerivativeMode::ReverseModeGradient &&
            inactiveCallMayUseShadowsInReverse(gutils, *CB) &&
            !callShouldNotUseDerivative(gutils, *CB, qtype, val)))) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need: shadow of " << *val << " for inactive call "
                       << *user << "\n";
        return true;
      }
    }

    // Now the remaining instructions are inactive, however note that
    // a constant instruction may still require the use of the shadow
    // in the forward pass, for example double* x = load double** y
    // is a constant instruction, but needed in the forward. However,
    // if the value [and from above also the instruction] is constant
    // we don't need it.
    if (gutils->isConstantValue(
            const_cast<Value *>((const llvm::Value *)user))) {
      return false;
    }

    // Now we don't need this value directly, but we may need it recursively
    // in one the active value users
    assert(recursiveUse);
    *recursiveUse = true;
    return false;
  }

  if (auto CI = dyn_cast<CallInst>(user)) {
    // Every occurrence must be an ignored argument. The called operand and
    // operand bundles are outside the callee's argument list.
    bool ignored = false;
    for (const Use &U : CI->operands()) {
      if (U.get() != val)
        continue;
      ignored =
          CI->isArgOperand(&U) &&
          callIgnoresPrimalInReverse(gutils, *CI, CI->getArgOperandNo(&U));
      if (!ignored)
        break;
    }
    if (ignored) {
      if (EnzymePrintDiffUse)
        llvm::errs() << " No Need: primal of " << *val
                     << " ignored by the reverse pass of " << *CI << "\n";
      return false;
    }
  }

  bool neededFB = false;
  if (auto CB = dyn_cast<CallBase>(const_cast<Instruction *>(user))) {
    neededFB = !callShouldNotUseDerivative(gutils, *CB, qtype, val);
  } else {
    neededFB = !gutils->isConstantInstruction(user) ||
               !gutils->isConstantValue(const_cast<Instruction *>(user));
  }
  if (neededFB) {
    if (EnzymePrintDiffUse)
      llvm::errs() << " Need direct primal(" << mode << ") of " << *val
                   << " in reverse from fallback " << *user << "\n";
  }
  return neededFB;
}

void DifferentialUseAnalysis::dump(Graph &G) {
  for (auto &pair : G) {
    llvm::errs() << "[" << *pair.first.V << ", " << (int)pair.first.outgoing
                 << "]\n";
    for (auto N : pair.second) {
      llvm::errs() << "\t[" << *N.V << ", " << (int)N.outgoing << "]\n";
    }
  }
}

namespace {
/// A flow network over numbered nodes, for the maximum flow minCut needs.
///
/// minCut used to search a std::map<Node, std::set<Node>> once for every unit
/// of flow, and comparing two nodes takes two hash lookups. On a function with
/// 100,000 values this took a minute. The values reachable from the source
/// once the flow is maximal, which is all that minCut reads, are the same for
/// every maximal flow, so the flow can be found in any order.
class FlowNetwork {
  struct Edge {
    unsigned to;
    /// How much more flow this edge can take.
    unsigned capacity;
  };
  /// Edges 2k and 2k+1 are the two directions of one connection.
  std::vector<Edge> edges;
  /// The edges leaving each node.
  std::vector<SmallVector<unsigned, 4>> leaving;
  /// The distance of each node from the source in the last search, or
  /// Unreached.
  std::vector<unsigned> level;

  static constexpr unsigned Unreached = std::numeric_limits<unsigned>::max();

  /// Find the distance from source of every node that more flow can reach, and
  /// return whether sink is among them.
  bool search(unsigned source, unsigned sink) {
    std::fill(level.begin(), level.end(), Unreached);
    std::vector<unsigned> queue;
    level[source] = 0;
    queue.push_back(source);
    for (size_t head = 0; head < queue.size(); head++) {
      unsigned u = queue[head];
      for (unsigned e : leaving[u]) {
        unsigned v = edges[e].to;
        if (edges[e].capacity && level[v] == Unreached) {
          level[v] = level[u] + 1;
          queue.push_back(v);
        }
      }
    }
    return level[sink] != Unreached;
  }

public:
  /// More than the flow through any network built here, and small enough for
  /// that flow to be added to it.
  static constexpr unsigned Unlimited =
      std::numeric_limits<unsigned>::max() / 2;

  explicit FlowNetwork(unsigned nodes) : leaving(nodes), level(nodes) {}

  void addEdge(unsigned from, unsigned to, unsigned capacity) {
    leaving[from].push_back(edges.size());
    edges.push_back({to, capacity});
    leaving[to].push_back(edges.size());
    edges.push_back({from, 0});
  }

  /// Send as much flow from source to sink as the network takes (Dinic's
  /// algorithm). Afterwards reached() tells which nodes more flow from source
  /// could still get to.
  void maximizeFlow(unsigned source, unsigned sink) {
    std::vector<unsigned> next(leaving.size());
    std::vector<unsigned> path;
    while (search(source, sink)) {
      // Fill the shortest paths found by the search. next[u] is the first edge
      // leaving u that has not been found useless in this round.
      std::fill(next.begin(), next.end(), 0);
      path.clear();
      unsigned u = source;
      while (true) {
        if (u == sink) {
          unsigned flow = Unlimited;
          for (unsigned e : path)
            flow = std::min(flow, edges[e].capacity);
          for (unsigned e : path) {
            edges[e].capacity -= flow;
            edges[e ^ 1].capacity += flow;
          }
          path.clear();
          u = source;
          continue;
        }
        bool advanced = false;
        for (; next[u] < leaving[u].size(); next[u]++) {
          unsigned e = leaving[u][next[u]];
          unsigned v = edges[e].to;
          if (edges[e].capacity && level[v] == level[u] + 1) {
            path.push_back(e);
            u = v;
            advanced = true;
            break;
          }
        }
        if (advanced)
          continue;
        if (u == source)
          break;
        // Nothing more gets from u to the sink in this round.
        level[u] = Unreached;
        u = edges[path.back() ^ 1].to;
        path.pop_back();
      }
    }
  }

  /// Whether the last search of maximizeFlow got to node.
  bool reached(unsigned node) const { return level[node] != Unreached; }
};
} // namespace

// Return 1 if next is better
// 0 if equal
// -1 if prev is better, or unknown
int DifferentialUseAnalysis::cmpLoopNest(Loop *prev, Loop *next) {
  if (next == prev)
    return 0;
  if (next == nullptr)
    return 1;
  else if (prev == nullptr)
    return -1;
  for (Loop *L = prev; L != nullptr; L = L->getParentLoop()) {
    if (L == next)
      return 1;
  }
  return -1;
}

void DifferentialUseAnalysis::minCut(const DataLayout &DL, LoopInfo &OrigLI,
                                     const SetVector<Value *> &Recomputes,
                                     const SetVector<Value *> &Intermediates,
                                     SetVector<Value *> &Required,
                                     SetVector<Value *> &MinReq,
                                     const GradientUtils *gutils,
                                     llvm::TargetLibraryInfo &TLI) {
  // Order the graph's nodes by the program positions of their values (see
  // MinCutPositions), so the cut taken is the same on every run.
  DenseMap<const Value *, unsigned> positions;
  {
    unsigned n = 0;
    for (auto &arg : gutils->oldFunc->args())
      positions[&arg] = n++;
    for (auto &BB : *gutils->oldFunc)
      for (auto &I : BB)
        positions[&I] = n++;
  }
  struct RestorePositions {
    const DenseMap<const Value *, unsigned> *previous = MinCutPositions;
    ~RestorePositions() { MinCutPositions = previous; }
  } restore;
  MinCutPositions = &positions;

  Graph G;
  for (auto V : Intermediates) {
    G[Node(V, false)].insert(Node(V, true));
    forEachDifferentialUser(
        [&](Value *U) {
          if (Intermediates.count(U)) {
            if (V != U)
              G[Node(V, true)].insert(Node(U, false));
          }
        },
        gutils, V);
  }
  for (const auto &pair : gutils->rematerializableAllocations) {
    if (Intermediates.count(pair.first)) {
      for (LoadInst *L : pair.second.loads) {
        if (Intermediates.count(L)) {
          if (L != pair.first)
            G[Node(pair.first, true)].insert(Node(L, false));
        }
      }
      for (auto L : pair.second.loadLikeCalls) {
        if (Intermediates.count(L.loadCall)) {
          if (L.loadCall != pair.first)
            G[Node(pair.first, true)].insert(Node(L.loadCall, false));
        }
      }
    }
  }
#ifndef NDEBUG
  for (auto R : Required) {
    assert(Intermediates.count(R));
  }
  for (auto R : Recomputes) {
    assert(Intermediates.count(R));
  }
#endif

  const Graph &Orig = G;

  // Send as much flow as possible from the values to recompute to the required
  // ones, where every edge of the graph carries one unit. The nodes of value
  // number i are 2 * i, where the value is computed, and 2 * i + 1, where it is
  // used.
  DenseMap<const Value *, unsigned> numbers;
  {
    unsigned n = 0;
    for (auto V : Intermediates)
      numbers[V] = n++;
  }
  auto nodeNumber = [&](const Node &N) {
    auto found = numbers.find(N.V);
    assert(found != numbers.end());
    return 2 * found->second + (N.outgoing ? 1 : 0);
  };
  const unsigned source = 2 * Intermediates.size();
  const unsigned sink = source + 1;
  FlowNetwork network(sink + 1);
  for (auto &pair : Orig)
    for (auto &N : pair.second)
      network.addEdge(nodeNumber(pair.first), nodeNumber(N), 1);
  for (auto V : Recomputes) {
    auto found = numbers.find(V);
    if (found != numbers.end())
      network.addEdge(source, 2 * found->second, FlowNetwork::Unlimited);
  }
  for (auto req : Required) {
    auto found = numbers.find(req);
    if (found != numbers.end())
      network.addEdge(2 * found->second + 1, sink, FlowNetwork::Unlimited);
  }
  network.maximizeFlow(source, sink);

  // Flow is maximum now, the vertices reachable from s are those the last
  // search reached.
  auto reached = [&](const Node &N) { return network.reached(nodeNumber(N)); };

  SetVector<Value *> todo;

  // Print all edges that are from a reachable vertex to
  // non-reachable vertex in the original graph
  for (auto &pair : Orig) {
    if (reached(pair.first))
      for (auto N : pair.second) {
        if (!reached(N)) {
          assert(pair.first.outgoing == 0 && N.outgoing == 1);
          assert(pair.first.V == N.V);
          MinReq.insert(N.V);
          todo.insert(N.V);
        }
      }
  }

  // The innermost loop for which caching V requires caching a distinct value
  // per iteration. This is the loop containing V, except for allocations whose
  // contents are only valid for an iteration of a loop which does not contain
  // the allocation (e.g. a stack allocation in the entry block whose
  // lifetime.start is within a loop). Caching such an allocation requires
  // caching its contents for each iteration of that loop (see
  // GradientUtils::getWholeAllocationCacheLoop).
  auto getCacheLoop = [&](Value *V) {
    auto found = gutils->rematerializableAllocations.find(V);
    if (found != gutils->rematerializableAllocations.end())
      if (auto L = found->second.LI)
        if (!L->contains(cast<Instruction>(V)->getParent()))
          return L;
    return OrigLI.getLoopFor(cast<Instruction>(V)->getParent());
  };

  // The number of bits which must be cached per iteration of getCacheLoop(V) in
  // order to cache V. This is the size of V, except for the allocations
  // described above, for which the contents of the allocation must be cached
  // rather than the pointer.
  auto getCacheSizeInBits = [&](Value *V) -> uint64_t {
    auto found = gutils->rematerializableAllocations.find(V);
    if (found != gutils->rematerializableAllocations.end())
      if (auto L = found->second.LI)
        if (!L->contains(cast<Instruction>(V)->getParent())) {
          SmallVector<Value *, 2> Counts;
          uint64_t EltSize = 0;
          MaybeAlign Alignment;
          if (!gutils->getOrigAllocationSize(cast<Instruction>(V), Counts,
                                             EltSize, Alignment))
            return std::numeric_limits<uint64_t>::max();
          uint64_t Size = 8 * EltSize;
          for (auto Count : Counts) {
            auto CI = dyn_cast<ConstantInt>(Count);
            if (!CI)
              return std::numeric_limits<uint64_t>::max();
            Size *= CI->getLimitedValue();
          }
          return Size;
        }
    return DL.getTypeSizeInBits(V->getType());
  };

  while (todo.size()) {
    auto V = todo.front();
    todo.remove(V);
    assert(MinReq.count(V));

    // Fix up non-cacheable calls to use their operand(s) instead
    if (hasNoCache(V)) {
      MinReq.remove(V);
      for (auto &pair : Orig) {
        if (pair.second.count(Node(V, false))) {
          MinReq.insert(pair.first.V);
          todo.insert(pair.first.V);
        }
      }
      continue;
    }

    auto found = Orig.find(Node(V, true));
    if (found != Orig.end()) {
      const auto &mp = found->second;

      // When ambiguous, push to cache the last value in a computation chain
      // This should be considered in a cost for the max flow
      if (mp.size() == 1 && !Required.count(V)) {
        bool potentiallyRecursive =
            isa<PHINode>((*mp.begin()).V) &&
            OrigLI.isLoopHeader(cast<PHINode>((*mp.begin()).V)->getParent());
        int moreOuterLoop =
            cmpLoopNest(getCacheLoop(V), getCacheLoop((*mp.begin()).V));
        if (potentiallyRecursive)
          continue;
        if (moreOuterLoop == -1)
          continue;
        if (auto ASC = dyn_cast<AddrSpaceCastInst>((*mp.begin()).V)) {
          if (ASC->getDestAddressSpace() == 11 ||
              ASC->getDestAddressSpace() == 13)
            continue;
          if (ASC->getSrcAddressSpace() == 10 &&
              ASC->getDestAddressSpace() == 0)
            continue;
        }
        if (auto CI = dyn_cast<CastInst>((*mp.begin()).V)) {
          if (CI->getType()->isPointerTy() &&
              CI->getType()->getPointerAddressSpace() == 13)
            continue;
        }
        if (auto G = dyn_cast<GetElementPtrInst>((*mp.begin()).V)) {
          if (G->getType()->getPointerAddressSpace() == 13)
            continue;
          // A GEP into a Julia object that stays in addrspace(10) is a
          // derived (interior) pointer. Caching it would put a non-object
          // pointer in a GC-tracked tape slot, which the GC then marks as if
          // it were an object. Cache the base object instead.
          if (G->getType()->getPointerAddressSpace() == 10 &&
              !G->hasAllZeroIndices())
            continue;
        }
        if (hasNoCache((*mp.begin()).V)) {
          continue;
        }
        {
          auto next = (*mp.begin()).V;
          // A pointer into a rematerializable allocation cannot be cached:
          // the reverse pass either recreates the allocation, which the
          // cached pointer would not point into, or caches it whole, and
          // derives the pointer from that. Keep caching V (for instance an
          // index of the pointer).
          if (!gutils->rematerializableAllocations.count(next) &&
              next->getType()->isPointerTy() &&
              gutils->rematerializableAllocations.count(getBaseObject(next)))
            continue;
          // V is an operand of a store into a rematerializable allocation
          // (or is needed to compute one). Caching V lets the reverse pass
          // recreate the allocation, whereas moving the cut onto the
          // allocation keeps the allocation itself alive until the reverse
          // pass, on top of caching the pointer to it. Only do so if that
          // requires caching fewer times than V.
          if (moreOuterLoop == 0 &&
              gutils->rematerializableAllocations.count(next) &&
              !gutils->rematerializableAllocations.count(V))
            continue;
        }
        // If an allocation call, we cannot cache any "capturing" users
        if (isAllocationCall(V, TLI) || isa<AllocaInst>(V)) {
          auto next = (*mp.begin()).V;
          bool noncapture = false;
          if (isa<LoadInst>(next) || isNVLoad(next)) {
            noncapture = true;
          } else if (auto CI = dyn_cast<CallInst>(next)) {
            bool captures = false;
            for (size_t i = 0; i < CI->arg_size(); i++) {
              if (CI->getArgOperand(i) == V && !isNoCapture(CI, i)) {
                captures = true;
                break;
              }
            }
            noncapture = !captures;
          }

          if (!noncapture)
            continue;
        }

        if (moreOuterLoop == 1 ||
            (moreOuterLoop == 0 &&
             getCacheSizeInBits(V) >= getCacheSizeInBits((*mp.begin()).V))) {
          MinReq.remove(V);
          auto nnode = (*mp.begin()).V;
          MinReq.insert(nnode);
          if (Orig.find(Node(nnode, true)) != Orig.end())
            todo.insert(nnode);
        }
      }
    }
  }

  // A load of a derived Julia pointer, such as an array's data pointer, cannot
  // be cached, and the fix ups above can leave one in the cut: moving a cut off
  // a GEP of it lands on the load. Unless it must be cached, such a load can be
  // recomputed (see is_load_uncacheable), so cut what it loads from instead,
  // through any casts, down to values that can be cached.
  auto isDerivedPointerLoad = [&](Value *V) {
    if (!EnzymeJuliaAddrLoad || !isa<LoadInst>(V) || Recomputes.count(V))
      return false;
    auto PT = dyn_cast<PointerType>(V->getType());
    return PT && PT->getAddressSpace() == 13;
  };
  SmallVector<Value *, 2> derivedLoads;
  for (auto V : MinReq)
    if (isDerivedPointerLoad(V))
      derivedLoads.push_back(V);
  while (derivedLoads.size()) {
    auto V = derivedLoads.pop_back_val();
    MinReq.remove(V);
    for (auto &pair : Orig) {
      if (!pair.second.count(Node(V, false)))
        continue;
      if (hasNoCache(pair.first.V) || isDerivedPointerLoad(pair.first.V))
        derivedLoads.push_back(pair.first.V);
      else
        MinReq.insert(pair.first.V);
    }
  }

  // Fix up non-repeatable writing calls that chain within rematerialized
  // allocations. We could iterate from the keys of the valuemap, but that would
  // be a non-determinstic ordering.
  for (auto V : Intermediates) {
    auto found = gutils->rematerializableAllocations.find(V);
    if (found == gutils->rematerializableAllocations.end())
      continue;
    if (!found->second.nonRepeatableWritingCall)
      continue;

    // We are already caching this allocation directly, we're fine
    if (MinReq.count(V))
      continue;

    // If we are recomputing a load, we need to fix this.
    bool needsLoad = false;
    for (auto load : found->second.loads)
      if (Intermediates.count(load) && !MinReq.count(load)) {
        needsLoad = true;
        break;
      }
    for (auto load : found->second.loadLikeCalls)
      if (Intermediates.count(load.loadCall) && !MinReq.count(load.loadCall)) {
        needsLoad = true;
        break;
      }

    if (!needsLoad)
      continue;

    // Rewire the uses to cache the allocation directly.
    // TODO: as further optimization, we can remove potentially unnecessary
    // values that we are keeping for stores.
    MinReq.insert(V);
  }

  return;
}

// The search of allocationNeededInReverse, which remembers its answers.
static bool findAllocationNeededInReverse(const GradientUtils *gutils,
                                          CallBase &call, QueryType qtype,
                                          const Value *val) {
  // if there is an escaping allocation, which is deduced needed in
  // reverse pass, we need to do the recursive procedure to perform the
  // free.
  bool escapingNeededAllocation = false;

  // First, some calls may be marked, non escaping. If that's the case, we
  // can avoid unnecessary work.
  if (!isNoEscapingAllocation(&call)) {

    // If the function being called has a definition, check if any of the
    // subcalls can allocate.
    if (auto F = getFunctionFromCall(&call)) {
      SmallVector<Function *, 1> todo = {F};
      SmallPtrSet<Function *, 1> done;
      bool seenAllocation = false;
      while (todo.size() && !seenAllocation) {
        auto cur = todo.pop_back_val();
        if (done.count(cur))
          continue;
        done.insert(cur);
        // assume empty functions allocate.
        if (cur->empty()) {
          // unless they are marked
          if (isNoEscapingAllocation(cur))
            continue;
          seenAllocation = true;
          break;
        }
        auto UR = getGuaranteedUnreachable(cur);
        for (auto &BB : *cur) {
          if (UR.count(&BB))
            continue;
          for (auto &I : BB)
            if (auto CB = dyn_cast<CallBase>(&I)) {
              if (isNoEscapingAllocation(CB))
                continue;
              if (isAllocationCall(CB, gutils->TLI)) {
                seenAllocation = true;
                goto finish;
              }
              if (auto F = getFunctionFromCall(CB)) {
                todo.push_back(F);
                continue;
              }
              // Conservatively assume indirect functions allocate.
              seenAllocation = true;
              goto finish;
            }
        }
      finish:;
        if (!seenAllocation)
          goto doneEscapeCheck;
      }

      // Next, test if any allocation could be stored into one of the
      // arguments.
      for (unsigned i = 0; i < call.arg_size(); ++i) {
        Value *a = call.getOperand(i);

        if (EnzymeJuliaAddrLoad && isSpecialPtr(a->getType()))
          continue;

        if (!gutils->TR.anyPointer(a))
          continue;

        const auto &vd = gutils->TR.query(a);

        if (!vd[{-1, -1}].isPossiblePointer())
          continue;

        if (isReadOnly(&call, i))
          continue;

        // An allocation could only be needed in the reverse pass if it
        // escapes into an argument. However, is the parameter by which it
        // escapes could capture the pointer, the rest of Enzyme's caching
        // mechanisms cannot assume that the allocation itself is
        // reloadable, since it may have been captured and overwritten
        // elsewhere.
        // TODO: this justification will need revisiting in the future as
        // the caching algorithm becomes increasingly sophisticated.
        if (!isNoCapture(&call, i))
          continue;

        escapingNeededAllocation = true;
        goto doneEscapeCheck;
        break;
      }

      // Finally, test if the return is a potential pointer, and needed for
      // the reverse pass.
      if (EnzymeGlobalActivity) {
        escapingNeededAllocation = true;
        goto doneEscapeCheck;
      }

      // Not a pointer
      if (!gutils->TR.anyPointer(&call)) {
        goto doneEscapeCheck;
      }
      // GC'd pointer, not needed to be explicitly free'd
      if (EnzymeJuliaAddrLoad && isSpecialPtr(call.getType())) {
        goto doneEscapeCheck;
      }

      DifferentialUseAnalysis::SettledUses CacheResults(*gutils);
      // to avoid an infinite loop, we assume this is needed by
      // marking the query that led us.
      if (val)
        CacheResults[UsageKey(val, qtype)] = true;

      auto found = gutils->knownRecomputeHeuristic.find(&call);
      if (found != gutils->knownRecomputeHeuristic.end()) {
        if (!found->second) {
          CacheResults.erase(UsageKey(&call, QueryType::Primal));
          escapingNeededAllocation =
              DifferentialUseAnalysis::is_value_needed_in_reverse<
                  QueryType::Primal>(gutils, &call,
                                     DerivativeMode::ReverseModeGradient,
                                     CacheResults, gutils->notForAnalysis);
        }
      } else {
        escapingNeededAllocation =
            DifferentialUseAnalysis::is_value_needed_in_reverse<
                QueryType::Primal>(gutils, &call,
                                   DerivativeMode::ReverseModeGradient,
                                   CacheResults, gutils->notForAnalysis);
      }
    }
  }

doneEscapeCheck:;
  return escapingNeededAllocation;
}

// Whether the reverse of the inactive `call` has to run to free what the callee
// allocates. This can depend on the calls that use the result, for which the
// search asks the same. The answers are kept until the first question is
// answered: a call that is asked for again, as its result is used in a loop,
// counts as needed, and no answer is searched for twice.
static bool allocationNeededInReverse(const GradientUtils *gutils,
                                      CallBase &call, QueryType qtype,
                                      const Value *val) {
  auto &answers = gutils->allocationNeededAnswers;
  auto known = answers.try_emplace(&call, true);
  if (!known.second)
    return known.first->second;
  bool first = answers.size() == 1;
  bool needed = findAllocationNeededInReverse(gutils, call, qtype, val);
  if (first)
    answers.clear();
  else
    answers[&call] = needed;
  return needed;
}

bool DifferentialUseAnalysis::callShouldNotUseDerivative(
    const GradientUtils *gutils, CallBase &call, QueryType qtype,
    const Value *val) {
  bool shadowReturnUsed = false;
  auto smode = gutils->mode;
  if (smode == DerivativeMode::ReverseModeGradient)
    smode = DerivativeMode::ReverseModePrimal;
  (void)gutils->getReturnDiffeType(&call, nullptr, &shadowReturnUsed, smode);

  bool useConstantFallback =
      gutils->isConstantInstruction(&call) &&
      (gutils->isConstantValue(&call) || !shadowReturnUsed);
  if (useConstantFallback && gutils->mode != DerivativeMode::ForwardMode &&
      gutils->mode != DerivativeMode::ForwardModeError &&
      allocationNeededInReverse(gutils, call, qtype, val))
    useConstantFallback = false;
  return useConstantFallback;
}

static bool mayHaveRuleByName(StringRef name, const TargetLibraryInfo &TLI);

// Whether the reverse of the function that `call` runs may use the shadow of an
// argument. It does not if the function loads nothing but pointers, stores
// nothing and calls only functions like that: it then reads no number whose
// derivative its reverse could add to a shadow. This gives up after looking at
// `budget` instructions, which also ends a recursion.
static bool mayUseShadowsInReverse(const CallBase &call,
                                   const TargetLibraryInfo &TLI,
                                   unsigned &budget) {
  auto F = getFunctionFromCall(&call);
  if (!F || F->empty() || hasCustomRuleMetadata(F) ||
      mayHaveRuleByName(getFuncNameFromCall(&call), TLI))
    return true;
  // What is marked as active is differentiated whatever it does.
  for (auto mark : {"enzyme_active", "enzyme_active_inst", "enzyme_active_val"})
    if (call.hasFnAttr(mark) || hasMetadata(&call, mark))
      return true;
  for (auto &I : instructions(*F)) {
#if LLVM_VERSION_MAJOR >= 24
    if (isa<PseudoProbeInst>(&I))
      continue;
#else
    if (I.isDebugOrPseudoInst())
      continue;
#endif
    if (budget == 0)
      return true;
    --budget;
    if (auto CB = dyn_cast<CallBase>(&I)) {
      if (auto II = dyn_cast<IntrinsicInst>(CB))
        if (II->isLifetimeStartOrEnd() || II->isAssumeLikeIntrinsic())
          continue;
      if (mayUseShadowsInReverse(*CB, TLI, budget))
        return true;
    } else if (I.mayWriteToMemory() ||
               (I.mayReadFromMemory() && !I.getType()->isPointerTy())) {
      return true;
    }
  }
  return false;
}

// Whether a rule takes care of the shadows in place of the derivative of the
// function that `call` runs. Without a body, the name stands for a rule. With
// one, as many functions of the C++ library have, the function is
// differentiated like any other, unless a rule was registered for it.
static bool hasRuleInstead(const CallBase &call, const TargetLibraryInfo &TLI) {
  auto name = getFuncNameFromCall(&call);
  if (customCallHandlers.count(name))
    return true;
  auto F = getFunctionFromCall(&call);
  return (!F || F->empty()) && mayHaveRuleByName(name, TLI);
}

bool DifferentialUseAnalysis::isReadThroughCachedPointer(
    const GradientUtils *gutils, const CallInst *alloc, DerivativeMode mode,
    const SmallPtrSetImpl<BasicBlock *> &oldUnreachable) {
  auto &TR = gutils->TR;
  auto &AA = *gutils->OrigAA;
  auto &TLI = gutils->TLI;
  auto isDeallocationCall = [&](Instruction *I) {
    auto CB = dyn_cast<CallBase>(I);
    return CB && isDeallocationFunction(getFuncNameFromCall(CB), TLI);
  };
  auto isCached = [&](const Value *V) {
    auto found = gutils->knownRecomputeHeuristic.find(V);
    return found != gutils->knownRecomputeHeuristic.end() && !found->second;
  };

  // Whether the reverse pass repeats `I` to restore an allocation.
  auto isReplayed = [&](Instruction *I) {
    for (const auto &pair : gutils->rematerializableAllocations)
      if (pair.second.stores.count(I))
        return true;
    return false;
  };

  // Whether the derivative of `CI` may read the memory again that `CI` gets as
  // `arg`, or through an address in memory if `arg` is null.
  auto isRepeatedByCall = [&](CallInst *CI, const Use *arg) {
    auto F = CI->getCalledFunction();
    if (hasCustomRuleMetadata(CI) || (F && hasCustomRuleMetadata(F)) ||
        customCallHandlers.count(getFuncNameFromCall(CI)) ||
        CI->hasFnAttr("enzyme_shouldrecompute") ||
        (F && F->hasFnAttribute("enzyme_shouldrecompute")))
      return true;
    // An inactive call has a derivative only if Enzyme makes one for the
    // shadow of its result.
    if (F && gutils->isConstantInstruction(CI) &&
        (F->empty() || !inactiveCallMayUseShadowsInReverse(gutils, *CI)))
      return false;
    if (!F || F->empty())
      return true;
    // Enzyme makes the derivative, which keeps the values that `CI` read from
    // memory that is overwritten later.
    auto found = gutils->overwritten_args_map_ptr->find(CI);
    if (found == gutils->overwritten_args_map_ptr->end())
      return true;
    if (!arg)
      return !found->second.mayOverwriteAnyMemory();
    return !CI->isArgOperand(arg) ||
           !found->second.overwrittenArgs[CI->getArgOperandNo(arg)];
  };

  // Whether the reverse pass repeats the read of `I` through operand `use`.
  // It reads no memory again that is overwritten: it keeps the value instead.
  SettledUses Seen(*gutils);
  auto isRepeated = [&](const Use *use) {
    auto I = cast<Instruction>(use->getUser());
    if (isReplayed(I))
      return true;
    if (isa<MemTransferInst>(I))
      return false;
    if (auto LI = dyn_cast<LoadInst>(I)) {
      if (isCached(LI))
        return false;
      auto found = gutils->can_modref_map->find(LI);
      if (found != gutils->can_modref_map->end() && found->second) {
        // As in legalRecompute, only a later write in this function counts if
        // the reverse pass is in the same function.
        bool overwritten = mode != DerivativeMode::ReverseModeCombined;
        if (!overwritten)
          allFollowersOf(LI, [&](Instruction *W) {
            overwritten = W->mayWriteToMemory() &&
                          writesToMemoryReadBy(&TR, AA, TLI, LI, W);
            return overwritten;
          });
        if (overwritten)
          return false;
      }
      return is_value_needed_in_reverse<QueryType::Primal>(
          gutils, LI, mode, Seen, oldUnreachable);
    }
    if (auto CI = dyn_cast<CallInst>(I))
      return isRepeatedByCall(CI, use);
    return true;
  };

  // Follow the address through the function, and through memory: `writers`
  // store it, or may do so because they get or read it.
  bool cached = false;
  SmallVector<const Use *, 4> reads;
  SmallVector<Value *, 4> pointers = {const_cast<CallInst *>(alloc)};
  SmallPtrSet<Value *, 4> seen = {pointers.front()};
  SetVector<Instruction *> writers;
  auto follow = [&](Instruction *I) {
    if (!TR.anyPointer(I) || !seen.insert(I).second)
      return;
    cached |= isCached(I);
    pointers.push_back(I);
  };
  for (size_t next = 0; !pointers.empty() || next < writers.size();) {
    if (pointers.empty()) {
      auto writer = writers[next++];
      for (auto &I : instructions(gutils->oldFunc)) {
        if (!I.mayReadFromMemory() ||
            !writesToMemoryReadBy(&TR, AA, TLI, &I, writer))
          continue;
        if (isDeallocationCall(&I))
          continue;
        if (!isa<LoadInst, MemTransferInst>(I)) {
          auto CI = dyn_cast<CallInst>(&I);
          if (!CI || isReplayed(CI) || isRepeatedByCall(CI, /*arg*/ nullptr))
            return true;
        }
        if (I.mayWriteToMemory())
          writers.insert(&I);
        // is_value_needed_in_reverse does not follow memory.
        cached |= TR.anyPointer(&I);
        follow(&I);
      }
      continue;
    }
    for (auto &use : pointers.pop_back_val()->uses()) {
      auto user = cast<Instruction>(use.getUser());
      auto CB = dyn_cast<CallBase>(user);
      if (isDeallocationCall(user))
        continue;
      if (user->mayReadFromMemory() &&
          !(CB && CB->isArgOperand(&use) &&
            isWriteOnly(CB, CB->getArgOperandNo(&use))))
        reads.push_back(&use);
      if (CB) {
        if (CB->isArgOperand(&use) &&
            isNoCapture(CB, CB->getArgOperandNo(&use)))
          continue;
        if (user->mayWriteToMemory())
          writers.insert(user);
        follow(user);
      } else if (user->mayWriteToMemory()) {
        auto SI = dyn_cast<StoreInst>(user);
        if (!SI || SI->getValueOperand() == use.get())
          writers.insert(user);
      } else if (!user->mayReadFromMemory())
        follow(user);
    }
  }
  return cached && any_of(reads, isRepeated);
}

bool DifferentialUseAnalysis::inactiveCallMayUseShadowsInReverse(
    const GradientUtils *gutils, CallBase &call) {
  if (!gutils->isConstantInstruction(&call) ||
      hasRuleInstead(call, gutils->TLI))
    return false;
  // The shadows are right for any callee, but not every callee needs them.
  unsigned budget = 1000;
  return mayUseShadowsInReverse(call, gutils->TLI, budget);
}

bool isOnlyFloatingPoint(Type *T) {
  if (T->isFPOrFPVectorTy())
    return true;
  if (auto AT = dyn_cast<ArrayType>(T))
    return AT->getNumElements() != 0 &&
           isOnlyFloatingPoint(AT->getElementType());
  if (auto ST = dyn_cast<StructType>(T)) {
    for (auto E : ST->elements())
      if (!isOnlyFloatingPoint(E))
        return false;
    return ST->getNumElements() != 0;
  }
  return false;
}

bool holdsFloatingPoint(Type *T) {
  if (T->isFPOrFPVectorTy())
    return true;
  // Only follow fields stored by value. A typed pointer can point back
  // into its enclosing struct.
  if (!T->isAggregateType())
    return false;
  for (auto E : T->subtypes())
    if (holdsFloatingPoint(E))
      return true;
  return false;
}

void floatingPointParts(Type *T, std::vector<unsigned> &path,
                        SmallVectorImpl<std::vector<unsigned>> &parts) {
  if (T->isFPOrFPVectorTy()) {
    parts.push_back(path);
    return;
  }
  if (!holdsFloatingPoint(T))
    return;
  auto AT = dyn_cast<ArrayType>(T);
  unsigned count =
      AT ? AT->getNumElements() : cast<StructType>(T)->getNumElements();
  for (unsigned i = 0; i < count; i++) {
    path.push_back(i);
    floatingPointParts(AT ? AT->getElementType()
                          : cast<StructType>(T)->getElementType(i),
                       path, parts);
    path.pop_back();
  }
}

void integerParts(Type *T, std::vector<unsigned> &path,
                  SmallVectorImpl<std::vector<unsigned>> &parts) {
  // No number has fewer than 16 bits.
  if (T->isIntOrIntVectorTy()) {
    if (!isa<ScalableVectorType>(T) && T->getPrimitiveSizeInBits() >= 16)
      parts.push_back(path);
    return;
  }
  if (!T->isAggregateType())
    return;
  auto AT = dyn_cast<ArrayType>(T);
  unsigned count =
      AT ? AT->getNumElements() : cast<StructType>(T)->getNumElements();
  for (unsigned i = 0; i < count; i++) {
    path.push_back(i);
    integerParts(AT ? AT->getElementType()
                    : cast<StructType>(T)->getElementType(i),
                 path, parts);
    path.pop_back();
  }
}

APInt bitsOfKnownType(const TypeTree &TT, Type *T, ArrayRef<unsigned> path,
                      bool numbers, const DataLayout &DL) {
  size_t offset = 0;
  for (auto i : path) {
    if (auto ST = dyn_cast<StructType>(T)) {
      offset += (size_t)DL.getStructLayout(ST)->getElementOffset(i);
      T = ST->getElementType(i);
    } else {
      T = cast<ArrayType>(T)->getElementType();
      offset += i * (size_t)DL.getTypeAllocSize(T);
    }
  }
  unsigned size = DL.getTypeSizeInBits(T).getKnownMinValue();
  APInt bits(size, 0);
  for (unsigned start = 0; start < size; start += 8) {
    auto CT = TT[{(int)(offset + start / 8)}];
    unsigned length = 0;
    if (auto FT = CT.isFloat())
      length = numbers ? DL.getTypeSizeInBits(FT).getKnownMinValue() : 0;
    else if (CT == BaseType::Integer)
      length = numbers ? 0 : 8;
    bits.setBits(start, std::min(size, start + length));
  }
  // The order of the bytes in the bits is the one of little-endian targets.
  if (DL.isBigEndian() && !bits.isAllOnes())
    return numbers && !bits.isZero() ? APInt::getAllOnes(size) : APInt(size, 0);
  return bits;
}

APInt bitsMovedBy(const Instruction &I, unsigned operand, const APInt &bits,
                  const DataLayout &DL) {
  // These also move aggregates, of which `bits` is a part.
  if (isa<PHINode>(I) || isa<FreezeInst>(I))
    return bits;
  if (isa<SelectInst>(I))
    return operand == 0 ? APInt(bits.getBitWidth(), 0) : bits;

  unsigned size = DL.getTypeSizeInBits(I.getType()).getKnownMinValue();
  APInt all = APInt::getAllOnes(size), none(size, 0);
  bool little = DL.isLittleEndian();

  if (auto EEI = dyn_cast<ExtractElementInst>(&I)) {
    if (operand != 0)
      return none;
    auto index = dyn_cast<ConstantInt>(EEI->getIndexOperand());
    if (!little || !index || !index->getValue().ult(bits.getBitWidth() / size))
      return all;
    return bits.extractBits(size, index->getZExtValue() * size);
  }
  if (auto IEI = dyn_cast<InsertElementInst>(&I)) {
    if (operand == 2)
      return none;
    unsigned lane = I.getType()->getScalarSizeInBits();
    auto index = dyn_cast<ConstantInt>(IEI->getOperand(2));
    if (!little || !index || !index->getValue().ult(size / lane))
      return all;
    unsigned start = index->getZExtValue() * lane;
    if (operand == 1)
      return bits.zext(size).shl(start);
    return bits & ~APInt::getBitsSet(size, start, start + lane);
  }

  if (!I.getOperand(operand)->getType()->isIntOrIntVectorTy())
    return all;
  bool scalar = I.getType()->isIntegerTy();
  if (auto CI = dyn_cast<CastInst>(&I)) {
    switch (CI->getOpcode()) {
    case Instruction::BitCast:
      return little ? bits : all;
    case Instruction::Trunc:
      return scalar ? bits.trunc(size) : all;
    case Instruction::ZExt:
      return scalar ? bits.zext(size) : all;
    case Instruction::SExt:
      return scalar ? bits.sext(size) : all;
    default:
      return none;
    }
  }
  if (auto BO = dyn_cast<BinaryOperator>(&I)) {
    auto other = dyn_cast<ConstantInt>(BO->getOperand(1 - operand));
    switch (BO->getOpcode()) {
    case Instruction::And:
      return other ? bits & other->getValue() : bits;
    case Instruction::Or:
    case Instruction::Xor:
      return bits;
    case Instruction::Shl:
    case Instruction::LShr:
    case Instruction::AShr: {
      if (operand == 1)
        return none;
      if (!other || !other->getValue().ult(size))
        return all;
      unsigned amount = other->getZExtValue();
      if (BO->getOpcode() == Instruction::Shl)
        return bits.shl(amount);
      return BO->getOpcode() == Instruction::LShr ? bits.lshr(amount)
                                                  : bits.ashr(amount);
    }
    default:
      return all;
    }
  }
  return I.getType()->isIntOrIntVectorTy() ? all : none;
}

bool isReturnedWithoutAdjoint(const Instruction &I, DIFFE_TYPE retType) {
  if (retType == DIFFE_TYPE::OUT_DIFF)
    return false;
  SmallVector<const Instruction *, 4> todo = {&I};
  SmallPtrSet<const Instruction *, 4> seen;
  while (!todo.empty()) {
    auto cur = todo.pop_back_val();
    if (!seen.insert(cur).second)
      continue;
    for (auto U : cur->users()) {
      // The adjoint of an operand of these is zero if theirs is.
      if (isa<InsertValueInst>(U) || isa<ExtractValueInst>(U) ||
          isa<PHINode>(U) || isa<SelectInst>(U) || isa<CastInst>(U) ||
          isa<BinaryOperator>(U) || isa<FreezeInst>(U))
        todo.push_back(cast<Instruction>(U));
      else if (!isa<ReturnInst>(U))
        return false;
    }
  }
  return true;
}

// Gives each scalar in `T` that is a pointer (`pointers`) or a floating-point
// number (otherwise) its type where `TT` does not know it.
static void setUnknownScalars(TypeTree &TT, Type *T, const DataLayout &DL,
                              size_t offset, bool pointers) {
  if (isa<ScalableVectorType>(T))
    return;
  if (auto ST = dyn_cast<StructType>(T)) {
    auto SL = DL.getStructLayout(ST);
    for (unsigned i = 0; i < ST->getNumElements(); i++)
      setUnknownScalars(TT, ST->getElementType(i), DL,
                        offset + (size_t)SL->getElementOffset(i), pointers);
    return;
  }
  if (auto AT = dyn_cast<ArrayType>(T)) {
    size_t size = DL.getTypeAllocSize(AT->getElementType());
    for (size_t i = 0; i < AT->getNumElements(); i++)
      setUnknownScalars(TT, AT->getElementType(), DL, offset + i * size,
                        pointers);
    return;
  }
  if (pointers ? !T->isPtrOrPtrVectorTy() : !T->isFPOrFPVectorTy())
    return;
  auto ET = T->getScalarType();
  size_t size = (DL.getTypeSizeInBits(ET) + 7) / 8;
  size_t count = 1;
  if (auto VT = dyn_cast<FixedVectorType>(T))
    count = VT->getNumElements();
  for (size_t i = 0; i < count; i++) {
    size_t start = offset + i * size;
    bool known = false;
    for (size_t j = start; j < start + size; j++)
      known |= TT[{(int)j}].isKnown();
    if (!known)
      TT.insert({(int)start},
                pointers ? ConcreteType(BaseType::Pointer) : ConcreteType(ET));
  }
}

void setUnknownFloats(TypeTree &TT, Type *T, const DataLayout &DL,
                      size_t offset) {
  if (holdsFloatingPoint(T))
    setUnknownScalars(TT, T, DL, offset, /*pointers*/ false);
}

void setUnknownPointers(TypeTree &TT, Type *T, const DataLayout &DL,
                        size_t offset) {
  setUnknownScalars(TT, T, DL, offset, /*pointers*/ true);
}

// Whether Enzyme may have a rule for functions of this name, which then takes
// the place of the derivative of the body, if the module defines one.
static bool mayHaveRuleByName(StringRef name, const TargetLibraryInfo &TLI) {
  if (customCallHandlers.count(name) || customDiffUseHandlers.count(name))
    return true;
#if LLVM_VERSION_MAJOR >= 24
  bool IsLibFunc = TLI.getLibFunc(name) != NotLibFunc;
#else
  LibFunc libfunc;
  bool IsLibFunc = TLI.getLibFunc(name, libfunc);
#endif
  if (IsLibFunc || isMemFreeLibMFunction(name) ||
      extractBLAS(name) || !canonicalizeMPIName(name).empty() ||
      isAllocationFunction(name, TLI) || isDeallocationFunction(name, TLI))
    return true;
  for (auto prefix :
       {"llvm.",    "julia.",         "jl_",      "ijl_",   "enzyme_",
        "__enzyme", "__kmpc",         "_Fortran", "_ZNSt",  "_ZNKSt",
        "_ZSt",     "__dynamic_cast", "cuda",     "cuMem",  "cuStream",
        "gsl_sf_",  "posix_memalign", "cmplx_",   "_hypot", "frexp",
        "modf",     "scalbn",         "xlogy_jl"})
    if (startsWith(name, prefix))
      return true;
  return false;
}

// The function a call runs, if the derivative of the call is made from the body
// that function has in this module; otherwise null.
static const Function *
calleeDifferentiatedByBody(const CallInst &call, const TargetLibraryInfo &TLI) {
  auto F = call.getCalledFunction();
  if (!F || F->isDeclaration() || F->isVarArg() ||
      call.arg_size() != F->arg_size() ||
      call.getFunctionType() != F->getFunctionType())
    return nullptr;
  // CallBase::hasFnAttr would also answer for an attribute of F.
  if (hasCustomRuleMetadata(&call) || hasCustomRuleMetadata(F) ||
      call.getAttributes()
          .getAttributes(AttributeList::FunctionIndex)
          .hasAttribute("enzyme_preserve_primal"))
    return nullptr;
  // Enzyme.jl keeps the primals of a callee with this value of the attribute
  // for calls that move into the reverse pass, which a split derivative has
  // none of. With any other value, a rule of the function reads them.
  if (F->hasFnAttribute("enzyme_preserve_primal") &&
      F->getFnAttribute("enzyme_preserve_primal").getValueAsString() !=
          "enzymejl_shared_callee")
    return nullptr;
  // The reverse pass a provider answers with may be made from other code of the
  // function (see EnzymeExternalKeysIgnoredPrimals in CApi.h).
  if (F->hasFnAttribute("enzyme_external_derivative") &&
      !EnzymeExternalKeysIgnoredPrimals)
    return nullptr;
  // Another name than its own is that of a rule ("enzyme_math").
  auto name = getFuncNameFromCall(&call);
  if (name != F->getName() || mayHaveRuleByName(name, TLI))
    return nullptr;
  return F;
}

// Whether ptr may point into memory the function it is used in allocates. The
// reverse pass may build such memory anew, and repeats the stores into it.
static bool mayPointIntoOwnAllocation(const Value *ptr) {
  SmallVector<const Value *, 4> todo = {ptr};
  SmallPtrSet<const Value *, 8> seen;
  while (!todo.empty()) {
    auto obj = getBaseObject(todo.pop_back_val());
    if (!seen.insert(obj).second || isa<Argument>(obj) ||
        isa<GlobalVariable>(obj))
      continue;
    if (auto LI = dyn_cast<LoadInst>(obj)) {
      // Storage an allocated object refers to, such as the elements of an
      // array, belongs to the allocation.
      todo.push_back(LI->getPointerOperand());
    } else if (auto PN = dyn_cast<PHINode>(obj)) {
      for (auto &V : PN->incoming_values())
        todo.push_back(V);
    } else if (auto SI = dyn_cast<SelectInst>(obj)) {
      todo.push_back(SI->getTrueValue());
      todo.push_back(SI->getFalseValue());
    } else {
      return true;
    }
  }
  return false;
}

namespace DifferentialUseAnalysis {

bool reverseIgnoresPrimalArgument(const Function &F, unsigned argno,
                                  IgnoredPrimalMap &known) {
  // With these options Enzyme optimizes a function after it is judged here, and
  // before it differentiates it. A store of the argument may then be forwarded
  // to a load, whose uses become uses of the argument.
  if (EnzymeInline || EnzymeLowerGlobals)
    return false;
  if (F.isDeclaration() || argno >= F.arg_size() ||
      !isOnlyFloatingPoint(F.getArg(argno)->getType()))
    return false;
  auto found = known.find({&F, argno});
  if (found != known.end())
    return found->second;

  TargetLibraryInfoImpl TLII(Triple(F.getParent()->getTargetTriple()));
  TargetLibraryInfo TLI(TLII);

  // Every value that may hold the argument, a part of it or a value computed
  // from it, with the values it was reached from. The primal of one is needed
  // if the adjoint of a user, or anything else the reverse pass computes again,
  // reads it, or if that of a value reached from it is. A cycle, through a phi
  // or through calls, needs no primal unless one of its values does.
  struct Reached {
    const Value *V;
    SmallVector<unsigned, 2> from;
  };
  SmallVector<Reached, 16> values;
  DenseMap<const Value *, unsigned> index;
  SmallVector<unsigned, 16> needed;

  auto reach = [&](const Value *V, unsigned from) {
    auto inserted = index.insert({V, (unsigned)values.size()});
    if (inserted.second)
      values.push_back({V, {}});
    values[inserted.first->second].from.push_back(from);
  };

  // Follows a use, and returns false if it needs the primal.
  auto follow = [&](const Use &U, unsigned from) {
    auto I = dyn_cast<Instruction>(U.getUser());
    if (!I)
      return false;
    unsigned op = U.getOperandNo();

    switch (I->getOpcode()) {
    case Instruction::FNeg:
    case Instruction::FAdd:
    case Instruction::FSub:
    case Instruction::FPExt:
    case Instruction::FPTrunc:
    case Instruction::PHI:
    case Instruction::Freeze:
    case Instruction::InsertValue:
    case Instruction::ExtractValue:
    case Instruction::InsertElement:
    case Instruction::ExtractElement:
    case Instruction::ShuffleVector:
    case Instruction::Select:
      // The indices and conditions are not of floating-point type.
      reach(I, from);
      return true;
    case Instruction::FMul:
      if (!isa<Constant>(I->getOperand(1 - op)))
        return false;
      reach(I, from);
      return true;
    case Instruction::Ret:
      // What the call returns is followed where the function is called.
      return true;
    case Instruction::Store: {
      auto SI = cast<StoreInst>(I);
      return SI->isSimple() && op == 0 &&
             !mayPointIntoOwnAllocation(SI->getPointerOperand());
    }
    case Instruction::Call: {
      auto CI = cast<CallInst>(I);
      if (!CI->isArgOperand(&U))
        return false;
      if (auto II = dyn_cast<IntrinsicInst>(CI)) {
        auto ID = II->getIntrinsicID();
        if ((ID != Intrinsic::fma && ID != Intrinsic::fmuladd) || op != 2)
          return false;
        reach(CI, from);
        return true;
      }
      auto callee = calleeDifferentiatedByBody(*CI, TLI);
      // An insertvalue can put the number into a mixed aggregate. Such an
      // argument is always passed in reverse (callIgnoresPrimalInReverse).
      if (!callee || !isOnlyFloatingPoint(U.get()->getType()))
        return false;
      reach(callee->getArg(CI->getArgOperandNo(&U)), from);
      // Nothing above turns the argument into a value of another type.
      if (holdsFloatingPoint(CI->getType()))
        reach(CI, from);
      return true;
    }
    default:
      return false;
    }
  };

  values.push_back({F.getArg(argno), {}});
  index[F.getArg(argno)] = 0;
  for (unsigned i = 0; i < values.size(); ++i) {
    auto V = values[i].V;
    if (auto A = dyn_cast<Argument>(V)) {
      auto judged = known.find({A->getParent(), A->getArgNo()});
      if (judged != known.end()) {
        if (!judged->second)
          needed.push_back(i);
        continue;
      }
    }
    bool ignored = true;
    for (auto &U : V->uses())
      ignored &= follow(U, i);
    if (!ignored)
      needed.push_back(i);
  }

  SmallVector<bool, 16> isNeeded(values.size(), false);
  while (!needed.empty()) {
    auto i = needed.pop_back_val();
    if (isNeeded[i])
      continue;
    isNeeded[i] = true;
    needed.append(values[i].from.begin(), values[i].from.end());
  }

  // This judged the arguments of all functions it went through, so no function
  // is gone through again for one of them.
  for (unsigned i = 0; i < values.size(); ++i)
    if (auto A = dyn_cast<Argument>(values[i].V))
      known.insert({{A->getParent(), A->getArgNo()}, !isNeeded[i]});
  return !isNeeded[0];
}

bool callIgnoresPrimalInReverse(const GradientUtils *gutils,
                                const CallInst &call, unsigned argno) {
  if (gutils->mode != DerivativeMode::ReverseModePrimal &&
      gutils->mode != DerivativeMode::ReverseModeGradient)
    return false;
  if (!isOnlyFloatingPoint(call.getArgOperand(argno)->getType()))
    return false;
  auto F = calleeDifferentiatedByBody(call, gutils->TLI);
  // Both passes have to agree, so the first answer stays.
  return F && reverseIgnoresPrimalArgument(
                  *F, argno, gutils->Logic.IgnoredPrimalArguments);
}

bool checkLoopyReductionPHI(const GradientUtils *gutils,
                            const llvm::PHINode *P0,
                            const llvm::Value *incomingVal) {
  using namespace llvm;
  if (!gutils->OrigLI)
    return false;
  auto L = gutils->OrigLI->getLoopFor(P0->getParent());
  if (!L || L->getHeader() != P0->getParent())
    return false;
  BasicBlock *preheader = L->getLoopPreheader();
  if (!preheader)
    return false;
  Value *Pstart = P0->getIncomingValueForBlock(preheader);
  while (auto phi = dyn_cast_or_null<PHINode>(Pstart)) {
    if (phi->getNumIncomingValues() == 1)
      Pstart = phi->getIncomingValue(0);
    else
      break;
  }
  if (Pstart != incomingVal &&
      P0->getIncomingValueForBlock(preheader) != incomingVal)
    return false;

  SmallVector<const Instruction *, 4> activeUses;
  for (auto u : P0->users()) {
    if (auto I = dyn_cast<Instruction>(u)) {
      if (!gutils->isConstantInstruction(const_cast<Instruction *>(I))) {
        activeUses.push_back(I);
      }
    }
  }
  if (activeUses.size() != 1)
    return false;
  const Instruction *userInst = activeUses[0];
  bool isLoopyReduction = false;
  if (auto BO = dyn_cast<BinaryOperator>(userInst)) {
    if (BO->getOpcode() == Instruction::FDiv && BO->getOperand(0) == P0 &&
        !gutils->isConstantValue(const_cast<BinaryOperator *>(BO))) {
      isLoopyReduction = true;
    }
  }
  // A select reduction (e.g. a running max) is differentiated through the
  // index of the last selecting iteration and never reads the start value's
  // primal, so only the division form needs it.
  if (!isLoopyReduction)
    return false;

  SmallVector<BasicBlock *, 1> Latches;
  L->getLoopLatches(Latches);
  for (auto Latch : Latches) {
    if (userInst != P0->getIncomingValueForBlock(Latch)) {
      return false;
    }
  }
  SmallVector<BasicBlock *, 2> exitBlocks;
  L->getExitBlocks(exitBlocks);
  if (exitBlocks.size() != 1)
    return false;
  // The reverse pass only takes the reduction rewrite, and so only reads the
  // start value, when the division's intermediate values have no active use
  // inside the loop.
  if (!gutils->onlyActiveUseInLoopIsPHI(userInst, P0))
    return false;

  return true;
}

bool isBackedgeOfNonRecomputableLoopPHI(const GradientUtils *gutils,
                                        const llvm::Instruction *user,
                                        const llvm::Value *val) {
  auto P = dyn_cast<PHINode>(user);
  auto I = dyn_cast<Instruction>(val);
  if (!P || !I)
    return false;
  auto L = gutils->OrigLI->getLoopFor(P->getParent());
  if (!L || L->getHeader() != P->getParent() || !L->contains(I))
    return false;
  return !gutils->legalRecompute(P, ValueToValueMapTy(), nullptr);
}

void pushLoopyPHIPreheader(const GradientUtils *gutils, llvm::Value *V,
                           llvm::SetVector<llvm::Value *> &Intermediates,
                           std::deque<llvm::Value *> &todo) {
  using namespace llvm;
  if (auto P0 = dyn_cast<PHINode>(V)) {
    if (!gutils->OrigLI)
      return;
    auto L = gutils->OrigLI->getLoopFor(P0->getParent());
    if (!L || L->getHeader() != P0->getParent())
      return;
    BasicBlock *preheader = L->getLoopPreheader();
    if (!preheader)
      return;
    Value *Pstart = P0->getIncomingValueForBlock(preheader);
    if (!Pstart)
      return;
    SmallVector<const Instruction *, 4> activeUses;
    for (auto u : P0->users()) {
      if (auto I = dyn_cast<Instruction>(u)) {
        if (!gutils->isConstantInstruction(const_cast<Instruction *>(I))) {
          activeUses.push_back(I);
        }
      }
    }
    if (activeUses.size() != 1)
      return;
    const Instruction *userInst = activeUses[0];
    bool isLoopyReduction = false;
    if (auto BO = dyn_cast<BinaryOperator>(userInst)) {
      if (BO->getOpcode() == Instruction::FDiv && BO->getOperand(0) == P0 &&
          !gutils->isConstantValue(const_cast<BinaryOperator *>(BO))) {
        isLoopyReduction = true;
      }
    }
    if (!isLoopyReduction)
      return;

    SmallVector<BasicBlock *, 1> Latches;
    L->getLoopLatches(Latches);
    for (auto Latch : Latches) {
      if (userInst != P0->getIncomingValueForBlock(Latch)) {
        return;
      }
    }
    SmallVector<BasicBlock *, 2> exitBlocks;
    L->getExitBlocks(exitBlocks);
    if (exitBlocks.size() != 1)
      return;
    if (!gutils->onlyActiveUseInLoopIsPHI(userInst, P0))
      return;

    while (Pstart) {
      // Constants and arguments are always available in the reverse pass, and
      // thus need not be added to the recompute graph (which only contains
      // instructions).
      if (!isa<Instruction>(Pstart))
        break;
      Intermediates.insert(Pstart);
      todo.push_back(Pstart);
      if (auto phi = dyn_cast<PHINode>(Pstart)) {
        if (phi->getNumIncomingValues() == 1)
          Pstart = phi->getIncomingValue(0);
        else
          break;
      } else
        break;
    }
  }
}

bool is_blas_return_needed_in_reverse(const GradientUtils *gutils,
                                      const CallInst *CI, DerivativeMode mode) {
  // Forward mode keeps no value for later.
  if (mode == DerivativeMode::ForwardMode ||
      mode == DerivativeMode::ForwardModeError)
    return false;
  if (CI->getType()->isVoidTy())
    return false;
  auto blasMetaData =
      extractBLAS(getFuncNameFromCall(const_cast<CallInst *>(CI)));
  if (!blasMetaData)
    return false;
  if (gutils->isConstantInstruction(const_cast<CallInst *>(CI)))
    return false;
  BlasInfo blas = *blasMetaData;
#define BLAS_RETURN_DIFF_USE
#include "BlasDiffUse.inc"
#undef BLAS_RETURN_DIFF_USE
  return false;
}

} // namespace DifferentialUseAnalysis
