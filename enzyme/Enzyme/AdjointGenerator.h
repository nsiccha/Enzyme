//===- AdjointGenerator.h - Implementation of Adjoint's of instructions --===//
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
// This file contains an instruction visitor AdjointGenerator that generates
// the corresponding augmented forward pass code, and adjoints for all
// LLVM instructions.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_ADJOINT_GENERATOR_H
#define ENZYME_ADJOINT_GENERATOR_H

#include <map>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/IntrinsicsX86.h"
#include "llvm/IR/Value.h"
#include "llvm/Support/KnownBits.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"

#include "DiffeGradientUtils.h"
#include "DifferentialUseAnalysis.h"
#include "EnzymeLogic.h"
#include "FunctionUtils.h"
#include "GradientUtils.h"
#include "LibraryFuncs.h"
#include "TraceUtils.h"
#include "TypeAnalysis/TBAA.h"
#include "VTableShadows.h"

#define DEBUG_TYPE "enzyme"

struct MaskFloatLanes {
  llvm::IRBuilder<> &Builder;
  llvm::ConstantInt *Mask;

  llvm::Value *operator()(llvm::Value *D) const {
    return Builder.CreateAnd(D, Mask);
  }
};

// Helper instruction visitor that generates adjoints
class AdjointGenerator : public llvm::InstVisitor<AdjointGenerator> {
private:
  // Type of code being generated (forward, reverse, or both)
  const DerivativeMode Mode;

  GradientUtils *const gutils;
  llvm::ArrayRef<DIFFE_TYPE> constant_args;
  DIFFE_TYPE retType;
  TypeResults &TR = gutils->TR;
  std::function<unsigned(llvm::Instruction *, CacheType, llvm::IRBuilder<> &)>
      getIndex;
  const CallOverwriteMap overwritten_args_map;
  const AugmentedReturn *augmentedReturn;
  const std::map<llvm::ReturnInst *, llvm::StoreInst *> *replacedReturns;

  const llvm::SmallPtrSetImpl<const llvm::Value *> &unnecessaryValues;
  const llvm::SmallPtrSetImpl<const llvm::Instruction *>
      &unnecessaryInstructions;
  const llvm::SmallPtrSetImpl<const llvm::Instruction *> &unnecessaryStores;
  const llvm::SmallPtrSetImpl<llvm::BasicBlock *> &oldUnreachable;

  // Cache unit-stride element types once per base, not once per unrolled lane.
  llvm::DenseMap<llvm::Value *, llvm::SmallPtrSet<llvm::Type *, 2>>
      unitStrideElements;

public:
  AdjointGenerator(
      DerivativeMode Mode, GradientUtils *gutils,
      llvm::ArrayRef<DIFFE_TYPE> constant_args, DIFFE_TYPE retType,
      std::function<unsigned(llvm::Instruction *, CacheType,
                             llvm::IRBuilder<> &)>
          getIndex,
      const CallOverwriteMap overwritten_args_map,
      const AugmentedReturn *augmentedReturn,
      const std::map<llvm::ReturnInst *, llvm::StoreInst *> *replacedReturns,
      const llvm::SmallPtrSetImpl<const llvm::Value *> &unnecessaryValues,
      const llvm::SmallPtrSetImpl<const llvm::Instruction *>
          &unnecessaryInstructions,
      const llvm::SmallPtrSetImpl<const llvm::Instruction *> &unnecessaryStores,
      const llvm::SmallPtrSetImpl<llvm::BasicBlock *> &oldUnreachable)
      : Mode(Mode), gutils(gutils), constant_args(constant_args),
        retType(retType), getIndex(getIndex),
        overwritten_args_map(overwritten_args_map),
        augmentedReturn(augmentedReturn), replacedReturns(replacedReturns),
        unnecessaryValues(unnecessaryValues),
        unnecessaryInstructions(unnecessaryInstructions),
        unnecessaryStores(unnecessaryStores), oldUnreachable(oldUnreachable) {
    using namespace llvm;

    assert(TR.getFunction() == gutils->oldFunc);
    for (auto &pair : TR.analyzer->analysis) {
      if (auto in = dyn_cast<Instruction>(pair.first)) {
        if (in->getParent()->getParent() != gutils->oldFunc) {
          llvm::errs() << "inf: " << *in->getParent()->getParent() << "\n";
          llvm::errs() << "gutils->oldFunc: " << *gutils->oldFunc << "\n";
          llvm::errs() << "in: " << *in << "\n";
        }
        assert(in->getParent()->getParent() == gutils->oldFunc);
      }
    }
  }

  void eraseIfUnused(llvm::Instruction &I, bool erase = true,
                     bool check = true) {
    using namespace llvm;

    bool used =
        unnecessaryInstructions.find(&I) == unnecessaryInstructions.end();
    if (!used) {
      // if decided to cache a value, preserve it here for later
      // replacement in EnzymeLogic
      auto found = gutils->knownRecomputeHeuristic.find(&I);
      if (found != gutils->knownRecomputeHeuristic.end() && !found->second)
        used = true;
    }
    auto iload = gutils->getNewFromOriginal((llvm::Value *)&I);
    if (used && check)
      return;

    if (auto newi = dyn_cast<Instruction>(iload))
      gutils->eraseWithPlaceholder(newi, &I, "_replacementA", erase);
  }

  /// Results of forwardReplayReadsRematerialization.
  std::map<const llvm::Value *, bool> forwardReplayReads;

  /// The reverse function of split mode (ReverseModeGradient) begins by
  /// replaying a skeleton of the forward pass: its control flow, the stores
  /// into allocations rematerialized there, and whatever these are computed
  /// from. That replay is what fills any cache which the reverse function makes
  /// for itself rather than reading from the tape: which predecessor a block
  /// was entered from (see GradientUtils::branchToCorrespondingTarget), or a
  /// value the reverse pass cannot recompute (see GradientUtils::lookupM).
  ///
  /// A store into an allocation which is rematerialized in a loop is run again
  /// upon entering that loop in the reverse pass, which makes the store in the
  /// replay redundant, unless the replay itself loads from the allocation.
  /// Likewise, an allocation within that loop is made again there, and has no
  /// purpose in the replay unless the replay uses its address, such as to test
  /// the type of a Julia object. That address must then be the one of an
  /// initialized allocation, also where nothing in the replay loads from it:
  /// the garbage collector reads the fields of any Julia object that is in use.
  /// Return whether the replay does either, namely whether a value loaded from
  /// the rematerializable allocation `alloc`, or computed from its address,
  /// reaches, without being read from the tape instead:
  ///   * the condition of a branch or switch preserved in the replay,
  ///   * a phi preserved in the replay, which the reverse pass caches from
  ///     there if it cannot tell the predecessor it was entered from,
  ///   * a store preserved in the replay to rematerialize an allocation, or
  ///   * the size of an allocation.
  /// Which caches the reverse function makes for itself is only decided while
  /// generating it, so this assumes that any such branch or phi is used.
  bool forwardReplayReadsRematerialization(
      const llvm::Value *alloc, const GradientUtils::Rematerializer &rmat) {
    using namespace llvm;
    auto cached = forwardReplayReads.find(alloc);
    if (cached != forwardReplayReads.end())
      return cached->second;

    // Whether I is neither erased from the replay, nor read from the tape.
    auto computedInReplay = [&](const Instruction *I) {
      if (oldUnreachable.count(const_cast<BasicBlock *>(I->getParent())))
        return false;
      if (unnecessaryInstructions.count(I))
        return false;
      auto krc = gutils->knownRecomputeHeuristic.find(I);
      return krc == gutils->knownRecomputeHeuristic.end() || krc->second;
    };

    SmallVector<const Instruction *, 8> todo;
    SmallPtrSet<const Instruction *, 8> seen;
    for (auto LI : rmat.loads)
      todo.push_back(LI);
    for (auto &LC : rmat.loadLikeCalls)
      todo.push_back(LC.loadCall);

    bool res = false;

    // The uses of the address, other than to access the memory it points to.
    SmallVector<const Instruction *, 4> addresses;
    SmallPtrSet<const Instruction *, 4> seenAddresses;
    if (auto I = dyn_cast<Instruction>(alloc))
      addresses.push_back(I);
    while (!addresses.empty() && !res) {
      auto cur = addresses.pop_back_val();
      if (!seenAddresses.insert(cur).second)
        continue;
      for (auto U : cur->users()) {
        auto I = dyn_cast<Instruction>(U);
        if (!I || !computedInReplay(I))
          continue;
        if (isa<PHINode>(I)) {
          res = true;
          break;
        }
        if (isPointerArithmeticInst(I))
          addresses.push_back(I);
        else if (!I->mayReadOrWriteMemory())
          todo.push_back(I);
      }
    }

    while (!todo.empty() && !res) {
      auto cur = todo.pop_back_val();
      if (!seen.insert(cur).second)
        continue;
      if (!computedInReplay(cur))
        continue;
      for (auto U : cur->users()) {
        auto I = dyn_cast<Instruction>(U);
        if (!I || unnecessaryInstructions.count(I))
          continue;
        if (isAnyBranch(I) || isa<SwitchInst>(I) || isa<AllocaInst>(I) ||
            isAllocationCall(I, gutils->TLI) ||
            (isa<PHINode>(I) && computedInReplay(I))) {
          res = true;
          break;
        }
        if (I->mayWriteToMemory()) {
          for (const auto &pair : gutils->rematerializableAllocations)
            if (gutils->allocationsToBeRematerialized.count(pair.first) &&
                pair.second.stores.count(I)) {
              res = true;
              break;
            }
          if (res)
            break;
          continue;
        }
        todo.push_back(I);
      }
    }
    return forwardReplayReads[alloc] = res;
  }

  /// Whether the rematerializable allocation `alloc` is within a loop, and is
  /// therefore created anew by the reverse pass each time it enters the loop
  /// to rematerialize it.
  bool isAllocatedInLoop(const llvm::Value *alloc) {
    auto AI = llvm::dyn_cast<llvm::Instruction>(alloc);
    return AI && gutils->OrigLI->getLoopFor(AI->getParent());
  }

  /// Whether the rematerializable allocation `alloc`, and the stores into it,
  /// must exist in the replay of the forward pass done by the reverse function
  /// of split mode, in addition to its rematerialization in a loop of the
  /// reverse pass, since that replay loads from it (see
  /// forwardReplayReadsRematerialization).
  bool isRematerializationUsedInForwardReplay(const llvm::Value *alloc) {
    if (Mode != DerivativeMode::ReverseModeGradient)
      return false;
    auto found = gutils->rematerializableAllocations.find(
        const_cast<llvm::Value *>(alloc));
    if (found == gutils->rematerializableAllocations.end())
      return false;
    return forwardReplayReadsRematerialization(alloc, found->second);
  }

  /// Whether the store-like instruction I, which writes to an allocation being
  /// rematerialized, has no purpose within the reverse function of split mode
  /// and can thus be erased regardless of whether its value was deemed needed.
  /// This is the case if the reverse pass runs the store again upon entering
  /// the loop it rematerializes the allocation in, and nothing in the replay of
  /// the forward pass loads what was stored.
  bool isRematerializedStoreUnusedInForwardReplay(
      llvm::Instruction &I, const llvm::Value *alloc,
      const GradientUtils::Rematerializer &rmat) {
    assert(Mode == DerivativeMode::ReverseModeGradient &&
           "only the split reverse function replays the forward pass");
    assert(rmat.stores.count(&I) &&
           "instruction does not store into the allocation");
    // Not rematerialized in a loop, this store is the rematerialization.
    if (!rmat.LI)
      return false;
    return !isRematerializationUsedInForwardReplay(alloc);
  }

  /// Which pass(es) emit the shadow counterpart of the store-like
  /// instruction I into the duplicated memory at orig_ptr: the augmented
  /// primal (forwardsShadow) and/or the reverse pass (backwardsShadow, for
  /// shadow allocations only materialized there), and neither of them for
  /// shadow arguments that must not be written.
  void shadowStoreSchedule(llvm::Instruction &I, llvm::Value *orig_ptr,
                           bool &forwardsShadow, bool &backwardsShadow) {
    backwardsShadow = false;
    forwardsShadow = true;
    for (const auto &pair : gutils->backwardsOnlyShadows) {
      if (pair.second.stores.count(&I)) {
        backwardsShadow = true;
        forwardsShadow = pair.second.primalInitialize;
        if (auto inst = llvm::dyn_cast<llvm::Instruction>(pair.first))
          if (!forwardsShadow && pair.second.LI &&
              pair.second.LI->contains(inst->getParent()))
            backwardsShadow = false;
      }
    }

    if (auto arg = llvm::dyn_cast<llvm::Argument>(getBaseObject(orig_ptr))) {
      unsigned argNo = arg->getArgNo();
      if (argNo < gutils->nowrite_shadows.size() &&
          gutils->nowrite_shadows[argNo]) {
        forwardsShadow = false;
        backwardsShadow = false;
      }
    }
  }

  /// Resolve the shadow placeholder of the active instruction I in a pass
  /// which does not otherwise compute its shadow, replacing it by the given
  /// value (a zero shadow if null).
  void resolveShadowPlaceholder(llvm::Instruction &I,
                                llvm::Value *shadow = nullptr) {
    using namespace llvm;
    auto ifound = gutils->invertedPointers.find(&I);
    if (ifound == gutils->invertedPointers.end())
      return;
    if (!shadow)
      shadow = Constant::getNullValue(gutils->getShadowType(I.getType()));
    auto placeholder = cast<PHINode>(&*ifound->second);
    gutils->invertedPointers.erase(ifound);
    gutils->replaceAWithB(placeholder, shadow);
    gutils->erase(placeholder);
    gutils->invertedPointers.insert(
        std::make_pair((const Value *)&I, InvertedPointerVH(gutils, shadow)));
  }

  /// The ordering with which the reverse pass may read a location that the
  /// primal modified atomically with the given ordering.
  static llvm::AtomicOrdering reverseLoadOrdering(llvm::AtomicOrdering order) {
    if (order == llvm::AtomicOrdering::Release)
      return llvm::AtomicOrdering::Monotonic;
    if (order == llvm::AtomicOrdering::AcquireRelease)
      return llvm::AtomicOrdering::Acquire;
    return order;
  }

  /// Legal ordering for an atomic store corresponding to an atomic RMW with
  /// ordering `order`.
  static llvm::AtomicOrdering forwardStoreOrdering(llvm::AtomicOrdering order) {
    if (order == llvm::AtomicOrdering::Acquire)
      return llvm::AtomicOrdering::Monotonic;
    if (order == llvm::AtomicOrdering::AcquireRelease)
      return llvm::AtomicOrdering::Release;
    return order;
  }

  /// Reverse-mode adjoint of the value operand val of an atomic modification
  /// new = old + val (negate == false) or new = old - val (negate == true) of
  /// the active location ptr by the instruction I, whose result is inactive:
  /// the adjoint of val is (the negation of) the contents of the shadow
  /// location, read as loadTy (holding the bits of the floating point type
  /// FT) with the ordering downgraded for the reverse pass.
  void addAtomicRMWValueAdjoint(llvm::Instruction &I, llvm::Value *ptr,
                                llvm::Value *val, llvm::Type *loadTy,
                                llvm::Type *FT, bool negate, llvm::Align align,
                                llvm::AtomicOrdering order,
                                llvm::SyncScope::ID ssid, bool isVolatile) {
    using namespace llvm;
    assert(!gutils->isConstantValue(ptr));
    IRBuilder<> Builder2(&I);
    getReverseBuilder(Builder2);
    Value *ip = gutils->invertPointerM(ptr, Builder2);
    ip = lookup(ip, Builder2);
    order = reverseLoadOrdering(order);

    auto rule = [&](Value *ip) -> Value * {
      LoadInst *dif1 = Builder2.CreateLoad(loadTy, ip, isVolatile);
      dif1->setAlignment(align);
      dif1->setOrdering(order);
      dif1->setSyncScopeID(ssid);
      Value *res = dif1;
      if (negate) {
        res = Builder2.CreateBitCast(res, FT);
        res = Builder2.CreateFNeg(res);
      }
      return Builder2.CreateBitCast(res, val->getType());
    };
    Value *diff = applyChainRule(val->getType(), Builder2, rule, ip);

    addToDiffe(val, diff, Builder2, FT->getScalarType());
  }

  llvm::Value *MPI_TYPE_SIZE(llvm::Value *DT, llvm::IRBuilder<> &B,
                             llvm::Type *intType, llvm::Function *caller) {
    using namespace llvm;

    // Fortran ABI ("mpi_type_size_"): all arguments are passed by reference
    // and the call takes an extra trailing `ierr` argument.
    if (isFortranMPICall(caller->getName())) {
      Type *i32 = Type::getInt32Ty(DT->getContext());
      Type *pargs[] = {getInt8PtrTy(DT->getContext()), getUnqual(i32),
                       getUnqual(i32)};
      auto FT =
          FunctionType::get(Type::getVoidTy(DT->getContext()), pargs, false);
      IRBuilder<> AllocaBuilder(gutils->inversionAllocs);
      auto alloc = AllocaBuilder.CreateAlloca(i32);
      auto ierr = AllocaBuilder.CreateAlloca(i32);
      llvm::Value *args[] = {DT, alloc, ierr};
      if (DT->getType() != pargs[0])
        args[0] = B.CreateBitCast(args[0], pargs[0]);
      B.CreateCall(
          B.GetInsertBlock()->getParent()->getParent()->getOrInsertFunction(
              getRenamedPerCallingConv(caller->getName(), "MPI_Type_size"), FT),
          args);
      return B.CreateLoad(i32, alloc);
    }

    if (DT->getType()->isIntegerTy())
      DT = B.CreateIntToPtr(DT, getInt8PtrTy(DT->getContext()));

    if (Constant *C = dyn_cast<Constant>(DT)) {
      while (ConstantExpr *CE = dyn_cast<ConstantExpr>(C)) {
        C = CE->getOperand(0);
      }
      if (auto GV = dyn_cast<GlobalVariable>(C)) {
        if (GV->getName() == "ompi_mpi_double") {
          return ConstantInt::get(intType, 8, false);
        } else if (GV->getName() == "ompi_mpi_float") {
          return ConstantInt::get(intType, 4, false);
        }
      }
    }
    Type *pargs[] = {getInt8PtrTy(DT->getContext()), getUnqual(intType)};
    auto FT = FunctionType::get(intType, pargs, false);
    auto alloc = IRBuilder<>(gutils->inversionAllocs).CreateAlloca(intType);
    llvm::Value *args[] = {DT, alloc};
    if (DT->getType() != pargs[0])
      args[0] = B.CreateBitCast(args[0], pargs[0]);
    AttributeList AL;
    AL = AL.addParamAttribute(DT->getContext(), 0,
                              Attribute::AttrKind::ReadOnly);
    AL = addFunctionNoCapture(DT->getContext(), AL, 0);
    AL =
        AL.addParamAttribute(DT->getContext(), 0, Attribute::AttrKind::NoAlias);
    AL =
        AL.addParamAttribute(DT->getContext(), 0, Attribute::AttrKind::NonNull);
    AL = AL.addParamAttribute(DT->getContext(), 1,
                              Attribute::AttrKind::WriteOnly);
    AL = addFunctionNoCapture(DT->getContext(), AL, 1);
    AL =
        AL.addParamAttribute(DT->getContext(), 1, Attribute::AttrKind::NoAlias);
    AL =
        AL.addParamAttribute(DT->getContext(), 1, Attribute::AttrKind::NonNull);
    AL = AL.addAttributeAtIndex(DT->getContext(), AttributeList::FunctionIndex,
                                Attribute::AttrKind::NoUnwind);
    AL = AL.addAttributeAtIndex(DT->getContext(), AttributeList::FunctionIndex,
                                Attribute::AttrKind::NoFree);
    AL = AL.addAttributeAtIndex(DT->getContext(), AttributeList::FunctionIndex,
                                Attribute::AttrKind::NoSync);
    AL = AL.addAttributeAtIndex(DT->getContext(), AttributeList::FunctionIndex,
                                Attribute::AttrKind::WillReturn);
    auto CI = B.CreateCall(
        B.GetInsertBlock()->getParent()->getParent()->getOrInsertFunction(
            getRenamedPerCallingConv(caller->getName(), "MPI_Type_size"), FT,
            AL),
        args);
#if LLVM_VERSION_MAJOR >= 16
    CI->setOnlyAccessesArgMemory();
#else
    CI->addAttributeAtIndex(AttributeList::FunctionIndex,
                            Attribute::ArgMemOnly);
#endif
    return B.CreateLoad(intType, alloc);
  }

  // To be double-checked against the functionality needed and the respective
  // implementation in Adjoint-MPI
  llvm::Value *MPI_COMM_RANK(llvm::Value *comm, llvm::IRBuilder<> &B,
                             llvm::Type *rankTy, llvm::Function *caller) {
    using namespace llvm;

    // Fortran ABI ("mpi_comm_rank_"): all arguments are passed by reference
    // and the call takes an extra trailing `ierr` argument.
    if (isFortranMPICall(caller->getName())) {
      Type *i32 = Type::getInt32Ty(comm->getContext());
      Type *pargs[] = {getInt8PtrTy(comm->getContext()), getUnqual(i32),
                       getUnqual(i32)};
      auto FT =
          FunctionType::get(Type::getVoidTy(comm->getContext()), pargs, false);
      IRBuilder<> AllocaBuilder(gutils->inversionAllocs);
      auto alloc = AllocaBuilder.CreateAlloca(i32);
      auto ierr = AllocaBuilder.CreateAlloca(i32);
      llvm::Value *args[] = {comm, alloc, ierr};
      if (comm->getType() != pargs[0])
        args[0] = B.CreateBitCast(args[0], pargs[0]);
      B.CreateCall(
          B.GetInsertBlock()->getParent()->getParent()->getOrInsertFunction(
              getRenamedPerCallingConv(caller->getName(), "MPI_Comm_rank"), FT),
          args);
      return B.CreateLoad(i32, alloc);
    }

    Type *pargs[] = {comm->getType(), getUnqual(rankTy)};
    auto FT = FunctionType::get(rankTy, pargs, false);
    auto &context = comm->getContext();
    auto alloc = IRBuilder<>(gutils->inversionAllocs).CreateAlloca(rankTy);
    AttributeList AL;
    AL = AL.addParamAttribute(context, 0, Attribute::AttrKind::ReadOnly);
    AL = addFunctionNoCapture(context, AL, 0);
    AL = AL.addParamAttribute(context, 0, Attribute::AttrKind::NoAlias);
    AL = AL.addParamAttribute(context, 0, Attribute::AttrKind::NonNull);
    AL = AL.addParamAttribute(context, 1, Attribute::AttrKind::WriteOnly);
    AL = addFunctionNoCapture(context, AL, 1);
    AL = AL.addParamAttribute(context, 1, Attribute::AttrKind::NoAlias);
    AL = AL.addParamAttribute(context, 1, Attribute::AttrKind::NonNull);
    AL = AL.addAttributeAtIndex(context, AttributeList::FunctionIndex,
                                Attribute::AttrKind::NoUnwind);
    AL = AL.addAttributeAtIndex(context, AttributeList::FunctionIndex,
                                Attribute::AttrKind::NoFree);
    AL = AL.addAttributeAtIndex(context, AttributeList::FunctionIndex,
                                Attribute::AttrKind::NoSync);
    AL = AL.addAttributeAtIndex(context, AttributeList::FunctionIndex,
                                Attribute::AttrKind::WillReturn);
    llvm::Value *args[] = {comm, alloc};
    B.CreateCall(
        B.GetInsertBlock()->getParent()->getParent()->getOrInsertFunction(
            getRenamedPerCallingConv(caller->getName(), "MPI_Comm_rank"), FT,
            AL),
        args);
    return B.CreateLoad(rankTy, alloc);
  }

  llvm::Value *MPI_COMM_SIZE(llvm::Value *comm, llvm::IRBuilder<> &B,
                             llvm::Type *rankTy, llvm::Function *caller) {
    using namespace llvm;

    // Fortran ABI ("mpi_comm_size_"): all arguments are passed by reference
    // and the call takes an extra trailing `ierr` argument.
    if (isFortranMPICall(caller->getName())) {
      Type *i32 = Type::getInt32Ty(comm->getContext());
      Type *pargs[] = {getInt8PtrTy(comm->getContext()), getUnqual(i32),
                       getUnqual(i32)};
      auto FT =
          FunctionType::get(Type::getVoidTy(comm->getContext()), pargs, false);
      IRBuilder<> AllocaBuilder(gutils->inversionAllocs);
      auto alloc = AllocaBuilder.CreateAlloca(i32);
      auto ierr = AllocaBuilder.CreateAlloca(i32);
      llvm::Value *args[] = {comm, alloc, ierr};
      if (comm->getType() != pargs[0])
        args[0] = B.CreateBitCast(args[0], pargs[0]);
      B.CreateCall(
          B.GetInsertBlock()->getParent()->getParent()->getOrInsertFunction(
              getRenamedPerCallingConv(caller->getName(), "MPI_Comm_size"), FT),
          args);
      return B.CreateLoad(i32, alloc);
    }

    Type *pargs[] = {comm->getType(), getUnqual(rankTy)};
    auto FT = FunctionType::get(rankTy, pargs, false);
    auto &context = comm->getContext();
    auto alloc = IRBuilder<>(gutils->inversionAllocs).CreateAlloca(rankTy);
    AttributeList AL;
    AL = AL.addParamAttribute(context, 0, Attribute::AttrKind::ReadOnly);
    AL = addFunctionNoCapture(context, AL, 0);
    AL = AL.addParamAttribute(context, 0, Attribute::AttrKind::NoAlias);
    AL = AL.addParamAttribute(context, 0, Attribute::AttrKind::NonNull);
    AL = AL.addParamAttribute(context, 1, Attribute::AttrKind::WriteOnly);
    AL = addFunctionNoCapture(context, AL, 1);
    AL = AL.addParamAttribute(context, 1, Attribute::AttrKind::NoAlias);
    AL = AL.addParamAttribute(context, 1, Attribute::AttrKind::NonNull);
    AL = AL.addAttributeAtIndex(context, AttributeList::FunctionIndex,
                                Attribute::AttrKind::NoUnwind);
    AL = AL.addAttributeAtIndex(context, AttributeList::FunctionIndex,
                                Attribute::AttrKind::NoFree);
    AL = AL.addAttributeAtIndex(context, AttributeList::FunctionIndex,
                                Attribute::AttrKind::NoSync);
    AL = AL.addAttributeAtIndex(context, AttributeList::FunctionIndex,
                                Attribute::AttrKind::WillReturn);
    llvm::Value *args[] = {comm, alloc};
    B.CreateCall(
        B.GetInsertBlock()->getParent()->getParent()->getOrInsertFunction(
            getRenamedPerCallingConv(caller->getName(), "MPI_Comm_size"), FT,
            AL),
        args);
    return B.CreateLoad(rankTy, alloc);
  }

  void visitInstruction(llvm::Instruction &inst) {
    using namespace llvm;

    // TODO explicitly handle all instructions rather than using the catch all
    // below

    switch (inst.getOpcode()) {
#include "InstructionDerivatives.inc"
    default:
      break;
    }

    if (gutils->isConstantInstruction(&inst) &&
        gutils->isConstantValue(&inst)) {
      if (Mode == DerivativeMode::ReverseModePrimal)
        return;
      eraseIfUnused(inst);
      return;
    }

    std::string s;
    llvm::raw_string_ostream ss(s);
    ss << "in Mode: " << to_string(Mode) << "\n";
    ss << "cannot handle unknown instruction\n" << inst;
    IRBuilder<> Builder2(&inst);
    getForwardBuilder(Builder2);
    Value *rval = EmitNoDerivativeError(ss.str(), inst, gutils, Builder2);
    if (!gutils->isConstantValue(&inst)) {
      if (Mode == DerivativeMode::ForwardMode ||
          Mode == DerivativeMode::ForwardModeError ||
          Mode == DerivativeMode::ForwardModeSplit) {
        if (!rval)
          rval = Constant::getNullValue(gutils->getShadowType(inst.getType()));
        setDiffe(&inst, rval, Builder2);
      } else {
        resolveShadowPlaceholder(inst, rval);
      }
    }
    if (Mode != DerivativeMode::ReverseModePrimal)
      eraseIfUnused(inst);
    return;
  }

  // Common function for falling back to the implementation
  // of dual propagation, as available in invertPointerM.
  void forwardModeInvertedPointerFallback(llvm::Instruction &I) {
    using namespace llvm;

    if (gutils->isConstantValue(&I)) {
      // A constant value may have a shadow cached by invertPointerM. It is a
      // real shadow, not a placeholder, so leave it for reuse.
      return;
    }

    auto found = gutils->invertedPointers.find(&I);
    assert(found != gutils->invertedPointers.end());
    auto placeholder = cast<PHINode>(&*found->second);
    gutils->invertedPointers.erase(found);

    if (!DifferentialUseAnalysis::is_value_needed_in_reverse<QueryType::Shadow>(
            gutils, &I, Mode, oldUnreachable)) {
      gutils->erase(placeholder);
      return;
    }

    IRBuilder<> Builder2(&I);
    getForwardBuilder(Builder2);

    auto toset = gutils->invertPointerM(&I, Builder2);

    assert(toset != placeholder);

    gutils->replaceAWithB(placeholder, toset);
    placeholder->replaceAllUsesWith(toset);
    gutils->erase(placeholder);
    gutils->invertedPointers.insert(
        std::make_pair((const Value *)&I, InvertedPointerVH(gutils, toset)));
    return;
  }

  void visitAllocaInst(llvm::AllocaInst &I) {
    // If the contents of this allocation are only valid for an iteration of
    // a loop which does not contain the allocation, preserving the stack
    // allocation is insufficient, and we must cache the contents for each
    // iteration. Note that in practice this will only occur in combined mode,
    // as stack allocations are otherwise upgraded to heap allocations (and
    // handled there).
    {
      llvm::IRBuilder<> BuilderZ(gutils->getNewFromOriginal(&I));
      cacheWholeAllocationInLoop(I, BuilderZ);
    }
    eraseIfUnused(I);
    switch (Mode) {
    case DerivativeMode::ForwardModeSplit:
    case DerivativeMode::ForwardMode:
    case DerivativeMode::ForwardModeError: {
      forwardModeInvertedPointerFallback(I);
      return;
    }
    default:
      return;
    }
  }

  /// If the allocation I must be cached in its entirety, but its contents are
  /// only valid for an iteration of a loop which does not contain I (see
  /// GradientUtils::getWholeAllocationCacheLoop), cache the contents of the
  /// allocation for each iteration of that loop.
  void cacheWholeAllocationInLoop(llvm::Instruction &I,
                                  llvm::IRBuilder<> &BuilderZ) {
    if (Mode != DerivativeMode::ReverseModeCombined &&
        Mode != DerivativeMode::ReverseModePrimal &&
        Mode != DerivativeMode::ReverseModeGradient)
      return;
    auto L = gutils->getWholeAllocationCacheLoop(&I);
    if (!L)
      return;
    int idx = -1;
    if (Mode != DerivativeMode::ReverseModeCombined)
      idx = getIndex(&I, CacheType::Tape, BuilderZ);
    gutils->cacheWholeAllocationInLoop(&I, L, idx);
  }

  void visitICmpInst(llvm::ICmpInst &I) { eraseIfUnused(I); }

  void visitFCmpInst(llvm::FCmpInst &I) { eraseIfUnused(I); }

  // Whether a later call may resize the Julia array whose header li loads
  // from. On Julia 1.10 an array's data pointer lives in its header, and
  // jl_array_grow_end and the other resizes (isJuliaArrayResize) may move the
  // array to new storage and write the new address there. The primal's data
  // can be reread from the new storage, which holds the same values, but the
  // reverse pass of what ran before the resize must add its adjoints into the
  // shadow storage that li read.
  //
  // A later call of a function that may resize an array counts as a resize
  // when it may write the header li reads: Julia often leaves a push! loop in
  // a function of its own, and that function moves the array just the same.
  // The reverse function of split mode runs that function's reverse, which
  // puts the shadow back on the storage li read and frees the storage the
  // shadow was moved to, before the reverse of what came before the call.
  //
  // A call on a path that cannot return, such as the one that builds the
  // message of a bounds or dimension error, does not count: no reverse pass
  // runs after it.
  bool isJuliaArrayResizedAfter(llvm::Instruction &li) {
    auto obj = getBaseObject(li.getOperand(0));
    auto header = llvm::MemoryLocation::getBeforeOrAfter(li.getOperand(0));
    bool resized = false;
    allFollowersOf(&li, [&](llvm::Instruction *inst2) {
      auto CB = llvm::dyn_cast<llvm::CallBase>(inst2);
      if (!CB || gutils->notForAnalysis.count(CB->getParent()))
        return false;
      if (CB->arg_size() > 0 && isJuliaArrayResize(getFuncNameFromCall(CB))) {
        auto array = getBaseObject(CB->getArgOperand(0));
        if (array == obj || !gutils->OrigAA->isNoAlias(
                                llvm::MemoryLocation::getBeforeOrAfter(array),
                                llvm::MemoryLocation::getBeforeOrAfter(obj))) {
          resized = true;
          return true;
        }
        return false;
      }
      if (llvm::isModSet(gutils->OrigAA->getModRefInfo(CB, header)) &&
          mayReachJuliaArrayResize(CB)) {
        resized = true;
        return true;
      }
      return false;
    });
    return resized;
  }

  // Functions with a body, by whether a call of them may resize a Julia array
  // (mayReachJuliaArrayResize).
  std::map<llvm::Function *, bool> juliaArrayResizers;

  // Whether a runtime function that takes its arguments as an array
  // (julia.call) may run code that no body shows. The builtin functions
  // jl_f_* do not, except for those that call another function.
  static bool mayRunJuliaCode(llvm::StringRef name) {
    if (startsWith(name, "ijl_"))
      name = name.substr(1);
    if (!startsWith(name, "jl_f_"))
      return true;
    return name.contains("apply_iterate") || name.contains("call") ||
           name.contains("invoke") || name.contains("modify") ||
           name.contains("finalizer") || name.contains("opaque_closure");
  }

  // Whether a call that is not itself a resize may resize a Julia array: it
  // reaches a resize through the bodies of the functions it calls, or it runs
  // code no body shows. That is an indirect call, or a call of an external
  // function that may write memory and is none of the allocators, write
  // barriers and other runtime helpers below. Julia's dynamic dispatch
  // (ijl_apply_generic, ijl_invoke) is such a call and may run a push!. Calls
  // in blocks of those bodies that cannot reach a return do not count.
  bool mayReachJuliaArrayResize(llvm::CallBase *CB) {
    using namespace llvm;
    SmallVector<Function *, 4> todo;
    SmallPtrSet<Function *, 4> seen;
    // Whether call itself may resize an array, else queue the body it runs.
    auto resizes = [&](CallBase *call) -> bool {
      if (call->onlyReadsMemory() || call->doesNotReturn())
        return false;
      auto F = getFunctionFromCall(call);
      if (!F)
        return true;
      auto name = getFuncNameFromCall(call);
      if (isJuliaArrayResize(name))
        return true;
      if (F->isIntrinsic() || F->onlyReadsMemory() || F->doesNotReturn())
        return false;
      if (name == "julia.call" || name == "julia.call2") {
        // Its first argument is the runtime function that it calls.
        auto called =
            dyn_cast<Function>(call->getArgOperand(0)->stripPointerCasts());
        return !called || mayRunJuliaCode(called->getName());
      }
      if (F->empty())
        return !(startsWith(name, "julia.") || isJuliaWriteBarrier(name) ||
                 isAllocationFunction(name, gutils->TLI) ||
                 isDeallocationFunction(name, gutils->TLI) ||
                 isDebugFunction(F) || isMemFreeLibMFunction(name) ||
                 startsWith(name, "ijl_box_") || startsWith(name, "jl_box_"));
      auto found = juliaArrayResizers.find(F);
      if (found != juliaArrayResizers.end())
        return found->second;
      if (seen.insert(F).second)
        todo.push_back(F);
      return false;
    };
    bool result = resizes(CB);
    while (!result && !todo.empty()) {
      auto F = todo.pop_back_val();
      auto unreachable = getGuaranteedUnreachable(F);
      for (auto &BB : *F) {
        if (unreachable.count(&BB))
          continue;
        for (auto &I : BB)
          if (auto call = dyn_cast<CallBase>(&I))
            if (resizes(call)) {
              result = true;
              break;
            }
        if (result)
          break;
      }
    }
    // Without a resize in reach, no function reached has one in its own
    // reach either; with one, only the called function is known to reach it.
    if (!result) {
      for (auto F : seen)
        juliaArrayResizers[F] = false;
    } else if (auto F = getFunctionFromCall(CB)) {
      if (!F->empty())
        juliaArrayResizers[F] = true;
    }
    return result;
  }

  // The type of one lane's address of a derived (addrspace 13) shadow pointer,
  // and of the addresses of all lanes, which the tape holds: an untracked
  // (addrspace 0) pointer. A derived Julia pointer cannot be stored in the
  // tape, and Julia's GC verifier forbids converting a loaded pointer to an
  // integer or to another address space, but not the reverse.
  llvm::Type *derivedShadowLaneAddressType(llvm::Type *shadowTy) {
    return getInt8PtrTy(shadowTy->getContext());
  }

  llvm::Type *derivedShadowAddressType(llvm::Type *shadowTy) {
    auto laneTy = derivedShadowLaneAddressType(shadowTy);
    if (gutils->getWidth() > 1)
      return llvm::ArrayType::get(laneTy, gutils->getWidth());
    return laneTy;
  }

  // The address a derived (addrspace 13) shadow load reads, as an untracked
  // pointer: the same field of the shadow, loaded as one.
  llvm::Value *derivedShadowAddress(llvm::IRBuilder<> &B, llvm::Instruction &I,
                                    llvm::Type *laneTy) {
    llvm::Value *src = gutils->invertPointerM(I.getOperand(0), B);
    auto rule = [&](llvm::Value *p) -> llvm::Value * {
      auto AS = llvm::cast<llvm::PointerType>(p->getType())->getAddressSpace();
      auto ip = B.CreatePointerCast(p, getPointerType(laneTy, AS));
      return B.CreateLoad(laneTy, ip, I.getName() + "'ipa");
    };
    return applyChainRule(laneTy, B, rule, src);
  }

  // The derived shadow pointer of type shadowTy to the address addr. The
  // reverse function only receives addr with the tape, which keeps the shadow
  // and any storage a resize moved it from alive while it runs. Built by casts
  // alone, so that a derivative of this reverse function (Forward over
  // Reverse) gives each tangent its own address the same way.
  llvm::Value *derivedShadowFromAddress(llvm::IRBuilder<> &B,
                                        llvm::Type *shadowTy,
                                        llvm::Value *addr) {
    auto ptrTy = gutils->getWidth() > 1
                     ? llvm::cast<llvm::ArrayType>(shadowTy)->getElementType()
                     : shadowTy;
    auto i8p = getInt8PtrTy(
        ptrTy->getContext(),
        llvm::cast<llvm::PointerType>(ptrTy)->getAddressSpace());
    auto rule = [&](llvm::Value *a) -> llvm::Value * {
      return B.CreatePointerCast(B.CreateAddrSpaceCast(a, i8p), ptrTy);
    };
    return applyChainRule(ptrTy, B, rule, addr);
  }

  void visitLoadLike(llvm::Instruction &I, llvm::MaybeAlign alignment,
                     bool constantval, llvm::Value *mask = nullptr,
                     llvm::Value *orig_maskInit = nullptr) {
    using namespace llvm;

    auto &DL = gutils->newFunc->getParent()->getDataLayout();
    auto LoadSize = (DL.getTypeSizeInBits(I.getType()) + 1) / 8;

    assert(Mode == DerivativeMode::ForwardMode ||
           Mode == DerivativeMode::ForwardModeError || gutils->can_modref_map);
    assert(Mode == DerivativeMode::ForwardMode ||
           Mode == DerivativeMode::ForwardModeError ||
           gutils->can_modref_map->find(&I) != gutils->can_modref_map->end());
    bool can_modref = (Mode == DerivativeMode::ForwardMode ||
                       Mode == DerivativeMode::ForwardModeError)
                          ? false
                          : gutils->can_modref_map->find(&I)->second;

    constantval |= gutils->isConstantValue(&I);

    Type *type = gutils->getShadowType(I.getType());
    (void)type;

    // Whether the tape keeps the shadow of a loaded pointer for the reverse
    // pass. A derived shadow pointer that a later resize of its array can move
    // is kept too, as the address it had (see isJuliaArrayResizedAfter).
    //
    // It is not kept if the reverse function allocates the shadow it is read
    // from itself (isShadowRecreatedInReverse). The address would name the
    // storage of the augmented primal's shadow, which the tape does not keep
    // alive, while the reverse of other loads adds into the new shadow. The
    // reverse function reloads the pointer instead. No later call resizes such
    // an array: Enzyme only recreates the shadow of an allocation that does not
    // escape and whose header no later use overwrites. Alias analysis may still
    // claim that a call can, since it counts the array as captured if only a
    // path that ends in an error passes it on, as a bounds check does.
    bool keepShadow = can_modref;
    if (EnzymeJuliaAddrLoad &&
        (Mode == DerivativeMode::ReverseModePrimal ||
         Mode == DerivativeMode::ReverseModeGradient) &&
        CountTrackedPointers(type).derived)
      keepShadow = !gutils->isShadowRecreatedInReverse(I.getOperand(0)) &&
                   (can_modref || isJuliaArrayResizedAfter(I));

    auto *newi = dyn_cast<Instruction>(gutils->getNewFromOriginal(&I));

    SmallVector<Metadata *, 1> scopeMD = {
        gutils->getDerivativeAliasScope(I.getOperand(0), -1)};
    if (auto prev = I.getMetadata(LLVMContext::MD_alias_scope)) {
      for (auto &M : cast<MDNode>(prev)->operands()) {
        scopeMD.push_back(M);
      }
    }
    auto scope = MDNode::get(I.getContext(), scopeMD);
    newi->setMetadata(LLVMContext::MD_alias_scope, scope);

    SmallVector<Metadata *, 1> MDs;
    for (size_t j = 0; j < gutils->getWidth(); j++) {
      MDs.push_back(gutils->getDerivativeAliasScope(I.getOperand(0), j));
    }
    if (auto prev = I.getMetadata(LLVMContext::MD_noalias)) {
      for (auto &M : cast<MDNode>(prev)->operands()) {
        MDs.push_back(M);
      }
    }
    auto noscope = MDNode::get(I.getContext(), MDs);
    newi->setMetadata(LLVMContext::MD_noalias, noscope);

    auto vd = TR.queryOrTrueType(&I);

    IRBuilder<> BuilderZ(newi);
    if (!vd.isKnown()) {
      auto ET = I.getType();
      if (looseTypeAnalysis || true) {
        vd = defaultTypeTreeForLLVM(ET, &I);
        if (!constantval) {
          std::string str;
          raw_string_ostream ss(str);
          ss << "Cannot deduce type of load " << I << ", assumed " << vd.str();
          EmitWarningAlways("CannotDeduceType", I, ss.str());
        }
        goto known;
      }
      {
        std::string str;
        raw_string_ostream ss(str);
        ss << "Cannot deduce type of load " << I;
        EmitNoTypeError(str, I, gutils, BuilderZ);
      }
    known:;
    }

    if (Mode == DerivativeMode::ForwardMode ||
        Mode == DerivativeMode::ForwardModeError ||
        Mode == DerivativeMode::ForwardModeSplit) {
      if (!constantval) {
        auto found = gutils->invertedPointers.find(&I);
        assert(found != gutils->invertedPointers.end());
        Instruction *placeholder = cast<Instruction>(&*found->second);
        assert(placeholder->getType() == type);
        gutils->invertedPointers.erase(found);

        // only make shadow where caching needed
        if (!DifferentialUseAnalysis::is_value_needed_in_reverse<
                QueryType::Shadow>(gutils, &I, Mode, oldUnreachable)) {
          gutils->erase(placeholder);
          return;
        }

        // In split Forward the tape can hold the address of a copied
        // number. Its tangent still comes from the current shadow. Check
        // whether that shadow aliases the primal before using the load.
        bool checkActivity = Mode == DerivativeMode::ForwardModeSplit &&
                             gutils->runtimeActivity && !mask &&
                             vd[{-1}].isFloat();
        if (can_modref && !checkActivity) {
          if (vd[{-1}].isPossiblePointer()) {
            Value *newip = gutils->cacheForReverse(
                BuilderZ, placeholder,
                getIndex(&I, CacheType::Shadow, BuilderZ), /*replace*/ true,
                /*orig*/ &I);
            assert(newip->getType() == type);
            gutils->invertedPointers.insert(std::make_pair(
                (const Value *)&I, InvertedPointerVH(gutils, newip)));
          } else {
            gutils->erase(placeholder);
          }
        } else {
          Value *newip = gutils->invertPointerM(&I, BuilderZ);
          if (gutils->runtimeActivity && vd[{-1}].isFloat()) {
            // TODO handle mask
            assert(!mask);

            auto rule = [&](Value *inop, Value *newip) -> Value * {
              Value *shadow = BuilderZ.CreateICmpNE(
                  gutils->getNewFromOriginal(I.getOperand(0)), inop);
              newip = CreateSelect(BuilderZ, shadow, newip,
                                   Constant::getNullValue(newip->getType()));
              return newip;
            };
            newip = applyChainRule(
                I.getType(), BuilderZ, rule,
                gutils->invertPointerM(I.getOperand(0), BuilderZ), newip);
          }
          assert(newip->getType() == type);
          placeholder->replaceAllUsesWith(newip);
          gutils->erase(placeholder);
          gutils->invertedPointers.erase(&I);
          gutils->invertedPointers.insert(std::make_pair(
              (const Value *)&I, InvertedPointerVH(gutils, newip)));
        }
      }
      return;
    }

    //! Store inverted pointer loads that need to be cached for use in reverse
    //! pass
    // A constant value has no placeholder. A shadow without its numbers may
    // have been made for it already (invertPointerM).
    if (TR.anyPointer(&I) && !gutils->isConstantValue(&I)) {
      auto found = gutils->invertedPointers.find(&I);
      if (found != gutils->invertedPointers.end()) {
        Instruction *placeholder = cast<Instruction>(&*found->second);
        assert(placeholder->getType() == type);
        gutils->invertedPointers.erase(found);

        if (!constantval) {
          Value *newip = nullptr;

          // TODO: In the case of fwd mode this should be true if the loaded
          // value itself is used as a pointer.
          bool needShadow = DifferentialUseAnalysis::is_value_needed_in_reverse<
              QueryType::Shadow>(gutils, &I, Mode, oldUnreachable);

          switch (Mode) {

          case DerivativeMode::ReverseModePrimal:
          case DerivativeMode::ReverseModeCombined: {
            if (!needShadow) {
              gutils->erase(placeholder);
            } else {
              newip = gutils->invertPointerM(&I, BuilderZ);
              assert(newip->getType() == type);
              if (Mode == DerivativeMode::ReverseModePrimal && keepShadow &&
                  DifferentialUseAnalysis::is_value_needed_in_reverse<
                      QueryType::Shadow>(gutils, &I,
                                         DerivativeMode::ReverseModeGradient,
                                         oldUnreachable)) {
                if (CountTrackedPointers(type).derived) {
                  // A derived Julia pointer cannot be stored in the tape, and
                  // reloading it in the reverse function may name storage a
                  // later resize of its array moved to: store its address.
                  gutils->cacheForReverse(
                      BuilderZ,
                      derivedShadowAddress(BuilderZ, I,
                                           derivedShadowLaneAddressType(type)),
                      getIndex(&I, CacheType::Shadow, BuilderZ),
                      /*replace*/ false);
                } else {
                  gutils->cacheForReverse(
                      BuilderZ, newip,
                      getIndex(&I, CacheType::Shadow, BuilderZ),
                      /*replace*/ true, /*orig*/ &I);
                }
              }
              placeholder->replaceAllUsesWith(newip);
              gutils->erase(placeholder);
              gutils->invertedPointers.insert(std::make_pair(
                  (const Value *)&I, InvertedPointerVH(gutils, newip)));
            }
            break;
          }
          case DerivativeMode::ForwardModeSplit:
          case DerivativeMode::ForwardMode:
          case DerivativeMode::ForwardModeError: {
            assert(0 && "impossible branch");
            return;
          }
          case DerivativeMode::ReverseModeGradient: {
            if (!needShadow) {
              gutils->erase(placeholder);
            } else {
              // only make shadow where caching needed
              if (keepShadow && CountTrackedPointers(type).derived) {
                // The augmented primal stored the derived pointer's address
                // (see ReverseModePrimal above). Rebuild the pointer from it.
                auto addrTy = derivedShadowAddressType(type);
                auto addrPH =
                    BuilderZ.CreatePHI(addrTy, 0, I.getName() + "'ipa");
                Value *addr = gutils->cacheForReverse(
                    BuilderZ, addrPH, getIndex(&I, CacheType::Shadow, BuilderZ),
                    /*replace*/ true);
                newip = derivedShadowFromAddress(BuilderZ, type, addr);
                assert(newip->getType() == type);
                placeholder->replaceAllUsesWith(newip);
                gutils->erase(placeholder);
                gutils->invertedPointers.erase(&I);
                gutils->invertedPointers.insert(std::make_pair(
                    (const Value *)&I, InvertedPointerVH(gutils, newip)));
              } else if (keepShadow) {
                newip = gutils->cacheForReverse(
                    BuilderZ, placeholder,
                    getIndex(&I, CacheType::Shadow, BuilderZ),
                    /*replace*/ true, /*orig*/ &I);
                assert(newip->getType() == type);
                gutils->invertedPointers.insert(std::make_pair(
                    (const Value *)&I, InvertedPointerVH(gutils, newip)));
              } else {
                newip = gutils->invertPointerM(&I, BuilderZ);
                assert(newip->getType() == type);
                placeholder->replaceAllUsesWith(newip);
                gutils->erase(placeholder);
                gutils->invertedPointers.insert(std::make_pair(
                    (const Value *)&I, InvertedPointerVH(gutils, newip)));
              }
            }
            break;
          }
          }

        } else {
          gutils->erase(placeholder);
        }
      }
    }

    Value *inst = newi;

    //! Store loads that need to be cached for use in reverse pass

    // Only cache value here if caching decision isn't precomputed.
    // Otherwise caching will be done inside EnzymeLogic.cpp at
    // the end of the function jointly.
    if (Mode != DerivativeMode::ForwardMode &&
        Mode != DerivativeMode::ForwardModeError &&
        !gutils->knownRecomputeHeuristic.count(&I) && can_modref &&
        !gutils->unnecessaryIntermediates.count(&I)) {
      // we can pre initialize all the knownRecomputeHeuristic values to false
      // (not needing) as we may assume that minCutCache already preserves
      // everything it requires.
      DifferentialUseAnalysis::SettledUses Seen(*gutils);
      bool primalNeededInReverse = false;
      {
        auto found = gutils->knownRecomputeHeuristic.find(&I);
        if (found != gutils->knownRecomputeHeuristic.end()) {
          if (!found->second) {
            primalNeededInReverse = true;
          }
        }
      }
      auto cacheMode = (Mode == DerivativeMode::ReverseModePrimal)
                           ? DerivativeMode::ReverseModeGradient
                           : Mode;
      primalNeededInReverse |=
          DifferentialUseAnalysis::is_value_needed_in_reverse<
              QueryType::Primal>(gutils, &I, cacheMode, Seen, oldUnreachable);
      if (primalNeededInReverse) {
        inst = gutils->cacheForReverse(BuilderZ, newi,
                                       getIndex(&I, CacheType::Self, BuilderZ));
        (void)inst;
        assert(inst->getType() == I.getType());

        if (Mode == DerivativeMode::ReverseModeGradient ||
            Mode == DerivativeMode::ForwardModeSplit ||
            Mode == DerivativeMode::ForwardModeError) {
          assert(inst != newi);
        } else {
          assert(inst == newi);
        }
      }
    }

    if (Mode == DerivativeMode::ReverseModePrimal)
      return;

    if (constantval)
      return;

    // Under global activity, activity analysis decides whether a global is
    // active, and its shadow (and the enzyme_shadow metadata) is only created
    // once it is first needed, which may be here.
    if (nonmarkedglobals_inactiveloads && !EnzymeGlobalActivity) {
      // Assume that non enzyme_shadow globals are inactive
      //  If we ever store to a global variable, we will error if it doesn't
      //  have a shadow This allows functions who only read global memory to
      //  have their derivative computed Note that this is too aggressive for
      //  general programs as if the global aliases with an argument something
      //  that is written to, then we will have a logical error
      if (auto arg = dyn_cast<GlobalVariable>(I.getOperand(0))) {
        // Mutable local globals get their shadow on demand. A callee can
        // read one before we visit the store in its caller in reverse.
        if (!hasMetadata(arg, "enzyme_shadow") &&
            (!arg->hasLocalLinkage() || arg->isConstant()))
          return;
      }
    }

    // Only propagate if instruction is active. The value can be active and not
    // the instruction if the value is a potential pointer. This may not be
    // caught by type analysis is the result does not have a known type.
    if (!gutils->isConstantInstruction(&I)) {
      switch (Mode) {
      case DerivativeMode::ForwardModeSplit:
      case DerivativeMode::ForwardMode:
      case DerivativeMode::ForwardModeError: {
        assert(0 && "impossible branch");
        return;
      }
      case DerivativeMode::ReverseModeGradient:
      case DerivativeMode::ReverseModeCombined: {

        IRBuilder<> Builder2(&I);
        getReverseBuilder(Builder2);

        Value *prediff = nullptr;

        for (ssize_t i = -1; i < (ssize_t)LoadSize; ++i) {
          if (vd[{(int)i}].isFloat()) {
            prediff = diffe(&I, Builder2);
            break;
          }
        }

        Value *premask = nullptr;

        if (prediff && mask) {
          premask = lookup(mask, Builder2);
        }

        if (prediff)
          ((DiffeGradientUtils *)gutils)
              ->addToInvertedPtrDiffe(&I, &I, vd, LoadSize, I.getOperand(0),
                                      prediff, Builder2, alignment, premask);

        unsigned start = 0;
        unsigned size = LoadSize;

        while (1) {
          unsigned nextStart = size;

          auto dt = vd[{-1}];
          for (size_t i = start; i < size; ++i) {
            bool Legal = true;
            dt.checkedOrIn(vd[{(int)i}], /*PointerIntSame*/ true, Legal);
            if (!Legal) {
              nextStart = i;
              break;
            }
          }
          if (!dt.isKnown()) {
            std::string str;
            raw_string_ostream ss(str);
            ss << "Cannot deduce type of load " << I;
            ss << " vd:" << vd.str() << " start:" << start << " size: " << size
               << " dt:" << dt.str() << "\n";
            EmitNoTypeError(str, I, gutils, BuilderZ);
            continue;
          }
          assert(dt.isKnown());

          if (Type *isfloat = dt.isFloat()) {
            if (premask && !gutils->isConstantValue(orig_maskInit)) {
              // Masked partial type is unhanled.
              if (premask)
                assert(start == 0 && nextStart == LoadSize);
              addToDiffe(orig_maskInit, prediff, Builder2, isfloat,
                         Builder2.CreateNot(premask));
            }
          }

          if (nextStart == size)
            break;
          start = nextStart;
        }
        break;
      }
      case DerivativeMode::ReverseModePrimal:
        break;
      }
    }
  }

  void visitLoadInst(llvm::LoadInst &LI) {
    using namespace llvm;

    // If a load of an omp init argument, don't cache for reverse
    // and don't do any adjoint propagation (assumed integral)
    if (!isa<ConstantPointerNull, UndefValue, PoisonValue>(
            LI.getPointerOperand())) {
      for (auto U : LI.getPointerOperand()->users()) {
        if (auto CI = dyn_cast<CallInst>(U)) {
          if (auto F = CI->getCalledFunction()) {
            if (F->getName() == "__kmpc_for_static_init_4" ||
                F->getName() == "__kmpc_for_static_init_4u" ||
                F->getName() == "__kmpc_for_static_init_8" ||
                F->getName() == "__kmpc_for_static_init_8u") {
              eraseIfUnused(LI);
              return;
            }
          }
        }
      }
    }

    auto alignment = LI.getAlign();
    auto &DL = gutils->newFunc->getParent()->getDataLayout();

    bool constantval = parseTBAA(LI, DL, nullptr)[{-1}].isIntegral();
    visitLoadLike(LI, alignment, constantval);
    eraseIfUnused(LI);
  }

  void visitAtomicRMWInst(llvm::AtomicRMWInst &I) {
    visitAtomicRMWLike(I, I.getOperation(), I.getPointerOperand(),
                       I.getValOperand(), I.getAlign(), I.getOrdering(),
                       I.getSyncScopeID(), I.isVolatile());
  }

  /// Derivative rules of an atomic read-modify-write `Op` of `orig_val` into
  /// `orig_ptr` whose result `I` is the old value: an AtomicRMWInst, or a
  /// call that performs such an operation atomically.
  void visitAtomicRMWLike(llvm::Instruction &I, llvm::AtomicRMWInst::BinOp Op,
                          llvm::Value *orig_ptr, llvm::Value *orig_val,
                          llvm::Align align, llvm::AtomicOrdering ordering,
                          llvm::SyncScope::ID ssid, bool isVolatile) {
    using namespace llvm;

    if (gutils->isConstantInstruction(&I) && gutils->isConstantValue(&I)) {
      if (Mode == DerivativeMode::ReverseModeGradient ||
          Mode == DerivativeMode::ForwardModeSplit) {
        eraseIfUnused(I, /*erase*/ true, /*check*/ false);
      } else {
        eraseIfUnused(I);
      }
      return;
    }

    IRBuilder<> BuilderZ(&I);
    getForwardBuilder(BuilderZ);

    switch (Op) {
    case AtomicRMWInst::FAdd:
    case AtomicRMWInst::FSub: {

      if (Mode == DerivativeMode::ForwardMode ||
          Mode == DerivativeMode::ForwardModeError ||
          Mode == DerivativeMode::ForwardModeSplit) {
        auto rule = [&](Value *ptr, Value *dif) -> Value * {
          if (dif == nullptr)
            dif = Constant::getNullValue(I.getType());
          if (!gutils->isConstantInstruction(&I)) {
            assert(ptr);
            AtomicRMWInst *rmw = nullptr;
            rmw = BuilderZ.CreateAtomicRMW(Op, ptr, dif, align, ordering, ssid);
            rmw->setVolatile(isVolatile);
            if (gutils->isConstantValue(&I))
              return Constant::getNullValue(dif->getType());
            else
              return rmw;
          } else {
            assert(gutils->isConstantValue(&I));
            return Constant::getNullValue(dif->getType());
          }
        };

        Value *diff = applyChainRule(
            I.getType(), BuilderZ, rule,
            gutils->isConstantValue(orig_ptr)
                ? nullptr
                : gutils->invertPointerM(orig_ptr, BuilderZ),
            gutils->isConstantValue(orig_val)
                ? nullptr
                : gutils->invertPointerM(orig_val, BuilderZ, TR.query(&I)));
        if (!gutils->isConstantValue(&I))
          setDiffe(&I, diff, BuilderZ);
        return;
      }
      if (Mode == DerivativeMode::ReverseModePrimal) {
        eraseIfUnused(I);
        return;
      }
      if (Mode == DerivativeMode::ReverseModeCombined ||
          Mode == DerivativeMode::ReverseModeGradient) {
        // old = *ptr; *ptr = old +/- val; returns old. Hence
        //   d(val) += +/- d(*ptr after)   and   d(*ptr before) = d(*ptr after)
        //   + d(old),
        // so the shadow of *ptr is read for d(val) before d(old) is added to
        // it.
        Value *dret = nullptr;
        if (!gutils->isConstantValue(&I)) {
          IRBuilder<> Builder2(&I);
          getReverseBuilder(Builder2);
          dret = diffe(&I, Builder2);
          setDiffe(&I,
                   Constant::getNullValue(gutils->getShadowType(I.getType())),
                   Builder2);
        }
        if (!gutils->isConstantValue(orig_val) &&
            !gutils->isConstantValue(orig_ptr)) {
          addAtomicRMWValueAdjoint(I, orig_ptr, orig_val, I.getType(),
                                   I.getType(),
                                   /*negate*/ Op == AtomicRMWInst::FSub, align,
                                   ordering, ssid, isVolatile);
        }
        if (dret && !gutils->isConstantValue(orig_ptr)) {
          IRBuilder<> Builder2(&I);
          getReverseBuilder(Builder2);
          Value *ip =
              lookup(gutils->invertPointerM(orig_ptr, Builder2), Builder2);
          auto rule = [&](Value *ip, Value *dret) {
            auto *rmw =
                Builder2.CreateAtomicRMW(AtomicRMWInst::FAdd, ip, dret, align,
                                         AtomicOrdering::Monotonic, ssid);
            rmw->setVolatile(isVolatile);
          };
          applyChainRule(Builder2, rule, ip, dret);
        }
        if (Mode == DerivativeMode::ReverseModeGradient) {
          eraseIfUnused(I, /*erase*/ true, /*check*/ false);
        } else
          eraseIfUnused(I);
        return;
      }
      break;
    }
    case AtomicRMWInst::FMax:
    case AtomicRMWInst::FMin: {
      Type *ValTy = I.getType();
      if (!ValTy->isFloatingPointTy())
        break;

      Value *Changed = nullptr;
      if (Mode != DerivativeMode::ReverseModeGradient &&
          Mode != DerivativeMode::ForwardModeSplit) {
        Instruction *NewInst =
            cast<Instruction>(gutils->getNewFromOriginal(&I));
        Value *NewPtr = gutils->getNewFromOriginal(orig_ptr);
        Value *NewVal = gutils->getNewFromOriginal(orig_val);
        unsigned AddrSpace =
            cast<PointerType>(NewPtr->getType())->getAddressSpace();
        Function *Helper = getOrInsertAtomicFloatMinMax(
            *gutils->newFunc->getParent(), ValTy, Op, AddrSpace, align,
            ordering, ssid, isVolatile);
        Value *CastPtr = BuilderZ.CreatePointerCast(
            NewPtr, Helper->getFunctionType()->getParamType(0));
        CallInst *HelperCall = BuilderZ.CreateCall(Helper, {CastPtr, NewVal});
        HelperCall->setDebugLoc(gutils->getNewFromOriginal(I.getDebugLoc()));
        Instruction *OldVal =
            cast<Instruction>(BuilderZ.CreateExtractValue(HelperCall, {0}));
        OldVal->takeName(NewInst);
        Changed = BuilderZ.CreateExtractValue(HelperCall, {1}, "changed");

        gutils->newToOriginalFn.erase(NewInst);
        gutils->replaceAWithB(NewInst, OldVal);
        if (BuilderZ.GetInsertPoint() != BuilderZ.GetInsertBlock()->end() &&
            &*BuilderZ.GetInsertPoint() == NewInst)
          BuilderZ.SetInsertPoint(NewInst->getNextNode());
        gutils->erase(NewInst);
        gutils->originalToNewFn[&I] = OldVal;
        gutils->newToOriginalFn[OldVal] = &I;

        if (Mode == DerivativeMode::ReverseModePrimal) {
          Changed = gutils->cacheForReverse(
              BuilderZ, Changed, getIndex(&I, CacheType::Tape, BuilderZ));
        } else if (Mode == DerivativeMode::ReverseModeCombined) {
          if (auto *ChangedInst = dyn_cast<Instruction>(Changed))
            gutils->TapesToPreventRecomputation.insert(ChangedInst);
        }
      } else {
#if LLVM_VERSION_MAJOR >= 18
        auto It = BuilderZ.GetInsertPoint();
        It.setHeadBit(true);
        BuilderZ.SetInsertPoint(It);
#endif
        Changed =
            BuilderZ.CreatePHI(Type::getInt1Ty(I.getContext()), 0, "changed");
        Changed = gutils->cacheForReverse(
            BuilderZ, Changed, getIndex(&I, CacheType::Tape, BuilderZ));
        if (Mode == DerivativeMode::ReverseModeGradient) {
          if (auto *ChangedInst = dyn_cast<Instruction>(Changed))
            gutils->TapesToPreventRecomputation.insert(ChangedInst);
        }
      }

      if (Mode == DerivativeMode::ForwardMode ||
          Mode == DerivativeMode::ForwardModeError ||
          Mode == DerivativeMode::ForwardModeSplit) {
        Value *InvPtr = gutils->isConstantValue(orig_ptr)
                            ? nullptr
                            : gutils->invertPointerM(orig_ptr, BuilderZ);
        Value *DiffeVal =
            gutils->isConstantValue(orig_val)
                ? nullptr
                : gutils->invertPointerM(orig_val, BuilderZ, TR.query(&I));
        AtomicOrdering LoadOrder = reverseLoadOrdering(ordering);
        AtomicOrdering StoreOrder = forwardStoreOrdering(ordering);
        auto Rule = [&](Value *Ptr, Value *DeltaVal) -> Value * {
          Value *Zero = Constant::getNullValue(ValTy);
          if (!DeltaVal)
            DeltaVal = Zero;
          Value *DiffeOld = Zero;
          if (Ptr) {
            unsigned AS = cast<PointerType>(Ptr->getType())->getAddressSpace();
            Value *TypedPtr =
                BuilderZ.CreatePointerCast(Ptr, getPointerType(ValTy, AS));
            LoadInst *LoadOld =
                BuilderZ.CreateLoad(ValTy, TypedPtr, isVolatile);
            LoadOld->setAlignment(align);
            LoadOld->setOrdering(LoadOrder);
            LoadOld->setSyncScopeID(ssid);
            DiffeOld = LoadOld;

            Value *DiffeNew =
                BuilderZ.CreateSelect(Changed, DeltaVal, DiffeOld);
            StoreInst *StoreNew =
                BuilderZ.CreateStore(DiffeNew, TypedPtr, isVolatile);
            StoreNew->setAlignment(align);
            StoreNew->setOrdering(StoreOrder);
            StoreNew->setSyncScopeID(ssid);
          }
          return DiffeOld;
        };
        Value *Diff = applyChainRule(ValTy, BuilderZ, Rule, InvPtr, DiffeVal);
        if (!gutils->isConstantValue(&I))
          setDiffe(&I, Diff, BuilderZ);
        if (Mode == DerivativeMode::ForwardModeSplit)
          eraseIfUnused(I, /*erase*/ true, /*check*/ false);
        else
          eraseIfUnused(I);
        return;
      }

      if (Mode == DerivativeMode::ReverseModePrimal) {
        eraseIfUnused(I);
        return;
      }

      if (Mode == DerivativeMode::ReverseModeCombined ||
          Mode == DerivativeMode::ReverseModeGradient) {
        IRBuilder<> Builder2(&I);
        getReverseBuilder(Builder2);
        Value *ChangedRev = lookup(Changed, Builder2);

        Value *DiffeRet = nullptr;
        if (!gutils->isConstantValue(&I)) {
          DiffeRet = diffe(&I, Builder2);
          setDiffe(&I, Constant::getNullValue(gutils->getShadowType(ValTy)),
                   Builder2);
        }

        if (!gutils->isConstantValue(orig_ptr)) {
          Value *InvPtr =
              lookup(gutils->invertPointerM(orig_ptr, Builder2), Builder2);

          BasicBlock *CurrentBB = Builder2.GetInsertBlock();
          BasicBlock *ChangedBB = gutils->addReverseBlock(
              CurrentBB, CurrentBB->getName() + "_changed");
          BasicBlock *MergeBB = gutils->addReverseBlock(
              ChangedBB, CurrentBB->getName() + "_merge");
          Builder2.CreateCondBr(ChangedRev, ChangedBB, MergeBB);

          Builder2.SetInsertPoint(ChangedBB);
          auto TakeRule = [&](Value *Ptr) -> Value * {
            unsigned AS = cast<PointerType>(Ptr->getType())->getAddressSpace();
            Value *TypedPtr =
                Builder2.CreatePointerCast(Ptr, getPointerType(ValTy, AS));
            auto *Xchg = Builder2.CreateAtomicRMW(AtomicRMWInst::Xchg, TypedPtr,
                                                  Constant::getNullValue(ValTy),
                                                  align, ordering, ssid);
            Xchg->setVolatile(isVolatile);
            return Xchg;
          };
          Value *Taken = applyChainRule(ValTy, Builder2, TakeRule, InvPtr);
          if (!gutils->isConstantValue(orig_val))
            addToDiffe(orig_val, Taken, Builder2, ValTy);
          Builder2.CreateBr(MergeBB);

          Builder2.SetInsertPoint(MergeBB);
          if (DiffeRet) {
            auto AddRetRule = [&](Value *Ptr, Value *DeltaRet) {
              unsigned AS =
                  cast<PointerType>(Ptr->getType())->getAddressSpace();
              Value *TypedPtr =
                  Builder2.CreatePointerCast(Ptr, getPointerType(ValTy, AS));
              auto *Add =
                  Builder2.CreateAtomicRMW(AtomicRMWInst::FAdd, TypedPtr,
                                           DeltaRet, align, ordering, ssid);
              Add->setVolatile(isVolatile);
            };
            applyChainRule(Builder2, AddRetRule, InvPtr, DiffeRet);
          }
        }

        if (Mode == DerivativeMode::ReverseModeGradient)
          eraseIfUnused(I, /*erase*/ true, /*check*/ false);
        else
          eraseIfUnused(I);
        return;
      }
      break;
    }
    default:
      break;
    }

    if (looseTypeAnalysis) {
      auto &DL = gutils->newFunc->getParent()->getDataLayout();
      auto valType = orig_val->getType();
      auto storeSize = DL.getTypeSizeInBits(valType) / 8;
      auto fp = TR.firstPointer(storeSize, orig_ptr, &I, gutils,
                                /*errifnotfound*/ nullptr,
                                /*pointerIntSame*/ true);
      if (!fp.isKnown() && valType->isIntOrIntVectorTy()) {
        if (!gutils->isConstantValue(&I)) {
          if (Mode == DerivativeMode::ForwardMode ||
              Mode == DerivativeMode::ForwardModeError ||
              Mode == DerivativeMode::ForwardModeSplit)
            setDiffe(&I,
                     Constant::getNullValue(gutils->getShadowType(I.getType())),
                     BuilderZ);
          else
            resolveShadowPlaceholder(I);
        }
        if (Mode == DerivativeMode::ReverseModeGradient ||
            Mode == DerivativeMode::ForwardModeSplit) {
          eraseIfUnused(I, /*erase*/ true, /*check*/ false);
        } else
          eraseIfUnused(I);
        return;
      }
    }
    std::string s;
    llvm::raw_string_ostream ss(s);
    ss << *I.getParent()->getParent() << "\n" << I << "\n";
    ss << " Active atomic inst not yet handled";
    Value *rval = EmitNoDerivativeError(ss.str(), I, gutils, BuilderZ);
    if (!gutils->isConstantValue(&I)) {
      if (Mode == DerivativeMode::ForwardMode ||
          Mode == DerivativeMode::ForwardModeError ||
          Mode == DerivativeMode::ForwardModeSplit) {
        if (!rval)
          rval = Constant::getNullValue(gutils->getShadowType(I.getType()));
        setDiffe(&I, rval, BuilderZ);
      } else {
        resolveShadowPlaceholder(I, rval);
      }
    }
    if (Mode != DerivativeMode::ReverseModePrimal)
      eraseIfUnused(I);
    return;
  }

  void visitStoreInst(llvm::StoreInst &SI) {
    using namespace llvm;

    // If a store of an omp init argument, don't delete in reverse
    // and don't do any adjoint propagation (assumed integral)
    if (!isa<ConstantPointerNull, UndefValue, PoisonValue>(
            SI.getPointerOperand())) {
      for (auto U : SI.getPointerOperand()->users()) {
        if (auto CI = dyn_cast<CallInst>(U)) {
          if (auto F = CI->getCalledFunction()) {
            if (F->getName() == "__kmpc_for_static_init_4" ||
                F->getName() == "__kmpc_for_static_init_4u" ||
                F->getName() == "__kmpc_for_static_init_8" ||
                F->getName() == "__kmpc_for_static_init_8u") {
              return;
            }
          }
        }
      }
    }
    auto align = SI.getAlign();

    visitCommonStore(SI, SI.getPointerOperand(), SI.getValueOperand(), align,
                     SI.isVolatile(), SI.getOrdering(), SI.getSyncScopeID(),
                     /*mask=*/nullptr);

    bool forceErase = false;
    if (Mode == DerivativeMode::ReverseModeGradient) {
      // Since we won't redo the store in the reverse pass, do not
      // force the write barrier.
      forceErase = true;
      for (const auto &pair : gutils->rematerializableAllocations) {
        // However, if we are rematerailizing the allocationa and not
        // inside the loop level rematerialization, we do still need the
        // reverse passes ``fake primal'' store and therefore write barrier.
        // The same holds for a loop level rematerialization which the replay
        // of the forward pass loads from.
        if (gutils->allocationsToBeRematerialized.count(pair.first) &&
            pair.second.stores.count(&SI) &&
            (!pair.second.LI || !pair.second.LI->contains(&SI) ||
             !isRematerializedStoreUnusedInForwardReplay(SI, pair.first,
                                                         pair.second))) {
          forceErase = false;
        }
      }
    }
    if (forceErase)
      eraseIfUnused(SI, /*erase*/ true, /*check*/ false);
    else
      eraseIfUnused(SI);
  }

  void visitCommonStore(llvm::Instruction &I, llvm::Value *orig_ptr,
                        llvm::Value *orig_val, llvm::MaybeAlign prevalign,
                        bool isVolatile, llvm::AtomicOrdering ordering,
                        llvm::SyncScope::ID syncScope, llvm::Value *mask) {
    using namespace llvm;

    Value *val = gutils->getNewFromOriginal(orig_val);
    Type *valType = orig_val->getType();

    auto &DL = gutils->newFunc->getParent()->getDataLayout();

    if (unnecessaryStores.count(&I)) {
      return;
    }

    if (gutils->isConstantValue(orig_ptr)) {
      return;
    }

    SmallVector<Metadata *, 1> scopeMD = {
        gutils->getDerivativeAliasScope(orig_ptr, -1)};
    SmallVector<Metadata *, 1> prevScopes;
    if (auto prev = I.getMetadata(LLVMContext::MD_alias_scope)) {
      for (auto &M : cast<MDNode>(prev)->operands()) {
        scopeMD.push_back(M);
        prevScopes.push_back(M);
      }
    }
    auto scope = MDNode::get(I.getContext(), scopeMD);
    auto NewI = gutils->getNewFromOriginal(&I);
    NewI->setMetadata(LLVMContext::MD_alias_scope, scope);

    SmallVector<Metadata *, 1> MDs;
    SmallVector<Metadata *, 1> prevNoAlias;
    for (size_t j = 0; j < gutils->getWidth(); j++) {
      MDs.push_back(gutils->getDerivativeAliasScope(orig_ptr, j));
    }
    if (auto prev = I.getMetadata(LLVMContext::MD_noalias)) {
      for (auto &M : cast<MDNode>(prev)->operands()) {
        MDs.push_back(M);
        prevNoAlias.push_back(M);
      }
    }
    auto noscope = MDNode::get(I.getContext(), MDs);
    NewI->setMetadata(LLVMContext::MD_noalias, noscope);

    bool constantval = gutils->isConstantValue(orig_val) ||
                       parseTBAA(I, DL, nullptr)[{-1}].isIntegral();

    IRBuilder<> BuilderZ(NewI);
    BuilderZ.setFastMathFlags(getFast());

    // TODO allow recognition of other types that could contain pointers [e.g.
    // {void*, void*} or <2 x i64> ]
    auto storeSize = (DL.getTypeSizeInBits(valType) + 7) / 8;

    auto vd = TR.query(orig_ptr).Lookup(storeSize, DL);
    if (auto MD = hasMetadata(&I, "enzyme_truetype")) {
      auto TT = TypeTree::fromTrueTypeMD(MD, storeSize, DL);
      if (TT.isKnown())
        vd = TT;
    }

    if (!vd.isKnown()) {
      if (looseTypeAnalysis || true) {
        vd = defaultTypeTreeForLLVM(valType, &I);
        std::string str;
        raw_string_ostream ss(str);
        ss << "Cannot deduce type of store " << I << ", assumed " << vd.str();
        EmitWarningAlways("CannotDeduceType", I, ss.str());
        goto known;
      }
      {
        std::string str;
        raw_string_ostream ss(str);
        ss << "Cannot deduce type of store " << I;
        EmitNoTypeError(str, I, gutils, BuilderZ);
      }
      return;
    known:;
    }

    if (Mode == DerivativeMode::ForwardMode ||
        Mode == DerivativeMode::ForwardModeError) {

      bool anyPointer = false;
      // Only need the full type in forward mode, if storing a constant
      // and therefore may need to zero some floats.
      if (constantval) {
        // Bytes of the destination that nothing else types (e.g. the zero
        // lanes of a constant vector, which type analysis leaves as Anything
        // and does not propagate to memory) take the stored value's own type.
        TypeTree valTT = TR.queryOrTrueType(orig_val);
        for (size_t i = 0; i < storeSize;) {
          ConcreteType ct = vd[{(int)i}];
          if (!ct.isKnown())
            ct = valTT[{(int)i}];
          if (auto flt = ct.isFloat()) {
            i += DL.getTypeSizeInBits(flt) / 8;
            continue;
          }
          if (ct == BaseType::Pointer) {
            anyPointer = true;
            i += DL.getPointerSizeInBits() / 8;
            continue;
          }
          if (ct == BaseType::Integer || ct == BaseType::Anything) {
            i++;
            continue;
          }
          std::string str;
          raw_string_ostream ss(str);
          ss << "Cannot deduce type of store " << I << vd.str()
             << " size: " << storeSize << " at " << i;
          EmitNoTypeError(str, I, gutils, BuilderZ);
          return;
        }
      }

      Value *diff = nullptr;
      bool needs_writebarrier = false;
      if (constantval && I.getMetadata(ConstantPlaceStoreMD)) {
        // Every load from this slot is marked inactive, so nothing reads the
        // slot's shadow, and the constant data is not offered as one.
        diff = Constant::getNullValue(gutils->getShadowType(valType));
      } else if (!gutils->runtimeActivity && constantval) {
        if (anyPointer && vd[{-1, -1}] != BaseType::Integer) {
          if (!isa<UndefValue>(orig_val) &&
              !isa<ConstantPointerNull>(orig_val)) {
            std::string str = gutils->mismatchedActivityMessage(I, *orig_val);
            if (CustomErrorHandler) {
              LLVMBuilderRef BR = startCallbackBuilder(BuilderZ);
              diff = unwrap(CustomErrorHandler(str.c_str(), wrap(&I),
                                               ErrorType::MixedActivityError,
                                               gutils, wrap(orig_val), BR));
              finishCallbackBuilder(BR, BuilderZ);
              if (diff)
                needs_writebarrier = true;
            } else
              gutils->mixedActivity(I, orig_val, str);
          }
        }
      }

      // The shadow of integer-only memory mirrors the primal.
      if (!diff && vd.isKnown() && !vd.anyPointer(orig_val, DL) &&
          !vd.anyFloat(orig_val, DL)) {
        auto rule = [&val]() { return val; };
        diff = applyChainRule(valType, BuilderZ, rule);
      }

      // TODO type analyze
      if (!diff) {
        diff = gutils->invertPointerM(orig_val, BuilderZ, vd);
      }

      gutils->setPtrDiffe(&I, orig_ptr, diff, BuilderZ, prevalign, 0, storeSize,
                          isVolatile, ordering, syncScope, mask, prevNoAlias,
                          prevScopes, needs_writebarrier);

      return;
    }

    unsigned start = 0;

    IRBuilder<> Builder2(&I);
    BasicBlock *merge = nullptr;
    if (Mode == DerivativeMode::ReverseModeGradient ||
        Mode == DerivativeMode::ReverseModeCombined)
      getReverseBuilder(Builder2);

    while (1) {
      unsigned nextStart = storeSize;

      auto dt = vd[{-1}];
      for (size_t i = start; i < storeSize; ++i) {
        auto nex = vd[{(int)i}];
        if ((nex == BaseType::Anything && dt.isFloat()) ||
            (dt == BaseType::Anything && nex.isFloat())) {
          nextStart = i;
          break;
        }
        bool Legal = true;
        dt.checkedOrIn(nex, /*PointerIntSame*/ true, Legal);
        if (!Legal) {
          nextStart = i;
          break;
        }
      }
      unsigned size = nextStart - start;
      if (!dt.isKnown()) {

        std::string str;
        raw_string_ostream ss(str);
        ss << "Cannot deduce type of store " << I << vd.str()
           << " start: " << start << " size: " << size
           << " storeSize: " << storeSize;
        EmitNoTypeError(str, I, gutils, BuilderZ);
        break;
      }

      MaybeAlign align;
      if (prevalign) {
        if (start % prevalign->value() == 0)
          align = prevalign;
        else
          align = Align(1);
      }
      //! Storing a floating point value
      if (Type *FT = dt.isFloat()) {
        //! Only need to update the reverse function
        switch (Mode) {
        case DerivativeMode::ReverseModePrimal:
          break;
        case DerivativeMode::ReverseModeGradient:
        case DerivativeMode::ReverseModeCombined: {

          if (!merge && gutils->runtimeActivity) {
            auto basePtr = getBaseObject(orig_ptr);

            // If runtime activity, first see if we can prove that the
            // shadow/primal are distinct statically as they are
            // allocas/mallocs, if not compare the pointers and conditionally
            // execute.
            if (!isa<AllocaInst>(basePtr) &&
                !isAllocationCall(basePtr, gutils->TLI)) {
              auto shadow_ptr =
                  lookup(gutils->invertPointerM(orig_ptr, Builder2), Builder2);
              auto primal_ptr =
                  lookup(gutils->getNewFromOriginal(orig_ptr), Builder2);
              if (gutils->getWidth() != 1) {
                shadow_ptr = gutils->extractMeta(Builder2, shadow_ptr, 0);
              }
              Value *shadow = Builder2.CreateICmpNE(primal_ptr, shadow_ptr);

              BasicBlock *current = Builder2.GetInsertBlock();
              BasicBlock *conditional = gutils->addReverseBlock(
                  current, current->getName() + "_active");
              merge = gutils->addReverseBlock(conditional,
                                              current->getName() + "_amerge");
              Builder2.CreateCondBr(shadow, conditional, merge);
              Builder2.SetInsertPoint(conditional);
            }
          }

          if (constantval) {
            gutils->setPtrDiffe(
                &I, orig_ptr,
                Constant::getNullValue(gutils->getShadowType(valType)),
                Builder2, align, start, size, isVolatile, ordering, syncScope,
                mask, prevNoAlias, prevScopes);
          } else {
            Value *diff;
            Value *maskL = mask;
            if (!mask) {
              Value *dif1Ptr =
                  lookup(gutils->invertPointerM(orig_ptr, Builder2), Builder2);

              size_t idx = 0;
              auto rule = [&](Value *dif1Ptr) {
                LoadInst *dif1 =
                    Builder2.CreateLoad(valType, dif1Ptr, isVolatile);
                if (align)
                  dif1->setAlignment(*align);
                dif1->setOrdering(ordering);
                dif1->setSyncScopeID(syncScope);

                SmallVector<Metadata *, 1> scopeMD = {
                    gutils->getDerivativeAliasScope(orig_ptr, idx)};
                for (auto M : prevScopes)
                  scopeMD.push_back(M);

                SmallVector<Metadata *, 1> MDs;
                for (ssize_t j = -1; j < gutils->getWidth(); j++) {
                  if (j != (ssize_t)idx)
                    MDs.push_back(gutils->getDerivativeAliasScope(orig_ptr, j));
                }
                for (auto M : prevNoAlias)
                  MDs.push_back(M);

                dif1->setMetadata(LLVMContext::MD_alias_scope,
                                  MDNode::get(I.getContext(), scopeMD));
                dif1->setMetadata(LLVMContext::MD_noalias,
                                  MDNode::get(I.getContext(), MDs));
                dif1->setMetadata(LLVMContext::MD_tbaa,
                                  I.getMetadata(LLVMContext::MD_tbaa));
                dif1->setMetadata(LLVMContext::MD_tbaa_struct,
                                  I.getMetadata(LLVMContext::MD_tbaa_struct));
                idx++;
                return dif1;
              };

              diff = applyChainRule(valType, Builder2, rule, dif1Ptr);
            } else {
              maskL = lookup(mask, Builder2);
              Type *tys[] = {valType, orig_ptr->getType()};
              auto F = getIntrinsicDeclaration(gutils->oldFunc->getParent(),
                                               Intrinsic::masked_load, tys);
              Value *alignv =
                  ConstantInt::get(Type::getInt32Ty(mask->getContext()),
                                   align ? align->value() : 0);
              Value *ip =
                  lookup(gutils->invertPointerM(orig_ptr, Builder2), Builder2);

              auto rule = [&](Value *ip) {
                Value *args[] = {ip, alignv, maskL,
                                 Constant::getNullValue(valType)};
                diff = Builder2.CreateCall(F, args);
                return diff;
              };

              diff = applyChainRule(valType, Builder2, rule, ip);
            }

            gutils->setPtrDiffe(
                &I, orig_ptr,
                Constant::getNullValue(gutils->getShadowType(valType)),
                Builder2, align, start, size, isVolatile, ordering, syncScope,
                mask, prevNoAlias, prevScopes);
            ((DiffeGradientUtils *)gutils)
                ->addToDiffe(orig_val, diff, Builder2, FT, start, size, {},
                             maskL);
          }
          break;
        }
        case DerivativeMode::ForwardModeSplit:
        case DerivativeMode::ForwardModeError:
        case DerivativeMode::ForwardMode: {

          Type *diffeTy = gutils->getShadowType(valType);

          Value *diff = constantval
                            ? Constant::getNullValue(diffeTy)
                            : gutils->invertPointerM(orig_val, BuilderZ, vd);
          gutils->setPtrDiffe(&I, orig_ptr, diff, BuilderZ, align, start, size,
                              isVolatile, ordering, syncScope, mask,
                              prevNoAlias, prevScopes);

          break;
        }
        }

        //! Storing an integer or pointer
      } else {
        //! Only need to update the forward function

        // Don't reproduce mpi null requests
        if (constantval)
          if (Constant *C = dyn_cast<Constant>(orig_val)) {
            while (ConstantExpr *CE = dyn_cast<ConstantExpr>(C)) {
              C = CE->getOperand(0);
            }
            if (auto GV = dyn_cast<GlobalVariable>(C)) {
              if (GV->getName() == "ompi_request_null") {
                continue;
              }
            }
          }

        bool forwardsShadow, backwardsShadow;
        shadowStoreSchedule(I, orig_ptr, forwardsShadow, backwardsShadow);

        if ((Mode == DerivativeMode::ReverseModePrimal && forwardsShadow) ||
            (Mode == DerivativeMode::ReverseModeGradient && backwardsShadow) ||
            (Mode == DerivativeMode::ForwardModeSplit && backwardsShadow) ||
            (Mode == DerivativeMode::ReverseModeCombined &&
             (forwardsShadow || backwardsShadow)) ||
            Mode == DerivativeMode::ForwardMode ||
            Mode == DerivativeMode::ForwardModeError) {

          Value *valueop = nullptr;

          bool needs_writebarrier = false;
          if (constantval && I.getMetadata(ConstantPlaceStoreMD)) {
            // Every load from this slot is marked inactive, so nothing reads
            // the slot's shadow, and the constant data is not offered as one.
            valueop = Constant::getNullValue(gutils->getShadowType(valType));
          } else if (constantval) {
            if (!gutils->runtimeActivity) {
              if (dt.isPossiblePointer() && vd[{-1, -1}] != BaseType::Integer) {
                if (!isa<UndefValue>(orig_val) &&
                    !isa<ConstantPointerNull>(orig_val)) {
                  std::string str =
                      gutils->mismatchedActivityMessage(I, *orig_val);
                  if (CustomErrorHandler) {
                    LLVMBuilderRef BR = startCallbackBuilder(BuilderZ);
                    valueop = unwrap(CustomErrorHandler(
                        str.c_str(), wrap(&I), ErrorType::MixedActivityError,
                        gutils, wrap(orig_val), BR));
                    finishCallbackBuilder(BR, BuilderZ);
                    if (valueop)
                      needs_writebarrier = true;
                  } else
                    gutils->mixedActivity(I, orig_val, str);
                }
              }
            }
            if (!valueop) {
              valueop = val;
              if (gutils->getWidth() > 1) {
                Value *array =
                    UndefValue::get(gutils->getShadowType(val->getType()));
                for (unsigned i = 0; i < gutils->getWidth(); ++i) {
                  array = BuilderZ.CreateInsertValue(array, val, {i});
                }
                valueop = array;
              }
            }
          } else {
            valueop = gutils->invertPointerM(orig_val, BuilderZ, vd);
          }
          gutils->setPtrDiffe(&I, orig_ptr, valueop, BuilderZ, align, start,
                              size, isVolatile, ordering, syncScope, mask,
                              prevNoAlias, prevScopes, needs_writebarrier);
        }
      }

      if (nextStart == storeSize)
        break;
      start = nextStart;
    }

    if (merge) {
      Builder2.CreateBr(merge);
      Builder2.SetInsertPoint(merge);
    }
  }

  void visitGetElementPtrInst(llvm::GetElementPtrInst &gep) {
    eraseIfUnused(gep);
    switch (Mode) {
    case DerivativeMode::ForwardModeSplit:
    case DerivativeMode::ForwardMode:
    case DerivativeMode::ForwardModeError: {
      forwardModeInvertedPointerFallback(gep);
      return;
    }
    default:
      return;
    }
  }

  void visitPHINode(llvm::PHINode &phi) {
    eraseIfUnused(phi);

    switch (Mode) {
    case DerivativeMode::ReverseModePrimal:
    case DerivativeMode::ReverseModeGradient:
    case DerivativeMode::ReverseModeCombined: {
      return;
    }
    case DerivativeMode::ForwardModeSplit:
    case DerivativeMode::ForwardMode:
    case DerivativeMode::ForwardModeError: {
      forwardModeInvertedPointerFallback(phi);
      return;
    }
    }
  }

  void visitCastInst(llvm::CastInst &I) {
    using namespace llvm;

    eraseIfUnused(I);

    switch (Mode) {
    case DerivativeMode::ReverseModePrimal: {
      return;
    }
    case DerivativeMode::ReverseModeGradient:
    case DerivativeMode::ReverseModeCombined: {
      if (gutils->isConstantInstruction(&I))
        return;

      if (I.getType()->isPointerTy() ||
          I.getOpcode() == CastInst::CastOps::PtrToInt)
        return;

      Value *orig_op0 = I.getOperand(0);

      IRBuilder<> Builder2(&I);
      getReverseBuilder(Builder2);

      if (!gutils->isConstantValue(orig_op0)) {
        size_t size = 1;
        if (orig_op0->getType()->isSized())
          size =
              (gutils->newFunc->getParent()->getDataLayout().getTypeSizeInBits(
                   orig_op0->getType()) +
               7) /
              8;
        Type *FT = TR.addingType(size, orig_op0);
        if (!FT && looseTypeAnalysis) {
          if (auto ET = I.getSrcTy()->getScalarType())
            if (ET->isFPOrFPVectorTy()) {
              FT = ET;
              EmitWarning("CannotDeduceType", I,
                          "failed to deduce adding type of cast ", I,
                          " assumed ", FT, " from src");
            }
        }
        if (!FT && looseTypeAnalysis) {
          if (auto ET = I.getDestTy()->getScalarType())
            if (ET->isFPOrFPVectorTy()) {
              FT = ET;
              EmitWarning("CannotDeduceType", I,
                          "failed to deduce adding type of cast ", I,
                          " assumed ", FT, " from dst");
            }
        }
        if (!FT) {
          if (TR.query(orig_op0)[{-1}] == BaseType::Integer &&
              TR.query(&I)[{-1}] == BaseType::Integer)
            return;
          if ((isa<TruncInst>(I) || isa<ZExtInst>(I)) &&
              holdsNoNumber(orig_op0))
            return;
          if (looseTypeAnalysis) {
            if (auto ET = I.getSrcTy()->getScalarType())
              if (ET->isIntOrIntVectorTy()) {
                EmitWarning("CannotDeduceType", I,
                            "failed to deduce adding type of cast ", I,
                            " assumed integral from src");
                return;
              }
          }
          std::string str;
          raw_string_ostream ss(str);
          ss << "Cannot deduce adding type (cast) of " << I;
          EmitNoTypeError(str, I, gutils, Builder2);
        }

        if (FT) {

          Type *dest = adjointType(orig_op0);
          auto rule = [&](Value *dif) {
            if (I.getOpcode() == CastInst::CastOps::FPTrunc ||
                I.getOpcode() == CastInst::CastOps::FPExt) {
              return Builder2.CreateFPCast(dif, dest);
            } else if (I.getOpcode() == CastInst::CastOps::BitCast) {
              return Builder2.CreateBitCast(dif, orig_op0->getType());
            } else if (I.getOpcode() == CastInst::CastOps::Trunc) {
              // TODO CHECK THIS
              return Builder2.CreateZExt(dif, orig_op0->getType());
            } else if (I.getOpcode() == CastInst::CastOps::ZExt) {
              // The extended bits are zero and carry no derivative (e.g. a
              // float widened to be packed into a larger integer)
              return Builder2.CreateTrunc(dif, orig_op0->getType());
            } else {
              std::string s;
              llvm::raw_string_ostream ss(s);
              ss << *I.getParent()->getParent() << "\n";
              ss << "cannot handle above cast " << I << "\n";
              EmitNoDerivativeError(ss.str(), I, gutils, Builder2);
              return (llvm::Value *)UndefValue::get(orig_op0->getType());
            }
          };

          Value *dif = diffe(&I, Builder2);
          Value *diff = applyChainRule(dest, Builder2, rule, dif);

          addToDiffe(orig_op0, diff, Builder2, FT);
        }
      }

      Type *diffTy = gutils->getShadowType(I.getType());
      setDiffe(&I, Constant::getNullValue(diffTy), Builder2);

      break;
    }
    case DerivativeMode::ForwardModeSplit:
    case DerivativeMode::ForwardMode:
    case DerivativeMode::ForwardModeError: {
      forwardModeInvertedPointerFallback(I);
      return;
    }
    }
  }

  void visitSelectInst(llvm::SelectInst &SI) {
    eraseIfUnused(SI);

    switch (Mode) {
    case DerivativeMode::ReverseModePrimal:
      return;
    case DerivativeMode::ReverseModeCombined:
    case DerivativeMode::ReverseModeGradient: {
      if (gutils->isConstantInstruction(&SI))
        return;
      if (SI.getType()->isPointerTy())
        return;
      // A value typed Anything, such as a struct's padding bytes, carries no
      // derivative, so there is nothing to pass back to the operands. The
      // reverse pass skips a phi of such values the same way.
      if (TR.query(&SI)[{-1}] == BaseType::Anything)
        return;
      createSelectInstAdjoint(SI);
      return;
    }
    case DerivativeMode::ForwardModeSplit:
    case DerivativeMode::ForwardMode:
    case DerivativeMode::ForwardModeError: {
      forwardModeInvertedPointerFallback(SI);
      return;
    }
    }
  }

  void createSelectInstAdjoint(llvm::SelectInst &SI) {
    using namespace llvm;

    Type *diffTy = adjointType(&SI);
    Value *op0 = gutils->getNewFromOriginal(SI.getOperand(0));
    Value *orig_op1 = SI.getOperand(1);
    Value *orig_op2 = SI.getOperand(2);

    // TODO fix all the reverse builders
    IRBuilder<> Builder2(&SI);
    getReverseBuilder(Builder2);

    Value *dif1 = nullptr;
    Value *dif2 = nullptr;

    size_t size = 1;
    if (orig_op1->getType()->isSized())
      size = (gutils->newFunc->getParent()->getDataLayout().getTypeSizeInBits(
                  orig_op1->getType()) +
              7) /
             8;

    // A selection between an integer that holds a number and a value of unknown
    // type has no type either. What uses it may drop the adjoint of the number
    // without a message.
    if (SI.getType()->isIntegerTy())
      for (Value *arm : {orig_op1, orig_op2}) {
        if (gutils->isConstantValue(arm))
          continue;
        auto &DL = gutils->oldFunc->getParent()->getDataLayout();
        const TypeTree TT = TR.query(arm), result = TR.query(&SI);
        // One type for the whole arm goes for all of the result, which may only
        // say so for the bytes of one number.
        bool typed = false;
        for (unsigned b = 0; b < size; ++b)
          typed |= result[{(int)b}].isFloat() != nullptr;
        if (typed && TT[{-1}].isKnown())
          continue;
        for (unsigned b = 0, next; b < size; b = next) {
          Type *number = TT[{(int)b}].isFloat();
          next = b + (number ? DL.getTypeStoreSize(number).getFixedValue() : 1);
          if (!number || result[{(int)b}].isKnown())
            continue;
          std::string str;
          raw_string_ostream ss(str);
          ss << "Cannot deduce type of selection " << SI
             << ", which may hold the number at byte " << b << " of " << *arm;
          EmitNoTypeError(ss.str(), SI, gutils, Builder2);
          return;
        }
      }
    // Required loopy phi = [in, BO, BO, ..., BO]
    //  1) phi is only used in this B0
    //  2) BO dominates all latches
    //  3) phi == B0 whenever not coming from preheader [implies 2]
    //  4) [optional but done for ease] one exit to make it easier to
    //  calculation the product at that point
    //  5) BO has no active use in the loop besides phi: only its value after
    //  the loop is differentiated, so its adjoint is not that of an
    //  intermediate iteration
    for (int i = 0; i < 2; i++)
      if (auto P0 = dyn_cast<PHINode>(SI.getOperand(i + 1))) {
        LoopContext lc;
        SmallVector<Instruction *, 4> activeUses;
        for (auto u : P0->users()) {
          if (!gutils->isConstantInstruction(cast<Instruction>(u))) {
            activeUses.push_back(cast<Instruction>(u));
          } else if (retType == DIFFE_TYPE::OUT_DIFF && isa<ReturnInst>(u))
            activeUses.push_back(cast<Instruction>(u));
        }
        if (activeUses.size() == 1 && activeUses[0] == &SI &&
            gutils->getContext(gutils->getNewFromOriginal(P0->getParent()),
                               lc) &&
            gutils->getNewFromOriginal(P0->getParent()) == lc.header) {
          auto L = gutils->OrigLI->getLoopFor(P0->getParent());
          SmallVector<BasicBlock *, 1> Latches;
          L->getLoopLatches(Latches);
          bool allIncoming = true;
          for (auto Latch : Latches) {
            if (&SI != P0->getIncomingValueForBlock(Latch)) {
              allIncoming = false;
              break;
            }
          }
          if (allIncoming) {
            for (auto u : SI.users()) {
              auto UI = cast<Instruction>(u);
              if (UI != P0 && L->contains(UI) &&
                  (!gutils->isConstantInstruction(UI) ||
                   (retType == DIFFE_TYPE::OUT_DIFF && isa<ReturnInst>(UI)))) {
                allIncoming = false;
                break;
              }
            }
          }
          if (allIncoming && lc.exitBlocks.size() == 1) {
            if (!gutils->isConstantValue(SI.getOperand(2 - i))) {
              auto addingType = TR.addingType(size, SI.getOperand(2 - i));
              if (addingType || !looseTypeAnalysis) {
                auto index = gutils->getOrInsertConditionalIndex(
                    gutils->getNewFromOriginal(SI.getOperand(0)), lc, i == 1);
                IRBuilder<> EB(*lc.exitBlocks.begin());
                getReverseBuilder(EB, /*original=*/false);
                Value *inc = lookup(lc.incvar, Builder2);
                if (VectorType *VTy =
                        dyn_cast<VectorType>(SI.getOperand(0)->getType())) {
                  inc = Builder2.CreateVectorSplat(VTy->getElementCount(), inc);
                }
                Value *difSI = diffe(&SI, Builder2);
                Value *isSelected =
                    Builder2.CreateICmpEQ(gutils->lookupM(index, EB), inc);
                Value *dif = applyChainRule(
                    diffTy, Builder2,
                    [&](Value *difSI) {
                      return CreateSelect(Builder2, isSelected, difSI,
                                          Constant::getNullValue(diffTy));
                    },
                    difSI);
                addToDiffe(SI.getOperand(2 - i), dif, Builder2, addingType);
              }
            }
            return;
          }
        }
      }

    Value *cond = nullptr;
    Value *difSI = nullptr;
    if (!gutils->isConstantValue(orig_op1) ||
        !gutils->isConstantValue(orig_op2)) {
      cond = lookup(op0, Builder2);
      difSI = diffe(&SI, Builder2);
    }
    if (!gutils->isConstantValue(orig_op1))
      dif1 = applyChainRule(
          diffTy, Builder2,
          [&](Value *difSI) {
            return CreateSelect(Builder2, cond, difSI,
                                Constant::getNullValue(diffTy),
                                "diffe" + orig_op1->getName());
          },
          difSI);
    if (!gutils->isConstantValue(orig_op2))
      dif2 = applyChainRule(
          diffTy, Builder2,
          [&](Value *difSI) {
            return CreateSelect(Builder2, cond, Constant::getNullValue(diffTy),
                                difSI, "diffe" + orig_op2->getName());
          },
          difSI);

    setDiffe(&SI, Constant::getNullValue(gutils->getShadowType(SI.getType())),
             Builder2);
    if (dif1) {
      Type *addingType = TR.addingType(size, orig_op1);
      if (addingType || !looseTypeAnalysis)
        addToDiffe(orig_op1, dif1, Builder2, addingType);
      else
        llvm::errs() << " warning: assuming integral for " << SI << "\n";
    }
    if (dif2) {
      Type *addingType = TR.addingType(size, orig_op2);
      if (addingType || !looseTypeAnalysis)
        addToDiffe(orig_op2, dif2, Builder2, addingType);
      else
        llvm::errs() << " warning: assuming integral for " << SI << "\n";
    }
  }

  void visitExtractElementInst(llvm::ExtractElementInst &EEI) {
    using namespace llvm;

    eraseIfUnused(EEI);
    switch (Mode) {
    case DerivativeMode::ForwardModeSplit:
    case DerivativeMode::ForwardMode:
    case DerivativeMode::ForwardModeError: {
      forwardModeInvertedPointerFallback(EEI);
      return;
    }
    case DerivativeMode::ReverseModeGradient:
    case DerivativeMode::ReverseModeCombined: {
      if (gutils->isConstantInstruction(&EEI))
        return;
      IRBuilder<> Builder2(&EEI);
      getReverseBuilder(Builder2);

      Value *orig_vec = EEI.getVectorOperand();

      if (!gutils->isConstantValue(orig_vec)) {

        size_t size = 1;
        if (EEI.getType()->isSized())
          size =
              (gutils->newFunc->getParent()->getDataLayout().getTypeSizeInBits(
                   EEI.getType()) +
               7) /
              8;
        auto diff = diffe(&EEI, Builder2);
        if (gutils->getWidth() == 1) {
          Value *sv[] = {gutils->getNewFromOriginal(EEI.getIndexOperand())};
          ((DiffeGradientUtils *)gutils)
              ->addToDiffe(orig_vec, diff, Builder2, TR.addingType(size, &EEI),
                           sv);
        } else {
          for (size_t i = 0; i < gutils->getWidth(); i++) {
            Value *sv[] = {nullptr,
                           gutils->getNewFromOriginal(EEI.getIndexOperand())};
            sv[0] = ConstantInt::get(sv[1]->getType(), i);
            ((DiffeGradientUtils *)gutils)
                ->addToDiffe(orig_vec, gutils->extractMeta(Builder2, diff, i),
                             Builder2, TR.addingType(size, &EEI), sv);
          }
        }
      }
      setDiffe(&EEI,
               Constant::getNullValue(gutils->getShadowType(EEI.getType())),
               Builder2);
      return;
    }
    case DerivativeMode::ReverseModePrimal: {
      return;
    }
    }
  }

  void visitInsertElementInst(llvm::InsertElementInst &IEI) {
    using namespace llvm;

    eraseIfUnused(IEI);

    switch (Mode) {
    case DerivativeMode::ForwardModeSplit:
    case DerivativeMode::ForwardMode:
    case DerivativeMode::ForwardModeError: {
      forwardModeInvertedPointerFallback(IEI);
      return;
    }
    case DerivativeMode::ReverseModeGradient:
    case DerivativeMode::ReverseModeCombined: {
      if (gutils->isConstantInstruction(&IEI))
        return;
      IRBuilder<> Builder2(&IEI);
      getReverseBuilder(Builder2);

      Value *dif1 = diffe(&IEI, Builder2);

      Value *orig_op0 = IEI.getOperand(0);
      Value *orig_op1 = IEI.getOperand(1);
      Value *op2 = gutils->getNewFromOriginal(IEI.getOperand(2));

      size_t size0 = 1;
      if (orig_op0->getType()->isSized())
        size0 =
            (gutils->newFunc->getParent()->getDataLayout().getTypeSizeInBits(
                 orig_op0->getType()) +
             7) /
            8;
      size_t size1 = 1;
      if (orig_op1->getType()->isSized())
        size1 =
            (gutils->newFunc->getParent()->getDataLayout().getTypeSizeInBits(
                 orig_op1->getType()) +
             7) /
            8;

      if (!gutils->isConstantValue(orig_op0)) {
        if (gutils->getWidth() == 1) {
          addToDiffe(orig_op0,
                     Builder2.CreateInsertElement(
                         dif1,
                         Constant::getNullValue(
                             gutils->getShadowType(orig_op1->getType())),
                         lookup(op2, Builder2)),
                     Builder2, TR.addingType(size0, orig_op0));
        } else {
          for (size_t i = 0; i < gutils->getWidth(); i++) {
            Value *sv[] = {ConstantInt::get(op2->getType(), i)};
            ((DiffeGradientUtils *)gutils)
                ->addToDiffe(orig_op0,
                             Builder2.CreateInsertElement(
                                 gutils->extractMeta(Builder2, dif1, i),
                                 Constant::getNullValue(orig_op1->getType()),
                                 lookup(op2, Builder2)),
                             Builder2, TR.addingType(size0, orig_op0), sv);
          }
        }
      }

      if (!gutils->isConstantValue(orig_op1)) {
        if (gutils->getWidth() == 1) {
          addToDiffe(orig_op1,
                     Builder2.CreateExtractElement(dif1, lookup(op2, Builder2)),
                     Builder2, TR.addingType(size1, orig_op1));
        } else {
          for (size_t i = 0; i < gutils->getWidth(); i++) {
            Value *sv[] = {ConstantInt::get(op2->getType(), i)};
            ((DiffeGradientUtils *)gutils)
                ->addToDiffe(orig_op1,
                             Builder2.CreateExtractElement(
                                 gutils->extractMeta(Builder2, dif1, i),
                                 lookup(op2, Builder2)),
                             Builder2, TR.addingType(size1, orig_op1), sv);
          }
        }
      }

      setDiffe(&IEI,
               Constant::getNullValue(gutils->getShadowType(IEI.getType())),
               Builder2);
      return;
    }
    case DerivativeMode::ReverseModePrimal: {
      return;
    }
    }
  }

  /// Add what `loaded`, the adjoint of `SVI`, holds for operand `opnum` in one
  /// or more whole vectors, if the operand holds a number in several elements,
  /// such as a float in two halves. Return false if it does not, or if `SVI`
  /// takes only a part of such a number.
  bool addShuffledNumbers(llvm::ShuffleVectorInst &SVI, unsigned opnum,
                          llvm::Value *loaded, llvm::IRBuilder<> &B) {
    using namespace llvm;
    Value *op = SVI.getOperand(opnum);
    auto VT = cast<FixedVectorType>(op->getType());
    auto &DL = gutils->newFunc->getParent()->getDataLayout();
    size_t bits = DL.getTypeSizeInBits(VT->getElementType());
    size_t size = (DL.getTypeSizeInBits(VT) + 7) / 8;
    auto numbers = TR.numbersIn(op, 0, size);
    if (llvm::all_of(numbers, [&](std::pair<size_t, Type *> number) {
          return DL.getTypeSizeInBits(number.second) <= bits;
        }))
      return false;
    // An element that is taken twice goes into a second vector. Index `none`
    // is a zero.
    int count = VT->getNumElements();
    int none = SVI.getShuffleMask().size();
    SmallVector<SmallVector<int, 8>, 1> vectors;
    for (auto en : llvm::enumerate(SVI.getShuffleMask())) {
      int from = en.value() - (int)opnum * count;
      if (en.value() < 0 || from < 0 || from >= count)
        continue;
      auto free = llvm::find_if(
          vectors, [&](ArrayRef<int> mask) { return mask[from] == none; });
      if (free == vectors.end()) {
        vectors.emplace_back(count, none);
        free = std::prev(vectors.end());
      }
      (*free)[from] = en.index();
    }
    for (ArrayRef<int> mask : vectors)
      for (auto number : numbers) {
        size_t first = number.first * 8 / bits;
        size_t end =
            (number.first * 8 + DL.getTypeSizeInBits(number.second) - 1) /
                bits +
            1;
        if (end > (size_t)count)
          return false;
        auto part = mask.slice(first, end - first);
        if (llvm::is_contained(part, none) &&
            !llvm::all_of(part, [&](int i) { return i == none; }))
          return false;
      }
    for (ArrayRef<int> mask : vectors) {
      auto rule = [&](Value *dif) {
        return B.CreateShuffleVector(
            dif, Constant::getNullValue(dif->getType()), mask);
      };
      addToDiffe(op, applyChainRule(VT, B, rule, loaded), B,
                 TR.addingType(size, op));
    }
    return true;
  }

  void visitShuffleVectorInst(llvm::ShuffleVectorInst &SVI) {
    using namespace llvm;

    eraseIfUnused(SVI);

    switch (Mode) {
    case DerivativeMode::ForwardModeSplit:
    case DerivativeMode::ForwardMode:
    case DerivativeMode::ForwardModeError: {
      forwardModeInvertedPointerFallback(SVI);
      return;
    }
    case DerivativeMode::ReverseModeGradient:
    case DerivativeMode::ReverseModeCombined: {
      if (gutils->isConstantInstruction(&SVI))
        return;
      IRBuilder<> Builder2(&SVI);
      getReverseBuilder(Builder2);

      auto loaded = diffe(&SVI, Builder2);
      auto count =
          cast<VectorType>(SVI.getOperand(0)->getType())->getElementCount();
      assert(!count.isScalable());
      size_t l1 = count.getKnownMinValue();
      bool added[2];
      for (unsigned i = 0; i < 2; i++)
        added[i] = !gutils->isConstantValue(SVI.getOperand(i)) &&
                   addShuffledNumbers(SVI, i, loaded, Builder2);

      for (auto en : llvm::enumerate(SVI.getShuffleMask())) {
        size_t instidx = en.index();
        int maskidx = en.value();
        // A poison or undef mask lane reads no operand element.
#if LLVM_VERSION_MAJOR > 16
        if (maskidx == PoisonMaskElem)
#else
        if (maskidx == UndefMaskElem)
#endif
          continue;
        size_t idx = maskidx;
        auto opnum = (idx < l1) ? 0 : 1;
        auto opidx = (idx < l1) ? idx : (idx - l1);

        if (!gutils->isConstantValue(SVI.getOperand(opnum)) && !added[opnum]) {
          size_t size = 1;
          if (SVI.getOperand(opnum)->getType()->isSized())
            size = (gutils->newFunc->getParent()
                        ->getDataLayout()
                        .getTypeSizeInBits(SVI.getOperand(opnum)->getType()) +
                    7) /
                   8;
          if (gutils->getWidth() == 1) {
            Value *sv[] = {
                ConstantInt::get(Type::getInt32Ty(SVI.getContext()), opidx)};
            Value *toadd = Builder2.CreateExtractElement(loaded, instidx);
            ((DiffeGradientUtils *)gutils)
                ->addToDiffe(SVI.getOperand(opnum), toadd, Builder2,
                             TR.addingType(size, SVI.getOperand(opnum)), sv);
          } else {
            for (size_t i = 0; i < gutils->getWidth(); i++) {
              Value *sv[] = {
                  ConstantInt::get(Type::getInt32Ty(SVI.getContext()), i),
                  ConstantInt::get(Type::getInt32Ty(SVI.getContext()), opidx)};
              Value *toadd = Builder2.CreateExtractElement(
                  GradientUtils::extractMeta(Builder2, loaded, i), instidx);
              ((DiffeGradientUtils *)gutils)
                  ->addToDiffe(SVI.getOperand(opnum), toadd, Builder2,
                               TR.addingType(size, SVI.getOperand(opnum)), sv);
            }
          }
        }
      }
      setDiffe(&SVI,
               Constant::getNullValue(gutils->getShadowType(SVI.getType())),
               Builder2);
      return;
    }
    case DerivativeMode::ReverseModePrimal: {
      return;
    }
    }
  }

  void visitExtractValueInst(llvm::ExtractValueInst &EVI) {
    using namespace llvm;

    eraseIfUnused(EVI);

    if (!gutils->isConstantValue(&EVI) && gutils->isConstantValue(&EVI)) {
      llvm::errs() << *gutils->oldFunc->getParent() << "\n";
      llvm::errs() << EVI << "\n";
      llvm_unreachable("Illegal activity for extractvalue");
    }

    switch (Mode) {
    case DerivativeMode::ForwardModeSplit:
    case DerivativeMode::ForwardMode:
    case DerivativeMode::ForwardModeError: {
      forwardModeInvertedPointerFallback(EVI);
      return;
    }
    case DerivativeMode::ReverseModeGradient:
    case DerivativeMode::ReverseModeCombined: {
      if (gutils->isConstantInstruction(&EVI))
        return;
      if (EVI.getType()->isPointerTy() ||
          isReturnedWithoutAdjoint(EVI, retType))
        return;
      IRBuilder<> Builder2(&EVI);
      getReverseBuilder(Builder2);

      Value *orig_op0 = EVI.getOperand(0);

      auto prediff = diffe(&EVI, Builder2);

      // todo const
      if (!gutils->isConstantValue(orig_op0)) {
        SmallVector<Value *, 4> sv;
        for (auto i : EVI.getIndices())
          sv.push_back(ConstantInt::get(Type::getInt32Ty(EVI.getContext()), i));
        size_t storeSize = 1;
        if (EVI.getType()->isSized())
          storeSize =
              (gutils->newFunc->getParent()->getDataLayout().getTypeSizeInBits(
                   EVI.getType()) +
               7) /
              8;

        unsigned start = 0;
        auto vd = TR.queryOrTrueType(&EVI);
        setUnknownFloats(vd, EVI.getType(),
                         gutils->newFunc->getParent()->getDataLayout());
        setUnknownPointers(vd, EVI.getType(),
                           gutils->newFunc->getParent()->getDataLayout());

        while (1) {
          unsigned nextStart = storeSize;

          auto dt = vd[{-1}];
          for (size_t i = start; i < storeSize; ++i) {
            auto nex = vd[{(int)i}];
            if ((nex == BaseType::Anything && dt.isFloat()) ||
                (dt == BaseType::Anything && nex.isFloat())) {
              nextStart = i;
              break;
            }
            bool Legal = true;
            dt.checkedOrIn(nex, /*PointerIntSame*/ true, Legal);
            if (!Legal) {
              nextStart = i;
              break;
            }
          }
          unsigned size = nextStart - start;
          if (!dt.isKnown()) {
            bool found = false;
            if (looseTypeAnalysis) {
              if (EVI.getType()->isFPOrFPVectorTy()) {
                dt = ConcreteType(EVI.getType()->getScalarType());
                found = true;
              } else if (EVI.getType()->isIntOrIntVectorTy() ||
                         EVI.getType()->isPointerTy()) {
                dt = BaseType::Integer;
                found = true;
              }
            }
            if (!found) {
              std::string str;
              raw_string_ostream ss(str);
              ss << "Cannot deduce type of extract " << EVI << vd.str()
                 << " start: " << start << " size: " << size
                 << " extractSize: " << storeSize;
              EmitNoTypeError(str, EVI, gutils, Builder2);
            }
          }
          if (auto FT = dt.isFloat())
            ((DiffeGradientUtils *)gutils)
                ->addToDiffe(orig_op0, prediff, Builder2, FT, start, size, sv,
                             nullptr, /*ignoreFirstSlicesToDiff*/ sv.size());

          if (nextStart == storeSize)
            break;
          start = nextStart;
        }
      }

      setDiffe(&EVI,
               Constant::getNullValue(gutils->getShadowType(EVI.getType())),
               Builder2);
      return;
    }
    case DerivativeMode::ReverseModePrimal: {
      return;
    }
    }
  }

  void visitInsertValueInst(llvm::InsertValueInst &IVI) {
    using namespace llvm;

    eraseIfUnused(IVI);
    if (gutils->isConstantValue(&IVI))
      return;

    if (Mode == DerivativeMode::ReverseModePrimal)
      return;

    if (Mode == DerivativeMode::ForwardMode ||
        Mode == DerivativeMode::ForwardModeSplit ||
        Mode == DerivativeMode::ForwardModeError) {
      forwardModeInvertedPointerFallback(IVI);
      return;
    }

    bool hasNonPointer = false;
    if (auto st = dyn_cast<StructType>(IVI.getType())) {
      for (unsigned i = 0; i < st->getNumElements(); ++i) {
        if (!st->getElementType(i)->isPointerTy()) {
          hasNonPointer = true;
        }
      }
    } else if (auto at = dyn_cast<ArrayType>(IVI.getType())) {
      if (!at->getElementType()->isPointerTy()) {
        hasNonPointer = true;
      }
    }
    if (!hasNonPointer || isReturnedWithoutAdjoint(IVI, retType))
      return;

    bool floatingInsertion = false;
    if (auto MD = hasMetadata(&IVI, "enzyme_truetype")) {
      auto &DL = gutils->newFunc->getParent()->getDataLayout();
      auto TT = TypeTree::fromTrueTypeMD(
          MD, (DL.getTypeSizeInBits(IVI.getType()) + 7) / 8, DL);
      for (auto &pair : TT.getMapping()) {
        if (pair.second.isFloat()) {
          floatingInsertion = true;
          break;
        }
      }
    } else {
      auto &DL = gutils->newFunc->getParent()->getDataLayout();
      for (InsertValueInst *iv = &IVI;;) {
        Value *inserted = iv->getInsertedValueOperand();
        size_t size0 = 1;
        if (inserted->getType()->isSized() &&
            (inserted->getType()->isIntOrIntVectorTy() ||
             inserted->getType()->isFPOrFPVectorTy()))
          size0 = (DL.getTypeSizeInBits(inserted->getType()) + 7) / 8;
        // What is inserted can hold a number beside something else: an
        // aggregate, or a vector whose other elements are zero, which counts as
        // Anything as a whole. A constant one receives no adjoint.
        if (!gutils->isConstantValue(inserted)) {
          if (TR.anyFloat(inserted, /*anythingIsFloat*/ false)) {
            floatingInsertion = true;
            break;
          }
          auto it = TR.intType(size0, inserted, iv, gutils, /*err*/ nullptr);
          if (it.isFloat() || !it.isKnown()) {
            floatingInsertion = true;
            break;
          }
        }
        Value *val = iv->getAggregateOperand();
        if (gutils->isConstantValue(val))
          break;
        if (auto dc = dyn_cast<InsertValueInst>(val)) {
          iv = dc;
        } else {
          // unsure where this came from, conservatively assume contains float
          floatingInsertion = true;
          break;
        }
      }
    }

    if (!floatingInsertion)
      return;

    // TODO handle pointers
    // TODO type analysis handle structs

    switch (Mode) {
    case DerivativeMode::ForwardModeSplit:
    case DerivativeMode::ForwardMode:
    case DerivativeMode::ForwardModeError:
      assert(0 && "should be handled above");
      return;
    case DerivativeMode::ReverseModeCombined:
    case DerivativeMode::ReverseModeGradient: {
      IRBuilder<> Builder2(&IVI);
      getReverseBuilder(Builder2);

      Value *orig_inserted = IVI.getInsertedValueOperand();
      Value *orig_agg = IVI.getAggregateOperand();

      size_t size0 = 1;
      if (orig_inserted->getType()->isSized())
        size0 =
            (gutils->newFunc->getParent()->getDataLayout().getTypeSizeInBits(
                 orig_inserted->getType()) +
             7) /
            8;

      if (!gutils->isConstantValue(orig_inserted)) {
        auto TT = TR.queryOrTrueType(orig_inserted);

        unsigned start = 0;
        Value *dindex = nullptr;

        auto &dl = gutils->newFunc->getParent()->getDataLayout();
        setUnknownFloats(TT, orig_inserted->getType(), dl);
        setUnknownPointers(TT, orig_inserted->getType(), dl);
        while (1) {
          unsigned nextStart = size0;

          auto dt = TT[{-1}];
          for (size_t i = start; i < size0;) {
            auto nex = TT[{(int)i}];
            if ((nex == BaseType::Anything && dt.isFloat()) ||
                (dt == BaseType::Anything && nex.isFloat())) {
              nextStart = i;
              break;
            }
            bool Legal = true;
            dt.checkedOrIn(nex, /*PointerIntSame*/ true, Legal);
            if (!Legal) {
              nextStart = i;
              break;
            }
            if (auto fltType = dt.isFloat()) {
              i += dl.getTypeSizeInBits(fltType) / 8;
            } else if (nex == BaseType::Pointer) {
              i += dl.getPointerSizeInBits() / 8;
            } else {
              i++;
            }
          }
          Type *flt = dt.isFloat();
          if (!dt.isKnown()) {
            bool found = false;
            if (looseTypeAnalysis) {
              if (orig_inserted->getType()->isFPOrFPVectorTy()) {
                flt = orig_inserted->getType()->getScalarType();
                found = true;
              } else if (orig_inserted->getType()->isIntOrIntVectorTy() ||
                         orig_inserted->getType()->isPointerTy()) {
                flt = nullptr;
                found = true;
              }
            }
            if (!found) {
              std::string str;
              raw_string_ostream ss(str);
              ss << "Cannot deduce type of insertvalue ins " << IVI
                 << " size: " << size0 << " TT: " << TT.str();
              EmitNoTypeError(str, IVI, gutils, Builder2);
            }
          }

          if (flt) {
            if (!dindex) {
              auto rule = [&](Value *prediff) {
                return Builder2.CreateExtractValue(prediff, IVI.getIndices());
              };
              auto prediff = diffe(&IVI, Builder2);
              dindex = applyChainRule(orig_inserted->getType(), Builder2, rule,
                                      prediff);
            }

            ((DiffeGradientUtils *)gutils)
                ->addToDiffe(orig_inserted, dindex, Builder2, flt, start,
                             nextStart - start);
          }
          if (nextStart == size0)
            break;
          start = nextStart;
        }
      }

      size_t size1 = 1;
      if (orig_agg->getType()->isSized())
        size1 =
            (gutils->newFunc->getParent()->getDataLayout().getTypeSizeInBits(
                 orig_agg->getType()) +
             7) /
            8;

      if (!gutils->isConstantValue(orig_agg)) {

        auto &dl = gutils->newFunc->getParent()->getDataLayout();
        TypeTree TT;
        if (auto MD = hasMetadata(&IVI, "enzyme_truetype"))
          TT = TypeTree::fromTrueTypeMD(MD, size1, dl);
        else
          TT = TR.queryOrTrueType(orig_agg);
        setUnknownFloats(TT, orig_agg->getType(), dl);
        setUnknownPointers(TT, orig_agg->getType(), dl);

        unsigned start = 0;

        Value *dindex = nullptr;

        while (1) {
          unsigned nextStart = size1;

          auto dt = TT[{-1}];
          for (size_t i = start; i < size1;) {
            auto nex = TT[{(int)i}];
            if ((nex == BaseType::Anything && dt.isFloat()) ||
                (dt == BaseType::Anything && nex.isFloat())) {
              nextStart = i;
              break;
            }
            bool Legal = true;
            dt.checkedOrIn(nex, /*PointerIntSame*/ true, Legal);
            if (!Legal) {
              nextStart = i;
              break;
            }
            if (auto fltType = dt.isFloat()) {
              i += dl.getTypeSizeInBits(fltType) / 8;
            } else if (nex == BaseType::Pointer) {
              i += dl.getPointerSizeInBits() / 8;
            } else {
              i++;
            }
          }
          Type *flt = dt.isFloat();
          if (!dt.isKnown()) {
            bool found = false;
            if (looseTypeAnalysis) {
              if (orig_agg->getType()->isFPOrFPVectorTy()) {
                flt = orig_agg->getType()->getScalarType();
                found = true;
              } else if (orig_agg->getType()->isIntOrIntVectorTy() ||
                         orig_agg->getType()->isPointerTy()) {
                flt = nullptr;
                found = true;
              }
            }
            if (!found) {
              std::string str;
              raw_string_ostream ss(str);
              ss << "Cannot deduce type of insertvalue agg " << IVI
                 << " start: " << start << " size: " << size1
                 << " TT: " << TT.str();
              EmitNoTypeError(str, IVI, gutils, Builder2);
            }
          }

          if (flt) {
            if (!dindex) {
              auto rule = [&](Value *prediff) {
                return Builder2.CreateInsertValue(
                    prediff, Constant::getNullValue(orig_inserted->getType()),
                    IVI.getIndices());
              };
              auto prediff = diffe(&IVI, Builder2);
              dindex =
                  applyChainRule(orig_agg->getType(), Builder2, rule, prediff);
            }
            ((DiffeGradientUtils *)gutils)
                ->addToDiffe(orig_agg, dindex, Builder2, flt, start,
                             nextStart - start);
          }
          if (nextStart == size1)
            break;
          start = nextStart;
        }
      }

      setDiffe(&IVI,
               Constant::getNullValue(gutils->getShadowType(IVI.getType())),
               Builder2);
      return;
    }
    case DerivativeMode::ReverseModePrimal: {
      return;
    }
    }
  }

  void getReverseBuilder(llvm::IRBuilder<> &Builder2, bool original = true) {
    ((GradientUtils *)gutils)->getReverseBuilder(Builder2, original);
  }

  void getForwardBuilder(llvm::IRBuilder<> &Builder2) {
    ((GradientUtils *)gutils)->getForwardBuilder(Builder2);
  }

  llvm::Value *diffe(llvm::Value *val, llvm::IRBuilder<> &Builder) {
    assert(Mode != DerivativeMode::ReverseModePrimal);
    return ((DiffeGradientUtils *)gutils)->diffe(val, Builder);
  }

  void setDiffe(llvm::Value *val, llvm::Value *dif,
                llvm::IRBuilder<> &Builder) {
    assert(Mode != DerivativeMode::ReverseModePrimal);
    ((DiffeGradientUtils *)gutils)->setDiffe(val, dif, Builder);
  }

  /// Unwraps a vector derivative from its internal representation and applies a
  /// function f to each element. Return values of f are collected and wrapped.
  template <typename Func, typename... Args>
  llvm::Value *applyChainRule(llvm::Type *diffType, llvm::IRBuilder<> &Builder,
                              Func rule, Args... args) {
    return ((GradientUtils *)gutils)
        ->applyChainRule(diffType, Builder, rule, args...);
  }

  /// Unwraps a vector derivative from its internal representation and applies a
  /// function f to each element.
  template <typename Func, typename... Args>
  void applyChainRule(llvm::IRBuilder<> &Builder, Func rule, Args... args) {
    ((GradientUtils *)gutils)->applyChainRule(Builder, rule, args...);
  }

  /// Unwraps an collection of constant vector derivatives from their internal
  /// representations and applies a function f to each element.
  template <typename Func>
  void applyChainRule(llvm::ArrayRef<llvm::Value *> diffs,
                      llvm::IRBuilder<> &Builder, Func rule) {
    ((GradientUtils *)gutils)->applyChainRule(diffs, Builder, rule);
  }

  /// Number of scalar leaves in T, saturating just above the by-value limit.
  static unsigned countScalarFields(llvm::Type *T) {
    unsigned limit = EnzymeMaxTapeFieldsByValue + 1;
    if (auto ST = llvm::dyn_cast<llvm::StructType>(T)) {
      unsigned n = 0;
      for (auto E : ST->elements()) {
        n += countScalarFields(E);
        if (n >= limit)
          return limit;
      }
      return n;
    }
    if (auto AT = llvm::dyn_cast<llvm::ArrayType>(T)) {
      uint64_t n =
          AT->getNumElements() * countScalarFields(AT->getElementType());
      return n >= limit ? limit : (unsigned)n;
    }
    return 1;
  }

  bool shouldFree() {
    assert(Mode == DerivativeMode::ReverseModeCombined ||
           Mode == DerivativeMode::ReverseModeGradient ||
           Mode == DerivativeMode::ForwardModeSplit);
    return ((DiffeGradientUtils *)gutils)->FreeMemory;
  }

  llvm::SmallVector<llvm::SelectInst *, 4>
  addToDiffe(llvm::Value *val, llvm::Value *dif, llvm::IRBuilder<> &Builder,
             llvm::Type *T, llvm::Value *mask = nullptr) {
    return ((DiffeGradientUtils *)gutils)
        ->addToDiffe(val, dif, Builder, T, /*idxs*/ {}, mask);
  }

  llvm::Value *lookup(llvm::Value *val, llvm::IRBuilder<> &Builder) {
    return gutils->lookupM(val, Builder);
  }

  llvm::Type *adjointType(llvm::Value *val) {
    return static_cast<DiffeGradientUtils *>(gutils)->adjointType(val);
  }

  // Only extend the values used in the derivative formula. The original
  // computation and its cached operands retain their original precision.
  llvm::Value *lookupForAdjoint(llvm::BinaryOperator &BO, llvm::Value *val,
                                llvm::IRBuilder<> &B) {
    auto *operand = lookup(val, B);
    auto *ty = adjointType(&BO);
    return ty == BO.getType() ? operand : B.CreateFPExt(operand, ty);
  }

  void visitBinaryOperator(llvm::BinaryOperator &BO) {
    eraseIfUnused(BO);

    if (BO.getOpcode() == llvm::Instruction::FDiv &&
        (Mode == DerivativeMode::ReverseModeGradient ||
         Mode == DerivativeMode::ReverseModeCombined) &&
        !gutils->isConstantValue(&BO) &&
        // The loop shortcut divides by a product in primal precision.
        // Use the ordinary per-iteration rule for a wide adjoint instead.
        adjointType(&BO) == BO.getType()) {
      using namespace llvm;
      // Required loopy phi = [in, BO, BO, ..., BO]
      //  1) phi is only used in this B0
      //  2) BO dominates all latches
      //  3) phi == B0 whenever not coming from preheader [implies 2]
      //  4) [optional but done for ease] one exit to make it easier to
      //  calculation the product at that point
      //  5) BO has no active use in the loop besides phi: only its value after
      //  the loop is differentiated, so its adjoint is not that of an
      //  intermediate iteration
      Value *orig_op0 = BO.getOperand(0);
      if (auto P0 = dyn_cast<PHINode>(orig_op0)) {
        LoopContext lc;
        SmallVector<Instruction *, 4> activeUses;
        for (auto u : P0->users()) {
          if (!gutils->isConstantInstruction(cast<Instruction>(u))) {
            activeUses.push_back(cast<Instruction>(u));
          } else if (retType == DIFFE_TYPE::OUT_DIFF && isa<ReturnInst>(u)) {
            activeUses.push_back(cast<Instruction>(u));
          }
        }
        if (activeUses.size() == 1 && activeUses[0] == &BO &&
            gutils->getContext(gutils->getNewFromOriginal(P0->getParent()),
                               lc) &&
            gutils->getNewFromOriginal(P0->getParent()) == lc.header) {
          auto L = gutils->OrigLI->getLoopFor(P0->getParent());
          SmallVector<BasicBlock *, 1> Latches;
          L->getLoopLatches(Latches);
          bool allIncoming = true;
          for (auto Latch : Latches) {
            if (&BO != P0->getIncomingValueForBlock(Latch)) {
              allIncoming = false;
              break;
            }
          }
          if (allIncoming) {
            for (auto u : BO.users()) {
              auto UI = cast<Instruction>(u);
              if (UI != P0 && L->contains(UI) &&
                  (!gutils->isConstantInstruction(UI) ||
                   (retType == DIFFE_TYPE::OUT_DIFF && isa<ReturnInst>(UI)))) {
                allIncoming = false;
                break;
              }
            }
          }
          if (allIncoming && lc.exitBlocks.size() == 1) {

            IRBuilder<> Builder2(&BO);
            getReverseBuilder(Builder2);

            Value *orig_op1 = BO.getOperand(1);

            Value *dif1 = nullptr;
            Value *idiff = diffe(&BO, Builder2);

            Type *addingType = BO.getType();

            if (!gutils->isConstantValue(orig_op1)) {
              IRBuilder<> EB(*lc.exitBlocks.begin());
              getReverseBuilder(EB, /*original=*/false);
              Value *Pstart = P0->getIncomingValueForBlock(
                  gutils->getOriginalFromNew(lc.preheader));
              if (gutils->isConstantValue(Pstart)) {
                Value *lop0 = lookup(gutils->getNewFromOriginal(&BO), EB);
                Value *lop1 =
                    lookup(gutils->getNewFromOriginal(orig_op1), Builder2);
                auto rule = [&](Value *idiff) {
                  auto res = createDivision(
                      Builder2,
                      Builder2.CreateFNeg(Builder2.CreateFMul(idiff, lop0)),
                      lop1);
                  return protectZero(gutils->strongZeroFor(&BO), Builder2,
                                     idiff, res, {lop0}, {lop1}, idiff);
                };
                dif1 =
                    applyChainRule(orig_op1->getType(), Builder2, rule, idiff);
              } else {
                auto product = gutils->getOrInsertTotalMultiplicativeProduct(
                    gutils->getNewFromOriginal(orig_op1), lc);
                IRBuilder<> EB(*lc.exitBlocks.begin());
                getReverseBuilder(EB, /*original=*/false);
                Value *s = lookup(gutils->getNewFromOriginal(Pstart), Builder2);
                Value *lop0 = lookup(product, EB);
                Value *lop1 =
                    lookup(gutils->getNewFromOriginal(orig_op1), Builder2);
                auto rule = [&](Value *idiff) {
                  auto res = createDivision(
                      Builder2,
                      Builder2.CreateFNeg(Builder2.CreateFMul(
                          s, createDivision(Builder2, idiff, lop0))),
                      lop1);
                  return protectZero(gutils->strongZeroFor(&BO), Builder2,
                                     idiff, res, {s}, {lop0, lop1}, idiff);
                };
                dif1 =
                    applyChainRule(orig_op1->getType(), Builder2, rule, idiff);
              }
              addToDiffe(orig_op1, dif1, Builder2, addingType);
            }
            return;
          }
        }
      }
    }

    {
      using namespace llvm;
      switch (BO.getOpcode()) {
#include "BinopDerivatives.inc"
      default:
        break;
      }
    }

    switch (Mode) {
    case DerivativeMode::ReverseModeGradient:
    case DerivativeMode::ReverseModeCombined:
      if (gutils->isConstantInstruction(&BO))
        return;
      createBinaryOperatorAdjoint(BO);
      break;
    case DerivativeMode::ForwardMode:
    case DerivativeMode::ForwardModeError:
    case DerivativeMode::ForwardModeSplit:
      createBinaryOperatorDual(BO);
      break;
    case DerivativeMode::ReverseModePrimal:
      return;
    }
  }

  /// Whether no byte of the integer `val` is part of a number, so that it has
  /// no derivative: each is Integer, or Anything, as a struct's padding bytes
  /// are.
  bool holdsNoNumber(llvm::Value *val) {
    if (!val->getType()->isIntegerTy())
      return false;
    auto &dl = gutils->oldFunc->getParent()->getDataLayout();
    int size = (dl.getTypeSizeInBits(val->getType()) + 7) / 8;
    const TypeTree type = TR.query(val);
    for (int i = 0; i < size; i++) {
      auto CT = type[{i}];
      if (CT != BaseType::Integer && CT != BaseType::Anything)
        return false;
    }
    return true;
  }

  void createBinaryOperatorAdjoint(llvm::BinaryOperator &BO) {
    if (gutils->isConstantInstruction(&BO)) {
      return;
    }
    using namespace llvm;

    // What was taken out of a number and an integer packed together, or is yet
    // to be put into such a value.
    if (holdsNoNumber(&BO) || isReturnedWithoutAdjoint(BO, retType))
      return;

    IRBuilder<> Builder2(&BO);
    getReverseBuilder(Builder2);

    Value *orig_op0 = BO.getOperand(0);
    Value *orig_op1 = BO.getOperand(1);

    Value *dif0 = nullptr;
    Value *dif1 = nullptr;
    Value *idiff = diffe(&BO, Builder2);

    Type *addingType = BO.getType();

    int number = keepsNumberIn(BO);
    if (number != -1) {
      setDiffe(&BO, Constant::getNullValue(gutils->getShadowType(BO.getType())),
               Builder2);
      Value *x = BO.getOperand(number);
      if (!gutils->isConstantValue(x)) {
        auto &DL = gutils->oldFunc->getParent()->getDataLayout();
        auto integers = bitsOfKnownType(TR.query(x), x->getType(), {},
                                        /*numbers*/ false, DL);
        MaskFloatLanes rule{Builder2,
                            ConstantInt::get(BO.getContext(), ~integers)};
        size_t size = (DL.getTypeSizeInBits(x->getType()) + 7) / 8;
        addToDiffe(x, applyChainRule(x->getType(), Builder2, rule, idiff),
                   Builder2, TR.addingType(size, x));
      }
      return;
    }

    switch (BO.getOpcode()) {
    case Instruction::LShr: {
      if (!gutils->isConstantValue(orig_op0)) {
        if (auto ci = dyn_cast<ConstantInt>(orig_op1)) {
          size_t size = 1;
          if (orig_op0->getType()->isSized())
            size = (gutils->newFunc->getParent()
                        ->getDataLayout()
                        .getTypeSizeInBits(orig_op0->getType()) +
                    7) /
                   8;

          if (Type *flt = TR.addingType(size, orig_op0)) {
            auto bits = gutils->newFunc->getParent()
                            ->getDataLayout()
                            .getTypeAllocSizeInBits(flt);
            if (ci->getSExtValue() >= (int64_t)bits &&
                ci->getSExtValue() % bits == 0) {
              auto rule = [&](Value *idiff) {
                return Builder2.CreateShl(idiff, ci);
              };
              dif0 = applyChainRule(orig_op0->getType(), Builder2, rule, idiff);
              addingType = flt;
              goto done;
            }
          }
        }
      }
      if (looseTypeAnalysis) {
        llvm::errs() << "warning: binary operator is integer and constant: "
                     << BO << "\n";
        // if loose type analysis, assume this integer and is constant
        return;
      }
      goto def;
    }
    case Instruction::AShr: {
      if (looseTypeAnalysis) {
        llvm::errs() << "warning: binary operator is integer and constant: "
                     << BO << "\n";
        // if loose type analysis, assume this integer and is constant
        return;
      }
      goto def;
    }
    case Instruction::And: {
      // If & against 0b10000000000 and a float the result is 0
      auto &dl = gutils->oldFunc->getParent()->getDataLayout();

      // Selecting whole packed float lanes is linear and self-adjoint.
      for (unsigned i = 0; i < 2; ++i) {
        auto CI = dyn_cast<ConstantInt>(BO.getOperand(i));
        Value *x = BO.getOperand(1 - i);
        Type *FT = TR.query(x).allFloat(x, dl);
        if (!CI || !FT ||
            !masksWholeLanes(CI->getValue(), dl.getTypeSizeInBits(FT)))
          continue;
        setDiffe(&BO,
                 Constant::getNullValue(gutils->getShadowType(BO.getType())),
                 Builder2);
        if (!gutils->isConstantValue(x)) {
          MaskFloatLanes rule{Builder2, CI};
          addToDiffe(x, applyChainRule(x->getType(), Builder2, rule, idiff),
                     Builder2, FT);
        }
        return;
      }

      auto FT = TR.query(&BO).allFloat(&BO, dl);
      auto eFT = FT;
      if (FT)
        for (int i = 0; i < 2; ++i) {
          auto CI = dyn_cast<ConstantInt>(BO.getOperand(i));
          if (CI && dl.getTypeSizeInBits(eFT) ==
                        dl.getTypeSizeInBits(CI->getType())) {
            if (eFT->isDoubleTy() && CI->getValue() == -134217728) {
              setDiffe(
                  &BO,
                  Constant::getNullValue(gutils->getShadowType(BO.getType())),
                  Builder2);
              // Derivative is zero (equivalent to rounding as just chopping off
              // bits of mantissa), no update
              return;
            }
          }
        }
      // & against 0b01111111111 is fabs: the operand receives the adjoint,
      // negated where the operand is negative, as llvm.fabs's rule gives
      if (FT)
        for (int i = 0; i < 2; ++i) {
          Type *vFT = nullptr;
          if (!clearsOnlyTopBit(BO.getOperand(i), eFT, dl, &vFT))
            continue;
          setDiffe(&BO,
                   Constant::getNullValue(gutils->getShadowType(BO.getType())),
                   Builder2);
          Value *x = BO.getOperand(1 - i);
          if (!gutils->isConstantValue(x)) {
            auto isNeg = Builder2.CreateFCmpOLT(
                Builder2.CreateBitCast(
                    lookup(gutils->getNewFromOriginal(x), Builder2), vFT),
                Constant::getNullValue(vFT));
            auto rule = [&](Value *idiff) {
              auto ext = Builder2.CreateBitCast(idiff, vFT);
              auto res = CreateSelect(Builder2, isNeg, Builder2.CreateFNeg(ext),
                                      ext);
              return Builder2.CreateBitCast(res, BO.getType());
            };
            auto bc = applyChainRule(x->getType(), Builder2, rule, idiff);
            addToDiffe(x, bc, Builder2, vFT);
          }
          return;
        }
      if (looseTypeAnalysis) {
        llvm::errs() << "warning: binary operator is integer and constant: "
                     << BO << "\n";
        // if loose type analysis, assume this integer and is constant
        return;
      }
      goto def;
    }
    case Instruction::Xor: {
      auto &dl = gutils->oldFunc->getParent()->getDataLayout();

      auto FT = TR.query(&BO).allFloat(&BO, dl);
      auto eFT = FT;
      // If ^ against 0b10000000000 and a float the result is a float
      if (FT)
        for (int i = 0; i < 2; ++i) {
          if (containsOnlyAtMostTopBit(BO.getOperand(i), eFT, dl, &FT)) {
            setDiffe(
                &BO,
                Constant::getNullValue(gutils->getShadowType(BO.getType())),
                Builder2);
            auto isZero = Builder2.CreateICmpEQ(
                lookup(gutils->getNewFromOriginal(BO.getOperand(i)), Builder2),
                Constant::getNullValue(BO.getType()));
            auto rule = [&](Value *idiff) {
              auto ext = Builder2.CreateBitCast(idiff, FT);
              auto neg = Builder2.CreateFNeg(ext);
              neg = CreateSelect(Builder2, isZero, ext, neg);
              neg = Builder2.CreateBitCast(neg, BO.getType());
              return neg;
            };
            auto bc = applyChainRule(BO.getOperand(1 - i)->getType(), Builder2,
                                     rule, idiff);
            addToDiffe(BO.getOperand(1 - i), bc, Builder2, FT);
            return;
          }
        }
      if (looseTypeAnalysis) {
        llvm::errs() << "warning: binary operator is integer and constant: "
                     << BO << "\n";
        // if loose type analysis, assume this integer and is constant
        return;
      }
      goto def;
    }
    case Instruction::Or: {
      auto &dl = gutils->oldFunc->getParent()->getDataLayout();

      // Packing of bit fields, e.g. two floats into one integer
      // (zext + shl + or): each operand receives its own bit field.
      if (isStructurallyDisjointOr(orig_op0, orig_op1)) {
        size_t size = (dl.getTypeSizeInBits(BO.getType()) + 7) / 8;
        // The two may hold numbers of different types.
        Type *flts[2] = {TR.addingType(size, orig_op0),
                         TR.addingType(size, orig_op1)};
        Type *flt = flts[0] ? flts[0] : flts[1];
        if (!flt)
          flt = TR.addingType(size, &BO);
        if (flt) {
          setDiffe(&BO,
                   Constant::getNullValue(gutils->getShadowType(BO.getType())),
                   Builder2);
          for (int i = 0; i < 2; ++i) {
            Value *op = BO.getOperand(i);
            if (gutils->isConstantValue(op) || holdsNoNumber(op))
              continue;
            auto keep =
                ConstantInt::get(BO.getType(), ~structurallyZeroBits(op));
            auto rule = [&](Value *idiff) {
              return Builder2.CreateAnd(idiff, keep);
            };
            Value *d = applyChainRule(BO.getType(), Builder2, rule, idiff);
            addToDiffe(op, d, Builder2, flts[i] ? flts[i] : flt);
          }
          return;
        }
      }

      auto FT = TR.query(&BO).allFloat(&BO, dl);
      auto eFT = FT;
      // If & against 0b10000000000 and a float the result is a float
      if (FT)
        for (int i = 0; i < 2; ++i) {
          auto CI = dyn_cast<ConstantInt>(BO.getOperand(i));
          if (auto CV = dyn_cast<ConstantVector>(BO.getOperand(i))) {
            CI = dyn_cast_or_null<ConstantInt>(CV->getSplatValue());
            FT = VectorType::get(FT, CV->getType()->getElementCount());
          }
          if (auto CV = dyn_cast<ConstantDataVector>(BO.getOperand(i))) {
            CI = dyn_cast_or_null<ConstantInt>(CV->getSplatValue());
            FT = VectorType::get(FT, CV->getType()->getElementCount());
          }
          if (CI && dl.getTypeSizeInBits(eFT) ==
                        dl.getTypeSizeInBits(CI->getType())) {
            auto AP = CI->getValue();
            bool validXor = false;
#if LLVM_VERSION_MAJOR > 16
            if (AP.isZero())
#else
            if (AP.isNullValue())
#endif
            {
              validXor = true;
            } else if (
                !AP.isNegative() &&
                ((eFT->isFloatTy()
#if LLVM_VERSION_MAJOR > 16
                  && (AP & ~0b01111111100000000000000000000000ULL).isZero()
#else
                  && (AP & ~0b01111111100000000000000000000000ULL).isNullValue()
#endif
                      ) ||
                 (eFT->isDoubleTy()
#if LLVM_VERSION_MAJOR > 16
                  &&
                  (AP &
                   ~0b0111111111110000000000000000000000000000000000000000000000000000ULL)
                      .isZero()
#else
                  &&
                  (AP &
                   ~0b0111111111110000000000000000000000000000000000000000000000000000ULL)
                      .isNullValue()
#endif
                      ))) {
              validXor = true;
            }
            if (validXor) {
              setDiffe(
                  &BO,
                  Constant::getNullValue(gutils->getShadowType(BO.getType())),
                  Builder2);

              auto arg = lookup(
                  gutils->getNewFromOriginal(BO.getOperand(1 - i)), Builder2);

              auto rule = [&](Value *idiff) {
                auto prev = Builder2.CreateOr(arg, BO.getOperand(i));
                prev = Builder2.CreateSub(prev, arg, "", /*NUW*/ true,
                                          /*NSW*/ false);
                uint64_t num = 0;
                if (eFT->isFloatTy()) {
                  num = 127ULL << 23;
                } else {
                  assert(eFT->isDoubleTy());
                  num = 1023ULL << 52;
                }
                prev = Builder2.CreateAdd(
                    prev, ConstantInt::get(prev->getType(), num, false), "",
                    /*NUW*/ true, /*NSW*/ true);
                auto prevFP = Builder2.CreateBitCast(prev, FT);
                auto idiffFP = Builder2.CreateBitCast(idiff, FT);
                prev = Builder2.CreateBitCast(
                    checkedMul(gutils->strongZeroFor(&BO), Builder2, idiffFP,
                               prevFP),
                    prev->getType());
                return prev;
              };

              Value *prev = applyChainRule(BO.getOperand(1 - i)->getType(),
                                           Builder2, rule, idiff);
              addToDiffe(BO.getOperand(1 - i), prev, Builder2, FT);
              return;
            }
          }
        }
      if (looseTypeAnalysis) {
        llvm::errs() << "warning: binary operator is integer and constant: "
                     << BO << "\n";
        // if loose type analysis, assume this integer or is constant
        return;
      }
      goto def;
    }
    case Instruction::Shl: {
      if (!gutils->isConstantValue(orig_op0)) {
        if (auto ci = dyn_cast<ConstantInt>(orig_op1)) {
          size_t size = 1;
          if (orig_op0->getType()->isSized())
            size = (gutils->newFunc->getParent()
                        ->getDataLayout()
                        .getTypeSizeInBits(orig_op0->getType()) +
                    7) /
                   8;

          if (Type *flt = TR.addingType(size, orig_op0)) {
            auto bits = gutils->newFunc->getParent()
                            ->getDataLayout()
                            .getTypeAllocSizeInBits(flt);
            if (ci->getSExtValue() >= (int64_t)bits &&
                ci->getSExtValue() % bits == 0) {
              auto rule = [&](Value *idiff) {
                return Builder2.CreateLShr(idiff, ci);
              };
              dif0 = applyChainRule(orig_op0->getType(), Builder2, rule, idiff);
              addingType = flt;
              goto done;
            }
          }
        }
      }
      if (looseTypeAnalysis) {
        llvm::errs() << "warning: binary operator is integer and constant: "
                     << BO << "\n";
        // if loose type analysis, assume this integer is constant
        return;
      }
      goto def;
    }
    case Instruction::UDiv:
    case Instruction::URem:
    case Instruction::SRem:
    case Instruction::SDiv:
    case Instruction::Mul:
    case Instruction::Sub:
    case Instruction::Add: {
      if (looseTypeAnalysis) {
        llvm::errs()
            << "warning: binary operator is integer and assumed constant: "
            << BO << "\n";
        // if loose type analysis, assume this integer add is constant
        return;
      }
      goto def;
    }
    default:
    def:;
      std::string s;
      llvm::raw_string_ostream ss(s);
      ss << *gutils->oldFunc << "\n";
      for (auto &arg : gutils->oldFunc->args()) {
        ss << " constantarg[" << arg << "] = " << gutils->isConstantValue(&arg)
           << " type: " << TR.query(&arg).str() << " - vals: {";
        for (auto v : TR.knownIntegralValues(&arg))
          ss << v << ",";
        ss << "}\n";
      }
      for (auto &BB : *gutils->oldFunc)
        for (auto &I : BB) {
          ss << " constantinst[" << I
             << "] = " << gutils->isConstantInstruction(&I)
             << " val:" << gutils->isConstantValue(&I)
             << " type: " << TR.query(&I).str() << "\n";
        }
      ss << "cannot handle unknown binary operator: " << BO << "\n";
      EmitNoDerivativeError(ss.str(), BO, gutils, Builder2);
    }

  done:;
    if (dif0 || dif1)
      setDiffe(&BO, Constant::getNullValue(gutils->getShadowType(BO.getType())),
               Builder2);
    if (dif0)
      addToDiffe(orig_op0, dif0, Builder2, addingType);
    if (dif1)
      addToDiffe(orig_op1, dif1, Builder2, addingType);
  }

  void createBinaryOperatorDual(llvm::BinaryOperator &BO) {
    using namespace llvm;

    if (gutils->isConstantInstruction(&BO)) {
      forwardModeInvertedPointerFallback(BO);
      return;
    }

    IRBuilder<> Builder2(&BO);
    getForwardBuilder(Builder2);

    Value *orig_op0 = BO.getOperand(0);
    Value *orig_op1 = BO.getOperand(1);

    bool constantval0 = gutils->isConstantValue(orig_op0);
    bool constantval1 = gutils->isConstantValue(orig_op1);

    // The shadow has the integers beside the number, too.
    int number = keepsNumberIn(BO);
    if (number != -1) {
      Value *x = BO.getOperand(number);
      auto rule = [&](Value *d) {
        return Builder2.CreateBinOp(BO.getOpcode(), d,
                                    BO.getOperand(1 - number));
      };
      setDiffe(&BO,
               gutils->isConstantValue(x)
                   ? Constant::getNullValue(gutils->getShadowType(BO.getType()))
                   : applyChainRule(BO.getType(), Builder2, rule,
                                    diffe(x, Builder2)),
               Builder2);
      return;
    }

    switch (BO.getOpcode()) {
    case Instruction::And: {
      // If & against 0b10000000000 and a float the result is 0
      auto &dl = gutils->oldFunc->getParent()->getDataLayout();
      Type *diffTy = gutils->getShadowType(BO.getType());

      for (unsigned i = 0; i < 2; ++i) {
        auto CI = dyn_cast<ConstantInt>(BO.getOperand(i));
        Value *x = BO.getOperand(1 - i);
        Type *FT = TR.query(x).allFloat(x, dl);
        if (!CI || !FT ||
            !masksWholeLanes(CI->getValue(), dl.getTypeSizeInBits(FT)))
          continue;
        if (gutils->isConstantValue(x)) {
          setDiffe(&BO, Constant::getNullValue(diffTy), Builder2);
        } else {
          MaskFloatLanes rule{Builder2, CI};
          setDiffe(
              &BO,
              applyChainRule(BO.getType(), Builder2, rule, diffe(x, Builder2)),
              Builder2);
        }
        return;
      }

      auto FT = TR.query(&BO).allFloat(&BO, dl);
      auto eFT = FT;
      if (FT)
        for (int i = 0; i < 2; ++i) {
          auto CI = dyn_cast<ConstantInt>(BO.getOperand(i));
          if (CI && dl.getTypeSizeInBits(eFT) ==
                        dl.getTypeSizeInBits(CI->getType())) {
            if (eFT->isDoubleTy() && CI->getValue() == -134217728) {
              setDiffe(&BO, Constant::getNullValue(diffTy), Builder2);
              // Derivative is zero (equivalent to rounding as just chopping off
              // bits of mantissa), no update
              return;
            }
          }
        }
      // & against 0b01111111111 is fabs: the tangent is the operand's,
      // negated where the operand is negative, as llvm.fabs's rule gives
      if (FT)
        for (int i = 0; i < 2; ++i) {
          Type *vFT = nullptr;
          if (!clearsOnlyTopBit(BO.getOperand(i), eFT, dl, &vFT))
            continue;
          Value *x = BO.getOperand(1 - i);
          if (gutils->isConstantValue(x)) {
            setDiffe(&BO, Constant::getNullValue(diffTy), Builder2);
            return;
          }
          auto isNeg = Builder2.CreateFCmpOLT(
              Builder2.CreateBitCast(gutils->getNewFromOriginal(x), vFT),
              Constant::getNullValue(vFT));
          auto rule = [&](Value *dx) {
            auto ext = Builder2.CreateBitCast(dx, vFT);
            auto res =
                CreateSelect(Builder2, isNeg, Builder2.CreateFNeg(ext), ext);
            return Builder2.CreateBitCast(res, BO.getType());
          };
          setDiffe(&BO,
                   applyChainRule(BO.getType(), Builder2, rule,
                                  diffe(x, Builder2)),
                   Builder2);
          return;
        }
      if (looseTypeAnalysis) {
        forwardModeInvertedPointerFallback(BO);
        llvm::errs() << "warning: binary operator is integer and constant: "
                     << BO << "\n";
        // if loose type analysis, assume this integer and is constant
        return;
      }
      goto def;
    }
    case Instruction::Xor: {
      auto &dl = gutils->oldFunc->getParent()->getDataLayout();

      auto FT = TR.query(&BO).allFloat(&BO, dl);
      auto eFT = FT;

      Value *dif[2] = {constantval0 ? nullptr : diffe(orig_op0, Builder2),
                       constantval1 ? nullptr : diffe(orig_op1, Builder2)};

      // If ^ against 0b10000000000 and a float the result is a float
      if (FT)
        for (int i = 0; i < 2; ++i) {
          if (containsOnlyAtMostTopBit(BO.getOperand(i), eFT, dl, &FT) &&
              dif[1 - i] && !dif[i]) {
            auto isZero = Builder2.CreateICmpEQ(
                gutils->getNewFromOriginal(BO.getOperand(i)),
                Constant::getNullValue(BO.getType()));
            auto rule = [&](Value *idiff) {
              auto ext = Builder2.CreateBitCast(idiff, FT);
              auto neg = Builder2.CreateFNeg(ext);
              neg = CreateSelect(Builder2, isZero, ext, neg);
              neg = Builder2.CreateBitCast(neg, BO.getType());
              return neg;
            };
            auto bc = applyChainRule(BO.getOperand(1 - i)->getType(), Builder2,
                                     rule, dif[1 - i]);
            setDiffe(&BO, bc, Builder2);
            return;
          }
        }
      if (looseTypeAnalysis) {
        forwardModeInvertedPointerFallback(BO);
        llvm::errs() << "warning: binary operator is integer and constant: "
                     << BO << "\n";
        // if loose type analysis, assume this integer and is constant
        return;
      }
      goto def;
    }
    case Instruction::Or: {
      auto &dl = gutils->oldFunc->getParent()->getDataLayout();

      Value *dif[2] = {constantval0 ? nullptr : diffe(orig_op0, Builder2),
                       constantval1 ? nullptr : diffe(orig_op1, Builder2)};

      // Packing of bit fields, e.g. two floats into one integer
      // (zext + shl + or): the shadows are packed the same way.
      if (isStructurallyDisjointOr(orig_op0, orig_op1)) {
        Value *res;
        if (dif[0] && dif[1]) {
          auto rule = [&](Value *d0, Value *d1) {
            return Builder2.CreateOr(d0, d1);
          };
          res = applyChainRule(BO.getType(), Builder2, rule, dif[0], dif[1]);
        } else {
          res = dif[0] ? dif[0] : dif[1];
        }
        setDiffe(&BO, res, Builder2);
        return;
      }

      auto FT = TR.query(&BO).allFloat(&BO, dl);
      auto eFT = FT;
      // If & against 0b10000000000 and a float the result is a float
      if (FT)
        for (int i = 0; i < 2; ++i) {
          auto CI = dyn_cast<ConstantInt>(BO.getOperand(i));
          if (auto CV = dyn_cast<ConstantVector>(BO.getOperand(i))) {
            CI = dyn_cast_or_null<ConstantInt>(CV->getSplatValue());
            FT = VectorType::get(FT, CV->getType()->getElementCount());
          }
          if (auto CV = dyn_cast<ConstantDataVector>(BO.getOperand(i))) {
            CI = dyn_cast_or_null<ConstantInt>(CV->getSplatValue());
            FT = VectorType::get(FT, CV->getType()->getElementCount());
          }
          if (CI && dl.getTypeSizeInBits(eFT) ==
                        dl.getTypeSizeInBits(CI->getType())) {
            auto AP = CI->getValue();
            bool validXor = false;
#if LLVM_VERSION_MAJOR > 16
            if (AP.isZero())
#else
            if (AP.isNullValue())
#endif
            {
              validXor = true;
            } else if (
                !AP.isNegative() &&
                ((eFT->isFloatTy()
#if LLVM_VERSION_MAJOR > 16
                  && (AP & ~0b01111111100000000000000000000000ULL).isZero()
#else
                  && (AP & ~0b01111111100000000000000000000000ULL).isNullValue()
#endif
                      ) ||
                 (eFT->isDoubleTy()
#if LLVM_VERSION_MAJOR > 16
                  &&
                  (AP &
                   ~0b0111111111110000000000000000000000000000000000000000000000000000ULL)
                      .isZero()
#else
                  &&
                  (AP &
                   ~0b0111111111110000000000000000000000000000000000000000000000000000ULL)
                      .isNullValue()
#endif
                      ))) {
              validXor = true;
            }
            if (validXor) {
              auto rule = [&](Value *difi) {
                auto arg = gutils->getNewFromOriginal(BO.getOperand(1 - i));
                auto prev = Builder2.CreateOr(arg, BO.getOperand(i));
                prev = Builder2.CreateSub(prev, arg, "", /*NUW*/ true,
                                          /*NSW*/ false);
                uint64_t num = 0;
                if (eFT->isFloatTy()) {
                  num = 127ULL << 23;
                } else {
                  assert(eFT->isDoubleTy());
                  num = 1023ULL << 52;
                }
                prev = Builder2.CreateAdd(
                    prev, ConstantInt::get(prev->getType(), num, false), "",
                    /*NUW*/ true, /*NSW*/ true);
                auto prevFP = Builder2.CreateBitCast(prev, FT);
                auto difiFP = Builder2.CreateBitCast(difi, FT);
                prev = Builder2.CreateBitCast(
                    checkedMul(gutils->strongZeroFor(&BO), Builder2, difiFP,
                               prevFP),
                    prev->getType());

                return prev;
              };

              auto diffe =
                  applyChainRule(BO.getType(), Builder2, rule, dif[1 - i]);
              setDiffe(&BO, diffe, Builder2);
              return;
            }
          }
        }
      if (looseTypeAnalysis) {
        forwardModeInvertedPointerFallback(BO);
        llvm::errs() << "warning: binary operator is integer and constant: "
                     << BO << "\n";
        // if loose type analysis, assume this integer or is constant
        return;
      }
      goto def;
    }
    case Instruction::LShr: {
      if (!gutils->isConstantValue(orig_op0)) {
        if (auto ci = dyn_cast<ConstantInt>(orig_op1)) {
          size_t size = 1;
          if (orig_op0->getType()->isSized())
            size = (gutils->newFunc->getParent()
                        ->getDataLayout()
                        .getTypeSizeInBits(orig_op0->getType()) +
                    7) /
                   8;

          if (Type *flt = TR.addingType(size, orig_op0)) {
            auto bits = gutils->newFunc->getParent()
                            ->getDataLayout()
                            .getTypeAllocSizeInBits(flt);
            if (ci->getSExtValue() >= (int64_t)bits &&
                ci->getSExtValue() % bits == 0) {
              auto rule = [&](Value *idiff) {
                return Builder2.CreateLShr(idiff, ci);
              };
              auto dif = applyChainRule(orig_op0->getType(), Builder2, rule,
                                        diffe(orig_op0, Builder2));
              setDiffe(&BO, dif, Builder2);
              return;
            }
          }
        }
      }
      if (looseTypeAnalysis) {
        forwardModeInvertedPointerFallback(BO);
        llvm::errs() << "warning: binary operator is integer and constant: "
                     << BO << "\n";
        // if loose type analysis, assume this integer or is constant
        return;
      }
      goto def;
    }
    case Instruction::Shl: {
      // Shift of a value holding floats by a multiple of the float size
      // (e.g. to pack two floats into one integer): shift the shadow as well.
      if (!gutils->isConstantValue(orig_op0)) {
        if (auto ci = dyn_cast<ConstantInt>(orig_op1)) {
          size_t size = 1;
          if (orig_op0->getType()->isSized())
            size = (gutils->newFunc->getParent()
                        ->getDataLayout()
                        .getTypeSizeInBits(orig_op0->getType()) +
                    7) /
                   8;

          if (Type *flt = TR.addingType(size, orig_op0)) {
            auto bits = gutils->newFunc->getParent()
                            ->getDataLayout()
                            .getTypeAllocSizeInBits(flt);
            if (ci->getSExtValue() >= (int64_t)bits &&
                ci->getSExtValue() % bits == 0) {
              auto rule = [&](Value *idiff) {
                return Builder2.CreateShl(idiff, ci);
              };
              auto dif = applyChainRule(orig_op0->getType(), Builder2, rule,
                                        diffe(orig_op0, Builder2));
              setDiffe(&BO, dif, Builder2);
              return;
            }
          }
        }
      }
      if (looseTypeAnalysis) {
        forwardModeInvertedPointerFallback(BO);
        llvm::errs() << "warning: binary operator is integer and constant: "
                     << BO << "\n";
        // if loose type analysis, assume this integer is constant
        return;
      }
      goto def;
    }
    case Instruction::AShr:
    case Instruction::SDiv:
    case Instruction::UDiv:
    case Instruction::SRem:
    case Instruction::URem:
    case Instruction::Mul:
    case Instruction::Sub:
    case Instruction::Add: {
      if (looseTypeAnalysis) {
        forwardModeInvertedPointerFallback(BO);
        llvm::errs() << "warning: binary operator is integer and constant: "
                     << BO << "\n";
        // if loose type analysis, assume this integer add is constant
        return;
      }
      goto def;
    }
    default:
    def:;
      std::string s;
      llvm::raw_string_ostream ss(s);
      ss << *gutils->oldFunc << "\n";
      for (auto &arg : gutils->oldFunc->args()) {
        ss << " constantarg[" << arg << "] = " << gutils->isConstantValue(&arg)
           << " type: " << TR.query(&arg).str() << " - vals: {";
        for (auto v : TR.knownIntegralValues(&arg))
          ss << v << ",";
        ss << "}\n";
      }
      for (auto &BB : *gutils->oldFunc)
        for (auto &I : BB) {
          ss << " constantinst[" << I
             << "] = " << gutils->isConstantInstruction(&I)
             << " val:" << gutils->isConstantValue(&I)
             << " type: " << TR.query(&I).str() << "\n";
        }
      ss << "cannot handle unknown binary operator: " << BO << "\n";
      auto rval = EmitNoDerivativeError(ss.str(), BO, gutils, Builder2);
      if (!rval)
        rval = Constant::getNullValue(gutils->getShadowType(BO.getType()));
      auto ifound = gutils->invertedPointers.find(&BO);
      if (!gutils->isConstantValue(&BO)) {
        if (ifound != gutils->invertedPointers.end()) {
          auto placeholder = cast<PHINode>(&*ifound->second);
          gutils->invertedPointers.erase(ifound);
          gutils->replaceAWithB(placeholder, rval);
          gutils->erase(placeholder);
          gutils->invertedPointers.insert(std::make_pair(
              (const Value *)&BO, InvertedPointerVH(gutils, rval)));
        }
      } else {
        assert(ifound == gutils->invertedPointers.end());
      }
      break;
    }
  }

  void visitMemSetInst(llvm::MemSetInst &MS) { visitMemSetCommon(MS); }

  /// The types of the size bytes at ptr as the value ptr is a constant offset
  /// into describes them, or an empty tree when ptr is no such offset. LLVM
  /// zeroes or copies a run of adjacent fields of a record with one call, and
  /// may address that call from an earlier field's pointer (field 0 plus 8
  /// bytes). Type analysis gives a field's pointer only the field's own bytes,
  /// so such an address has no type past the pointer, while the record's tree
  /// types every byte of the run.
  TypeTree typeFromPointerBase(llvm::Value *ptr, size_t size) {
    using namespace llvm;
    auto &DL = gutils->oldFunc->getParent()->getDataLayout();
    int64_t offset = 0;
    Value *base = GetPointerBaseWithConstantOffset(ptr, offset, DL);
    if (!base || base == ptr || offset < 0 || offset > INT_MAX)
      return TypeTree();
    return TR.query(base).Data0().ShiftIndices(DL, (int)offset, size, 0);
  }

  /// The types of the size bytes at ptr when ptr lies a run-time multiple of
  /// a stride past a base pointer whose bytes all hold one type, or an empty
  /// tree. LLVM's loop idiom pass turns a loop that copies records of an array
  /// into one memcpy per row, at an offset known only at run time (row k of
  /// rows of n records of 16 bytes starts 16 * n * k bytes in). Type analysis
  /// gives such an address no type past the pointer. The known zero low bits of
  /// the offset give the stride, a power of two: when type analysis knows the
  /// first stride bytes of the base, and every byte it knows of the base has
  /// the same type, the address holds that type too.
  TypeTree typeFromStridedBase(llvm::Value *ptr, size_t size) {
    using namespace llvm;
    auto &DL = gutils->oldFunc->getParent()->getDataLayout();
    if (!ptr->getType()->isPointerTy())
      return TypeTree();
    unsigned BitWidth = DL.getIndexTypeSizeInBits(ptr->getType());
    APInt constOffset(BitWidth, 0);
    unsigned strideBits = 64;
    bool variable = false;
    Value *base = ptr;
    while (true) {
      if (auto CI = dyn_cast<CastInst>(base)) {
        if (CI->getOpcode() != Instruction::BitCast &&
            CI->getOpcode() != Instruction::AddrSpaceCast)
          break;
        base = CI->getOperand(0);
        continue;
      }
      auto gep = dyn_cast<GEPOperator>(base);
      if (!gep ||
          DL.getIndexTypeSizeInBits(gep->getPointerOperandType()) != BitWidth)
        break;
#if LLVM_VERSION_MAJOR >= 20
      SmallMapVector<Value *, APInt, 4> VariableOffsets;
#else
      MapVector<Value *, APInt> VariableOffsets;
#endif
      APInt gepOffset(BitWidth, 0);
      if (!collectOffset(gep, DL, BitWidth, VariableOffsets, gepOffset))
        return TypeTree();
      constOffset += gepOffset;
      for (auto &pair : VariableOffsets) {
        if (pair.second.isZero())
          continue;
        unsigned bits =
            computeKnownBits(pair.first, DL).countMinTrailingZeros() +
            KnownBits::makeConstant(pair.second).countMinTrailingZeros();
        strideBits = std::min(strideBits, bits);
        variable = true;
      }
      base = gep->getPointerOperand();
    }
    // A stride past one page is no evidence of a record layout.
    if (!variable || strideBits > 12)
      return TypeTree();
    int64_t stride = (int64_t)1 << strideBits;

    TypeTree baseTT = TR.query(base).Data0();
    ConcreteType elt(BaseType::Unknown);
    for (const auto &pair : baseTT.getMapping()) {
      // What a byte points to is not what the byte holds.
      if (pair.first.size() != 1)
        continue;
      if (pair.second == BaseType::Anything)
        return TypeTree();
      if (!elt.isKnown())
        elt = pair.second;
      else if (elt != pair.second)
        return TypeTree();
    }
    if (!elt.isKnown())
      return TypeTree();

    int64_t width = 1;
    if (auto FT = elt.isFloat())
      width = (int64_t)(DL.getTypeSizeInBits(FT) / 8);
    else if (elt == BaseType::Pointer)
      width = (int64_t)DL.getPointerSize();
    if (width <= 0 || stride % width != 0)
      return TypeTree();
    int64_t start = ((constOffset.getSExtValue() % stride) + stride) % stride;
    if (start % width != 0 || (size > 1 && size % width != 0))
      return TypeTree();
    // Every element of the base's first stride bytes must be known.
    for (int64_t i = 0; i < stride; i += width)
      if (baseTT[{(int)i}] != elt)
        return TypeTree();

    TypeTree Result;
    for (size_t i = 0; i < size; i += width)
      Result.insert({(int)i}, elt);
    return Result;
  }

  /// After unrolling, a[i * N + k] may be indexed as (a + k)[i * N].
  /// A constant displacement alone does not distinguish an array from an
  /// unrelated field. Look for an independent walk of a by one element of
  /// the same type, for example in the remainder loop.
  bool hasUnitStrideIndex(llvm::Value *array, llvm::Type *element) {
    using namespace llvm;
    auto SE = gutils->OrigSE;
    if (!SE)
      return false;
    auto entry = unitStrideElements.try_emplace(array);
    if (entry.second) {
      for (auto U : array->users()) {
        auto G = dyn_cast<GetElementPtrInst>(U);
        if (!G || G->getFunction() != gutils->oldFunc || !G->isInBounds() ||
            G->getNumIndices() != 1 ||
            !G->getOperand(1)->getType()->isIntegerTy())
          continue;
        auto AR = dyn_cast<SCEVAddRecExpr>(SE->getSCEV(G->getOperand(1)));
        if (AR && AR->getStepRecurrence(*SE)->isOne())
          entry.first->second.insert(G->getSourceElementType());
      }
    }
    return entry.first->second.count(element);
  }

  // Width of an entry in an indexed array's layout. Type analysis records
  // integers byte by byte, and a pointer or a float at its first byte.
  static uint64_t indexedWidth(ConcreteType CT, const llvm::DataLayout &DL) {
    if (auto FT = CT.isFloat())
      return DL.getTypeSizeInBits(FT) / 8;
    if (CT == BaseType::Pointer)
      return DL.getPointerSize();
    if (CT == BaseType::Integer)
      return 1;
    return 0;
  }

  /// The types of the size bytes at ptr when ptr indexes an array at a
  /// run-time index, as type analysis knows them of the array's elements, or
  /// an empty tree. A record appended to an in-place array,
  /// `data[n++] = {f, nullptr, nullptr}`, zeroes its two pointer fields with
  /// one memset at `getelementptr [64 x T], data, 0, n` plus 8. Type analysis
  /// knows the fields of data[0], where the program reads them, but nothing at
  /// a run-time n. Each run-time index of a getelementptr steps by the size of
  /// the element it indexes (by a constant multiple of that for an index that
  /// is itself a constant multiple), so the address lies as many bytes into its
  /// element as the address with every run-time index zero lies into its own.
  /// The array is taken to hold one layout, repeating with that period, only
  /// when every byte type analysis knows of the array agrees with it. Its
  /// bounds are the indexed array's, or, for an index of the getelementptr's
  /// pointer operand, every byte from that pointer on. The call takes the
  /// layout's types where it has them; it is refused when it starts or ends
  /// inside a value. The array is the pointer operand of the getelementptr
  /// nearest ptr with a run-time index; every getelementptr between them adds
  /// a constant. For an unrolled access, recover the original array below.
  TypeTree typeFromIndexedArray(llvm::Value *ptr, size_t size) {
    using namespace llvm;
    auto &DL = gutils->oldFunc->getParent()->getDataLayout();
    if (!ptr->getType()->isPointerTy())
      return TypeTree();
    unsigned BitWidth = DL.getIndexTypeSizeInBits(ptr->getType());
    // A period past one page is no evidence of a record layout.
    const uint64_t MaxPeriod = 4096;
    // ptr minus array when every run-time index is zero.
    APInt constOffset(BitWidth, 0);
    Value *array = nullptr;
    uint64_t period = 0;
    // The bytes past array that hold the indexed array; regionEnd 0 when
    // unbounded.
    uint64_t regionStart = 0, regionEnd = 0;
    Value *base = ptr;
    while (true) {
      if (auto CI = dyn_cast<CastInst>(base)) {
        if (CI->getOpcode() != Instruction::BitCast &&
            CI->getOpcode() != Instruction::AddrSpaceCast)
          break;
        base = CI->getOperand(0);
        continue;
      }
      auto gep = dyn_cast<GEPOperator>(base);
      if (!gep ||
          DL.getIndexTypeSizeInBits(gep->getPointerOperandType()) != BitWidth)
        break;
      APInt gepOffset(BitWidth, 0);
      if (gep->accumulateConstantOffset(DL, gepOffset)) {
        constOffset += gepOffset;
        base = gep->getPointerOperand();
        continue;
      }
      Type *Cur = gep->getSourceElementType();
      bool seenVariable = false;
      for (unsigned i = 1, e = gep->getNumOperands(); i < e; i++) {
        Value *Idx = gep->getOperand(i);
        uint64_t eltSize;
        uint64_t count = 0;
        if (i == 1) {
          if (isa<ScalableVectorType>(Cur) || !Cur->isSized())
            return TypeTree();
          eltSize = DL.getTypeAllocSize(Cur).getKnownMinValue();
        } else if (auto ST = dyn_cast<StructType>(Cur)) {
          auto CI = dyn_cast<ConstantInt>(Idx);
          if (!CI)
            return TypeTree();
          unsigned field = (unsigned)CI->getZExtValue();
          gepOffset +=
              APInt(BitWidth, DL.getStructLayout(ST)->getElementOffset(field));
          Cur = ST->getElementType(field);
          continue;
        } else if (auto AT = dyn_cast<ArrayType>(Cur)) {
          Cur = AT->getElementType();
          if (isa<ScalableVectorType>(Cur) || !Cur->isSized())
            return TypeTree();
          eltSize = DL.getTypeAllocSize(Cur).getKnownMinValue();
          count = AT->getNumElements();
        } else {
          // A vector's elements need not lie a whole allocation apart.
          return TypeTree();
        }
        if (auto CI = dyn_cast<ConstantInt>(Idx)) {
          gepOffset += CI->getValue().sextOrTrunc(BitWidth) * eltSize;
          continue;
        }
        APInt prefix = gepOffset;
        APInt scale(BitWidth, eltSize);
        // An index that is a constant multiple of a run-time value, or a
        // run-time value plus a constant, steps by that multiple.
        Value *V = Idx;
        while (auto BO = dyn_cast<BinaryOperator>(V)) {
          auto C = dyn_cast<ConstantInt>(BO->getOperand(1));
          if (!C)
            break;
          APInt CV = C->getValue().sextOrTrunc(BitWidth);
          if (BO->getOpcode() == Instruction::Mul)
            scale *= CV;
          else if (BO->getOpcode() == Instruction::Shl &&
                   C->getValue().ult(BitWidth))
            scale <<= (unsigned)C->getZExtValue();
          else if (BO->getOpcode() == Instruction::Add)
            gepOffset += scale * CV;
          else
            break;
          V = BO->getOperand(0);
        }
        if (scale.isNegative())
          scale.negate();
        if (scale.isZero() || scale.ugt(MaxPeriod))
          return TypeTree();
        uint64_t step = scale.getZExtValue();
        uint64_t a = period, b = step;
        while (b) {
          uint64_t t = a % b;
          a = b;
          b = t;
        }
        period = a;
        if (!seenVariable) {
          seenVariable = true;
          if (prefix.isNegative() || prefix.ugt(INT_MAX))
            return TypeTree();
          regionStart = prefix.getZExtValue();
          regionEnd = i == 1 ? 0 : regionStart + count * eltSize;
        }
      }
      constOffset += gepOffset;
      array = gep->getPointerOperand();
      break;
    }
    if (!array || period == 0 || period > MaxPeriod)
      return TypeTree();

    TypeTree arrayTT = TR.query(array).Data0();
    bool unrolled = false;
    if (!arrayTT.isKnownPastPointer()) {
      // The shifted base has no layout of its own. Only move back within
      // one stride, in whole elements, keeping any allocation header out
      // of the array. Use the actual walk's element size as the period.
      auto indexed = cast<GEPOperator>(base);
      auto shift = dyn_cast<GEPOperator>(array);
      if (indexed->getNumIndices() != 1 || !indexed->isInBounds() || !shift ||
          !shift->isInBounds() || shift->getNumIndices() != 1)
        return TypeTree();
      Type *element = indexed->getSourceElementType();
      auto allocSize = DL.getTypeAllocSize(element);
      if (allocSize.isScalable())
        return TypeTree();
      uint64_t bytes = allocSize.getFixedValue();
      APInt offset(BitWidth, 0);
      if (!bytes || period % bytes || size > bytes ||
          constOffset.ugt(bytes - size) ||
          !shift->accumulateConstantOffset(DL, offset) || offset.isNegative() ||
          offset.isZero() || offset.uge(period) ||
          offset.getZExtValue() % bytes ||
          !hasUnitStrideIndex(shift->getPointerOperand(), element))
        return TypeTree();
      arrayTT = TR.query(shift->getPointerOperand()).Data0();
      period = bytes;
      unrolled = true;
    }

    auto position = [&](int64_t o) -> uint64_t {
      int64_t p = (int64_t)period;
      return (uint64_t)((((o - (int64_t)regionStart) % p) + p) % p);
    };
    // The type of the value starting at each byte of one period, and for each
    // byte the byte its value starts at.
    SmallVector<ConcreteType, 32> Layout(period,
                                         ConcreteType(BaseType::Unknown));
    SmallVector<int64_t, 32> Start(period, -1);
    for (const auto &pair : arrayTT.getMapping()) {
      // What a byte points to is not what the byte holds.
      if (pair.first.size() != 1)
        continue;
      int64_t o = pair.first[0];
      // A type at every offset: the strided rule's case.
      if (o < 0)
        return TypeTree();
      if ((uint64_t)o < regionStart || (regionEnd && (uint64_t)o >= regionEnd))
        continue;
      uint64_t w = indexedWidth(pair.second, DL);
      if (w == 0)
        return TypeTree();
      uint64_t p = position(o);
      // A value across two periods: the elements are not of this size.
      if (p + w > period)
        return TypeTree();
      for (uint64_t b = p; b < p + w; b++) {
        if (Start[b] == -1) {
          Start[b] = (int64_t)p;
          Layout[b] = pair.second;
        } else if (Start[b] != (int64_t)p || Layout[b] != pair.second)
          return TypeTree();
      }
    }

    TypeTree Result;
    if (constOffset.sgt(INT32_MAX) || constOffset.slt(INT32_MIN))
      return TypeTree();
    int64_t first = constOffset.getSExtValue();
    for (uint64_t k = 0; k < size;) {
      uint64_t p = position(first + (int64_t)k);
      // A byte type analysis knows of no element, as it would leave it
      // unknown in a tree of the call's own.
      if (Start[p] == -1) {
        // Never extrapolate a partially known range to another lane.
        if (unrolled)
          return TypeTree();
        k++;
        continue;
      }
      // The call starts in the middle of a value.
      if (Start[p] != (int64_t)p)
        return TypeTree();
      uint64_t w = indexedWidth(Layout[p], DL);
      if (k + w > size)
        return TypeTree();
      Result.insert({(int)k}, Layout[p]);
      k += w;
    }
    return Result;
  }

  // What the element type of an indexed address declares at one byte.
  enum class DeclaredByte { Unknown, Number, Padding, Other };

  // The type of the element that ptr indexes, if it is a record. LLVM may move
  // a constant offset into the base: &a[i + 1].x becomes &(&a[1].x)[i], and
  // the element type then does not describe the bytes at ptr.
  static llvm::StructType *indexedRecord(llvm::Value *ptr) {
    using namespace llvm;
    auto stripCasts = [](Value *V) {
      while (isa<BitCastOperator>(V) || isa<AddrSpaceCastOperator>(V))
        V = cast<Operator>(V)->getOperand(0);
      return V;
    };
    auto gep = dyn_cast<GEPOperator>(stripCasts(ptr));
    if (!gep)
      return nullptr;
    auto record = dyn_cast<StructType>(gep->getResultElementType());
    for (auto outer = gep; record;) {
      auto start = stripCasts(outer->getPointerOperand());
      // Each address that this chooses from may have the offset.
      if (isa<PHINode>(start) || isa<SelectInst>(start))
        return nullptr;
      auto base = dyn_cast<GEPOperator>(start);
      if (!base)
        break;
      // An array starts with its first element, and a record with its first
      // field.
      Type *first = base->getResultElementType();
      while (first != outer->getSourceElementType()) {
        if (auto AT = dyn_cast<ArrayType>(first))
          first = AT->getElementType();
        else if (auto ST = dyn_cast<StructType>(first)) {
          if (ST->getNumElements() == 0)
            return nullptr;
          first = ST->getElementType(0);
        } else
          return nullptr;
      }
      outer = base;
    }
    return record;
  }

  // Number: a floating-point field of the type FT starts at this byte.
  // The members of a union share their bytes, so its one LLVM type says
  // nothing. The same holds for a record that has lost its name.
  static DeclaredByte declaredByte(llvm::StructType *record, uint64_t offset,
                                   llvm::Type *FT, const llvm::DataLayout &DL) {
    using namespace llvm;
    if (!record)
      return DeclaredByte::Unknown;
    Type *T = record;
    if (!T->isSized() || DL.getTypeAllocSize(T).isScalable())
      return DeclaredByte::Other;
    while (true) {
      if (offset >= DL.getTypeAllocSize(T).getFixedValue())
        return DeclaredByte::Other;
      if (auto ST = dyn_cast<StructType>(T)) {
        if (!ST->isLiteral() &&
            (!ST->hasName() || startsWith(ST->getName(), "union.")))
          return DeclaredByte::Other;
        auto layout = DL.getStructLayout(ST);
        // For a byte of padding, this is the field before it.
        auto field = layout->getElementContainingOffset(offset);
        offset -= (uint64_t)layout->getElementOffset(field);
        T = ST->getElementType(field);
        if (offset >= DL.getTypeAllocSize(T).getFixedValue())
          return DeclaredByte::Padding;
      } else if (auto AT = dyn_cast<ArrayType>(T)) {
        T = AT->getElementType();
        offset %= DL.getTypeAllocSize(T).getFixedValue();
      } else {
        if (offset >= DL.getTypeStoreSize(T).getFixedValue())
          return DeclaredByte::Padding;
        return offset == 0 && FT && T == FT ? DeclaredByte::Number
                                            : DeclaredByte::Other;
      }
    }
  }

  // For a[i] = b[j], TBAA may describe only the last integer or pointer
  // in the record. Otherwise the transfer would treat the unknown bytes
  // before it as part of that field too. Add the numbers there, but only
  // when nothing else is missing but padding, and the layouts agree on whole
  // values. The record's own type has to declare each number, too: plain
  // bytes may hold a number in one element and a pointer in another.
  static void completeIndexedCopy(TypeTree &known, const TypeTree &dst,
                                  const TypeTree &src, llvm::Value *dstPtr,
                                  llvm::Value *srcPtr, size_t size,
                                  const llvm::DataLayout &DL) {
    if (!dst.isKnownPastPointer() && !src.isKnownPastPointer())
      return;
    llvm::StructType *records[] = {indexedRecord(dstPtr),
                                   indexedRecord(srcPtr)};
    // Whether one record declares this, and the other does not contradict it.
    auto declares = [&](size_t offset, llvm::Type *FT, DeclaredByte expected) {
      bool found = false;
      for (auto record : records) {
        auto declared = declaredByte(record, offset, FT, DL);
        if (declared == expected)
          found = true;
        else if (declared != DeclaredByte::Unknown)
          return false;
      }
      return found;
    };
    llvm::SmallVector<std::pair<int, ConcreteType>, 8> missing;
    bool named = false; // Whether TBAA names an integer or a pointer.
    size_t end = 0;
    for (size_t i = 0; i < size; ++i) {
      auto current = known[{(int)i}];
      named |= current == BaseType::Integer || current == BaseType::Pointer;
      auto type = current;
      for (const auto *array : {&dst, &src}) {
        auto entry = (*array)[{(int)i}];
        if (!entry.isKnown())
          continue;
        if (type.isKnown() && entry != type)
          return;
        type = entry;
      }
      if (i < end) {
        if (type.isKnown())
          return; // A field starts in the middle of another one.
        continue;
      }
      if (!type.isKnown() && declares(i, nullptr, DeclaredByte::Padding))
        continue;
      auto width = indexedWidth(type, DL);
      if (!width || width > size - i)
        return;
      end = i + width;
      if (!current.isKnown()) {
        // An integer or a pointer that TBAA leaves out would lose its shadow
        // to the numbers beside it.
        if (!type.isFloat() ||
            !declares(i, type.isFloat(), DeclaredByte::Number))
          return;
        missing.emplace_back((int)i, type);
      }
    }
    if (!named)
      return;
    for (const auto &entry : missing)
      known.insert({entry.first}, entry.second);
  }

  /// The record a pointer's TBAA declares it to point to: N where the tag of
  /// a load of the pointer, or of a store of it, accesses a "p1 N". A phi or
  /// select that nothing declares is declared N when every value it chooses,
  /// null aside, is. So is a pointer to N advanced by the bytes between two
  /// pointers to N, a whole number of records: a vector grown into a new
  /// buffer appends at new + (end - begin). Empty when nothing declares it,
  /// when two declarations differ, and for a char pointer, which may point
  /// into anything.
  llvm::StringRef declaredRecord(llvm::Value *ptr) {
    using namespace llvm;
    StringRef Found;
    SmallPtrSet<Value *, 8> Seen;
    SmallVector<Value *, 8> Todo = {ptr};
    // Past this many pointers the declaration is not worth the walk.
    unsigned Budget = 64;
    while (!Todo.empty()) {
      Value *Cur = Todo.pop_back_val();
      while (isa<BitCastOperator>(Cur) || isa<AddrSpaceCastOperator>(Cur))
        Cur = cast<Operator>(Cur)->getOperand(0);
      if (isa<ConstantPointerNull>(Cur) || isa<UndefValue>(Cur))
        continue;
      if (!Seen.insert(Cur).second)
        continue;
      if (Budget-- == 0)
        return StringRef();
      SmallVector<const MDNode *, 2> Tags;
      if (auto LI = dyn_cast<LoadInst>(Cur))
        Tags.push_back(LI->getMetadata(LLVMContext::MD_tbaa));
      for (User *U : Cur->users())
        if (auto SI = dyn_cast<StoreInst>(U))
          if (SI->getValueOperand() == Cur)
            Tags.push_back(SI->getMetadata(LLVMContext::MD_tbaa));
      StringRef Here;
      for (auto Tag : Tags) {
        StringRef Name = getAccessTypeNameTBAA(Tag);
        if (!Name.consume_front("p1 ") || Name.empty())
          continue;
        if (Here.empty())
          Here = Name;
        else if (Here != Name)
          return StringRef();
      }
      if (!Here.empty()) {
        if (Found.empty())
          Found = Here;
        else if (Found != Here)
          return StringRef();
        continue;
      }
      if (auto PN = dyn_cast<PHINode>(Cur)) {
        for (Value *In : PN->incoming_values())
          Todo.push_back(In);
        continue;
      }
      if (auto Sel = dyn_cast<SelectInst>(Cur)) {
        Todo.push_back(Sel->getTrueValue());
        Todo.push_back(Sel->getFalseValue());
        continue;
      }
      if (auto GEP = dyn_cast<GEPOperator>(Cur))
        if (GEP->getNumIndices() == 1 &&
            GEP->getSourceElementType()->isIntegerTy(8))
          if (auto Diff = dyn_cast<BinaryOperator>(GEP->getOperand(1)))
            if (Diff->getOpcode() == Instruction::Sub) {
              auto End = dyn_cast<PtrToIntOperator>(Diff->getOperand(0));
              auto Begin = dyn_cast<PtrToIntOperator>(Diff->getOperand(1));
              if (End && Begin) {
                Todo.push_back(GEP->getPointerOperand());
                Todo.push_back(End->getPointerOperand());
                Todo.push_back(Begin->getPointerOperand());
                continue;
              }
            }
      return StringRef();
    }
    if (Found == "omnipotent char")
      return StringRef();
    return Found;
  }

  /// The types of the size bytes at ptr when ptr lies a constant offset into
  /// a record the program's TBAA declares, as type analysis knows them of the
  /// other pointers declared to that record in this function, or an empty
  /// tree. A loop that appends a record { f, nullptr, nullptr } to a
  /// std::vector zeroes its two pointer fields with one memset 8 bytes past
  /// the vector's end, which the loop carries in a phi. Type analysis knows
  /// the record's fields at the vector's begin, where the program reads them,
  /// but nothing past the end: both are declared pointers to the record.
  TypeTree typeFromDeclaredRecord(llvm::Value *ptr, size_t size) {
    using namespace llvm;
    auto &DL = gutils->oldFunc->getParent()->getDataLayout();
    int64_t offset = 0;
    Value *base = GetPointerBaseWithConstantOffset(ptr, offset, DL);
    if (!base || offset < 0 || offset > INT_MAX)
      return TypeTree();
    StringRef Record = declaredRecord(base);
    if (Record.empty())
      return TypeTree();
    TypeTree Result;
    for (BasicBlock &BB : *gutils->oldFunc)
      for (Instruction &I : BB) {
        Value *Witness = nullptr;
        if (auto LI = dyn_cast<LoadInst>(&I))
          Witness = LI;
        else if (auto SI = dyn_cast<StoreInst>(&I))
          Witness = SI->getValueOperand();
        // A constant (null, a global) is no record the program built.
        if (!Witness || !Witness->getType()->isPointerTy() ||
            isa<Constant>(Witness))
          continue;
        StringRef Name =
            getAccessTypeNameTBAA(I.getMetadata(LLVMContext::MD_tbaa));
        if (!Name.consume_front("p1 ") || Name != Record)
          continue;
        bool Legal = true;
        Result.checkedOrIn(
            TR.query(Witness).Data0().PurgeAnything().ShiftIndices(
                DL, (int)offset, size, 0),
            /*PointerIntSame*/ false, Legal);
        // Two pointers to the record that disagree say nothing.
        if (!Legal)
          return TypeTree();
      }
    return Result;
  }

  /// An sret argument is fresh at function entry, not at the start of
  /// each block. Check every path to the clear, including loop backedges.
  /// A store to another field need not initialize the bytes being cleared.
  struct PriorWrite {
    llvm::AAResults *AA;
    llvm::MemoryLocation Loc;
    bool Found = false;

    bool operator()(llvm::Instruction *I) {
      if (!I->mayWriteToMemory())
        return false;
      Found = !AA || llvm::isModSet(getModRefInfo(*AA, I, Loc));
      return Found;
    }
  };

  /// Whether the second pass of split Forward writes a derivative wherever
  /// `store` does: `visitCommonStore` takes all that it stores for numbers.
  bool storesNumbers(llvm::StoreInst &store) {
    using namespace llvm;
    auto T = store.getValueOperand()->getType();
    if (!store.isSimple() || !T->isFPOrFPVectorTy() ||
        isa<ScalableVectorType>(T) || unnecessaryStores.count(&store) ||
        gutils->isConstantValue(store.getPointerOperand()))
      return false;
    auto &DL = store.getModule()->getDataLayout();
    auto size = (DL.getTypeSizeInBits(T).getFixedValue() + 7) / 8;
    auto stored = TR.query(store.getPointerOperand()).Lookup(size, DL);
    if (auto MD = hasMetadata(&store, "enzyme_truetype")) {
      auto known = TypeTree::fromTrueTypeMD(MD, size, DL);
      if (known.isKnown())
        stored = known;
    }
    // Then it goes by the LLVM type.
    if (!stored.isKnown())
      return true;
    for (size_t i = 0; i < size;) {
      auto FT = stored[{(int)i}].isFloat();
      if (!FT)
        return false;
      i += DL.getTypeSizeInBits(FT).getFixedValue() / 8;
    }
    return true;
  }

  /// Bytes of the memory that a memset or a copy writes, from its start on.
  /// `end` is INT64_MAX if they reach as far as it does.
  struct ByteRange {
    int64_t start, end;
    // A loop may only have stored these numbers on one edge of its guard.
    llvm::Value *condition = nullptr;
    bool onTrue = true;
  };

  static std::optional<int64_t> smallConstant(const llvm::SCEV *S) {
    auto C = llvm::dyn_cast<llvm::SCEVConstant>(S);
    if (!C || !C->getAPInt().isSignedIntN(32))
      return std::nullopt;
    return C->getAPInt().getSExtValue();
  }

  /// `S` without the extensions around it. As an unsigned number, that is never
  /// more than `S`.
  static const llvm::SCEV *withoutExtensions(const llvm::SCEV *S) {
    using namespace llvm;
    while (isa<SCEVZeroExtendExpr>(S) || isa<SCEVSignExtendExpr>(S))
      S = cast<SCEVCastExpr>(S)->getOperand(0);
    return S;
  }

  /// Whether `A` and `B` find the same value of `S`: a loop that only one of
  /// them is in changes nothing of it.
  bool sameValueAt(const llvm::SCEV *S, const llvm::Instruction &A,
                   const llvm::Instruction &B) {
    using namespace llvm;
    auto &LI = *gutils->OrigLI;
    return !SCEVExprContains(S, [&](const SCEV *part) {
      const Loop *L = nullptr;
      if (auto AR = dyn_cast<SCEVAddRecExpr>(part))
        L = AR->getLoop();
      else if (auto U = dyn_cast<SCEVUnknown>(part))
        if (auto I = dyn_cast<Instruction>(U->getValue()))
          L = LI.getLoopFor(I->getParent());
      for (; L; L = L->getParentLoop())
        if (L->contains(&A) != L->contains(&B))
          return true;
      return false;
    });
  }

  /// How many of the first rounds of `L` certainly run `I`, which is in it.
  int64_t certainRounds(const llvm::Instruction &I, const llvm::Loop *L) {
    auto &DT = *gutils->OrigDT;
    auto exiting = L->getExitingBlock();
    auto latch = L->getLoopLatch();
    if (!exiting || !latch || !DT.dominates(I.getParent(), latch))
      return 0;
    // The first round, if the number of rounds is not known.
    int64_t rounds = std::max(1u, gutils->OrigSE->getSmallConstantTripCount(L));
    // The last round may leave the loop before.
    if (!DT.dominates(I.getParent(), exiting))
      rounds--;
    return std::min<int64_t>(rounds, 1 << 30);
  }

  /// What the branch in front of a loop says about the number of its rounds if
  /// it goes around the loop.
  enum class SkippedIf { Unknown, NotPositive, Zero };

  /// The block in front of `L` that branches around it, and what it says about
  /// `count`.
  std::pair<const llvm::BasicBlock *, SkippedIf>
  loopGuard(const llvm::Loop *L, const llvm::SCEV *count) {
    using namespace llvm;
    auto preheader = L->getLoopPreheader();
    auto guard = preheader ? preheader->getSinglePredecessor() : nullptr;
    Instruction *branch = guard ? guard->getTerminator() : nullptr;
    if (!branch || !isConditionalBranch(branch))
      return {nullptr, SkippedIf::Unknown};
    auto cmp = dyn_cast<ICmpInst>(getBranchCondition(branch));
    auto limit = cmp ? dyn_cast<ConstantInt>(cmp->getOperand(1)) : nullptr;
    if (!limit ||
        withoutExtensions(gutils->OrigSE->getSCEV(cmp->getOperand(0))) != count)
      return {nullptr, SkippedIf::Unknown};
    auto skipped = branch->getSuccessor(0) == preheader
                       ? cmp->getInversePredicate()
                       : cmp->getPredicate();
    if (limit->isZero() &&
        (skipped == ICmpInst::ICMP_EQ || skipped == ICmpInst::ICMP_ULE))
      return {guard, SkippedIf::Zero};
    if (limit->isOne() && skipped == ICmpInst::ICMP_ULT)
      return {guard, SkippedIf::Zero};
    if ((limit->isZero() && skipped == ICmpInst::ICMP_SLE) ||
        (limit->isOne() && skipped == ICmpInst::ICMP_SLT))
      return {guard, SkippedIf::NotPositive};
    return {nullptr, SkippedIf::Unknown};
  }

  /// Whether a loop that writes `bytes` per round covers the later transfer.
  /// Record its guard if a skipped loop can leave a nonzero transfer length.
  bool writesAll(const llvm::Loop *L, int64_t bytes, llvm::Value *length,
                 const llvm::Instruction &I, ByteRange &range) {
    using namespace llvm;
    auto &SE = *gutils->OrigSE;
    auto count = SE.getBackedgeTakenCount(L);
    if (!length || isa<SCEVCouldNotCompute>(count))
      return false;
    count = withoutExtensions(count);
    count =
        withoutExtensions(SE.getAddExpr(count, SE.getOne(count->getType())));
    auto S = SE.getSCEV(length);
    auto T = S->getType();
    if (SE.getTypeSizeInBits(count->getType()) < 32 ||
        SE.getTypeSizeInBits(count->getType()) > SE.getTypeSizeInBits(T) ||
        !sameValueAt(S, *L->getHeader()->getTerminator(), I))
      return false;

    // The number of rounds times `bytes`, in the ways to extend it.
    auto product =
        SE.getMulExpr(SE.getConstant(count->getType(), bytes), count);
    auto unit = SE.getConstant(T, bytes);
    bool extended =
        S == SE.getMulExpr(unit, SE.getNoopOrSignExtend(count, T)) ||
        S == SE.getNoopOrSignExtend(product, T);
    bool same = extended ||
                S == SE.getMulExpr(unit, SE.getNoopOrZeroExtend(count, T)) ||
                S == SE.getNoopOrZeroExtend(product, T);
    if (!same)
      return false;
    auto &DT = *gutils->OrigDT;
    if (DT.dominates(L->getHeader(), I.getParent()))
      return true;
    // Between the branch and the loop, the loop has yet to run.
    auto guard = loopGuard(L, count);
    if (!guard.first || guard.first == I.getParent() ||
        L->getLoopPreheader() == I.getParent() ||
        !DT.dominates(guard.first, I.getParent()))
      return false;
    if (guard.second == SkippedIf::Zero)
      return true;
    if (guard.second != SkippedIf::NotPositive || !extended)
      return false;
    // A negative trip count skips all the stores, but multiplying it by
    // the element size can wrap to a small positive transfer length.
    const Instruction *branch = guard.first->getTerminator();
    range.condition = getBranchCondition(branch);
    range.onTrue = branch->getSuccessor(0) == L->getLoopPreheader();
    return true;
  }

  /// The bytes, of the `length` ones that `I` writes at `dst`, that `store`
  /// certainly writes without a gap before `I` runs.
  ByteRange storedBytes(llvm::StoreInst &store, llvm::Instruction &I,
                        llvm::Value *dst, llvm::Value *length) {
    using namespace llvm;
    const ByteRange none{0, 0};
    auto &SE = *gutils->OrigSE;
    auto from = SE.getSCEV(dst), at = SE.getSCEV(store.getPointerOperand());
    if (SE.getPointerBase(at) != SE.getPointerBase(from) ||
        !sameValueAt(from, store, I))
      return none;

    // The loops that only the store is in, and how far each of their rounds
    // goes.
    SmallVector<std::pair<int64_t, const Loop *>, 2> loops;
    auto block = store.getParent();
    for (auto L = gutils->OrigLI->getLoopFor(block); L && !L->contains(&I);
         L = L->getParentLoop()) {
      loops.emplace_back(0, L);
      block = L->getHeader();
    }
    at = SE.getMinusSCEV(at, from);
    while (auto AR = dyn_cast<SCEVAddRecExpr>(at)) {
      auto step = AR->isAffine() ? smallConstant(AR->getStepRecurrence(SE))
                                 : std::nullopt;
      auto found = llvm::find_if(loops, [&](const auto &walk) {
        return walk.second == AR->getLoop();
      });
      if (!step || found == loops.end())
        return none;
      found->first = *step;
      at = AR->getStart();
    }
    auto first = smallConstant(at);
    if (!first)
      return none;

    auto &DL = store.getModule()->getDataLayout();
    int64_t bytes =
        DL.getTypeStoreSize(store.getValueOperand()->getType()).getFixedValue();
    for (auto &[step, L] : loops)
      if (certainRounds(store, L) == 0)
        return none;
    ByteRange all{0, INT64_MAX};
    if (loops.size() == 1 && *first == 0 && loops[0].first == bytes &&
        gutils->OrigDT->dominates(store.getParent(),
                                  loops[0].second->getExitingBlock()) &&
        writesAll(loops[0].second, bytes, length, I, all))
      return all;
    // In the same round of the loops that both are in: that starts in front of
    // both.
    if (!gutils->OrigDT->dominates(loops.empty() ? &store : &block->front(),
                                   &I))
      return none;

    // The smallest steps first: a loop around such a walk goes on where that
    // ends, or it leaves a gap.
    llvm::sort(loops, [](const auto &a, const auto &b) {
      return std::abs(a.first) < std::abs(b.first);
    });
    int64_t start = *first, end = start + bytes;
    for (auto &[step, L] : loops)
      if (std::abs(step) <= end - start)
        (step < 0 ? start : end) += step * (certainRounds(store, L) - 1);
    return {start, end};
  }

  /// A store for which `storesNumbers` holds, what its pointer is based on, and
  /// how far behind that it writes how many bytes, if that is a constant.
  struct NumberStore {
    llvm::StoreInst *store;
    const llvm::SCEV *base;
    std::optional<int64_t> offset;
    int64_t bytes;
  };
  std::optional<std::vector<NumberStore>> numberStores;

  /// Those of the function, looked for once: there may be many copies.
  const std::vector<NumberStore> &getNumberStores() {
    using namespace llvm;
    if (numberStores)
      return *numberStores;
    numberStores.emplace();
    auto &SE = *gutils->OrigSE;
    auto &DL = gutils->oldFunc->getParent()->getDataLayout();
    for (auto &BB : *gutils->oldFunc)
      for (auto &I : BB) {
        auto store = dyn_cast<StoreInst>(&I);
        if (!store || !storesNumbers(*store))
          continue;
        auto at = SE.getSCEV(store->getPointerOperand());
        auto base = SE.getPointerBase(at);
        numberStores->push_back(
            {store, base, smallConstant(SE.getMinusSCEV(at, base)),
             (int64_t)DL.getTypeStoreSize(store->getValueOperand()->getType())
                 .getFixedValue()});
      }
    return *numberStores;
  }

  /// The second pass of split Forward clears the derivatives of the numbers
  /// which `I` overwrites with constants, in `length` bytes at `dst`. If the
  /// first pass filled the shadow, that already holds the pointers and integers
  /// of the program's later stores, which the second pass does not store again.
  /// What type analysis knows does not tell where those are: a function that
  /// this one calls, or the one that calls it, may store them. So return only
  /// the bytes where this function has stored a number whenever `I` runs. There
  /// the second pass has written a derivative over them anyway. `length` is a
  /// value of the original function.
  llvm::SmallVector<ByteRange, 4>
  certainNumbers(llvm::Instruction &I, llvm::Value *dst, llvm::Value *length) {
    using namespace llvm;
    // clearNumbers checks activity separately for each direction.
    if (!gutils->OrigSE)
      return {};
    auto &SE = *gutils->OrigSE;
    auto from = SE.getSCEV(dst);
    auto base = SE.getPointerBase(from);
    auto offset = smallConstant(SE.getMinusSCEV(from, base));
    auto known = dyn_cast_or_null<ConstantInt>(length);
    int64_t size = known ? known->getLimitedValue(INT64_MAX) : INT64_MAX;
    SmallVector<ByteRange, 4> numbers;
    for (auto &number : getNumberStores()) {
      if (number.base != base)
        continue;
      if (offset && number.offset) {
        // Most stores are elsewhere in the same memory.
        int64_t start = *number.offset - *offset;
        if (start >= size || start + number.bytes <= 0)
          continue;
      }
      auto range = storedBytes(*number.store, I, dst, length);
      range.start = std::max<int64_t>(range.start, 0);
      if (range.start < range.end)
        numbers.push_back(range);
    }

    llvm::sort(numbers, [](const ByteRange &a, const ByteRange &b) {
      return a.start < b.start;
    });
    SmallVector<ByteRange, 4> merged;
    for (auto &range : numbers)
      if (!merged.empty() && range.start <= merged.back().end &&
          range.condition == merged.back().condition &&
          range.onTrue == merged.back().onTrue)
        merged.back().end = std::max(merged.back().end, range.end);
      else
        merged.push_back(range);
    return merged;
  }

  /// Clear the derivatives of `numbers` in the second pass of split Forward,
  /// bytes which `I` overwrites with constants. It writes `size` bytes at
  /// `dst`, which is aligned to `dstAlign`.
  void clearNumbers(llvm::CallInst &I, llvm::Value *dst, llvm::Value *size,
                    llvm::MaybeAlign dstAlign,
                    llvm::ArrayRef<ByteRange> numbers, llvm::IRBuilder<> &B) {
    using namespace llvm;
    if (numbers.empty())
      return;
    auto &DL = gutils->newFunc->getParent()->getDataLayout();
    auto T = cast<IntegerType>(size->getType());
    auto known = dyn_cast<ConstantInt>(size);
    Value *shadow = gutils->invertPointerM(dst, B);
    for (auto range : numbers) {
      Value *length = size;
      if (known) {
        int64_t end =
            std::min<uint64_t>(known->getLimitedValue(INT64_MAX), range.end);
        if (end <= range.start)
          continue;
        length = ConstantInt::get(T, end - range.start);
      } else {
        if (range.end != INT64_MAX)
          length = B.CreateBinaryIntrinsic(Intrinsic::umin, length,
                                           ConstantInt::get(T, range.end));
        if (range.start != 0)
          length = B.CreateBinaryIntrinsic(Intrinsic::usub_sat, length,
                                           ConstantInt::get(T, range.start));
      }
      if (range.condition) {
        Value *test = gutils->getNewFromOriginal(range.condition);
        auto zero = ConstantInt::get(T, 0);
        length = range.onTrue ? B.CreateSelect(test, length, zero)
                              : B.CreateSelect(test, zero, length);
      }
      auto align = commonAlignment(dstAlign.valueOrOne(), range.start);
      auto rule = [&](Value *ptr) {
        // An inactive destination is its own shadow. Clearing a number in
        // that shadow would erase the value copied by the first pass.
        Value *bytes = length;
        if (gutils->runtimeActivity) {
          Value *inactive =
              B.CreateICmpEQ(ptr, gutils->getNewFromOriginal(dst));
          bytes = B.CreateSelect(inactive, ConstantInt::get(T, 0), length);
        }
        if (ptr->getType()->isIntegerTy())
          ptr = B.CreateIntToPtr(ptr, getInt8PtrTy(B.getContext()));
        if (range.start != 0)
          ptr = B.CreateInBoundsGEP(
              B.getInt8Ty(), ptr,
              ConstantInt::get(DL.getIndexType(ptr->getType()), range.start));
        auto clear = B.CreateMemSet(ptr, B.getInt8(0), bytes, align);
        clear->setDebugLoc(gutils->getNewFromOriginal(I.getDebugLoc()));
        if (auto m = hasMetadata(&I, "enzyme_truetype"))
          if (auto CI = dyn_cast<ConstantInt>(bytes))
            if (auto sliced =
                    sliceTrueType(m, range.start, CI->getLimitedValue()))
              clear->setMetadata("enzyme_truetype", sliced);
      };
      applyChainRule(B, rule, shadow);
    }
  }

  /// The numbers among the parts of a memset or a copy. The last part reaches
  /// as far as the memset or the copy does.
  static llvm::SmallVector<ByteRange, 4>
  numberParts(llvm::ArrayRef<std::tuple<llvm::Type *, size_t, size_t>> parts) {
    llvm::SmallVector<ByteRange, 4> numbers;
    for (auto &[floatTy, start, bytes] : parts)
      if (floatTy)
        numbers.push_back({(int64_t)start, start == std::get<1>(parts.back())
                                               ? INT64_MAX
                                               : (int64_t)(start + bytes)});
    return numbers;
  }

  void visitMemSetCommon(llvm::CallInst &MS) {
    using namespace llvm;

    IRBuilder<> BuilderZ(&MS);
    getForwardBuilder(BuilderZ);

    IRBuilder<> Builder2(&MS);
    if (Mode == DerivativeMode::ReverseModeGradient ||
        Mode == DerivativeMode::ReverseModeCombined)
      getReverseBuilder(Builder2);

    bool forceErase = false;
    if (Mode == DerivativeMode::ReverseModeGradient) {
      for (const auto &pair : gutils->rematerializableAllocations) {
        if (gutils->allocationsToBeRematerialized.count(pair.first) &&
            pair.second.stores.count(&MS) &&
            isRematerializedStoreUnusedInForwardReplay(MS, pair.first,
                                                       pair.second)) {
          forceErase = true;
        }
      }
    }
    if (forceErase)
      eraseIfUnused(MS, /*erase*/ true, /*check*/ false);
    else
      eraseIfUnused(MS);

    Value *orig_op0 = MS.getArgOperand(0);
    Value *orig_op1 = MS.getArgOperand(1);

    // If constant destination then no operation needs doing
    if (gutils->isConstantValue(orig_op0)) {
      return;
    }

    bool activeValToSet = !gutils->isConstantValue(orig_op1);
    if (activeValToSet)
      if (auto CI = dyn_cast<ConstantInt>(orig_op1))
        if (CI->isZero())
          activeValToSet = false;
    if (activeValToSet) {
      std::string s;
      llvm::raw_string_ostream ss(s);
      ss << "couldn't handle non constant inst in memset to "
            "propagate differential to\n"
         << MS;
      EmitNoDerivativeError(ss.str(), MS, gutils, BuilderZ);
    }

    if (Mode == DerivativeMode::ForwardMode ||
        Mode == DerivativeMode::ForwardModeError) {
      Value *op0 = gutils->invertPointerM(orig_op0, BuilderZ);
      Value *op1 = gutils->getNewFromOriginal(MS.getArgOperand(1));
      Value *op2 = gutils->getNewFromOriginal(MS.getArgOperand(2));
      Value *op3 = nullptr;
      if (3 < MS.arg_size()) {
        op3 = gutils->getNewFromOriginal(MS.getOperand(3));
      }

      auto Defs =
          gutils->getInvertedBundles(&MS,
                                     {ValueType::Shadow, ValueType::Primal,
                                      ValueType::Primal, ValueType::Primal},
                                     BuilderZ, /*lookup*/ false);

      auto funcName = getFuncNameFromCall(&MS);
      applyChainRule(
          BuilderZ,
          [&](Value *op0) {
            SmallVector<Value *, 4> args = {op0, op1, op2};
            if (op3)
              args.push_back(op3);

            CallInst *cal;
            if (startsWith(funcName, "memset_pattern") ||
                startsWith(funcName, "llvm.experimental.memset"))
              cal = Builder2.CreateMemSet(
                  op0, ConstantInt::get(Builder2.getInt8Ty(), 0), op2, {});
            else
              cal = BuilderZ.CreateCall(MS.getCalledFunction(), args, Defs);

            llvm::SmallVector<unsigned int, 9> ToCopy2(MD_ToCopy);
            ToCopy2.push_back(LLVMContext::MD_noalias);
            cal->copyMetadata(MS, ToCopy2);
            if (auto m = hasMetadata(&MS, "enzyme_zerostack"))
              cal->setMetadata("enzyme_zerostack", m);
            if (auto m = hasMetadata(&MS, "enzyme_truetype"))
              cal->setMetadata("enzyme_truetype", m);

            if (startsWith(funcName, "memset_pattern") ||
                startsWith(funcName, "llvm.experimental.memset")) {
              AttributeList NewAttrs;
              for (auto idx :
                   {AttributeList::ReturnIndex, AttributeList::FunctionIndex,
                    AttributeList::FirstArgIndex})
                for (auto attr : MS.getAttributes().getAttributes(idx))
                  NewAttrs =
                      NewAttrs.addAttributeAtIndex(MS.getContext(), idx, attr);
              cal->setAttributes(NewAttrs);
            } else
              cal->setAttributes(MS.getAttributes());
            cal->setCallingConv(MS.getCallingConv());
            cal->setTailCallKind(MS.getTailCallKind());
            cal->setDebugLoc(gutils->getNewFromOriginal(MS.getDebugLoc()));
          },
          op0);
      return;
    }

    bool forwardsShadow, backwardsShadow;
    shadowStoreSchedule(MS, MS.getOperand(0), forwardsShadow, backwardsShadow);

    size_t size = 1;
    if (auto ci = dyn_cast<ConstantInt>(MS.getOperand(2))) {
      size = ci->getLimitedValue();
    }

    // TODO note that we only handle memset of ONE type (aka memset of {int,
    // double} not allowed)

    if (size == 0) {
      llvm::errs() << MS << "\n";
    }
    assert(size != 0);

    // Offsets of the form Optional<floating type>, segment start, segment size
    std::vector<std::tuple<Type *, size_t, size_t>> toIterate;

    // Special handling mechanism to bypass TA limitations by supporting
    // arbitrary sized types.
    {
      auto &DL = gutils->newFunc->getParent()->getDataLayout();
      TypeTree vd;
      if (auto MD = hasMetadata(&MS, "enzyme_truetype"))
        vd = TypeTree::fromTrueTypeMD(MD, size, DL);
      else
        vd = TR.query(MS.getOperand(0)).Data0().ShiftIndices(DL, 0, size, 0);

      if (!vd.isKnownPastPointer()) {
        // If unknown type results, and zeroing known undef allocation, consider
        // integers
        if (auto CI = dyn_cast<ConstantInt>(MS.getOperand(1)))
          if (CI->isZero()) {
            auto root = getBaseObject(MS.getOperand(0));
            bool writtenTo = false;
            bool undefMemory =
                isa<AllocaInst>(root) || isAllocationCall(root, gutils->TLI);
            if (auto arg = dyn_cast<Argument>(root);
                arg && arg->hasStructRetAttr()) {
              auto Loc = MemoryLocation::getBeforeOrAfter(arg);
              if (auto Set = dyn_cast<MemSetInst>(&MS))
                Loc = MemoryLocation::getForDest(Set);
              PriorWrite Write{gutils->OrigAA, Loc};
              allPredecessorsOf(&MS, Write);
              if (!Write.Found)
                vd = TypeTree(BaseType::Integer).Only(-1, &MS);
            }
            if (undefMemory) {
              Instruction *cur = MS.getPrevNode();
              while (cur) {
                if (cur == root)
                  break;
                if (auto MCI = dyn_cast<ConstantInt>(MS.getOperand(2))) {
                  if (auto II = dyn_cast<IntrinsicInst>(cur)) {
                    if (II->getCalledFunction()->getName() ==
                        "llvm.enzyme.lifetime_start") {
                      if (getBaseObject(II->getOperand(1)) == root) {
                        if (auto CI2 =
                                dyn_cast<ConstantInt>(II->getOperand(0))) {
                          if (MCI->getValue().ule(CI2->getValue()))
                            break;
                        }
                      }
                      cur = cur->getPrevNode();
                      continue;
                    }
                    // If the start of the lifetime for more memory than being
                    // memset, its valid.
                    if (II->getIntrinsicID() == Intrinsic::lifetime_start) {
                      if (getBaseObject(II->getOperand(1)) == root) {
                        if (auto CI2 =
                                dyn_cast<ConstantInt>(II->getOperand(0))) {
                          if (MCI->getValue().ule(CI2->getValue()))
                            break;
                        }
                      }
                      cur = cur->getPrevNode();
                      continue;
                    }
                  }
                }
                if (cur->mayWriteToMemory()) {
                  writtenTo = true;
                  break;
                }
                cur = cur->getPrevNode();
                // We've hit the start of the block, assume written to by a
                // previous block.
                if (cur == nullptr) {
                  writtenTo = true;
                }
              }

              if (!writtenTo) {
                vd = TypeTree(BaseType::Pointer);
                vd.insert({-1}, BaseType::Integer);
              }
            }
          }
      }

      if (!vd.isKnownPastPointer()) {
        // All-ones bytes are a NaN in every floating point type, so a memset
        // of them does not write floating point data to differentiate.
        if (auto CI = dyn_cast<ConstantInt>(MS.getOperand(1)))
          if (CI->isMinusOne())
            vd = TypeTree(BaseType::Integer).Only(-1, &MS);
      }

      if (!vd.isKnownPastPointer()) {
        // If unknown type results, consider the intersection of all incoming.
        if (isa<PHINode>(MS.getOperand(0)) ||
            isa<SelectInst>(MS.getOperand(0))) {
          SmallVector<Value *, 2> todo = {MS.getOperand(0)};
          bool set = false;
          SmallSet<Value *, 2> seen;
          TypeTree vd2;
          while (todo.size()) {
            Value *cur = todo.back();
            todo.pop_back();
            if (seen.count(cur))
              continue;
            seen.insert(cur);
            if (auto PN = dyn_cast<PHINode>(cur)) {
              for (size_t i = 0, end = PN->getNumIncomingValues(); i < end;
                   i++) {
                todo.push_back(PN->getIncomingValue(i));
              }
              continue;
            }
            if (auto S = dyn_cast<SelectInst>(cur)) {
              todo.push_back(S->getTrueValue());
              todo.push_back(S->getFalseValue());
              continue;
            }
            if (auto CE = dyn_cast<ConstantExpr>(cur)) {
              if (CE->isCast()) {
                todo.push_back(CE->getOperand(0));
                continue;
              }
            }
            if (auto CI = dyn_cast<CastInst>(cur)) {
              todo.push_back(CI->getOperand(0));
              continue;
            }
            if (isa<ConstantPointerNull>(cur))
              continue;
            if (auto CI = dyn_cast<ConstantInt>(cur))
              if (CI->isZero())
                continue;
            auto curTT = TR.query(cur).Data0().ShiftIndices(DL, 0, size, 0);
            if (!set)
              vd2 = curTT;
            else
              vd2 &= curTT;
            set = true;
          }
          vd = vd2;
        }
      }
      if (!vd.isKnownPastPointer()) {
        auto baseTT = typeFromPointerBase(MS.getOperand(0), size);
        if (baseTT.isKnownPastPointer())
          vd = std::move(baseTT);
      }
      if (!vd.isKnownPastPointer()) {
        auto baseTT = typeFromStridedBase(MS.getOperand(0), size);
        if (baseTT.isKnownPastPointer())
          vd = std::move(baseTT);
      }
      if (!vd.isKnownPastPointer() && isa<ConstantInt>(MS.getOperand(2))) {
        auto baseTT = typeFromIndexedArray(MS.getOperand(0), size);
        if (baseTT.isKnownPastPointer())
          vd = std::move(baseTT);
      }
      if (!vd.isKnownPastPointer()) {
        auto baseTT = typeFromDeclaredRecord(MS.getOperand(0), size);
        if (baseTT.isKnownPastPointer())
          vd = std::move(baseTT);
      }
      if (!vd.isKnownPastPointer()) {
        if (looseTypeAnalysis) {
#if LLVM_VERSION_MAJOR < 17
          if (auto CI = dyn_cast<CastInst>(MS.getOperand(0))) {
            if (auto PT = dyn_cast<PointerType>(CI->getSrcTy())) {
              auto ET = PT->getPointerElementType();
              while (1) {
                if (auto ST = dyn_cast<StructType>(ET)) {
                  if (ST->getNumElements()) {
                    ET = ST->getElementType(0);
                    continue;
                  }
                }
                if (auto AT = dyn_cast<ArrayType>(ET)) {
                  ET = AT->getElementType();
                  continue;
                }
                break;
              }
              if (ET->isFPOrFPVectorTy()) {
                vd = TypeTree(ConcreteType(ET->getScalarType())).Only(0, &MS);
                goto known;
              }
              if (ET->isPointerTy()) {
                vd = TypeTree(BaseType::Pointer).Only(0, &MS);
                goto known;
              }
              if (ET->isIntOrIntVectorTy()) {
                vd = TypeTree(BaseType::Integer).Only(0, &MS);
                goto known;
              }
            }
          }
#endif
          if (auto gep = dyn_cast<GetElementPtrInst>(MS.getOperand(0))) {
            if (auto AT = dyn_cast<ArrayType>(gep->getSourceElementType())) {
              if (AT->getElementType()->isIntegerTy()) {
                vd = TypeTree(BaseType::Integer).Only(0, &MS);
                goto known;
              }
            }
          }
          EmitWarning("CannotDeduceType", MS,
                      "failed to deduce type of memset ", MS);
          vd = TypeTree(BaseType::Pointer).Only(0, &MS);
          goto known;
        }
        std::string str;
        raw_string_ostream ss(str);
        ss << "Cannot deduce type of memset " << MS;
        EmitNoTypeError(str, MS, gutils, BuilderZ);
        return;
      }
    known:;
      {
        unsigned start = 0;
        while (1) {
          unsigned nextStart = size;

          auto dt = vd[{-1}];
          for (size_t i = start; i < size; ++i) {
            bool Legal = true;
            dt.checkedOrIn(vd[{(int)i}], /*PointerIntSame*/ true, Legal);
            if (!Legal) {
              nextStart = i;
              break;
            }
          }
          if (!dt.isKnown()) {
            TR.dump();
            llvm::errs() << " vd:" << vd.str() << " start:" << start
                         << " size: " << size << " dt:" << dt.str() << "\n";
          }
          assert(dt.isKnown());
          toIterate.emplace_back(dt.isFloat(), start, nextStart - start);

          if (nextStart == size)
            break;
          start = nextStart;
        }
      }
    }

    if (Mode == DerivativeMode::ForwardModeSplit) {
      // The derivatives of numbers are in the shadow only from this pass on,
      // which writes them in the order of the program.
      auto dst = MS.getArgOperand(0);
      auto orig_size = MS.getArgOperand(2);
      auto &DL = gutils->newFunc->getParent()->getDataLayout();
      // This one counts patterns, not bytes.
      bool patterns =
          startsWith(getFuncNameFromCall(&MS), "llvm.experimental.memset");
      auto numbers =
          backwardsShadow
              ? numberParts(toIterate)
              : certainNumbers(MS, dst, patterns ? nullptr : orig_size);
      Value *bytes = gutils->getNewFromOriginal(orig_size);
      if (patterns)
        bytes = BuilderZ.CreateMul(
            bytes,
            ConstantInt::get(
                bytes->getType(),
                DL.getTypeAllocSize(orig_op1->getType()).getFixedValue()));
      clearNumbers(MS, dst, bytes, MS.getParamAlign(0), numbers, BuilderZ);
    }

    Value *op1 = gutils->getNewFromOriginal(MS.getArgOperand(1));
    Value *new_size = gutils->getNewFromOriginal(MS.getArgOperand(2));
    Value *op3 = nullptr;
    if (3 < MS.arg_size()) {
      op3 = gutils->getNewFromOriginal(MS.getOperand(3));
    }

    for (auto &&[secretty_ref, seg_start_ref, seg_size_ref] : toIterate) {
      auto secretty = secretty_ref;
      auto seg_start = seg_start_ref;
      auto seg_size = seg_size_ref;

      Value *length = new_size;
      if (seg_start != std::get<1>(toIterate.back())) {
        length = ConstantInt::get(new_size->getType(), seg_start + seg_size);
      }
      if (seg_start != 0)
        length = BuilderZ.CreateSub(
            length, ConstantInt::get(new_size->getType(), seg_start));

      Value *shadow_dst = gutils->invertPointerM(MS.getOperand(0), BuilderZ);

      // TODO ponder forward split mode
      if (!secretty &&
          ((Mode == DerivativeMode::ReverseModePrimal && forwardsShadow) ||
           (Mode == DerivativeMode::ReverseModeCombined && forwardsShadow) ||
           (Mode == DerivativeMode::ReverseModeGradient && backwardsShadow) ||
           (Mode == DerivativeMode::ForwardModeSplit && backwardsShadow))) {
        auto Defs =
            gutils->getInvertedBundles(&MS,
                                       {ValueType::Shadow, ValueType::Primal,
                                        ValueType::Primal, ValueType::Primal},
                                       BuilderZ, /*lookup*/ false);
        auto rule = [&](Value *op0) {
          if (seg_start != 0) {
            Value *idxs[] = {ConstantInt::get(
                Type::getInt32Ty(op0->getContext()), seg_start)};
            op0 = BuilderZ.CreateInBoundsGEP(Type::getInt8Ty(op0->getContext()),
                                             op0, idxs);
          }
          SmallVector<Value *, 4> args = {op0, op1, length};
          if (op3)
            args.push_back(op3);
          auto cal = BuilderZ.CreateCall(MS.getCalledFunction(), args, Defs);
          llvm::SmallVector<unsigned int, 9> ToCopy2(MD_ToCopy);
          ToCopy2.push_back(LLVMContext::MD_noalias);
          if (auto m = hasMetadata(&MS, "enzyme_zerostack"))
            cal->setMetadata("enzyme_zerostack", m);
          if (auto m = hasMetadata(&MS, "enzyme_truetype"))
            if (auto sliced = sliceTrueType(m, seg_start, seg_size))
              cal->setMetadata("enzyme_truetype", sliced);
          cal->copyMetadata(MS, ToCopy2);
          cal->setAttributes(attributesAtOffset(MS, 0, seg_start));
          cal->setCallingConv(MS.getCallingConv());
          cal->setTailCallKind(MS.getTailCallKind());
          cal->setDebugLoc(gutils->getNewFromOriginal(MS.getDebugLoc()));
        };

        applyChainRule(BuilderZ, rule, shadow_dst);
      }
      if (secretty && (Mode == DerivativeMode::ReverseModeGradient ||
                       Mode == DerivativeMode::ReverseModeCombined)) {

        auto Defs =
            gutils->getInvertedBundles(&MS,
                                       {ValueType::Shadow, ValueType::Primal,
                                        ValueType::Primal, ValueType::Primal},
                                       BuilderZ, /*lookup*/ true);
        Value *op1l = gutils->lookupM(op1, Builder2);
        Value *op3l = op3;
        if (op3l)
          op3l = gutils->lookupM(op3l, BuilderZ);
        length = gutils->lookupM(length, Builder2);
        Value *primal = nullptr;
        if (gutils->runtimeActivity)
          primal = gutils->lookupM(gutils->getNewFromOriginal(MS.getOperand(0)),
                                   Builder2);
        auto rule = [&](Value *op0) {
          // The shadow of memory that turns out to be inactive when the program
          // runs is that memory itself, which must keep its data.
          Value *shadowLength = length;
          if (primal)
            shadowLength = Builder2.CreateSelect(
                Builder2.CreateICmpEQ(op0, primal),
                Constant::getNullValue(length->getType()), length);
          if (seg_start != 0) {
            Value *idxs[] = {ConstantInt::get(
                Type::getInt32Ty(op0->getContext()), seg_start)};
            op0 = Builder2.CreateInBoundsGEP(Type::getInt8Ty(op0->getContext()),
                                             op0, idxs);
          }
          SmallVector<Value *, 4> args = {op0, op1l, shadowLength};
          if (op3l)
            args.push_back(op3l);
          CallInst *cal;
          auto funcName = getFuncNameFromCall(&MS);
          if (startsWith(funcName, "memset_pattern") ||
              startsWith(funcName, "llvm.experimental.memset"))
            cal = Builder2.CreateMemSet(
                op0, ConstantInt::get(Builder2.getInt8Ty(), 0), shadowLength,
                {});
          else
            cal = Builder2.CreateCall(MS.getCalledFunction(), args, Defs);
          llvm::SmallVector<unsigned int, 9> ToCopy2(MD_ToCopy);
          ToCopy2.push_back(LLVMContext::MD_noalias);
          cal->copyMetadata(MS, ToCopy2);
          if (auto m = hasMetadata(&MS, "enzyme_zerostack"))
            cal->setMetadata("enzyme_zerostack", m);
          if (auto m = hasMetadata(&MS, "enzyme_truetype"))
            if (auto sliced = sliceTrueType(m, seg_start, seg_size))
              cal->setMetadata("enzyme_truetype", sliced);

          if (startsWith(funcName, "memset_pattern") ||
              startsWith(funcName, "llvm.experimental.memset")) {
            AttributeList NewAttrs;
            for (auto idx :
                 {AttributeList::ReturnIndex, AttributeList::FunctionIndex,
                  AttributeList::FirstArgIndex})
              for (auto attr :
                   attributesAtOffset(MS, 0, seg_start).getAttributes(idx))
                NewAttrs =
                    NewAttrs.addAttributeAtIndex(MS.getContext(), idx, attr);
            cal->setAttributes(NewAttrs);
          } else
            cal->setAttributes(attributesAtOffset(MS, 0, seg_start));
          cal->setCallingConv(MS.getCallingConv());
          cal->setDebugLoc(gutils->getNewFromOriginal(MS.getDebugLoc()));
        };

        applyChainRule(Builder2, rule, gutils->lookupM(shadow_dst, Builder2));
      }
    }
  }

  static size_t memTransferSegmentEnd(
      llvm::ArrayRef<std::tuple<llvm::Type *, size_t, size_t>> segments,
      size_t k, uint64_t size) {
    return k + 1 < segments.size() ? std::get<1>(segments[k + 1]) : size;
  }

  static bool canMirrorMemTransfer(size_t k, size_t m, llvm::Value *dst,
                                   llvm::Value *src) {
    return k != m && dst->getType() == src->getType() &&
           dst->getType()->isPointerTy();
  }

  static llvm::Value *memTransferOffsetPointer(llvm::IRBuilder<> &B,
                                               llvm::Value *ptr,
                                               llvm::Value *offset) {
    using namespace llvm;
    if (ptr->getType()->isIntegerTy())
      ptr = B.CreateIntToPtr(ptr, getInt8PtrTy(B.getContext()));
    if (auto C = dyn_cast<ConstantInt>(offset))
      if (C->isZero())
        return ptr;
    auto AS = cast<PointerType>(ptr->getType())->getAddressSpace();
    auto byteTy = B.getInt8Ty();
    ptr = B.CreatePointerCast(ptr, getPointerType(byteTy, AS));
    // Select the complete offset before the GEP. A negative displacement from
    // the base followed by the original offset can form an out-of-bounds
    // intermediate pointer, even when the final segment is inside the buffer.
    return B.CreateInBoundsGEP(byteTy, ptr, offset);
  }

  void visitMemTransferInst(llvm::MemTransferInst &MTI) {
    using namespace llvm;
    Value *isVolatile = gutils->getNewFromOriginal(MTI.getOperand(3));
    auto srcAlign = MTI.getSourceAlign();
    auto dstAlign = MTI.getDestAlign();
    visitMemTransferCommon(MTI.getIntrinsicID(), srcAlign, dstAlign, MTI,
                           MTI.getOperand(0), MTI.getOperand(1),
                           gutils->getNewFromOriginal(MTI.getOperand(2)),
                           isVolatile);
  }

  void visitMemTransferCommon(llvm::Intrinsic::ID ID, llvm::MaybeAlign srcAlign,
                              llvm::MaybeAlign dstAlign, llvm::CallInst &MTI,
                              llvm::Value *orig_dst, llvm::Value *orig_src,
                              llvm::Value *new_size, llvm::Value *isVolatile) {
    using namespace llvm;

    if (gutils->isConstantValue(MTI.getOperand(0))) {
      eraseIfUnused(MTI);
      return;
    }

    if (unnecessaryStores.count(&MTI)) {
      eraseIfUnused(MTI);
      return;
    }

    // memcpy of size 1 cannot move differentiable data [single byte copy]
    if (auto ci = dyn_cast<ConstantInt>(new_size)) {
      if (ci->getValue() == 1) {
        eraseIfUnused(MTI);
        return;
      }
    }

    // copying into nullptr is invalid (not sure why it exists here), but we
    // shouldn't do it in reverse pass or shadow
    if (isa<ConstantPointerNull>(orig_dst) ||
        TR.query(orig_dst)[{-1}] == BaseType::Anything) {
      eraseIfUnused(MTI);
      return;
    }

    size_t size = 1;
    if (auto ci = dyn_cast<ConstantInt>(new_size)) {
      size = ci->getLimitedValue();
    }

    // TODO note that we only handle memcpy/etc of ONE type (aka memcpy of {int,
    // double} not allowed)
    if (size == 0) {
      eraseIfUnused(MTI);
      return;
    }

    if ((Mode == DerivativeMode::ForwardMode ||
         Mode == DerivativeMode::ForwardModeError) &&
        gutils->isConstantValue(orig_dst)) {
      eraseIfUnused(MTI);
      return;
    }

    // Offsets of the form Optional<floating type>, segment start, segment size
    std::vector<std::tuple<Type *, size_t, size_t>> toIterate;
    IRBuilder<> BuilderZ(gutils->getNewFromOriginal(&MTI));
    // The offsets of the pointers a copy ConstantPlaces proved takes from a
    // constant source; the shadow gets null there.
    SmallVector<size_t, 2> constPointerOffsets;

    // Special handling mechanism to bypass TA limitations by supporting
    // arbitrary sized types.
    {
      auto &DL = gutils->newFunc->getParent()->getDataLayout();
      TypeTree vd;
      if (auto MD = hasMetadata(&MTI, "enzyme_truetype")) {
        vd = TypeTree::fromTrueTypeMD(MD, size, DL);
      } else {
        vd = TR.query(orig_dst).Data0().ShiftIndices(DL, 0, size, 0);
        vd |= TR.query(orig_src).Data0().PurgeAnything().ShiftIndices(DL, 0,
                                                                      size, 0);
        for (size_t i = 0; i < MTI.getNumOperands(); i++)
          if (MTI.getOperand(i) == orig_dst)
            if (MTI.getAttributes().hasParamAttr(i, "enzyme_type")) {
              auto attr = MTI.getAttributes().getParamAttr(i, "enzyme_type");
              auto TT =
                  TypeTree::parse(attr.getValueAsString(), MTI.getContext());
              vd |= TT.Data0().ShiftIndices(DL, 0, size, 0);
              break;
            }
      }

      bool errorIfNoType = true;
      if ((Mode == DerivativeMode::ForwardMode ||
           Mode == DerivativeMode::ForwardModeError) &&
          (!gutils->isConstantValue(orig_src) && !gutils->runtimeActivity)) {
        errorIfNoType = false;
      }

      if (!vd.isKnownPastPointer()) {
        auto baseTT = typeFromPointerBase(orig_dst, size);
        if (!baseTT.isKnownPastPointer())
          baseTT = typeFromPointerBase(orig_src, size).PurgeAnything();
        if (baseTT.isKnownPastPointer())
          vd = std::move(baseTT);
      }

      if (!vd.isKnownPastPointer()) {
        auto baseTT = typeFromStridedBase(orig_dst, size);
        if (!baseTT.isKnownPastPointer())
          baseTT = typeFromStridedBase(orig_src, size).PurgeAnything();
        if (baseTT.isKnownPastPointer())
          vd = std::move(baseTT);
      }

      if (!vd.isKnownPastPointer() && isa<ConstantInt>(new_size)) {
        auto baseTT = typeFromIndexedArray(orig_dst, size);
        if (!baseTT.isKnownPastPointer())
          baseTT = typeFromIndexedArray(orig_src, size).PurgeAnything();
        if (baseTT.isKnownPastPointer())
          vd = std::move(baseTT);
      } else if (isa<ConstantInt>(new_size) && !vd[{-1}].isKnown() &&
                 vd.offsetLimit() >= 0 &&
                 size - 1 <= (size_t)vd.offsetLimit() &&
                 !hasMetadata(&MTI, "enzyme_truetype")) {
        auto dst = typeFromIndexedArray(orig_dst, size);
        auto src = typeFromIndexedArray(orig_src, size).PurgeAnything();
        completeIndexedCopy(vd, dst, src, orig_dst, orig_src, size, DL);
      }

      if (!vd.isKnownPastPointer()) {
        if (looseTypeAnalysis) {
          for (auto val : {orig_dst, orig_src}) {
#if LLVM_VERSION_MAJOR < 17
            if (auto CI = dyn_cast<CastInst>(val)) {
              if (auto PT = dyn_cast<PointerType>(CI->getSrcTy())) {
                auto ET = PT->getPointerElementType();
                while (1) {
                  if (auto ST = dyn_cast<StructType>(ET)) {
                    if (ST->getNumElements()) {
                      ET = ST->getElementType(0);
                      continue;
                    }
                  }
                  if (auto AT = dyn_cast<ArrayType>(ET)) {
                    ET = AT->getElementType();
                    continue;
                  }
                  break;
                }
                if (ET->isFPOrFPVectorTy()) {
                  vd =
                      TypeTree(ConcreteType(ET->getScalarType())).Only(0, &MTI);
                  goto known;
                }
                if (ET->isPointerTy()) {
                  vd = TypeTree(BaseType::Pointer).Only(0, &MTI);
                  goto known;
                }
                if (ET->isIntOrIntVectorTy()) {
                  vd = TypeTree(BaseType::Integer).Only(0, &MTI);
                  goto known;
                }
              }
            }
#endif
            if (auto gep = dyn_cast<GetElementPtrInst>(val)) {
              if (auto AT = dyn_cast<ArrayType>(gep->getSourceElementType())) {
                if (AT->getElementType()->isIntegerTy()) {
                  vd = TypeTree(BaseType::Integer).Only(0, &MTI);
                  goto known;
                }
              }
            }
          }
          // If the type is known, but outside of the known range
          // (but the memcpy size is a variable), attempt to use
          // the first type out of range as the memcpy type.
          if (size == 1 && !isa<ConstantInt>(new_size)) {
            for (auto ptr : {orig_dst, orig_src}) {
              vd = TR.query(ptr).Data0();
              if (ptr == orig_src)
                vd = vd.PurgeAnything();
              vd = vd.ShiftIndices(DL, 0, -1, 0);
              if (vd.isKnownPastPointer()) {
                ConcreteType mv(BaseType::Unknown);
                int minInt = 0;
                for (const auto &pair : vd.getMapping()) {
                  if (pair.first.size() != 1)
                    continue;
                  if (mv != BaseType::Unknown && minInt < pair.first[0])
                    continue;
                  minInt = pair.first[0];
                  mv = pair.second;
                }
                if (mv != BaseType::Unknown) {
                  vd.insert({0}, mv);
                  goto known;
                }
              }
            }
          }
          if (errorIfNoType)
            EmitWarning("CannotDeduceType", MTI,
                        "failed to deduce type of copy ", MTI);
          vd = TypeTree(BaseType::Pointer).Only(0, &MTI);
          goto known;
        }
        if (errorIfNoType) {
          std::string str;
          raw_string_ostream ss(str);
          ss << "Cannot deduce type of copy " << MTI;
          EmitNoTypeError(str, MTI, gutils, BuilderZ);
          vd = TypeTree(BaseType::Integer).Only(0, &MTI);
        } else {
          vd = TypeTree(BaseType::Pointer).Only(0, &MTI);
        }
      }

    known:;
      // Copying pointers out of a constant source gives the destination's
      // shadow those pointers themselves (shadow_src below is the primal
      // source), so without runtime activity they are their own derivative
      // storage, as for a store of a constant pointer. Report it as that
      // store is, when the pointers come from data of a constant argument;
      // a copy ConstantPlaces proved only feeds loads it marked inactive.
      if (!gutils->runtimeActivity && !CustomErrorHandler &&
          gutils->isConstantValue(orig_src) &&
          !MTI.getMetadata(ConstantPlaceStoreMD)) {
        bool copiesPointer = vd[{-1}] == BaseType::Pointer &&
                             vd[{-1, -1}] != BaseType::Integer;
        for (size_t i = 0; i < size && !copiesPointer; ++i)
          copiesPointer = vd[{(int)i}] == BaseType::Pointer &&
                          vd[{(int)i, -1}] != BaseType::Integer;
        SmallVector<unsigned, 2> Formals;
        if (copiesPointer)
          gutils->constantArgumentsOf(orig_src, Formals);
        if (!Formals.empty()) {
          std::string str = gutils->mismatchedActivityMessage(MTI, *orig_src);
          gutils->mixedActivity(MTI, orig_src, str);
        }
      }
      if (MTI.getMetadata(ConstantPlaceStoreMD) &&
          gutils->isConstantValue(orig_src) && isa<ConstantInt>(new_size)) {
        size_t pointerSize = DL.getPointerSize();
        bool everywhere = vd[{-1}] == BaseType::Pointer;
        for (size_t i = 0; i + pointerSize <= size;) {
          if (everywhere || vd[{(int)i}] == BaseType::Pointer) {
            constPointerOffsets.push_back(i);
            i += pointerSize;
          } else
            ++i;
        }
      }

      {

        unsigned start = 0;
        while (1) {
          unsigned nextStart = size;

          auto dt = vd[{-1}];
          for (size_t i = start; i < size; ++i) {
            bool Legal = true;
            auto tmp = dt;
            auto next = vd[{(int)i}];
            tmp.checkedOrIn(next, /*PointerIntSame*/ true, Legal);
            // Prevent fusion of {Anything, Float} since anything is an int rule
            // but float requires zeroing.
            if ((dt == BaseType::Anything &&
                 (next != BaseType::Anything && next.isKnown())) ||
                (next == BaseType::Anything &&
                 (dt != BaseType::Anything && dt.isKnown())))
              Legal = false;
            if (!Legal) {
              if (Mode == DerivativeMode::ForwardMode ||
                  Mode == DerivativeMode::ForwardModeError) {
                // if both are floats (of any type), forward mode is the same.
                //   + [potentially zero if const, otherwise copy]
                // if both are int/pointer (of any type), also the same
                //   + copy
                // if known non-constant, also the same
                //   + copy
                if ((dt.isFloat() == nullptr) ==
                    (vd[{(int)i}].isFloat() == nullptr)) {
                  Legal = true;
                }
                if (!gutils->isConstantValue(orig_src) &&
                    !gutils->runtimeActivity) {
                  Legal = true;
                }
              }
              if (!Legal) {
                nextStart = i;
                break;
              }
            } else
              dt = tmp;
          }
          if (!dt.isKnown()) {
            TR.dump();
            llvm::errs() << " vd:" << vd.str() << " start:" << start
                         << " size: " << size << " dt:" << dt.str() << "\n";
          }
          assert(dt.isKnown());
          toIterate.emplace_back(dt.isFloat(), start, nextStart - start);

          if (nextStart == size)
            break;
          start = nextStart;
        }
      }
    }

    // The ranges of a memmove may overlap, and then one segment's source may be
    // another segment's destination. The segments must be done in an order in
    // which none overwrites what another has still to read: the copies of the
    // shadow back to front if the destination is above the source, and the
    // derivatives in the reverse pass back to front if it is below (as within a
    // segment, see getOrInsertDifferentialFloatMemmove). That is only known at
    // run time. So the calls for the segments of one kind (a float type, or
    // none) keep their order, and when they have to go back to front, the call
    // for segment k does segment mirror[k] instead: the one as far from the end
    // among the segments of that kind as k is from the start. Segments of
    // different kinds do not overlap each other's ranges in a move by whole
    // elements. A call does another segment by moving its pointers by the
    // selected complete offset, so the segments of a float type are made equal
    // in length first, by giving each element a segment of its own.
    SmallVector<size_t, 4> mirror, seglength;
    if (ID == Intrinsic::memmove && toIterate.size() > 1 &&
        isa<ConstantInt>(new_size)) {
      uint64_t moveSize = cast<ConstantInt>(new_size)->getZExtValue();
      auto &DL = gutils->newFunc->getParent()->getDataLayout();
      std::map<Type *, std::set<size_t>> lengths;
      for (size_t k = 0; k < toIterate.size(); k++)
        lengths[std::get<0>(toIterate[k])].insert(
            memTransferSegmentEnd(toIterate, k, moveSize) -
            std::get<1>(toIterate[k]));
      decltype(toIterate) split;
      for (size_t k = 0; k < toIterate.size(); k++) {
        auto [floatTy, start, size] = toIterate[k];
        size_t elsize = floatTy ? DL.getTypeAllocSize(floatTy) : 0;
        if (floatTy && lengths[floatTy].size() > 1 &&
            (memTransferSegmentEnd(toIterate, k, moveSize) - start) % elsize ==
                0) {
          for (size_t o = start;
               o < memTransferSegmentEnd(toIterate, k, moveSize); o += elsize)
            split.emplace_back(floatTy, o, elsize);
        } else {
          split.emplace_back(floatTy, start, size);
        }
      }
      toIterate = split;
      std::map<Type *, SmallVector<size_t, 4>> kinds;
      for (size_t k = 0; k < toIterate.size(); k++) {
        kinds[std::get<0>(toIterate[k])].push_back(k);
        seglength.push_back(memTransferSegmentEnd(toIterate, k, moveSize) -
                            std::get<1>(toIterate[k]));
      }
      mirror.resize(toIterate.size());
      for (auto &pair : kinds)
        for (size_t j = 0; j < pair.second.size(); j++)
          mirror[pair.second[j]] = pair.second[pair.second.size() - 1 - j];
    }
    size_t segment = 0;

    // llvm::errs() << "MIT: " << MTI << "|size: " << size << " vd: " <<
    // vd.str() << "\n";

    bool forwardsShadow, backwardsShadow;
    shadowStoreSchedule(MTI, orig_dst, forwardsShadow, backwardsShadow);

    if (Mode == DerivativeMode::ForwardModeSplit &&
        gutils->isConstantValue(orig_src)) {
      // SubTransferHelper does nothing for constant numbers in this mode.
      auto numbers = backwardsShadow
                         ? numberParts(toIterate)
                         : certainNumbers(MTI, orig_dst, MTI.getArgOperand(2));
      clearNumbers(MTI, orig_dst, new_size, dstAlign, numbers, BuilderZ);
    }

    for (auto &&[floatTy_ref, seg_start_ref, seg_size_ref] : toIterate) {
      auto floatTy = floatTy_ref;
      auto seg_start = seg_start_ref;
      auto seg_size = seg_size_ref;

      Value *length = new_size;
      if (seg_start != std::get<1>(toIterate.back())) {
        length = ConstantInt::get(new_size->getType(), seg_start + seg_size);
      }
      if (seg_start != 0)
        length = BuilderZ.CreateSub(
            length, ConstantInt::get(new_size->getType(), seg_start));

      unsigned subdstalign =
          commonAlignment(dstAlign.valueOrOne(), seg_start).value();
      unsigned subsrcalign =
          commonAlignment(srcAlign.valueOrOne(), seg_start).value();
      // The segment this call does instead when the calls go back to front,
      // its start, and its length.
      size_t k = segment++;
      size_t m = k < mirror.size() ? mirror[k] : k;
      size_t mirrorStart = std::get<1>(toIterate[m]);
      Value *mlength = length;
      if (m != k)
        mlength = ConstantInt::get(new_size->getType(), seglength[m]);
      if (m != k) {
        subdstalign = std::min<unsigned>(
            subdstalign,
            commonAlignment(dstAlign.valueOrOne(), mirrorStart).value());
        subsrcalign = std::min<unsigned>(
            subsrcalign,
            commonAlignment(srcAlign.valueOrOne(), mirrorStart).value());
      }
      IRBuilder<> BuilderZ(gutils->getNewFromOriginal(&MTI));
      Value *shadow_dst = gutils->isConstantValue(orig_dst)
                              ? nullptr
                              : gutils->invertPointerM(orig_dst, BuilderZ);
      Value *shadow_src = gutils->isConstantValue(orig_src)
                              ? nullptr
                              : gutils->invertPointerM(orig_src, BuilderZ);

      auto rev_rule = [&](Value *shadow_dst, Value *shadow_src) {
        if (shadow_dst == nullptr)
          shadow_dst = gutils->getNewFromOriginal(orig_dst);
        if (shadow_src == nullptr)
          shadow_src = gutils->getNewFromOriginal(orig_src);
        Value *primal_dst = gutils->getNewFromOriginal(orig_dst);
        Value *primal_src = gutils->getNewFromOriginal(orig_src);
        Value *seg_length = length;
        size_t offset = seg_start;
        bool shadowsLookedUp = false;
        // Whether SubTransferHelper copies the segment in the forward pass.
        bool copies = floatTy
                          ? Mode == DerivativeMode::ForwardModeSplit
                          : (forwardsShadow &&
                             (Mode == DerivativeMode::ReverseModePrimal ||
                              Mode == DerivativeMode::ReverseModeCombined)) ||
                                (backwardsShadow &&
                                 (Mode == DerivativeMode::ReverseModeGradient ||
                                  Mode == DerivativeMode::ForwardModeSplit));
        if (canMirrorMemTransfer(k, m, shadow_dst, shadow_src) &&
            mlength == length && floatTy &&
            (Mode == DerivativeMode::ReverseModeGradient ||
             Mode == DerivativeMode::ReverseModeCombined)) {
          // The derivative is taken in the reverse pass, from the looked up
          // pointers: back to front if the destination is below the source.
          IRBuilder<> Builder2(&MTI);
          gutils->getReverseBuilder(Builder2);
          shadow_dst = gutils->lookupM(shadow_dst, Builder2);
          shadow_src = gutils->lookupM(shadow_src, Builder2);
          Value *backwards = Builder2.CreateICmpULT(shadow_dst, shadow_src);
          Value *selectedOffset = Builder2.CreateSelect(
              backwards, ConstantInt::get(new_size->getType(), mirrorStart),
              ConstantInt::get(new_size->getType(), seg_start));
          shadow_dst =
              memTransferOffsetPointer(Builder2, shadow_dst, selectedOffset);
          shadow_src =
              memTransferOffsetPointer(Builder2, shadow_src, selectedOffset);
          offset = 0;
          if (gutils->runtimeActivity) {
            primal_dst = memTransferOffsetPointer(
                Builder2, gutils->lookupM(primal_dst, Builder2),
                selectedOffset);
            primal_src = memTransferOffsetPointer(
                Builder2, gutils->lookupM(primal_src, Builder2),
                selectedOffset);
          }
          shadowsLookedUp = true;
        } else if (canMirrorMemTransfer(k, m, shadow_dst, shadow_src) &&
                   copies) {
          // The copy of the shadow is made in the forward pass: back to front
          // if the destination is above the source.
          // Split-forward float transfers are prepended by getForwardBuilder,
          // so their emission order is the reverse of the visitation order.
          Value *backwards =
              floatTy && Mode == DerivativeMode::ForwardModeSplit
                  ? BuilderZ.CreateICmpULT(shadow_dst, shadow_src)
                  : BuilderZ.CreateICmpUGT(shadow_dst, shadow_src);
          Value *selectedOffset = BuilderZ.CreateSelect(
              backwards, ConstantInt::get(new_size->getType(), mirrorStart),
              ConstantInt::get(new_size->getType(), seg_start));
          shadow_dst =
              memTransferOffsetPointer(BuilderZ, shadow_dst, selectedOffset);
          shadow_src =
              memTransferOffsetPointer(BuilderZ, shadow_src, selectedOffset);
          primal_dst =
              memTransferOffsetPointer(BuilderZ, primal_dst, selectedOffset);
          primal_src =
              memTransferOffsetPointer(BuilderZ, primal_src, selectedOffset);
          offset = 0;
          seg_length = BuilderZ.CreateSelect(backwards, mlength, length);
        }
        SubTransferHelper(gutils, Mode, floatTy, ID, subdstalign, subsrcalign,
                          /*offset*/ offset, gutils->isConstantValue(orig_dst),
                          shadow_dst, primal_dst,
                          gutils->isConstantValue(orig_src), shadow_src,
                          primal_src,
                          /*length*/ seg_length, /*volatile*/ isVolatile, &MTI,
                          /*allowForward*/ forwardsShadow, shadowsLookedUp,
                          /*backwardsShadow*/ backwardsShadow);
      };

      auto fwd_rule = [&](Value *ddst, Value *dsrc) {
        if (ddst == nullptr)
          ddst = gutils->getNewFromOriginal(orig_dst);
        if (dsrc == nullptr)
          dsrc = gutils->getNewFromOriginal(orig_src);
        Value *copyOffset = ConstantInt::get(new_size->getType(), seg_start);
        Value *segmentLength = length;
        // The copy goes back to front if the destination is above the source.
        if (canMirrorMemTransfer(k, m, ddst, dsrc) &&
            !(floatTy && gutils->isConstantValue(orig_src))) {
          Value *backwards = BuilderZ.CreateICmpUGT(ddst, dsrc);
          copyOffset = BuilderZ.CreateSelect(
              backwards, ConstantInt::get(new_size->getType(), mirrorStart),
              copyOffset);
          segmentLength = BuilderZ.CreateSelect(backwards, mlength, length);
        }
        // With runtime activity, memory that is inactive when the program runs
        // is its own shadow. MTI moves its data after this, and may still read
        // what would be zeroed or moved here.
        if (gutils->runtimeActivity && (floatTy || ID == Intrinsic::memmove)) {
          Value *isOwnShadow =
              BuilderZ.CreateICmpEQ(ddst, gutils->getNewFromOriginal(orig_dst));
          segmentLength = BuilderZ.CreateSelect(
              isOwnShadow, Constant::getNullValue(length->getType()),
              segmentLength);
        }
        MaybeAlign dalign;
        if (subdstalign)
          dalign = MaybeAlign(subdstalign);
        MaybeAlign salign;
        if (subsrcalign)
          salign = MaybeAlign(subsrcalign);
        ddst = memTransferOffsetPointer(BuilderZ, ddst, copyOffset);
        CallInst *call;
        if (floatTy && gutils->isConstantValue(orig_src)) {
          call = BuilderZ.CreateMemSet(
              ddst, ConstantInt::get(Type::getInt8Ty(ddst->getContext()), 0),
              segmentLength, dalign, cast<ConstantInt>(isVolatile)->isOne());
        } else {
          dsrc = memTransferOffsetPointer(BuilderZ, dsrc, copyOffset);

          // With runtime activity, a source that is inactive at runtime has
          // its primal as its shadow. Its float data has a zero derivative, so
          // zero the shadow instead of copying the primal into it.
          Value *copyLength = segmentLength;
          Value *zeroLength = nullptr;
          if (floatTy && gutils->runtimeActivity) {
            Value *src = memTransferOffsetPointer(
                BuilderZ, gutils->getNewFromOriginal(orig_src), copyOffset);
            if (src->getType() != dsrc->getType())
              src = BuilderZ.CreatePointerBitCastOrAddrSpaceCast(
                  src, dsrc->getType());
            Value *inactive = BuilderZ.CreateICmpEQ(dsrc, src);
            Value *zero = ConstantInt::get(length->getType(), 0);
            copyLength = BuilderZ.CreateSelect(inactive, zero, segmentLength);
            zeroLength = BuilderZ.CreateSelect(inactive, segmentLength, zero);
          }

          if (ID == Intrinsic::memmove) {
            call =
                BuilderZ.CreateMemMove(ddst, dalign, dsrc, salign, copyLength);
          } else {
            call =
                BuilderZ.CreateMemCpy(ddst, dalign, dsrc, salign, copyLength);
          }
          call->setAttributes(
              attributesOfPart(MTI, dstAlign ? dalign : MaybeAlign(),
                               srcAlign ? salign : MaybeAlign()));

          if (zeroLength)
            BuilderZ.CreateMemSet(
                ddst, ConstantInt::get(Type::getInt8Ty(ddst->getContext()), 0),
                zeroLength, dalign);
        }
        // TODO shadow scope/noalias (performance)
        call->setMetadata(LLVMContext::MD_alias_scope,
                          MTI.getMetadata(LLVMContext::MD_alias_scope));
        call->setMetadata(LLVMContext::MD_noalias,
                          MTI.getMetadata(LLVMContext::MD_noalias));
        call->setMetadata(LLVMContext::MD_tbaa,
                          MTI.getMetadata(LLVMContext::MD_tbaa));
        call->setMetadata(LLVMContext::MD_tbaa_struct,
                          MTI.getMetadata(LLVMContext::MD_tbaa_struct));
        call->setMetadata(LLVMContext::MD_invariant_group,
                          MTI.getMetadata(LLVMContext::MD_invariant_group));
        if (auto m = hasMetadata(&MTI, "enzyme_truetype"))
          if (auto sliced = sliceTrueType(m, seg_start, seg_size))
            call->setMetadata("enzyme_truetype", sliced);
        call->setTailCallKind(MTI.getTailCallKind());
      };

      if (Mode == DerivativeMode::ForwardMode ||
          Mode == DerivativeMode::ForwardModeError)
        applyChainRule(BuilderZ, fwd_rule, shadow_dst, shadow_src);
      else
        applyChainRule(BuilderZ, rev_rule, shadow_dst, shadow_src);
    }

    // Every load of these pointers from the destination is marked inactive,
    // so nothing reads them from the shadow. A null there, after the copy of
    // the segments put the primal pointers there, keeps the constant data
    // from being offered as derivative storage, as for the store of such a
    // pointer (visitCommonStore).
    bool shadowCopied =
        Mode == DerivativeMode::ForwardMode ||
        Mode == DerivativeMode::ForwardModeError ||
        (forwardsShadow && (Mode == DerivativeMode::ReverseModePrimal ||
                            Mode == DerivativeMode::ReverseModeCombined)) ||
        (backwardsShadow && (Mode == DerivativeMode::ReverseModeGradient ||
                             Mode == DerivativeMode::ForwardModeSplit));
    if (shadowCopied && !constPointerOffsets.empty()) {
      Value *shadow_dst = gutils->invertPointerM(orig_dst, BuilderZ);
      auto null_rule = [&](Value *ddst) {
        for (size_t offset : constPointerOffsets) {
          Value *at = memTransferOffsetPointer(
              BuilderZ, ddst, ConstantInt::get(new_size->getType(), offset));
          auto AS = cast<PointerType>(at->getType())->getAddressSpace();
          auto PT = getInt8PtrTy(MTI.getContext());
          at = BuilderZ.CreatePointerCast(at, getPointerType(PT, AS));
          BuilderZ.CreateAlignedStore(ConstantPointerNull::get(PT), at,
                                      Align(1));
        }
      };
      applyChainRule(BuilderZ, null_rule, shadow_dst);
    }

    eraseIfUnused(MTI);
  }

  void visitFenceInst(llvm::FenceInst &FI) {
    using namespace llvm;

    switch (Mode) {
    default:
      break;
    case DerivativeMode::ReverseModeGradient:
    case DerivativeMode::ReverseModeCombined: {
      bool emitReverse = true;
      if (EnzymeJuliaAddrLoad) {
        if (auto prev = dyn_cast_or_null<CallBase>(FI.getPrevNode())) {
          if (auto F = prev->getCalledFunction())
            if (F->getName() == "julia.safepoint")
              emitReverse = false;
        }
        if (auto prev = dyn_cast_or_null<CallBase>(FI.getNextNode())) {
          if (auto F = prev->getCalledFunction())
            if (F->getName() == "julia.safepoint")
              emitReverse = false;
        }
      }
      if (emitReverse) {
        IRBuilder<> Builder2(&FI);
        getReverseBuilder(Builder2);
        auto order = FI.getOrdering();
        switch (order) {
        case AtomicOrdering::Acquire:
          order = AtomicOrdering::Release;
          break;
        case AtomicOrdering::Release:
          order = AtomicOrdering::Acquire;
          break;
        default:
          break;
        }
        Builder2.CreateFence(order, FI.getSyncScopeID());
      }
    }
    }
    eraseIfUnused(FI);
  }

  void visitIntrinsicInst(llvm::IntrinsicInst &II) {
    using namespace llvm;

    if (II.getIntrinsicID() == Intrinsic::stacksave) {
      eraseIfUnused(II, /*erase*/ true, /*check*/ false);
      return;
    }
    if (II.getIntrinsicID() == Intrinsic::stackrestore ||
        II.getIntrinsicID() == Intrinsic::lifetime_end ||
        II.getCalledFunction()->getName() == "llvm.enzyme.lifetime_end") {
      eraseIfUnused(II, /*erase*/ true, /*check*/ false);
      return;
    }
#if LLVM_VERSION_MAJOR >= 20
    if (II.getIntrinsicID() == Intrinsic::experimental_memset_pattern) {
      visitMemSetCommon(II);
      return;
    }
#endif

    // When compiling Enzyme against standard LLVM, and not Intel's
    // modified version of LLVM, the intrinsic `llvm.intel.subscript` is
    // not fully understood by LLVM. One of the results of this is that the ID
    // of the intrinsic is set to Intrinsic::not_intrinsic - hence we are
    // handling the intrinsic here.
    bool pointerIdentity = isIntelSubscriptIntrinsic(II);
#if LLVM_VERSION_MAJOR >= 16
    // The address of a thread-local global is a pointer whose shadow is the
    // address of the shadow global; it carries no derivative of its own.
    pointerIdentity |= II.getIntrinsicID() == Intrinsic::threadlocal_address;
#endif
    if (pointerIdentity) {
      if (Mode == DerivativeMode::ForwardModeSplit ||
          Mode == DerivativeMode::ForwardModeError ||
          Mode == DerivativeMode::ForwardMode) {
        forwardModeInvertedPointerFallback(II);
      }
    } else {
      SmallVector<Value *, 2> orig_ops(II.getNumOperands());

      for (unsigned i = 0; i < II.getNumOperands(); ++i) {
        orig_ops[i] = II.getOperand(i);
      }
      if (handleAdjointForIntrinsic(II.getIntrinsicID(), II, orig_ops))
        return;
    }
    if (gutils->knownRecomputeHeuristic.find(&II) !=
        gutils->knownRecomputeHeuristic.end()) {
      if (!gutils->knownRecomputeHeuristic[&II]) {
        CallInst *const newCall =
            cast<CallInst>(gutils->getNewFromOriginal(&II));
        IRBuilder<> BuilderZ(newCall);
        BuilderZ.setFastMathFlags(getFast());

        gutils->cacheForReverse(BuilderZ, newCall,
                                getIndex(&II, CacheType::Self, BuilderZ));
      }
    }
    eraseIfUnused(II);
  }

  bool
  handleAdjointForIntrinsic(llvm::Intrinsic::ID ID, llvm::Instruction &I,
                            llvm::SmallVectorImpl<llvm::Value *> &orig_ops) {
    using namespace llvm;

    Module *M = I.getParent()->getParent()->getParent();

    switch (ID) {
#if LLVM_VERSION_MAJOR < 20
    case Intrinsic::nvvm_ldg_global_i:
    case Intrinsic::nvvm_ldg_global_p:
    case Intrinsic::nvvm_ldg_global_f:
#endif
    case Intrinsic::nvvm_ldu_global_i:
    case Intrinsic::nvvm_ldu_global_p:
    case Intrinsic::nvvm_ldu_global_f: {
      auto CI = cast<ConstantInt>(I.getOperand(1));
      visitLoadLike(I, /*Align*/ MaybeAlign(CI->getZExtValue()),
                    /*constantval*/ false);
      return false;
    }
    default:
      break;
    }

    if (ID == Intrinsic::masked_store) {
      auto align0 = cast<ConstantInt>(I.getOperand(2))->getZExtValue();
      auto align = MaybeAlign(align0);
      visitCommonStore(I, /*orig_ptr*/ I.getOperand(1),
                       /*orig_val*/ I.getOperand(0), align,
                       /*isVolatile*/ false, llvm::AtomicOrdering::NotAtomic,
                       SyncScope::SingleThread,
                       /*mask*/ gutils->getNewFromOriginal(I.getOperand(3)));
      return false;
    }
    if (ID == Intrinsic::masked_load) {
      auto align0 = cast<ConstantInt>(I.getOperand(1))->getZExtValue();
      auto align = MaybeAlign(align0);
      auto &DL = gutils->newFunc->getParent()->getDataLayout();
      bool constantval = parseTBAA(I, DL, nullptr)[{-1}].isIntegral();
      visitLoadLike(I, align, constantval,
                    /*mask*/ gutils->getNewFromOriginal(I.getOperand(2)),
                    /*orig_maskInit*/ I.getOperand(3));
      return false;
    }

    auto mod = I.getParent()->getParent()->getParent();
    auto called = cast<CallInst>(&I)->getCalledFunction();
    (void)called;
    switch (ID) {
#include "IntrinsicDerivatives.inc"
    default:
      break;
    }

    switch (Mode) {
    case DerivativeMode::ReverseModePrimal: {
      switch (ID) {
#if LLVM_VERSION_MAJOR <= 20
      case Intrinsic::nvvm_barrier0:
#else
      case Intrinsic::nvvm_barrier_cta_sync_aligned_all:
      case Intrinsic::nvvm_barrier_cta_sync_aligned_count:
#endif
#if LLVM_VERSION_MAJOR < 22 || defined(ENZYME_LLVM22_PRERELEASE)
      case Intrinsic::nvvm_barrier0_popc:
      case Intrinsic::nvvm_barrier0_and:
      case Intrinsic::nvvm_barrier0_or:
#else
      case Intrinsic::nvvm_barrier_cta_red_and_aligned_all:
      case Intrinsic::nvvm_barrier_cta_red_and_aligned_count:
      case Intrinsic::nvvm_barrier_cta_red_or_aligned_all:
      case Intrinsic::nvvm_barrier_cta_red_or_aligned_count:
      case Intrinsic::nvvm_barrier_cta_red_popc_aligned_all:
      case Intrinsic::nvvm_barrier_cta_red_popc_aligned_count:
#endif
      case Intrinsic::nvvm_membar_cta:
      case Intrinsic::nvvm_membar_gl:
      case Intrinsic::nvvm_membar_sys:
      case Intrinsic::amdgcn_s_barrier:
#if LLVM_VERSION_MAJOR >= 20
      case Intrinsic::fake_use:
#endif
        return false;
      default:
        if (gutils->isConstantInstruction(&I))
          return false;
        if (ID == Intrinsic::umax || ID == Intrinsic::smax ||
            ID == Intrinsic::abs || ID == Intrinsic::sadd_with_overflow ||
            ID == Intrinsic::uadd_with_overflow ||
            ID == Intrinsic::smul_with_overflow ||
            ID == Intrinsic::umul_with_overflow ||
            ID == Intrinsic::ssub_with_overflow ||
            ID == Intrinsic::usub_with_overflow)
          if (looseTypeAnalysis) {
            EmitWarning("CannotDeduceType", I,
                        "failed to deduce type of intrinsic ", I);
            return false;
          }
        std::string s;
        llvm::raw_string_ostream ss(s);
        ss << *gutils->oldFunc << "\n";
        ss << *gutils->newFunc << "\n";
        ss << "cannot handle (augmented) unknown intrinsic\n" << I;
        IRBuilder<> BuilderZ(&I);
        getForwardBuilder(BuilderZ);
        EmitNoDerivativeError(ss.str(), I, gutils, BuilderZ);
        return false;
      }
      return false;
    }

    case DerivativeMode::ReverseModeCombined:
    case DerivativeMode::ReverseModeGradient: {

      IRBuilder<> Builder2(&I);
      getReverseBuilder(Builder2);

      Value *vdiff = nullptr;
      if (!gutils->isConstantValue(&I)) {
        vdiff = diffe(&I, Builder2);
        setDiffe(&I, Constant::getNullValue(gutils->getShadowType(I.getType())),
                 Builder2);
      }
      (void)vdiff;

      switch (ID) {
#if LLVM_VERSION_MAJOR < 22 || defined(ENZYME_LLVM22_PRERELEASE)
      case Intrinsic::nvvm_barrier0_popc:
      case Intrinsic::nvvm_barrier0_and:
      case Intrinsic::nvvm_barrier0_or: {
        SmallVector<Value *, 1> args = {};
#if LLVM_VERSION_MAJOR > 20
        args.push_back(ConstantInt::get(Type::getInt32Ty(M->getContext()), 0));
        auto cal = cast<CallInst>(Builder2.CreateCall(
            getIntrinsicDeclaration(
                M, Intrinsic::nvvm_barrier_cta_sync_aligned_all),
            args));
        cal->setCallingConv(getIntrinsicDeclaration(
                                M, Intrinsic::nvvm_barrier_cta_sync_aligned_all)
                                ->getCallingConv());
#else
        auto cal = cast<CallInst>(Builder2.CreateCall(
            getIntrinsicDeclaration(M, Intrinsic::nvvm_barrier0), args));
        cal->setCallingConv(getIntrinsicDeclaration(M, Intrinsic::nvvm_barrier0)
                                ->getCallingConv());
#endif
        cal->setDebugLoc(gutils->getNewFromOriginal(I.getDebugLoc()));
        return false;
      }
#else
      case Intrinsic::nvvm_barrier_cta_red_and_aligned_all:
      case Intrinsic::nvvm_barrier_cta_red_or_aligned_all:
      case Intrinsic::nvvm_barrier_cta_red_popc_aligned_all: {
        Value *args[] = {
            lookup(gutils->getNewFromOriginal(orig_ops[0]), Builder2)};
        Function *syncFn = getIntrinsicDeclaration(
            M, Intrinsic::nvvm_barrier_cta_sync_aligned_all);
        CallInst *cal = Builder2.CreateCall(syncFn, args);
        cal->setCallingConv(syncFn->getCallingConv());
        cal->setDebugLoc(gutils->getNewFromOriginal(I.getDebugLoc()));
        return false;
      }
      case Intrinsic::nvvm_barrier_cta_red_and_aligned_count:
      case Intrinsic::nvvm_barrier_cta_red_or_aligned_count:
      case Intrinsic::nvvm_barrier_cta_red_popc_aligned_count: {
        Value *args[] = {
            lookup(gutils->getNewFromOriginal(orig_ops[0]), Builder2),
            lookup(gutils->getNewFromOriginal(orig_ops[1]), Builder2)};
        Function *syncFn = getIntrinsicDeclaration(
            M, Intrinsic::nvvm_barrier_cta_sync_aligned_count);
        CallInst *cal = Builder2.CreateCall(syncFn, args);
        cal->setCallingConv(syncFn->getCallingConv());
        cal->setDebugLoc(gutils->getNewFromOriginal(I.getDebugLoc()));
        return false;
      }
#endif

#if LLVM_VERSION_MAJOR <= 20
      case Intrinsic::nvvm_barrier0:
#else
      case Intrinsic::nvvm_barrier_cta_sync_aligned_all:
      case Intrinsic::nvvm_barrier_cta_sync_aligned_count:
#endif
      case Intrinsic::amdgcn_s_barrier:
      case Intrinsic::nvvm_membar_cta:
      case Intrinsic::nvvm_membar_gl:
      case Intrinsic::nvvm_membar_sys: {
        SmallVector<Value *, 2> args = {};
#if LLVM_VERSION_MAJOR > 20
        if (ID == Intrinsic::nvvm_barrier_cta_sync_aligned_all ||
            ID == Intrinsic::nvvm_barrier_cta_sync_aligned_count) {
          auto *CB = cast<CallBase>(&I);
          for (Use &arg : CB->args())
            args.push_back(
                lookup(gutils->getNewFromOriginal(arg.get()), Builder2));
        }
#endif
        auto cal = cast<CallInst>(
            Builder2.CreateCall(getIntrinsicDeclaration(M, ID), args));
        cal->setCallingConv(getIntrinsicDeclaration(M, ID)->getCallingConv());
        cal->setDebugLoc(gutils->getNewFromOriginal(I.getDebugLoc()));
        return false;
      }

      case Intrinsic::lifetime_start: {
        if (gutils->isConstantInstruction(&I))
          return false;
        SmallVector<Value *, 2> args = {
            lookup(gutils->getNewFromOriginal(orig_ops[0]), Builder2),
            lookup(gutils->getNewFromOriginal(orig_ops[1]), Builder2)};
        Type *tys[] = {args[1]->getType()};
        auto cal = Builder2.CreateCall(
            getIntrinsicDeclaration(M, Intrinsic::lifetime_end, tys), args);
        cal->setCallingConv(
            getIntrinsicDeclaration(M, Intrinsic::lifetime_end, tys)
                ->getCallingConv());
        return false;
      }

#if LLVM_VERSION_MAJOR >= 20
      case Intrinsic::fake_use:
        return false;
#endif

      case Intrinsic::vector_reduce_fmax: {
        if (vdiff && !gutils->isConstantValue(orig_ops[0])) {
          auto prev = lookup(gutils->getNewFromOriginal(orig_ops[0]), Builder2);
          auto VT = cast<VectorType>(orig_ops[0]->getType());

          assert(!VT->getElementCount().isScalable());
          size_t numElems = VT->getElementCount().getKnownMinValue();
          SmallVector<Value *> elems;
          SmallVector<Value *> cmps;

          for (size_t i = 0; i < numElems; ++i)
            elems.push_back(Builder2.CreateExtractElement(prev, (uint64_t)i));

          Value *curmax = elems[0];
          for (size_t i = 0; i < numElems - 1; ++i) {
            cmps.push_back(Builder2.CreateFCmpOLT(curmax, elems[i + 1]));
            if (i + 2 != numElems)
              curmax = CreateSelect(Builder2, cmps[i], elems[i + 1], curmax);
          }

          auto rule = [&](Value *vdiff) {
            auto nv = Constant::getNullValue(orig_ops[0]->getType());
            Value *res = Builder2.CreateInsertElement(nv, vdiff, (uint64_t)0);

            for (size_t i = 0; i < numElems - 1; ++i) {
              auto rhs_v = Builder2.CreateInsertElement(nv, vdiff, i + 1);
              res = CreateSelect(Builder2, cmps[i], rhs_v, res);
            }
            return res;
          };
          Value *dif0 =
              applyChainRule(orig_ops[0]->getType(), Builder2, rule, vdiff);
          addToDiffe(orig_ops[0], dif0, Builder2, I.getType());
        }
        return false;
      }
      default:
        if (gutils->isConstantInstruction(&I))
          return false;
        if (ID == Intrinsic::umax || ID == Intrinsic::smax ||
            ID == Intrinsic::abs || ID == Intrinsic::sadd_with_overflow ||
            ID == Intrinsic::uadd_with_overflow ||
            ID == Intrinsic::smul_with_overflow ||
            ID == Intrinsic::umul_with_overflow ||
            ID == Intrinsic::ssub_with_overflow ||
            ID == Intrinsic::usub_with_overflow)
          if (looseTypeAnalysis) {
            EmitWarning("CannotDeduceType", I,
                        "failed to deduce type of intrinsic ", I);
            return false;
          }
        std::string s;
        llvm::raw_string_ostream ss(s);
        ss << *gutils->oldFunc << "\n";
        ss << *gutils->newFunc << "\n";
        if (Intrinsic::isOverloaded(ID))
          ss << "cannot handle (reverse) unknown intrinsic\n"
             << Intrinsic::getName(ID, ArrayRef<Type *>(),
                                   gutils->oldFunc->getParent(), nullptr)
             << "\n"
             << I;
        else
          ss << "cannot handle (reverse) unknown intrinsic\n"
             << Intrinsic::getName(ID) << "\n"
             << I;
        EmitNoDerivativeError(ss.str(), I, gutils, Builder2);
        return false;
      }
      return false;
    }
    case DerivativeMode::ForwardModeSplit:
    case DerivativeMode::ForwardModeError:
    case DerivativeMode::ForwardMode: {

      IRBuilder<> Builder2(&I);
      getForwardBuilder(Builder2);

      switch (ID) {

      case Intrinsic::vector_reduce_fmax: {
        if (gutils->isConstantInstruction(&I))
          return false;
        auto prev = gutils->getNewFromOriginal(orig_ops[0]);
        auto VT = cast<VectorType>(orig_ops[0]->getType());

        assert(!VT->getElementCount().isScalable());
        size_t numElems = VT->getElementCount().getKnownMinValue();
        SmallVector<Value *> elems;
        SmallVector<Value *> cmps;

        for (size_t i = 0; i < numElems; ++i)
          elems.push_back(Builder2.CreateExtractElement(prev, (uint64_t)i));

        Value *curmax = elems[0];
        for (size_t i = 0; i < numElems - 1; ++i) {
          cmps.push_back(Builder2.CreateFCmpOLT(curmax, elems[i + 1]));
          if (i + 2 != numElems)
            curmax = CreateSelect(Builder2, cmps[i], elems[i + 1], curmax);
        }

        auto rule = [&](Value *vdiff) {
          Value *res = Builder2.CreateExtractElement(vdiff, (uint64_t)0);

          for (size_t i = 0; i < numElems - 1; ++i) {
            auto rhs_v = Builder2.CreateExtractElement(vdiff, i + 1);
            res = CreateSelect(Builder2, cmps[i], rhs_v, res);
          }
          return res;
        };
        auto vdiff = diffe(orig_ops[0], Builder2);

        Value *dif = applyChainRule(I.getType(), Builder2, rule, vdiff);
        setDiffe(&I, dif, Builder2);
        return false;
      }
#if LLVM_VERSION_MAJOR >= 20
      case Intrinsic::fake_use:
        return false;
#endif
      default:
        Value *toset = nullptr;
        if (!gutils->isConstantValue(&I)) {
          toset = Constant::getNullValue(gutils->getShadowType(I.getType()));
          // The derivative would call a function through the null pointer.
          if (ID == Intrinsic::load_relative) {
            std::string s;
            llvm::raw_string_ostream ss(s);
            ss << "cannot find shadow for " << I;
            if (auto shadow = EmitNoShadowError(ss.str(), I, I.getDebugLoc(),
                                                gutils, Builder2))
              toset = shadow;
          }
        }
        if (!gutils->isConstantInstruction(&I)) {
          bool isInteger =
              ID == Intrinsic::umax || ID == Intrinsic::smax ||
              ID == Intrinsic::abs || ID == Intrinsic::sadd_with_overflow ||
              ID == Intrinsic::uadd_with_overflow ||
              ID == Intrinsic::smul_with_overflow ||
              ID == Intrinsic::umul_with_overflow ||
              ID == Intrinsic::ssub_with_overflow ||
              ID == Intrinsic::usub_with_overflow;
          if (isInteger && looseTypeAnalysis) {
            EmitWarning("CannotDeduceType", I,
                        "failed to deduce type of intrinsic ", I);
          } else {
            std::string s;
            llvm::raw_string_ostream ss(s);
            ss << "cannot handle (forward) unknown intrinsic\n";
            if (Intrinsic::isOverloaded(ID))
              ss << Intrinsic::getName(ID, ArrayRef<Type *>(),
                                       gutils->oldFunc->getParent(), nullptr);
            else
              ss << Intrinsic::getName(ID);
            ss << "\n" << I;
            EmitNoDerivativeError(ss.str(), I, gutils, Builder2);
          }
        }
        // This erases the placeholder of the shadow, where Builder2 inserts.
        // An error handler that emits code needs that position, so it is last.
        if (toset)
          setDiffe(&I, toset, Builder2);
        return false;
      }
      return false;
    }
    }

    return false;
  }

// first one allows adding attributes to blas functions declared in the second
#include "BlasAttributor.inc"
#include "BlasDerivatives.inc"

  void visitOMPCall(llvm::CallInst &call) {
    using namespace llvm;

    Function *kmpc = call.getCalledFunction();

    if (overwritten_args_map.find(&call) == overwritten_args_map.end()) {
      llvm::errs() << " call: " << call << "\n";
      for (auto &pair : overwritten_args_map) {
        llvm::errs() << " + " << *pair.first << "\n";
      }
    }

    auto found_ow = overwritten_args_map.find(&call);
    assert(found_ow != overwritten_args_map.end());
    const uint8_t subsequent_calls_may_write = found_ow->second.subsequentWrites;
    const std::vector<bool> &overwritten_args = found_ow->second.overwrittenArgs;

    IRBuilder<> BuilderZ(gutils->getNewFromOriginal(&call));
    BuilderZ.setFastMathFlags(getFast());

    Function *task = dyn_cast<Function>(call.getArgOperand(2));
    if (task == nullptr && isa<ConstantExpr>(call.getArgOperand(2))) {
      task = dyn_cast<Function>(
          cast<ConstantExpr>(call.getArgOperand(2))->getOperand(0));
    }
    if (task == nullptr) {
      llvm::errs() << "could not derive underlying task from omp call: " << call
                   << "\n";
      llvm_unreachable("could not derive underlying task from omp call");
    }
    if (task->empty()) {
      llvm::errs()
          << "could not derive underlying task contents from omp call: " << call
          << "\n";
      llvm_unreachable(
          "could not derive underlying task contents from omp call");
    }

    auto called = task;
    // bool modifyPrimal = true;

    bool foreignFunction = called == nullptr;

    SmallVector<Value *, 8> args = {0, 0, 0};
    SmallVector<Value *, 8> pre_args = {0, 0, 0};
    std::vector<DIFFE_TYPE> argsInverted = {DIFFE_TYPE::CONSTANT,
                                            DIFFE_TYPE::CONSTANT};
    SmallVector<Instruction *, 4> postCreate;
    SmallVector<Instruction *, 4> userReplace;

    SmallVector<Value *, 4> OutTypes;
    SmallVector<Type *, 4> OutFPTypes;

    std::vector<bool> nowrite_shadows = {false, false};

    for (unsigned i = 3; i < call.arg_size(); ++i) {

      auto argi = gutils->getNewFromOriginal(call.getArgOperand(i));

      pre_args.push_back(argi);
      nowrite_shadows.push_back(false);

      if (Mode != DerivativeMode::ReverseModePrimal) {
        IRBuilder<> Builder2(&call);
        getReverseBuilder(Builder2);
        args.push_back(lookup(argi, Builder2));
      }

      auto argTy = gutils->getDiffeType(call.getArgOperand(i), foreignFunction);
      argsInverted.push_back(argTy);

      if (argTy == DIFFE_TYPE::CONSTANT) {
        continue;
      }

      auto argType = argi->getType();

      if (argTy == DIFFE_TYPE::DUP_ARG || argTy == DIFFE_TYPE::DUP_NONEED) {
        if (Mode != DerivativeMode::ReverseModePrimal) {
          IRBuilder<> Builder2(&call);
          getReverseBuilder(Builder2);
          args.push_back(
              lookup(gutils->invertPointerM(call.getArgOperand(i), Builder2),
                     Builder2));
        }

        auto baseOp = getBaseObject(call.getArgOperand(i));
        if (auto arg = dyn_cast<Argument>(baseOp)) {
          if (arg->getArgNo() < gutils->nowrite_shadows.size() &&
              gutils->nowrite_shadows[arg->getArgNo()]) {
            nowrite_shadows.back() = true;
          }
        }
        if (isAllocationCall(baseOp, gutils->TLI)) {
          if (gutils->isConstantValue(baseOp)) {
            nowrite_shadows.back() = true;
          } else if (Mode == DerivativeMode::ReverseModeCombined ||
                     Mode == DerivativeMode::ReverseModeGradient ||
                     Mode == DerivativeMode::ReverseModePrimal ||
                     Mode == DerivativeMode::ForwardModeSplit) {
            bool forwardsShadow = true;
            {
              auto found = gutils->backwardsOnlyShadows.find(baseOp);
              if (found != gutils->backwardsOnlyShadows.end()) {
                forwardsShadow = found->second.primalInitialize;
              }
            }
            if (!forwardsShadow) {
              nowrite_shadows.back() = true;
            }
          }
        }

        pre_args.push_back(
            gutils->invertPointerM(call.getArgOperand(i), BuilderZ));

        // Note sometimes whattype mistakenly says something should be constant
        // [because composed of integer pointers alone]
        assert(whatType(argType, Mode) == DIFFE_TYPE::DUP_ARG ||
               whatType(argType, Mode) == DIFFE_TYPE::CONSTANT);
      } else {
        assert(TR.query(call.getArgOperand(i))[{-1}].isFloat());
        OutTypes.push_back(call.getArgOperand(i));
        OutFPTypes.push_back(argType);
        assert(whatType(argType, Mode) == DIFFE_TYPE::OUT_DIFF ||
               whatType(argType, Mode) == DIFFE_TYPE::CONSTANT);
      }
    }

    DIFFE_TYPE subretType = DIFFE_TYPE::CONSTANT;

    Value *tape = nullptr;
    CallInst *augmentcall = nullptr;
    // Value *cachereplace = nullptr;

    // TODO consider reduction of int 0 args
    FnTypeInfo nextTypeInfo(called);

    if (called) {
      std::map<Value *, std::set<int64_t>> intseen;

      TypeTree IntPtr;
      IntPtr.insert({-1, -1}, BaseType::Integer);
      IntPtr.insert({-1}, BaseType::Pointer);

      int argnum = 0;
      for (auto &arg : called->args()) {
        if (argnum <= 1) {
          nextTypeInfo.Arguments.insert(
              std::pair<Argument *, TypeTree>(&arg, IntPtr));
          nextTypeInfo.KnownValues.insert(
              std::pair<Argument *, std::set<int64_t>>(&arg, {0}));
        } else {
          nextTypeInfo.Arguments.insert(std::pair<Argument *, TypeTree>(
              &arg, TR.query(call.getArgOperand(argnum - 2 + 3))));
          nextTypeInfo.KnownValues.insert(
              std::pair<Argument *, std::set<int64_t>>(
                  &arg,
                  TR.knownIntegralValues(call.getArgOperand(argnum - 2 + 3))));
        }

        ++argnum;
      }
      nextTypeInfo.Return = TR.query(&call);
    }

    // std::optional<std::map<std::pair<Instruction*, std::string>, unsigned>>
    // sub_index_map;
    // Optional<int> tapeIdx;
    // Optional<int> returnIdx;
    // Optional<int> differetIdx;

    const AugmentedReturn *subdata = nullptr;
    if (Mode == DerivativeMode::ReverseModeGradient) {
      assert(augmentedReturn);
      if (augmentedReturn) {
        auto fd = augmentedReturn->subaugmentations.find(&call);
        if (fd != augmentedReturn->subaugmentations.end()) {
          subdata = fd->second;
        }
      }
    }

    if (Mode == DerivativeMode::ReverseModePrimal ||
        Mode == DerivativeMode::ReverseModeCombined) {
      if (called) {
        subdata = &gutils->Logic.CreateAugmentedPrimal(
            RequestContext(&call, &BuilderZ), cast<Function>(called),
            subretType, argsInverted, TR.analyzer->interprocedural,
            /*return is used*/ false,
            /*shadowReturnUsed*/ false, nextTypeInfo,
            subsequent_calls_may_write, overwritten_args, nowrite_shadows,
            false, gutils->runtimeActivity, gutils->strongZero,
            gutils->getWidth(), /*AtomicAdd*/ true,
            /*OpenMP*/ true, /*callerProvidesStorage*/ false,
            subsequentWriteTags(call, subsequent_calls_may_write));
        if (Mode == DerivativeMode::ReverseModePrimal) {
          assert(augmentedReturn);
          auto subaugmentations =
              (std::map<const llvm::CallInst *, AugmentedReturn *>
                   *)&augmentedReturn->subaugmentations;
          insert_or_assign2<const llvm::CallInst *, AugmentedReturn *>(
              *subaugmentations, &call, (AugmentedReturn *)subdata);
        }

        assert(subdata);
        auto newcalled = subdata->fn;

        if (subdata->returns.find(AugmentedStruct::Tape) !=
            subdata->returns.end()) {
          ValueToValueMapTy VMap;
          newcalled = CloneFunction(newcalled, VMap);
          auto tapeArg = newcalled->arg_end();
          tapeArg--;
          Type *tapeElemType = subdata->tapeType;
          SmallVector<std::pair<ssize_t, Value *>, 4> geps;
          SmallPtrSet<Instruction *, 4> gepsToErase;
          for (auto a : tapeArg->users()) {
            if (auto gep = dyn_cast<GetElementPtrInst>(a)) {
              auto idx = gep->idx_begin();
              idx++;
              auto cidx = cast<ConstantInt>(idx->get());
              assert(gep->getNumIndices() == 2);
              SmallPtrSet<StoreInst *, 1> storesToErase;
              for (auto st : gep->users()) {
                auto SI = cast<StoreInst>(st);
                Value *op = SI->getValueOperand();
                storesToErase.insert(SI);
                geps.emplace_back(cidx->getLimitedValue(), op);
              }
              for (auto SI : storesToErase)
                SI->eraseFromParent();
              gepsToErase.insert(gep);
            } else if (auto SI = dyn_cast<StoreInst>(a)) {
              Value *op = SI->getValueOperand();
              gepsToErase.insert(SI);
              geps.emplace_back(-1, op);
            } else {
              llvm::errs() << "unknown tape user: " << a << "\n";
              assert(0 && "unknown tape user");
              llvm_unreachable("unknown tape user");
            }
          }
          for (auto gep : gepsToErase)
            gep->eraseFromParent();
          IRBuilder<> ph(&*newcalled->getEntryBlock().begin());
          tape = UndefValue::get(tapeElemType);
          ValueToValueMapTy available;
          auto subarg = newcalled->arg_begin();
          subarg++;
          subarg++;
          for (size_t i = 3; i < pre_args.size(); ++i) {
            available[&*subarg] = pre_args[i];
            subarg++;
          }
          for (auto pair : geps) {
            Value *op = pair.second;
            Value *alloc = op;
            Value *replacement = gutils->unwrapM(op, BuilderZ, available,
                                                 UnwrapMode::LegalFullUnwrap);
            tape =
                pair.first == -1
                    ? replacement
                    : BuilderZ.CreateInsertValue(tape, replacement, pair.first);
            if (auto ci = dyn_cast<CastInst>(alloc)) {
              alloc = ci->getOperand(0);
            }
            if (auto uload = dyn_cast<Instruction>(replacement)) {
              gutils->unwrappedLoads.erase(uload);
              if (auto ci = dyn_cast<CastInst>(replacement)) {
                if (auto ucast = dyn_cast<Instruction>(ci->getOperand(0)))
                  gutils->unwrappedLoads.erase(ucast);
              }
            }
            if (auto ci = dyn_cast<CallInst>(alloc)) {
              if (auto F = ci->getCalledFunction()) {
                // Store cached values
                if (F->getName() == "malloc") {
                  const_cast<AugmentedReturn *>(subdata)
                      ->tapeIndiciesToFree.emplace(pair.first);
                  Value *toload = tapeArg;
                  if (pair.first != -1) {
                    Value *Idxs[] = {
                        ConstantInt::get(
                            Type::getInt64Ty(tapeArg->getContext()), 0),
                        ConstantInt::get(
                            Type::getInt32Ty(tapeArg->getContext()),
                            pair.first)};
                    toload = ph.CreateInBoundsGEP(tapeElemType, toload, Idxs);
                  }
                  op->replaceAllUsesWith(ph.CreateLoad(op->getType(), toload));
                  cast<Instruction>(op)->eraseFromParent();
                  if (op != alloc)
                    ci->eraseFromParent();
                  continue;
                }
              }
            }
            Value *Idxs[] = {
                ConstantInt::get(Type::getInt64Ty(tapeArg->getContext()), 0),
                ConstantInt::get(Type::getInt32Ty(tapeArg->getContext()),
                                 pair.first)};
            op->replaceAllUsesWith(ph.CreateLoad(
                op->getType(),
                pair.first == -1
                    ? tapeArg
                    : ph.CreateInBoundsGEP(tapeElemType, tapeArg, Idxs)));
            cast<Instruction>(op)->eraseFromParent();
          }
          assert(tape);
          auto alloc =
              IRBuilder<>(gutils->inversionAllocs).CreateAlloca(tapeElemType);
          BuilderZ.CreateStore(tape, alloc);
          pre_args.push_back(alloc);
          assert(tape);
          gutils->cacheForReverse(BuilderZ, tape,
                                  getIndex(&call, CacheType::Tape, BuilderZ));
        }

        auto numargs = ConstantInt::get(Type::getInt32Ty(call.getContext()),
                                        pre_args.size() - 3);
        pre_args[0] = gutils->getNewFromOriginal(call.getArgOperand(0));
        pre_args[1] = numargs;
        pre_args[2] = BuilderZ.CreatePointerCast(
            newcalled, kmpc->getFunctionType()->getParamType(2));
        augmentcall =
            BuilderZ.CreateCall(kmpc->getFunctionType(), kmpc, pre_args);
        augmentcall->setCallingConv(call.getCallingConv());
        augmentcall->setDebugLoc(
            gutils->getNewFromOriginal(call.getDebugLoc()));
        BuilderZ.SetInsertPoint(
            gutils->getNewFromOriginal(&call)->getNextNode());
        gutils->erase(gutils->getNewFromOriginal(&call));
      } else {
        assert(0 && "unhandled unknown outline");
      }
    }

    {
      Intrinsic::ID ID = Intrinsic::not_intrinsic;
      if (!subdata && !isMemFreeLibMFunction(getFuncNameFromCall(&call), &ID)) {
        llvm::errs() << *gutils->oldFunc->getParent() << "\n";
        llvm::errs() << *gutils->oldFunc << "\n";
        llvm::errs() << *gutils->newFunc << "\n";
        llvm::errs() << *called << "\n";
        llvm_unreachable("no subdata");
      }
    }

    if (subdata) {
      auto found = subdata->returns.find(AugmentedStruct::DifferentialReturn);
      assert(found == subdata->returns.end());
    }
    if (subdata) {
      auto found = subdata->returns.find(AugmentedStruct::Return);
      assert(found == subdata->returns.end());
    }

    if (Mode == DerivativeMode::ReverseModeGradient ||
        Mode == DerivativeMode::ReverseModeCombined) {
      IRBuilder<> Builder2(&call);
      getReverseBuilder(Builder2);

      if (Mode == DerivativeMode::ReverseModeGradient) {
        BuilderZ.SetInsertPoint(
            gutils->getNewFromOriginal(&call)->getNextNode());
        eraseIfUnused(call, /*erase*/ true, /*check*/ false);
      }

      Function *newcalled = nullptr;
      if (called) {
        if (subdata && subdata->returns.find(AugmentedStruct::Tape) !=
                           subdata->returns.end()) {
          if (Mode == DerivativeMode::ReverseModeGradient) {
            if (tape == nullptr) {
#if LLVM_VERSION_MAJOR >= 18
              auto It = BuilderZ.GetInsertPoint();
              It.setHeadBit(true);
              BuilderZ.SetInsertPoint(It);
#endif
              tape = BuilderZ.CreatePHI(subdata->tapeType, 0, "tapeArg");
            }
            tape = gutils->cacheForReverse(
                BuilderZ, tape, getIndex(&call, CacheType::Tape, BuilderZ));
          }
          tape = lookup(tape, Builder2);
          auto alloc = IRBuilder<>(gutils->inversionAllocs)
                           .CreateAlloca(tape->getType());
          Builder2.CreateStore(tape, alloc);
          args.push_back(alloc);
        }

        if (Mode == DerivativeMode::ReverseModeGradient && subdata) {
          for (size_t i = 0; i < argsInverted.size(); i++) {
            if (subdata->constant_args[i] == argsInverted[i])
              continue;
            assert(subdata->constant_args[i] == DIFFE_TYPE::DUP_ARG);
            assert(argsInverted[i] == DIFFE_TYPE::DUP_NONEED);
            argsInverted[i] = DIFFE_TYPE::DUP_ARG;
          }
        }

        newcalled = gutils->Logic.CreatePrimalAndGradient(
            RequestContext(&call, &Builder2),
            (ReverseCacheKey){
                .todiff = cast<Function>(called),
                .retType = subretType,
                .constant_args = argsInverted,
                .subsequent_calls_may_write = subsequent_calls_may_write,
                .overwritten_args = overwritten_args,
                .returnUsed = false,
                .shadowReturnUsed = false,
                .mode = DerivativeMode::ReverseModeGradient,
                .width = gutils->getWidth(),
                .freeMemory = shouldFree(),
                .AtomicAdd = true,
                .additionalType = tape ? getUnqual(tape->getType()) : nullptr,
                .forceAnonymousTape = false,
                .typeInfo = nextTypeInfo,
                .runtimeActivity = gutils->runtimeActivity,
                .strongZero = gutils->strongZero,
                .subsequent_write_tags =
                    subsequentWriteTags(call, subsequent_calls_may_write)},
            TR.analyzer->interprocedural, subdata,
            /*omp*/ true);

        if (subdata && subdata->returns.find(AugmentedStruct::Tape) !=
                           subdata->returns.end()) {
          auto tapeArg = newcalled->arg_end();
          tapeArg--;
          LoadInst *tape = nullptr;
          for (auto u : tapeArg->users()) {
            assert(!tape);
            if (!isa<LoadInst>(u)) {
              llvm::errs() << " newcalled: " << *newcalled << "\n";
              llvm::errs() << " u: " << *u << "\n";
            }
            tape = cast<LoadInst>(u);
          }
          assert(tape);
          SmallVector<Value *, 4> extracts;
          // Entry value -1 marks a single-element non-struct tape
          // (removeTapeStruct), whereas entries <= -2 encode uncached
          // arguments.
          bool hasSingleElementTape =
              llvm::any_of(subdata->tapeIndices, [](const auto &entry) {
                return entry.second == -1;
              });
          if (hasSingleElementTape) {
            extracts.push_back(tape);
          } else {
            for (auto a : tape->users()) {
              extracts.push_back(a);
            }
          }
          SmallVector<LoadInst *, 4> geps;
          for (auto E : extracts) {
            AllocaInst *AI = nullptr;
            for (auto U : E->users()) {
              if (auto SI = dyn_cast<StoreInst>(U)) {
                assert(SI->getValueOperand() == E);
                AI = cast<AllocaInst>(SI->getPointerOperand());
              }
            }
            if (AI) {
              for (auto U : AI->users()) {
                if (auto LI = dyn_cast<LoadInst>(U)) {
                  geps.push_back(LI);
                }
              }
            }
          }
          for (auto LI : geps) {
            CallInst *freeCall = nullptr;
            for (auto LU : LI->users()) {
              if (auto CI = dyn_cast<CallInst>(LU)) {
                if (auto F = CI->getCalledFunction()) {
                  if (F->getName() == "free") {
                    freeCall = CI;
                    break;
                  }
                }
              } else if (auto BC = dyn_cast<CastInst>(LU)) {
                for (auto CU : BC->users()) {
                  if (auto CI = dyn_cast<CallInst>(CU)) {
                    if (auto F = CI->getCalledFunction()) {
                      if (F->getName() == "free") {
                        freeCall = CI;
                        break;
                      }
                    }
                  }
                }
                if (freeCall)
                  break;
              }
            }
            if (freeCall) {
              freeCall->eraseFromParent();
            }
          }
        }

        Value *OutAlloc = nullptr;
        auto ST = StructType::get(newcalled->getContext(), OutFPTypes);
        if (OutTypes.size()) {
          OutAlloc = IRBuilder<>(gutils->inversionAllocs).CreateAlloca(ST);
          args.push_back(OutAlloc);

          SmallVector<Type *, 3> MetaTypes;
          for (auto P :
               cast<Function>(newcalled)->getFunctionType()->params()) {
            MetaTypes.push_back(P);
          }
          MetaTypes.push_back(getUnqual(ST));
          auto FT = FunctionType::get(Type::getVoidTy(newcalled->getContext()),
                                      MetaTypes, false);
          Function *F =
              Function::Create(FT, GlobalVariable::InternalLinkage,
                               cast<Function>(newcalled)->getName() + "#out",
                               *task->getParent());
          BasicBlock *entry =
              BasicBlock::Create(newcalled->getContext(), "entry", F);
          IRBuilder<> B(entry);
          SmallVector<Value *, 2> SubArgs;
          for (auto &arg : F->args())
            SubArgs.push_back(&arg);
          Value *cacheArg = SubArgs.back();
          SubArgs.pop_back();
          Value *outdiff = B.CreateCall(newcalled, SubArgs);
          for (size_t ee = 0; ee < OutTypes.size(); ee++) {
            Value *dif = B.CreateExtractValue(outdiff, ee);
            Value *Idxs[] = {
                ConstantInt::get(Type::getInt64Ty(ST->getContext()), 0),
                ConstantInt::get(Type::getInt32Ty(ST->getContext()), ee)};
            Value *ptr = B.CreateInBoundsGEP(ST, cacheArg, Idxs);

            if (dif->getType()->isIntOrIntVectorTy()) {

              ptr = B.CreateBitCast(
                  ptr,
                  getPointerType(
                      IntToFloatTy(dif->getType()),
                      cast<PointerType>(ptr->getType())->getAddressSpace()));
              dif = B.CreateBitCast(dif, IntToFloatTy(dif->getType()));
            }

            MaybeAlign align;
            AtomicRMWInst::BinOp op = AtomicRMWInst::FAdd;
            auto syncScope = getAtomicSyncScope(*F->getParent());
            if (auto vt = dyn_cast<VectorType>(dif->getType())) {
              assert(!vt->getElementCount().isScalable());
              size_t numElems = vt->getElementCount().getKnownMinValue();
              for (size_t i = 0; i < numElems; ++i) {
                auto vdif = B.CreateExtractElement(dif, i);
                Value *Idxs[] = {
                    ConstantInt::get(Type::getInt64Ty(vt->getContext()), 0),
                    ConstantInt::get(Type::getInt32Ty(vt->getContext()), i)};
                auto vptr = B.CreateInBoundsGEP(vt, ptr, Idxs);
                B.CreateAtomicRMW(op, vptr, vdif, align,
                                  AtomicOrdering::Monotonic, syncScope);
              }
            } else {
              B.CreateAtomicRMW(op, ptr, dif, align, AtomicOrdering::Monotonic,
                                syncScope);
            }
          }
          B.CreateRetVoid();
          newcalled = F;
        }

        auto numargs = ConstantInt::get(Type::getInt32Ty(call.getContext()),
                                        args.size() - 3);
        args[0] =
            lookup(gutils->getNewFromOriginal(call.getArgOperand(0)), Builder2);
        args[1] = numargs;
        args[2] = Builder2.CreatePointerCast(
            newcalled, kmpc->getFunctionType()->getParamType(2));

        CallInst *diffes =
            Builder2.CreateCall(kmpc->getFunctionType(), kmpc, args);
        diffes->setCallingConv(call.getCallingConv());
        diffes->setDebugLoc(gutils->getNewFromOriginal(call.getDebugLoc()));

        for (size_t i = 0; i < OutTypes.size(); i++) {

          size_t size = 1;
          if (OutTypes[i]->getType()->isSized())
            size = (gutils->newFunc->getParent()
                        ->getDataLayout()
                        .getTypeSizeInBits(OutTypes[i]->getType()) +
                    7) /
                   8;
          Value *Idxs[] = {
              ConstantInt::get(Type::getInt64Ty(call.getContext()), 0),
              ConstantInt::get(Type::getInt32Ty(call.getContext()), i)};
          ((DiffeGradientUtils *)gutils)
              ->addToDiffe(OutTypes[i],
                           Builder2.CreateLoad(
                               OutFPTypes[i],
                               Builder2.CreateInBoundsGEP(ST, OutAlloc, Idxs)),
                           Builder2, TR.addingType(size, OutTypes[i]));
        }

        if (tape && shouldFree()) {
          for (auto idx : subdata->tapeIndiciesToFree) {
            CreateDealloc(Builder2,
                          idx == -1 ? tape
                                    : Builder2.CreateExtractValue(tape, idx));
          }
        }
      } else {
        assert(0 && "openmp indirect unhandled");
      }
    }
  }

  void DifferentiableMemCopyFloats(
      llvm::CallInst &call, llvm::Value *origArg, llvm::Value *dsto,
      llvm::Value *srco, llvm::Value *len_arg, llvm::IRBuilder<> &Builder2,
      llvm::ArrayRef<llvm::OperandBundleDef> ReverseDefs) {
    using namespace llvm;

    size_t size = 1;
    if (auto ci = dyn_cast<ConstantInt>(len_arg)) {
      size = ci->getLimitedValue();
    }
    auto &DL = gutils->newFunc->getParent()->getDataLayout();
    auto vd = TR.query(origArg).Data0().ShiftIndices(DL, 0, size, 0);
    if (!vd.isKnownPastPointer()) {
#if LLVM_VERSION_MAJOR < 17
      if (looseTypeAnalysis) {
        if (isa<CastInst>(origArg) &&
            cast<CastInst>(origArg)->getSrcTy()->isPointerTy() &&
            cast<CastInst>(origArg)
                ->getSrcTy()
                ->getPointerElementType()
                ->isFPOrFPVectorTy()) {
          vd = TypeTree(ConcreteType(cast<CastInst>(origArg)
                                         ->getSrcTy()
                                         ->getPointerElementType()
                                         ->getScalarType()))
                   .Only(0, &call);
          goto knownF;
        }
        // Handle LoadInst (common for the Fortran ABI where arguments are
        // passed by reference: the buffer argument is a load of the array's
        // address from an alloca'd variable)
        if (auto LI = dyn_cast<LoadInst>(origArg)) {
          auto *PT = dyn_cast<PointerType>(LI->getType());
          if (PT && PT->getPointerElementType()->isFPOrFPVectorTy()) {
            vd = TypeTree(
                     ConcreteType(PT->getPointerElementType()->getScalarType()))
                     .Only(0, &call);
            goto knownF;
          }
        }
        // Handle pointer arguments directly (Fortran MPI routines pass all
        // arguments by reference, so the buffer argument may be a pointer to
        // real data)
        if (origArg->getType()->isPointerTy() &&
            origArg->getType()->getPointerElementType()->isFPOrFPVectorTy()) {
          vd = TypeTree(ConcreteType(origArg->getType()
                                         ->getPointerElementType()
                                         ->getScalarType()))
                   .Only(0, &call);
          goto knownF;
        }
      }
#endif
      // With opaque pointers (LLVM >= 17) the pointee type of a pointer is
      // not available from its type. Fall back to the element type when the
      // buffer argument is an alloca or a GEP thereof, which is ground truth
      // even with opaque pointers. This covers the Fortran ABI,
      // where every argument is passed by reference and the buffer may be
      // the address of a local variable that is only ever accessed by MPI
      // routines (so TypeAnalysis never observes its contents).
      if (auto AI = dyn_cast<AllocaInst>(origArg)) {
        if (AI->getAllocatedType()->isFPOrFPVectorTy()) {
          vd = TypeTree(ConcreteType(AI->getAllocatedType()->getScalarType()))
                   .Only(0, &call);
          goto knownF;
        }
      }
      if (auto GEP = dyn_cast<GetElementPtrInst>(origArg)) {
        if (GEP->getSourceElementType()->isFPOrFPVectorTy()) {
          vd = TypeTree(
                   ConcreteType(GEP->getSourceElementType()->getScalarType()))
                   .Only(0, &call);
          goto knownF;
        }
      }
      TR.dump();
      EmitFailure("CannotDeduceType", call.getDebugLoc(), &call,
                  "failed to deduce type of copy ", call);
    }
  knownF:
    unsigned start = 0;
    while (1) {
      unsigned nextStart = size;

      auto dt = vd[{-1}];
      for (size_t i = start; i < size; ++i) {
        bool Legal = true;
        dt.checkedOrIn(vd[{(int)i}], /*PointerIntSame*/ true, Legal);
        if (!Legal) {
          nextStart = i;
          break;
        }
      }
      if (!dt.isKnown()) {
        TR.dump();
        llvm::errs() << " vd:" << vd.str() << " start:" << start
                     << " size: " << size << " dt:" << dt.str() << "\n";
      }
      assert(dt.isKnown());

      Value *length = len_arg;
      if (nextStart != size) {
        length = ConstantInt::get(len_arg->getType(), nextStart);
      }
      if (start != 0)
        length = Builder2.CreateSub(
            length, ConstantInt::get(len_arg->getType(), start));

      if (auto secretty = dt.isFloat()) {
        auto offset = start;
        if (dsto->getType()->isIntegerTy())
          dsto =
              Builder2.CreateIntToPtr(dsto, getInt8PtrTy(dsto->getContext()));
        unsigned dstaddr =
            cast<PointerType>(dsto->getType())->getAddressSpace();
        auto secretpt = getPointerType(secretty, dstaddr);
        if (offset != 0) {
          dsto = Builder2.CreateConstInBoundsGEP1_64(
              Type::getInt8Ty(dsto->getContext()), dsto, offset);
        }
        if (srco->getType()->isIntegerTy())
          srco =
              Builder2.CreateIntToPtr(srco, getInt8PtrTy(dsto->getContext()));
        unsigned srcaddr =
            cast<PointerType>(srco->getType())->getAddressSpace();
        secretpt = getPointerType(secretty, srcaddr);

        if (offset != 0) {
          srco = Builder2.CreateConstInBoundsGEP1_64(
              Type::getInt8Ty(srco->getContext()), srco, offset);
        }
        Value *args[3] = {
            Builder2.CreatePointerCast(dsto, secretpt),
            Builder2.CreatePointerCast(srco, secretpt),
            Builder2.CreateUDiv(
                length,

                ConstantInt::get(length->getType(),
                                 Builder2.GetInsertBlock()
                                         ->getParent()
                                         ->getParent()
                                         ->getDataLayout()
                                         .getTypeAllocSizeInBits(secretty) /
                                     8))};

        auto dmemcpy = getOrInsertDifferentialFloatMemcpy(
            *Builder2.GetInsertBlock()->getParent()->getParent(), secretty,
            /*dstalign*/ 1, /*srcalign*/ 1, dstaddr, srcaddr,
            cast<IntegerType>(length->getType())->getBitWidth(),
            /*runtimeActivity*/ false, gutils->isAtomic(srco));

        Builder2.CreateCall(dmemcpy, args, ReverseDefs);
      }

      if (nextStart == size)
        break;
      start = nextStart;
    }
  }

  // The TBAA access tags that belong with writes, the write kinds after call
  // (CallOverwriteInfo::subsequentWriteTags), so that the augmented forward
  // pass and the reverse pass of its callee see the same writes. Null when
  // writes are not that record's kinds, as in forward mode.
  const llvm::MDNode *subsequentWriteTags(llvm::CallInst &call,
                                          uint8_t writes) const {
    auto found = overwritten_args_map.find(&call);
    if (found == overwritten_args_map.end() ||
        found->second.subsequentWrites != writes)
      return nullptr;
    return found->second.subsequentWriteTags;
  }

  const DisjointViews &disjointViews(llvm::CallInst &call) const {
    static const DisjointViews empty;
    auto found = overwritten_args_map.find(&call);
    return found == overwritten_args_map.end() ? empty
                                               : found->second.disjointViews;
  }

  const std::vector<bool> &constantOriginArgs(llvm::CallInst &call) const {
    static const std::vector<bool> empty;
    auto found = overwritten_args_map.find(&call);
    return found == overwritten_args_map.end()
               ? empty
               : found->second.constantOriginArgs;
  }

  const std::vector<uint64_t> &
  constantOriginFields(llvm::CallInst &call) const {
    static const std::vector<uint64_t> empty;
    auto found = overwritten_args_map.find(&call);
    return found == overwritten_args_map.end()
               ? empty
               : found->second.constantOriginFields;
  }

  /// Whether a number in the result of `call` is used and may be active. Each
  /// number is followed on its own to where it is stored, passed or returned.
  /// If this function returns it, the callers of this function decide.
  ///
  /// An integer may hold a number, too: C returns a small struct of a float and
  /// an int as one integer. Its bits are followed. They hold a number if they
  /// become one, or if type analysis says so where they are stored, passed or
  /// returned.
  bool usesActiveNumberOf(llvm::CallInst &call) {
    using namespace llvm;
    if (gutils->isConstantValue(&call))
      return false;
    typedef std::vector<unsigned> Path;
    typedef std::pair<Instruction *, Path> Part;
    auto &DL = call.getModule()->getDataLayout();
    SmallVector<Path, 2> numbers;
    Path start;
    floatingPointParts(call.getType(), start, numbers);
    integerParts(call.getType(), start, numbers);
    SmallVector<std::pair<Part, APInt>, 4> todo;
    for (auto &number : numbers) {
      Type *T = ExtractValueInst::getIndexedType(call.getType(), number);
      todo.emplace_back(
          Part(&call, number),
          APInt::getAllOnes(DL.getTypeSizeInBits(T).getKnownMinValue()));
    }
    std::map<Part, APInt> seen;
    while (!todo.empty()) {
      auto item = todo.pop_back_val();
      auto cur = item.first.first;
      const Path &path = item.first.second;
      APInt bits = item.second;
      bool isInteger = ExtractValueInst::getIndexedType(cur->getType(), path)
                           ->isIntOrIntVectorTy();
      // Whether an integer is active says nothing about a number in its bits.
      if (isInteger)
        bits &= ~bitsOfKnownType(TR.query(cur), cur->getType(), path,
                                 /*numbers*/ false, DL);
      else if (gutils->isConstantValue(cur))
        continue;
      auto &known =
          seen.emplace(item.first, APInt(bits.getBitWidth(), 0)).first->second;
      bits &= ~known;
      if (bits.isZero())
        continue;
      known |= bits;
      bool holdsNumber =
          !isInteger ||
          bits.intersects(bitsOfKnownType(TR.query(cur), cur->getType(), path,
                                          /*numbers*/ true, DL));
      for (auto &U : cur->uses()) {
        auto I = cast<Instruction>(U.getUser());
        if (auto EVI = dyn_cast<ExtractValueInst>(I)) {
          if (isWithin(path, EVI->getIndices()))
            todo.emplace_back(
                Part(I, Path(path.begin() + EVI->getNumIndices(), path.end())),
                bits);
        } else if (auto IVI = dyn_cast<InsertValueInst>(I)) {
          if (U.getOperandNo() ==
              InsertValueInst::getInsertedValueOperandIndex()) {
            Path inserted(IVI->idx_begin(), IVI->idx_end());
            inserted.insert(inserted.end(), path.begin(), path.end());
            todo.emplace_back(Part(I, inserted), bits);
          } else if (!isWithin(path, IVI->getIndices())) {
            todo.emplace_back(Part(I, path), bits);
          }
        } else if (isa<FreezeInst>(I) || isa<PHINode>(I) ||
                   isa<SelectInst>(I) || isa<UnaryOperator>(I) ||
                   isa<BinaryOperator>(I) || isa<FPExtInst>(I) ||
                   isa<FPTruncInst>(I) || isa<ExtractElementInst>(I) ||
                   isa<InsertElementInst>(I) || isa<ShuffleVectorInst>(I) ||
                   (isInteger && isa<CastInst>(I)) ||
                   (isa<IntrinsicInst>(I) && !I->mayReadOrWriteMemory() &&
                    (isInteger || I->getType()->isFPOrFPVectorTy()))) {
          APInt moved = bitsMovedBy(*I, U.getOperandNo(), bits, DL);
          if (!moved.isZero())
            todo.emplace_back(Part(I, path), moved);
        } else if (!holdsNumber || (isInteger && takesNoAdjoint(I, cur))) {
          // If such an integer is passed to a call that gives it a shadow,
          // there is no adjoint to hand on to `call`.
          continue;
        } else if (isa<ReturnInst>(I)) {
          if (retType == DIFFE_TYPE::OUT_DIFF)
            return true;
        } else if (!gutils->isConstantInstruction(I) ||
                   !gutils->isConstantValue(I)) {
          return true;
        }
      }
    }
    return false;
  }

  /// Whether `arg`, which a call takes with a shadow, also holds a number that
  /// may be active. A shadow does not hand the adjoint of the number back.
  bool passesActiveNumber(llvm::Value *arg) {
    using namespace llvm;
    typedef std::vector<unsigned> Path;
    if (isa<Constant>(arg))
      return false;
    Path start;
    SmallVector<Path, 2> numbers;
    floatingPointParts(arg->getType(), start, numbers);
    for (auto path : numbers) {
      // Where the number comes from.
      Value *cur = arg;
      while (true) {
        if (auto IVI = dyn_cast<InsertValueInst>(cur)) {
          if (isWithin(path, IVI->getIndices())) {
            path.erase(path.begin(), path.begin() + IVI->getNumIndices());
            cur = IVI->getInsertedValueOperand();
          } else {
            cur = IVI->getAggregateOperand();
          }
        } else if (auto EVI = dyn_cast<ExtractValueInst>(cur)) {
          path.insert(path.begin(), EVI->idx_begin(), EVI->idx_end());
          cur = EVI->getAggregateOperand();
        } else if (auto FI = dyn_cast<FreezeInst>(cur)) {
          cur = FI->getOperand(0);
        } else {
          break;
        }
      }
      if (!isa<Constant>(cur) && !gutils->isConstantValue(cur))
        return true;
    }

    // An integer that holds the bits of a number, such as a C struct of a float
    // and an int.
    auto &DL = gutils->oldFunc->getParent()->getDataLayout();
    SmallVector<Path, 2> integers;
    integerParts(arg->getType(), start, integers);
    bool holdsNumber = false;
    for (auto &path : integers)
      holdsNumber |= !bitsOfKnownType(TR.query(arg), arg->getType(), path,
                                      /*numbers*/ true, DL)
                          .isZero();
    if (!holdsNumber)
      return false;
    SmallVector<Value *, 4> todo = {arg};
    SmallPtrSet<Value *, 8> seen;
    while (!todo.empty()) {
      auto cur = todo.pop_back_val();
      if (isa<Constant>(cur) || !seen.insert(cur).second)
        continue;
      auto I = dyn_cast<Instruction>(cur);
      if (cur->getType()->isFPOrFPVectorTy()) {
        if (!gutils->isConstantValue(cur))
          return true;
      } else if (I &&
                 (isa<CastInst>(I) || isa<BinaryOperator>(I) ||
                  isa<FreezeInst>(I) || isa<PHINode>(I) || isa<SelectInst>(I) ||
                  isa<InsertValueInst>(I) || isa<ExtractValueInst>(I))) {
        for (auto &op : I->operands())
          if (!op->getType()->isPointerTy())
            todo.push_back(op);
      } else if (auto LI = dyn_cast<LoadInst>(cur)) {
        if (!gutils->isConstantValue(LI->getPointerOperand()))
          return true;
      } else if (!gutils->isConstantValue(cur)) {
        return true;
      }
    }
    return false;
  }

  /// Which operand of `BO` is an integer that holds a number, if `BO` is an
  /// and, or, or xor with a constant that only changes the integers beside the
  /// number, as where a flag in a C struct of an int and a float is set, and -1
  /// otherwise. The result holds the same number.
  int keepsNumberIn(llvm::BinaryOperator &BO) {
    using namespace llvm;
    auto opcode = BO.getOpcode();
    if (!BO.getType()->isIntegerTy() ||
        (opcode != Instruction::And && opcode != Instruction::Or &&
         opcode != Instruction::Xor))
      return -1;
    auto &DL = gutils->oldFunc->getParent()->getDataLayout();
    unsigned bits = DL.getTypeSizeInBits(BO.getType());
    if (bits % 8 != 0)
      return -1;
    const TypeTree result = TR.query(&BO);
    for (int i = 0; i < 2; ++i) {
      auto CI = dyn_cast<ConstantInt>(BO.getOperand(1 - i));
      if (!CI)
        continue;
      Value *x = BO.getOperand(i);
      const TypeTree TT = TR.query(x);
      APInt changed =
          opcode == Instruction::And ? ~CI->getValue() : CI->getValue();
      if (!changed.isSubsetOf(bitsOfKnownType(TT, x->getType(), {},
                                              /*numbers*/ false, DL)))
        continue;
      // Where the type of the result is not known, what uses it may drop the
      // adjoint without a message.
      Type *number = nullptr;
      bool known = true;
      for (unsigned b = 0; b < bits / 8 && known;) {
        ConcreteType CT = TT[{(int)b}], RT = result[{(int)b}];
        known = CT.isKnown() && RT.isKnown();
        unsigned size = CT == BaseType::Pointer ? DL.getPointerSize() : 1;
        if (Type *FT = CT.isFloat()) {
          known &= RT == CT && (!number || number == FT);
          number = FT;
          size = (DL.getTypeSizeInBits(FT) + 7) / 8;
        }
        b += size;
      }
      if (known && number && bits % DL.getTypeSizeInBits(number) == 0)
        return i;
    }
    return -1;
  }

  /// Whether `I` is a call that takes `arg` as an argument without an adjoint.
  bool takesNoAdjoint(llvm::Instruction *I, llvm::Value *arg) {
    auto call = llvm::dyn_cast<llvm::CallInst>(I);
    // The rule of an intrinsic, such as a masked store, has its adjoint.
    if (!call || llvm::isa<llvm::IntrinsicInst>(I))
      return false;
    auto called = getFunctionFromCall(call);
    return gutils->getDiffeType(arg, !called || called->empty()) !=
           DIFFE_TYPE::OUT_DIFF;
  }

  /// Whether the part of an aggregate at `path` lies within the one at `outer`.
  static bool isWithin(llvm::ArrayRef<unsigned> path,
                       llvm::ArrayRef<unsigned> outer) {
    return outer.size() <= path.size() &&
           path.take_front(outer.size()) == outer;
  }

  void recursivelyHandleSubfunction(llvm::CallInst &call,
                                    llvm::Function *called,
                                    uint8_t subsequent_calls_may_write,
                                    const std::vector<bool> &overwritten_args,
                                    bool shadowReturnUsed,
                                    DIFFE_TYPE subretType, bool subretused) {
    using namespace llvm;

    IRBuilder<> BuilderZ(gutils->getNewFromOriginal(&call));
    BuilderZ.setFastMathFlags(getFast());

    CallInst *newCall = cast<CallInst>(gutils->getNewFromOriginal(&call));
    Module &M = *call.getParent()->getParent()->getParent();

    if (called && !call.getCalledFunction()) {
      FunctionType *calledFT = called->getFunctionType();
      std::string mismatch;
      raw_string_ostream mss(mismatch);
      if (call.arg_size() != calledFT->getNumParams()) {
        mss << "call passes " << call.arg_size()
            << " argument(s), but callee expects " << calledFT->getNumParams();
      } else {
        for (unsigned i = 0; i < calledFT->getNumParams(); ++i) {
          Type *argTy = call.getArgOperand(i)->getType();
          Type *paramTy = calledFT->getParamType(i);
          if (argTy == paramTy)
            continue;
          if (!CastInst::isBitCastable(argTy, paramTy) ||
              !argTy->isPointerTy() || !paramTy->isPointerTy() ||
              gutils->getWidth() != 1) {
            mss << "argument " << i << " has type " << *argTy
                << ", but callee expects " << *paramTy;
            break;
          }
        }
        if (mss.str().empty() && !call.getType()->isVoidTy() &&
            call.getType() != calledFT->getReturnType()) {
          mss << "call expects return type " << *call.getType()
              << ", but callee returns " << *calledFT->getReturnType();
        }
      }

      if (!mss.str().empty()) {
        std::string str;
        raw_string_ostream ss(str);
        ss << "Cannot differentiate call to '" << called->getName()
           << "' with mismatched signature: " << mss.str() << "\n"
           << "  call: " << call << "\n"
           << "  call type: " << *call.getFunctionType() << "\n"
           << "  callee type: " << *calledFT;

        bool isForward = Mode == DerivativeMode::ForwardMode ||
                         Mode == DerivativeMode::ForwardModeError ||
                         Mode == DerivativeMode::ForwardModeSplit;
        IRBuilder<> Builder2(&call);
        IRBuilder<> *ErrBuilder = &BuilderZ;
        if (isForward) {
          getForwardBuilder(Builder2);
          ErrBuilder = &Builder2;
        } else if (Mode == DerivativeMode::ReverseModeGradient) {
          getReverseBuilder(Builder2);
          ErrBuilder = &Builder2;
        }
        Value *rval =
            EmitNoDerivativeError(ss.str(), call, gutils, *ErrBuilder);
        if (auto ifound = gutils->invertedPointers.find(&call);
            ifound != gutils->invertedPointers.end()) {
          if (isa<PHINode>(&*ifound->second))
            resolveShadowPlaceholder(call, rval);
        } else if (!gutils->isConstantValue(&call)) {
          if (isForward) {
            if (!rval)
              rval =
                  Constant::getNullValue(gutils->getShadowType(call.getType()));
            setDiffe(&call, rval, *ErrBuilder);
          } else if (Mode != DerivativeMode::ReverseModePrimal &&
                     subretType == DIFFE_TYPE::OUT_DIFF) {
            if (Mode == DerivativeMode::ReverseModeCombined)
              getReverseBuilder(Builder2);
            setDiffe(
                &call,
                Constant::getNullValue(gutils->getShadowType(call.getType())),
                Builder2);
          }
        }
        if (Mode != DerivativeMode::ReverseModePrimal)
          eraseIfUnused(call);
        return;
      }
    }

    bool foreignFunction = called == nullptr;

    // An indirect derivative call uses a shadow function and its fixed ABI.
    // A constant native pointer has no such shadow. Diagnose it before argument
    // classification tries to duplicate inactive allocations (or interpret the
    // native address as a derivative-function structure). The shadow of a table
    // that another file defines has none either.
    bool certain = false;
    GlobalVariable *unknown =
        foreignFunction
            ? getUnknownFunctionTable(call.getCalledOperand(), certain)
            : nullptr;
    if (unknown && !certain && Mode != DerivativeMode::ReverseModeGradient)
      EmitWarningAlways(
          "UnknownFunctionTable", call,
          "The derivative of this call crashes if it calls a function "
          "from \"",
          unknown->getName(),
          "\", because another file defines that constant: ", call);
    if (foreignFunction &&
        (certain || gutils->isConstantValue(call.getCalledOperand()))) {
      // The augmented primal must follow the original control flow. An error
      // about a missing reverse derivative belongs in the reverse pass: raising
      // it here can activate a primal exception handler and silently return the
      // derivative of that handler instead of diagnosing the original call.
      if (Mode != DerivativeMode::ReverseModePrimal) {
        IRBuilder<> Builder2(&call);
        if (Mode == DerivativeMode::ReverseModeGradient ||
            Mode == DerivativeMode::ReverseModeCombined)
          getReverseBuilder(Builder2);
        else
          getForwardBuilder(Builder2);
        std::string str;
        raw_string_ostream ss(str);
        if (certain)
          ss << "No derivative available for a call through \""
             << unknown->getName()
             << "\", because another file defines that constant. Define it "
                "where "
                "this function is differentiated: "
             << call;
        else
          ss << "No derivative available for indirect call through an inactive "
                "function pointer: "
             << call;
        EmitNoDerivativeError(ss.str(), call, gutils, Builder2);
      }
      auto found = gutils->invertedPointers.find(&call);
      if (found != gutils->invertedPointers.end()) {
        auto placeholder = cast<PHINode>(&*found->second);
        gutils->invertedPointers.erase(found);
        gutils->replaceAWithB(placeholder,
                              UndefValue::get(placeholder->getType()));
        gutils->erase(placeholder);
      }
      if (Mode == DerivativeMode::ReverseModeGradient ||
          Mode == DerivativeMode::ForwardModeSplit)
        eraseIfUnused(call, /*erase*/ true, /*check*/ false);
      return;
    }

    FnTypeInfo nextTypeInfo(called);

    if (called) {
      nextTypeInfo = TR.getCallInfo(call, *called);
    }

    const AugmentedReturn *subdata = nullptr;
    if (Mode == DerivativeMode::ReverseModeGradient ||
        Mode == DerivativeMode::ForwardModeSplit) {
      assert(augmentedReturn);
      if (augmentedReturn) {
        auto fd = augmentedReturn->subaugmentations.find(&call);
        if (fd != augmentedReturn->subaugmentations.end()) {
          subdata = fd->second;
        }
      }
    }

    if (Mode == DerivativeMode::ForwardMode ||
        Mode == DerivativeMode::ForwardModeError ||
        Mode == DerivativeMode::ForwardModeSplit) {
      IRBuilder<> Builder2(&call);
      getForwardBuilder(Builder2);

      SmallVector<Value *, 8> args;
      std::vector<DIFFE_TYPE> argsInverted;
      std::map<int, Type *> gradByVal;
      std::map<int, std::vector<Attribute>> structAttrs;

      for (unsigned i = 0; i < call.arg_size(); ++i) {

        if (call.paramHasAttr(i, Attribute::StructRet)) {
          structAttrs[args.size()].push_back(Attribute::get(
              call.getContext(), "enzyme_sret",
              convertSRetTypeToString(call.getParamAttr(i, Attribute::StructRet)
                                          .getValueAsType())));
        }
        for (auto attr : {"enzymejl_returnRoots", "enzymejl_parmtype",
                          "enzymejl_parmtype_ref", "enzyme_type",
                          "enzymejl_sret_union_bytes", "enzymejl_rooted_typ"})
          if (call.getAttributes().hasParamAttr(i, attr)) {
            structAttrs[args.size()].push_back(call.getParamAttr(i, attr));
          }
        for (auto ty : PrimalParamAttrsToPreserve)
          if (call.getAttributes().hasParamAttr(i, ty)) {
            if ((ty == Attribute::WriteOnly || ty == Attribute::ReadNone) &&
                gutils->Logic.PPC.RuleArgs.usesPrimal(call, i))
              continue;
            auto attr = call.getAttributes().getParamAttr(i, ty);
            structAttrs[args.size()].push_back(attr);
          }

        auto argi = gutils->getNewFromOriginal(call.getArgOperand(i));

        if (call.isByValArgument(i)) {
          gradByVal[args.size()] = call.getParamByValType(i);
        }

        bool writeOnlyNoCapture = true;
        bool readOnly = true;
        if (!isNoCapture(&call, i)) {
          writeOnlyNoCapture = false;
        }
        if (!isWriteOnly(&call, i)) {
          writeOnlyNoCapture = false;
        }
        if (writeOnlyNoCapture && mayWriteToUntracedAddress(&call, i)) {
          writeOnlyNoCapture = false;
        }
        if (!isReadOnly(&call, i)) {
          readOnly = false;
        }

        if (shouldDisableNoWrite(&call) ||
            (writeOnlyNoCapture &&
             gutils->Logic.PPC.RuleArgs.usesPrimal(call, i)))
          writeOnlyNoCapture = false;

        auto argTy =
            gutils->getDiffeType(call.getArgOperand(i), foreignFunction);

        bool replace =
            (argTy == DIFFE_TYPE::DUP_NONEED &&
             (writeOnlyNoCapture ||
              !isa<Argument>(getBaseObject(call.getArgOperand(i))))) ||
            (writeOnlyNoCapture && Mode == DerivativeMode::ForwardModeSplit) ||
            (writeOnlyNoCapture && readOnly);

        if (replace) {
          argi = getUndefinedValueForType(M, argi->getType());
        }
        argsInverted.push_back(argTy);
        args.push_back(argi);

        if (argTy == DIFFE_TYPE::CONSTANT) {
          continue;
        }

        if (gutils->getWidth() == 1)
          for (auto ty : ShadowParamAttrsToPreserve)
            if (call.getAttributes().hasParamAttr(i, ty)) {
              auto attr = call.getAttributes().getParamAttr(i, ty);
              structAttrs[args.size()].push_back(attr);
            }

        for (auto attr : {"enzymejl_returnRoots", "enzymejl_parmtype",
                          "enzymejl_parmtype_ref", "enzyme_type",
                          "enzymejl_sret_union_bytes", "enzymejl_rooted_typ"})
          if (call.getAttributes().hasParamAttr(i, attr)) {
            if (gutils->getWidth() == 1) {
              structAttrs[args.size()].push_back(call.getParamAttr(i, attr));
            } else if (attr == std::string("enzymejl_returnRoots")) {
              structAttrs[args.size()].push_back(
                  Attribute::get(call.getContext(), "enzymejl_returnRoots_v",
                                 call.getAttributes()
                                     .getParamAttr(i, "enzymejl_returnRoots")
                                     .getValueAsString()));
            } else if (attr == std::string("enzymejl_sret_union_bytes")) {
              structAttrs[args.size()].push_back(Attribute::get(
                  call.getContext(), "enzymejl_sret_union_bytes_v",
                  call.getAttributes()
                      .getParamAttr(i, "enzymejl_sret_union_bytes")
                      .getValueAsString()));
            } else if (attr == std::string("enzymejl_rooted_typ")) {
              structAttrs[args.size()].push_back(
                  Attribute::get(call.getContext(), "enzymejl_rooted_typ_v",
                                 call.getAttributes()
                                     .getParamAttr(i, "enzymejl_rooted_typ")
                                     .getValueAsString()));
            }
          }
        if (call.paramHasAttr(i, Attribute::StructRet)) {
          if (gutils->getWidth() == 1) {
            structAttrs[args.size()].push_back(
                Attribute::get(call.getContext(), "enzyme_sret",
                               convertSRetTypeToString(
                                   call.getParamAttr(i, Attribute::StructRet)
                                       .getValueAsType())));
          } else {
            structAttrs[args.size()].push_back(
                Attribute::get(call.getContext(), "enzyme_sret_v",
                               convertSRetTypeToString(
                                   call.getParamAttr(i, Attribute::StructRet)
                                       .getValueAsType())));
          }
        }

        assert(argTy == DIFFE_TYPE::DUP_ARG || argTy == DIFFE_TYPE::DUP_NONEED);

        args.push_back(gutils->getShadowOfByVal(
            call, i, argi,
            gutils->invertPointerM(call.getArgOperand(i), Builder2), Builder2));
      }
#if LLVM_VERSION_MAJOR >= 16
      std::optional<int> tapeIdx;
#else
      Optional<int> tapeIdx;
#endif
      if (subdata) {
        auto found = subdata->returns.find(AugmentedStruct::Tape);
        if (found != subdata->returns.end()) {
          tapeIdx = found->second;
        }
      }
      Value *tape = nullptr;
      if (tapeIdx) {

        auto idx = *tapeIdx;
        FunctionType *FT = subdata->fn->getFunctionType();
#if LLVM_VERSION_MAJOR >= 18
        auto It = BuilderZ.GetInsertPoint();
        It.setHeadBit(true);
        BuilderZ.SetInsertPoint(It);
#endif
        tape = BuilderZ.CreatePHI(
            (tapeIdx == -1)
                ? FT->getReturnType()
                : cast<StructType>(FT->getReturnType())->getElementType(idx),
            1, "tapeArg");

        assert(!tape->getType()->isEmptyTy());
        gutils->TapesToPreventRecomputation.insert(cast<Instruction>(tape));
        tape = gutils->cacheForReverse(
            BuilderZ, tape, getIndex(&call, CacheType::Tape, BuilderZ));
        args.push_back(tape);
      }

      Value *newcalled = nullptr;
      FunctionType *FT = nullptr;
      bool returnsPrimal = subretused;
      bool returnsShadow = subretType != DIFFE_TYPE::CONSTANT;

      if (called) {
        newcalled = gutils->Logic.CreateForwardDiff(
            RequestContext(&call, &BuilderZ), cast<Function>(called),
            subretType, argsInverted, TR.analyzer->interprocedural,
            /*returnValue*/ subretused, Mode,
            ((DiffeGradientUtils *)gutils)->FreeMemory, gutils->runtimeActivity,
            gutils->strongZero, gutils->getWidth(),
            tape ? tape->getType() : nullptr, nextTypeInfo,
            subsequent_calls_may_write, overwritten_args,
            /*augmented*/ subdata, /*omp*/ false,
            subsequentWriteTags(call, subsequent_calls_may_write));
        FT = cast<Function>(newcalled)->getFunctionType();
      } else {
        auto callval = call.getCalledOperand();
        // The shadow of the pointer holds what the augmented pass needs: the
        // augmented and the reverse function, but no forward one.
        if (Mode == DerivativeMode::ForwardModeSplit) {
          std::string str;
          raw_string_ostream ss(str);
          ss << "Forward split mode cannot differentiate a call through a "
                "function pointer: "
             << call;
          EmitNoDerivativeError(ss.str(), call, gutils, Builder2);
        }
        newcalled = gutils->invertPointerM(callval, BuilderZ);

        if (gutils->getWidth() > 1) {
          newcalled = BuilderZ.CreateExtractValue(newcalled, {0});
        }

        ErrorIfRuntimeInactive(
            BuilderZ, gutils->getNewFromOriginal(callval), newcalled,
            "Attempting to call an indirect active function "
            "whose runtime value is inactive",
            gutils->getNewFromOriginal(call.getDebugLoc()), &call);

        // What the pointer returns, whether or not this call uses it.
        auto ft = call.getFunctionType();
        returnsPrimal =
            !call.getType()->isVoidTy() && !call.getType()->isEmptyTy();
        returnsShadow = GradientUtils::getForwardPointerReturnType(
                            call.getType()) != DIFFE_TYPE::CONSTANT;

        FT = getFunctionTypeForClone(ft, Mode, gutils->getWidth(),
                                     tape ? tape->getType() : nullptr,
                                     argsInverted, false, /*returnTape*/ false,
                                     returnsPrimal, returnsShadow);
        PointerType *fptype = getUnqual(FT);
        newcalled = BuilderZ.CreatePointerCast(newcalled, getUnqual(fptype));
        newcalled = BuilderZ.CreateLoad(fptype, newcalled);
      }

      assert(newcalled);
      assert(FT);

      SmallVector<ValueType, 2> BundleTypes;
      for (auto A : argsInverted)
        if (A == DIFFE_TYPE::CONSTANT)
          BundleTypes.push_back(ValueType::Primal);
        else
          BundleTypes.push_back(ValueType::Both);

      auto Defs = gutils->getInvertedBundles(&call, BundleTypes, Builder2,
                                             /*lookup*/ false);

      if (!call.getCalledFunction()) {
        for (unsigned i = 0; i < args.size() && i < FT->getNumParams(); ++i)
          if (args[i]->getType() != FT->getParamType(i) &&
              CastInst::isBitCastable(args[i]->getType(), FT->getParamType(i)))
            args[i] = Builder2.CreateBitCast(args[i], FT->getParamType(i));
      }

      CallInst *diffes = Builder2.CreateCall(FT, newcalled, args, Defs);
      diffes->setCallingConv(call.getCallingConv());
      diffes->setDebugLoc(gutils->getNewFromOriginal(call.getDebugLoc()));

      for (auto pair : gradByVal) {
        diffes->addParamAttr(
            pair.first,
            Attribute::getWithByValType(diffes->getContext(), pair.second));
      }

      for (auto &pair : structAttrs) {
        for (auto val : pair.second)
          diffes->addParamAttr(pair.first, val);
      }

      auto newcall = gutils->getNewFromOriginal(&call);
      auto ifound = gutils->invertedPointers.find(&call);
      Value *primal = nullptr;
      Value *diffe = nullptr;

      if (returnsPrimal && returnsShadow) {
        primal = Builder2.CreateExtractValue(diffes, 0);
        if (subretType != DIFFE_TYPE::CONSTANT)
          diffe = Builder2.CreateExtractValue(diffes, 1);
      } else if (returnsShadow) {
        diffe = diffes;
      } else if (!FT->getReturnType()->isVoidTy()) {
        primal = diffes;
      }

      if (ifound != gutils->invertedPointers.end()) {
        auto placeholder = cast<PHINode>(&*ifound->second);
        if (primal) {
          gutils->replaceAWithB(newcall, primal);
          gutils->erase(newcall);
        } else {
          eraseIfUnused(call, /*erase*/ true, /*check*/ false);
        }
        if (diffe) {
          gutils->replaceAWithB(placeholder, diffe);
        } else {
          gutils->invertedPointers.erase(ifound);
        }
        gutils->erase(placeholder);
      } else {
        if (primal && diffe) {
          gutils->replaceAWithB(newcall, primal);
          if (!gutils->isConstantValue(&call)) {
            setDiffe(&call, diffe, Builder2);
          }
          gutils->erase(newcall);
        } else if (diffe) {
          setDiffe(&call, diffe, Builder2);
          eraseIfUnused(call, /*erase*/ true, /*check*/ false);
        } else if (primal) {
          gutils->replaceAWithB(newcall, primal);
          gutils->erase(newcall);
        } else {
          eraseIfUnused(call, /*erase*/ true, /*check*/ false);
        }
      }

      return;
    }

    bool modifyPrimal = shouldAugmentCall(&call, gutils);

    SmallVector<Value *, 8> args;
    SmallVector<Value *, 8> pre_args;
    std::vector<DIFFE_TYPE> argsInverted;
    SmallVector<Instruction *, 4> postCreate;
    SmallVector<Instruction *, 4> userReplace;
    std::map<int, Type *> preByVal;
    std::map<int, Type *> gradByVal;
    std::map<int, std::vector<Attribute>> structAttrs;

    bool replaceFunction = false;

    if (Mode == DerivativeMode::ReverseModeCombined && !foreignFunction) {
      replaceFunction = legalCombinedForwardReverse(
          &call, *replacedReturns, postCreate, userReplace, gutils,
          unnecessaryInstructions, oldUnreachable, subretused);
      if (replaceFunction) {
        modifyPrimal = false;
      }
    }

    SmallVector<ValueType, 2> PreBundleTypes;
    SmallVector<ValueType, 2> BundleTypes;
    std::vector<bool> nowrite_shadows;

    for (unsigned i = 0; i < call.arg_size(); ++i) {

      auto argi = gutils->getNewFromOriginal(call.getArgOperand(i));

      if (call.isByValArgument(i)) {
        preByVal[pre_args.size()] = call.getParamByValType(i);
      }
      for (auto attr : {"enzymejl_returnRoots", "enzymejl_parmtype",
                        "enzymejl_parmtype_ref", "enzyme_type",
                        "enzymejl_sret_union_bytes", "enzymejl_rooted_typ"})
        if (call.getAttributes().hasParamAttr(i, attr)) {
          structAttrs[pre_args.size()].push_back(call.getParamAttr(i, attr));
        }
      if (call.paramHasAttr(i, Attribute::StructRet)) {
        structAttrs[pre_args.size()].push_back(Attribute::get(
            call.getContext(), "enzyme_sret",
            convertSRetTypeToString(
                call.getParamAttr(i, Attribute::StructRet).getValueAsType())));
      }
      for (auto ty : PrimalParamAttrsToPreserve)
        if (call.getAttributes().hasParamAttr(i, ty)) {
          if ((ty == Attribute::WriteOnly || ty == Attribute::ReadNone) &&
              gutils->Logic.PPC.RuleArgs.usesPrimal(call, i))
            continue;
          auto attr = call.getAttributes().getParamAttr(i, ty);
          structAttrs[pre_args.size()].push_back(attr);
        }

      auto argTy = gutils->getDiffeType(call.getArgOperand(i), foreignFunction);

      bool writeOnlyNoCapture = true;
      bool readNoneNoCapture = false;
      if (!isNoCapture(&call, i)) {
        writeOnlyNoCapture = false;
        readNoneNoCapture = false;
      }
      if (!isWriteOnly(&call, i)) {
        writeOnlyNoCapture = false;
      }
      if (!(isReadOnly(&call, i) && isWriteOnly(&call, i))) {
        readNoneNoCapture = false;
      }

      if (shouldDisableNoWrite(&call) ||
          (writeOnlyNoCapture &&
           gutils->Logic.PPC.RuleArgs.usesPrimal(call, i))) {
        writeOnlyNoCapture = false;
        readNoneNoCapture = false;
      }

      Value *prearg = argi;

      ValueType preType = ValueType::Primal;
      ValueType revType = ValueType::Primal;

      nowrite_shadows.push_back(false);

      // The reverse of the callee does not need the primal of a pointer the
      // callee only writes through and does not capture, provided that it can
      // tell which writes those are (see mayWriteToUntracedAddress). With
      // runtime activity it does need it: it compares a pointer argument with
      // its shadow before it uses what a store or a memory intrinsic left at
      // the shadow, so an undefined primal would decide that comparison. This
      // is the condition under which DifferentialUseAnalysis does not keep the
      // primal of such an argument.
      bool primalWriteOnlyNoCapture =
          writeOnlyNoCapture &&
          (!gutils->runtimeActivity ||
           gutils->isConstantValue(call.getArgOperand(i))) &&
          !mayWriteToUntracedAddress(&call, i);

      // Keep the existing passed value if coming from outside.
      if (readNoneNoCapture ||
          (argTy == DIFFE_TYPE::DUP_NONEED &&
           (primalWriteOnlyNoCapture ||
            !isa<Argument>(getBaseObject(call.getArgOperand(i)))))) {
        prearg = getUndefinedValueForType(M, argi->getType());
        preType = ValueType::None;
      }
      pre_args.push_back(prearg);

      if (Mode != DerivativeMode::ReverseModePrimal) {
        IRBuilder<> Builder2(&call);
        getReverseBuilder(Builder2);

        if (call.isByValArgument(i)) {
          gradByVal[args.size()] = call.getParamByValType(i);
        }

        // With runtime activity, the reverse pass of the callee compares the
        // primal of an active pointer with its shadow.
        if ((primalWriteOnlyNoCapture && !replaceFunction &&
             !(gutils->runtimeActivity && argTy == DIFFE_TYPE::DUP_ARG)) ||
            DifferentialUseAnalysis::callIgnoresPrimalInReverse(gutils, call,
                                                                i) ||
            (readNoneNoCapture ||
             (argTy == DIFFE_TYPE::DUP_NONEED &&
              (primalWriteOnlyNoCapture ||
               !isa<Argument>(getBaseObject(call.getOperand(i))))))) {
          argi = getUndefinedValueForType(M, argi->getType());
          revType = ValueType::None;
        }
        args.push_back(lookup(argi, Builder2));
      }

      argsInverted.push_back(argTy);

      if (argTy == DIFFE_TYPE::CONSTANT) {
        PreBundleTypes.push_back(preType);
        BundleTypes.push_back(revType);
        continue;
      }

      auto argType = argi->getType();

      if (argTy == DIFFE_TYPE::DUP_ARG || argTy == DIFFE_TYPE::DUP_NONEED) {
        if (gutils->getWidth() == 1)
          for (auto ty : ShadowParamAttrsToPreserve)
            if (call.getAttributes().hasParamAttr(i, ty)) {
              auto attr = call.getAttributes().getParamAttr(i, ty);
              structAttrs[pre_args.size()].push_back(attr);
            }

        for (auto attr : {"enzymejl_returnRoots", "enzymejl_parmtype",
                          "enzymejl_parmtype_ref", "enzyme_type",
                          "enzymejl_sret_union_bytes", "enzymejl_rooted_typ"})
          if (call.getAttributes().hasParamAttr(i, attr)) {
            if (gutils->getWidth() == 1) {
              structAttrs[pre_args.size()].push_back(
                  call.getParamAttr(i, attr));
            } else if (attr == std::string("enzymejl_returnRoots")) {
              structAttrs[pre_args.size()].push_back(
                  Attribute::get(call.getContext(), "enzymejl_returnRoots_v",
                                 call.getAttributes()
                                     .getParamAttr(i, attr)
                                     .getValueAsString()));
            } else if (attr == std::string("enzymejl_sret_union_bytes")) {
              structAttrs[pre_args.size()].push_back(Attribute::get(
                  call.getContext(), "enzymejl_sret_union_bytes_v",
                  call.getAttributes()
                      .getParamAttr(i, attr)
                      .getValueAsString()));
            } else if (attr == std::string("enzymejl_rooted_typ")) {
              structAttrs[pre_args.size()].push_back(
                  Attribute::get(call.getContext(), "enzymejl_rooted_typ_v",
                                 call.getAttributes()
                                     .getParamAttr(i, attr)
                                     .getValueAsString()));
            }
          }
        if (call.paramHasAttr(i, Attribute::StructRet)) {
          if (gutils->getWidth() == 1) {
            structAttrs[pre_args.size()].push_back(
                Attribute::get(call.getContext(), "enzyme_sret",
                               convertSRetTypeToString(
                                   call.getParamAttr(i, Attribute::StructRet)
                                       .getValueAsType())));
          } else {
            structAttrs[pre_args.size()].push_back(
                Attribute::get(call.getContext(), "enzyme_sret_v",
                               convertSRetTypeToString(
                                   call.getParamAttr(i, Attribute::StructRet)
                                       .getValueAsType())));
          }
        }
        if (Mode != DerivativeMode::ReverseModePrimal) {
          IRBuilder<> Builder2(&call);
          getReverseBuilder(Builder2);

          Value *darg = nullptr;

          // A call that is an inactive instruction gets here if the shadow of
          // what it returns is used, or to free what the callee allocates. Its
          // reverse adds to the shadows of its arguments, if only zeros.
          if (((writeOnlyNoCapture && TR.query(call.getArgOperand(
                                          i))[{-1, -1}] == BaseType::Pointer) ||
               (gutils->isConstantInstruction(&call) &&
                !DifferentialUseAnalysis::inactiveCallMayUseShadowsInReverse(
                    gutils, call))) &&
              !replaceFunction) {
            darg = getUndefinedValueForType(
                M, gutils->getShadowType(argi->getType()));
          } else {
            darg = gutils->invertPointerM(call.getArgOperand(i), Builder2);
            revType = (revType == ValueType::None) ? ValueType::Shadow
                                                   : ValueType::Both;
          }
          Value *primal = args.back();
          args.push_back(gutils->getShadowOfByVal(
              call, i, primal, lookup(darg, Builder2), Builder2));
        }

        auto baseOp = getBaseObject(call.getArgOperand(i));
        if (auto arg = dyn_cast<Argument>(baseOp)) {
          if (arg->getArgNo() < gutils->nowrite_shadows.size() &&
              gutils->nowrite_shadows[arg->getArgNo()]) {
            nowrite_shadows.back() = true;
          }
        }
        if (isAllocationCall(baseOp, gutils->TLI)) {
          if (gutils->isConstantValue(baseOp)) {
            nowrite_shadows.back() = true;
          } else if (Mode == DerivativeMode::ReverseModeCombined ||
                     Mode == DerivativeMode::ReverseModeGradient ||
                     Mode == DerivativeMode::ReverseModePrimal ||
                     Mode == DerivativeMode::ForwardModeSplit) {
            bool forwardsShadow = true;
            {
              auto found = gutils->backwardsOnlyShadows.find(baseOp);
              if (found != gutils->backwardsOnlyShadows.end()) {
                forwardsShadow = found->second.primalInitialize;
              }
            }
            if (!forwardsShadow) {
              nowrite_shadows.back() = true;
            }
          }
        }

        if (Mode == DerivativeMode::ReverseModeGradient && !replaceFunction) {
          nowrite_shadows.back() = true;
          pre_args.push_back(getUndefinedValueForType(M, argi->getType()));
        } else {
          Value *primal = pre_args.back();
          pre_args.push_back(gutils->getShadowOfByVal(
              call, i, primal,
              gutils->invertPointerM(call.getArgOperand(i), BuilderZ),
              BuilderZ));
        }
        preType =
            (preType == ValueType::None) ? ValueType::Shadow : ValueType::Both;

        // Note sometimes whattype mistakenly says something should be
        // constant [because composed of integer pointers alone]
        auto wt = whatType(argType, Mode);
        if (wt != DIFFE_TYPE::DUP_ARG && wt != DIFFE_TYPE::CONSTANT) {
          std::string str;
          raw_string_ostream ss(str);
          ss << "Mismatched estimated activity type for " << *argType
             << " expected DUP_ARG or CONSTANT found " << wt
             << ", call = " << call << "\n";
          if (CustomErrorHandler) {
            CustomErrorHandler(str.c_str(), wrap(&call),
                               ErrorType::InternalError, nullptr, nullptr,
                               nullptr);
          } else {
            EmitFailure("MismatchArgType", call.getDebugLoc(), &call, ss.str());
          }
        }
      } else {
        if (foreignFunction)
          assert(!argType->isIntOrIntVectorTy());
        assert(whatType(argType, Mode) == DIFFE_TYPE::OUT_DIFF ||
               whatType(argType, Mode) == DIFFE_TYPE::CONSTANT);
      }
      PreBundleTypes.push_back(preType);
      BundleTypes.push_back(revType);
    }
    if (called) {
      if (call.arg_size() !=
          cast<Function>(called)->getFunctionType()->getNumParams()) {
        llvm::errs() << *gutils->oldFunc->getParent() << "\n";
        llvm::errs() << *gutils->oldFunc << "\n";
        llvm::errs() << call << "\n";
        llvm::errs() << " number of arg operands != function parameters\n";
        EmitFailure("MismatchArgs", call.getDebugLoc(), &call,
                    "Number of arg operands != function parameters\n", call);
      }
    }

    Value *tape = nullptr;
    // Whether the anonymous tape of the subcall is handed to its reverse pass
    // as a pointer, rather than being loaded into SSA here.
    bool tapeByRef = false;
    // If non-null, loading and freeing the heap-allocated subcall tape is
    // deferred to Builder2 so only the tape pointer is cached across
    // forward->reverse.
    Type *deferredTapeType = nullptr;
    CallInst *augmentcall = nullptr;
    Value *cachereplace = nullptr;

    // std::optional<std::map<std::pair<Instruction*, std::string>,
    // unsigned>> sub_index_map;
#if LLVM_VERSION_MAJOR >= 16
    std::optional<int> tapeIdx;
    std::optional<int> returnIdx;
    std::optional<int> differetIdx;
#else
    Optional<int> tapeIdx;
    Optional<int> returnIdx;
    Optional<int> differetIdx;
#endif
    if (modifyPrimal) {

      Value *newcalled = nullptr;
      FunctionType *FT = nullptr;
      const AugmentedReturn *fnandtapetype = nullptr;

      if (!called) {
        auto callval = call.getCalledOperand();
        Value *uncast = callval;
        while (auto CE = dyn_cast<ConstantExpr>(uncast)) {
          if (CE->isCast()) {
            uncast = CE->getOperand(0);
            continue;
          }
          break;
        }
        if (isa<ConstantInt>(uncast)) {
          std::string str;
          raw_string_ostream ss(str);
          ss << "cannot find shadow for " << *callval
             << " for use as function in " << call;
          EmitNoDerivativeError(ss.str(), call, gutils, BuilderZ);
        }
        // Every lane holds the same function, which differentiates all of them.
        newcalled = gutils->invertPointerM(callval, BuilderZ);
        if (gutils->getWidth() > 1)
          newcalled = BuilderZ.CreateExtractValue(newcalled, {0});

        if (Mode != DerivativeMode::ReverseModeGradient)
          ErrorIfRuntimeInactive(
              BuilderZ, gutils->getNewFromOriginal(callval), newcalled,
              "Attempting to call an indirect active function "
              "whose runtime value is inactive",
              gutils->getNewFromOriginal(call.getDebugLoc()), &call);

        FunctionType *ft = call.getFunctionType();

        DIFFE_TYPE subretType =
            GradientUtils::getReversePointerReturnType(call.getType());
        auto res = getDefaultFunctionTypeForAugmentation(
            ft, /*returnUsed*/ true, /*subretType*/ subretType, argsInverted,
            gutils->getWidth());
        FT = FunctionType::get(
            StructType::get(newcalled->getContext(), res.second), res.first,
            ft->isVarArg());
        auto fptype = getUnqual(FT);
        newcalled = BuilderZ.CreatePointerCast(newcalled, getUnqual(fptype));
        newcalled = BuilderZ.CreateLoad(fptype, newcalled);
        tapeIdx = 0;

        if (!call.getType()->isVoidTy()) {
          returnIdx = 1;
          if (subretType == DIFFE_TYPE::DUP_ARG ||
              subretType == DIFFE_TYPE::DUP_NONEED) {
            differetIdx = 2;
          }
        }
      } else {
        if (Mode == DerivativeMode::ReverseModePrimal ||
            Mode == DerivativeMode::ReverseModeCombined) {
          // A call outside any loop is offered the arena too: the callee can
          // lend the calls in its own loops only an arena it was given. A
          // callee that borrows nothing takes no arena.
          const bool callerProvidesStorage =
              ((Mode == DerivativeMode::ReverseModeCombined && shouldFree()) ||
               (Mode == DerivativeMode::ReverseModePrimal &&
                gutils->collectCallerBuffers)) &&
              !gutils->omp && !called->isVarArg() &&
              canUseCallerTapeArena(*called->getParent());
          subdata = &gutils->Logic.CreateAugmentedPrimal(
              RequestContext(&call, &BuilderZ), cast<Function>(called),
              subretType, argsInverted, TR.analyzer->interprocedural,
              /*return is used*/ subretused, shadowReturnUsed, nextTypeInfo,
              subsequent_calls_may_write, overwritten_args, nowrite_shadows,
              false, gutils->runtimeActivity, gutils->strongZero,
              gutils->getWidth(), gutils->AtomicAdd, /*omp*/ false,
              callerProvidesStorage,
              subsequentWriteTags(call, subsequent_calls_may_write),
              disjointViews(call), constantOriginArgs(call),
              constantOriginFields(call));
          if (Mode == DerivativeMode::ReverseModePrimal) {
            assert(augmentedReturn);
            auto subaugmentations =
                (std::map<const llvm::CallInst *, AugmentedReturn *>
                     *)&augmentedReturn->subaugmentations;
            insert_or_assign2<const llvm::CallInst *, AugmentedReturn *>(
                *subaugmentations, &call, (AugmentedReturn *)subdata);
          }
        }
        {
          Intrinsic::ID ID = Intrinsic::not_intrinsic;
          if (!subdata &&
              !isMemFreeLibMFunction(getFuncNameFromCall(&call), &ID)) {
            llvm::errs() << *gutils->oldFunc->getParent() << "\n";
            llvm::errs() << *gutils->oldFunc << "\n";
            llvm::errs() << *gutils->newFunc << "\n";
            llvm::errs() << *called << "\n";
            assert(subdata);
          }
        }

        if (subdata) {
          fnandtapetype = subdata;
          newcalled = subdata->fn;
          FT = cast<Function>(newcalled)->getFunctionType();
          // Only a pass that makes the augmented call passes it an arena. A
          // reverse-only pass has made it already and reserves nothing.
          if (subdata->usesCallerTapeArena &&
              (Mode == DerivativeMode::ReverseModePrimal ||
               Mode == DerivativeMode::ReverseModeCombined))
            pre_args.push_back(gutils->getOrCreateCallerTapeArena());

          auto found =
              subdata->returns.find(AugmentedStruct::DifferentialReturn);
          if (found != subdata->returns.end()) {
            differetIdx = found->second;
          } else {
            assert(!shadowReturnUsed);
          }

          found = subdata->returns.find(AugmentedStruct::Return);
          if (found != subdata->returns.end()) {
            returnIdx = found->second;
          } else {
            assert(!subretused);
          }

          found = subdata->returns.find(AugmentedStruct::Tape);
          if (found != subdata->returns.end()) {
            tapeIdx = found->second;
          }
        }
      }
      // sub_index_map = fnandtapetype.tapeIndices;

      // llvm::errs() << "seeing sub_index_map of " << sub_index_map->size()
      // << " in ap " << cast<Function>(called)->getName() << "\n";
      if (Mode == DerivativeMode::ReverseModeCombined ||
          Mode == DerivativeMode::ReverseModePrimal) {

        assert(newcalled);
        assert(FT);

        if (false) {
        badaugmentedfn:;
          auto NC = dyn_cast<Function>(newcalled);
          llvm::errs() << *gutils->oldFunc << "\n";
          llvm::errs() << *gutils->newFunc << "\n";
          if (NC)
            llvm::errs() << " trying to call " << NC->getName() << " " << *FT
                         << "\n";
          else
            llvm::errs() << " trying to call " << *newcalled << " " << *FT
                         << "\n";

          for (unsigned i = 0; i < pre_args.size(); ++i) {
            assert(pre_args[i]);
            assert(pre_args[i]->getType());
            llvm::errs() << "args[" << i << "] = " << *pre_args[i]
                         << " FT:" << *FT->getParamType(i) << "\n";
          }
          assert(0 && "calling with wrong number of arguments");
          exit(1);
        }

        if (pre_args.size() != FT->getNumParams())
          goto badaugmentedfn;

        for (unsigned i = 0; i < pre_args.size(); ++i) {
          if (pre_args[i]->getType() == FT->getParamType(i))
            continue;
          else if (!call.getCalledFunction() &&
                   CastInst::isBitCastable(pre_args[i]->getType(),
                                           FT->getParamType(i)))
            pre_args[i] =
                BuilderZ.CreateBitCast(pre_args[i], FT->getParamType(i));
          else
            goto badaugmentedfn;
        }

        augmentcall = BuilderZ.CreateCall(
            FT, newcalled, pre_args,
            gutils->getInvertedBundles(&call, PreBundleTypes, BuilderZ,
                                       /*lookup*/ false));
        augmentcall->setCallingConv(call.getCallingConv());
        augmentcall->setDebugLoc(
            gutils->getNewFromOriginal(call.getDebugLoc()));

        for (auto pair : preByVal) {
          augmentcall->addParamAttr(
              pair.first, Attribute::getWithByValType(augmentcall->getContext(),
                                                      pair.second));
        }

        for (auto &pair : structAttrs) {
          for (auto val : pair.second)
            augmentcall->addParamAttr(pair.first, val);
        }

        if (!augmentcall->getType()->isVoidTy())
          augmentcall->setName(call.getName() + "_augmented");

        if (tapeIdx) {
          auto tval = *tapeIdx;
          tape = (tval == -1) ? augmentcall
                              : BuilderZ.CreateExtractValue(
                                    augmentcall, {(unsigned)tval}, "subcache");
          if (tape->getType()->isEmptyTy()) {
            auto tt = tape->getType();
            // If the tape is returned directly, it is the augmented call
            // itself, which must be kept for its side effects.
            if (tape != augmentcall)
              gutils->erase(cast<Instruction>(tape));
            tape = UndefValue::get(tt);
          } else {
            gutils->TapesToPreventRecomputation.insert(cast<Instruction>(tape));
          }
          tape = gutils->cacheForReverse(
              BuilderZ, tape, getIndex(&call, CacheType::Tape, BuilderZ));
        }

        if (subretused) {
          Value *dcall = nullptr;
          assert(returnIdx);
          assert(augmentcall);
          auto rval = *returnIdx;
          dcall = (rval < 0) ? augmentcall
                             : BuilderZ.CreateExtractValue(augmentcall,
                                                           {(unsigned)rval});
          gutils->originalToNewFn[&call] = dcall;
          gutils->newToOriginalFn.erase(newCall);
          gutils->newToOriginalFn[dcall] = &call;

          assert(dcall->getType() == call.getType());
          assert(dcall);

          if (!gutils->isConstantValue(&call)) {
            if (!call.getType()->isFPOrFPVectorTy() && TR.anyPointer(&call)) {
            } else if (Mode != DerivativeMode::ReverseModePrimal) {
              ((DiffeGradientUtils *)gutils)->differentials[dcall] =
                  ((DiffeGradientUtils *)gutils)->differentials[newCall];
              ((DiffeGradientUtils *)gutils)->differentials.erase(newCall);
            }
          }
          assert(dcall->getType() == call.getType());
          gutils->replaceAWithB(newCall, dcall);

          if (isa<Instruction>(dcall) && !isa<PHINode>(dcall)) {
            cast<Instruction>(dcall)->takeName(newCall);
          }

          if (Mode == DerivativeMode::ReverseModePrimal &&
              !gutils->unnecessaryIntermediates.count(&call)) {

            DifferentialUseAnalysis::SettledUses Seen(*gutils);
            bool primalNeededInReverse = false;
            {
              auto found = gutils->knownRecomputeHeuristic.find(&call);
              if (found != gutils->knownRecomputeHeuristic.end()) {
                if (!found->second) {
                  primalNeededInReverse = true;
                }
              }
            }
            if (!primalNeededInReverse) {

              auto minCutMode = (Mode == DerivativeMode::ReverseModePrimal)
                                    ? DerivativeMode::ReverseModeGradient
                                    : Mode;
              primalNeededInReverse =
                  DifferentialUseAnalysis::is_value_needed_in_reverse<
                      QueryType::Primal>(gutils, &call, minCutMode, Seen,
                                         oldUnreachable);
            }
            if (primalNeededInReverse)
              gutils->cacheForReverse(
                  BuilderZ, dcall, getIndex(&call, CacheType::Self, BuilderZ));
          }
          BuilderZ.SetInsertPoint(newCall->getNextNode());
          gutils->erase(newCall);
        } else {
          BuilderZ.SetInsertPoint(BuilderZ.GetInsertPoint()->getNextNode());
          eraseIfUnused(call, /*erase*/ true, /*check*/ false);
          gutils->originalToNewFn[&call] = augmentcall;
          gutils->newToOriginalFn[augmentcall] = &call;
        }

      } else {
        if (subdata && subdata->returns.find(AugmentedStruct::Tape) ==
                           subdata->returns.end()) {
        } else {
          // assert(!tape);
          // assert(subdata);
          if (FT) {
            if (!tape) {
              assert(tapeIdx);
              auto tval = *tapeIdx;
#if LLVM_VERSION_MAJOR >= 18
              auto It = BuilderZ.GetInsertPoint();
              It.setHeadBit(true);
              BuilderZ.SetInsertPoint(It);
#endif
              tape = BuilderZ.CreatePHI(
                  (tapeIdx == -1) ? FT->getReturnType()
                                  : cast<StructType>(FT->getReturnType())
                                        ->getElementType(tval),
                  1, "tapeArg");
            }
            tape = gutils->cacheForReverse(
                BuilderZ, tape, getIndex(&call, CacheType::Tape, BuilderZ));
          }
        }

        if (subretused) {
          Intrinsic::ID ID = Intrinsic::not_intrinsic;
          if (DifferentialUseAnalysis::is_value_needed_in_reverse<
                  QueryType::Primal>(gutils, &call, Mode, oldUnreachable) &&
              !gutils->unnecessaryIntermediates.count(&call)) {

            if (!isMemFreeLibMFunction(getFuncNameFromCall(&call), &ID)) {

#if LLVM_VERSION_MAJOR >= 18
              auto It = BuilderZ.GetInsertPoint();
              It.setHeadBit(true);
              BuilderZ.SetInsertPoint(It);
#endif
              auto idx = getIndex(&call, CacheType::Self, BuilderZ);
              if (idx == IndexMappingError) {
                std::string str;
                raw_string_ostream ss(str);
                ss << "Failed to compute consistent cache index for operation: "
                   << call << "\n";
                if (CustomErrorHandler) {
                  CustomErrorHandler(str.c_str(), wrap(&call),
                                     ErrorType::InternalError, nullptr, nullptr,
                                     nullptr);
                } else {
                  EmitFailure("GetIndexError", call.getDebugLoc(), &call,
                              ss.str());
                }
              } else {
                if (Mode == DerivativeMode::ReverseModeCombined)
                  cachereplace = newCall;
                else
                  cachereplace = BuilderZ.CreatePHI(
                      call.getType(), 1, call.getName() + "_tmpcacheB");
                cachereplace =
                    gutils->cacheForReverse(BuilderZ, cachereplace, idx);
              }
            }
          } else {
#if LLVM_VERSION_MAJOR >= 18
            auto It = BuilderZ.GetInsertPoint();
            It.setHeadBit(true);
            BuilderZ.SetInsertPoint(It);
#endif
            auto pn = BuilderZ.CreatePHI(
                call.getType(), 1, (call.getName() + "_replacementE").str());
            gutils->fictiousPHIs[pn] = &call;
            cachereplace = pn;
          }
        } else {
          // TODO move right after newCall for the insertion point of BuilderZ

          BuilderZ.SetInsertPoint(BuilderZ.GetInsertPoint()->getNextNode());
          eraseIfUnused(call, /*erase*/ true, /*check*/ false);
        }
      }

      auto ifound = gutils->invertedPointers.find(&call);
      if (ifound != gutils->invertedPointers.end()) {
        auto placeholder = cast<PHINode>(&*ifound->second);

        bool subcheck = (subretType == DIFFE_TYPE::DUP_ARG ||
                         subretType == DIFFE_TYPE::DUP_NONEED);

        //! We only need the shadow pointer for non-forward Mode if it is used
        //! in a non return setting
        bool hasNonReturnUse = false;
        for (auto use : call.users()) {
          if (Mode == DerivativeMode::ReverseModePrimal ||
              !isa<ReturnInst>(use)) {
            hasNonReturnUse = true;
          }
        }

        if (subcheck && hasNonReturnUse) {

          Value *newip = nullptr;
          if (Mode == DerivativeMode::ReverseModeCombined ||
              Mode == DerivativeMode::ReverseModePrimal) {

            if (!differetIdx) {
              std::string str;
              raw_string_ostream ss(str);
              ss << "Did not have return index set when differentiating "
                    "function\n";
              ss << " call" << call << "\n";
              ss << " augmentcall" << *augmentcall << "\n";
              if (CustomErrorHandler) {
                CustomErrorHandler(str.c_str(), wrap(&call),
                                   ErrorType::InternalError, nullptr, nullptr,
                                   nullptr);
              } else {
                EmitFailure("GetIndexError", call.getDebugLoc(), &call,
                            ss.str());
              }
              placeholder->replaceAllUsesWith(
                  UndefValue::get(placeholder->getType()));
              if (placeholder == &*BuilderZ.GetInsertPoint()) {
                BuilderZ.SetInsertPoint(placeholder->getNextNode());
              }
              gutils->erase(placeholder);
            } else {
              auto drval = *differetIdx;
              newip = (drval < 0)
                          ? augmentcall
                          : BuilderZ.CreateExtractValue(augmentcall,
                                                        {(unsigned)drval},
                                                        call.getName() + "'ac");
              assert(newip->getType() == placeholder->getType());
              placeholder->replaceAllUsesWith(newip);
              if (placeholder == &*BuilderZ.GetInsertPoint()) {
                BuilderZ.SetInsertPoint(placeholder->getNextNode());
              }
              gutils->erase(placeholder);
            }
          } else {
            newip = placeholder;
          }

          newip = gutils->cacheForReverse(
              BuilderZ, newip, getIndex(&call, CacheType::Shadow, BuilderZ));

          gutils->invertedPointers.insert(std::make_pair(
              (const Value *)&call, InvertedPointerVH(gutils, newip)));
        } else {
          gutils->invertedPointers.erase(ifound);
          if (placeholder == &*BuilderZ.GetInsertPoint()) {
            BuilderZ.SetInsertPoint(placeholder->getNextNode());
          }
          gutils->erase(placeholder);
        }
      }

      if (fnandtapetype && fnandtapetype->tapeType &&
          (Mode == DerivativeMode::ReverseModeCombined ||
           Mode == DerivativeMode::ReverseModeGradient ||
           Mode == DerivativeMode::ForwardModeSplit)) {
        assert(tape);
        // Loading a large tape here turns it into one SSA value per field,
        // each of which must be cached and merged with a phi on every path to
        // the reverse call. Instead let the reverse pass load and free it.
        // A tape that -enzyme-max-tape-fields or the target's parameter limit
        // keeps in heap memory is passed the same way.
        tapeByRef = Mode != DerivativeMode::ForwardModeSplit &&
                    (countScalarFields(fnandtapetype->tapeType) >
                         EnzymeMaxTapeFieldsByValue ||
                     isLargeTapeType(fnandtapetype->tapeType) ||
                     fnandtapetype->largeTape);
        if (!tapeByRef) {
          if (Mode == DerivativeMode::ForwardModeSplit) {
            auto tapep = BuilderZ.CreatePointerCast(
                tape,
                getPointerType(
                    fnandtapetype->tapeType,
                    cast<PointerType>(tape->getType())->getAddressSpace()));
            auto truetape =
                BuilderZ.CreateLoad(fnandtapetype->tapeType, tapep, "tapeld");
            truetape->setAlignment(getHeapTapeAlignment(truetape->getAlign()));
            truetape->setMetadata("enzyme_mustcache",
                                  MDNode::get(truetape->getContext(), {}));
            if (fnandtapetype->tapeTrueType)
              truetape->setMetadata("enzyme_truetype",
                                    fnandtapetype->tapeTrueType);

            if (shouldFree())
              CreateDealloc(BuilderZ, tape);
            tape = truetape;
          } else {
            // Defer loading (and freeing, when shouldFree()) the
            // heap-allocated tape until the reverse call site (Builder2) so
            // that only the tape pointer is carried across the
            // forward-to-reverse boundary, avoiding caching or spilling the
            // full tape struct value.
            deferredTapeType = fnandtapetype->tapeType;
          }
        }
      }
    } else {
      auto ifound = gutils->invertedPointers.find(&call);
      if (ifound != gutils->invertedPointers.end()) {
        auto placeholder = cast<PHINode>(&*ifound->second);
        gutils->invertedPointers.erase(ifound);
        gutils->erase(placeholder);
      }
      if (/*!topLevel*/ Mode != DerivativeMode::ReverseModeCombined &&
          subretused && !call.doesNotAccessMemory()) {
        if (DifferentialUseAnalysis::is_value_needed_in_reverse<
                QueryType::Primal>(gutils, &call, Mode, oldUnreachable) &&
            !gutils->unnecessaryIntermediates.count(&call)) {
          assert(!replaceFunction);
#if LLVM_VERSION_MAJOR >= 18
          auto It = BuilderZ.GetInsertPoint();
          It.setHeadBit(true);
          BuilderZ.SetInsertPoint(It);
#endif
          cachereplace = BuilderZ.CreatePHI(call.getType(), 1,
                                            call.getName() + "_cachereplace2");
          cachereplace = gutils->cacheForReverse(
              BuilderZ, cachereplace,
              getIndex(&call, CacheType::Self, BuilderZ));
        } else {
#if LLVM_VERSION_MAJOR >= 18
          auto It = BuilderZ.GetInsertPoint();
          It.setHeadBit(true);
          BuilderZ.SetInsertPoint(It);
#endif
          auto pn = BuilderZ.CreatePHI(call.getType(), 1,
                                       call.getName() + "_replacementC");
          gutils->fictiousPHIs[pn] = &call;
          cachereplace = pn;
        }
      }

      if (!subretused && !replaceFunction)
        eraseIfUnused(call, /*erase*/ true, /*check*/ false);
    }

    // Note here down only contains the reverse bits
    if (Mode == DerivativeMode::ReverseModePrimal) {
      return;
    }

    IRBuilder<> Builder2(&call);
    getReverseBuilder(Builder2);

    Value *newcalled = nullptr;
    FunctionType *FT = nullptr;
    bool passAdjoint = subretType == DIFFE_TYPE::OUT_DIFF;

    DerivativeMode subMode = (replaceFunction || !modifyPrimal)
                                 ? DerivativeMode::ReverseModeCombined
                                 : DerivativeMode::ReverseModeGradient;
    if (called) {
      if (Mode == DerivativeMode::ReverseModeGradient && subdata) {
        for (size_t i = 0; i < argsInverted.size(); i++) {
          if (subdata->constant_args[i] == argsInverted[i])
            continue;
          assert(subdata->constant_args[i] == DIFFE_TYPE::DUP_ARG);
          assert(argsInverted[i] == DIFFE_TYPE::DUP_NONEED);
          argsInverted[i] = DIFFE_TYPE::DUP_ARG;
        }
      }

      // In combined mode the callee's forward and reverse passes execute
      // back-to-back within one call, so nothing in the caller can overwrite
      // memory between them (matching Enzyme.cpp's top-level setup).
      const bool isCombined = subMode == DerivativeMode::ReverseModeCombined;
      const uint8_t laterWrites = isCombined ? 0 : subsequent_calls_may_write;
      newcalled = gutils->Logic.CreatePrimalAndGradient(
          RequestContext(&call, &Builder2),
          (ReverseCacheKey){
              .todiff = cast<Function>(called),
              .retType = subretType,
              .constant_args = argsInverted,
              .subsequent_calls_may_write = laterWrites,
              .overwritten_args =
                  isCombined ? std::vector<bool>(overwritten_args.size(), false)
                             : overwritten_args,
              .returnUsed = replaceFunction && subretused,
              .shadowReturnUsed = shadowReturnUsed && replaceFunction,
              .mode = subMode,
              .width = gutils->getWidth(),
              .freeMemory = isCombined || shouldFree(),
              .AtomicAdd = gutils->AtomicAdd,
              .additionalType =
                  tape ? (deferredTapeType ? deferredTapeType : tape->getType())
                       : nullptr,
              .forceAnonymousTape = tapeByRef,
              .typeInfo = nextTypeInfo,
              .runtimeActivity = gutils->runtimeActivity,
              .strongZero = gutils->strongZero,
              .subsequent_write_tags = subsequentWriteTags(call, laterWrites),
              .disjointViews = disjointViews(call),
              .constantOriginArgs = constantOriginArgs(call),
              .constantOriginFields = constantOriginFields(call)},
          TR.analyzer->interprocedural, subdata);
      if (!newcalled)
        return;
      FT = cast<Function>(newcalled)->getFunctionType();
    } else {

      assert(subMode != DerivativeMode::ReverseModeCombined);

      auto callval = call.getCalledOperand();

      if (gutils->isConstantValue(callval)) {
        std::string s;
        llvm::raw_string_ostream ss(s);
        ss << *gutils->oldFunc << "\n";
        ss << "in Mode: " << to_string(Mode) << "\n";
        ss << " orig: " << call << " callval: " << *callval << "\n";
        ss << " constant function being called, but active call instruction\n";
        auto val = EmitNoDerivativeError(ss.str(), call, gutils, Builder2);
        if (val)
          newcalled = val;
        else
          newcalled =
              UndefValue::get(gutils->getShadowType(callval->getType()));
      } else {
        newcalled = lookup(gutils->invertPointerM(callval, Builder2), Builder2);
      }
      if (gutils->getWidth() > 1 && isa<ArrayType>(newcalled->getType()))
        newcalled = Builder2.CreateExtractValue(newcalled, {0});

      auto ft = call.getFunctionType();

      // The reverse of the function is made without its callers
      // (GetOrCreateShadowFunction). It takes the adjoint of a result that
      // holds only numbers, also from a call whose result is not active, and
      // of no other result.
      passAdjoint = GradientUtils::getReversePointerReturnType(
                        call.getType()) == DIFFE_TYPE::OUT_DIFF;
      if (!passAdjoint && usesActiveNumberOf(call)) {
        std::string s;
        llvm::raw_string_ostream ss(s);
        ss << "No derivative available for the result of an indirect call, "
              "which holds more than floating-point numbers: "
           << call;
        EmitNoDerivativeError(ss.str(), call, gutils, Builder2);
      }
      auto res = getDefaultFunctionTypeForGradient(
          ft, passAdjoint ? DIFFE_TYPE::OUT_DIFF : DIFFE_TYPE::CONSTANT,
          argsInverted, gutils->getWidth());
      // TODO Note there is empty tape added here, replace with generic
      res.first.push_back(getInt8PtrTy(newcalled->getContext()));
      FT = FunctionType::get(
          StructType::get(newcalled->getContext(), res.second), res.first,
          ft->isVarArg());
      auto fptype = getUnqual(FT);
      newcalled = Builder2.CreatePointerCast(newcalled, getUnqual(fptype));
      newcalled = Builder2.CreateLoad(
          fptype, Builder2.CreateConstGEP1_64(fptype, newcalled, 1));
    }

    if (passAdjoint) {
      args.push_back(
          subretType == DIFFE_TYPE::OUT_DIFF
              ? diffe(&call, Builder2)
              : Constant::getNullValue(gutils->getShadowType(call.getType())));
    }

    if (tape) {
      auto ntape = gutils->lookupM(tape, Builder2);
      assert(ntape);
      assert(ntape->getType());
      if (deferredTapeType) {
        auto tapep = Builder2.CreatePointerCast(
            ntape, getPointerType(
                       deferredTapeType,
                       cast<PointerType>(ntape->getType())->getAddressSpace()));
        auto truetape = Builder2.CreateLoad(deferredTapeType, tapep, "tapeld");
        truetape->setAlignment(getHeapTapeAlignment(truetape->getAlign()));
        if (subdata->tapeTrueType)
          truetape->setMetadata("enzyme_truetype", subdata->tapeTrueType);
        if (shouldFree())
          CreateDealloc(Builder2, ntape);
        ntape = truetape;
      }
      args.push_back(ntape);
    }

    assert(newcalled);
    assert(FT);

    if (false) {
    badfn:;
      auto NC = dyn_cast<Function>(newcalled);
      llvm::errs() << *gutils->oldFunc << "\n";
      llvm::errs() << *gutils->newFunc << "\n";
      if (NC)
        llvm::errs() << " trying to call " << NC->getName() << " " << *FT
                     << "\n";
      else
        llvm::errs() << " trying to call " << *newcalled << " " << *FT << "\n";

      for (unsigned i = 0; i < args.size(); ++i) {
        assert(args[i]);
        assert(args[i]->getType());
        llvm::errs() << "args[" << i << "] = " << *args[i]
                     << " FT:" << *FT->getParamType(i) << "\n";
      }
      assert(0 && "calling with wrong number of arguments");
      exit(1);
    }

    if (args.size() != FT->getNumParams())
      goto badfn;

    for (unsigned i = 0; i < args.size(); ++i) {
      if (args[i]->getType() == FT->getParamType(i))
        continue;
      else if (!call.getCalledFunction() &&
               CastInst::isBitCastable(args[i]->getType(), FT->getParamType(i)))
        args[i] = Builder2.CreateBitCast(args[i], FT->getParamType(i));
      else
        goto badfn;
    }

    CallInst *diffes =
        Builder2.CreateCall(FT, newcalled, args,
                            gutils->getInvertedBundles(
                                &call, BundleTypes, Builder2, /*lookup*/ true));
    diffes->setCallingConv(call.getCallingConv());
    diffes->setDebugLoc(gutils->getNewFromOriginal(call.getDebugLoc()));

    for (auto pair : gradByVal) {
      diffes->addParamAttr(pair.first, Attribute::getWithByValType(
                                           diffes->getContext(), pair.second));
    }

    for (auto &pair : structAttrs) {
      for (auto val : pair.second)
        diffes->addParamAttr(pair.first, val);
    }

    unsigned structidx = 0;
    if (replaceFunction) {
      if (subretused)
        structidx++;
      if (shadowReturnUsed)
        structidx++;
    }

    for (unsigned i = 0; i < call.arg_size(); ++i) {
      if (argsInverted[i] == DIFFE_TYPE::OUT_DIFF) {
        Value *diffeadd = Builder2.CreateExtractValue(diffes, {structidx});
        ++structidx;

        if (!gutils->isConstantValue(call.getArgOperand(i))) {
          size_t size = 1;
          if (call.getArgOperand(i)->getType()->isSized())
            size = (gutils->newFunc->getParent()
                        ->getDataLayout()
                        .getTypeSizeInBits(call.getArgOperand(i)->getType()) +
                    7) /
                   8;

          addToDiffe(call.getArgOperand(i), diffeadd, Builder2,
                     TR.addingType(size, call.getArgOperand(i)));
        }
      }
    }

    if (diffes->getType()->isVoidTy()) {
      if (structidx != 0) {
        llvm::errs() << *gutils->oldFunc->getParent() << "\n";
        llvm::errs() << "diffes: " << *diffes << " structidx=" << structidx
                     << " subretused=" << subretused
                     << " shadowReturnUsed=" << shadowReturnUsed << "\n";
      }
      assert(structidx == 0);
    } else {
      assert(cast<StructType>(diffes->getType())->getNumElements() ==
             structidx);
    }

    if (subretType == DIFFE_TYPE::OUT_DIFF)
      setDiffe(&call,
               Constant::getNullValue(gutils->getShadowType(call.getType())),
               Builder2);

    if (replaceFunction) {

      // if a function is replaced for joint forward/reverse, handle inverted
      // pointers
      auto ifound = gutils->invertedPointers.find(&call);
      if (ifound != gutils->invertedPointers.end()) {
        auto placeholder = cast<PHINode>(&*ifound->second);
        gutils->invertedPointers.erase(ifound);
        if (shadowReturnUsed) {
          dumpMap(gutils->invertedPointers);
          auto dretval = cast<Instruction>(
              Builder2.CreateExtractValue(diffes, {subretused ? 1U : 0U}));
          /* todo handle this case later */
          assert(!subretused);
          gutils->invertedPointers.insert(std::make_pair(
              (const Value *)&call, InvertedPointerVH(gutils, dretval)));
        }
        gutils->erase(placeholder);
      }

      Instruction *retval = nullptr;

      if (subretused) {
        retval = cast<Instruction>(Builder2.CreateExtractValue(diffes, {0}));
        if (retval) {
          gutils->replaceAndRemoveUnwrapCacheFor(newCall, retval);
        }
        gutils->replaceAWithB(newCall, retval, /*storeInCache*/ true);
      } else {
        eraseIfUnused(call, /*erase*/ false, /*check*/ false);
      }

      SmallPtrSet<Value *, 2> postCreateSet(postCreate.begin(),
                                            postCreate.end());
      for (auto a : postCreate) {
        a->moveBefore(*Builder2.GetInsertBlock(), Builder2.GetInsertPoint());
        for (size_t i = 0; i < a->getNumOperands(); i++) {
          auto op = dyn_cast<Instruction>(a->getOperand(i));
          if (!op || postCreateSet.count(op))
            continue;
          if (gutils->isOriginal(op->getParent())) {
            IRBuilder<> BuilderA(a);
            a->setOperand(i, gutils->lookupM(op, BuilderA));
          }
        }
      }

      gutils->originalToNewFn[&call] = retval ? retval : diffes;
      gutils->newToOriginalFn.erase(newCall);
      gutils->newToOriginalFn[retval ? retval : diffes] = &call;

      gutils->erase(newCall);

      return;
    }

    if (cachereplace) {
      if (subretused) {
        Value *dcall = nullptr;
        assert(cachereplace->getType() == call.getType());
        assert(dcall == nullptr);
        dcall = cachereplace;
        assert(dcall);

        if (!gutils->isConstantValue(&call)) {
          gutils->originalToNewFn[&call] = dcall;
          gutils->newToOriginalFn.erase(newCall);
          gutils->newToOriginalFn[dcall] = &call;
          if (!call.getType()->isFPOrFPVectorTy() && TR.anyPointer(&call)) {
          } else {
            ((DiffeGradientUtils *)gutils)->differentials[dcall] =
                ((DiffeGradientUtils *)gutils)->differentials[newCall];
            ((DiffeGradientUtils *)gutils)->differentials.erase(newCall);
          }
        }
        assert(dcall->getType() == call.getType());
        newCall->replaceAllUsesWith(dcall);
        if (isa<Instruction>(dcall) && !isa<PHINode>(dcall)) {
          cast<Instruction>(dcall)->takeName(&call);
        }
        gutils->erase(newCall);
      } else {
        eraseIfUnused(call, /*erase*/ true, /*check*/ false);
        if (augmentcall) {
          gutils->originalToNewFn[&call] = augmentcall;
          gutils->newToOriginalFn.erase(newCall);
          gutils->newToOriginalFn[augmentcall] = &call;
        }
      }
    }
    return;
  }

  void handleMPI(llvm::CallInst &call, llvm::Function *called,
                 llvm::StringRef funcName);

  bool handleKnownCallDerivatives(llvm::CallInst &call, llvm::Function *called,
                                  llvm::StringRef funcName,
                                  uint8_t subsequent_calls_may_write,
                                  const std::vector<bool> &overwritten_args,
                                  llvm::CallInst *const newCall);

  /// Store the vtable pointers of the objects that an inactive call constructs
  /// into their shadows, which the call itself does not write
  /// (VTableShadows.h).
  void shadowVTablesOfInactiveCall(llvm::CallInst &call,
                                   llvm::CallInst *newCall) {
    using namespace llvm;
    // The reverse pass of a split derivative has the shadow of its forward
    // pass.
    if (Mode != DerivativeMode::ReverseModePrimal &&
        Mode != DerivativeMode::ReverseModeCombined &&
        Mode != DerivativeMode::ForwardMode &&
        Mode != DerivativeMode::ForwardModeError)
      return;
    bool Forward = Mode == DerivativeMode::ForwardMode ||
                   Mode == DerivativeMode::ForwardModeError;

    for (unsigned i = 0; i < call.arg_size(); i++) {
      Value *object = call.getArgOperand(i);
      auto PT = dyn_cast<PointerType>(object->getType());
      if (!PT || PT->getAddressSpace() != 0 || isa<Constant>(object) ||
          gutils->isConstantValue(object))
        continue;
      // Skip a shadow that this pass does not have or must not write.
      Value *base = getBaseObject(object);
      if (!Forward) {
        auto found = gutils->backwardsOnlyShadows.find(base);
        if (found != gutils->backwardsOnlyShadows.end() &&
            !found->second.primalInitialize)
          continue;
      }
      if (auto arg = dyn_cast<Argument>(base))
        if (arg->getArgNo() < gutils->nowrite_shadows.size() &&
            gutils->nowrite_shadows[arg->getArgNo()])
          continue;

      if (i == 0) {
        IRBuilder<> B(newCall);
        ShadowFunctionOptions options{RequestContext(&call, &B),
                                      gutils->Logic,
                                      gutils->TLI,
                                      gutils->TA,
                                      Mode,
                                      gutils->runtimeActivity,
                                      gutils->strongZero,
                                      gutils->getWidth(),
                                      gutils->AtomicAdd};
        auto pointers = getStdShadowVTablePointers(call, options);
        if (!pointers.empty()) {
          // The shadow may be the object itself, if that is inactive at run
          // time. The constructor then overwrites these pointers.
          applyChainRule(
              B,
              [&](Value *shadow) {
                for (auto &pointer : pointers)
                  B.CreateStore(pointer.AddressPoint,
                                B.CreateConstInBoundsGEP1_64(
                                    B.getInt8Ty(), shadow, pointer.Offset));
              },
              gutils->invertPointerM(object, B));
          return;
        }
      }

      auto pointers = getStoredVTablePointers(call, i, gutils->TLI);
      if (pointers.empty())
        continue;
      // Find out which class the call constructed from the object itself.
      IRBuilder<> B(newCall->getNextNode());
      Value *primal = gutils->getNewFromOriginal(object);
      Value *vtable = B.CreateLoad(PT, primal, "vtable");
      Value *shadow = gutils->invertPointerM(object, B);
      Value *shadowVTable = applyChainRule(
          PT, B,
          [&](Value *shadow) -> Value * { return B.CreateLoad(PT, shadow); },
          shadow);
      for (Constant *pointer : pointers) {
        Value *same = B.CreateICmpEQ(vtable, pointer);
        shadowVTable = applyChainRule(
            PT, B,
            [&](Value *derivative, Value *otherwise) {
              return B.CreateSelect(same, derivative, otherwise);
            },
            gutils->invertPointerM(pointer, B), shadowVTable);
      }
      applyChainRule(
          B,
          [&](Value *shadow, Value *shadowVTable) {
            // An object that is inactive at run time is its own shadow.
            B.CreateStore(B.CreateSelect(B.CreateICmpEQ(shadow, primal), vtable,
                                         shadowVTable),
                          shadow);
          },
          shadow, shadowVTable);
    }
  }

  // Return
  void visitCallInst(llvm::CallInst &call) {
    using namespace llvm;

    StringRef funcName = getFuncNameFromCall(&call);

    // When compiling Enzyme against standard LLVM, and not Intel's
    // modified version of LLVM, the intrinsic `llvm.intel.subscript` is
    // not fully understood by LLVM. One of the results of this is that the
    // visitor dispatches to visitCallInst, rather than visitIntrinsicInst, when
    // presented with the intrinsic - hence why we are handling it here.
    if (startsWith(funcName, ("llvm.intel.subscript"))) {
      assert(isa<IntrinsicInst>(call));
      visitIntrinsicInst(cast<IntrinsicInst>(call));
      return;
    }

    if (funcName == "llvm.enzyme.lifetime_start") {
      visitIntrinsicInst(cast<IntrinsicInst>(call));
      return;
    }
    if (funcName == "llvm.enzyme.lifetime_end") {
      SmallVector<Value *, 2> orig_ops(call.getNumOperands());
      for (unsigned i = 0; i < call.getNumOperands(); ++i) {
        orig_ops[i] = call.getOperand(i);
      }
      handleAdjointForIntrinsic(Intrinsic::lifetime_end, call, orig_ops);
      eraseIfUnused(call);
      return;
    }

    CallInst *const newCall = cast<CallInst>(gutils->getNewFromOriginal(&call));
    IRBuilder<> BuilderZ(newCall);
    BuilderZ.setFastMathFlags(getFast());

    if (overwritten_args_map.find(&call) == overwritten_args_map.end() &&
        Mode != DerivativeMode::ForwardMode &&
        Mode != DerivativeMode::ForwardModeError) {
      llvm::errs() << " call: " << call << "\n";
      for (auto &pair : overwritten_args_map) {
        llvm::errs() << " + " << *pair.first << "\n";
      }
    }

    assert(overwritten_args_map.find(&call) != overwritten_args_map.end() ||
           Mode == DerivativeMode::ForwardMode ||
           Mode == DerivativeMode::ForwardModeError);
    const uint8_t subsequent_calls_may_write =
        (Mode == DerivativeMode::ForwardMode ||
         Mode == DerivativeMode::ForwardModeError)
            ? false
            : overwritten_args_map.find(&call)->second.subsequentWrites;
    const std::vector<bool> &overwritten_args =
        (Mode == DerivativeMode::ForwardMode ||
         Mode == DerivativeMode::ForwardModeError)
            ? std::vector<bool>()
            : overwritten_args_map.find(&call)->second.overwrittenArgs;

    auto called = getFunctionFromCall(&call);

    bool subretused = false;
    bool shadowReturnUsed = false;
    auto smode = Mode;
    if (smode == DerivativeMode::ReverseModeGradient)
      smode = DerivativeMode::ReverseModePrimal;
    DIFFE_TYPE subretType = gutils->getReturnDiffeType(
        &call, &subretused, &shadowReturnUsed, smode);

    if (Mode == DerivativeMode::ForwardMode ||
        Mode == DerivativeMode::ForwardModeError) {
      auto found = customFwdCallHandlers.find(funcName);
      if (found != customFwdCallHandlers.end()) {
        Value *invertedReturn = nullptr;
        auto ifound = gutils->invertedPointers.find(&call);
        if (ifound != gutils->invertedPointers.end()) {
          if (shadowReturnUsed)
            invertedReturn = cast<PHINode>(&*ifound->second);
        }

        Value *normalReturn = subretused ? newCall : nullptr;

        bool noMod = found->second(BuilderZ, &call, *gutils, normalReturn,
                                   invertedReturn);
        if (noMod) {
          if (subretused)
            assert(normalReturn == newCall);
          eraseIfUnused(call);
        }

        ifound = gutils->invertedPointers.find(&call);
        if (ifound != gutils->invertedPointers.end()) {
          auto placeholder = cast<PHINode>(&*ifound->second);
          if (shadowReturnUsed && invertedReturn &&
              invertedReturn != placeholder) {
            if (invertedReturn->getType() !=
                gutils->getShadowType(call.getType())) {
              llvm::errs() << " o: " << call << "\n";
              llvm::errs() << " ot: " << *call.getType() << "\n";
              llvm::errs() << " ir: " << *invertedReturn << "\n";
              llvm::errs() << " irt: " << *invertedReturn->getType() << "\n";
              llvm::errs() << " p: " << *placeholder << "\n";
              llvm::errs() << " PT: " << *placeholder->getType() << "\n";
              llvm::errs() << " newCall: " << *newCall << "\n";
              llvm::errs() << " newCallT: " << *newCall->getType() << "\n";
            }
            assert(invertedReturn->getType() ==
                   gutils->getShadowType(call.getType()));
            placeholder->replaceAllUsesWith(invertedReturn);
            gutils->erase(placeholder);
            gutils->invertedPointers.insert(
                std::make_pair((const Value *)&call,
                               InvertedPointerVH(gutils, invertedReturn)));
          } else {
            gutils->invertedPointers.erase(&call);
            gutils->erase(placeholder);
          }
        }

        if (normalReturn && normalReturn != newCall) {
          assert(normalReturn->getType() == newCall->getType());
          gutils->replaceAWithB(newCall, normalReturn);
          gutils->erase(newCall);
        }
        return;
      }
    }

    if (Mode == DerivativeMode::ReverseModePrimal ||
        Mode == DerivativeMode::ReverseModeCombined ||
        Mode == DerivativeMode::ReverseModeGradient) {
      auto found = customCallHandlers.find(funcName);
      if (found != customCallHandlers.end()) {
        IRBuilder<> Builder2(&call);
        if (Mode == DerivativeMode::ReverseModeGradient ||
            Mode == DerivativeMode::ReverseModeCombined)
          getReverseBuilder(Builder2);

        Value *invertedReturn = nullptr;
        auto ifound = gutils->invertedPointers.find(&call);
        PHINode *placeholder = nullptr;
        if (ifound != gutils->invertedPointers.end()) {
          placeholder = cast<PHINode>(&*ifound->second);
          if (shadowReturnUsed)
            invertedReturn = placeholder;
        }

        Value *normalReturn = subretused ? newCall : nullptr;

        Value *tape = nullptr;

        Type *tapeType = nullptr;

        if (Mode == DerivativeMode::ReverseModePrimal ||
            Mode == DerivativeMode::ReverseModeCombined) {
          bool noMod = found->second.first(BuilderZ, &call, *gutils,
                                           normalReturn, invertedReturn, tape);
          if (noMod) {
            if (subretused)
              assert(normalReturn == newCall);
            eraseIfUnused(call);
          }
          if (tape) {
            tapeType = tape->getType();
            gutils->cacheForReverse(BuilderZ, tape,
                                    getIndex(&call, CacheType::Tape, BuilderZ));
          }
          if (Mode == DerivativeMode::ReverseModePrimal) {
            assert(augmentedReturn);
            auto subaugmentations =
                (std::map<const llvm::CallInst *, AugmentedReturn *>
                     *)&augmentedReturn->subaugmentations;
            insert_or_assign2<const llvm::CallInst *, AugmentedReturn *>(
                *subaugmentations, &call, (AugmentedReturn *)tapeType);
          }
        }

        if (Mode == DerivativeMode::ReverseModeGradient ||
            Mode == DerivativeMode::ReverseModeCombined) {
          if (Mode == DerivativeMode::ReverseModeGradient &&
              augmentedReturn->tapeIndices.find(
                  std::make_pair(&call, CacheType::Tape)) !=
                  augmentedReturn->tapeIndices.end()) {
            assert(augmentedReturn);
            auto subaugmentations =
                (std::map<const llvm::CallInst *, AugmentedReturn *>
                     *)&augmentedReturn->subaugmentations;
            auto fd = subaugmentations->find(&call);
            assert(fd != subaugmentations->end());
            // Note we are using the storage space here to persist
            // the LLVM type, as storing a new augmentedReturn has issues
            // regarding persisting the data structure, and when it will
            // be freed, since it will no longer live in the map in
            // EnzymeLogic.
            tapeType = (llvm::Type *)fd->second;

#if LLVM_VERSION_MAJOR >= 18
            auto It = BuilderZ.GetInsertPoint();
            It.setHeadBit(true);
            BuilderZ.SetInsertPoint(It);
#endif
            tape = BuilderZ.CreatePHI(tapeType, 0);
            tape = gutils->cacheForReverse(
                BuilderZ, tape, getIndex(&call, CacheType::Tape, BuilderZ),
                /*ignoreType*/ true);
          }
          if (tape)
            tape = gutils->lookupM(tape, Builder2);
          found->second.second(Builder2, &call, *(DiffeGradientUtils *)gutils,
                               tape);
        }

        if (placeholder) {
          if (!shadowReturnUsed) {
            gutils->invertedPointers.erase(&call);
            gutils->erase(placeholder);
          } else {
            if (invertedReturn && invertedReturn != placeholder) {
              if (invertedReturn->getType() !=
                  gutils->getShadowType(call.getType())) {
                llvm::errs() << " o: " << call << "\n";
                llvm::errs() << " ot: " << *call.getType() << "\n";
                llvm::errs() << " ir: " << *invertedReturn << "\n";
                llvm::errs() << " irt: " << *invertedReturn->getType() << "\n";
                llvm::errs() << " p: " << *placeholder << "\n";
                llvm::errs() << " PT: " << *placeholder->getType() << "\n";
                llvm::errs() << " newCall: " << *newCall << "\n";
                llvm::errs() << " newCallT: " << *newCall->getType() << "\n";
              }
              assert(invertedReturn->getType() ==
                     gutils->getShadowType(call.getType()));
              placeholder->replaceAllUsesWith(invertedReturn);
              gutils->erase(placeholder);
              invertedReturn = gutils->cacheForReverse(
                  BuilderZ, invertedReturn,
                  getIndex(&call, CacheType::Shadow, BuilderZ));
            } else {
              auto idx = getIndex(&call, CacheType::Shadow, BuilderZ);
              invertedReturn =
                  gutils->cacheForReverse(BuilderZ, placeholder, idx);
              if (idx == IndexMappingError) {
                if (placeholder->getType() != invertedReturn->getType())
                  llvm::errs() << " place: " << *placeholder
                               << "  invRet: " << *invertedReturn;
                placeholder->replaceAllUsesWith(invertedReturn);
                gutils->erase(placeholder);
              }
            }

            gutils->invertedPointers.insert(
                std::make_pair((const Value *)&call,
                               InvertedPointerVH(gutils, invertedReturn)));
          }
        }

        bool primalNeededInReverse;

        if (gutils->knownRecomputeHeuristic.count(&call)) {
          primalNeededInReverse = !gutils->knownRecomputeHeuristic[&call];
        } else {
          DifferentialUseAnalysis::SettledUses Seen(*gutils);
          primalNeededInReverse =
              DifferentialUseAnalysis::is_value_needed_in_reverse<
                  QueryType::Primal>(gutils, &call, Mode, Seen, oldUnreachable);
        }
        if (subretused && primalNeededInReverse) {
          if (normalReturn != newCall) {
            assert(normalReturn->getType() == newCall->getType());
            if (gutils->newToOriginalFn.count(normalReturn))
              gutils->newToOriginalFn.erase(newCall);
            gutils->replaceAWithB(newCall, normalReturn);
            BuilderZ.SetInsertPoint(newCall->getNextNode());
            gutils->erase(newCall);
          }
          normalReturn = gutils->cacheForReverse(
              BuilderZ, normalReturn,
              getIndex(&call, CacheType::Self, BuilderZ));
        } else {
          if (normalReturn && normalReturn != newCall) {
            assert(normalReturn->getType() == newCall->getType());
            assert(Mode != DerivativeMode::ReverseModeGradient);
            if (gutils->newToOriginalFn.count(normalReturn))
              gutils->newToOriginalFn.erase(newCall);
            gutils->replaceAWithB(newCall, normalReturn);
            BuilderZ.SetInsertPoint(newCall->getNextNode());
            gutils->erase(newCall);
          } else if (Mode == DerivativeMode::ReverseModeGradient)
            eraseIfUnused(call, /*erase*/ true, /*check*/ false);
        }
        return;
      }
    }

    if (called) {
      if (funcName == "__kmpc_fork_call") {
        visitOMPCall(call);
        return;
      }
    }

    if (handleKnownCallDerivatives(call, called, funcName,
                                   subsequent_calls_may_write, overwritten_args,
                                   newCall))
      return;

    bool useConstantFallback =
        DifferentialUseAnalysis::callShouldNotUseDerivative(
            gutils, call, QueryType::Primal, nullptr);
    if (!useConstantFallback) {
      if (gutils->isConstantInstruction(&call) &&
          gutils->isConstantValue(&call)) {
        EmitWarning("ConstnatFallback", call,
                    "Call was deduced inactive but still doing differential "
                    "rewrite as it may escape an allocation",
                    call);
      }
    }
    if (useConstantFallback) {
      shadowVTablesOfInactiveCall(call, newCall);
      if (!gutils->isConstantValue(&call)) {
        auto found = gutils->invertedPointers.find(&call);
        if (found != gutils->invertedPointers.end()) {
          PHINode *placeholder = cast<PHINode>(&*found->second);
          gutils->invertedPointers.erase(found);
          gutils->erase(placeholder);
        }
      }
      bool noFree = Mode == DerivativeMode::ForwardMode ||
                    Mode == DerivativeMode::ForwardModeError;
      noFree |= call.hasFnAttr(Attribute::NoFree);
      // The reverse pass of a split derivative erases the copy of a call that
      // may write to memory (below), and with it any free.
      noFree |= (Mode == DerivativeMode::ReverseModeGradient ||
                 Mode == DerivativeMode::ForwardModeSplit) &&
                call.mayWriteToMemory();
      if (!noFree && called) {
        noFree |= called->hasFnAttribute(Attribute::NoFree);
      }

      DifferentialUseAnalysis::SettledUses CacheResults(*gutils);

      if (!noFree && !EnzymeGlobalActivity) {
        bool mayActiveFree = false;
        for (unsigned i = 0; i < call.arg_size(); ++i) {
          Value *a = call.getOperand(i);

          if (EnzymeJuliaAddrLoad && isSpecialPtr(a->getType()))
            continue;
          // if could not be a pointer, it cannot be freed
          if (!TR.anyPointer(a))
            continue;
          // if active value, we need to do memory preservation
          if (!gutils->isConstantValue(a)) {
            mayActiveFree = true;
            break;
          }
          // if used in reverse (even if just primal), need to do
          // memory preservation
          const auto obj = getBaseObject(a);
          // If not allocation/allocainst, it is possible this aliases
          // a pointer needed in the reverse pass
          bool isAllocation = false;
          for (auto objv = obj;;) {
            if (isAllocationCall(objv, gutils->TLI)) {
              isAllocation = true;
              break;
            }
            if (auto objC = dyn_cast<CallBase>(objv))
              if (auto F = getFunctionFromCall(objC))
                if (!F->empty()) {
                  SmallPtrSet<Value *, 1> set;
                  for (auto &B : *F) {
                    if (auto RI = dyn_cast<ReturnInst>(B.getTerminator())) {
                      auto v = getBaseObject(RI->getOperand(0));
                      if (isa<ConstantPointerNull>(v))
                        continue;
                      set.insert(v);
                    }
                  }
                  if (set.size() == 1) {
                    objv = *set.begin();
                    continue;
                  }
                }
            break;
          }
          if (!isAllocation) {
            mayActiveFree = true;
            break;
          }
          {
            auto found = gutils->knownRecomputeHeuristic.find(obj);
            if (found != gutils->knownRecomputeHeuristic.end()) {
              if (!found->second) {
                auto CacheResults2(CacheResults);
                CacheResults2.erase(UsageKey(obj, QueryType::Primal));
                if (DifferentialUseAnalysis::is_value_needed_in_reverse<
                        QueryType::Primal>(gutils, obj,
                                           DerivativeMode::ReverseModeGradient,
                                           CacheResults2, oldUnreachable)) {
                  mayActiveFree = true;
                  break;
                }
              }
              continue;
            }
          }
          auto CacheResults2(CacheResults);
          if (DifferentialUseAnalysis::is_value_needed_in_reverse<
                  QueryType::Primal>(gutils, obj,
                                     DerivativeMode::ReverseModeGradient,
                                     CacheResults2, oldUnreachable)) {
            mayActiveFree = true;
            break;
          }
        }
        if (!mayActiveFree)
          noFree = true;
      }
      if (!noFree) {
        auto callval = call.getCalledOperand();
        if (!isa<Constant>(callval))
          callval = gutils->getNewFromOriginal(callval);
        newCall->setCalledOperand(gutils->Logic.CreateNoFree(
            RequestContext(&call, &BuilderZ), callval));
      }
      if (gutils->knownRecomputeHeuristic.find(&call) !=
          gutils->knownRecomputeHeuristic.end()) {
        if (!gutils->knownRecomputeHeuristic[&call]) {
          gutils->cacheForReverse(BuilderZ, newCall,
                                  getIndex(&call, CacheType::Self, BuilderZ));
          eraseIfUnused(call);
          return;
        }
      }

      // If we need this value and it is illegal to recompute it (it writes or
      // may load overwritten data)
      //    Store and reload it
      if (Mode != DerivativeMode::ReverseModeCombined &&
          Mode != DerivativeMode::ForwardMode &&
          Mode != DerivativeMode::ForwardModeError && subretused &&
          (call.mayWriteToMemory() ||
           !gutils->legalRecompute(&call, ValueToValueMapTy(), nullptr))) {
        if (!gutils->unnecessaryIntermediates.count(&call)) {

          DifferentialUseAnalysis::SettledUses Seen(*gutils);
          bool primalNeededInReverse = false;
          {
            auto found = gutils->knownRecomputeHeuristic.find(&call);
            if (found != gutils->knownRecomputeHeuristic.end()) {
              if (!found->second) {
                primalNeededInReverse = true;
              }
            }
          }
          if (!primalNeededInReverse) {

            auto minCutMode = (Mode == DerivativeMode::ReverseModePrimal)
                                  ? DerivativeMode::ReverseModeGradient
                                  : Mode;
            primalNeededInReverse =
                DifferentialUseAnalysis::is_value_needed_in_reverse<
                    QueryType::Primal>(gutils, &call, minCutMode, Seen,
                                       oldUnreachable);
          }
          if (primalNeededInReverse) {
            gutils->cacheForReverse(BuilderZ, newCall,
                                    getIndex(&call, CacheType::Self, BuilderZ));
            eraseIfUnused(call);
            return;
          }
        }
        // Force erasure in reverse pass, since cached if needed
        if (Mode == DerivativeMode::ReverseModeGradient ||
            Mode == DerivativeMode::ForwardModeSplit)
          eraseIfUnused(call, /*erase*/ true, /*check*/ false);
        else
          eraseIfUnused(call);
        return;
      }

      // If this call may write to memory and is a copy (in the just reverse
      // pass), erase it
      //  Any uses of it should be handled by the case above so it is safe to
      //  RAUW
      if (call.mayWriteToMemory() &&
          (Mode == DerivativeMode::ReverseModeGradient ||
           Mode == DerivativeMode::ForwardModeSplit)) {
        eraseIfUnused(call, /*erase*/ true, /*check*/ false);
        return;
      }

      // if call does not write memory and isn't used, we can erase it
      if (!call.mayWriteToMemory() && !subretused) {
        eraseIfUnused(call, /*erase*/ true, /*check*/ false);
        return;
      }

      return;
    }

    // The result holds a number beside a pointer. If only the number is used,
    // it is differentiated like a result without a pointer. The derivative of a
    // function cannot return a shadow and take an adjoint for the same result.
    if (called &&
        (Mode == DerivativeMode::ReverseModePrimal ||
         Mode == DerivativeMode::ReverseModeGradient ||
         Mode == DerivativeMode::ReverseModeCombined) &&
        subretType != DIFFE_TYPE::OUT_DIFF && usesActiveNumberOf(call)) {
      if (subretType == DIFFE_TYPE::CONSTANT) {
        subretType = DIFFE_TYPE::OUT_DIFF;
      } else if (Mode != DerivativeMode::ReverseModePrimal) {
        IRBuilder<> Builder2(&call);
        getReverseBuilder(Builder2);
        std::string s;
        llvm::raw_string_ostream ss(s);
        ss << "No derivative available for the number in the result of a call "
              "whose pointer is used, too: "
           << call;
        EmitNoDerivativeError(ss.str(), call, gutils, Builder2);
      }
    }

    // An argument that MixedCallSplitter did not split: the callee is only
    // known when the program runs, or the argument holds a number in a vector
    // of integers, for example. A custom rule decides itself what it does with
    // the number.
    bool hasRule = called && (hasMetadata(called, "enzyme_augment") ||
                              hasMetadata(called, "enzyme_gradient"));
    if (!hasRule && (Mode == DerivativeMode::ReverseModeGradient ||
                     Mode == DerivativeMode::ReverseModeCombined)) {
      for (auto &arg : call.args()) {
        auto type = gutils->getDiffeType(arg, /*foreignFunction*/ !called ||
                                                  called->empty());
        if (type == DIFFE_TYPE::OUT_DIFF ||
            (called && type == DIFFE_TYPE::CONSTANT) ||
            !passesActiveNumber(arg))
          continue;
        IRBuilder<> Builder2(&call);
        getReverseBuilder(Builder2);
        std::string s;
        llvm::raw_string_ostream ss(s);
        ss << "No derivative available for the number in an argument of a call"
           << (called ? "" : " through a pointer")
           << ", which holds more than the number: " << *arg << " in " << call;
        EmitNoDerivativeError(ss.str(), call, gutils, Builder2);
        break;
      }
    }

    return recursivelyHandleSubfunction(
        call, called, subsequent_calls_may_write, overwritten_args,
        shadowReturnUsed, subretType, subretused);
  }
};

#endif // ENZYME_ADJOINT_GENERATOR_H
