//===- ReturnedAddresses.cpp - Addresses from calls through pointers ------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the analysis that finds where a function that is called
// through a pointer can give its caller the address of constant memory.
//
//===----------------------------------------------------------------------===//

#include "ReturnedAddresses.h"

#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"

#include "GradientUtils.h"
#include "LibraryFuncs.h"
#include "Utils.h"

using namespace llvm;

namespace {
/// Whether a value of type \p T is or contains a pointer.
bool hasPointer(Type *T) {
  if (auto ST = dyn_cast<StructType>(T))
    return any_of(ST->elements(), hasPointer);
  if (auto AT = dyn_cast<ArrayType>(T))
    return hasPointer(AT->getElementType());
  return T->isPtrOrPtrVectorTy();
}

/// Whether a value of type \p T has integers that an address fits in.
bool fitsAddress(Type *T, const DataLayout &DL) {
  if (auto ST = dyn_cast<StructType>(T))
    return any_of(ST->elements(), [&](Type *E) { return fitsAddress(E, DL); });
  if (auto AT = dyn_cast<ArrayType>(T))
    return AT->getElementType()->isIntegerTy() &&
           DL.getTypeStoreSize(AT) >= DL.getPointerSize();
  return T->isIntOrIntVectorTy() &&
         DL.getTypeStoreSize(T) >= DL.getPointerSize();
}

/// Whether \p V is a table of functions, such as that of a class with virtual
/// methods, or such a function. Their addresses lead to no data.
bool isCode(const Value *V) {
  if (isa<Function>(V))
    return true;
  auto GV = dyn_cast<GlobalVariable>(V);
  if (!GV || !GV->isConstant())
    return false;
  if (!GV->hasInitializer())
    return startsWith(GV->getName(), "_ZTV") ||
           startsWith(GV->getName(), "_ZTI");
  SmallVector<const Constant *, 4> Todo = {GV->getInitializer()};
  while (!Todo.empty()) {
    auto C = Todo.pop_back_val();
    if (isa<Function>(C))
      return true;
    if (!isa<GlobalValue>(C))
      for (auto &Op : C->operands())
        Todo.push_back(cast<Constant>(Op));
  }
  return false;
}

/// The function that \p Call names, and whether it calls through a pointer.
Function *calledFunction(CallBase &Call, bool &Pointer) {
  auto F = getFunctionFromCall(&Call);
  // The address of a function of the runtime is a constant.
  Pointer =
      !F && !Call.isInlineAsm() && !isa<Constant>(Call.getCalledOperand());
  return F;
}

/// The values and the calls that write to \p Slot.
void writtenTo(AllocaInst *Slot, SmallVectorImpl<Value *> &Values) {
  SmallVector<Value *, 4> Todo = {Slot};
  SmallPtrSet<Value *, 8> Seen;
  while (!Todo.empty()) {
    auto Ptr = Todo.pop_back_val();
    if (!Seen.insert(Ptr).second)
      continue;
    for (User *U : Ptr->users()) {
      if (auto Store = dyn_cast<StoreInst>(U)) {
        if (Store->getPointerOperand() == Ptr)
          Values.push_back(Store->getValueOperand());
      } else if (auto Copy = dyn_cast<MemTransferInst>(U)) {
        if (Copy->getRawDest() == Ptr)
          Values.push_back(Copy->getRawSource());
      } else if (isa<CallBase>(U) && !isa<IntrinsicInst>(U))
        Values.push_back(U);
      else if (isa<GetElementPtrInst, CastInst, PHINode, SelectInst>(U))
        Todo.push_back(U);
    }
  }
}

/// Whether \p Copy can copy an address to memory that the caller can see.
bool copiesAddress(MemTransferInst &Copy) {
  auto To = getUnderlyingObject(Copy.getRawDest());
  if (isa<AllocaInst>(To))
    return false;
  for (auto Object : {To, getUnderlyingObject(Copy.getRawSource())}) {
    Type *T = nullptr;
    if (auto AI = dyn_cast<AllocaInst>(Object))
      T = AI->getAllocatedType();
    else if (auto GV = dyn_cast<GlobalVariable>(Object))
      T = GV->getValueType();
    // LLVM gives a slot of bytes to what it knows no type for.
    if (T && !hasPointer(T) &&
        !fitsAddress(T, Copy.getModule()->getDataLayout()))
      return false;
  }
  return true;
}
} // namespace

void ReturnedAddresses::clear() {
  Known->clear();
  Targets.clear();
  HasTargets = false;
}

void ReturnedAddresses::forEachTarget(CallBase &Call,
                                      function_ref<void(Function &)> Use) {
  bool Pointer;
  if (auto F = calledFunction(Call, Pointer)) {
    if (!F->empty())
      Use(*F);
    return;
  }
  if (!Pointer)
    return;
  if (!HasTargets) {
    HasTargets = true;
    for (Function &F : *Call.getModule())
      if (!F.empty() && F.hasAddressTaken())
        Targets.push_back(&F);
  }
  for (auto &Target : Targets)
    if (auto F = cast_or_null<Function>(static_cast<Value *>(Target)))
      if (!F->empty() && (F->arg_size() == Call.arg_size() || F->isVarArg()))
        Use(*F);
}

ReturnedAddresses::Summary ReturnedAddresses::summaryOf(CallBase &Call) {
  Summary Result;
  bool Pointer;
  calledFunction(Call, Pointer);
  Result.Returns = Pointer && hasPointer(Call.getType());
  forEachTarget(Call, [&](Function &F) {
    auto Found = Known->find(&F);
    if (Found == Known->end())
      return;
    const Summary &S = Found->second;
    Result.Returns |= S.Returns && !Call.getType()->isVoidTy();
    Result.ReturnsGlobal |= S.ReturnsGlobal;
    Result.Stores |= S.Stores;
    Result.GetsArgument |= S.GetsArgument;
    Result.GetsGlobal |= S.GetsGlobal;
  });
  return Result;
}

ReturnedAddresses::Origins ReturnedAddresses::origins(Value *V) {
  Origins Result;
  SmallVector<Value *, 8> Todo = {V};
  SmallPtrSet<Value *, 16> Seen;
  while (!Todo.empty()) {
    V = Todo.pop_back_val();
    if (!Seen.insert(V).second || isa<AllocaInst>(V))
      continue;
    if (isa<GlobalVariable>(V))
      Result.Global |= !isCode(V);
    else if (isa<Argument>(V))
      Result.Argument = true;
    else if (auto C = dyn_cast<Constant>(V)) {
      if (!isa<Function>(C))
        Todo.append(C->op_begin(), C->op_end());
    } else if (auto Load = dyn_cast<LoadInst>(V)) {
      Result.Address |= Load->getType()->isAggregateType();
      auto Ptr = Load->getPointerOperand();
      if (auto Slot = dyn_cast<AllocaInst>(getUnderlyingObject(Ptr)))
        writtenTo(Slot, Todo);
      else
        Todo.push_back(Ptr);
    } else if (auto Call = dyn_cast<CallBase>(V)) {
      if (isa<IntrinsicInst>(Call))
        continue;
      auto S = summaryOf(*Call);
      Result.Address |= S.Returns;
      Result.Global |= S.ReturnsGlobal;
      Todo.append(Call->arg_begin(), Call->arg_end());
    } else if (auto GEP = dyn_cast<GetElementPtrInst>(V))
      Todo.push_back(GEP->getPointerOperand());
    else if (auto Sel = dyn_cast<SelectInst>(V)) {
      Todo.push_back(Sel->getTrueValue());
      Todo.push_back(Sel->getFalseValue());
    } else if (isa<CastInst, PHINode, FreezeInst, BinaryOperator,
                   ExtractValueInst, InsertValueInst, ExtractElementInst,
                   InsertElementInst, ShuffleVectorInst>(V)) {
      Result.Address |= isa<PtrToIntInst>(V);
      auto I = cast<Instruction>(V);
      Todo.append(I->op_begin(), I->op_end());
    }
  }
  return Result;
}

ReturnedAddresses::Summary ReturnedAddresses::summarize(Function &F) {
  Summary Result;
  auto &DL = F.getParent()->getDataLayout();
  auto isAddress = [&](Value *V) {
    if (hasPointer(V->getType()))
      return !isa<ConstantPointerNull>(V) && !isCode(getUnderlyingObject(V));
    return fitsAddress(V->getType(), DL) && origins(V).Address;
  };
  auto isSlot = [](Value *Ptr) {
    return isa<AllocaInst>(getUnderlyingObject(Ptr));
  };
  for (Instruction &I : instructions(F)) {
    if (auto Ret = dyn_cast<ReturnInst>(&I)) {
      auto V = Ret->getReturnValue();
      if (V && isAddress(V)) {
        Result.Returns = true;
        Result.ReturnsGlobal |= origins(V).Global;
      }
    } else if (auto Store = dyn_cast<StoreInst>(&I)) {
      Result.Stores |= !isSlot(Store->getPointerOperand()) &&
                       isAddress(Store->getValueOperand());
    } else if (auto Copy = dyn_cast<MemTransferInst>(&I)) {
      Result.Stores |= copiesAddress(*Copy);
    } else if (auto Call = dyn_cast<CallBase>(&I)) {
      if (isa<IntrinsicInst>(Call))
        continue;
      bool Pointer;
      calledFunction(*Call, Pointer);
      auto S = summaryOf(*Call);
      Result.Stores |= S.Stores && any_of(Call->args(), [&](Use &Arg) {
                         return hasPointer(Arg->getType()) && !isSlot(Arg);
                       });
      if (!S.Returns && !S.Stores)
        continue;
      Result.GetsGlobal |= S.GetsGlobal;
      if (!Pointer && !S.GetsArgument)
        continue;
      for (Use &Arg : Call->args()) {
        if (!hasPointer(Arg->getType()) && !fitsAddress(Arg->getType(), DL))
          continue;
        auto From = origins(Arg);
        Result.GetsArgument |= From.Argument;
        Result.GetsGlobal |= From.Global;
      }
    }
  }
  return Result;
}

void ReturnedAddresses::learn(CallBase &Call) {
  SetVector<Function *> Fresh;
  auto add = [&](Function &F) {
    if (!Known->count(&F))
      Fresh.insert(&F);
  };
  forEachTarget(Call, add);
  for (size_t i = 0; i < Fresh.size(); i++)
    for (Instruction &I : instructions(*Fresh[i]))
      if (auto CB = dyn_cast<CallBase>(&I))
        forEachTarget(*CB, add);
  // What a function does depends on those it calls, which can call it again.
  for (bool Changed = true; Changed;) {
    Changed = false;
    for (Function *F : reverse(Fresh)) {
      auto S = summarize(*F);
      if (S != Known->lookup(F)) {
        (*Known)[F] = S;
        Changed = true;
      }
    }
  }
  for (Function *F : Fresh)
    Known->insert({F, Summary()});
}

bool ReturnedAddresses::canBeConstant(const GradientUtils &gutils) {
  auto &DL = gutils.oldFunc->getParent()->getDataLayout();
  auto isConstantAddress = [&](Value *V) {
    if (!gutils.isConstantValue(V) || isa<ConstantPointerNull, UndefValue>(V))
      return false;
    if (hasPointer(V->getType()))
      return !isCode(getUnderlyingObject(V));
    // Most integers are sizes and indices.
    return fitsAddress(V->getType(), DL) && !isa<ConstantInt>(V) &&
           (V->getType()->isAggregateType() ||
            gutils.TR.query(V)[{-1}] == BaseType::Pointer ||
            origins(V).Address);
  };
  for (Instruction &I : instructions(*gutils.oldFunc)) {
    auto Call = dyn_cast<CallBase>(&I);
    if (!Call || isa<IntrinsicInst>(Call))
      continue;
    const bool ConstantResult = gutils.isConstantValue(Call);
    if (ConstantResult && gutils.isConstantInstruction(Call))
      continue;
    learn(*Call);
    auto S = summaryOf(*Call);
    if (!S.Stores && (ConstantResult || !S.Returns))
      continue;
    if (S.GetsGlobal)
      return true;
    bool Pointer;
    calledFunction(*Call, Pointer);
    if ((Pointer || S.GetsArgument) && any_of(Call->args(), isConstantAddress))
      return true;
  }
  return false;
}
