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

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/InlineAsm.h"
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

/// Whether a value of type \p T is or contains a floating-point number.
bool hasNumber(Type *T) {
  if (auto ST = dyn_cast<StructType>(T))
    return any_of(ST->elements(), hasNumber);
  if (auto AT = dyn_cast<ArrayType>(T))
    return hasNumber(AT->getElementType());
  return T->isFPOrFPVectorTy();
}

/// Whether \p V is a table of functions, such as that of a class with virtual
/// methods, or such a function. Their addresses lead to no data. A struct with
/// functions can also have numbers, or lead to some.
bool isCode(const Value *V) {
  if (isa<Function>(V))
    return true;
  auto Table = dyn_cast<GlobalVariable>(V);
  if (!Table)
    return false;
  auto isClass = [](const GlobalVariable *GV) {
    for (const char *Prefix : {"_ZTV", "_ZTI", "_ZTS", "_ZTT", "??_7", "??_R"})
      if (startsWith(GV->getName(), Prefix))
        return true;
    return false;
  };
  if (isClass(Table))
    return true;
  bool Functions = false;
  SmallVector<const Constant *, 8> Todo = {Table};
  SmallPtrSet<const Constant *, 8> Seen;
  while (!Todo.empty()) {
    auto C = Todo.pop_back_val();
    if (!Seen.insert(C).second)
      continue;
    if (isa<Function>(C)) {
      Functions = true;
    } else if (auto GV = dyn_cast<GlobalVariable>(C)) {
      if (isClass(GV))
        continue;
      if (!GV->isConstant() || !GV->hasInitializer() ||
          hasNumber(GV->getValueType()))
        return false;
      auto Text = dyn_cast<ConstantDataArray>(GV->getInitializer());
      if (!Text || !Text->isCString())
        Todo.push_back(GV->getInitializer());
    } else {
      for (auto &Op : C->operands())
        Todo.push_back(cast<Constant>(Op));
    }
  }
  return Functions;
}

/// The function that \p Call names, and whether it calls through a pointer.
Function *calledFunction(CallBase &Call, bool &Pointer) {
  auto F = getFunctionFromCall(&Call);
  // The address of a function of the runtime is a constant.
  Pointer =
      !F && !Call.isInlineAsm() && !isa<Constant>(Call.getCalledOperand());
  return F;
}

/// The bit that stands for calls with \p Args arguments.
uint64_t arityBit(size_t Args) {
  return uint64_t(1) << std::min<size_t>(Args, 63);
}

/// The instructions that write to \p Slot, or can do so.
void writersOf(AllocaInst *Slot, SmallVectorImpl<Instruction *> &Writers) {
  SmallVector<Value *, 4> Todo = {Slot};
  SmallPtrSet<Value *, 8> Seen;
  while (!Todo.empty()) {
    auto Ptr = Todo.pop_back_val();
    if (!Seen.insert(Ptr).second)
      continue;
    for (User *U : Ptr->users()) {
      if (auto Store = dyn_cast<StoreInst>(U)) {
        if (Store->getPointerOperand() == Ptr)
          Writers.push_back(Store);
      } else if (auto Copy = dyn_cast<MemTransferInst>(U)) {
        if (Copy->getRawDest() == Ptr)
          Writers.push_back(Copy);
      } else if (isa<GetElementPtrInst, CastInst, PHINode, SelectInst>(U))
        Todo.push_back(U);
      else if (isa<AtomicRMWInst, AtomicCmpXchgInst>(U) ||
               (isa<CallBase>(U) && !isa<IntrinsicInst>(U)))
        Writers.push_back(cast<Instruction>(U));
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
  PointerArities = 0;
}

void ReturnedAddresses::addTargets(Constant *C) {
  // Without the list, the function is found in the module.
  if (!HasTargets)
    return;
  auto F = dyn_cast<Function>(C);
  if (!F) {
    if (!isa<GlobalValue>(C))
      for (auto &Op : C->operands())
        addTargets(cast<Constant>(Op));
    return;
  }
  Targets.push_back(F);
  // Forget what depends on the calls that can lead to it.
  const uint64_t Calls = F->isVarArg() ? ~uint64_t(0) : arityBit(F->arg_size());
  if (!(PointerArities & Calls))
    return;
  SmallVector<const Function *, 8> Old;
  for (auto Entry : *Known)
    if (Entry.second.PointerArities & Calls)
      Old.push_back(Entry.first);
  for (auto Caller : Old)
    Known->erase(Caller);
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
  Result.PointerArities = Pointer ? arityBit(Call.arg_size()) : 0;
  forEachTarget(Call, [&](Function &F) {
    auto Found = Known->find(&F);
    if (Found == Known->end())
      return;
    const Summary &S = Found->second;
    Result.Returns |= S.Returns && !Call.getType()->isVoidTy();
    Result.ReturnsGlobal |= S.ReturnsGlobal;
    Result.Stores |= S.Stores;
    Result.Loads |= S.Loads;
    Result.GetsArgument |= S.GetsArgument;
    Result.GetsGlobal |= S.GetsGlobal;
    Result.PointerArities |= S.PointerArities;
  });
  return Result;
}

uint8_t ReturnedAddresses::Flow::of(Value *V) {
  if (isa<Argument>(V))
    return FromArgument;
  auto C = dyn_cast<Constant>(V);
  if (!C)
    return Bits.lookup(V);
  if (isa<Function, ConstantData>(C))
    return 0;
  auto Found = Bits.find(C);
  if (Found != Bits.end())
    return Found->second;
  uint8_t Result = 0;
  if (isa<GlobalVariable>(C))
    Result = isCode(C) ? 0 : FromGlobal;
  else {
    for (auto &Op : C->operands())
      Result |= of(Op);
    if (auto CE = dyn_cast<ConstantExpr>(C))
      if (CE->getOpcode() == Instruction::PtrToInt)
        Result |= Address;
  }
  Bits[C] = Result;
  return Result;
}

uint8_t ReturnedAddresses::Flow::through(Instruction &I,
                                         ReturnedAddresses &Known) {
  auto operands = [&]() {
    uint8_t Result = 0;
    for (Value *Op : I.operands())
      if (!isa<BasicBlock, MetadataAsValue, InlineAsm>(Op))
        Result |= of(Op);
    return Result;
  };
  // These also stand for what they write to a slot.
  if (auto Store = dyn_cast<StoreInst>(&I))
    return of(Store->getValueOperand());
  if (auto Copy = dyn_cast<MemTransferInst>(&I))
    return of(Copy->getRawSource());
  if (auto Call = dyn_cast<CallBase>(&I)) {
    uint8_t Result = 0;
    for (Use &Arg : Call->args())
      if (!isa<MetadataAsValue>(Arg))
        Result |= of(Arg);
    if (isa<IntrinsicInst>(Call))
      return Call->getType()->isPointerTy() ? Result : 0;
    auto S = Known.summaryOf(*Call);
    return (Result & ~Copied) | (S.Returns ? Address : 0) |
           (S.ReturnsGlobal ? FromGlobal : 0);
  }
  auto &DL = I.getModule()->getDataLayout();
  const bool Integer = !hasPointer(I.getType());
  if (isa<AllocaInst>(I) || (Integer && !fitsAddress(I.getType(), DL)))
    return 0;
  if (auto Load = dyn_cast<LoadInst>(&I)) {
    // An optimization copies a pointer in memory as an integer. That is one
    // only if nothing is computed from it.
    auto *Ptr = Load->getPointerOperand();
    uint8_t Result = of(Ptr) & ~Copied;
    if ((Result & FromArgument) && !isa<AllocaInst>(getUnderlyingObject(Ptr)))
      Result |= FromField;
    if (Integer)
      Result |= I.getType()->isAggregateType() ? Address : Copied;
    return Result;
  }
  if (isa<AtomicRMWInst, AtomicCmpXchgInst>(I))
    return operands() | (Integer ? Copied : 0);
  if (auto GEP = dyn_cast<GetElementPtrInst>(&I))
    return of(GEP->getPointerOperand());
  if (auto Sel = dyn_cast<SelectInst>(&I))
    return of(Sel->getTrueValue()) | of(Sel->getFalseValue());
  if (isa<PHINode, FreezeInst, BitCastInst, ExtractValueInst, InsertValueInst,
          ExtractElementInst, InsertElementInst, ShuffleVectorInst>(I))
    return operands();
  if (isa<PtrToIntInst>(I))
    return operands() | Address;
  if (isa<CastInst, BinaryOperator>(I))
    return operands() & ~Copied;
  return 0;
}

ReturnedAddresses::Flow::Flow(Function &F, ReturnedAddresses &Known) {
  DenseMap<Instruction *, SmallVector<AllocaInst *, 1>> Slots;
  SetVector<Instruction *> Todo;
  for (Instruction &I : instructions(F))
    if (auto Slot = dyn_cast<AllocaInst>(&I)) {
      SmallVector<Instruction *, 8> Writers;
      writersOf(Slot, Writers);
      for (Instruction *Writer : Writers)
        Slots[Writer].push_back(Slot);
    }
  // Each value has a few bits, and gets each of them once.
  auto add = [&](Instruction *I, uint8_t New) {
    uint8_t &Old = Bits[I];
    if ((Old | New) == Old)
      return;
    Old |= New;
    for (User *U : I->users())
      if (auto Next = dyn_cast<Instruction>(U))
        Todo.insert(Next);
  };
  auto visit = [&](Instruction *I) {
    const uint8_t New = through(*I, Known);
    add(I, New);
    auto Found = Slots.find(I);
    if (Found != Slots.end())
      for (AllocaInst *Slot : Found->second)
        add(Slot, New);
  };
  for (BasicBlock *BB : ReversePostOrderTraversal<Function *>(&F))
    for (Instruction &I : *BB)
      visit(&I);
  while (!Todo.empty())
    visit(Todo.pop_back_val());
}

ReturnedAddresses::Summary ReturnedAddresses::summarize(Function &F) {
  Summary Result;
  auto &DL = F.getParent()->getDataLayout();
  Flow From(F, *this);
  auto isAddress = [&](Value *V) {
    if (hasPointer(V->getType()))
      return !isa<ConstantPointerNull>(V) && !isCode(getUnderlyingObject(V));
    return fitsAddress(V->getType(), DL) && From.isAddress(V);
  };
  auto isSlot = [](Value *Ptr) {
    return isa<AllocaInst>(getUnderlyingObject(Ptr));
  };
  for (Instruction &I : instructions(F)) {
    if (auto Ret = dyn_cast<ReturnInst>(&I)) {
      auto V = Ret->getReturnValue();
      if (V && isAddress(V)) {
        Result.Returns = true;
        Result.ReturnsGlobal |= From.of(V) & Flow::FromGlobal;
      }
    } else if (auto Load = dyn_cast<LoadInst>(&I)) {
      // Loading an address to return it or call a method does not read
      // any data through that address. Check the subsequent access.
      Result.Loads |= (From.of(Load->getPointerOperand()) & Flow::FromField) &&
                      (!hasPointer(Load->getType()) || hasNumber(Load->getType()));
    } else if (auto Store = dyn_cast<StoreInst>(&I)) {
      Result.Stores |= !isSlot(Store->getPointerOperand()) &&
                       isAddress(Store->getValueOperand());
    } else if (auto RMW = dyn_cast<AtomicRMWInst>(&I)) {
      Result.Stores |=
          !isSlot(RMW->getPointerOperand()) && isAddress(RMW->getValOperand());
    } else if (auto Swap = dyn_cast<AtomicCmpXchgInst>(&I)) {
      Result.Stores |= !isSlot(Swap->getPointerOperand()) &&
                       isAddress(Swap->getNewValOperand());
    } else if (auto Copy = dyn_cast<MemTransferInst>(&I)) {
      Result.Stores |= copiesAddress(*Copy);
      Result.Loads |= (From.of(Copy->getRawSource()) & Flow::FromField) != 0;
    } else if (auto Call = dyn_cast<CallBase>(&I)) {
      // A loaded pointer passed as data may be read in the callee.
      // Call->args() excludes the function pointer itself.
      if (Call->mayReadFromMemory())
        Result.Loads |= any_of(Call->args(), [&](Use &Arg) {
          return hasPointer(Arg->getType()) && (From.of(Arg) & Flow::FromField);
        });
      if (isa<IntrinsicInst>(Call))
        continue;
      bool Pointer;
      calledFunction(*Call, Pointer);
      auto S = summaryOf(*Call);
      Result.PointerArities |= S.PointerArities;
      Result.Loads |= S.Loads;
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
        Result.GetsArgument |= From.of(Arg) & Flow::FromArgument;
        Result.GetsGlobal |= From.of(Arg) & Flow::FromGlobal;
      }
    }
  }
  return Result;
}

bool ReturnedAddresses::loadsAddress(Function &F) {
  learn(F);
  return Known->lookup(&F).Loads;
}

void ReturnedAddresses::learn(Value &Root) {
  SetVector<Function *> Fresh;
  auto add = [&](Function &F) {
    if (!Known->count(&F))
      Fresh.insert(&F);
  };
  if (auto F = dyn_cast<Function>(&Root))
    add(*F);
  else
    forEachTarget(cast<CallBase>(Root), add);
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
  for (Function *F : Fresh) {
    Known->insert({F, Summary()});
    PointerArities |= Known->lookup(F).PointerArities;
  }
}

bool ReturnedAddresses::canBeConstant(const GradientUtils &gutils) {
  auto &DL = gutils.oldFunc->getParent()->getDataLayout();
  std::unique_ptr<Flow> Values;
  auto from = [&](Value *V) {
    if (!Values)
      Values = std::make_unique<Flow>(*gutils.oldFunc, *this);
    return Values->of(V);
  };
  auto isConstantAddress = [&](Value *V) {
    if (isa<ConstantPointerNull, UndefValue, ConstantInt>(V))
      return false;
    if (hasPointer(V->getType())) {
      if (isCode(getUnderlyingObject(V)))
        return false;
      // A constant struct with a function has a shadow, and counts as active.
      // The numbers that it leads to can still be constant.
      return gutils.isConstantValue(V) || (from(V) & Flow::FromGlobal);
    }
    // Most integers are sizes and indices.
    if (!fitsAddress(V->getType(), DL) || !gutils.isConstantValue(V))
      return false;
    return V->getType()->isAggregateType() ||
           gutils.TR.query(V)[{-1}] == BaseType::Pointer ||
           (from(V) & (Flow::Address | Flow::Copied));
  };
  SmallVector<CallBase *, 8> Calls;
  for (Instruction &I : instructions(*gutils.oldFunc)) {
    auto Call = dyn_cast<CallBase>(&I);
    if (!Call || isa<IntrinsicInst>(Call))
      continue;
    const bool ConstantResult = gutils.isConstantValue(Call);
    if (ConstantResult && gutils.isConstantInstruction(Call))
      continue;
    learn(*Call);
    Calls.push_back(Call);
  }
  for (CallBase *Call : Calls) {
    auto S = summaryOf(*Call);
    if (!S.Stores && (gutils.isConstantValue(Call) || !S.Returns))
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
