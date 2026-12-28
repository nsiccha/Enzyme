//===- VTableShadows.cpp - Shadow vtables of inactive C++ objects ---------===//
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
// See VTableShadows.h.
//
//===----------------------------------------------------------------------===//

#include "VTableShadows.h"

#if LLVM_VERSION_MAJOR >= 16
#include "llvm/TargetParser/Triple.h"
#else
#include "llvm/ADT/Triple.h"
#endif
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PatternMatch.h"

#include "ActivityAnalysis.h"
#include "FunctionUtils.h"
#include "GradientUtils.h"
#include "LibraryFuncs.h"
#include "TypeAnalysis/TypeAnalysis.h"
#include "Utils.h"

using namespace llvm;
using namespace llvm::PatternMatch;

namespace {
/// The virtual methods of the standard exception classes, in vtable order. The
/// stream classes have the first two.
enum class VirtualMethod : unsigned {
  Destructor = 0,
  DeletingDestructor = 1,
  What = 2,
};
} // namespace

/// Return whether the module's C++ code follows the ABI assumed here.
static bool hasKnownVTableABI(const Module &M) {
#if LLVM_VERSION_MAJOR < 17
  if (M.getContext().supportsTypedPointers())
    return false;
#endif
  Triple TT(M.getTargetTriple());
  // Microsoft's ABI has other vtables, Fuchsia's holds relative offsets, and a
  // destructor returns `this` on 32-bit ARM and on WebAssembly.
  return !TT.isWindowsMSVCEnvironment() && !TT.isOSFuchsia() && !TT.isARM() &&
         !TT.isThumb() && !TT.isWasm();
}

/// Return a function with the signature of the given virtual method, which
/// calls that method of the object it is given and declares the call inactive.
static Function *getInactiveVirtualMethod(Module &M, VirtualMethod Method) {
  StringRef Name;
  switch (Method) {
  case VirtualMethod::Destructor:
    Name = "__enzyme_inactive_virtual_destructor";
    break;
  case VirtualMethod::DeletingDestructor:
    Name = "__enzyme_inactive_virtual_deleting_destructor";
    break;
  case VirtualMethod::What:
    Name = "__enzyme_inactive_virtual_what";
    break;
  }
  if (auto F = M.getFunction(Name))
    return F;

  auto &C = M.getContext();
  auto &DL = M.getDataLayout();
  Type *Ptr = getInt8PtrTy(C);
  Type *Void = Type::getVoidTy(C);
  Type *Int = DL.getIntPtrType(C);
  bool IsWhat = Method == VirtualMethod::What;

  auto FT = FunctionType::get(IsWhat ? Ptr : Void, {Ptr}, /*isVarArg*/ false);
  auto F = Function::Create(FT, Function::InternalLinkage, Name, M);
  F->addFnAttr(Attribute::NoUnwind);
  F->addParamAttr(0, Attribute::NonNull);
  Value *This = F->getArg(0);
  This->setName("this");

  IRBuilder<> B(BasicBlock::Create(C, "entry", F));
  Value *VTable = B.CreateLoad(Ptr, This, "vtable");
  // The deleting destructor would free the object, whose memory the derivative
  // may still need. Call the other destructor, and free the object here, where
  // Enzyme sees it.
  unsigned Slot = IsWhat ? (unsigned)VirtualMethod::What
                         : (unsigned)VirtualMethod::Destructor;
  Value *Callee = B.CreateLoad(
      Ptr, B.CreateConstInBoundsGEP1_64(Ptr, VTable, Slot), "method");
  Value *Complete = nullptr;
  if (Method == VirtualMethod::DeletingDestructor) {
    // The distance to the start of the complete object is two slots before the
    // address point. It is zero unless This is a later base of the object.
    Value *ToTop = B.CreateLoad(
        Int, B.CreateConstInBoundsGEP1_64(Int, VTable, -2), "offset.to.top");
    Complete = B.CreateInBoundsGEP(Type::getInt8Ty(C), This, ToTop, "object");
  }
  auto Call = B.CreateCall(FT, Callee, {This});
  Call->addFnAttr(Attribute::NoUnwind);
  Call->addFnAttr(Attribute::NoFree);
  Call->addFnAttr(Attribute::get(C, "enzyme_inactive"));
  Call->addFnAttr(Attribute::get(C, "enzyme_no_escaping_allocation"));
  // With a known type the shadow of the text is the text, not a null pointer.
  if (IsWhat)
    Call->addRetAttr(
        Attribute::get(C, "enzyme_type", "{[-1]:Pointer, [-1,-1]:Integer}"));
  if (Complete) {
    auto Delete =
        B.CreateCall(M.getOrInsertFunction("_ZdlPv", Void, Ptr), {Complete});
    Delete->addFnAttr(Attribute::NoUnwind);
  }
  if (IsWhat)
    B.CreateRet(Call);
  else
    B.CreateRetVoid();
  return F;
}

std::string getShadowPurpose(DerivativeMode mode, unsigned width,
                             bool runtimeActivity) {
  std::string Name;
  switch (mode) {
  case DerivativeMode::ForwardMode:
    Name = "forward";
    break;
  case DerivativeMode::ForwardModeError:
    Name = "forwarderror";
    break;
  // The augmented pass of split forward mode is that of reverse mode, and both
  // of its passes use the same shadows.
  case DerivativeMode::ForwardModeSplit:
  case DerivativeMode::ReverseModePrimal:
  case DerivativeMode::ReverseModeGradient:
  case DerivativeMode::ReverseModeCombined:
    Name = "reverse";
    break;
  }
  if (width > 1)
    Name += std::to_string(width);
  if (runtimeActivity)
    Name += "_checked";
  return Name;
}

bool hasShadowFromProgram(const GlobalVariable &GV) {
  return GV.getMetadata("enzyme_shadow") &&
         !GV.getMetadata("enzyme_shadow_purpose");
}

/// Return a constant with the addresses that Table holds as distances from
/// itself, or null if it holds anything else.
static GlobalVariable *getAddressTable(GlobalVariable &Table, Type *Ptr) {
  if (!Table.isConstant() || !Table.hasDefinitiveInitializer())
    return nullptr;
  auto Distances = dyn_cast<ConstantArray>(Table.getInitializer());
  if (!Distances || !Distances->getType()->getElementType()->isIntegerTy(32))
    return nullptr;
  SmallVector<Constant *, 8> Addresses;
  for (auto &Distance : Distances->operands()) {
    Value *Address;
    if (!match(Distance.get(), m_Trunc(m_Sub(m_PtrToInt(m_Value(Address)),
                                             m_PtrToInt(m_Specific(&Table))))))
      return nullptr;
    Addresses.push_back(ConstantExpr::getPointerBitCastOrAddrSpaceCast(
        cast<Constant>(Address), Ptr));
  }
  auto AT = ArrayType::get(Ptr, Addresses.size());
  auto GV = new GlobalVariable(*Table.getParent(), AT, /*isConstant*/ true,
                               GlobalValue::PrivateLinkage,
                               ConstantArray::get(AT, Addresses),
                               Table.getName() + ".addresses", &Table);
  GV->setUnnamedAddr(GlobalValue::UnnamedAddr::Global);
  return GV;
}

bool expandRelativeTables(Module &M) {
  SmallVector<CallInst *, 4> Loads;
  for (Function &F : M)
    if (F.getIntrinsicID() == Intrinsic::load_relative)
      for (User *U : F.users())
        if (auto CI = dyn_cast<CallInst>(U))
          Loads.push_back(CI);
  bool changed = false;
  SmallDenseMap<GlobalVariable *, GlobalVariable *> Tables;
  for (CallInst *CI : Loads) {
    auto Table =
        dyn_cast<GlobalVariable>(CI->getArgOperand(0)->stripPointerCasts());
    if (!Table)
      continue;
    auto Found = Tables.find(Table);
    if (Found == Tables.end())
      Found =
          Tables.insert({Table, getAddressTable(*Table, CI->getType())}).first;
    GlobalVariable *Addresses = Found->second;
    if (!Addresses)
      continue;
    // The offset is in bytes, and each distance has four of them.
    IRBuilder<> B(CI);
    Value *Offset = CI->getArgOperand(1), *Index;
    if (!match(Offset, m_Shl(m_Value(Index), m_SpecificInt(2))))
      Index = B.CreateAShr(Offset, 2, "", /*isExact*/ true);
    Value *Slot =
        B.CreateInBoundsGEP(Addresses->getValueType(), Addresses,
                            {ConstantInt::get(Index->getType(), 0), Index});
    auto Load = B.CreateLoad(CI->getType(), Slot);
    Load->takeName(CI);
    CI->replaceAllUsesWith(Load);
    CI->eraseFromParent();
    changed = true;
  }
  for (auto &Pair : Tables)
    if (Pair.second && Pair.first->use_empty() && Pair.first->hasLocalLinkage())
      Pair.first->eraseFromParent();
  return changed;
}

/// Return a shadow vtable with the given number of slots before its address
/// point, and the derivatives of the first NumMethods virtual methods after it.
static GlobalVariable *
getInactiveShadowVTable(Module &M, StringRef VTable, unsigned Prefix,
                        unsigned NumMethods,
                        const ShadowFunctionOptions &options) {
  std::string Name =
      (VTable + "_shadow_" +
       getShadowPurpose(options.mode, options.width, options.runtimeActivity))
          .str();
  if (auto GV = M.getNamedGlobal(Name))
    return GV;
  auto Ptr = cast<PointerType>(getInt8PtrTy(M.getContext()));
  SmallVector<Constant *, 5> Slots(Prefix, ConstantPointerNull::get(Ptr));
  for (unsigned i = 0; i < NumMethods; i++)
    Slots.push_back(GradientUtils::GetOrCreateShadowFunction(
        options.context, options.Logic, options.TLI, options.TA,
        getInactiveVirtualMethod(M, (VirtualMethod)i), options.mode,
        options.runtimeActivity, options.strongZero, options.width,
        options.AtomicAdd));
  auto AT = ArrayType::get(Ptr, Slots.size());
  return new GlobalVariable(M, AT, /*isConstant*/ true,
                            GlobalValue::InternalLinkage,
                            ConstantArray::get(AT, Slots), Name);
}

/// Return how many vtable pointers a constructor of the stream class, whose
/// name Demangled starts with, stores into the shadow: one at its start, and in
/// a class that both reads and writes one more, in its std::ostream base.
/// Return zero if it is no such class.
static unsigned getNumStreamVTablePointers(StringRef Demangled) {
  if (!Demangled.consume_front("std::"))
    return 0;
  for (StringRef Namespace : {"__cxx11::", "__1::", "__u::"})
    if (Demangled.consume_front(Namespace))
      break;
  static const std::pair<StringRef, unsigned> Classes[] = {
      {"basic_stringstream", 2},
      {"basic_fstream", 2},
      {"basic_iostream", 2},
      {"iostream", 2},
      {"basic_ostringstream", 1},
      {"basic_istringstream", 1},
      {"basic_ofstream", 1},
      {"basic_ifstream", 1},
      {"basic_ostream", 1},
      {"basic_istream", 1},
      {"ostream", 1},
      {"istream", 1}};
  for (auto &[Class, Number] : Classes) {
    StringRef Rest = Demangled;
    if (Rest.consume_front(Class) &&
        (startsWith(Rest, "<") || startsWith(Rest, "::")))
      return Number;
  }
  return 0;
}

/// Return whether Name is the Itanium mangling of a constructor, or of a
/// destructor other than the deleting one, which frees the object.
static bool isConstructorOrDestructor(StringRef Name, bool &IsConstructor) {
  if (!startsWith(Name, "_ZN"))
    return false;
  // The parsed name retains views into the input until the last query.
  const std::string Mangled = Name.str();
  ItaniumPartialDemangler Demangler;
  if (Demangler.partialDemangle(Mangled.c_str()) || !Demangler.isCtorOrDtor())
    return false;
  char *Base = Demangler.getFunctionBaseName(nullptr, nullptr);
  if (!Base)
    return false;
  IsConstructor = Base[0] != '~';
  std::free(Base);
  return IsConstructor || !Name.contains("D0E");
}

SmallVector<ShadowVTablePointer, 2>
getStdShadowVTablePointers(const CallBase &call,
                           const ShadowFunctionOptions &options) {
  auto F = getFunctionFromCall(&call);
  if (!F || !startsWith(F->getName(), "_ZNS") || call.arg_size() == 0)
    return {};
  Module &M = *F->getParent();
  bool IsConstructor = false;
  if (!hasKnownVTableABI(M) ||
      !isConstructorOrDestructor(F->getName(), IsConstructor) || !IsConstructor)
    return {};

  std::string Demangled = llvm::demangle(F->getName().str());
  StringRef Class(Demangled);
  unsigned Pointers = 1, Methods = 2;
  if (consumeStdExceptionClass(Class))
    Methods = 3;
  else if (!(Pointers = getNumStreamVTablePointers(Demangled)))
    return {};

  // The slots before the address point are the distance to a virtual base
  // (streams), the distance to the complete object, and the type information.
  const unsigned Prefix = 3;
  auto GV = getInactiveShadowVTable(M,
                                    Methods == 3 ? "__enzyme_inactive_exception"
                                                 : "__enzyme_inactive_stream",
                                    Prefix, Methods, options);
  auto Ptr = getInt8PtrTy(M.getContext());
  Constant *AddressPoint = ConstantExpr::getInBoundsGetElementPtr(
      Ptr, (Constant *)GV,
      (Constant *)ConstantInt::get(Type::getInt64Ty(M.getContext()), Prefix));

  SmallVector<ShadowVTablePointer, 2> Result;
  // std::istream, the first base, holds its vtable pointer and a count.
  for (unsigned i = 0; i < Pointers; i++)
    Result.push_back(
        {2 * i * M.getDataLayout().getPointerSize(), AddressPoint});
  return Result;
}

/// Whether vtable is the vtable of a standard exception class, which this
/// module only declares.
static bool isStdExceptionVTable(const GlobalVariable &vtable) {
  if (vtable.hasInitializer() || !startsWith(vtable.getName(), "_ZTV"))
    return false;
  const Module &M = *vtable.getParent();
  if (!hasKnownVTableABI(M) || vtable.getAddressSpace() != 0)
    return false;
  std::string Demangled = llvm::demangle(vtable.getName().str());
  StringRef Class(Demangled);
  if (!Class.consume_front("vtable for ") || !consumeStdExceptionClass(Class) ||
      !Class.empty())
    return false;
  // The distance to the complete object, the type information, two destructors
  // and what().
  auto &DL = M.getDataLayout();
  return vtable.getValueType()->isSized() &&
         DL.getTypeAllocSize(vtable.getValueType()) == 5 * DL.getPointerSize();
}

Constant *getStdExceptionShadowVTable(GlobalVariable &vtable,
                                      const ShadowFunctionOptions &options) {
  if (!isStdExceptionVTable(vtable))
    return nullptr;
  return getInactiveShadowVTable(*vtable.getParent(), vtable.getName(),
                                 /*Prefix*/ 2, /*NumMethods*/ 3, options);
}

GlobalVariable *getUnknownFunctionTable(Value *Callee, bool &Certain) {
  // Addresses, with the number of loads that lead from each to the function.
  SmallVector<std::pair<Value *, unsigned>, 4> Todo = {{Callee, 0}};
  SmallDenseSet<std::pair<Value *, unsigned>, 8> Seen;
  GlobalVariable *Unknown = nullptr;
  Certain = true;
  while (!Todo.empty()) {
    auto Next = Todo.pop_back_val();
    Value *V = getBaseObject(Next.first);
    const unsigned Loads = Next.second;
    if (!Seen.insert({V, Loads}).second)
      continue;
    if (auto PN = dyn_cast<PHINode>(V)) {
      for (Value *From : PN->incoming_values())
        Todo.push_back({From, Loads});
      continue;
    }
    if (auto SI = dyn_cast<SelectInst>(V)) {
      Todo.push_back({SI->getTrueValue(), Loads});
      Todo.push_back({SI->getFalseValue(), Loads});
      continue;
    }
    // A list or a tree can lead to the function through any number of loads.
    if (auto LI = dyn_cast<LoadInst>(V); LI && Loads < 4) {
      Todo.push_back({LI->getPointerOperand(), Loads + 1});
      continue;
    }
    auto GV = dyn_cast<GlobalVariable>(V);
    if (!GV || Loads == 0 || !GV->isConstant() || hasShadowFromProgram(*GV)) {
      Certain = false;
      continue;
    }
    if (!GV->hasInitializer()) {
      if (isStdExceptionVTable(*GV))
        Certain = false;
      else
        Unknown = GV;
      continue;
    }
    if (Loads == 1) {
      Certain = false;
      continue;
    }
    // The table holds the addresses of others.
    SmallVector<Constant *, 4> Parts = {GV->getInitializer()};
    SmallPtrSet<Constant *, 8> SeenParts;
    while (!Parts.empty()) {
      auto C = Parts.pop_back_val();
      if (!SeenParts.insert(C).second)
        continue;
      if (isa<GlobalVariable>(C))
        Todo.push_back({C, Loads - 1});
      else if (!isa<GlobalValue>(C))
        for (Value *Part : C->operands())
          Parts.push_back(cast<Constant>(Part));
    }
  }
  Certain &= Unknown != nullptr;
  return Unknown;
}

namespace {
/// What a function does with the memory an argument points to.
struct VTableStores {
  /// The constants it may store at the start of the memory, if it is a vtable
  /// pointer.
  SmallSetVector<Constant *, 2> Pointers;
  /// Whether it stores one of them whenever it returns.
  bool Always = false;
  /// Whether it may free the memory, or keep the pointer where this analysis
  /// loses it.
  bool MayFree = false;
  /// Whether it returns the argument.
  bool Returned = false;
};
} // namespace

/// Return the global variable that C points into if that is a vtable.
static GlobalVariable *getVTable(Constant *C) {
  if (!C->getType()->isPointerTy())
    return nullptr;
  auto GV = dyn_cast<GlobalVariable>(getBaseObject(C));
  return GV && GV->isConstant() && startsWith(GV->getName(), "_ZTV") ? GV
                                                                     : nullptr;
}

/// Collect into Result what F does with its argument argNo. Active holds the
/// calls this one is nested in.
static void
collectVTableStores(Function &F, unsigned argNo, const TargetLibraryInfo &TLI,
                    SmallVectorImpl<std::pair<Function *, unsigned>> &Active,
                    VTableStores &Result) {
  if (F.empty() || F.isVarArg() || argNo >= F.arg_size() ||
      llvm::is_contained(Active, std::make_pair(&F, argNo))) {
    Result.MayFree = true;
    return;
  }
  Active.emplace_back(&F, argNo);

  // The blocks that run whenever F returns.
  SmallPtrSet<BasicBlock *, 4> Certain;
  for (BasicBlock *BB = &F.getEntryBlock(); BB && Certain.insert(BB).second;) {
    // If an invoked call unwinds, F may return without reaching what follows.
    auto II = dyn_cast<InvokeInst>(BB->getTerminator());
    if (II)
      BB = II->doesNotThrow() ? II->getNormalDest() : nullptr;
    else
      BB = BB->getSingleSuccessor();
  }

  // The values equal to the argument.
  SmallSetVector<Value *, 8> Same;
  Same.insert(F.getArg(argNo));
  for (size_t i = 0; i < Same.size() && !Result.MayFree; i++) {
    Value *V = Same[i];
    for (Use &U : V->uses()) {
      auto I = cast<Instruction>(U.getUser());
      if (isa<ICmpInst>(I) || isa<LoadInst>(I))
        continue;
      // Only a definite alias proves the argument is safe to read. A phi,
      // select or conditional return may point elsewhere, even when the
      // store through it is unconditional. Give up on such uses below.
      if (isa<ReturnInst>(I) && Certain.count(I->getParent())) {
        Result.Returned = true;
        continue;
      }
      if (isa<BitCastInst>(I)) {
        Same.insert(I);
        continue;
      }
      if (auto GEP = dyn_cast<GetElementPtrInst>(I)) {
        // A pointer to another member cannot free the object.
        if (GEP->hasAllZeroIndices())
          Same.insert(I);
        continue;
      }
      if (auto SI = dyn_cast<StoreInst>(I)) {
        if (U.getOperandNo() == StoreInst::getPointerOperandIndex()) {
          auto C = dyn_cast<Constant>(SI->getValueOperand());
          if (C && getVTable(C)) {
            Result.Pointers.insert(C);
            Result.Always |= Certain.count(SI->getParent()) != 0;
          }
          continue;
        }
        // Without optimization, an argument lives in a stack slot.
        auto Slot = dyn_cast<AllocaInst>(SI->getPointerOperand());
        if (Slot && llvm::all_of(Slot->users(), [&](User *SU) {
              if (auto L = dyn_cast<LoadInst>(SU))
                return L->getType() == V->getType();
              return SU == SI || isa<DbgInfoIntrinsic>(SU) ||
                     cast<Instruction>(SU)->isLifetimeStartOrEnd();
            })) {
          for (User *SU : Slot->users())
            if (isa<LoadInst>(SU))
              Same.insert(SU);
          continue;
        }
        Result.MayFree = true;
        break;
      }
      if (auto CB = dyn_cast<CallBase>(I)) {
        if (isa<DbgInfoIntrinsic>(CB) || CB->isLifetimeStartOrEnd())
          continue;
        auto Callee = getFunctionFromCall(CB);
        if (!CB->isArgOperand(&U) || !Callee ||
            (isa<InvokeInst>(CB) && !CB->doesNotThrow())) {
          Result.MayFree = true;
          break;
        }
        if (!Callee->empty()) {
          VTableStores Inner;
          collectVTableStores(*Callee, CB->getArgOperandNo(&U), TLI, Active,
                              Inner);
          Result.MayFree |= Inner.MayFree;
          Result.Pointers.insert(Inner.Pointers.begin(), Inner.Pointers.end());
          Result.Always |= Inner.Always && Certain.count(CB->getParent()) != 0;
          if (Inner.Returned)
            Same.insert(CB);
        } else {
          bool IsConstructor;
          if (!CB->hasFnAttr(Attribute::NoFree) &&
              !isConstructorOrDestructor(Callee->getName(), IsConstructor))
            Result.MayFree = true;
        }
        if (Result.MayFree)
          break;
        continue;
      }
      Result.MayFree = true;
      break;
    }
  }
  Active.pop_back();
}

/// Return whether Enzyme should find a derivative of every function that F
/// calls, which it needs to create the shadow of a vtable with F in it.
static bool hasKnownDerivative(Function &F, TargetLibraryInfo &TLI,
                               SmallPtrSetImpl<Function *> &Seen) {
  SmallVector<Function *, 4> Todo = {&F};
  while (!Todo.empty()) {
    Function *Cur = Todo.pop_back_val();
    if (!Seen.insert(Cur).second || hasMetadata(Cur, "enzyme_gradient") ||
        hasMetadata(Cur, "enzyme_derivative"))
      continue;
    if (Cur->empty())
      return false;
    auto Unreachable = getGuaranteedUnreachable(Cur);
    for (auto &BB : *Cur) {
      if (Unreachable.count(&BB))
        continue;
      for (auto &I : BB) {
        auto CB = dyn_cast<CallBase>(&I);
        // Enzyme takes the derivative of an indirect callee from its shadow.
        if (!CB || isa<IntrinsicInst>(CB) || isInactiveCall(*CB) ||
            CB->isIndirectCall())
          continue;
        auto Callee = getFunctionFromCall(CB);
        if (!Callee)
          return false;
        StringRef Name = getFuncName(Callee);
        if (isAllocationFunction(Name, TLI) ||
            isDeallocationFunction(Name, TLI) || isMemFreeLibMFunction(Name))
          continue;
        Todo.push_back(Callee);
      }
    }
  }
  return true;
}

/// Return whether Enzyme should be able to create the shadow of vtable.
static bool canCreateShadow(GlobalVariable &vtable, TargetLibraryInfo &TLI) {
  if (hasMetadata(&vtable, "enzyme_shadow"))
    return true;
  if (!vtable.hasInitializer())
    return false;
  SmallPtrSet<Function *, 4> Seen;
  SmallVector<Constant *, 4> Todo = {vtable.getInitializer()};
  while (!Todo.empty()) {
    Constant *C = Todo.pop_back_val();
    if (isa<ConstantAggregate>(C)) {
      for (Use &U : C->operands())
        Todo.push_back(cast<Constant>(U.get()));
      continue;
    }
    if (!C->getType()->isPointerTy())
      continue;
    auto F = dyn_cast<Function>(C->stripPointerCastsAndAliases());
    if (F && !hasKnownDerivative(*F, TLI, Seen))
      return false;
  }
  return true;
}

SmallSetVector<Constant *, 2> getStoredVTablePointers(const CallBase &call,
                                                      unsigned argNo,
                                                      TargetLibraryInfo &TLI) {
  auto F = getFunctionFromCall(&call);
  if (!F || F->empty() || !hasKnownVTableABI(*F->getParent()))
    return {};
  VTableStores Stores;
  SmallVector<std::pair<Function *, unsigned>, 4> Active;
  collectVTableStores(*F, argNo, TLI, Active, Stores);
  if (!Stores.Always || Stores.MayFree)
    return {};
  Stores.Pointers.remove_if(
      [&](Constant *C) { return !canCreateShadow(*getVTable(C), TLI); });
  return Stores.Pointers;
}
