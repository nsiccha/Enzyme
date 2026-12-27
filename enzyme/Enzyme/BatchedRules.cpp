//===- BatchedRules.cpp - Custom rules called once per shadow -------------===//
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
//
// See BatchedRules.h.
//
//===----------------------------------------------------------------------===//

#include <llvm/Config/llvm-config.h>

#if LLVM_VERSION_MAJOR >= 16
#define private public
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Transforms/Utils/ScalarEvolutionExpander.h"
#undef private
#else
#include "SCEV/ScalarEvolution.h"
#include "SCEV/ScalarEvolutionExpander.h"
#endif

#include "BatchedRules.h"

#include <map>
#include <numeric>
#include <optional>
#include <set>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SCCIterator.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/Analysis/CaptureTracking.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/MemoryLocation.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Analysis/VectorUtils.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/GetElementPtrTypeIterator.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Support/KnownBits.h"
#include "llvm/Support/SaveAndRestore.h"
#include "llvm/Transforms/Scalar/EarlyCSE.h"
#include "llvm/Transforms/Scalar/GVN.h"
#include "llvm/Transforms/Scalar/IndVarSimplify.h"
#include "llvm/Transforms/Scalar/JumpThreading.h"
#include "llvm/Transforms/Scalar/LICM.h"
#include "llvm/Transforms/Scalar/LoopIdiomRecognize.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"
#include "llvm/Transforms/Scalar/LoopRotation.h"
#include "llvm/Transforms/Scalar/SROA.h"
#include "llvm/Transforms/Scalar/SimplifyCFG.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"

#include "EnzymeLogic.h"
#include "FunctionUtils.h"
#include "GradientUtils.h"
#include "LibraryFuncs.h"
#include "Utils.h"

using namespace llvm;

// LLVM 24 calls setPRE setScalarPRE. The overload that takes an int is chosen
// where the new name exists.
template <typename Options>
static auto withoutScalarPRE(Options &O, int)
    -> decltype(O.setScalarPRE(false)) {
  return O.setScalarPRE(false);
}
template <typename Options>
static auto withoutScalarPRE(Options &O, long) -> decltype(O.setPRE(false)) {
  return O.setPRE(false);
}
static GVNPass gvnWithoutPRE() {
  GVNOptions Options;
  Options.setLoadPRE(false);
  return GVNPass(withoutScalarPRE(Options, 0));
}
using namespace llvm::PatternMatch;

Function *registeredRule(const Function &F, StringRef Kind) {
  auto MD = dyn_cast_or_null<MDTuple>(F.getMetadata(Kind));
  if (!MD || MD->getNumOperands() != 1)
    return nullptr;
  auto CMD = dyn_cast_or_null<ConstantAsMetadata>(MD->getOperand(0));
  return CMD ? dyn_cast<Function>(CMD->getValue()->stripPointerCasts())
             : nullptr;
}

std::string ruleKind(const Function &F, StringRef Kind, unsigned Width) {
  if (Width > 1) {
    std::string Own = (Kind + "_" + Twine(Width)).str();
    if (F.getMetadata(Own))
      return Own;
  }
  return Kind.str();
}

SmallVector<unsigned, 2> ruleWidths(const Function &F, StringRef Kind) {
  SmallVector<unsigned, 2> Widths;
  SmallVector<std::pair<unsigned, MDNode *>, 4> MDs;
  F.getAllMetadata(MDs);
  SmallVector<StringRef, 32> Names;
  F.getContext().getMDKindNames(Names);
  for (auto &MD : MDs) {
    StringRef Name = Names[MD.first];
    unsigned Of;
    if (Name.consume_front(Kind) && Name.consume_front("_") &&
        !Name.getAsInteger(10, Of))
      Widths.push_back(Of);
  }
  llvm::sort(Widths);
  return Widths;
}

std::string ruleOnlyForWidths(const Function &F, StringRef Kind,
                              unsigned Width) {
  if (ruleKind(F, Kind, Width) != Kind || registeredRule(F, Kind))
    return "";
  auto Widths = ruleWidths(F, Kind);
  std::string Res;
  for (unsigned i = 0; i < Widths.size(); i++) {
    if (i)
      Res += i + 1 == Widths.size() ? " and " : ", ";
    Res += std::to_string(Widths[i]);
  }
  return Res;
}

SmallVector<Attribute, 2> getPassingAttributes(const AttributeList &AL,
                                               unsigned i) {
  SmallVector<Attribute, 2> attrs;
  for (auto kind :
       {Attribute::ByVal, Attribute::ByRef, Attribute::InReg, Attribute::ZExt,
        Attribute::SExt, Attribute::Nest, Attribute::SwiftSelf,
        Attribute::SwiftAsync, Attribute::SwiftError})
    if (AL.hasParamAttr(i, kind))
      attrs.push_back(AL.getParamAttr(i, kind));
  if ((AL.hasParamAttr(i, Attribute::ByVal) ||
       AL.hasParamAttr(i, Attribute::ByRef)) &&
      AL.hasParamAttr(i, Attribute::Alignment))
    attrs.push_back(AL.getParamAttr(i, Attribute::Alignment));
  return attrs;
}

Type *ruleParameterType(const Function &F, const Function &Rule,
                        DerivativeMode Mode, unsigned Width, unsigned Idx,
                        const Argument *&ByVal, std::string &Error) {
  const bool Reverse = Mode == DerivativeMode::ReverseModeGradient;
  SmallVector<const Argument *, 8> Of;
  for (const Argument &Arg : F.args())
    Of.append(Arg.getType()->isFPOrFPVectorTy() ? 1 : 1 + Width, &Arg);
  Type *R = F.getReturnType();
  unsigned Seeds =
      Reverse && !R->isVoidTy() && !R->isPointerTy() && !R->isIntegerTy()
          ? Width
          : 0;
  unsigned Given = Rule.arg_size() - (Rule.hasStructRetAttr() ? 1 : 0);
  // The C ABI passes a small struct as several parameters.
  if (Reverse ? Given < Of.size() + Seeds : Given != Of.size()) {
    Error = "it has " + std::to_string(Given) + " parameters and needs " +
            std::to_string(Of.size() + Seeds) +
            (Reverse ? " before the tape" : "") +
            ". Take a struct by value, as the function does";
    return nullptr;
  }
  ByVal = nullptr;
  if (Idx < Of.size()) {
    if (Of[Idx]->hasByValAttr() && (Idx == 0 || Of[Idx - 1] != Of[Idx]))
      ByVal = Of[Idx];
    return Of[Idx]->getType();
  }
  if (Idx < Of.size() + Seeds)
    return R;
  Error = "parameter " + std::to_string(Idx) +
          " belongs to the tape, which cannot be taken by reference";
  return nullptr;
}

Function *takeShadowArrays(Function &F, Function &Rule, DerivativeMode Mode,
                           bool NumberShadows, unsigned Width,
                           std::string &Error) {
  LLVMContext &Ctx = F.getContext();
  const DataLayout &DL = F.getParent()->getDataLayout();
  const bool Forward = Mode == DerivativeMode::ForwardMode ||
                       Mode == DerivativeMode::ForwardModeSplit;
  const bool Reverse = Mode == DerivativeMode::ReverseModeGradient;
  const bool Tape = Reverse || Mode == DerivativeMode::ForwardModeSplit;
  Type *R = F.getReturnType();
  if (F.hasStructRetAttr()) {
    Error = "the function returns a struct in memory, which is not supported";
    return nullptr;
  }

  // Through which parameter the rule returns a struct, if any.
  AttributeList RuleAttrs = Rule.getAttributes();
  int SRet = -1;
  SmallVector<unsigned, 8> Given;
  for (Argument &Arg : Rule.args())
    if (Arg.hasStructRetAttr())
      SRet = Arg.getArgNo();
    else
      Given.push_back(Arg.getArgNo());

  // What the function made here takes. For each of its parameters the first one
  // of the rule that it stands for, and whether there are those of all shadows.
  SmallVector<Type *, 8> Types;
  SmallVector<AttributeSet, 8> Attrs;
  SmallVector<std::pair<unsigned, bool>, 8> From;
  unsigned Next = 0;
  auto shortOf = [&](unsigned Count) {
    if (Next + Count <= Given.size())
      return false;
    unsigned Expected = 0;
    for (Argument &Arg : F.args())
      Expected += Forward || !Arg.getType()->isFPOrFPVectorTy() ? 1 + Width : 1;
    if (Reverse && R->isFPOrFPVectorTy())
      Expected += Width;
    Error = "it has " + std::to_string(Given.size()) +
            " parameters and needs " + std::to_string(Expected) +
            (Tape ? " before the tape" : "");
    return true;
  };
  auto take = [&](Type *T, bool PerShadow) {
    unsigned Count = PerShadow ? Width : 1;
    if (shortOf(Count))
      return false;
    for (unsigned i = 0; i < Count; i++)
      if (Rule.getArg(Given[Next + i])->getType() != T) {
        raw_string_ostream(Error)
            << "its parameter " << Next + i + 1 << " has type "
            << *Rule.getArg(Given[Next + i])->getType() << " instead of " << *T;
        return false;
      }
    Types.push_back(PerShadow ? ArrayType::get(T, Width) : T);
    Attrs.push_back(PerShadow ? AttributeSet()
                              : RuleAttrs.getParamAttrs(Given[Next])
                                    .removeAttribute(Ctx, Attribute::Returned));
    From.push_back({Next, PerShadow});
    Next += Count;
    return true;
  };
  for (Argument &Arg : F.args()) {
    if (!take(Arg.getType(), /*PerShadow*/ false))
      return nullptr;
    if ((Forward || !Arg.getType()->isFPOrFPVectorTy()) &&
        !take(Arg.getType(), /*PerShadow*/ true))
      return nullptr;
  }
  if (Reverse && R->isFPOrFPVectorTy() && !take(R, /*PerShadow*/ true))
    return nullptr;
  // The tape is that of all shadows. The C ABI can pass a struct as several.
  if (Tape)
    while (Next < Given.size())
      if (!take(Rule.getArg(Given[Next])->getType(), /*PerShadow*/ false))
        return nullptr;
  if (Next != Given.size()) {
    shortOf(Given.size() + 1);
    return nullptr;
  }

  // What the rule returns, and as what this function returns the same bytes.
  Type *Returned =
      SRet >= 0
          ? RuleAttrs.getParamAttr(SRet, Attribute::StructRet).getValueAsType()
          : Rule.getReturnType();
  Type *To = Returned;
  auto returnedAs = [&](ArrayRef<Type *> Fields) {
    if (Returned->isVoidTy())
      return false;
    auto ST = StructType::get(Ctx, Fields);
    if (!customReturnIs(DL, Returned, Fields))
      return false;
    To = ST;
    return true;
  };
  if (Reverse) {
    SmallVector<Type *, 4> Fields;
    for (Argument &Arg : F.args())
      if (Arg.getType()->isFPOrFPVectorTy())
        Fields.push_back(ArrayType::get(Arg.getType(), Width));
    if (!Fields.empty() && !returnedAs(Fields)) {
      raw_string_ostream(Error)
          << "it returns " << *Returned << ", which are not the "
          << std::to_string(Width) << " gradients of each number";
      return nullptr;
    }
  } else if (!R->isVoidTy() &&
             (Forward || NumberShadows || !R->isFPOrFPVectorTy())) {
    // The result and its shadows, with the tape in front.
    Type *Shadows = ArrayType::get(R, Width);
    if (!returnedAs({R, Shadows}) && !Forward)
      if (auto ST = dyn_cast<StructType>(Returned))
        if (ST->getNumElements() > 2)
          returnedAs({ST->getElementType(0), R, Shadows});
    if (To == Returned && (R->isPointerTy() || R->isFPOrFPVectorTy())) {
      raw_string_ostream(Error)
          << "it returns " << *Returned << ", which are not the result and its "
          << std::to_string(Width) << " shadows";
      return nullptr;
    }
  }

  Function *NewF = Function::Create(
      FunctionType::get(To, Types, false), Function::InternalLinkage,
      "allshadows_" + Rule.getName(), F.getParent());
  NewF->setAttributes(
      AttributeList::get(Ctx, AttributeSet(), AttributeSet(), Attrs));
  IRBuilder<> B(BasicBlock::Create(Ctx, "entry", NewF));
  SmallVector<Value *, 8> Args(Rule.arg_size());
  SmallVector<AttributeSet, 8> CallAttrs;
  for (unsigned i = 0; i < Rule.arg_size(); i++)
    CallAttrs.push_back(RuleAttrs.getParamAttrs(i));
  AllocaInst *Memory = nullptr;
  if (SRet >= 0) {
    Memory = B.CreateAlloca(Returned);
    if (auto Alignment = RuleAttrs.getParamAlignment(SRet))
      Memory->setAlignment(std::max(Memory->getAlign(), *Alignment));
    Args[SRet] = B.CreatePointerBitCastOrAddrSpaceCast(
        Memory, Rule.getArg(SRet)->getType());
  }
  for (Argument &Arg : NewF->args()) {
    auto [First, PerShadow] = From[Arg.getArgNo()];
    Arg.setName(declaredName(Rule, Given[First]));
    for (unsigned W = 0, e = PerShadow ? Width : 1; W < e; W++)
      Args[Given[First + W]] =
          PerShadow ? B.CreateExtractValue(&Arg, {W}) : (Value *)&Arg;
  }
  CallInst *Call = B.CreateCall(&Rule, Args);
  Call->setCallingConv(Rule.getCallingConv());
  Call->setAttributes(AttributeList::get(Ctx, AttributeSet(),
                                         RuleAttrs.getRetAttrs(), CallAttrs));
  if (Memory)
    B.CreateRet(B.CreateLoad(
        To, B.CreatePointerCast(
                Memory, getPointerType(
                            To, Memory->getType()->getPointerAddressSpace()))));
  else if (To->isVoidTy())
    B.CreateRetVoid();
  else if (To != Returned)
    B.CreateRet(reinterpretReturn(B, DL, Call, To));
  else
    B.CreateRet(Call);
  return NewF;
}

bool ruleTakesShadowArrays(const Function &F, bool Forward, unsigned Width) {
  SmallVector<StringRef, 3> Kinds;
  if (Forward)
    Kinds = {"enzyme_derivative"};
  else
    Kinds = {"enzyme_augment", "enzyme_gradient", "enzyme_splitderivative"};
  for (auto Kind : Kinds)
    if (ruleKind(F, Kind, Width) != Kind)
      return true;
  for (auto Kind : Kinds) {
    Function *Rule = registeredRule(F, Kind);
    if (!Rule)
      continue;
    auto isArrayOf = [&](unsigned Idx, Type *T) {
      return Idx < Rule->arg_size() &&
             Rule->getArg(Idx)->getType() == ArrayType::get(T, Width);
    };
    unsigned Idx = Rule->hasStructRetAttr() && !F.hasStructRetAttr() ? 1 : 0;
    for (const Argument &Arg : F.args()) {
      Idx++;
      if (Kind != "enzyme_derivative" && Kind != "enzyme_splitderivative" &&
          Arg.getType()->isFPOrFPVectorTy())
        continue;
      if (isArrayOf(Idx, Arg.getType()))
        return true;
      Idx++;
    }
    if (Kind == "enzyme_gradient" && F.getReturnType()->isFPOrFPVectorTy() &&
        isArrayOf(Idx, F.getReturnType()))
      return true;
    // A function without such parameters shows it in the shadow it returns.
    Type *Result = Rule->getReturnType();
    if (auto ST = dyn_cast<StructType>(Result))
      if (ST->getNumElements())
        Result = ST->getElementType(ST->getNumElements() - 1);
    if (Kind != "enzyme_gradient" &&
        (F.getReturnType()->isPointerTy() ||
         F.getReturnType()->isFPOrFPVectorTy()) &&
        Result == ArrayType::get(F.getReturnType(), Width))
      return true;
  }
  return false;
}

SmallVector<int, 8> batchedRuleParameters(ArrayRef<DIFFE_TYPE> ConstantArgs,
                                          bool DiffeRet, bool Tape) {
  SmallVector<int, 8> Parameters;
  for (size_t i = 0; i < ConstantArgs.size(); i++) {
    Parameters.push_back(i);
    if (ConstantArgs[i] == DIFFE_TYPE::DUP_ARG ||
        ConstantArgs[i] == DIFFE_TYPE::DUP_NONEED)
      Parameters.push_back(-1);
  }
  if (DiffeRet)
    Parameters.push_back(-1);
  if (Tape)
    Parameters.push_back(-1);
  return Parameters;
}

Function *createBatchedRule(Function &F, Function &Rule,
                            ArrayRef<int> Parameters,
                            ArrayRef<BatchedRuleResult> Results,
                            bool ReturnStruct, unsigned Width,
                            const Twine &Name) {
  assert(Rule.arg_size() == Parameters.size());
  LLVMContext &Ctx = F.getContext();
  AttributeList RuleAttrs = Rule.getAttributes();

  SmallVector<Type *, 8> ParamTypes;
  SmallVector<AttributeSet, 8> ParamAttrs, CallAttrs;
  for (Argument &Arg : Rule.args()) {
    bool PerShadow = Parameters[Arg.getArgNo()] < 0;
    ParamTypes.push_back(PerShadow ? ArrayType::get(Arg.getType(), Width)
                                   : Arg.getType());
    // The rule takes a byval argument as its ABI says, and so does the caller
    // of this function pass it.
    AttributeSet Attrs = RuleAttrs.getParamAttrs(Arg.getArgNo());
    CallAttrs.push_back(Attrs);
    ParamAttrs.push_back(PerShadow
                             ? AttributeSet()
                             : Attrs.removeAttribute(Ctx, Attribute::Returned)
                                   .removeAttribute(Ctx, Attribute::StructRet));
  }

  SmallVector<Type *, 3> ResultTypes;
  for (auto Result : Results) {
    Type *T = Rule.getReturnType();
    if (Result.Index >= 0)
      T = cast<StructType>(T)->getElementType(Result.Index);
    ResultTypes.push_back(Result.PerShadow ? ArrayType::get(T, Width) : T);
  }
  ReturnStruct |= Results.size() > 1;
  Type *RetTy = Results.empty() ? Type::getVoidTy(Ctx)
                : ReturnStruct  ? StructType::get(Ctx, ResultTypes)
                                : ResultTypes[0];

  Function *NewF =
      Function::Create(FunctionType::get(RetTy, ParamTypes, false),
                       Function::InternalLinkage, Name, F.getParent());
  NewF->setCallingConv(F.getCallingConv());
  NewF->setAttributes(
      AttributeList::get(Ctx, AttributeSet(), AttributeSet(), ParamAttrs));

  IRBuilder<> B(BasicBlock::Create(Ctx, "entry", NewF));
  SmallVector<Value *, 3> Values;
  for (Type *T : ResultTypes)
    Values.push_back(UndefValue::get(T));
  for (unsigned W = 0; W < Width; W++) {
    SmallVector<Value *, 8> Args;
    for (Argument &Arg : NewF->args())
      Args.push_back(Parameters[Arg.getArgNo()] < 0
                         ? B.CreateExtractValue(&Arg, {W})
                         : &Arg);
    CallInst *Call = B.CreateCall(&Rule, Args);
    Call->setCallingConv(Rule.getCallingConv());
    Call->setAttributes(AttributeList::get(Ctx, AttributeSet(),
                                           RuleAttrs.getRetAttrs(), CallAttrs));
    for (size_t i = 0; i < Results.size(); i++) {
      // Every call returns the same original result. Keep the last, which is
      // also the one that memory of the program refers to.
      if (!Results[i].PerShadow && W + 1 != Width)
        continue;
      Value *V = Results[i].Index < 0
                     ? (Value *)Call
                     : B.CreateExtractValue(Call, {(unsigned)Results[i].Index});
      Values[i] =
          Results[i].PerShadow ? B.CreateInsertValue(Values[i], V, {W}) : V;
    }
  }
  if (Results.empty()) {
    B.CreateRetVoid();
  } else if (ReturnStruct) {
    Value *Ret = UndefValue::get(RetTy);
    for (unsigned i = 0; i < Values.size(); i++)
      Ret = B.CreateInsertValue(Ret, Values[i], {i});
    B.CreateRet(Ret);
  } else {
    B.CreateRet(Values[0]);
  }
  return NewF;
}

/// Whether a call only informs the compiler or manages the stack.
static bool isMarker(const CallBase &CB) {
  auto II = dyn_cast<IntrinsicInst>(&CB);
  if (!II)
    return false;
  switch (II->getIntrinsicID()) {
  case Intrinsic::stacksave:
  case Intrinsic::stackrestore:
  case Intrinsic::prefetch:
  case Intrinsic::trap:
    return true;
  default:
    return II->isAssumeLikeIntrinsic();
  }
}

/// The function that \p F only passes its arguments on to, as the wrappers do
/// that adapt the ABI of a rule, and the call to it. Null if \p F does more.
static const CallBase *forwardedCall(const Function &F) {
  if (F.size() != 1)
    return nullptr;
  const CallBase *Only = nullptr;
  auto isLocal = [](const Value *Ptr) {
    return isa<AllocaInst>(getUnderlyingObject(Ptr));
  };
  for (const Instruction &I : F.getEntryBlock()) {
    if (auto CB = dyn_cast<CallBase>(&I)) {
      if (isMarker(*CB))
        continue;
      if (auto Copy = dyn_cast<AnyMemTransferInst>(CB))
        if (isLocal(Copy->getSource()) && isLocal(Copy->getDest()))
          continue;
      if (Only || !CB->getCalledFunction())
        return nullptr;
      Only = CB;
    } else if (I.mayReadOrWriteMemory()) {
      const Value *Ptr = getLoadStorePointerOperand(&I);
      if (!Ptr || !isLocal(Ptr))
        return nullptr;
    }
  }
  return Only;
}

/// Whether parameter \p Idx of \p F is declared not to overlap others
/// (__restrict), there or in the function that \p F passes it on to.
static bool isRestrict(const Function *F, unsigned Idx) {
  while (true) {
    if (F->hasParamAttribute(Idx, Attribute::NoAlias))
      return true;
    const CallBase *Call = forwardedCall(*F);
    if (!Call)
      return false;
    const Argument *Arg = F->getArg(Idx);
    unsigned Next = 0;
    while (Next < Call->arg_size() &&
           Call->getArgOperand(Next)->stripPointerCasts() != Arg)
      Next++;
    F = Call->getCalledFunction();
    if (Next >= F->arg_size())
      return false;
    Idx = Next;
  }
}

std::string ruleName(const Function &Rule) {
  // Skip the wrappers that Enzyme made to adapt its ABI.
  const Function *F = &Rule;
  while (startsWith(F->getName(), "fix") ||
         startsWith(F->getName(), "allshadows_"))
    if (const CallBase *Call = forwardedCall(*F))
      F = Call->getCalledFunction();
    else
      break;
  return demangle(F->getName().str());
}

/// Whether a value of type \p T can hold a pointer or a part of one. That a
/// floating-point number does is not considered.
static bool mayHoldPointer(Type *T) {
  if (auto ST = dyn_cast<StructType>(T))
    return any_of(ST->elements(), mayHoldPointer);
  if (auto AT = dyn_cast<ArrayType>(T))
    return mayHoldPointer(AT->getElementType());
  return T->isPtrOrPtrVectorTy() ||
         (T->isIntOrIntVectorTy() && T->getScalarSizeInBits() >= 8);
}

/// Marks a copy that flattenRule made of a loop over floating-point numbers.
static constexpr const char *CopiesNumbers = "enzyme_copies_numbers";
/// Marks a store that flattenRule added of what is there already.
static constexpr const char *StoresAgain = "enzyme_stores_again";

/// Load each integer that a branch or a loop of \p F stores in an argument or
/// in memory that \p F allocates, and store it again, before \p F returns. Then
/// GVN can find which value is left there. Return these pairs.
static SmallVector<std::pair<WeakVH, WeakVH>, 4>
storeLast(Function &F, FunctionAnalysisManager &FAM, TargetLibraryInfo &TLI) {
  auto &DT = FAM.getResult<DominatorTreeAnalysis>(F);
  auto &LI = FAM.getResult<LoopAnalysis>(F);
  auto &DL = F.getParent()->getDataLayout();
  SmallVector<Instruction *, 1> Returns;
  for (BasicBlock &BB : F)
    if (isa<ReturnInst>(BB.getTerminator()) && DT.isReachableFromEntry(&BB))
      Returns.push_back(BB.getTerminator());
  std::set<std::tuple<Instruction *, Value *, int64_t, Type *>> Known;
  SmallVector<std::tuple<Instruction *, Value *, int64_t, StoreInst *>, 4> Last;
  for (Instruction &I : instructions(F)) {
    auto Store = dyn_cast<StoreInst>(&I);
    if (!Store || !Store->isSimple() ||
        !Store->getValueOperand()->getType()->isIntegerTy())
      continue;
    APInt Offset(DL.getIndexTypeSizeInBits(Store->getPointerOperandType()), 0);
    Value *Base = Store->getPointerOperand()->stripAndAccumulateConstantOffsets(
        DL, Offset, /*AllowNonInbounds*/ true);
    auto Object = dyn_cast<Instruction>(Base);
    if (Object ? !isa<LoadInst>(Object) &&
                     !(isa<CallBase>(Object) &&
                       isAllocationCall(cast<CallBase>(Object), TLI))
               : !isa<Argument>(Base))
      continue;
    for (Instruction *Return : Returns)
      if ((!Object || DT.dominates(Object, Return)) &&
          (LI.getLoopFor(I.getParent()) || !DT.dominates(&I, Return)) &&
          Last.size() < 64 &&
          Known
              .insert({Return, Base, Offset.getSExtValue(),
                       Store->getValueOperand()->getType()})
              .second)
        Last.push_back({Return, Base, Offset.getSExtValue(), Store});
  }
  // GVN finds a part of what was stored, but does not put parts together.
  llvm::stable_sort(Last, [](const auto &A, const auto &B) {
    return std::get<3>(A)->getValueOperand()->getType()->getIntegerBitWidth() <
           std::get<3>(B)->getValueOperand()->getType()->getIntegerBitWidth();
  });
  SmallVector<std::pair<WeakVH, WeakVH>, 4> Pairs;
  for (auto [Return, Base, Offset, Store] : Last) {
    IRBuilder<> B(Return);
    unsigned AS = Base->getType()->getPointerAddressSpace();
    Value *Ptr = B.CreateConstGEP1_64(
        B.getInt8Ty(),
        B.CreatePointerCast(Base, getInt8PtrTy(F.getContext(), AS)), Offset);
    Ptr = B.CreatePointerCast(Ptr, Store->getPointerOperandType());
    auto Load = B.CreateAlignedLoad(Store->getValueOperand()->getType(), Ptr,
                                    Store->getAlign());
    auto Again = B.CreateAlignedStore(Load, Ptr, Store->getAlign());
    if (auto Type = Store->getMetadata(LLVMContext::MD_tbaa)) {
      Load->setMetadata(LLVMContext::MD_tbaa, Type);
      Again->setMetadata(LLVMContext::MD_tbaa, Type);
    }
    Again->setMetadata(StoresAgain, MDNode::get(F.getContext(), {}));
    Pairs.push_back({Load, Again});
  }
  if (!Pairs.empty()) {
    PreservedAnalyses PA;
    PA.preserveSet<CFGAnalyses>();
    FAM.invalidate(F, PA);
  }
  return Pairs;
}

/// Return \p Choice, one of a few constants, with \p Fold of each of them, or
/// null if one has none.
template <typename T>
static Value *foldEach(Value *Choice, IRBuilder<> &B, T &&Fold) {
  if (auto C = dyn_cast<ConstantInt>(Choice))
    return dyn_cast_or_null<ConstantInt>(Fold(C));
  auto Sel = cast<SelectInst>(Choice);
  Value *True = foldEach(Sel->getTrueValue(), B, Fold);
  Value *False = foldEach(Sel->getFalseValue(), B, Fold);
  return True && False ? B.CreateSelect(Sel->getCondition(), True, False)
                       : nullptr;
}

/// Return \p V as a constant or a choice between such values if it is one of a
/// few constants, as a number computed from a test, and null otherwise.
static Value *asChoice(Value *V, IRBuilder<> &B, const DataLayout &DL,
                       unsigned Depth = 0) {
  if (isa<ConstantInt>(V))
    return V;
  if (!V->getType()->isIntegerTy() || Depth > 4)
    return nullptr;
  if (auto Sel = dyn_cast<SelectInst>(V)) {
    Value *True = asChoice(Sel->getTrueValue(), B, DL, Depth + 1);
    Value *False = asChoice(Sel->getFalseValue(), B, DL, Depth + 1);
    if (True && False)
      return B.CreateSelect(Sel->getCondition(), True, False);
  } else if (auto Cast = dyn_cast<CastInst>(V)) {
    if (Value *Of = asChoice(Cast->getOperand(0), B, DL, Depth + 1))
      return foldEach(Of, B, [&](Constant *C) {
        return ConstantFoldCastOperand(Cast->getOpcode(), C, V->getType(), DL);
      });
  } else if (auto Op = dyn_cast<BinaryOperator>(V)) {
    for (unsigned i : {0, 1})
      if (auto By = dyn_cast<ConstantInt>(Op->getOperand(i)))
        if (Value *Of = asChoice(Op->getOperand(1 - i), B, DL, Depth + 1))
          return foldEach(Of, B, [&](Constant *C) {
            return ConstantFoldBinaryOpOperands(Op->getOpcode(), i ? C : By,
                                                i ? By : C, DL);
          });
  }
  // Or only one bit is not known.
  KnownBits Bits = computeKnownBits(V, DL);
  APInt Open = ~(Bits.Zero | Bits.One);
  if (Bits.hasConflict() || !Open.isPowerOf2())
    return nullptr;
  auto Set = ConstantInt::get(V->getType(), Bits.One | Open);
  auto Clear = ConstantInt::get(V->getType(), Bits.One);
  return B.CreateSelect(
      V->getType()->isIntegerTy(1) ? V : B.CreateICmpEQ(V, Set), Set, Clear);
}

/// Whether \p V is a constant, or PHI nodes and selects choose one.
static bool isOneOfFew(const Value *V, unsigned Depth = 0) {
  if (isa<ConstantInt>(V))
    return true;
  auto isFew = [&](const Use &U) { return isOneOfFew(U, Depth + 1); };
  if (Depth > 4)
    return false;
  if (auto Phi = dyn_cast<PHINode>(V))
    return all_of(Phi->incoming_values(), isFew);
  auto Sel = dyn_cast<SelectInst>(V);
  return Sel && all_of(drop_begin(Sel->operands()), isFew);
}

/// Where \p F adds one of a few constants to an address, compute each of the
/// addresses and choose one of them. That is how a rule chooses between members
/// of an object, but LLVM can choose between their offsets, which looks like an
/// element of an array.
static void chooseAddresses(Function &F, FunctionAnalysisManager &FAM) {
  auto &DT = FAM.getResult<DominatorTreeAnalysis>(F);
  const DataLayout &DL = F.getParent()->getDataLayout();
  SmallVector<GetElementPtrInst *, 8> Todo;
  for (Instruction &I : instructions(F))
    if (auto GEP = dyn_cast<GetElementPtrInst>(&I))
      if (GEP->getType()->isPointerTy())
        Todo.push_back(GEP);
  bool Changed = false;
  while (!Todo.empty()) {
    GetElementPtrInst *GEP = Todo.pop_back_val();
    const Use *Index = nullptr;
    unsigned Variable = 0;
    for (const Use &U : GEP->indices())
      if (!isa<ConstantInt>(U)) {
        Index = &U;
        Variable++;
      }
    if (Variable != 1 || !Index->get()->getType()->isIntegerTy())
      continue;
    IRBuilder<> B(GEP);
    auto addressWith = [&](Value *V) {
      auto New = cast<GetElementPtrInst>(GEP->clone());
      New->setOperand(Index->getOperandNo(), V);
      B.Insert(New);
      Todo.push_back(New);
      return New;
    };
    Value *Chosen = nullptr;
    if (auto Phi = dyn_cast<PHINode>(Index->get())) {
      auto Base = dyn_cast<Instruction>(GEP->getPointerOperand());
      if (!isOneOfFew(Phi) ||
          (Base && !all_of(Phi->blocks(), [&](const BasicBlock *From) {
             return DT.dominates(Base, From->getTerminator());
           })))
        continue;
      std::map<const BasicBlock *, Value *> Addresses;
      B.SetInsertPoint(Phi);
      auto New = B.CreatePHI(GEP->getType(), Phi->getNumIncomingValues());
      for (unsigned i = 0; i < Phi->getNumIncomingValues(); i++) {
        BasicBlock *From = Phi->getIncomingBlock(i);
        Value *&Address = Addresses[From];
        if (!Address) {
          B.SetInsertPoint(From->getTerminator());
          Address = addressWith(Phi->getIncomingValue(i));
        }
        New->addIncoming(Address, From);
      }
      Chosen = New;
    } else {
      auto Sel = dyn_cast_or_null<SelectInst>(asChoice(Index->get(), B, DL));
      if (!Sel)
        continue;
      Value *A = addressWith(Sel->getTrueValue());
      Chosen = B.CreateSelect(Sel->getCondition(), A,
                              addressWith(Sel->getFalseValue()));
    }
    GEP->replaceAllUsesWith(Chosen);
    GEP->eraseFromParent();
    Changed = true;
  }
  if (Changed) {
    PreservedAnalyses PA;
    PA.preserveSet<CFGAnalyses>();
    FAM.invalidate(F, PA);
  }
}

/// Where \p F chooses between two places in the same object, branch to one of
/// them. RuleAccesses looks at each way through the rule.
static void branchToAddresses(Function &F, FunctionAnalysisManager &FAM) {
  const DataLayout &DL = F.getParent()->getDataLayout();
  auto baseOf = [&](const Value *V) {
    APInt Offset(DL.getIndexTypeSizeInBits(V->getType()), 0);
    while (true) {
      V = V->stripAndAccumulateConstantOffsets(DL, Offset,
                                               /*AllowNonInbounds*/ true);
      // Of three, two are chosen between first.
      auto Sel = dyn_cast<SelectInst>(V);
      if (!Sel)
        return V;
      V = Sel->getTrueValue();
    }
  };
  SmallVector<SelectInst *, 8> Todo;
  for (Instruction &I : instructions(F))
    if (auto Sel = dyn_cast<SelectInst>(&I))
      if (Sel->getType()->isPointerTy() &&
          baseOf(Sel->getTrueValue()) == baseOf(Sel->getFalseValue()))
        Todo.push_back(Sel);
  for (SelectInst *Sel : Todo) {
    Instruction *Then, *Else;
    SplitBlockAndInsertIfThenElse(Sel->getCondition(), Sel, &Then, &Else);
    IRBuilder<> B(Sel);
    auto Phi = B.CreatePHI(Sel->getType(), 2);
    Phi->addIncoming(Sel->getTrueValue(), Then->getParent());
    Phi->addIncoming(Sel->getFalseValue(), Else->getParent());
    Sel->replaceAllUsesWith(Phi);
    Sel->eraseFromParent();
  }
  if (!Todo.empty())
    FAM.invalidate(F, PreservedAnalyses::none());
}

void inlineRuleCalls(Function &Rule, TargetLibraryInfo &TLI) {
  // A function with a custom rule is weak until Enzyme has run, so that nothing
  // is inlined in it. Its rule often calls it.
  auto isReplaceable = [](const Function &G) {
    auto Linkage = G.getLinkage();
    if (G.hasFnAttribute("prev_linkage")) {
      int64_t Previous;
      if (!G.getFnAttribute("prev_linkage")
               .getValueAsString()
               .getAsInteger(10, Previous))
        Linkage = (GlobalValue::LinkageTypes)Previous;
    }
    return GlobalValue::isInterposableLinkage(Linkage);
  };

  // The calls of a recursive function would remain in any case.
  std::map<const Function *, bool> Recursive;
  auto isRecursive = [&](const Function &G) {
    auto Known = Recursive.try_emplace(&G, false);
    if (!Known.second)
      return Known.first->second;
    SetVector<const Function *> Called;
    auto addCalled = [&](const Function &In) {
      for (const Instruction &I : instructions(In))
        if (auto CB = dyn_cast<CallBase>(&I))
          if (const Function *To = CB->getCalledFunction())
            Called.insert(To);
    };
    addCalled(G);
    for (size_t i = 0; i < Called.size() && !Called.count(&G); i++)
      addCalled(*Called[i]);
    return Known.first->second = Called.count(&G);
  };

  unsigned Budget = 256;
  bool Changed = true;
  SmallPtrSet<const CallBase *, 4> Failed;
  while (Changed && Budget) {
    Changed = false;
    SmallVector<WeakTrackingVH, 8> Calls;
    for (Instruction &I : instructions(Rule))
      if (auto CB = dyn_cast<CallBase>(&I)) {
        Function *G = CB->getCalledFunction();
        if (G && !G->isDeclaration() && !isReplaceable(*G) &&
            !Failed.count(CB) && !isAllocationCall(CB, TLI) &&
            !isDeallocationCall(CB, TLI) && !isRecursive(*G))
          Calls.push_back(CB);
      }
    for (auto &VH : Calls) {
      auto CB = dyn_cast_or_null<CallBase>(VH);
      if (!CB || !Budget)
        continue;
      Budget--;
      InlineFunctionInfo IFI;
      if (InlineFunction(*CB, IFI).isSuccess())
        Changed = true;
      else
        Failed.insert(CB);
    }
  }
}

/// Return a copy of \p Rule with the functions it calls inlined, simplified so
/// that a rule that compares a shadow with the original pointer, to see whether
/// the argument is constant, has only the case that applies.
static Function *flattenRule(Function &Rule, FunctionAnalysisManager &FAM) {
  ValueToValueMapTy VMap;
  Function *Flat = CloneFunction(&Rule, VMap);
  auto &TLI = FAM.getResult<TargetLibraryAnalysis>(Rule);

  inlineRuleCalls(*Flat, TLI);

  auto run = [&](auto &&Pass) {
    auto PA = Pass.run(*Flat, FAM);
    FAM.invalidate(*Flat, PA);
  };
  // A program that accesses memory as something else than it declares can work
  // nevertheless. Its rule must not be taken for another one.
  auto runUntyped = [&](auto &&Pass) {
    SmallVector<std::pair<WeakVH, MDNode *>, 0> Types;
    for (Instruction &I : instructions(*Flat))
      if (auto Type = I.getMetadata(LLVMContext::MD_tbaa)) {
        Types.push_back({&I, Type});
        I.setMetadata(LLVMContext::MD_tbaa, nullptr);
      }
    run(std::move(Pass));
    for (auto &Type : Types)
      if (auto I = dyn_cast_or_null<Instruction>((Value *)Type.first))
        I->setMetadata(LLVMContext::MD_tbaa, Type.second);
  };
  // Show which integers are left in the end.
  auto findLast = [&] {
    // Another pass can have deleted the store before one that was added, so
    // that this is the only one. Look whether it still stores the same again.
    SmallVector<StoreInst *, 4> Added;
    for (Instruction &I : instructions(*Flat))
      if (I.hasMetadata(StoresAgain))
        Added.push_back(cast<StoreInst>(&I));
    SmallVector<std::pair<StoreInst *, StoreInst *>, 4> Before;
    for (StoreInst *Store : Added) {
      Store->setMetadata(StoresAgain, nullptr);
      IRBuilder<> B(Store);
      Value *Ptr = Store->getPointerOperand();
      auto Load = B.CreateAlignedLoad(Store->getValueOperand()->getType(), Ptr,
                                      Store->getAlign());
      Before.push_back(
          {B.CreateAlignedStore(Load, Ptr, Store->getAlign()), Store});
    }
    PreservedAnalyses PA;
    PA.preserveSet<CFGAnalyses>();
    FAM.invalidate(*Flat, PA);
    auto Last = storeLast(*Flat, FAM, TLI);
    if (Last.empty() && Before.empty())
      return;
    runUntyped(gvnWithoutPRE());
    for (auto [There, Store] : Before) {
      Value *V = There->getValueOperand();
      if (V == Store->getValueOperand())
        Store->eraseFromParent();
      There->eraseFromParent();
      RecursivelyDeleteTriviallyDeadInstructions(V, &TLI);
    }
    // It leaves the branches that it finds to go only one way.
    for (BasicBlock &BB : *Flat)
      ConstantFoldTerminator(&BB, /*DeleteDeadConditions*/ true);
    removeUnreachableBlocks(*Flat);
    // Where it did not find it, nothing is known of it.
    for (auto &[Load, Again] : Last) {
      if (!Load || !Again)
        continue;
      SetVector<Instruction *> Uses;
      Uses.insert(cast<Instruction>((Value *)Load));
      for (size_t i = 0; i < Uses.size(); i++)
        for (User *U : Uses[i]->users())
          Uses.insert(cast<Instruction>(U));
      for (Instruction *I : reverse(Uses))
        if (I->use_empty() && !I->isTerminator() &&
            (!I->mayHaveSideEffects() || I->hasMetadata(StoresAgain)))
          I->eraseFromParent();
    }
    FAM.invalidate(*Flat, PreservedAnalyses::none());
  };
  // SROA looks only at what is allocated in the first block. What a wrapper of
  // the rule allocates to convert the result comes after it.
  auto &Loops = FAM.getResult<LoopAnalysis>(*Flat);
  for (Instruction &I : make_early_inc_range(instructions(*Flat)))
    if (auto AI = dyn_cast<AllocaInst>(&I))
      if (isa<ConstantInt>(AI->getArraySize()) && !AI->isStaticAlloca() &&
          !Loops.getLoopFor(AI->getParent()))
        AI->moveBefore(Flat->getEntryBlock(),
                       Flat->getEntryBlock().getFirstInsertionPt());
#if LLVM_VERSION_MAJOR >= 16
  run(SROAPass(SROAOptions::ModifyCFG));
#else
  run(SROAPass());
#endif
  run(EarlyCSEPass());
  run(SimplifyCFGPass());
  chooseAddresses(*Flat, FAM);
  // That a new vector is empty leaves one of the cases of an assignment to it.
  runUntyped(gvnWithoutPRE());
  run(SimplifyCFGPass());
  // With fewer ways, more is known of a pointer that is loaded.
  runUntyped(gvnWithoutPRE());
  // Before a loop computes a number for the shadow in another way than for the
  // original.
  findLast();
  // Show a loop that sets an array as the memset it is, also in a program
  // compiled without optimization (see RuleAccesses::isWithin).
  run(createFunctionToLoopPassAdaptor(LoopRotatePass()));
  // A copy no longer tells what it copies.
  SmallPtrSet<const Instruction *, 4> Copies;
  bool CopiesPointers = false;
  for (Instruction &I : instructions(*Flat)) {
    if (isa<AnyMemTransferInst>(I))
      Copies.insert(&I);
    if (auto Store = dyn_cast<StoreInst>(&I))
      CopiesPointers |= isa<LoadInst>(Store->getValueOperand()) &&
                        mayHoldPointer(Store->getValueOperand()->getType());
  }
  // The number of elements is often read again for each.
  runUntyped(createFunctionToLoopPassAdaptor(LICMPass(LICMOptions()),
                                             /*UseMemorySSA*/ true));
  LoopPassManager LPM;
  LPM.addPass(IndVarSimplifyPass());
  LPM.addPass(LoopIdiomRecognizePass());
  run(createFunctionToLoopPassAdaptor(std::move(LPM)));
  if (!CopiesPointers)
    for (Instruction &I : instructions(*Flat))
      if (isa<AnyMemTransferInst>(I) && !Copies.count(&I))
        I.setMetadata(CopiesNumbers, MDNode::get(I.getContext(), {}));
  // The memset is then behind the test that the loop runs at all. Merge that
  // with the same test of the loop that uses the array.
  run(EarlyCSEPass());
  run(JumpThreadingPass());
  run(SimplifyCFGPass());
  // No pass may follow that deletes a store before one that is added here.
  findLast();
  branchToAddresses(*Flat, FAM);
  return Flat;
}

/// The argument of the original function that parameter \p Idx of \p Rule is a
/// shadow of, or -1 if it is none.
static int shadowedArgument(const Function &Rule, ArrayRef<int> Parameters,
                            unsigned Idx) {
  // The shadow of an argument follows it.
  return Idx && Parameters[Idx] < 0 &&
                 Rule.getArg(Idx - 1)->getType() == Rule.getArg(Idx)->getType()
             ? Parameters[Idx - 1]
             : -1;
}

/// The sum of two distances.
static ByteOffset plus(ByteOffset A, ByteOffset B) {
  int64_t Step = std::gcd(A.Step, B.Step);
  int64_t Start = (int64_t)((uint64_t)A.Start + (uint64_t)B.Start);
  if (Step) {
    Start %= Step;
    if (Start < 0)
      Start += Step;
  }
  return {Start, Step};
}
static ByteOffset minus(ByteOffset A, ByteOffset B) {
  return plus(A, {(int64_t) - (uint64_t)B.Start, B.Step});
}
static bool isExact(ByteOffset A) { return A.Step == 0; }
/// The distances that are \p A or \p B, and others with their common step.
static ByteOffset either(ByteOffset A, ByteOffset B) {
  ByteOffset Between = minus(A, B);
  return plus(A, {0, std::gcd(Between.Step, Between.Start)});
}

static bool mayOverlap(ByteRange A, ByteRange B) {
  ByteOffset By = minus(B.From, A.From);
  if (By.Step)
    return By.Start < A.Size || By.Step - By.Start < B.Size;
  return By.Start < 0 ? -By.Start < B.Size : By.Start < A.Size;
}

/// Add \p Range to those of a piece of memory. It gets less precise when there
/// are many.
static bool addRange(SmallVectorImpl<ByteRange> &Ranges, ByteRange Range) {
  if (Ranges.size() >= 32)
    Range = {ByteOffset::any(), ByteRange::AnySize};
  for (const ByteRange &Known : Ranges)
    if (Known.From == Range.From && Known.Size >= Range.Size)
      return false;
  Ranges.push_back(Range);
  return true;
}
static bool mayOverlap(ArrayRef<ByteRange> Ranges, ByteRange Range) {
  return any_of(
      Ranges, [&](const ByteRange &Known) { return mayOverlap(Known, Range); });
}

namespace {
/// Checks one call of a rule, given a copy of it made by flattenRule, for the
/// conditions of BatchedRule.
///
/// It first finds what every pointer may point to: which pointers each value
/// and each piece of memory of the rule's own holds, and where in it, until
/// nothing is added. That tells a buffer which the tape owns from an argument
/// whose address the same tape keeps. A pointer that this does not follow is
/// RuleMemory::Unknown, which overlaps everything.
///
/// It then finds what depends on the shadow, and what is in shared memory and
/// in the shadows when the call returns.
class RuleAccesses {
  Function &F;
  const DataLayout &DL;
  ArrayRef<int> Parameters;
  /// Whether an argument of the original function, or after these its shadow,
  /// is declared not to overlap others.
  ArrayRef<bool> Restrict;
  bool TakesTape;
  const BatchedRule *Augmented;
  TargetLibraryInfo &TLI;
  DominatorTree &DT;
  PostDominatorTree PDT;
  LoopInfo &LI;
  ScalarEvolution &SE;

  using Pointers = SmallVector<HeldPointer, 2>;
  using Ranges = SmallVector<ByteRange, 1>;
  static constexpr int64_t AnySize = ByteRange::AnySize;
  const int64_t PointerSize;

  /// The blocks from which the rule can return. What happens on a path that
  /// ends in an abort is not seen by another call. An allocation that fails is
  /// one, or a vector that is too long.
  SetVector<BasicBlock *> Returning;
  /// The blocks that a call can run several times.
  SmallPtrSet<const BasicBlock *, 8> Repeating;
  /// The pointers that the instructions return.
  DenseMap<const Instruction *, Pointers> Values;
  /// A pointer that the rule stores.
  struct StoredPointer {
    HeldPointer P;
    /// The instruction that does, or null if it was there before, and how far
    /// from the address that this writes to, or -1.
    const Instruction *By = nullptr;
    int64_t Distance = -1;
    /// The instructions after it that write something else there, if it runs
    /// only once.
    const std::vector<const Instruction *> *Replacing = nullptr;
    /// Whether the previous pass did, for which it was checked.
    bool Earlier = false;
  };
  std::map<std::tuple<const Instruction *, int64_t, int64_t>,
           std::vector<const Instruction *>>
      Replacements;
  /// The pointers that the rule stores in memory, or that the previous pass
  /// left there. What it stores through an address that is not followed is
  /// under RuleMemory::Unknown.
  std::map<RuleMemory, SmallVector<StoredPointer, 2>> Memory;
  bool Changed = false;
  /// Whether the pass is too large, or calls what is not known.
  bool GaveUp = false;
  /// How many stored pointers were looked at, to give up at some point.
  mutable uint64_t Work = 0;
  static constexpr uint64_t MaxWork = 1000000000;
  /// The instructions that fill a range of memory.
  SmallVector<const AnyMemIntrinsic *, 2> Fills;
  /// The instructions that certainly write some bytes from an address.
  struct Write {
    int64_t Start, Size;
    const Instruction *I;
  };
  DenseMap<const Value *, SmallVector<Write, 2>> CertainWrites;

  /// The pointers in memory when the rule returns, and where it certainly
  /// stored something that is none.
  std::map<RuleMemory, Pointers> Left;
  /// The same for integers that are no pointers.
  std::map<RuleMemory, Pointers> LeftIntegers;
  std::map<RuleMemory, Ranges> LeftNumbers;
  /// Where the rule stores floating-point numbers or copies anything.
  std::set<RuleMemory> HasNumbers;
  /// Where a function writes that gets the address.
  std::set<RuleMemory> FilledByCalls;
  /// The stores of floating-point numbers to a known place.
  std::map<RuleMemory, SmallVector<const Instruction *, 4>> StoredNumbers;
  /// The memory of a call's own that the program gets.
  std::set<RuleMemory> Given;
  /// What the rule returns as the shadow of its result.
  Pointers Shadows;

  /// The values that depend on what a shadow holds.
  SmallPtrSet<const Value *, 16> VaryingValues;
  /// Where the memory of the rule's own holds such values.
  std::map<RuleMemory, Ranges> VaryingMemory;
  /// The blocks that end in a branch on such a value, and those that run
  /// depending on one.
  SmallPtrSet<const BasicBlock *, 4> VaryingBranches, VaryingBlocks;

public:
  using Access = std::pair<RuleMemory, ByteRange>;
  /// The shared memory that the rule accesses. Writes to memory that the
  /// program got from the augmented forward pass count as well.
  SmallVector<Access, 4> Reads, Writes;
  /// The cases where another condition does not hold. Only Kind and Written of
  /// them are set.
  SmallVector<BatchedRule::Conflict, 1> Conflicts;

  /// The parameters are as for analyzeBatchedRule.
  RuleAccesses(Function &F, ArrayRef<int> Parameters, ArrayRef<bool> Restrict,
               bool TakesTape, int TapeIndex, int ResultIndex, int ShadowIndex,
               const BatchedRule *Augmented, FunctionAnalysisManager &FAM)
      : F(F), DL(F.getParent()->getDataLayout()), Parameters(Parameters),
        Restrict(Restrict), TakesTape(TakesTape), Augmented(Augmented),
        TLI(FAM.getResult<TargetLibraryAnalysis>(F)),
        DT(FAM.getResult<DominatorTreeAnalysis>(F)), PDT(F),
        LI(FAM.getResult<LoopAnalysis>(F)),
        SE(FAM.getResult<ScalarEvolutionAnalysis>(F)),
        PointerSize(DL.getPointerSize()) {
    for (BasicBlock &BB : F)
      if (isa<ReturnInst>(BB.getTerminator()))
        Returning.insert(&BB);
    for (size_t i = 0; i < Returning.size(); i++)
      for (BasicBlock *Pred : predecessors(Returning[i]))
        Returning.insert(Pred);
    for (auto SCC = scc_begin(&F); !SCC.isAtEnd(); ++SCC)
      if (SCC.hasCycle())
        Repeating.insert(SCC->begin(), SCC->end());
    for (BasicBlock *BB : Returning)
      for (Instruction &I : *BB) {
        if (auto Fill = dyn_cast<AnyMemIntrinsic>(&I)) {
          Fills.push_back(Fill);
          if (auto Length = dyn_cast<ConstantInt>(Fill->getLength()))
            addCertainWrite(I, Fill->getDest(), Length->getLimitedValue());
        } else if (auto Store = dyn_cast<StoreInst>(&I)) {
          addCertainWrite(
              I, Store->getPointerOperand(),
              DL.getTypeStoreSize(Store->getValueOperand()->getType())
                  .getKnownMinValue());
        }
      }
    for (BasicBlock *BB : Returning)
      for (Instruction &I : *BB)
        if (auto CB = dyn_cast<CallBase>(&I))
          if (!isKnown(*CB)) {
            RuleMemory Other = {RuleMemory::Unknown, 0,
                                CB->getCalledFunction()};
            access(Reads, Other, {});
            access(Writes, Other, {});
            GaveUp = true;
          }
    if (GaveUp)
      return;
    if (!findPointers()) {
      GaveUp = true;
      addConflict(BatchedRule::Conflict::Size, {RuleMemory::Unknown});
      return;
    }
    for (auto &Stored : Memory)
      for (const StoredPointer &S : Stored.second)
        if (!S.Earlier && !isOutdated(S.P) &&
            !isReplaced(S, /*Before*/ nullptr))
          insert((S.P.To.Kind == RuleMemory::Number ? LeftIntegers
                                                    : Left)[Stored.first],
                 S.P);
    for (BasicBlock *BB : Returning)
      for (Instruction &I : *BB) {
        findAccesses(I);
        findLeftNumbers(I);
      }
    findVarying();
    Pointers Results;
    for (BasicBlock *BB : Returning)
      if (auto RI = dyn_cast<ReturnInst>(BB->getTerminator()))
        if (const Value *V = RI->getReturnValue()) {
          selectResult(V, ResultIndex, Results);
          selectResult(V, ShadowIndex, Shadows);
          if (resultVaries(V, ResultIndex))
            addConflict(BatchedRule::Conflict::Leaves, {RuleMemory::Original});
        }
    llvm::erase_if(Results, isNull);
    checkGiven(Results);
    checkShadows(Results, Shadows);
    if (Augmented)
      checkOriginals();
  }

  /// Describe in \p Rule what the next pass can find.
  void describe(int TapeIndex, BatchedRule &Rule) {
    // Nothing is known then.
    if (GaveUp)
      return;
    auto &Tape = Rule.Tape;
    Tape.resize(BatchedRule::NumRoots);
    Rule.ReturnsVarying = false;
    for (BasicBlock *BB : Returning)
      if (auto RI = dyn_cast<ReturnInst>(BB->getTerminator()))
        if (const Value *V = RI->getReturnValue()) {
          selectResult(V, TapeIndex, Tape[BatchedRule::Returned]);
          Rule.ReturnsVarying |= resultVaries(V, TapeIndex);
        }
    loadStored(inShadows(), any(), AnySize, /*Before*/ nullptr,
               Tape[BatchedRule::Shadows]);
    loadStored({RuleMemory::Unknown}, any(), AnySize, /*Before*/ nullptr,
               Tape[BatchedRule::AnyMemory]);
    // Number the memory that can be reached from there.
    SmallVector<RuleMemory, 8> Numbered(BatchedRule::NumRoots,
                                        {RuleMemory::Number});
    for (size_t i = 0; i < Tape.size(); i++) {
      if (i >= BatchedRule::NumRoots)
        loadFrom({{}, Numbered[i], {}}, AnySize, /*Pointer*/ true,
                 /*Before*/ nullptr, Tape[i]);
      for (size_t j = 0; j < Tape[i].size(); j++) {
        RuleMemory To = Tape[i][j].To;
        // The next pass has no such instruction.
        if (To.Kind == RuleMemory::Number)
          Tape[i][j].To.Object = nullptr;
        if (To.Kind != RuleMemory::Local)
          continue;
        size_t Number = find(Numbered, To) - Numbered.begin();
        if (Number == Numbered.size()) {
          Numbered.push_back(To);
          Tape.emplace_back();
        }
        Tape[i][j].To = {RuleMemory::Tape, (unsigned)Number};
      }
    }
    // What the shadows lead to.
    std::set<RuleMemory> Reached;
    Pointers Todo = Shadows;
    for (auto &Stored : Left)
      if (Stored.first.Kind == RuleMemory::Shadow ||
          Stored.first.Kind == RuleMemory::Unknown)
        Todo.append(Stored.second);
    while (!Todo.empty()) {
      RuleMemory To = Todo.pop_back_val().To;
      if (To.Kind == RuleMemory::Local && Reached.insert(To).second)
        Todo.append(Left[To]);
    }
    for (const RuleMemory &M : Numbered) {
      Rule.Given.push_back(Given.count(M));
      Rule.InShadow.push_back(Reached.count(M));
      Rule.One.push_back(isOne(M));
      Rule.Varying.push_back(VaryingMemory[M]);
      Rule.Varying.back().append(VaryingMemory[{RuleMemory::Unknown}]);
    }
  }

private:
  static RuleMemory inShadows() { return {RuleMemory::Shadow}; }

  static ByteOffset any() { return ByteOffset::any(); }
  /// A pointer that is not followed.
  static HeldPointer anyPointer(bool Guess = false) {
    return {any(), {RuleMemory::Unknown}, any(), Guess};
  }

  static bool isNull(const HeldPointer &P) {
    return P.To.Kind == RuleMemory::Constant && !P.To.Object;
  }

  /// Whether \p P is an integer that was stored as a number before it was found
  /// that it can be an address.
  bool isOutdated(const HeldPointer &P) const {
    auto I = dyn_cast_or_null<Instruction>(P.Int);
    if (!I || P.To.Kind != RuleMemory::Number ||
        !I->getType()->isIntOrIntVectorTy() || isa<AtomicRMWInst>(I) ||
        isa<AtomicCmpXchgInst>(I))
      return false;
    auto Known = Values.find(I);
    return Known != Values.end() && !Known->second.empty();
  }

  /// Whether nothing is known of a pointer: none of what it may be is one,
  /// unless it can only be null.
  static bool isLost(const Pointers &Ps) {
    bool Number = Ps.empty();
    for (const HeldPointer &P : Ps) {
      if (P.To.Kind == RuleMemory::Number)
        Number = true;
      else if (!isNull(P))
        return false;
    }
    return Number;
  }

  bool insert(SmallVectorImpl<HeldPointer> &To, HeldPointer P) const {
    Work += To.size();
    if (is_contained(To, P))
      return false;
    // An address can move on in a loop. Then tell only by which steps.
    unsigned Places = 0;
    ByteOffset All = P.Offset;
    for (const HeldPointer &Known : To)
      if (Known.To == P.To && Known.At == P.At && Known.Guess == P.Guess &&
          Known.Int == P.Int && Known.First == P.First) {
        Places++;
        All = either(All, Known.Offset);
      }
    if (Places >= 8)
      P.Offset = All;
    if (To.size() >= 64) {
      P.At = P.Offset = any();
      if (P.To.Kind == RuleMemory::Loaded)
        P.To.From = any();
    }
    if (is_contained(To, P))
      return false;
    To.push_back(P);
    return true;
  }

  /// How many bytes \p P takes where it is stored.
  int64_t sizeOf(const HeldPointer &P) const {
    // The exponent that frexp stores.
    if (P.Int && P.Int->getType()->isFloatingPointTy())
      return 4;
    if (!P.Int || !P.Int->getType()->isIntegerTy())
      return PointerSize;
    return std::min<int64_t>(DL.getTypeStoreSize(P.Int->getType()),
                             PointerSize);
  }

  /// Add to \p To the pointers of \p From that are in the \p Size bytes from
  /// \p Start, as seen from there.
  void select(ArrayRef<HeldPointer> From, ByteOffset Start, int64_t Size,
              Pointers &To) const {
    for (HeldPointer P : From) {
      if (!mayOverlap({P.At, sizeOf(P)}, {Start, Size}))
        continue;
      P.At = minus(P.At, Start);
      if (isExact(P.At)) {
        if (P.At.Start < 0)
          P.At = any();
      } else if (Size <= P.At.Step) {
        // Of all places where it can be, one is in these bytes.
        if (P.At.Start < Size && P.At.Step - P.At.Start >= PointerSize)
          P.At.Step = 0;
        else
          P.At = any();
      }
      insert(To, P);
    }
  }

  /// Add to \p To the pointers in element \p Index of the returned \p V, in all
  /// of it if that is -1, or none if it is -2.
  void selectResult(const Value *V, int Index, Pointers &To) {
    if (Index == -2)
      return;
    int64_t Start = 0, Size = AnySize;
    if (Index >= 0) {
      auto ST = cast<StructType>(V->getType());
      Start = DL.getStructLayout(ST)->getElementOffset(Index);
      Size = DL.getTypeStoreSize(ST->getElementType(Index));
    }
    select(held(V), {Start}, Size, To);
  }

  /// Whether element \p Index of the returned \p V depends on what a shadow
  /// holds, which it does if that is not known.
  bool resultVaries(const Value *V, int Index, unsigned Depth = 0) const {
    if (Index == -2)
      return false;
    if (Index < 0)
      return dependsOnShadow(V);
    if (auto Of = FindInsertedValue(const_cast<Value *>(V), {(unsigned)Index}))
      return dependsOnShadow(Of);
    auto PN = dyn_cast<PHINode>(V);
    return !PN || Depth > 8 || choosesVarying(*PN) ||
           any_of(PN->incoming_values(), [&](const Use &U) {
             return resultVaries(U, Index, Depth + 1);
           });
  }

  /// Add to \p To the pointers in the \p Size bytes from \p Start of \p C, a
  /// part of a constant variable that begins at \p At.
  void selectConstant(const Constant *C, int64_t At, ByteOffset Start,
                      int64_t Size, Pointers &To) {
    if (auto CS = dyn_cast<ConstantStruct>(C)) {
      auto Layout = DL.getStructLayout(CS->getType());
      for (unsigned i = 0; i < CS->getNumOperands(); i++)
        selectConstant(CS->getOperand(i), At + Layout->getElementOffset(i),
                       Start, Size, To);
    } else if (auto CA = dyn_cast<ConstantArray>(C)) {
      int64_t Each = DL.getTypeAllocSize(CA->getType()->getElementType());
      for (unsigned i = 0; i < CA->getNumOperands(); i++)
        selectConstant(CA->getOperand(i), At + i * Each, Start, Size, To);
    } else if (mayHoldPointer(C->getType())) {
      Pointers Moved;
      for (HeldPointer P : contents(C)) {
        P.At = plus(P.At, {At});
        Moved.push_back(P);
      }
      select(Moved, Start, Size, To);
    }
  }

  /// Add to \p To the pointers that the program may have in the \p Size bytes
  /// from \p Start of \p Memory, which it shares with all calls.
  void loadProgram(const RuleMemory &Memory, ByteOffset Start, int64_t Size,
                   bool Guess, Pointers &To) const {
    RuleMemory Behind = {RuleMemory::Loaded, Memory.Arg, Memory.Object};
    // Which one it is can be told only of what is directly in an argument.
    bool Direct = Memory.Kind != RuleMemory::Loaded;
    auto add = [&](ByteOffset At) {
      Behind.From = Direct ? plus(Start, At) : any();
      insert(To, {At, Behind, {}, Guess});
    };
    if (Size > 32 * PointerSize)
      add({0, PointerSize});
    else
      for (int64_t At = 0; At < Size; At += PointerSize)
        add({At});
  }

  /// Add to \p To the pointers in the \p Size bytes of memory that \p P points
  /// to, when \p Before runs, or if that is null, when the rule returns.
  /// \p Pointer tells whether they are used as such, so that there must be one.
  void loadFrom(const HeldPointer &P, int64_t Size, bool Pointer,
                const Instruction *Before, Pointers &To) {
    switch (P.To.Kind) {
    case RuleMemory::Argument:
    case RuleMemory::Loaded:
    case RuleMemory::Global: {
      bool Replaced = Before && isReplacedArgument(P, Size, *Before);
      if (!Replaced)
        loadProgram(P.To, P.Offset, Size, !Pointer, To);
      loadStored(P.To, P.Offset, Size, Before, To, Replaced);
      break;
    }
    case RuleMemory::Unknown:
      insert(To, anyPointer(!Pointer));
      return;
    case RuleMemory::Original:
      insert(To, {any(), P.To, any(), !Pointer});
      return;
    case RuleMemory::Constant:
      if (!P.To.Object) {
        // Nothing is loaded through a null pointer.
        insert(To, {any(), P.To, any()});
      } else if (auto GV = dyn_cast<GlobalVariable>(P.To.Object)) {
        if (GV->hasDefinitiveInitializer())
          selectConstant(GV->getInitializer(), 0, P.Offset, Size, To);
        else
          loadProgram(P.To, P.Offset, Size, !Pointer, To);
      }
      return;
    case RuleMemory::Number:
      insert(To, {any(), {RuleMemory::Number}, any()});
      return;
    case RuleMemory::Shadow:
      insert(To, {any(), inShadows(), any(), !Pointer});
      loadStored(P.To, P.Offset, Size, Before, To);
      break;
    case RuleMemory::Tape:
      select(Augmented->Tape[P.To.Arg], P.Offset, Size, To);
      if (Augmented->Given[P.To.Arg])
        insert(To, {any(), {RuleMemory::Original}, any(), !Pointer});
      if (isShadow(P.To))
        insert(To, {any(), inShadows(), any(), !Pointer});
      loadStored(P.To, P.Offset, Size, Before, To);
      break;
    case RuleMemory::Local:
      loadStored(P.To, P.Offset, Size, Before, To);
      break;
    }
    loadStored({RuleMemory::Unknown}, any(), Size, Before, To);
  }

  /// Whether \p M is memory that a shadow leads to. The program can have
  /// written there since the augmented forward pass allocated it.
  bool isShadow(const RuleMemory &M) const {
    return M.Kind == RuleMemory::Shadow ||
           (M.Kind == RuleMemory::Tape && Augmented->InShadow[M.Arg]);
  }

  /// Whether one instruction has always written the \p Size bytes that \p P
  /// points to in an argument when \p Before runs.
  bool isReplacedArgument(const HeldPointer &P, int64_t Size,
                          const Instruction &Before) const {
    if (P.To.Kind != RuleMemory::Argument || !isExact(P.Offset))
      return false;
    return any_of(F.args(), [&](const Argument &Arg) {
      return Parameters[Arg.getArgNo()] == (int)P.To.Arg &&
             isAlreadyWritten(Before, &Arg, P.Offset.Start, Size);
    });
  }

  /// Whether \p A and \p B can be the same memory. What a parameter declared
  /// __restrict says of others holds only within a pass, \p Within.
  bool mayBeSame(const RuleMemory &A, const RuleMemory &B,
                 bool Within = true) const {
    if (A == B)
      return true;
    if (isShadow(A) && isShadow(B))
      return !Within ||
             none_of(std::initializer_list<const RuleMemory *>{&A, &B},
                     [&](const RuleMemory *M) {
                       return M->Kind == RuleMemory::Shadow && M->Arg &&
                              Restrict[Restrict.size() / 2 + M->Arg - 1];
                     });
    if (!A.isShared() || !B.isShared() ||
        (A.Kind == RuleMemory::Global && B.Kind == RuleMemory::Global))
      return false;
    for (const RuleMemory *M : {&A, &B})
      if (M->Kind == RuleMemory::Argument && Restrict[M->Arg])
        return false;
    return true;
  }

  /// The instructions that run only after \p By, which writes to \p Ptr, and
  /// write the \p Size bytes at \p Distance from there again.
  const std::vector<const Instruction *> &replacementsOf(const Instruction *By,
                                                         const Value *Ptr,
                                                         int64_t Distance,
                                                         int64_t Size) {
    auto Known = Replacements.try_emplace({By, Distance, Size});
    auto &Found = Known.first->second;
    // Otherwise it can run again after them.
    if (!Known.second || !runsOnce(By->getParent()))
      return Found;
    auto Base = baseOf(Ptr);
    auto Writes = CertainWrites.find(Base.first);
    int64_t Start = Base.second + Distance;
    if (Writes != CertainWrites.end())
      for (const Write &W : Writes->second)
        if (W.I != By && W.Start <= Start && Start + Size <= W.Start + W.Size &&
            DT.dominates(By, W.I))
          Found.push_back(W.I);
    return Found;
  }

  /// Whether every call that runs \p Before, or if that is null, that returns,
  /// has by then written something else where \p S was stored.
  bool isReplaced(const StoredPointer &S, const Instruction *Before) const {
    if (!S.Replacing)
      return false;
    if (Before)
      return any_of(*S.Replacing, [&](const Instruction *I) {
        return DT.dominates(I, Before);
      });
    return isOverwritten(*S.By, addressIn(*S.By), S.Distance, sizeOf(S.P));
  }

  /// The address that a store or a copy writes to.
  static const Value *addressIn(const Instruction &I) {
    if (auto Store = dyn_cast<StoreInst>(&I))
      return Store->getPointerOperand();
    if (auto RMW = dyn_cast<AtomicRMWInst>(&I))
      return RMW->getPointerOperand();
    if (auto CX = dyn_cast<AtomicCmpXchgInst>(&I))
      return CX->getPointerOperand();
    return cast<AnyMemIntrinsic>(I).getDest();
  }

  /// Whether no call stores \p S before it runs \p Before.
  bool isLater(const StoredPointer &S, const Instruction *Before) const {
    return S.By && Before && S.By != Before && runsOnce(S.By->getParent()) &&
           DT.dominates(Before, S.By);
  }

  /// Whether \p V is computed from what it is given by addition and
  /// multiplication only.
  static bool isCount(const Value &V, unsigned Depth = 0) {
    if (isa<Argument>(V) || isa<Constant>(V) || isa<LoadInst>(V))
      return true;
    auto I = dyn_cast<Instruction>(&V);
    if (Depth > 8 || !I ||
        !(isa<ZExtInst>(I) || isa<SExtInst>(I) || isa<TruncInst>(I) ||
          I->getOpcode() == Instruction::Add ||
          I->getOpcode() == Instruction::Sub ||
          I->getOpcode() == Instruction::Mul))
      return false;
    return all_of(I->operands(),
                  [&](const Use &U) { return isCount(*U, Depth + 1); });
  }
  /// Whether \p I, an integer that is loaded or computed from ones that the
  /// program has, is no address or a part of one, whatever those are.
  bool isNumber(const Instruction &I) const {
    // Anything else with fewer bits than an address can be a part of a copy.
    bool Small = I.getType()->getScalarSizeInBits() < PointerSize * 8;
    switch (I.getOpcode()) {
    case Instruction::Load:
      return Small && hasIntegerType(I);
    case Instruction::Trunc:
      return isa<LoadInst>(I.getOperand(0)) &&
             hasIntegerType(*cast<LoadInst>(I.getOperand(0)));
    // An address can be divided and multiplied to round it.
    case Instruction::Mul:
      return !Small && isCount(*I.getOperand(0)) && isCount(*I.getOperand(1));
    case Instruction::Shl: {
      auto By = dyn_cast<ConstantInt>(I.getOperand(1));
      return !Small && By && By->getValue().ule(3) && isCount(*I.getOperand(0));
    }
    default:
      return false;
    }
  }
  /// The type of what \p I accesses, as the program declares it. Empty if that
  /// is not known, as in a program that is not optimized.
  static StringRef declaredType(const Instruction &I) {
    const MDNode *Tag = I.getMetadata(LLVMContext::MD_tbaa);
    if (Tag && Tag->getNumOperands() >= 3 && isa<MDNode>(Tag->getOperand(0)))
      Tag = dyn_cast<MDNode>(Tag->getOperand(1));
    auto Name = Tag && Tag->getNumOperands()
                    ? dyn_cast_or_null<MDString>(Tag->getOperand(0))
                    : nullptr;
    return Name ? Name->getString() : "";
  }
  static bool hasIntegerType(const Instruction &I) {
    StringRef Name = declaredType(I);
    // The type of a scalar that begins with _ZTS is an enumeration.
    return startsWith(Name, "_ZTS") || StringSwitch<bool>(Name)
                                           .Case("bool", true)
                                           .Case("short", true)
                                           .Case("int", true)
                                           .Case("long", true)
                                           .Case("long long", true)
                                           .Default(false);
  }
  /// Whether \p Copy was a loop over floating-point numbers.
  static bool copiesNumbers(const Instruction &Copy) {
    return Copy.hasMetadata(CopiesNumbers) ||
           (isa<AnyMemTransferInst>(Copy) &&
            StringSwitch<bool>(declaredType(Copy))
                .Case("float", true)
                .Case("double", true)
                .Case("long double", true)
                .Default(false));
  }

  /// Add to \p To what the rule stored in the \p Size bytes from \p Offset of
  /// \p M. \p Before is as for loadFrom. \p Replaced tells that none of what
  /// the program had there is left.
  void loadStored(const RuleMemory &M, ByteOffset Offset, int64_t Size,
                  const Instruction *Before, Pointers &To,
                  bool Replaced = false) const {
    // Memory of the rule's own is no other.
    bool Alone = !M.isShared() && !isShadow(M);
    auto Next = Alone ? Memory.find(M) : Memory.begin();
    auto End = Next != Memory.end() && Alone ? std::next(Next) : Memory.end();
    for (; Next != End && (Alone || Next->first.Kind <= RuleMemory::Tape);
         ++Next) {
      const auto &Stored = *Next;
      const RuleMemory &In = Stored.first;
      if (!mayBeSame(In, anyFrom(M), /*Within*/ false))
        continue;
      // What follows a pass can use another pointer than a parameter.
      bool Within = !Before || mayBeSame(In, anyFrom(M));
      // Where in it can be compared only for what is one piece of memory.
      bool Same = In == anyFrom(M) && M.Kind != RuleMemory::Loaded &&
                  M.Kind != RuleMemory::Unknown &&
                  (M.Kind != RuleMemory::Shadow || M.Arg);
      Pointers Found;
      for (const StoredPointer &S : Stored.second) {
        Work++;
        if ((!Within && S.By) || isOutdated(S.P))
          continue;
        // What is loaded from memory of the program is a pointer in any case,
        // and so is what could be one.
        if (M.isShared() && M.Kind != RuleMemory::Unknown && !Replaced &&
            (S.P.To.Kind == RuleMemory::Number || S.P.Guess || isNull(S.P)))
          continue;
        if (M.Kind == RuleMemory::Shadow && S.P.Guess &&
            S.P.To.Kind == RuleMemory::Unknown)
          continue;
        HeldPointer P = S.P;
        P.Int = nullptr;
        P.First = {};
        if (!Same)
          P.At = any();
        else if (!mayOverlap({P.At, PointerSize}, {Offset, Size}))
          continue;
        if (!is_contained(Found, P) && !isReplaced(S, Before) &&
            !isLater(S, Before))
          insert(Found, P);
      }
      select(Found, Same ? Offset : any(), Size, To);
    }
  }

  /// Note that \p Stored is written by \p I to where \p P points.
  void storeTo(const HeldPointer &P, HeldPointer Stored, const Instruction &I) {
    if (P.To.Kind == RuleMemory::Constant || P.To.Kind == RuleMemory::Number ||
        P.To.Kind == RuleMemory::Original)
      return;
    StoredPointer S = {Stored, &I};
    if (isExact(Stored.At) && (isa<StoreInst>(I) || isa<AnyMemIntrinsic>(I))) {
      S.Distance = Stored.At.Start;
      S.Replacing =
          &replacementsOf(&I, addressIn(I), S.Distance, sizeOf(Stored));
    }
    S.P.At = plus(P.Offset, Stored.At);
    if (Stored.Int)
      S.P.First = runsOnce(I.getParent()) ? P.Offset : any();
    auto &In = Memory[P.To.Kind == RuleMemory::Unknown
                          ? RuleMemory{RuleMemory::Unknown}
                          : anyFrom(P.To)];
    if (In.size() >= 256) {
      S.By = nullptr;
      S.Distance = -1;
      S.Replacing = nullptr;
      S.P.At = S.P.Offset = any();
      S.P.Int = nullptr;
      S.P.First = {};
      if (S.P.To.Kind == RuleMemory::Loaded)
        S.P.To.From = any();
    }
    Work += In.size();
    for (const StoredPointer &Known : In)
      if (Known.P == S.P && Known.By == S.By && Known.Distance == S.Distance)
        return;
    In.push_back(S);
    Changed = true;
  }

  /// The memory that parameter \p Idx is the address of, if it belongs to a
  /// shadow.
  RuleMemory shadowOf(unsigned Idx) const {
    int Of = shadowedArgument(F, Parameters, Idx);
    return {RuleMemory::Shadow, Of < 0 ? 0 : (unsigned)Of + 1};
  }

  /// The pointers that \p V is or holds.
  Pointers held(const Value *V) {
    Pointers Found;
    if (auto I = dyn_cast<Instruction>(V)) {
      auto Known = Values.find(I);
      if (Known != Values.end())
        return Known->second;
    } else if (auto Arg = dyn_cast<llvm::Argument>(V)) {
      int Of = Parameters[Arg->getArgNo()];
      ByteOffset At = Arg->getType()->isPointerTy() ? ByteOffset() : any();
      ByteOffset Held = Arg->getType()->isIntegerTy() ? ByteOffset() : At;
      if (Of < 0 && TakesTape && Arg->getArgNo() + 1 == F.arg_size()) {
        if (Augmented && !Augmented->Tape.empty())
          Found = Augmented->Tape[BatchedRule::Returned];
        else
          insert(Found, anyPointer());
      } else if (mayHoldPointer(Arg->getType())) {
        // A parameter that is smaller than an address is none.
        if (Arg->getType()->isIntOrIntVectorTy() &&
            (int64_t)DL.getTypeStoreSize(Arg->getType()) < PointerSize)
          return Found;
        if (Of < 0)
          insert(Found, {Held, shadowOf(Arg->getArgNo()), At,
                         Arg->getType()->isIntOrIntVectorTy()});
        else if (Arg->getType()->isIntOrIntVectorTy())
          insert(
              Found,
              {Held, {RuleMemory::Unknown, Arg->getArgNo() + 1}, Held, true});
        else if (Arg->hasByValAttr())
          insert(Found, {{}, {RuleMemory::Local, 0, Arg}, {}});
        else
          insert(Found, {At, {RuleMemory::Argument, (unsigned)Of}, At});
      }
    } else if (V->getType()->isPointerTy()) {
      APInt Offset(DL.getIndexTypeSizeInBits(V->getType()), 0);
      const Value *Base = V->stripAndAccumulateConstantOffsets(
          DL, Offset, /*AllowNonInbounds*/ true);
      if (auto GA = dyn_cast<GlobalAlias>(Base))
        if (auto Aliasee = GA->getAliaseeObject())
          Base = Aliasee;
      ByteOffset At = {Offset.getSExtValue()};
      auto GV = dyn_cast<GlobalVariable>(Base);
      if (isa<ConstantPointerNull>(Base))
        insert(Found, {{}, {RuleMemory::Constant}, At});
      // A program that optimizes an empty vector computes with null + length.
      else if (isa<UndefValue>(Base) || numberIn(Base))
        insert(Found, {{}, {RuleMemory::Constant}, any()});
      else if (isa<Function>(Base) || (GV && GV->isConstant()))
        insert(Found, {{}, {RuleMemory::Constant, 0, Base}, At});
      else if (GV)
        insert(Found, {{}, {RuleMemory::Global, 0, GV}, At});
      else
        insert(Found, {{}, {RuleMemory::Unknown}, any()});
    } else if (auto CA = dyn_cast<ConstantAggregate>(V)) {
      for (const Use &Element : CA->operands())
        if (mayHoldPointer(Element->getType()))
          for (HeldPointer P : contents(Element)) {
            P.At = any();
            insert(Found, P);
          }
    } else if (isa<ConstantExpr>(V)) {
      // Arithmetic with the address of a variable.
      insert(Found, anyPointer());
    } else if (auto C = dyn_cast<Constant>(V)) {
      if (!V->getType()->isIntOrIntVectorTy() &&
          (C->isNullValue() || isa<UndefValue>(C)))
        insert(Found, {any(), {RuleMemory::Constant}, any()});
    }
    return Found;
  }

  /// The small number that \p V is as a constant pointer, or null.
  static const ConstantInt *numberIn(const Value *V) {
    auto Address = dyn_cast<ConstantExpr>(V);
    auto Number = Address && Address->getOpcode() == Instruction::IntToPtr
                      ? dyn_cast<ConstantInt>(Address->getOperand(0))
                      : nullptr;
    return Number && Number->getValue().ult(4096) ? Number : nullptr;
  }

  /// What is in memory where \p V is stored: the pointers it holds, or else a
  /// null pointer or a number.
  Pointers contents(const Value *V) {
    Pointers Found = held(V);
    // Nothing is known of this pointer yet.
    if (Found.empty() && V->getType()->isPtrOrPtrVectorTy() &&
        !isa<Constant>(V))
      return Found;
    if (Found.empty()) {
      auto C = dyn_cast<Constant>(V);
      bool Null = C && (C->isNullValue() || isa<UndefValue>(C));
      insert(
          Found,
          {any(), {Null ? RuleMemory::Constant : RuleMemory::Number}, any()});
      if ((int64_t)DL.getTypeStoreSize(V->getType()) <= PointerSize)
        Found[0].At = {};
    }
    return Found;
  }

  /// Find what every value and the memory of the rule's own holds. Return
  /// false if that is too much.
  bool findPointers() {
    // The previous pass can have left pointers elsewhere than in the tape. What
    // it left in memory of the program, the program has.
    auto add = [&](const RuleMemory &M, ArrayRef<HeldPointer> Ps,
                   bool Earlier = true) {
      for (const HeldPointer &P : Ps) {
        Memory[M].push_back({P});
        Memory[M].back().Earlier = Earlier;
      }
    };
    if (Augmented && Augmented->Tape.empty()) {
      add({RuleMemory::Unknown}, anyPointer());
    } else if (Augmented) {
      add(inShadows(), Augmented->Tape[BatchedRule::Shadows]);
      add({RuleMemory::Unknown}, Augmented->Tape[BatchedRule::AnyMemory]);
    }
    // Each call has its own copy of a byval argument.
    for (Argument &Arg : F.args())
      if (Arg.hasByValAttr() && Parameters[Arg.getArgNo()] >= 0)
        add({RuleMemory::Local, 0, &Arg},
            HeldPointer{any(),
                        {RuleMemory::Loaded,
                         (unsigned)Parameters[Arg.getArgNo()], nullptr, any()},
                        {}},
            /*Earlier*/ false);
    do {
      do {
        Changed = false;
        for (BasicBlock *BB : Returning)
          for (Instruction &I : *BB) {
            findValue(I);
            eachStored(I, [&](const HeldPointer &P, const HeldPointer &Stored) {
              storeTo(P, Stored, I);
            });
            auto Store = dyn_cast<StoreInst>(&I);
            if (isa<AnyMemTransferInst>(I) ||
                (Store &&
                 Store->getValueOperand()->getType()->isFPOrFPVectorTy()))
              for (const HeldPointer &P : held(addressIn(I)))
                Changed |= HasNumbers.insert(P.To).second;
            if (Work > MaxWork)
              return false;
          }
      } while (Changed);
      // Look at what is missing only when nothing else is found, so that it
      // does not depend on the order of the blocks.
      for (BasicBlock *BB : Returning)
        for (Instruction &I : *BB)
          if (I.getOpcode() == Instruction::Sub &&
              !isa<ConstantInt>(I.getOperand(1)) &&
              none_of(I.operands(), [&](const Use &U) { return isOpen(U); }) &&
              !isDistance(I)) {
            // An integer is an address if one is subtracted from it.
            bool Address = any_of(held(I.getOperand(1)), [](const auto &P) {
              return !P.Guess && !isNull(P);
            });
            for (const Use &U : I.operands())
              for (const HeldPointer &P : held(U))
                Changed |=
                    insert(Values[&I],
                           {{},
                            P.To,
                            any(),
                            P.Guess && !(Address && U.getOperandNo() == 0)});
          }
      if (Changed)
        continue;
      for (BasicBlock *BB : Returning)
        for (Instruction &I : *BB) {
          // A pointer that comes from nowhere, or from a number, may be any.
          if (I.getType()->isPtrOrPtrVectorTy() && isLost(Values[&I]))
            Changed |= insert(Values[&I], anyPointer());
        }
    } while (Changed);
    return true;
  }

  /// Find the pointers that \p I returns.
  void findValue(Instruction &I) {
    Type *T = I.getType();
    if (!mayHoldPointer(T))
      return;
    Pointers Found;
    findValue(I, Found);
    for (HeldPointer P : Found) {
      // An integer that is no pointer is any number.
      if (T->isIntOrIntVectorTy() && (P.To.Kind == RuleMemory::Number ||
                                      isNull(P) || (P.Guess && isNumber(I))))
        continue;
      if (T->isPtrOrPtrVectorTy())
        P.Guess = false;
      // It is all of a small value, or a part of the pointer is.
      if ((T->isPointerTy() || T->isIntegerTy()) &&
          (int64_t)DL.getTypeStoreSize(T) <= PointerSize)
        P.At = {};
      Changed |= insert(Values[&I], P);
    }
  }

  /// Whether \p V is an address as an integer of which nothing is known yet.
  bool isOpen(const Value *V) {
    auto Int = dyn_cast<PtrToIntInst>(V);
    return Int && held(Int->getPointerOperand()).empty();
  }

  /// How far \p GEP moves an address.
  ByteOffset distanceOf(const GetElementPtrInst &GEP) const {
    if (GEP.getType()->isVectorTy())
      return any();
    ByteOffset By;
    for (auto GTI = gep_type_begin(GEP), End = gep_type_end(GEP); GTI != End;
         ++GTI) {
      auto Number = dyn_cast<ConstantInt>(GTI.getOperand());
      if (StructType *ST = GTI.getStructTypeOrNull()) {
        By = plus(By, {(int64_t)DL.getStructLayout(ST)->getElementOffset(
                          Number->getZExtValue())});
        continue;
      }
      TypeSize Each = DL.getTypeAllocSize(GTI.getIndexedType());
      if (Each.isScalable())
        return any();
      int64_t Size = Each.getFixedValue();
      if (Number)
        By = plus(By, {Size * Number->getSExtValue()});
      else if (Size)
        // The index can be a multiple of a size as well.
        By = plus(
            By, {0, Size << std::min(16u, computeKnownBits(GTI.getOperand(), DL)
                                              .countMinTrailingZeros())});
    }
    return By;
  }

  void findValue(const Instruction &I, Pointers &Found) {
    // Add what V holds, moved by some bytes both where it is and points to.
    auto addAll = [&](const Value *V, ByteOffset At, ByteOffset By) {
      for (HeldPointer P : held(V))
        insert(Found, {plus(P.At, At), P.To, plus(P.Offset, By), P.Guess});
    };
    if (isa<AllocaInst>(I)) {
      insert(Found, {{}, {RuleMemory::Local, 0, &I}, {}});
    } else if (auto GEP = dyn_cast<GetElementPtrInst>(&I)) {
      addAll(GEP->getPointerOperand(), {}, distanceOf(*GEP));
      // An address can be kept as its distance from another.
      for (const Use &Idx : GEP->indices())
        if (!isa<Constant>(Idx))
          for (const HeldPointer &P : held(Idx))
            if (!P.Guess)
              insert(Found, {any(), P.To, any()});
    } else if (auto Load = dyn_cast<LoadInst>(&I)) {
      for (const HeldPointer &P : held(Load->getPointerOperand()))
        loadFrom(P, DL.getTypeStoreSize(I.getType()).getKnownMinValue(),
                 I.getType()->isPtrOrPtrVectorTy(), &I, Found);
    } else if (auto RMW = dyn_cast<AtomicRMWInst>(&I)) {
      for (const HeldPointer &P : held(RMW->getPointerOperand()))
        loadFrom(P, AnySize, /*Pointer*/ false, &I, Found);
    } else if (auto CX = dyn_cast<AtomicCmpXchgInst>(&I)) {
      for (const HeldPointer &P : held(CX->getPointerOperand()))
        loadFrom(P, AnySize, /*Pointer*/ false, &I, Found);
    } else if (auto EV = dyn_cast<ExtractValueInst>(&I)) {
      const Value *Agg = EV->getAggregateOperand();
      select(held(Agg), offsetIn(Agg->getType(), EV->getIndices()),
             DL.getTypeStoreSize(I.getType()), Found);
    } else if (auto IV = dyn_cast<InsertValueInst>(&I)) {
      ByteOffset At = offsetIn(I.getType(), IV->getIndices());
      const Value *V = IV->getInsertedValueOperand();
      int64_t Size = DL.getTypeStoreSize(V->getType());
      for (const HeldPointer &P : isa<UndefValue>(IV->getAggregateOperand())
                                      ? Pointers()
                                      : held(IV->getAggregateOperand()))
        if (!isExact(P.At) || P.At.Start < At.Start ||
            P.At.Start + PointerSize > At.Start + Size)
          insert(Found, P);
      addAll(V, At, {});
    } else if (isa<PHINode>(I) || isa<FreezeInst>(I) || isa<BitCastInst>(I) ||
               isa<AddrSpaceCastInst>(I) || isa<PtrToIntInst>(I) ||
               isa<IntToPtrInst>(I)) {
      for (const Use &U : I.operands())
        addAll(U, {}, {});
    } else if (auto Sel = dyn_cast<SelectInst>(&I)) {
      addAll(Sel->getTrueValue(), {}, {});
      addAll(Sel->getFalseValue(), {}, {});
    } else if (auto CB = dyn_cast<CallBase>(&I)) {
      if (allocates(*CB)) {
        insert(Found, {{}, {RuleMemory::Local, 0, &I}, {}});
      } else if (auto Same = CB->getReturnedArgOperand()) {
        addAll(Same, {}, {});
      } else if (isa<IntrinsicInst>(CB)) {
        for (const Use &U : CB->args()) {
          addAll(U, any(), any());
          if (CB->mayReadFromMemory() && U->getType()->isPtrOrPtrVectorTy())
            for (const HeldPointer &P : held(U))
              loadFrom(P, AnySize, I.getType()->isPtrOrPtrVectorTy(), &I,
                       Found);
        }
      } else {
        insert(Found, anyPointer(I.getType()->isIntOrIntVectorTy()));
      }
    } else if (I.getOpcode() == Instruction::Add &&
               isa<ConstantInt>(I.getOperand(1))) {
      addAll(I.getOperand(0), {},
             {cast<ConstantInt>(I.getOperand(1))->getSExtValue()});
    } else if (I.getOpcode() == Instruction::Sub &&
               isa<ConstantInt>(I.getOperand(1))) {
      addAll(I.getOperand(0), {},
             {-cast<ConstantInt>(I.getOperand(1))->getSExtValue()});
    } else if (I.getOpcode() == Instruction::Sub) {
      // Whether this is the distance of two addresses in the same memory, which
      // is a number, can be told once all is known of them.
    } else if (isa<BinaryOperator>(I) || isa<CastInst>(I) ||
               isa<ExtractElementInst>(I) || isa<InsertElementInst>(I) ||
               isa<ShuffleVectorInst>(I)) {
      // Arithmetic with an address, or a vector of some.
      for (const Use &U : I.operands())
        addAll(U, any(), any());
    } else {
      insert(Found, anyPointer());
    }
  }

  /// \p M without which pointer in an argument or a variable, or which integer,
  /// leads there.
  static RuleMemory anyFrom(RuleMemory M) {
    M.From = {};
    if (M.Kind == RuleMemory::Unknown && M.Arg)
      M.Arg = 1;
    return M;
  }

  /// Whether \p M is one piece of memory. One instruction can allocate
  /// several, and a shadow lead to several.
  bool isOne(const RuleMemory &M) const {
    switch (M.Kind) {
    case RuleMemory::Argument:
    case RuleMemory::Global:
      return true;
    case RuleMemory::Loaded:
      return isExact(M.From);
    case RuleMemory::Shadow:
      return M.Arg;
    case RuleMemory::Local: {
      auto I = dyn_cast_or_null<Instruction>(M.Object);
      return !I || runsOnce(I->getParent());
    }
    case RuleMemory::Tape:
      return Augmented->One[M.Arg];
    default:
      return false;
    }
  }

  /// The object that \p V, an address or one as an integer, is loaded from a
  /// member of, or null.
  static const Value *memberOf(const Value *V) {
    if (auto Int = dyn_cast<PtrToIntInst>(V))
      V = Int->getPointerOperand();
    auto Load = dyn_cast<LoadInst>(V);
    return Load ? Load->getPointerOperand()->stripInBoundsConstantOffsets()
                : nullptr;
  }

  /// Whether \p I subtracts or compares two addresses in the same memory.
  bool isDistance(const Instruction &I) {
    // Not a multiple of one, or the sum of two.
    if (any_of(I.operands(), [&](const Use &U) {
          return isa<BinaryOperator>(U) && canBeNumber(U);
        }))
      return false;
    // Like the begin and the end of a vector.
    const Value *Object = memberOf(I.getOperand(0));
    bool Members = Object && Object == memberOf(I.getOperand(1));
    std::set<RuleMemory> Of;
    for (const Use &U : I.operands()) {
      Pointers Ps = held(U);
      if (Ps.empty())
        return false;
      for (const HeldPointer &P : Ps) {
        if (P.Guess ||
            !(isOne(P.To) || (Members && P.To.Kind == RuleMemory::Loaded)))
          return false;
        Of.insert(anyFrom(P.To));
      }
    }
    return Of.size() == 1;
  }

  /// Whether \p V can be an address.
  bool holdsAddress(const Value *V) {
    return any_of(held(V), [](const HeldPointer &P) {
      return P.To.Kind != RuleMemory::Number && !isNull(P);
    });
  }

  /// Whether \p Mask leaves all but the lowest bits of an address.
  static bool isAlignment(const Value *Mask) {
    auto C = dyn_cast<ConstantInt>(Mask);
    return C && C->getValue().isNegatedPowerOf2();
  }

  /// Whether \p V, an integer or a pointer that can be an address, can also be
  /// a number other than zero: the size of a vector that grows, what is added
  /// as an integer to an address that can be null, or on another way or at
  /// another place in a table something that is no pointer.
  bool canBeNumber(const Value *V) {
    if (!V->getType()->isPointerTy() &&
        !(V->getType()->isIntegerTy() && holdsAddress(V)))
      return false;
    // Whether each is an address that something else moves.
    SmallSetVector<std::pair<const Value *, unsigned>, 8> Todo;
    Todo.insert({V, 0});
    for (size_t i = 0; i < Todo.size(); i++) {
      auto [Next, Moved] = Todo[i];
      if (i >= 64)
        return true;
      const bool Pointer = Next->getType()->isPointerTy();
      if (Pointer && any_of(held(Next), [&, Moved = Moved](const auto &P) {
            return P.To.Kind == RuleMemory::Number || (Moved && isNull(P));
          }))
        return true;
      if (Pointer && isa<Constant>(Next)) {
        if (numberIn(Next))
          return true;
      } else if (!Pointer && !holdsAddress(Next)) {
        auto C = dyn_cast<Constant>(Next);
        if (Moved || !C || !(C->isNullValue() || isa<UndefValue>(C)))
          return true;
      } else if (isa<PtrToIntInst>(Next) || isa<IntToPtrInst>(Next) ||
                 (Pointer && isa<GetElementPtrInst>(Next))) {
        Todo.insert({cast<Instruction>(Next)->getOperand(0), Moved});
      } else if (auto Load = dyn_cast<LoadInst>(Next)) {
        for (const HeldPointer &P : held(Load->getPointerOperand())) {
          // What is not the rule's own is an address of the program.
          if (P.To.Kind != RuleMemory::Local)
            continue;
          if (!Pointer && (!isExact(P.Offset) || HasNumbers.count(P.To)))
            return true;
          for (const StoredPointer &S : Memory[P.To])
            if (auto Store = dyn_cast_or_null<StoreInst>(S.By))
              if (mayOverlap({S.P.At, PointerSize}, {P.Offset, PointerSize}) &&
                  (Store->getValueOperand()->getType()->isIntegerTy() ||
                   Store->getValueOperand()->getType()->isPointerTy()))
                Todo.insert({Store->getValueOperand(), Moved});
        }
      } else if (isa<PHINode, FreezeInst>(Next)) {
        for (const Value *Op : cast<Instruction>(Next)->operand_values())
          Todo.insert({Op, Moved});
      } else if (auto Select = dyn_cast<SelectInst>(Next)) {
        Todo.insert({Select->getTrueValue(), Moved});
        Todo.insert({Select->getFalseValue(), Moved});
      } else if (auto Op = dyn_cast<BinaryOperator>(Next)) {
        // It is an address only if it is one that something else moves, or that
        // is aligned.
        const bool First = holdsAddress(Op->getOperand(0)),
                   Second = holdsAddress(Op->getOperand(1));
        const auto Code = Op->getOpcode();
        const bool Aligns =
            Code == Instruction::And && isAlignment(Op->getOperand(First));
        if (First == Second ||
            !(Code == Instruction::Add || Code == Instruction::Or || Aligns ||
              (Code == Instruction::Sub && First)))
          return true;
        Todo.insert({Op->getOperand(First ? 0 : 1), Aligns ? Moved : 1});
      } else if (auto Mask = dyn_cast<IntrinsicInst>(Next);
                 Mask && Mask->getIntrinsicID() == Intrinsic::ptrmask) {
        if (!isAlignment(Mask->getArgOperand(1)))
          return true;
        Todo.insert({Mask->getArgOperand(0), Moved});
      } else if (!Pointer) {
        return true;
      }
    }
    return false;
  }

  ByteOffset offsetIn(Type *T, ArrayRef<unsigned> Indices) const {
    SmallVector<Value *, 4> Path;
    auto Int = Type::getInt32Ty(T->getContext());
    Path.push_back(ConstantInt::get(Int, 0));
    for (unsigned Idx : Indices)
      Path.push_back(ConstantInt::get(Int, Idx));
    return {DL.getIndexedOffsetInType(T, Path)};
  }

  static bool isReallocation(const CallBase &CB) {
    StringRef Name = getFuncNameFromCall(&CB);
    return Name == "realloc" || Name == "reallocarray";
  }
  /// Whether \p CB returns memory of the rule's own.
  bool allocates(const CallBase &CB) const {
    return isAllocationCall(&CB, TLI) || isReallocation(CB);
  }

  /// The constant number of bytes that \p Copy copies, or any.
  static int64_t sizeOf(const AnyMemIntrinsic &Copy) {
    if (auto Length = dyn_cast<ConstantInt>(Copy.getLength()))
      return Length->getLimitedValue(AnySize);
    return AnySize;
  }

  /// Call \p Store with every pointer that \p I may store: where it points that
  /// it is stored to, and the pointer.
  template <typename T> void eachStored(Instruction &I, T &&Store) {
    // Int is what is there afterwards, if that is not V.
    auto store = [&](const Value *Ptr, const Value *V,
                     const Value *Int = nullptr) {
      // An integer that is stored as a pointer is still one.
      if (auto Small = numberIn(V))
        V = Small;
      if (auto Address = dyn_cast<IntToPtrInst>(V))
        if ((int64_t)DL.getTypeStoreSize(Address->getSrcTy()) == PointerSize)
          V = Address->getOperand(0);
      if (!mayHoldPointer(V->getType()))
        return;
      Pointers Stored = contents(V);
      const bool Number = canBeNumber(V);
      for (HeldPointer &S : Stored)
        if (S.Guess || Number ||
            ((S.To.Kind == RuleMemory::Number || isNull(S)) &&
             V->getType()->isIntOrIntVectorTy()))
          S.Int = Int ? Int : V;
      if (Number && all_of(Stored, isNull))
        insert(Stored, {{}, {RuleMemory::Number}, any(), false, V});
      for (const HeldPointer &P : held(Ptr))
        for (const HeldPointer &S : Stored)
          Store(P, S);
    };
    if (auto SI = dyn_cast<StoreInst>(&I)) {
      store(SI->getPointerOperand(), SI->getValueOperand());
    } else if (auto RMW = dyn_cast<AtomicRMWInst>(&I)) {
      store(RMW->getPointerOperand(), RMW->getValOperand(), RMW);
    } else if (auto CX = dyn_cast<AtomicCmpXchgInst>(&I)) {
      store(CX->getPointerOperand(), CX->getNewValOperand());
    } else if (auto Copy = dyn_cast<AnyMemTransferInst>(&I)) {
      if (copiesNumbers(I))
        return;
      Pointers Copied;
      for (const HeldPointer &P : held(Copy->getSource()))
        loadFrom(P, sizeOf(*Copy), /*Pointer*/ false, &I, Copied);
      for (const HeldPointer &P : held(Copy->getDest()))
        for (HeldPointer S : Copied) {
          if (S.Guess || S.Int || S.To.Kind == RuleMemory::Number)
            S.Int = &I;
          Store(P, S);
        }
    } else if (auto Set = dyn_cast<AnyMemSetInst>(&I)) {
      auto C = dyn_cast<Constant>(Set->getValue());
      auto Kind =
          C && C->isNullValue() ? RuleMemory::Constant : RuleMemory::Number;
      for (const HeldPointer &P : held(Set->getDest()))
        Store(P, HeldPointer{any(), {Kind}, any()});
    } else if (auto CB = dyn_cast<CallBase>(&I)) {
      const HeldPointer New = {{}, {RuleMemory::Local, 0, &I}, {}};
      const HeldPointer Null = {any(), {RuleMemory::Constant}, {}};
      if (isReallocation(*CB)) {
        Pointers Old;
        for (const HeldPointer &P : held(CB->getArgOperand(0)))
          loadFrom(P, AnySize, /*Pointer*/ false, &I, Old);
        for (HeldPointer P : Old) {
          if (P.Guess || P.Int || P.To.Kind == RuleMemory::Number)
            P.Int = &I;
          Store(New, P);
        }
        Store(New, Null);
        return;
      }
      if (getFuncNameFromCall(CB) == "posix_memalign") {
        for (const HeldPointer &P : held(CB->getArgOperand(0)))
          Store(P, New);
        Store(New, Null);
        return;
      }
      if (allocates(*CB))
        Store(New, Null);
      if (startsWith(getFuncNameFromCall(CB), "frexp"))
        for (const HeldPointer &P : held(CB->getArgOperand(1)))
          Store(P, {{}, {RuleMemory::Number}, any(), false, &I});
      // BLAS writes numbers.
      if (extractBLAS(getFuncNameFromCall(CB)))
        for (unsigned i = 0; i < CB->arg_size(); i++)
          if (CB->getArgOperand(i)->getType()->isPtrOrPtrVectorTy() &&
              !isReadOnly(CB, i))
            for (const HeldPointer &P : held(CB->getArgOperand(i)))
              Store({P.At, P.To, any()},
                    HeldPointer{any(), {RuleMemory::Number}, any()});
    }
  }

  /// The address that \p Ptr is a constant number of bytes from, and that
  /// number.
  std::pair<const Value *, int64_t> baseOf(const Value *Ptr) const {
    APInt Offset(DL.getIndexTypeSizeInBits(Ptr->getType()), 0);
    const Value *Base = Ptr->stripAndAccumulateConstantOffsets(
        DL, Offset, /*AllowNonInbounds*/ true);
    return {Base, Offset.getSExtValue()};
  }

  /// Which value each PHI node has got on the way through the rule that is
  /// looked at, if only one is.
  using Choices = std::map<const PHINode *, const Value *>;
  const Choices *Taken = nullptr;
  /// Looks at one such way as long as it exists.
  struct OnWay {
    RuleAccesses &In;
    const Choices *Before;
    OnWay(RuleAccesses &In, const Choices *Taken) : In(In), Before(In.Taken) {
      In.Taken = Taken;
      In.ComparedHere.clear();
    }
    ~OnWay() {
      In.Taken = Before;
      In.ComparedHere.clear();
    }
  };

  /// The value that \p V has on that way.
  const Value *taken(const Value *V) const {
    while (Taken) {
      auto PN = dyn_cast<PHINode>(V);
      auto Found = PN ? Taken->find(PN) : Taken->end();
      if (Found == Taken->end())
        break;
      V = Found->second;
    }
    return V;
  }

  /// The same as baseOf on that way.
  std::pair<const Value *, int64_t> placeOf(const Value *Ptr) const {
    auto [Base, Offset] = baseOf(Ptr);
    for (const Value *Next = taken(Base); Next != Base; Next = taken(Base)) {
      auto From = baseOf(Next);
      Base = From.first;
      Offset += From.second;
    }
    return {Base, Offset};
  }

  /// What \p Ptr can point to on that way.
  Pointers heldOnWay(const Value *Ptr) {
    if (!Taken)
      return held(Ptr);
    auto [Base, Offset] = placeOf(Ptr);
    Pointers To = held(Base);
    for (HeldPointer &P : To)
      if (!isNull(P))
        P.Offset = plus(P.Offset, {Offset});
    return To;
  }

  void addCertainWrite(const Instruction &I, const Value *Ptr, int64_t Size) {
    auto Base = baseOf(Ptr);
    CertainWrites[Base.first].push_back({Base.second, Size, &I});
  }

  /// Whether a call runs \p BB at most once.
  bool runsOnce(const BasicBlock *BB) const { return !Repeating.count(BB); }

  /// Whether every call that runs \p I writes the \p Size bytes from \p Start
  /// of \p Ptr again afterwards.
  bool isOverwritten(const Instruction &I, const Value *Ptr, int64_t Start,
                     int64_t Size) const {
    auto Base = baseOf(Ptr);
    auto Found = CertainWrites.find(Base.first);
    if (Found == CertainWrites.end())
      return false;
    int64_t From = Start + Base.second;
    if (any_of(Found->second, [&](const Write &W) {
          if (W.Start > From || W.Start + W.Size < From + Size)
            return false;
          const BasicBlock *BB = I.getParent(), *Last = W.I->getParent();
          if (BB == Last)
            return I.comesBefore(W.I);
          const Loop *L = LI.getLoopFor(BB);
          while (L && L->getParentLoop())
            L = L->getParentLoop();
          return PDT.dominates(Last, BB) &&
                 (L ? L->isLoopInvariant(const_cast<Value *>(Base.first))
                    : runsOnce(BB));
        }))
      return true;
    // Or its two halves.
    return Size > 1 && Size <= PointerSize &&
           isOverwritten(I, Ptr, Start, Size / 2) &&
           isOverwritten(I, Ptr, Start + Size / 2, Size - Size / 2);
  }

  /// Collect where \p I leaves a floating-point number whenever the rule
  /// returns.
  void findLeftNumbers(const Instruction &I) {
    auto Number = dyn_cast<StoreInst>(&I);
    if (Number ? !mayHoldPointer(Number->getValueOperand()->getType())
               : copiesNumbers(I))
      for (const HeldPointer &P : held(addressIn(I)))
        if (isExact(P.Offset))
          StoredNumbers[anyFrom(P.To)].push_back(&I);
    auto leave = [&](const Value *Ptr, int64_t Size) {
      Pointers To = held(Ptr);
      if (To.size() != 1 || !isExact(To[0].Offset) || Size == AnySize ||
          !isOne(To[0].To) || !PDT.dominates(I.getParent(), &F.getEntryBlock()))
        return;
      auto &Known = LeftNumbers[anyFrom(To[0].To)];
      if (Known.size() < 32)
        addRange(Known, {To[0].Offset, Size});
    };
    if (auto Store = dyn_cast<StoreInst>(&I)) {
      const Value *V = Store->getValueOperand();
      int64_t Size = DL.getTypeStoreSize(V->getType()).getKnownMinValue();
      if (isOverwritten(I, Store->getPointerOperand(), 0, Size))
        return;
      if (!mayHoldPointer(V->getType()))
        leave(Store->getPointerOperand(), Size);
    } else if (copiesNumbers(I)) {
      auto Copy = cast<AnyMemTransferInst>(&I);
      leave(Copy->getDest(), sizeOf(*Copy));
    }
  }

  void addConflict(BatchedRule::Conflict::KindTy Kind, RuleMemory Written) {
    Written = anyFrom(Written);
    for (auto &C : Conflicts)
      if (C.Kind == Kind && C.Written == Written)
        return;
    Conflicts.push_back({Kind, "", Written, Written});
  }

  /// Whether \p M is memory that the program got from the augmented forward
  /// pass, or is reached from there.
  bool isOriginal(const RuleMemory &M) const {
    return M.Kind == RuleMemory::Original ||
           (M.Kind == RuleMemory::Tape && Augmented->Given[M.Arg]);
  }

  /// The pointers in memory of a call's own when it returns.
  Pointers leftIn(const RuleMemory &M) {
    Pointers Found = Left[M];
    if (M.Kind == RuleMemory::Tape)
      Found.append(Augmented->Tape[M.Arg]);
    return Found;
  }

  /// Find the memory of a call's own that the program gets, in \p Results or in
  /// its own memory, and check that nothing in it depends on the shadow.
  void checkGiven(ArrayRef<HeldPointer> Results) {
    SmallVector<std::pair<RuleMemory, HeldPointer>, 8> Todo;
    for (auto &Stored : Left)
      if (Stored.first.isShared())
        for (const HeldPointer &P : Stored.second)
          Todo.push_back({Stored.first, P});
    for (const HeldPointer &P : Results)
      Todo.push_back({{RuleMemory::Original}, P});
    while (!Todo.empty()) {
      auto [In, P] = Todo.pop_back_val();
      bool Varies = false;
      if (P.To.Kind == RuleMemory::Shadow || P.To.Kind == RuleMemory::Unknown) {
        Varies = !P.Guess;
      } else if (P.To.Kind == RuleMemory::Local ||
                 P.To.Kind == RuleMemory::Tape) {
        // This includes that it is the address of a shadow.
        Varies = holdsVarying({{}, P.To, any()}, AnySize);
        if (Given.insert(P.To).second)
          for (const HeldPointer &Next : leftIn(P.To))
            Todo.push_back({In, Next});
      }
      if (Varies)
        addConflict(BatchedRule::Conflict::Leaves, In);
    }
    for (auto &Varying : VaryingMemory)
      if (!Varying.second.empty() && isOriginal(Varying.first))
        addConflict(BatchedRule::Conflict::Leaves, {RuleMemory::Original});
  }

  /// The pointer that the original has in the \p Size bytes from \p At of its
  /// memory \p M, or a number. Empty if that is not known.
  Pointers originalAt(const RuleMemory &M, ByteOffset At, int64_t Size) {
    Pointers There, Found;
    select(leftIn(M), At, Size, There);
    for (const HeldPointer &P : There)
      if (!isNull(P))
        insert(Found, P);
    if (Found.empty() && isExact(At) &&
        any_of(LeftNumbers[M], [&](const ByteRange &Set) {
          return Set.From.Start <= At.Start &&
                 At.Start + Size <= Set.From.Start + Set.Size;
        }))
      insert(Found, {{}, {RuleMemory::Number}, {}});
    // What the program had there before, if it can still be there.
    if (M.Kind == RuleMemory::Argument && isExact(At) &&
        !isCertainlyWritten(M.Arg, At.Start, Size))
      insert(Found, {{}, {RuleMemory::Loaded, M.Arg, nullptr, At}, {}});
    return Found;
  }

  /// Whether every call writes the \p Size bytes from \p Start of argument
  /// \p Of.
  bool isCertainlyWritten(unsigned Of, int64_t Start, int64_t Size) const {
    for (Argument &Arg : F.args()) {
      auto Found = CertainWrites.find(&Arg);
      if (Parameters[Arg.getArgNo()] == (int)Of && Found != CertainWrites.end())
        for (const Write &W : Found->second)
          if (W.Start <= Start && Start + Size <= W.Start + W.Size &&
              PDT.dominates(W.I->getParent(), &F.getEntryBlock()))
            return true;
    }
    return false;
  }

  /// Whether the rule leaves what the program has in the \p Size bytes from
  /// \p At of \p M.
  bool isUnchanged(const RuleMemory &M, ByteOffset At, int64_t Size) const {
    for (auto &Stored : Memory) {
      const RuleMemory &In = Stored.first;
      if (!In.isShared() || !mayBeSame(In, anyFrom(M)))
        continue;
      bool Same = In == anyFrom(M) && (In.Kind == RuleMemory::Argument ||
                                       In.Kind == RuleMemory::Global);
      for (const StoredPointer &S : Stored.second)
        if (!S.Earlier &&
            !(Same && !mayOverlap({S.P.At, PointerSize}, {At, Size})))
          return false;
    }
    // Those are only what can be an address.
    return none_of(Writes, [&](const Access &Write) {
      bool Same =
          Write.first == anyFrom(M) &&
          (M.Kind == RuleMemory::Argument || M.Kind == RuleMemory::Global);
      return mayBeSame(Write.first, anyFrom(M)) &&
             !(Same && !mayOverlap(Write.second, {At, Size}));
    });
  }

  /// Whether \p A and \p B are the same where they are used by something that
  /// runs once. With \p Beside they are addresses in memory of the rule's own,
  /// and lead as far into objects that are beside each other.
  bool isSameValue(const Value *A, const Value *B, unsigned Depth = 0,
                   bool Beside = false) {
    A = taken(A);
    B = taken(B);
    if (Beside)
      return Depth <= 8 && isBeside(A, B, Depth);
    if (A == B)
      return true;
    if (Depth > 8)
      return false;
    auto &Known = Taken ? ComparedHere : Compared;
    if (Known.try_emplace({A, B}, false).second && compareValues(A, B, Depth))
      Known[{A, B}] = true;
    return Known[{A, B}];
  }
  std::map<std::pair<const Value *, const Value *>, bool> Compared,
      ComparedHere;

  /// The objects of the rule's own that are beside each other in the addresses
  /// that are compared for one number, in both directions.
  struct BesideObjects {
    std::map<const Value *, const Value *> InOther, InThis;
    std::map<std::pair<const Value *, const Value *>, bool> Known;
  };
  BesideObjects *Objects = nullptr;

  /// Whether the objects \p A and \p B can be beside each other.
  bool addBeside(const Value *A, const Value *B) {
    return Objects->InOther.try_emplace(A, B).first->second == B &&
           Objects->InThis.try_emplace(B, A).first->second == A;
  }
  /// The same if \p A and \p B are such objects, or the same address.
  std::optional<bool> areObjects(const Value *A, const Value *B) {
    if (allocatesHere(A) || allocatesHere(B))
      return allocatesHere(A) && allocatesHere(B) && addBeside(A, B);
    if (A != B)
      return std::nullopt;
    return all_of(held(A), [&](const HeldPointer &P) {
      return P.To.Kind != RuleMemory::Local ||
             addBeside(P.To.Object, P.To.Object);
    });
  }

  bool isBeside(const Value *A, const Value *B, unsigned Depth) {
    if (auto Same = areObjects(A, B))
      return *Same;
    auto [Known, New] = Objects->Known.insert({{A, B}, false});
    if (New)
      Known->second = compareValues(A, B, Depth, /*Beside*/ true);
    return Known->second;
  }

  /// Whether \p V is an address in memory of the rule's own, or null, also as
  /// an integer.
  bool isOwnAddress(const Value *V) {
    const Pointers Of = held(V);
    return !V->getType()->isVectorTy() && !Of.empty() &&
           all_of(Of, [](const HeldPointer &P) {
             return P.To.Kind == RuleMemory::Local || isNull(P);
           });
  }

  using BlockSet = SmallPtrSet<const BasicBlock *, 16>;
  /// What \p U uses, or what a branch in \p Code has found to be the same
  /// before. LLVM uses either of the two there.
  const Value *used(const Use &U, const BlockSet *Code) const {
    const Value *V = U;
    if (!Code)
      return V;
    auto PN = dyn_cast<PHINode>(U.getUser());
    auto Node = DT.getNode(PN ? PN->getIncomingBlock(U)
                              : cast<Instruction>(U.getUser())->getParent());
    if (Node && !PN)
      Node = Node->getIDom();
    for (; Node && Code->count(Node->getBlock()); Node = Node->getIDom()) {
      const BasicBlock *BB = Node->getBlock();
      const Instruction *Br = BB->getTerminator();
      auto Cmp = isConditionalBranch(Br)
                     ? dyn_cast<ICmpInst>(getBranchCondition(Br))
                     : nullptr;
      if (!Cmp || !Cmp->isEquality())
        continue;
      const Value *A = Cmp->getOperand(0), *B = Cmp->getOperand(1);
      if (isa<Constant>(B))
        std::swap(A, B);
      bool Equal = Cmp->getPredicate() == ICmpInst::ICMP_EQ;
      if (V == B && DT.dominates({BB, Br->getSuccessor(Equal ? 0 : 1)}, U))
        V = A;
    }
    return V;
  }

  /// The two addresses in memory of the rule's own that the number \p V
  /// depends on only by where they are to each other, or null. \p Code is as
  /// for used.
  std::pair<const Value *, const Value *>
  ownEndsOf(const Value *V, const BlockSet *Code = nullptr) {
    auto I = dyn_cast<Instruction>(V);
    if (!I || !(isa<ICmpInst>(I) || I->getOpcode() == Instruction::Sub))
      return {};
    const Value *Ends[2];
    for (unsigned i = 0; i < 2; i++) {
      Ends[i] = used(I->getOperandUse(i), Code);
      if (auto Int = dyn_cast<PtrToIntInst>(Ends[i]))
        Ends[i] = used(Int->getOperandUse(0), Code);
      if (!isOwnAddress(Ends[i]))
        return {};
    }
    return {Ends[0], Ends[1]};
  }

  /// The differences that isSize has found to be sizes, or is about to. The end
  /// of a vector that grows depends on its size one round before, so that this
  /// can be taken for one meanwhile. If it is none, neither are those after it.
  SmallVector<const Instruction *, 8> Sizes;
  unsigned Steps = 0;

  /// Which way a test of \p Condition has gone where \p At runs, if a branch
  /// before it tells.
  std::optional<bool> isKnownAt(const Value *Condition,
                                const BasicBlock *At) const {
    if (isa<Constant>(Condition))
      return std::nullopt;
    for (const User *U : Condition->users())
      if (isConditionalBranch(U)) {
        auto Br = cast<Instruction>(U);
        for (unsigned Way = 0; Way < 2; Way++)
          if (DT.dominates({Br->getParent(), Br->getSuccessor(Way)}, At))
            return Way == 0;
      }
    return std::nullopt;
  }

  /// Whether \p A and \p B, two addresses or such as integers that \p I uses,
  /// are always in the same object or both null.
  bool areInOneObject(const Value *A, const Value *B, const Instruction &I,
                      unsigned Depth) {
    struct Pair {
      const Value *A, *B;
      /// Where both are known, and what a select there has chosen.
      const BasicBlock *At;
      const Value *Condition = nullptr;
      bool Way = false;
    };
    SmallVector<Pair, 16> Todo;
    std::set<std::tuple<const Value *, const Value *, const BasicBlock *,
                        const Value *, bool>>
        Seen;
    auto add = [&](const Pair &P) {
      if (Seen.insert({P.A, P.B, P.At, P.Condition, P.Way}).second)
        Todo.push_back(P);
    };
    add({A, B, I.getParent()});
    while (!Todo.empty()) {
      if (++Steps > 1024)
        return false;
      Pair P = Todo.pop_back_val();
      auto isNullOr = [](const Value *V, const Value *W) {
        auto C = dyn_cast<Constant>(V), D = dyn_cast<Constant>(W);
        return isa<UndefValue>(V) ||
               (C && D && C->isNullValue() && D->isNullValue());
      };
      if (P.A == P.B || isNullOr(P.A, P.B) || isNullOr(P.B, P.A))
        continue;
      auto X = dyn_cast<Instruction>(P.A), Y = dyn_cast<Instruction>(P.B);
      // The later one of the two still finds what the other one is.
      if (!X ||
          (Y && X != Y &&
           (X->getParent() == Y->getParent()
                ? !isa<PHINode>(Y) && (isa<PHINode>(X) || X->comesBefore(Y))
                : DT.dominates(X->getParent(), Y->getParent())))) {
        std::swap(X, Y);
        std::swap(P.A, P.B);
      }
      if (!X)
        return false;
      // The same with something in the place of the later one.
      auto addWith = [&](const Value *V) {
        Pair Next = P;
        Next.A = V;
        add(Next);
      };
      auto Op = dyn_cast<BinaryOperator>(X);
      if (auto PN = dyn_cast<PHINode>(X)) {
        auto Other = dyn_cast_or_null<PHINode>(Y);
        if (Other && Other->getParent() != PN->getParent())
          Other = nullptr;
        for (const BasicBlock *BB : PN->blocks())
          add({PN->getIncomingValueForBlock(BB),
               Other ? Other->getIncomingValueForBlock(BB) : P.B, BB});
      } else if (auto Select = dyn_cast<SelectInst>(X)) {
        const Value *Condition = Select->getCondition();
        auto Known = P.Condition == Condition ? std::optional<bool>(P.Way)
                                              : isKnownAt(Condition, P.At);
        for (bool Way : {true, false})
          if (!Known || *Known == Way)
            add({Way ? Select->getTrueValue() : Select->getFalseValue(), P.B,
                 P.At, Condition, Way});
      } else if (isa<GetElementPtrInst>(X) || isa<PtrToIntInst>(X) ||
                 isa<IntToPtrInst>(X) || isa<FreezeInst>(X)) {
        // How far another object is would lead there.
        for (const Use &U : drop_begin(X->operands()))
          if (!isSize(U, Depth + 1))
            return false;
        addWith(X->getOperand(0));
      } else if (Op && (Op->getOpcode() == Instruction::Add ||
                        Op->getOpcode() == Instruction::Sub)) {
        // LLVM changes the order of a sum of sizes.
        if (isSize(Op->getOperand(1), Depth + 1))
          addWith(Op->getOperand(0));
        else if (Op->getOpcode() == Instruction::Add &&
                 isSize(Op->getOperand(0), Depth + 1))
          addWith(Op->getOperand(1));
        else
          return false;
      } else {
        return false;
      }
    }
    return true;
  }

  /// Whether \p V, a number that can hold an address of the rule's own, only
  /// tells how far such addresses are apart in the same object, so that it
  /// leads to none.
  bool isSize(const Value *V, unsigned Depth = 0) {
    if (Depth > 8 || !V->getType()->isIntOrPtrTy())
      return false;
    if (Depth == 0) {
      Sizes.clear();
      Steps = 0;
    }
    SmallSetVector<const Value *, 16> Todo;
    Todo.insert(V);
    for (size_t i = 0; i < Todo.size(); i++) {
      auto I = dyn_cast<Instruction>(Todo[i]);
      if (i >= 64)
        return false;
      // What can be an address of the program leads to no list of the rule's.
      const Pointers Of = held(Todo[i]);
      if (is_contained(Sizes, I) || all_of(Of, [](const HeldPointer &P) {
            return P.To.Kind == RuleMemory::Number ||
                   P.To.Kind == RuleMemory::Constant ||
                   (P.To.isShared() && P.To.Kind != RuleMemory::Unknown);
          }))
        continue;
      if (I && I->getOpcode() == Instruction::Sub) {
        const size_t Before = Sizes.size();
        Sizes.push_back(I);
        if (areInOneObject(I->getOperand(0), I->getOperand(1), *I, Depth))
          continue;
        Sizes.resize(Before);
      }
      // Like the larger one of two sizes.
      auto Call = dyn_cast_or_null<IntrinsicInst>(I);
      if (Call && Call->doesNotAccessMemory()) {
        for (const Use &U : Call->args())
          Todo.insert(U);
        continue;
      }
      if (!I || !(isa<PHINode>(I) || isa<SelectInst>(I) || isa<CastInst>(I) ||
                  isa<FreezeInst>(I) || isa<BinaryOperator>(I)))
        return false;
      for (const Value *Next : I->operands())
        if (!isa<SelectInst>(I) || Next != cast<SelectInst>(I)->getCondition())
          Todo.insert(Next);
    }
    return true;
  }

  /// Whether \p V is always null.
  bool isNone(const Value *V) {
    const Pointers Of = held(V);
    return V->getType()->isPointerTy() && !Of.empty() &&
           all_of(Of, [](const HeldPointer &P) {
             return isNull(P) && P.Offset == ByteOffset();
           });
  }

  bool compareValues(const Value *A, const Value *B, unsigned Depth,
                     bool Beside = false) {
    if (isNone(A) && isNone(B))
      return true;
    auto I = dyn_cast<Instruction>(A), J = dyn_cast<Instruction>(B);
    bool Once =
        (!I || runsOnce(I->getParent())) && (!J || runsOnce(J->getParent()));
    if (I && J && (!Once || (isa<PHINode>(I) && isa<PHINode>(J))) &&
        isSameCode(I, J, Depth, Beside))
      return true;
    if (Once && I && J && I->isSameOperationAs(J)) {
      auto Ends = ownEndsOf(I), Others = ownEndsOf(J);
      if (Ends.first && Others.first) {
        BesideObjects Found;
        SaveAndRestore<BesideObjects *> Look(Objects,
                                             Objects ? Objects : &Found);
        return isSameValue(Ends.first, Others.first, Depth + 1, true) &&
               isSameValue(Ends.second, Others.second, Depth + 1, true);
      }
    }
    bool Left = false;
    if (!Once)
      return I && J && isa<LoadInst>(I) && isSameOperation(*I, *J) &&
             isSamePlace(*I, *J, Left) && Left;
    // The branches that lead there have been the same for both.
    auto PN = dyn_cast_or_null<PHINode>(I),
         Other = dyn_cast_or_null<PHINode>(J);
    if (PN && Other && PN->getParent() == Other->getParent())
      return all_of(PN->blocks(), [&](const BasicBlock *BB) {
        return isSameValue(PN->getIncomingValueForBlock(BB),
                           Other->getIncomingValueForBlock(BB), Depth + 1,
                           Beside);
      });
    for (auto [In, With] : {std::make_pair(I, B), std::make_pair(J, A)})
      if (auto Of = dyn_cast_or_null<PHINode>(In))
        return all_of(
            Of->incoming_values(), [&, In = In, With = With](const Use &U) {
              return In == I ? isSameValue(U, With, Depth + 1, Beside)
                             : isSameValue(With, U, Depth + 1, Beside);
            });
    if (!I || !J || !isSameOperation(*I, *J))
      return false;
    auto isSame = [&](unsigned i, unsigned j) {
      return isSameValue(I->getOperand(i), J->getOperand(j), Depth + 1,
                         Beside && I->getOperand(i)->getType()->isPointerTy());
    };
    bool Known = false;
    if (!isSamePlace(*I, *J, Known))
      return false;
    if (Known)
      return true;
    unsigned Same = 0;
    while (Same < I->getNumOperands() && isSame(Same, Same))
      Same++;
    return Same == I->getNumOperands() ||
           (isa<BinaryOperator>(I) && I->isCommutative() && isSame(0, 1) &&
            isSame(1, 0));
  }

  /// Whether \p I calls a function that returns a number which depends only on
  /// the bytes that its arguments point to.
  static bool comparesBytes(const Instruction &I) {
    auto CB = dyn_cast<CallBase>(&I);
    return CB && StringSwitch<bool>(getFuncNameFromCall(CB))
                     .Case("strlen", true)
                     .Case("strcmp", true)
                     .Case("strncmp", true)
                     .Case("memcmp", true)
                     .Case("bcmp", true)
                     .Default(false);
  }

  /// Whether \p I and \p J do the same with their operands, and depend on
  /// nothing else, except for what a load or comparesBytes finds.
  static bool isSameOperation(const Instruction &I, const Instruction &J) {
    if (!I.isSameOperationAs(&J, Instruction::CompareIgnoringAlignment) ||
        isa<AllocaInst>(I) || isa<PHINode>(I))
      return false;
    return comparesBytes(I) || (!I.mayWriteToMemory() &&
                                (isa<LoadInst>(I) || !I.mayReadFromMemory()));
  }

  /// Whether \p I and \p J, for which isSameOperation holds, find the same in
  /// memory, which is what the program has and the rule leaves. If that is not
  /// \p Known, it is so where their operands are the same.
  bool isSamePlace(const Instruction &I, const Instruction &J, bool &Known) {
    // Whether the rule leaves what is read there, the Size bytes from each
    // address if \p Exact.
    auto isLeft = [&](const Pointers &Held, bool Exact, int64_t Size) {
      return !Held.empty() && all_of(Held, [&](const HeldPointer &P) {
        if (P.To.Kind == RuleMemory::Constant)
          return P.To.Object != nullptr;
        return P.To.isShared() && P.To.Kind != RuleMemory::Unknown &&
               isUnchanged(P.To, Exact ? P.Offset : any(), Size);
      });
    };
    if (comparesBytes(I))
      return all_of(
          ArrayRef<const Instruction *>{&I, &J}, [&](const Instruction *In) {
            return all_of(cast<CallBase>(In)->args(), [&](const Use &U) {
              return !U->getType()->isPointerTy() ||
                     isLeft(held(U), false, AnySize);
            });
          });
    if (!isa<LoadInst>(I))
      return true;
    Pointers Ps = held(I.getOperand(0)), Qs = held(J.getOperand(0));
    int64_t Size = DL.getTypeStoreSize(I.getType());
    if (!isLeft(Ps, true, Size) || !isLeft(Qs, true, Size))
      return false;
    Known = Ps.size() == 1 && Qs.size() == 1 && Ps[0].To == Qs[0].To &&
            isExact(Ps[0].To.From) && isExact(Ps[0].Offset) &&
            Ps[0].Offset == Qs[0].Offset;
    return true;
  }

  /// The blocks that can run between \p Start, which this sets to the last one
  /// that always runs before \p I and not repeatedly, and \p I.
  SmallPtrSet<const BasicBlock *, 16> codeOf(const Instruction &I,
                                             const BasicBlock *&Start) const {
    SmallPtrSet<const BasicBlock *, 16> Blocks;
    auto Node = DT.getNode(I.getParent());
    do
      Node = Node ? Node->getIDom() : nullptr;
    while (Node && !runsOnce(Node->getBlock()));
    Start = Node ? Node->getBlock() : nullptr;
    SmallVector<const BasicBlock *, 16> Todo = {I.getParent()};
    while (Start && !Todo.empty()) {
      const BasicBlock *BB = Todo.pop_back_val();
      if (BB != Start && DT.isReachableFromEntry(BB) &&
          Blocks.insert(BB).second)
        Todo.append(pred_begin(BB), pred_end(BB));
    }
    return Blocks;
  }

  /// Whether \p A and \p B are the same because the same branches and loops
  /// compute them from the same values. A rule often runs the same code for the
  /// original and for the shadow.
  bool isSameCode(const Instruction *A, const Instruction *B, unsigned Depth,
                  bool Beside) {
    BesideObjects FoundHere;
    SaveAndRestore<BesideObjects *> Look(Objects,
                                         Objects ? Objects : &FoundHere);
    const BasicBlock *StartA, *StartB;
    auto InA = codeOf(*A, StartA), InB = codeOf(*B, StartB);
    if (!StartA || !StartB || InA.size() != InB.size())
      return false;
    // Follow both from block to block. Each step has to lead to the same one of
    // the next blocks, and each value to be the same in the same step.
    SmallVector<std::tuple<const Value *, const Value *, bool>, 16> Todo = {
        {A, B, Beside}};
    SmallVector<std::pair<const BasicBlock *, const BasicBlock *>, 16> Blocks =
        {{StartA, StartB}};
    DenseMap<const BasicBlock *, const BasicBlock *> InOther, InThis;
    InOther[StartA] = StartB;
    InThis[StartB] = StartA;
    // If only one way leads into the code, it has been taken where the value is
    // used, whatever the branch there tests.
    auto entered = [](const BasicBlock *Start, const auto &In) {
      const BasicBlock *First = nullptr;
      for (const BasicBlock *BB : successors(Start))
        if (In.count(BB)) {
          if (First && First != BB)
            return (const BasicBlock *)nullptr;
          First = BB;
        }
      return First;
    };
    if (auto X = entered(StartA, InA), Y = entered(StartB, InB); X && Y) {
      InOther[X] = Y;
      InThis[Y] = X;
      Blocks = {{X, Y}};
    }
    for (size_t i = 0; i < Blocks.size(); i++) {
      auto stays = [](const auto &Blocks) {
        return [&](const BasicBlock *BB) { return Blocks.count(BB) != 0; };
      };
      // How it goes on once the value is there does not matter.
      if (none_of(successors(Blocks[i].first), stays(InA)) &&
          none_of(successors(Blocks[i].second), stays(InB)))
        continue;
      const Instruction *I = Blocks[i].first->getTerminator(),
                        *J = Blocks[i].second->getTerminator();
      if (I->getNumSuccessors() != J->getNumSuccessors())
        return false;
      for (unsigned Next = 0; Next < I->getNumSuccessors(); Next++) {
        const BasicBlock *X = I->getSuccessor(Next), *Y = J->getSuccessor(Next);
        if (InA.count(X) != InB.count(Y))
          return false;
        if (!InA.count(X))
          continue;
        bool New = InOther.try_emplace(X, Y).second;
        InThis.try_emplace(Y, X);
        if (InOther[X] != Y || InThis[Y] != X)
          return false;
        if (New)
          Blocks.push_back({X, Y});
      }
      if (I->getNumSuccessors() == 1)
        continue;
      auto S = dyn_cast<SwitchInst>(I), T = dyn_cast<SwitchInst>(J);
      if (isConditionalBranch(I) && isConditionalBranch(J)) {
        Todo.push_back({getBranchCondition(I), getBranchCondition(J), false});
      } else if (S && T) {
        for (auto [C, D] : zip(S->cases(), T->cases()))
          if (C.getCaseValue() != D.getCaseValue())
            return false;
        Todo.push_back({S->getCondition(), T->getCondition(), false});
      } else if (!isa<InvokeInst>(I) || !isa<InvokeInst>(J) ||
                 InA.count(cast<InvokeInst>(I)->getUnwindDest())) {
        // An exception that leaves the code does not lead to the value.
        return false;
      }
    }
    std::set<std::tuple<const Value *, const Value *, bool>> Seen;
    while (!Todo.empty()) {
      auto [V, W, Moved] = Todo.pop_back_val();
      if (!Seen.insert({V, W, Moved}).second)
        continue;
      auto I = dyn_cast<Instruction>(V), J = dyn_cast<Instruction>(W);
      bool Inside = I && InA.count(I->getParent());
      if (Inside != (J && InB.count(J->getParent())))
        return false;
      if (!Inside) {
        if (!isSameValue(V, W, Depth + 1, Moved))
          return false;
        continue;
      }
      if (InOther.lookup(I->getParent()) != J->getParent())
        return false;
      if (auto Same = Moved ? areObjects(I, J) : std::nullopt) {
        if (!*Same)
          return false;
        continue;
      }
      if (I == J && StartA == StartB)
        continue;
      auto PN = dyn_cast<PHINode>(I), Other = dyn_cast<PHINode>(J);
      if (PN && Other) {
        if (PN->getType() != Other->getType() ||
            PN->getNumIncomingValues() != Other->getNumIncomingValues())
          return false;
        for (unsigned i = 0; i < PN->getNumIncomingValues(); i++) {
          const BasicBlock *From = InOther.lookup(PN->getIncomingBlock(i));
          int At = From ? Other->getBasicBlockIndex(From) : -1;
          if (At < 0)
            return false;
          Todo.push_back({used(PN->getOperandUse(i), &InA),
                          used(Other->getOperandUse(At), &InB), Moved});
        }
        continue;
      }
      auto Ends = ownEndsOf(I, &InA), Others = ownEndsOf(J, &InB);
      if (Ends.first && Others.first && I->isSameOperationAs(J)) {
        Todo.push_back({Ends.first, Others.first, true});
        Todo.push_back({Ends.second, Others.second, true});
        continue;
      }
      bool Known = false;
      if (!isSameOperation(*I, *J) || !isSamePlace(*I, *J, Known))
        return false;
      if (!Known)
        for (unsigned i = 0; i < I->getNumOperands(); i++)
          Todo.push_back({used(I->getOperandUse(i), &InA),
                          used(J->getOperandUse(i), &InB),
                          Moved && I->getOperand(i)->getType()->isPointerTy()});
    }
    return true;
  }

  /// The address that the integer or the integers \p Int are copied from, or
  /// null.
  static const Value *sourceOf(const Value *Int) {
    if (auto Copy = dyn_cast_or_null<AnyMemTransferInst>(Int))
      return Copy->getSource();
    if (auto CB = dyn_cast_or_null<CallBase>(Int); CB && isReallocation(*CB))
      return CB->getArgOperand(0);
    auto Load = dyn_cast_or_null<LoadInst>(Int);
    return Load ? Load->getPointerOperand() : nullptr;
  }

  /// Whether what \p S holds is copied from the original, \p Of, where that
  /// has it \p By further on, and stays the same there.
  bool isFromOriginal(const HeldPointer &S, const RuleMemory &Of,
                      ByteOffset By) {
    const Value *Source = sourceOf(S.Int);
    ByteOffset First = plus(S.First, By);
    if (!Source || !isExact(First))
      return false;
    Pointers From = heldOnWay(Source);
    llvm::erase_if(From, isNull);
    if (From.size() != 1 || !(From[0].To == Of) || !(From[0].Offset == First))
      return false;
    if (Of.isShared())
      return isUnchanged(Of, First, isa<LoadInst>(S.Int) ? sizeOf(S) : AnySize);
    return isLast(*cast<Instruction>(S.Int), Of);
  }

  /// Whether \p M is memory of the rule's own that it stores nothing in after
  /// \p I.
  bool isLast(const Instruction &I, const RuleMemory &M) {
    return M.Kind == RuleMemory::Local &&
           none_of(Memory[M], [&](const StoredPointer &S) {
             return !S.Earlier &&
                    (!S.By ||
                     (!S.By->hasMetadata(StoresAgain) &&
                      isPotentiallyReachable(&I, S.By, nullptr, &DT, &LI)));
           });
  }

  /// Whether \p S, which a shadow holds, and \p P, which the original holds,
  /// are the same integers at the same place, which is \p By further on in the
  /// original. \p Start tells to compare only where the first one is from, not
  /// how many there are.
  bool isSameInteger(const HeldPointer &S, const HeldPointer &P, ByteOffset By,
                     bool Start) {
    ByteOffset First = plus(S.First, By);
    if (!S.Int || !P.Int || !isExact(First) || !(First == P.First))
      return false;
    auto Copy = dyn_cast<AnyMemTransferInst>(S.Int),
         Other = dyn_cast<AnyMemTransferInst>(P.Int);
    if (!Start) {
      if (!Copy || !Other)
        return !Copy && !Other && isExact(S.At) && isExact(P.At) &&
               isSameValue(S.Int, P.Int);
      if (!isSameValue(Copy->getLength(), Other->getLength()))
        return false;
    }
    const Value *A = sourceOf(S.Int), *B = sourceOf(P.Int);
    if (!A || !B || !isSameValue(A, B))
      return false;
    Pointers From = held(A);
    if (From.size() != 1 || From[0].To.Kind == RuleMemory::Unknown)
      return false;
    if (!From[0].To.isShared())
      return isLast(*cast<Instruction>(S.Int), From[0].To) &&
             isLast(*cast<Instruction>(P.Int), From[0].To);
    return isUnchanged(From[0].To, any(), AnySize);
  }

  /// Find in \p Needed the values that decide whether \p By has stored
  /// something when \p I reads it, where, and how much. Return false if that
  /// is not known.
  bool findNeeded(const Instruction &By, const Instruction &I,
                  SmallVectorImpl<const Value *> &Needed) {
    auto CB = dyn_cast<CallBase>(&By);
    if (CB && !isa<AnyMemIntrinsic>(CB))
      return isAllocationCall(CB, TLI) || isReallocation(*CB);
    if (auto Fill = dyn_cast<AnyMemIntrinsic>(&By))
      Needed.push_back(Fill->getLength());
    SmallVector<const Value *, 4> Todo = {addressIn(By)};
    SmallPtrSet<const Value *, 8> Seen;
    while (!Todo.empty()) {
      auto Next = dyn_cast<Instruction>(Todo.pop_back_val());
      if (!Next || !Seen.insert(Next).second || isa<AllocaInst>(Next) ||
          isa<CallBase>(Next) || isa<LoadInst>(Next))
        continue;
      Needed.push_back(Next);
      for (const Use &U : Next->operands())
        if (U->getType()->isPointerTy())
          Todo.push_back(U);
    }
    for (BasicBlock *BB : Returning) {
      if (BB->getTerminator()->getNumSuccessors() < 2)
        continue;
      auto Known = Controlled.try_emplace(BB);
      if (Known.second)
        findControlled(BB, Known.first->second);
      if (!Known.first->second.count(By.getParent()))
        continue;
      // If only one way leads from there to the reader, it was taken.
      unsigned Ways = 0;
      for (BasicBlock *Next : successors(BB))
        Ways += Next == I.getParent() ||
                isPotentiallyReachable(&Next->front(), &I, nullptr, &DT, &LI);
      if (Ways < 2)
        continue;
      if (isConditionalBranch(BB->getTerminator()))
        Needed.push_back(getBranchCondition(BB->getTerminator()));
      else if (auto Switch = dyn_cast<SwitchInst>(BB->getTerminator()))
        Needed.push_back(Switch->getCondition());
      else
        return false;
    }
    return true;
  }
  std::map<const BasicBlock *, SmallPtrSet<const BasicBlock *, 8>> Controlled;

  /// Whether \p V is new memory of the rule's own.
  bool allocatesHere(const Value *V) const {
    auto CB = dyn_cast<CallBase>(V);
    return isa<AllocaInst>(V) ||
           (CB && (isAllocationCall(CB, TLI) || isReallocation(*CB)));
  }

  /// Whether the integer that \p S holds is computed from anything that the
  /// program has. Which floating-point numbers the rule has stored where is not
  /// known, so what it reads of them counts as that.
  bool isFromProgram(const HeldPointer &S) {
    auto isShared = [](const HeldPointer &P) { return P.To.isShared(); };
    // With how far from the begin of what a copy writes.
    SmallVector<std::pair<const Value *, ByteOffset>, 8> Todo = {
        {S.Int, minus(S.At, S.First)}};
    std::set<std::tuple<const Value *, int64_t, int64_t>> Seen;
    // What is in memory whose address is used does not matter.
    auto addAddress = [&](const Value *V) {
      if (!allocatesHere(V))
        Todo.push_back({V, {}});
    };
    while (!Todo.empty()) {
      // A copy within one piece of memory could go on for ever.
      if (Seen.size() > 256)
        return true;
      auto [Next, Further] = Todo.pop_back_val();
      if (!Seen.insert({Next, Further.Start, Further.Step}).second ||
          isa<Constant>(Next))
        continue;
      const Value *Source = sourceOf(Next);
      if (auto Arg = dyn_cast<Argument>(Next)) {
        if (Parameters[Arg->getArgNo()] >= 0)
          return true;
      } else if (Source) {
        int64_t Size = PointerSize;
        if (isa<LoadInst>(Next)) {
          Further = {};
          Size = DL.getTypeStoreSize(Next->getType());
        }
        Pointers From = held(Source);
        for (const HeldPointer &P : From) {
          // What the shadow had there before is its own.
          bool Shadow = isShadow(P.To);
          // Which number of a table it is can depend on the program.
          if (!Shadow && (From.size() > 1 || !isExact(P.Offset)))
            return true;
          if (P.To.Kind == RuleMemory::Constant)
            continue;
          if (FilledByCalls.count(anyFrom(P.To)))
            return true;
          if (!Shadow && (P.To.Kind != RuleMemory::Local ||
                          Next->getType()->isFPOrFPVectorTy()))
            return true;
          ByteOffset At = plus(P.Offset, Further);
          bool Found = Shadow;
          for (const StoredPointer &Stored : Memory[anyFrom(P.To)]) {
            if ((Shadow && Stored.Earlier) ||
                !mayOverlap({Stored.P.At, sizeOf(Stored.P)}, {At, Size}))
              continue;
            Found = true;
            if (!Stored.By)
              return true;
            // Whether it was stored, and where, can depend on the program too.
            SmallVector<const Value *, 4> Needed;
            if (!findNeeded(*Stored.By, *cast<Instruction>(Next), Needed))
              return true;
            for (const Value *V : Needed)
              Todo.push_back({V, {}});
            if (Stored.P.Int)
              Todo.push_back({Stored.P.Int, minus(At, Stored.P.First)});
            else if (auto Set = dyn_cast<AnyMemSetInst>(Stored.By))
              Todo.push_back({Set->getValue(), {}});
            else if (auto Store = dyn_cast<StoreInst>(Stored.By))
              addAddress(Store->getValueOperand());
            else if (Next->getType()->isPtrOrPtrVectorTy() &&
                     isa<AnyMemTransferInst>(Stored.By))
              return true;
          }
          if (!Found && HasNumbers.count(P.To))
            return true;
        }
      } else if (auto Address = dyn_cast<PtrToIntInst>(Next)) {
        if (any_of(held(Address->getPointerOperand()), isShared))
          return true;
        addAddress(Address->getPointerOperand());
      } else if (!allocatesHere(Next)) {
        bool Known = true;
        auto addNumbers = [&](const Instruction &I) {
          auto CB = dyn_cast<CallBase>(&I);
          // An atomic addition returns what was there.
          Known &= CB ? CB->doesNotAccessMemory() : !I.mayReadFromMemory();
          for (const Use &U : I.operands())
            if (U->getType()->isIntOrIntVectorTy() ||
                U->getType()->isFPOrFPVectorTy())
              Todo.push_back({U, {}});
            else if (U->getType()->isPtrOrPtrVectorTy() &&
                     !(CB && CB->isCallee(&U))) {
              Known &= none_of(held(U), isShared);
              // How far it leads into memory of the rule's own can depend on
              // the program as well.
              addAddress(U);
            }
        };
        auto I = cast<Instruction>(Next);
        addNumbers(*I);
        // Which of its values a PHI node has depends on the branches before it.
        const BasicBlock *Start = nullptr;
        if (isa<PHINode>(I))
          for (const BasicBlock *BB : codeOf(*I, Start))
            addNumbers(*BB->getTerminator());
        if (Start)
          addNumbers(*Start->getTerminator());
        if (!Known)
          return true;
      }
    }
    return false;
  }

  /// Whether the size of what \p New allocates is a constant.
  static bool hasConstantSize(const Instruction &New) {
    if (auto Alloca = dyn_cast<AllocaInst>(&New))
      return isa<ConstantInt>(Alloca->getArraySize());
    auto CB = dyn_cast<CallBase>(&New);
    return CB && all_of(CB->args(), [](const Use &U) {
             return !U->getType()->isIntegerTy() || isa<ConstantInt>(U);
           });
  }

  /// The instruction that allocates \p M, if one of this pass does.
  static const Instruction *allocationOf(const RuleMemory &M) {
    return dyn_cast_or_null<Instruction>(M.Kind == RuleMemory::Local ? M.Object
                                                                     : nullptr);
  }

  /// An instruction that can write to a place.
  struct Writer {
    const Instruction *By;
    /// What it writes there, unless it sets every byte to the same.
    HeldPointer P;
    /// Where it begins to write.
    int64_t Start;
    /// Whether it writes all of the place whenever it runs.
    bool Certain;
    /// How many bytes it writes.
    int64_t Length;
    /// Whether it writes only floating-point numbers, which are no addresses.
    bool Number;
    /// What it stores, if it is a store.
    const Value *V = nullptr;
  };
  using Writers = SmallVector<Writer, 4>;

  /// Whether the addresses \p A and \p B, before a constant number of bytes is
  /// added, lead to the same object further on in an argument. With \p Beside,
  /// \p A does so in the shadow of the argument.
  bool leadsToSame(const Value *A, const Value *B, bool Beside,
                   std::set<std::pair<const Value *, const Value *>> &Seen) {
    if ((A == B && !Beside) || !Seen.insert({A, B}).second)
      return true;
    auto Arg = dyn_cast<Argument>(A), Of = dyn_cast<Argument>(B);
    if (Arg && Of)
      return Beside && Parameters[Of->getArgNo()] >= 0 &&
             shadowedArgument(F, Parameters, Arg->getArgNo()) ==
                 Parameters[Of->getArgNo()];
    auto PN = dyn_cast<PHINode>(A), Other = dyn_cast<PHINode>(B);
    if (PN && Other)
      return PN->getParent() == Other->getParent() &&
             all_of(PN->blocks(), [&](const BasicBlock *BB) {
               return leadsToSameMember(PN->getIncomingValueForBlock(BB),
                                        Other->getIncomingValueForBlock(BB),
                                        Beside, Seen);
             });
    auto Select = dyn_cast<SelectInst>(A), Chosen = dyn_cast<SelectInst>(B);
    if (Select && Chosen)
      return isSameValue(Select->getCondition(), Chosen->getCondition()) &&
             leadsToSameMember(Select->getTrueValue(), Chosen->getTrueValue(),
                               Beside, Seen) &&
             leadsToSameMember(Select->getFalseValue(), Chosen->getFalseValue(),
                               Beside, Seen);
    auto Load = dyn_cast<LoadInst>(A), From = dyn_cast<LoadInst>(B);
    return Load && From && A->getType()->isPointerTy() &&
           B->getType()->isPointerTy() &&
           !changesPointer(Load->getPointerOperand()) &&
           !changesPointer(From->getPointerOperand()) &&
           leadsToSameMember(Load->getPointerOperand(),
                             From->getPointerOperand(), Beside, Seen);
  }
  bool
  leadsToSameMember(const Value *A, const Value *B, bool Beside,
                    std::set<std::pair<const Value *, const Value *>> &Seen) {
    auto X = placeOf(A), Y = placeOf(B);
    return X.second == Y.second && leadsToSame(X.first, Y.first, Beside, Seen);
  }
  bool leadsToSame(const Value *A, const Value *B, bool Beside) {
    std::set<std::pair<const Value *, const Value *>> Seen;
    return leadsToSame(A, B, Beside, Seen);
  }
  bool leadsToSameMember(const Value *A, const Value *B, bool Beside) {
    std::set<std::pair<const Value *, const Value *>> Seen;
    return leadsToSameMember(A, B, Beside, Seen);
  }

  /// Whether \p A and \p B, for which leadsToSame does not hold, can be the
  /// same object further on in one argument.
  bool canLeadToSame(const Value *A, const Value *B, bool Beside) const {
    // Two pointers that are loaded can be the same, but not an element of an
    // array or what the argument points to, unless that is one of several.
    auto isChosen = [](const Value *V) {
      return isa<PHINode>(V) || isa<SelectInst>(V);
    };
    if (!isChosen(A) && !isChosen(B) && !(isa<LoadInst>(A) && isa<LoadInst>(B)))
      return false;
    auto Arg = rootOf(A), Of = rootOf(B);
    if (!Arg || !Of)
      return true;
    return Beside ? shadowedArgument(F, Parameters, Arg->getArgNo()) ==
                        Parameters[Of->getArgNo()]
                  : Arg == Of;
  }

  /// The argument that \p Base is further on in, or null.
  const Argument *rootOf(const Value *Base) const {
    for (unsigned Depth = 0; Depth < 16; Depth++) {
      Base = baseOf(Base).first;
      if (auto Arg = dyn_cast<Argument>(Base))
        return Arg;
      if (auto PN = dyn_cast<PHINode>(Base))
        Base = PN->getIncomingValue(0);
      else if (auto Select = dyn_cast<SelectInst>(Base))
        Base = Select->getTrueValue();
      else if (auto Load = dyn_cast<LoadInst>(Base))
        Base = Load->getPointerOperand();
      else if (auto GEP = dyn_cast<GetElementPtrInst>(Base))
        Base = GEP->getPointerOperand();
      else
        break;
    }
    return nullptr;
  }

  /// Whether the rule can replace the pointer at address \p Ptr by another one.
  bool changesPointer(const Value *Ptr) {
    return any_of(held(Ptr), [&](const HeldPointer &P) {
      return any_of(Memory, [&](const auto &Stored) {
        bool Same = Stored.first == anyFrom(P.To);
        if (!Same && !mayBeSame(Stored.first, anyFrom(P.To)))
          return false;
        return any_of(Stored.second, [&](const StoredPointer &S) {
          // What is loaded through a null pointer is not used.
          return !S.Earlier && S.P.To.Kind != RuleMemory::Number &&
                 !isNull(S.P) && sizeOf(S.P) == PointerSize &&
                 !(Same && isOne(P.To) &&
                   !mayOverlap({S.P.At, PointerSize}, {P.Offset, PointerSize}));
        });
      });
    });
  }

  /// A place in memory that a pass leaves something in.
  struct Place {
    RuleMemory In;
    /// The address that it is counted from, if that is not where In begins.
    /// With Beside, it is in the original, and the address in the shadow.
    const Value *Base = nullptr;
    bool Beside = false;
  };

  /// Add \p By to \p Found if it can write to the \p Size bytes from \p Start
  /// of \p At, where it stores \p P, and to \p Ends where in them it begins or
  /// ends to.
  void addWriter(const Instruction &By, const HeldPointer &P, const Place &At,
                 int64_t Start, int64_t Size, Writers &Found,
                 std::set<int64_t> *Ends) {
    Work++;
    auto CB = dyn_cast<CallBase>(&By);
    if (CB && !isa<AnyMemIntrinsic>(CB)) {
      // What malloc returns has no value yet.
      bool Clears = isNull(P) && getFuncNameFromCall(CB) == "calloc";
      if ((!isNull(P) || Clears) && !At.Base &&
          mayOverlap({P.At, sizeOf(P)}, {{Start}, Size}))
        Found.push_back({&By, P, 0, Clears || (isReallocation(*CB) && P.Int),
                         AnySize, /*Number*/ false});
      return;
    }
    int64_t Length = sizeOf(P);
    if (auto Fill = dyn_cast<AnyMemIntrinsic>(&By))
      Length = sizeOf(*Fill);
    else if (auto Store = dyn_cast<StoreInst>(&By))
      Length = DL.getTypeStoreSize(Store->getValueOperand()->getType())
                   .getKnownMinValue();
    ByteOffset From;
    bool Certain = false;
    if (!reaches(By, Length, At, Start, Size, From, Certain))
      return;
    // What a copy writes is known for each address in it.
    if (isa<AnyMemTransferInst>(By) && isExact(P.At) && !At.Base &&
        !mayOverlap({P.At, sizeOf(P)}, {{Start}, Size}))
      return;
    if (Ends && isExact(From)) {
      if (From.Start > Start)
        Ends->insert(From.Start);
      if (Length < Start + Size - From.Start)
        Ends->insert(From.Start + Length);
    }
    auto Known = find_if(Found, [&](const Writer &W) { return W.By == &By; });
    auto Store = dyn_cast<StoreInst>(&By);
    if (Known == Found.end())
      Found.push_back({&By, P, From.Start, Certain, Length, writesNumbers(By),
                       Store ? Store->getValueOperand() : nullptr});
    else if (!Known->P.Int && P.Int)
      Known->P = P;
  }

  /// Whether \p By writes only floating-point numbers.
  static bool writesNumbers(const Instruction &By) {
    if (auto Store = dyn_cast<StoreInst>(&By))
      return !mayHoldPointer(Store->getValueOperand()->getType());
    return copiesNumbers(By) ||
           (isa<AnyMemSetInst>(By) && StringSwitch<bool>(declaredType(By))
                                          .Case("float", true)
                                          .Case("double", true)
                                          .Case("long double", true)
                                          .Default(false));
  }

  /// Whether \p By, which writes \p Length bytes, can write to the \p Size
  /// bytes from \p Start of \p At. \p From is where in that it begins, and \p
  /// Certain tells whether it writes all of the place.
  bool reaches(const Instruction &By, int64_t Length, const Place &At,
               int64_t Start, int64_t Size, ByteOffset &From, bool &Certain) {
    const Value *Ptr = addressIn(By);
    Certain = true;
    if (At.Base) {
      auto [Base, Distance] = placeOf(Ptr);
      auto [To, Further] = placeOf(At.Base);
      if (!leadsToSame(To, Base, At.Beside)) {
        if (!canLeadToSame(To, Base, At.Beside))
          return false;
        Certain = false;
      }
      From = {Distance - Further};
    } else {
      Pointers To = heldOnWay(Ptr);
      llvm::erase_if(To, isNull);
      Certain = To.size() == 1;
      bool Any = false;
      for (const HeldPointer &Q : To) {
        if (!(anyFrom(Q.To) == anyFrom(At.In)))
          continue;
        // Which of several objects behind an argument it is.
        if (!(Q.To == At.In)) {
          if (isExact(Q.To.From) && isExact(At.In.From))
            continue;
          Certain = false;
        }
        From = Any ? any() : Q.Offset;
        Any = true;
      }
      if (!Any)
        return false;
    }
    bool Exact = isExact(From);
    if (Exact ? From.Start - Start >= Size || Start - From.Start >= Length
              : !mayOverlap({From, Length}, {{Start}, Size}))
      return false;
    Certain &= Exact && From.Start <= Start &&
               Length >= Start + Size - From.Start && Length != AnySize &&
               !isa<AtomicCmpXchgInst>(By);
    return true;
  }

  /// Change \p W, one of what findWriters finds for the \p Size bytes from
  /// \p Start of \p At, to what it is on the way that is looked at. Return
  /// false if it does not write there.
  bool writesOnWay(Writer &W, const Place &At, int64_t Start, int64_t Size) {
    if (isa<CallBase>(W.By) && !isa<AnyMemIntrinsic>(W.By))
      return true;
    ByteOffset From;
    if (!reaches(*W.By, W.Length, At, Start, Size, From, W.Certain))
      return false;
    W.Start = From.Start;
    if (W.V) {
      if (W.P.Int == W.V)
        W.P.Int = taken(W.V);
      W.V = taken(W.V);
    }
    return true;
  }

  /// Find what can write to the \p Size bytes from \p Start of \p At. Return
  /// false if that is not known.
  bool findWriters(const Place &At, int64_t Start, int64_t Size, Writers &Found,
                   std::set<int64_t> *Ends = nullptr) {
    auto isIn = [&](const RuleMemory &M) {
      if (!At.Base)
        return M == anyFrom(At.In);
      return At.Beside ? M.isShared()
                       : M == inShadows() || (isTape(M) && isShadow(M));
    };
    for (auto &Stored : Memory)
      if (isIn(Stored.first))
        for (const StoredPointer &S : Stored.second) {
          if (S.Earlier || isOutdated(S.P))
            continue;
          if (!S.By)
            return false;
          addWriter(*S.By, S.P, At, Start, Size, Found, Ends);
        }
    for (auto &Stored : StoredNumbers)
      if (isIn(Stored.first))
        for (const Instruction *I : Stored.second)
          addWriter(*I, {any(), {RuleMemory::Number}, any()}, At, Start, Size,
                    Found, Ends);
    return Found.size() <= 32;
  }

  /// Whether \p W sets every byte to zero.
  static bool clears(const Writer &W) {
    if (auto Set = dyn_cast<AnyMemSetInst>(W.By)) {
      auto C = dyn_cast<Constant>(Set->getValue());
      return C && C->isNullValue();
    }
    if (W.V) {
      auto C = dyn_cast<Constant>(W.V);
      return C && C->isNullValue();
    }
    return isa<CallBase>(W.By) && isNull(W.P);
  }

  /// Whether \p S leaves the same in a shadow as \p P in the original, where
  /// that is \p By further on.
  bool writesSame(const Writer &S, const Writer &P, int64_t By) {
    if (clears(S) && clears(P))
      return true;
    // One store can write another value on another way.
    if (S.By == P.By && S.V == P.V)
      return S.Start + By == P.Start;
    if (!runsOnce(S.By->getParent()) || !runsOnce(P.By->getParent()))
      return S.V && S.V == P.V && S.By->getParent() == P.By->getParent() &&
             S.Start + By == P.Start;
    auto Set = dyn_cast<AnyMemSetInst>(S.By),
         Other = dyn_cast<AnyMemSetInst>(P.By);
    if (Set && Other)
      return isSameValue(Set->getValue(), Other->getValue());
    if (S.V && P.V) {
      int64_t Distance = P.Start - By - S.Start;
      if (Distance == 0 && isSameValue(S.V, P.V))
        return true;
      // Two neighbors can be loaded and stored as one vector.
      auto isIn = [&](const Value *V, const Value *All, int64_t Back) {
        auto Element = dyn_cast<ExtractElementInst>(V);
        auto Idx = Element ? dyn_cast<ConstantInt>(Element->getIndexOperand())
                           : nullptr;
        return Idx &&
               (int64_t)(Idx->getZExtValue() *
                         DL.getTypeStoreSize(V->getType())) == Back &&
               isSameValue(Element->getVectorOperand(), All);
      };
      return isIn(S.V, P.V, -Distance) || isIn(P.V, S.V, Distance);
    }
    return (isExact(S.P.At) && P.P.At == plus(S.P.At, {By}) &&
            isSamePointer(S.P, P.P)) ||
           (isa<AnyMemTransferInst>(S.By) && isa<AnyMemTransferInst>(P.By) &&
            isSameInteger(S.P, P.P, {By}, /*Start*/ false));
  }

  /// Whether \p S and \p P in one call store the same, whichever way it goes.
  bool storesSame(const Writer &S, const Writer &P, int64_t By) {
    auto Store = dyn_cast<StoreInst>(S.By), Beside = dyn_cast<StoreInst>(P.By);
    if (!Store || !Beside || S.Start + By != P.Start ||
        !runsOnce(S.By->getParent()) || !runsOnce(P.By->getParent()))
      return false;
    OnWay Any(*this, nullptr);
    return isSameValue(Store->getValueOperand(), Beside->getValueOperand());
  }

  /// Whether \p S and \p P are pointers that are copied from the same place, or
  /// integers that can be such.
  bool isSamePointer(const HeldPointer &S, const HeldPointer &P) {
    auto isCopied = [&](const HeldPointer &Q) {
      const Value *Source = sourceOf(Q.Int);
      return !Q.Guess || !Q.Int ||
             (Source && none_of(held(Source), [](const HeldPointer &P) {
                return P.To.Kind == RuleMemory::Local ||
                       P.To.Kind == RuleMemory::Constant;
              }));
    };
    return S.To.isShared() && isExact(S.Offset) && isExact(S.To.From) &&
           (S.To.Kind != RuleMemory::Unknown || S.To.Arg) && P.To == S.To &&
           P.Offset == S.Offset && isCopied(S) && isCopied(P);
  }

  /// Whether \p W writes a pointer to memory of the rule's own.
  bool leavesPointer(const Writer &W) {
    if (!W.V || !W.V->getType()->isPointerTy() || canBeNumber(W.V))
      return false;
    const Pointers Ps = held(W.V);
    return any_of(Ps, [](const HeldPointer &P) { return !isNull(P); }) &&
           all_of(Ps, [](const HeldPointer &P) {
             return isNull(P) || P.To.Kind == RuleMemory::Local;
           });
  }

  /// Whether \p W writes something that does not depend on the program.
  bool writesConstant(const Writer &W) {
    if (auto Set = dyn_cast<AnyMemSetInst>(W.By))
      return isa<Constant>(Set->getValue());
    return clears(W) || (W.P.Int && !isFromProgram(W.P));
  }

  /// A way through the rule up to some block.
  struct Way {
    /// What can be in a shadow, and in each of its originals: the last writer
    /// that certainly writes there, and those after it that may. Empty if there
    /// is none, and NoMemory if it is not allocated yet.
    std::vector<std::vector<int>> Last;
    /// The value of each of Conditions that a branch has tested. For the
    /// default case of a switch that is the switch.
    std::map<unsigned, const Value *> Known;
    /// The values of the PHI nodes that matter for the writers.
    Choices Taken;
    bool operator<(const Way &Other) const {
      return std::tie(Last, Known, Taken) <
             std::tie(Other.Last, Other.Known, Other.Taken);
    }
  };
  static constexpr int NoMemory = -1;

  /// The conditions that several branches test, or one does several times, and
  /// which of them are tested in a block or after it.
  SmallVector<const Value *, 8> Conditions;
  std::map<const BasicBlock *, std::set<unsigned>> Tested;
  std::map<const Value *, std::pair<int, bool>> ConditionOf;
  /// Those that the branch at the end of a block itself tests.
  std::map<const BasicBlock *, std::set<unsigned>> TestedAtEnd;
  /// The blocks of Returning, each after what follows it, except in loops.
  SmallVector<const BasicBlock *, 16> Backwards;

  /// Which of Conditions \p V is, or -1, and whether it is its opposite.
  std::pair<int, bool> findCondition(const Value *V) {
    auto Known = ConditionOf.find(V);
    if (Known != ConditionOf.end())
      return Known->second;
    std::pair<int, bool> Found = {-1, false};
    auto I = dyn_cast<Instruction>(V);
    for (size_t i = 0; i < Conditions.size() && Found.first < 0; i++) {
      if (I && !runsOnce(I->getParent()))
        break;
      auto Cmp = dyn_cast<ICmpInst>(V),
           Other = dyn_cast<ICmpInst>(Conditions[i]);
      if (V->getType() != Conditions[i]->getType())
        continue;
      if (isSameValue(V, Conditions[i]))
        Found = {i, false};
      else if (Cmp && Other &&
               Cmp->getPredicate() == Other->getInversePredicate() &&
               isSameValue(Cmp->getOperand(0), Other->getOperand(0)) &&
               isSameValue(Cmp->getOperand(1), Other->getOperand(1)))
        Found = {i, true};
    }
    return ConditionOf[V] = Found;
  }

  /// Find Conditions.
  void findConditions() {
    if (!Tested.empty())
      return;
    std::map<unsigned, unsigned> Times;
    for (const BasicBlock *BB : Returning) {
      auto &Here = Tested[BB];
      SmallVector<const Value *, 4> Todo;
      if (isConditionalBranch(BB->getTerminator())) {
        Todo.push_back(getBranchCondition(BB->getTerminator()));
      } else if (auto Switch = dyn_cast<SwitchInst>(BB->getTerminator())) {
        Todo.push_back(Switch->getCondition());
      }
      while (!Todo.empty()) {
        const Value *V = Todo.pop_back_val(), *A, *B;
        if (match(V, m_Not(m_Value(A))) || match(V, m_Freeze(m_Value(A)))) {
          Todo.push_back(A);
          continue;
        }
        // One of two can be known to hold, but not which.
        if (match(V, m_LogicalAnd(m_Value(A), m_Value(B))) ||
            match(V, m_LogicalOr(m_Value(A), m_Value(B)))) {
          Todo.push_back(A);
          Todo.push_back(B);
        }
        if (!isa<Constant>(V)) {
          int Of = findCondition(V).first;
          auto I = dyn_cast<Instruction>(V);
          if (Of < 0 && Conditions.size() < 64 &&
              (!I || runsOnce(I->getParent()))) {
            Of = Conditions.size();
            Conditions.push_back(V);
            ConditionOf[V] = {Of, false};
          }
          // The values that a PHI node joins can be known.
          if (Of >= 0 && Here.insert(Of).second)
            Times[Of] += runsOnce(BB) && !isa<PHINode>(V) ? 1 : 2;
        }
      }
    }
    // One comparison of a value can tell the result of another.
    std::map<const Value *, std::set<unsigned>> Beside;
    auto comparedIn = [&](unsigned Of) -> std::set<unsigned> & {
      auto Cmp = dyn_cast<ICmpInst>(Conditions[Of]);
      return Beside[Cmp ? Cmp->getOperand(0) : Conditions[Of]];
    };
    for (unsigned i = 0; i < Conditions.size(); i++)
      comparedIn(i).insert(i);
    for (auto &In : Tested) {
      std::set<unsigned> All;
      for (unsigned Of : In.second) {
        auto &Same = comparedIn(Of);
        unsigned Count = 0;
        for (unsigned i : Same)
          Count += Times[i];
        if (Count > 1)
          All.insert(Same.begin(), Same.end());
      }
      In.second = std::move(All);
    }
    TestedAtEnd = Tested;
    for (BasicBlock *BB : post_order(&F))
      if (Returning.count(BB))
        Backwards.push_back(BB);
    for (bool Again = true; Again;) {
      Again = false;
      for (const BasicBlock *BB : Returning)
        for (const BasicBlock *Next : successors(BB)) {
          auto Found = Tested.find(Next);
          if (Found == Tested.end())
            continue;
          size_t Before = Tested[BB].size();
          std::set<unsigned> After = Found->second;
          Tested[BB].insert(After.begin(), After.end());
          Again |= Tested[BB].size() != Before;
        }
    }
  }

  /// Whether \p V can have the value \p Is on a way where \p Known holds. Add
  /// to that what follows. The shadow of argument \p Of is not the original.
  bool assume(const Value *V, bool Is, std::map<unsigned, const Value *> &Known,
              int Of, unsigned Depth = 0) {
    if (auto C = dyn_cast<ConstantInt>(V))
      return C->isOne() == Is;
    const Value *A, *B;
    if (Depth > 4)
      return true;
    if (match(V, m_Not(m_Value(A))))
      return assume(A, !Is, Known, Of, Depth + 1);
    if (match(V, m_Freeze(m_Value(A))))
      return assume(A, Is, Known, Of, Depth + 1);
    bool And = match(V, m_LogicalAnd(m_Value(A), m_Value(B)));
    if (And || match(V, m_LogicalOr(m_Value(A), m_Value(B)))) {
      if (auto Whole = Known; !note(V, Is, Whole))
        return false;
      if (And == Is)
        return assume(A, Is, Known, Of, Depth + 1) &&
               assume(B, Is, Known, Of, Depth + 1);
      auto can = [&](const Value *X, bool Be) {
        auto Copy = Known;
        return assume(X, Be, Copy, Of, Depth + 1);
      };
      // One of both is enough.
      if (!can(A, !Is) || !can(B, !Is))
        return true;
      if (!can(A, Is))
        return assume(B, Is, Known, Of, Depth + 1);
      if (!can(B, Is))
        return assume(A, Is, Known, Of, Depth + 1);
      return note(V, Is, Known);
    }
    auto Cmp = dyn_cast<ICmpInst>(V);
    if (Of >= 0 && Cmp && Cmp->isEquality()) {
      auto X = dyn_cast<Argument>(Cmp->getOperand(0)),
           Y = dyn_cast<Argument>(Cmp->getOperand(1));
      if (X && Y && Parameters[X->getArgNo()] >= 0)
        std::swap(X, Y);
      if (X && Y && Parameters[Y->getArgNo()] == Of &&
          shadowedArgument(F, Parameters, X->getArgNo()) == Of)
        return (Cmp->getPredicate() == ICmpInst::ICMP_NE) == Is;
    }
    if (V->getType()->isIntegerTy(1))
      for (auto &[Of, Value] : Known)
        if (Conditions[Of]->getType()->isIntegerTy(1))
          if (auto Implied = isImpliedCondition(
                  Conditions[Of], V, DL, cast<ConstantInt>(Value)->isOne()))
            if (*Implied != Is)
              return false;
    return note(V, Is, Known);
  }

  /// Add to \p Known that \p V has the value \p Is, if it is one of Conditions.
  /// Return whether it can.
  bool note(const Value *V, bool Is, std::map<unsigned, const Value *> &Known) {
    auto [Idx, Opposite] = findCondition(V);
    if (Idx < 0)
      return true;
    const Value *Now = ConstantInt::getBool(F.getContext(), Is != Opposite);
    return Known.try_emplace(Idx, Now).first->second == Now;
  }

  /// Follow \p At from the end of \p BB to each block that can be next.
  template <typename T>
  void followBranch(const BasicBlock *BB, const Way &At, int Of, T &&Go) {
    const Instruction *Br = BB->getTerminator();
    if (isConditionalBranch(Br) && Br->getSuccessor(0) != Br->getSuccessor(1)) {
      for (bool Is : {true, false}) {
        Way Next = At;
        if (assume(getBranchCondition(Br), Is, Next.Known, Of))
          Go(Br->getSuccessor(!Is), std::move(Next));
      }
      return;
    }
    auto Switch = dyn_cast<SwitchInst>(BB->getTerminator());
    int Idx = Switch ? findCondition(Switch->getCondition()).first : -1;
    if (Idx < 0) {
      for (const BasicBlock *Next : successors(BB))
        Go(Next, Way(At));
      return;
    }
    auto hasCase = [](const SwitchInst &In, const ConstantInt &C) {
      return any_of(In.cases(), [&](const auto &Case) {
        return Case.getCaseValue()->getValue() == C.getValue();
      });
    };
    auto Found = At.Known.find(Idx);
    auto Before = Found == At.Known.end() ? nullptr : Found->second;
    auto Value = dyn_cast_or_null<ConstantInt>(Before);
    auto Default = dyn_cast_or_null<SwitchInst>(Before);
    for (const auto &Case : Switch->cases()) {
      auto C = Case.getCaseValue();
      if ((Value && Value->getValue() != C->getValue()) ||
          (Default && hasCase(*Default, *C)))
        continue;
      Way Next = At;
      Next.Known[Idx] = C;
      Go(Case.getCaseSuccessor(), std::move(Next));
    }
    if (!Value || !hasCase(*Switch, *Value)) {
      Way Next = At;
      Next.Known.try_emplace(Idx, Switch);
      Go(Switch->getDefaultDest(), std::move(Next));
    }
  }

  /// Add to \p Found which of Conditions \p V depends on.
  void findTested(const Value *V, std::set<unsigned> &Found,
                  SmallPtrSetImpl<const PHINode *> &Joins) {
    SmallVector<const Value *, 4> Todo = {V};
    while (!Todo.empty()) {
      const Value *Next = Todo.pop_back_val(), *A, *B;
      if (match(Next, m_Not(m_Value(A))) || match(Next, m_Freeze(m_Value(A)))) {
        Todo.push_back(A);
      } else {
        if (match(Next, m_LogicalAnd(m_Value(A), m_Value(B))) ||
            match(Next, m_LogicalOr(m_Value(A), m_Value(B)))) {
          Todo.push_back(A);
          Todo.push_back(B);
        }
        int Of = isa<Constant>(Next) ? -1 : findCondition(Next).first;
        if (Of >= 0)
          Found.insert(Of);
        auto PN = dyn_cast<PHINode>(Next);
        if (PN && Joins.insert(PN).second)
          Todo.append(PN->op_begin(), PN->op_end());
      }
    }
  }

  /// Which of Conditions decide which of \p Blocks runs next, or which value
  /// one of \p Joins gets.
  std::set<unsigned> findRelevant(SmallPtrSet<const BasicBlock *, 16> Blocks,
                                  SmallPtrSet<const PHINode *, 8> Joins) {
    std::set<unsigned> Relevant;
    for (size_t Before = ~size_t(0); Before != Joins.size();) {
      Before = Joins.size();
      for (const PHINode *PN : Joins)
        Blocks.insert(PN->block_begin(), PN->block_end());
      // The first of Blocks, or of those that decide which it is, that runs
      // from a block on. Null if the rule returns before that.
      DenseMap<const BasicBlock *, const BasicBlock *> First;
      for (bool Again = true; Again;) {
        Again = false;
        Work += Backwards.size();
        for (const BasicBlock *BB : Backwards) {
          const BasicBlock *Only = nullptr;
          bool Any = isa<ReturnInst>(BB->getTerminator()), Several = false;
          for (const BasicBlock *Next : successors(BB)) {
            auto Found = First.find(Next);
            if (Found == First.end())
              continue;
            Several |= Any && Found->second != Only;
            Only = Found->second;
            Any = true;
          }
          if (Several)
            for (unsigned Of : TestedAtEnd[BB])
              if (Relevant.insert(Of).second)
                findTested(Conditions[Of], Relevant, Joins);
          if (Several || Blocks.count(BB))
            Only = BB;
          else if (!Any)
            continue;
          auto [It, New] = First.try_emplace(BB, Only);
          if (New || (It->second != Only && It->second != BB)) {
            It->second = Only;
            Again = true;
          }
        }
      }
    }
    return Relevant;
  }

  /// The PHI nodes that the addresses and values of \p Written depend on.
  SmallPtrSet<const PHINode *, 8> findJoins(ArrayRef<Writers> Written) const {
    SmallPtrSet<const PHINode *, 8> Joins;
    SmallPtrSet<const Value *, 32> Seen;
    SmallVector<const Value *, 32> Todo;
    for (const Writers &Ws : Written)
      for (const Writer &W : Ws)
        if (!isa<CallBase>(W.By) || isa<AnyMemIntrinsic>(W.By))
          Todo.append(W.By->op_begin(), W.By->op_end());
    while (!Todo.empty() && Seen.size() < 256) {
      auto I = dyn_cast<Instruction>(Todo.pop_back_val());
      if (!I || isa<CallBase>(I) || !Seen.insert(I).second)
        continue;
      if (auto PN = dyn_cast<PHINode>(I))
        if (runsOnce(PN->getParent()))
          Joins.insert(PN);
      Todo.append(I->op_begin(), I->op_end());
    }
    return Joins;
  }

  /// Find in \p Final what can be in each of \p Places, \p Size bytes from the
  /// second member, when the rule returns, as in Way::Last, and on which way.
  /// \p Written can write there. Each place is in memory that \p New allocates,
  /// if that is not null. The shadow of argument \p Of is not the original.
  /// Return false if that are too many.
  using Ending = std::pair<std::vector<std::vector<int>>, Choices>;
  bool followWays(ArrayRef<std::pair<Place, int64_t>> Places, int64_t Size,
                  ArrayRef<Writers> Written, ArrayRef<const Instruction *> New,
                  int Of, std::set<Ending> &Final) {
    findConditions();
    auto Joins = findJoins(Written);
    // With less detail if there are too many ways.
    for (unsigned Detail = 2;; Detail--) {
      Final.clear();
      if (followWays(Places, Size, Written, New, Of, Final, Joins, Detail > 0))
        return true;
      if (Detail == 0 || Work > MaxWork)
        return false;
      Joins.clear();
    }
  }
  bool followWays(ArrayRef<std::pair<Place, int64_t>> Places, int64_t Size,
                  ArrayRef<Writers> Written, ArrayRef<const Instruction *> New,
                  int Of, std::set<Ending> &Final,
                  const SmallPtrSet<const PHINode *, 8> &Joins, bool Test) {
    // The writers and allocations in each block.
    struct Step {
      const Instruction *I;
      size_t Of;
      /// Which writer this is, or -1.
      int Idx;
    };
    std::map<const BasicBlock *, SmallVector<Step, 4>> Steps;
    for (size_t i = 0; i < Written.size(); i++) {
      if (New[i])
        Steps[New[i]->getParent()].push_back({New[i], i, -1});
      for (size_t j = 0; j < Written[i].size(); j++)
        Steps[Written[i][j].By->getParent()].push_back(
            {Written[i][j].By, i, (int)j});
    }
    for (auto &In : Steps)
      llvm::stable_sort(In.second, [](const Step &A, const Step &B) {
        return A.I == B.I ? A.Idx < B.Idx : A.I->comesBefore(B.I);
      });
    std::set<unsigned> Relevant;
    if (Test) {
      SmallPtrSet<const BasicBlock *, 16> Blocks;
      for (auto &In : Steps)
        Blocks.insert(In.first);
      Relevant = findRelevant(std::move(Blocks), Joins);
      // As many as when it was tried with some of these.
      if (any_of(TooMany, [&](const auto &Of) {
            return std::includes(Relevant.begin(), Relevant.end(),
                                 Of.first.begin(), Of.first.end()) &&
                   all_of(Of.second,
                          [&](const PHINode *PN) { return Joins.count(PN); });
          }))
        return false;
    }
    const unsigned MaxWays = 5000 + 4 * F.size();
    const std::vector<int> None = {NoMemory};
    std::map<const BasicBlock *, std::set<Way>> Seen;
    SmallVector<std::pair<const BasicBlock *, Way>, 16> Todo;
    Way First;
    for (const Instruction *I : New)
      First.Last.push_back(I ? None : std::vector<int>());
    Todo.push_back({&F.getEntryBlock(), First});
    for (unsigned Ways = 0; !Todo.empty(); Ways++) {
      if (Ways > MaxWays || (Work += 64) > MaxWork) {
        if (!Relevant.empty() || !Joins.empty())
          TooMany.push_back({Relevant, Joins});
        return false;
      }
      auto [BB, At] = Todo.pop_back_val();
      if (!Seen[BB].insert(At).second)
        continue;
      auto Here = Steps.find(BB);
      if (Here != Steps.end()) {
        OnWay Look(*this, &At.Taken);
        for (const Step &S : Here->second) {
          auto &Last = At.Last[S.Of];
          if (S.Idx < 0) {
            // This is about the previous object then.
            if (Last != None)
              Final.insert({At.Last, At.Taken});
            Last.clear();
            continue;
          }
          Writer W = Written[S.Of][S.Idx];
          if (Last == None ||
              (!W.Certain && !writesOnWay(W, Places[S.Of].first,
                                          Places[S.Of].second, Size)) ||
              (W.Number && !W.Certain))
            continue;
          if (W.Certain)
            Last.clear();
          else
            llvm::erase_if(Last, [&](int Idx) { return Idx == 2 * S.Idx; });
          Last.push_back(2 * S.Idx + W.Certain);
        }
      }
      if (isa<ReturnInst>(BB->getTerminator()))
        Final.insert({At.Last, At.Taken});
      auto go = [&, BB = BB](const BasicBlock *Next, Way &&Then) {
        if (!Returning.count(const_cast<BasicBlock *>(Next)))
          return;
        const auto &Later = Tested[Next];
        SmallVector<Way, 2> All = {std::move(Then)};
        for (const PHINode &PN : Next->phis()) {
          const Value *In = PN.getIncomingValueForBlock(BB);
          if (Joins.count(&PN))
            for (Way &W : All)
              W.Taken[&PN] = In;
          int Idx = Test && PN.getType()->isIntegerTy(1)
                        ? findCondition(&PN).first
                        : -1;
          if (Idx < 0 || !Later.count(Idx) || !Relevant.count(Idx))
            continue;
          SmallVector<Way, 2> Split;
          for (const Way &W : All)
            for (bool Is : {true, false}) {
              Way Copy = W;
              if (!assume(In, Is, Copy.Known, Of))
                continue;
              Copy.Known[Idx] = ConstantInt::getBool(F.getContext(), Is);
              Split.push_back(std::move(Copy));
            }
          All = std::move(Split);
        }
        for (Way &W : All) {
          // What is not tested again makes no difference.
          for (auto It = W.Known.begin(); It != W.Known.end();)
            It = Later.count(It->first) && Relevant.count(It->first)
                     ? std::next(It)
                     : W.Known.erase(It);
          Todo.push_back({Next, std::move(W)});
        }
      };
      followBranch(BB, At, Of, go);
    }
    return true;
  }

  /// The tests and PHI nodes with which followWays has found too many ways.
  SmallVector<std::pair<std::set<unsigned>, SmallPtrSet<const PHINode *, 8>>, 4>
      TooMany;

  /// Whether the addresses \p A in \p Shadow and \p B in \p Original are the
  /// same, \p By further on in the original.
  bool isSameAddress(const Value *A, const Place &Shadow, const Value *B,
                     const Place &Original, int64_t By, unsigned Depth = 0) {
    if (Shadow.Base)
      return leadsToSameMember(A, B, /*Beside*/ true);
    auto X = placeOf(A), Y = placeOf(B);
    auto I = dyn_cast<GetElementPtrInst>(X.first),
         J = dyn_cast<GetElementPtrInst>(Y.first);
    if (I && J && Depth < 4 && X.second == Y.second &&
        I->getSourceElementType() == J->getSourceElementType() &&
        I->getNumIndices() == J->getNumIndices() &&
        all_of(zip(I->indices(), J->indices()), [&](const auto &Both) {
          return isSameValue(std::get<0>(Both), std::get<1>(Both));
        }))
      return isSameAddress(I->getPointerOperand(), Shadow,
                           J->getPointerOperand(), Original, By, Depth + 1);
    Pointers P = heldOnWay(A), Q = heldOnWay(B);
    llvm::erase_if(P, isNull);
    llvm::erase_if(Q, isNull);
    return P.size() == 1 && Q.size() == 1 && P[0].To == Shadow.In &&
           Q[0].To == Original.In && isExact(P[0].Offset) &&
           Q[0].Offset == plus(P[0].Offset, {By});
  }

  /// The object that \p W enlarges, if it is one of the rule's own.
  const Instruction *enlargedBy(const Writer &W) {
    auto CB = dyn_cast<CallBase>(W.By);
    if (!CB || !isReallocation(*CB) || !W.P.Int)
      return nullptr;
    Pointers Old = held(CB->getArgOperand(0));
    llvm::erase_if(Old, isNull);
    return Old.size() == 1 && isExact(Old[0].Offset) && Old[0].Offset.Start == 0
               ? allocationOf(Old[0].To)
               : nullptr;
  }

  /// What the original has where a shadow has memory of the rule's own, if that
  /// is memory of the program further on: Root is a pointer that the original
  /// has, and each of Steps how far behind the pointer before the next one is.
  struct Trail {
    HeldPointer Root;
    SmallVector<int64_t, 3> Steps;
    bool operator<(const Trail &Other) const {
      auto key = [](const Trail &T) {
        return std::make_tuple(
            T.Root.To, T.Root.Offset.Start,
            std::vector<int64_t>(T.Steps.begin(), T.Steps.end()));
      };
      return key(*this) < key(Other);
    }
  };

  /// Whether \p Ptr is the pointer behind the first \p Steps of \p Of, and the
  /// rule changes nothing on the way there or in what it points to.
  bool isBehind(const Value *Ptr, const Trail &Of, size_t Steps) {
    auto isKept = [&](const Value *V) {
      return all_of(held(V), [&](const HeldPointer &P) {
        return P.To.isShared() && isUnchanged(P.To, any(), AnySize);
      });
    };
    if (Steps == 0) {
      Pointers To = heldOnWay(Ptr);
      llvm::erase_if(To, isNull);
      const RuleMemory &M = Of.Root.To;
      RuleMemory From = {RuleMemory::Argument, M.Arg};
      if (M.Object)
        From = {RuleMemory::Global, 0, M.Object};
      return To.size() == 1 && To[0].To == M &&
             To[0].Offset == Of.Root.Offset && isKept(Ptr) &&
             isUnchanged(From, M.From, PointerSize);
    }
    auto [Base, Distance] = placeOf(Ptr);
    auto Load = dyn_cast<LoadInst>(Base);
    if (!Load || Distance != 0 || !isKept(Load->getPointerOperand()))
      return false;
    auto From = placeOf(Load->getPointerOperand());
    return From.second == Of.Steps[Steps - 1] &&
           isBehind(From.first, Of, Steps - 1);
  }

  /// Whether every call leaves in the \p Size bytes from \p Start of a
  /// \p Shadow what it leaves in the original, some bytes further on. That is
  /// one of \p Originals. If there is none, whether every call leaves the same
  /// constant there, or what the original has behind \p Of, where the address
  /// that it is counted from is \p Begin bytes further on in the shadow.
  bool isRight(const Place &Shadow, int64_t Start, int64_t Size,
               ArrayRef<std::pair<Place, int64_t>> Originals,
               unsigned Depth = 0, const Trail *Behind = nullptr,
               int64_t Begin = 0) {
    SmallVector<Writers, 2> Written(1 + Originals.size());
    SmallVector<const Instruction *, 2> New = {allocationOf(Shadow.In)};
    const Writers &Ss = Written[0];
    if (!findWriters(Shadow, Start, Size, Written[0]))
      return false;
    // One place in the code can allocate several objects.
    if (New[0] && !runsOnce(New[0]->getParent()) &&
        (!Originals.empty() || any_of(Ss, [&](const Writer &W) {
          return W.By != New[0] && baseOf(addressIn(*W.By)).first != New[0];
        })))
      return false;
    for (size_t i = 0; i < Originals.size(); i++) {
      auto &[In, By] = Originals[i];
      New.push_back(allocationOf(In.In));
      if (!findWriters(In, Start + By, Size, Written[i + 1]) ||
          (New.back() && !runsOnce(New.back()->getParent())))
        return false;
    }
    int Of = -1;
    if (Shadow.Base) {
      if (auto Arg = rootOf(Shadow.Base))
        Of = shadowedArgument(F, Parameters, Arg->getArgNo());
    } else if (Shadow.In.Kind == RuleMemory::Shadow && Shadow.In.Arg) {
      Of = Shadow.In.Arg - 1;
    }
    SmallVector<std::pair<Place, int64_t>, 2> Places = {{Shadow, Start}};
    for (auto &[In, By] : Originals)
      Places.push_back({In, Start + By});
    std::set<Ending> Final;
    if (!followWays(Places, Size, Written, New, Of, Final))
      return false;
    const std::vector<int> None = {NoMemory};
    // The writers that Way::Last means, now that all of the way is known.
    auto writersOf = [&](size_t i, const std::vector<int> &Last) {
      Writers Found;
      for (int Idx : Last) {
        Writer W = Written[i][Idx / 2];
        if (!writesOnWay(W, Places[i].first, Places[i].second, Size) ||
            (W.Number && !W.Certain))
          continue;
        if (W.Certain)
          Found.clear();
        Found.push_back(std::move(W));
      }
      return Found;
    };
    // Whether only one thing can be there.
    auto isOnly = [](const Writers &Last) {
      return Last.size() == 1 && Last[0].Certain;
    };
    if (Originals.empty()) {
      std::optional<Writer> Set;
      bool Always = true, Copies = false;
      for (const auto &[Last, Taken] : Final) {
        if (Last[0] == None)
          continue;
        OnWay Look(*this, &Taken);
        const Writers Left = writersOf(0, Last[0]);
        if (Left.empty()) {
          Always = false;
          continue;
        }
        if (!isOnly(Left))
          return false;
        const Writer &W = Left[0];
        if (W.Number)
          continue;
        const Value *Source = Behind ? sourceOf(W.P.Int) : nullptr;
        if (Source) {
          auto From = placeOf(Source);
          if (From.second != W.Start - Begin ||
              !isBehind(From.first, *Behind, Behind->Steps.size()))
            return false;
          Copies = true;
          continue;
        }
        if (!writesConstant(W))
          return false;
        // That was on another way.
        OnWay Any(*this, nullptr);
        if (Set && !writesSame(*Set, W, 0))
          return false;
        Set = W;
      }
      if (Copies)
        return Always && !Set;
      // The reverse pass can clear what it is done with.
      return Always || (Set && clears(*Set) && Augmented && !New[0]);
    }
    auto copiesOriginal = [&](const Writer &S, const Place &In, int64_t By) {
      if (!Shadow.Base)
        return isFromOriginal(S.P, In.In, {By});
      const Value *Source = sourceOf(S.P.Int);
      if (!Source)
        return false;
      auto From = placeOf(Source), To = placeOf(Shadow.Base);
      return From.second == To.second + S.Start &&
             leadsToSame(To.first, From.first, /*Beside*/ true) &&
             all_of(held(Source), [&](const HeldPointer &P) {
               return P.To.isShared() && isUnchanged(P.To, any(), AnySize);
             });
    };
    auto areSame = [&](const Writers &Last, const Writers &Other, size_t i) {
      auto &[In, By] = Originals[i];
      if (Last.empty())
        return all_of(Other, [](const Writer &P) { return P.Number; });
      if (isOnly(Last)) {
        const Writer &S = Last[0];
        if (S.Number || leavesPointer(S) || copiesOriginal(S, In, By))
          return true;
        const Writer *P = isOnly(Other) ? &Other[0] : nullptr;
        if (P && P->Number && clears(S) && !hasIntegerType(*S.By))
          return true;
        // What was there before.
        const Instruction *Old = enlargedBy(S),
                          *Beside = P ? enlargedBy(*P) : nullptr;
        if (Old || Beside) {
          OnWay Look(*this, nullptr);
          Place Of = Shadow, To = In;
          if (Old)
            Of = {{RuleMemory::Local, 0, Old}};
          if (Beside)
            To = {{RuleMemory::Local, 0, Beside}};
          return Depth < 2 && isRight(Of, Start, Size, {{To, By}}, Depth + 1);
        }
      }
      return Last.size() == Other.size() &&
             all_of(zip(Last, Other), [&, &In = In, By = By](const auto &Both) {
               const auto &[S, P] = Both;
               if (S.Certain != P.Certain || P.Number ||
                   !(writesSame(S, P, By) || storesSame(S, P, By)))
                 return false;
               if (S.Certain)
                 return true;
               auto Fill = dyn_cast<AnyMemIntrinsic>(S.By),
                    Other = dyn_cast<AnyMemIntrinsic>(P.By);
               auto isKnown = [&](const Instruction *I) {
                 return runsOnce(I->getParent()) &&
                        (isa<StoreInst>(I) || isa<AnyMemIntrinsic>(I));
               };
               return S.By != P.By && isKnown(S.By) && isKnown(P.By) &&
                      (Fill && Other
                           ? isSameValue(Fill->getLength(), Other->getLength())
                           : S.Length == P.Length) &&
                      isSameAddress(addressIn(*S.By), Shadow, addressIn(*P.By),
                                    In, By);
             });
    };
    // Whether \p Last copies this place from the one with index \p From, which
    // nothing can change afterwards.
    auto copies = [&](const Writers &Last, size_t To, size_t From) {
      const auto &[In, At] = Places[From];
      auto Copy =
          isOnly(Last) ? dyn_cast<AnyMemTransferInst>(Last[0].By) : nullptr;
      if (!Copy || !runsOnce(Copy->getParent()) || In.Base)
        return false;
      const Pointers Of = heldOnWay(Copy->getRawSource());
      return Of.size() == 1 && Of[0].To == In.In && isExact(Of[0].Offset) &&
             Of[0].Offset.Start - Last[0].Start == At - Places[To].second &&
             none_of(Written[From], [&](const Writer &W) {
               return isPotentiallyReachable(Copy, W.By, nullptr, &DT, &LI);
             });
    };
    return all_of(Final, [&](const Ending &At) {
      const auto &Last = At.first;
      if (Last[0] == None)
        return true;
      OnWay Look(*this, &At.second);
      const Writers Ends = writersOf(0, Last[0]);
      bool Any = Ends.empty();
      for (size_t i = 0; i < Originals.size(); i++)
        if (Last[i + 1] != None) {
          Any = true;
          const Writers Others = writersOf(i + 1, Last[i + 1]);
          if (!areSame(Ends, Others, i) && !copies(Ends, 0, i + 1) &&
              !copies(Others, i + 1, 0))
            return false;
        }
      return Any;
    });
  }

  /// Whether \p S, which a shadow holds in \p M, is an integer at a known
  /// place. Eight bytes that are set to zero can be a floating-point number.
  bool isInteger(const HeldPointer &S, const RuleMemory &M) {
    if (!S.Int || !isExact(S.At))
      return false;
    return !isNull(S) || sizeOf(S) < PointerSize ||
           any_of(Memory[M], [&](const StoredPointer &Stored) {
             return Stored.By && Stored.P.Int == S.Int && Stored.P.At == S.At &&
                    hasIntegerType(*Stored.By);
           });
  }

  /// Check the integer \p S in \p M of a shadow. One that the program has, and
  /// that the original does not get as well, can say where the program has the
  /// memory for the shadow. Which constant is there can depend on the program
  /// as well, unless \p Alone tells that the shadow has this memory in every
  /// call. Then only what all calls set to the same is left out.
  bool checkInteger(const HeldPointer &S, const RuleMemory &M,
                    ArrayRef<std::pair<Place, int64_t>> Originals, bool Alone,
                    const Trail *Behind, int64_t Begin) {
    // How much a copy writes need not be known.
    const int64_t Start = S.At.Start, Size = std::min(sizeOf(S), AnySize / 4);
    const Instruction *New = allocationOf(M);
    // How much of a list is set depends on its length.
    const bool Fixed = !New || hasConstantSize(*New);
    bool Right = !Fixed && !isFromProgram(S);
    if (!Right) {
      // Some of it can be replaced by something else.
      std::set<int64_t> Ends = {Start, Start + Size};
      auto findEnds = [&](Place In, int64_t By) {
        for (unsigned Depth = 0; Depth < 3; Depth++) {
          std::set<int64_t> Others;
          Writers Found;
          if (!findWriters(In, Start + By, Size, Found, &Others))
            return false;
          for (int64_t End : Others)
            Ends.insert(End - By);
          const Instruction *Old = nullptr;
          for (const Writer &W : Found)
            if (auto Object = enlargedBy(W))
              Old = Object;
          if (!Old)
            break;
          In = {{RuleMemory::Local, 0, Old}};
        }
        return true;
      };
      Right = findEnds({M}, 0);
      for (const auto &[In, By] : Originals)
        Right &= findEnds(In, By);
      auto areRight = [&](ArrayRef<std::pair<Place, int64_t>> Of) {
        for (auto It = Ends.begin(); std::next(It) != Ends.end(); ++It)
          if (!isRight({M}, *It, *std::next(It) - *It, Of, 0,
                       Of.empty() ? Behind : nullptr, Begin))
            return false;
        return true;
      };
      const bool Same = Right && S.To.Kind == RuleMemory::Local &&
                        !Originals.empty() && areRight(Originals);
      // If it is the size of a list, what is in that does not matter.
      if (Same && isSize(S.Int))
        SameNumbers.insert({M, S.Int, Start});
      Right = Same || (Right && ((Fixed && Alone && areRight({})) ||
                                 (!Originals.empty() && areRight(Originals))));
    }
    if (!Right)
      addConflict(S.Guess ? BatchedRule::Conflict::Copied
                          : BatchedRule::Conflict::OtherNumber,
                  S.Guess ? S.To : RuleMemory{RuleMemory::Number});
    return Right;
  }

  /// The integers of the shadows that are the same as in the original and only
  /// tell how far addresses of the rule's own are apart.
  std::set<std::tuple<RuleMemory, const Value *, int64_t>> SameNumbers;

  /// Check all integers in \p M of a shadow. The parameters are as for
  /// checkInteger.
  void checkIntegers(const RuleMemory &M,
                     ArrayRef<std::pair<Place, int64_t>> Originals, bool Alone,
                     const Trail *Behind = nullptr, int64_t Begin = 0) {
    Pointers Held = Left[M];
    Held.append(LeftIntegers[M]);
    // Saying it once is enough.
    for (const HeldPointer &S : Held)
      if (isInteger(S, M) &&
          !checkInteger(S, M, Originals, Alone, Behind, Begin))
        break;
    // The program's own pointer means a constant if the original has it too.
    for (const HeldPointer &S : Held)
      if (S.To.isShared() && !S.Int && isExact(S.At) && !Originals.empty() &&
          !isRight({M}, S.At.Start, PointerSize, Originals)) {
        addConflict(BatchedRule::Conflict::SharedShadow, S.To);
        break;
      }
    for (const StoredPointer &S : Memory[M])
      if (auto Set = dyn_cast_or_null<AnyMemSetInst>(S.By))
        if (!S.Earlier && !isa<Constant>(Set->getValue()))
          addConflict(BatchedRule::Conflict::OtherNumber, {RuleMemory::Number});
  }

  /// Whether the only address that \p Held has in \p S.To is \p S, and the
  /// program chooses where in it that is, as for an element of a pool.
  static bool isWithinPool(const HeldPointer &S, const Pointers &Held) {
    return S.To.Kind == RuleMemory::Local && !isExact(S.Offset) &&
           none_of(Held, [&](const HeldPointer &P) {
             return P.To == S.To && isExact(P.Offset);
           });
  }

  /// An address: a pointer, indices that are added to it, each with how many
  /// bytes one is, and a number of bytes.
  struct Address {
    const Value *Base;
    SmallVector<std::pair<const Value *, int64_t>, 4> Indices;
    int64_t Distance = 0;
  };
  Address addressOf(const Value *Ptr) const {
    Address Found;
    while (true) {
      auto [Base, Distance] = baseOf(Ptr);
      Found.Base = Base;
      Found.Distance += Distance;
      auto GEP = dyn_cast<GEPOperator>(Base);
      if (!GEP)
        return Found;
      for (auto It = gep_type_begin(GEP), End = gep_type_end(GEP); It != End;
           ++It) {
        auto Idx = dyn_cast<ConstantInt>(It.getOperand());
        if (StructType *Struct = It.getStructTypeOrNull()) {
          Found.Distance +=
              (int64_t)DL.getStructLayout(Struct)->getElementOffset(
                  Idx->getZExtValue());
          continue;
        }
        const int64_t Size =
            DL.getTypeAllocSize(It.getIndexedType()).getKnownMinValue();
        if (Idx)
          Found.Distance += Idx->getSExtValue() * Size;
        else
          Found.Indices.push_back({It.getOperand(), Size});
      }
      Ptr = GEP->getPointerOperand();
    }
  }

  /// How many bytes \p A is behind \p B, if that is the same in every call.
  std::optional<int64_t> distanceFrom(const Value *A, const Value *B) {
    Address X = addressOf(A), Y = addressOf(B);
    if (X.Base != Y.Base || X.Indices.size() != Y.Indices.size())
      return std::nullopt;
    for (const auto &[Idx, Size] : X.Indices) {
      auto Same = find_if(Y.Indices, [&, Idx = Idx, Size = Size](auto &Other) {
        return Other.second == Size && isSameValue(Idx, Other.first);
      });
      if (Same == Y.Indices.end())
        return std::nullopt;
      Y.Indices.erase(Same);
    }
    return X.Distance - Y.Distance;
  }

  /// The only pointer that the rule stores or returns of those that lead to a
  /// place in \p M which the program chooses. Null if there are several.
  const Value *pointerInto(const RuleMemory &M) {
    const Value *Found = nullptr;
    auto isOnly = [&](const Value *V, const BasicBlock *In) {
      if (none_of(held(V), [&](const HeldPointer &P) {
            return P.To == M && !isExact(P.Offset);
          }))
        return true;
      // In a loop it can be another one each time.
      if (!V->getType()->isPointerTy() || !runsOnce(In) ||
          (Found && distanceFrom(V, Found) != 0))
        return false;
      Found = V;
      return true;
    };
    for (const BasicBlock *BB : Returning)
      for (const Instruction &I : *BB) {
        const Value *V = nullptr;
        if (auto Store = dyn_cast<StoreInst>(&I))
          V = Store->getValueOperand();
        else if (auto Insert = dyn_cast<InsertValueInst>(&I))
          V = Insert->getInsertedValueOperand();
        else if (auto Return = dyn_cast<ReturnInst>(&I))
          V = Return->getReturnValue();
        if (V && !V->getType()->isAggregateType() && !isOnly(V, BB))
          return nullptr;
      }
    return Found;
  }

  /// Check the integers that the rule stores in an element of such a pool, to
  /// which a shadow has the pointer \p Element, where the original has
  /// \p There.
  void checkPool(const HeldPointer &Element, const Pointers &There) {
    std::vector<std::tuple<RuleMemory, int64_t, int64_t>> Key;
    for (const HeldPointer &P : There)
      Key.push_back({P.To, P.Offset.Start, P.Offset.Step});
    if (There.empty() || !CheckedPools.insert({Element.To, Key}).second)
      return;
    const Value *Ptr = nullptr;
    for (const StoredPointer &S : Memory[Element.To]) {
      if (S.Earlier || !S.By || !S.P.Int || isExact(S.P.At) ||
          !(S.P.To.Kind == RuleMemory::Number || S.P.Guess) ||
          !isFromProgram(S.P))
        continue;
      if (!Ptr)
        Ptr = pointerInto(Element.To);
      if (!Ptr || !isInOriginal(S, Ptr, There)) {
        addConflict(BatchedRule::Conflict::OtherNumber, {RuleMemory::Number});
        return;
      }
    }
  }
  std::set<std::pair<RuleMemory,
                     std::vector<std::tuple<RuleMemory, int64_t, int64_t>>>>
      CheckedPools;

  /// Whether the original, which is the only one of \p There, has the integer
  /// \p S as far behind the pointer to it as \p S is behind \p Element.
  bool isInOriginal(const StoredPointer &S, const Value *Element,
                    const Pointers &There) {
    if (There.size() != 1 || !isOne(There[0].To) ||
        !runsOnce(S.By->getParent()) ||
        (isa<CallBase>(S.By) && !isa<AnyMemIntrinsic>(S.By)))
      return false;
    auto Start = distanceFrom(addressIn(*S.By), Element);
    if (!Start)
      return false;
    const RuleMemory &Of = There[0].To;
    const ByteOffset By = There[0].Offset;
    if (const Value *Source = sourceOf(S.P.Int); Source && isExact(By)) {
      Pointers To = held(Source);
      llvm::erase_if(To, isNull);
      if (To.size() == 1 && To[0].To == Of &&
          To[0].Offset == plus(By, {*Start}))
        return Of.isShared() ? isUnchanged(Of, any(), AnySize)
                             : isLast(*cast<Instruction>(S.P.Int), Of);
    }
    auto writerOf = [&](const StoredPointer &P) {
      auto Store = dyn_cast<StoreInst>(P.By);
      return Writer{P.By,
                    P.P,
                    *Start,
                    true,
                    sizeOf(P.P),
                    false,
                    Store ? Store->getValueOperand() : nullptr};
    };
    Writers Ps;
    if (isExact(By)) {
      if (!findWriters({Of}, *Start + By.Start, sizeOf(S.P), Ps))
        return false;
      for (Writer &P : Ps)
        P.Start -= By.Start;
    } else {
      // The program chooses a place in other memory then.
      const Value *Original = pointerInto(Of);
      if (!Original || distanceFrom(Original, Element))
        return false;
      for (const StoredPointer &P : Memory[Of]) {
        if (P.Earlier || !P.By)
          continue;
        std::optional<int64_t> At;
        if (!isa<CallBase>(P.By) || isa<AnyMemIntrinsic>(P.By))
          At = distanceFrom(addressIn(*P.By), Original);
        if (At && isa<StoreInst>(P.By) && isa<StoreInst>(S.By) &&
            !mayOverlap({{*At}, sizeOf(P.P)}, {{*Start}, sizeOf(S.P)}))
          continue;
        Ps.push_back(writerOf(P));
        Ps.back().Certain = At == Start && sizeOf(P.P) == sizeOf(S.P);
      }
    }
    const Writer Here = writerOf(S);
    return any_of(Ps, [&](const Writer &P) {
      // It runs in each call that runs S, and is the last one there.
      return P.Certain &&
             (P.By->getParent() == S.By->getParent() ||
              DT.dominates(P.By, S.By)) &&
             writesSame(Here, P, 0) && all_of(Ps, [&](const Writer &Other) {
               return Other.By == P.By || DT.dominates(Other.By, P.By) ||
                      Other.By->hasMetadata(StoresAgain);
             });
    });
  }

  /// Check what the rule stores in objects further on in a shadow argument. As
  /// the program can have a list of any length there, that is not done for
  /// constants.
  void checkFurther() {
    std::vector<std::pair<RuleMemory, StoredPointer>> Stored;
    for (auto &In : Memory)
      if (In.first == inShadows() || (isTape(In.first) && isShadow(In.first)))
        for (const StoredPointer &S : In.second)
          if (!S.Earlier && S.By && !isOutdated(S.P) &&
              !isReplaced(S, /*Before*/ nullptr))
            Stored.push_back({In.first, S});
    for (auto &[M, S] : Stored) {
      auto CB = dyn_cast<CallBase>(S.By);
      const Value *Base = nullptr;
      int64_t Start = 0;
      if (!CB || isa<AnyMemIntrinsic>(CB))
        std::tie(Base, Start) = baseOf(addressIn(*S.By));
      const bool Own = S.P.To.Kind == RuleMemory::Local;
      // What it reads from the shadow can be a number that it has stored there.
      const bool Integer =
          S.P.Int && (Own || S.P.To.Kind == RuleMemory::Number ||
                      (S.P.Guess && (S.P.To.isShared() ||
                                     S.P.To.Kind == RuleMemory::Shadow)));
      // A slot in a list can be any.
      if (Integer && !isa_and_nonnull<GetElementPtrInst>(Base) &&
          isFromProgram(S.P)) {
        Place In = {inShadows(), Base}, Original = {{}, Base, /*Beside*/ true};
        auto Arg = Base ? rootOf(Base) : nullptr;
        if (!Arg || shadowedArgument(F, Parameters, Arg->getArgNo()) < 0 ||
            !isRight(In, Start, sizeOf(S.P), {{Original, 0}})) {
          const bool Copied = S.P.Guess && S.P.To.isShared();
          addConflict(Copied ? BatchedRule::Conflict::Copied
                             : BatchedRule::Conflict::OtherNumber,
                      Copied ? S.P.To : RuleMemory{RuleMemory::Number});
          continue;
        }
        // What is in a list does not matter if this is its size.
        if (Own && isSize(S.P.Int) && !Given.count(S.P.To) &&
            !isOriginal(S.P.To))
          continue;
      }
      if (Own) {
        Pointers There;
        for (auto &Other : Memory)
          if (Base && Other.first.isShared())
            for (const StoredPointer &P : Other.second)
              if (!P.Earlier && P.By && isa<StoreInst>(P.By) && !isNull(P.P)) {
                auto Of = baseOf(addressIn(*P.By));
                if (Of.second == Start &&
                    leadsToSame(Base, Of.first, /*Beside*/ true))
                  insert(There, P.P);
              }
        checkShadow(S.P, There);
        continue;
      }
      if (!Integer)
        checkShadow(S.P, {});
    }
  }
  static bool isTape(const RuleMemory &M) { return M.Kind == RuleMemory::Tape; }

  /// Check the pointer \p S that a shadow holds, where the original \p Of holds
  /// \p There, \p By further on. It has to lead to memory of the call's own. As
  /// in a call for one shadow, it can be the same as in the original, which
  /// says that what it points to is constant. \p Alone tells whether the
  /// shadow can have no other memory there, and \p Behind where the original
  /// has \p S if that is further on in the memory of the program.
  void checkShadow(const HeldPointer &S, Pointers There,
                   const RuleMemory &InOriginal = {RuleMemory::Number},
                   ByteOffset Further = any(), bool Alone = true,
                   const Trail *Behind = nullptr) {
    switch (S.To.Kind) {
    case RuleMemory::Number:
    case RuleMemory::Constant:
    case RuleMemory::Shadow:
      return;
    case RuleMemory::Original:
      addConflict(BatchedRule::Conflict::OriginalInShadow, S.To);
      return;
    case RuleMemory::Tape:
    case RuleMemory::Local: {
      if (Given.count(S.To) || isOriginal(S.To)) {
        addConflict(BatchedRule::Conflict::OriginalInShadow,
                    {RuleMemory::Original});
        return;
      }
      RuleMemory Of = {RuleMemory::Number};
      ByteOffset By;
      auto distanceTo = [&](const RuleMemory &M) {
        // It can also be the end of an empty vector.
        bool Known = false;
        ByteOffset Distance = any();
        for (const HeldPointer &P : There) {
          if (!(P.To == M))
            continue;
          ByteOffset Next = minus(P.Offset, S.Offset);
          if (There.size() > 1 && !isExact(Next))
            continue;
          Distance = Known && !(Distance == Next) ? any() : Next;
          Known = true;
        }
        return Distance;
      };
      if (!There.empty() && all_of(There, [&](const HeldPointer &P) {
            return P.To == There[0].To;
          })) {
        Of = There[0].To;
        By = distanceTo(Of);
      }
      std::optional<Trail> Here;
      if (Followed.size() >= 256) {
        addConflict(BatchedRule::Conflict::Size, {RuleMemory::Number});
        return;
      }
      if (isExact(S.Offset)) {
        if (Behind)
          Here = *Behind;
        else if (There.size() == 1 && There[0].To.Kind == RuleMemory::Loaded &&
                 isExact(There[0].To.From) && isExact(There[0].Offset))
          Here = Trail{There[0], {}};
      }
      // Memory of the shadow alone can have any integers.
      if (!There.empty()) {
        auto Originals = originalsOf(S.To, There, distanceTo);
        std::vector<std::pair<RuleMemory, int64_t>> Key;
        for (const auto &[In, Distance] : Originals)
          Key.push_back({In.In, Distance});
        // The end of a vector says no more than its begin does.
        bool Known =
            Key.empty() && any_of(CheckedIntegers, [&](const auto &C) {
              return std::get<0>(C) == S.To && std::get<1>(C) == Alone &&
                     all_of(There, [&](const HeldPointer &P) {
                       return any_of(std::get<2>(C), [&](const auto &O) {
                         return O.first == P.To;
                       });
                     });
            });
        // It can be behind several.
        if (Key.empty() && Here && !Here->Steps.empty()) {
          if (CheckedBehind.insert({S.To, *Here, S.Offset.Start}).second)
            checkIntegers(S.To, Originals, Alone, &*Here, S.Offset.Start);
        } else if (!Known &&
                   CheckedIntegers.insert({S.To, Alone, Key}).second) {
          checkIntegers(S.To, Originals, Alone);
        }
      }
      const bool Again =
          !CheckedShadows.insert({S.To, Of, By.Start, By.Step, Alone}).second;
      if (Here ? !Followed.insert({S.To, *Here, S.Offset.Start}).second : Again)
        return;
      if (!Here && !isExact(By) &&
          any_of(CheckedShadows, [&](const auto &Checked) {
            return std::get<0>(Checked) == S.To && std::get<1>(Checked) == Of &&
                   std::get<3>(Checked) == 0 && std::get<4>(Checked) == Alone;
          }))
        return;
      bool Compare =
          Of.Kind == RuleMemory::Local || Of.Kind == RuleMemory::Argument;
      Pointers Held = leftIn(S.To);
      std::stable_partition(
          Held.begin(), Held.end(),
          [](const HeldPointer &Next) { return isExact(Next.Offset); });
      for (const HeldPointer &Next : Held) {
        if (!There.empty() && Next.To.isShared() && isInteger(Next, S.To))
          continue;
        if (Next.To.Kind == RuleMemory::Local && !Given.count(Next.To) &&
            !isOriginal(Next.To) &&
            SameNumbers.count({S.To, Next.Int, Next.At.Start}))
          continue;
        Pointers Same;
        if (Compare)
          Same = originalAt(Of, plus(Next.At, By), sizeOf(Next));
        else if (!There.empty())
          Same = {anyPointer()};
        std::optional<Trail> Then;
        if (Here && !Compare && isExact(Next.At) && Here->Steps.size() < 3) {
          Then = Here;
          Then->Steps.push_back(Next.At.Start - S.Offset.Start);
        }
        checkShadow(Next, Same, Of, By, Alone && isAlone(Next, Held),
                    Then ? &*Then : nullptr);
        if (isWithinPool(Next, Held))
          checkPool(Next, Same);
      }
      return;
    }
    default:
      break;
    }
    // Whether it is the same as P. With Start, one of the two can be longer.
    auto isSame = [&](const HeldPointer &P, bool Start) {
      // A floating-point number is no address.
      if (P.To.Kind == RuleMemory::Number)
        return S.Guess && (!S.Int || isa<AnyMemTransferInst>(S.Int));
      return ((!isExact(P.At) || P.At.Start == 0) && isSamePointer(S, P)) ||
             isSameInteger(S, P, Further, Start);
    };
    if (isFromOriginal(S, InOriginal, Further))
      return;
    // One element of a vector is often copied by itself.
    if (none_of(There,
                [&](const HeldPointer &P) { return isSame(P, false); }) ||
        !all_of(There, [&](const HeldPointer &P) {
          return isSame(P, true) || isSame(P, false);
        }))
      addConflict(S.Guess ? BatchedRule::Conflict::Copied
                          : BatchedRule::Conflict::SharedShadow,
                  S.To);
  }
  std::set<std::tuple<RuleMemory, RuleMemory, int64_t, int64_t, bool>>
      CheckedShadows;
  std::set<
      std::tuple<RuleMemory, bool, std::vector<std::pair<RuleMemory, int64_t>>>>
      CheckedIntegers;

  std::set<std::tuple<RuleMemory, Trail, int64_t>> CheckedBehind, Followed;

  /// Whether \p S is the only memory that is in its place in \p Held, and not
  /// one of several objects in it.
  bool isAlone(const HeldPointer &S, const Pointers &Held) const {
    return none_of(Held,
                   [&](const HeldPointer &P) {
                     return !P.Int && !isNull(P) && !(P.To == S.To) &&
                            mayOverlap({P.At, PointerSize},
                                       {S.At, PointerSize});
                   }) &&
           // It can be the end of a vector, but not one of a known number.
           (isExact(S.Offset) || any_of(Held, [&](const HeldPointer &P) {
              auto New = allocationOf(S.To);
              return P.To == S.To && isExact(P.Offset) &&
                     (P.At == S.At || !New || !hasConstantSize(*New));
            }));
  }

  /// The memory that the original can have where a shadow has \p M, if it has
  /// \p There, and how much further on in it that is, which \p DistanceTo
  /// tells. Empty if that is not known.
  template <typename T>
  SmallVector<std::pair<Place, int64_t>, 2>
  originalsOf(const RuleMemory &M, const Pointers &There, T &&DistanceTo) {
    SmallVector<std::pair<Place, int64_t>, 2> Found;
    bool Known = true, Several = any_of(There, [&](const HeldPointer &P) {
                         return !(P.To == There[0].To);
                       });
    for (const HeldPointer &P : There) {
      if (any_of(Found, [&](const auto &O) { return O.first.In == P.To; }))
        continue;
      auto New = allocationOf(M), Other = allocationOf(P.To);
      // No call has both.
      if (Several && New && Other && New->getParent() != Other->getParent() &&
          !isPotentiallyReachable(New, Other, nullptr, &DT, &LI) &&
          !isPotentiallyReachable(Other, New, nullptr, &DT, &LI))
        continue;
      ByteOffset By = DistanceTo(P.To);
      Known &= isExact(By) &&
               (P.To.Kind == RuleMemory::Local ||
                P.To.Kind == RuleMemory::Argument ||
                (P.To.Kind == RuleMemory::Loaded && isExact(P.To.From)));
      Found.push_back({{P.To}, By.Start});
    }
    if (!Known)
      Found.clear();
    return Found;
  }

  /// Check what the rule hands out as a shadow: \p Shadows, next to the
  /// original \p Results, and what it leaves in the memory of the shadows.
  void checkShadows(const Pointers &Results, const Pointers &Shadows) {
    for (const HeldPointer &P : Shadows) {
      checkShadow(P, Results, {RuleMemory::Number}, any(), isAlone(P, Shadows));
      if (isWithinPool(P, Shadows))
        checkPool(P, Results);
    }
    // originalAt adds to Left.
    SmallVector<std::pair<RuleMemory, Pointers>, 2> Stored;
    for (const auto &In : {&Left, &LeftIntegers})
      for (auto &S : *In)
        if (S.first.Kind == RuleMemory::Shadow && S.first.Arg)
          Stored.push_back(S);
    for (auto &[M, Held] : Stored) {
      RuleMemory Of = {RuleMemory::Argument, M.Arg - 1};
      for (const HeldPointer &P : Held)
        if (!P.To.isShared() || !isInteger(P, M)) {
          Pointers There = originalAt(Of, P.At, sizeOf(P));
          checkShadow(P, There, Of, {}, isAlone(P, Held));
          if (isWithinPool(P, Held))
            checkPool(P, There);
        }
      checkIntegers(M, {{{Of}, 0}}, /*Alone*/ true);
    }
    checkFurther();
    // The address can be one of a shadow.
    for (const HeldPointer &P : Pointers(Left[{RuleMemory::Unknown}]))
      if (P.To.isShared() && !P.Guess)
        addConflict(BatchedRule::Conflict::SharedShadow, P.To);
  }

  /// Find in \p Blocks those that run depending on the branch at the end of
  /// \p BB.
  void findControlled(BasicBlock *BB,
                      SmallPtrSetImpl<const BasicBlock *> &Blocks) const {
    // What can follow, and need not or can do so several times.
    SetVector<BasicBlock *> Following;
    Following.insert(succ_begin(BB), succ_end(BB));
    for (size_t i = 0; i < Following.size(); i++) {
      BasicBlock *Next = Following[i];
      Following.insert(succ_begin(Next), succ_end(Next));
      if (Next == BB || canReturn(BB, Next))
        Blocks.insert(Next);
    }
  }

  /// Whether \p V is an address in the memory of an original result.
  bool isOriginalAddress(const Value *V) {
    return any_of(held(V), [&](const HeldPointer &P) {
      return !P.Guess && isOriginal(P.To);
    });
  }

  /// Whether something that \p V points to, directly or further on, is the
  /// memory of an original result when \p I runs.
  bool leadsToOriginal(const Value *V, const Instruction &I) {
    Pointers Todo = held(V);
    std::set<RuleMemory> Seen;
    while (!Todo.empty()) {
      HeldPointer P = Todo.pop_back_val();
      if (!P.Guess && isOriginal(P.To))
        return true;
      if (Seen.insert(P.To).second && !P.To.isShared())
        loadFrom({{}, P.To, any()}, AnySize, /*Pointer*/ true, &I, Todo);
    }
    return false;
  }

  /// Check that the rule does nothing with the memory of an original result
  /// but to free it, at an address that its tape holds. The program has gone on
  /// with that of one call only, so what is there differs, and so does whether
  /// an address of the program is the same.
  void checkOriginals() {
    if (none_of(Augmented->Given, [](bool Given) { return Given; }))
      return;
    bool Used = false;
    for (BasicBlock *BB : Returning)
      for (Instruction &I : *BB)
        Used |= usesOriginal(I);
    for (auto &Stored : Left)
      if (Stored.first.isShared())
        Used |= any_of(Stored.second,
                       [&](const HeldPointer &P) { return isOriginal(P.To); });
    if (Used)
      addConflict(BatchedRule::Conflict::OriginalInReverse,
                  {RuleMemory::Original});
  }

  /// Whether \p I is an integer that can be an address in the original result
  /// or a number, which can come from another such address that the program has
  /// kept.
  bool joinsNumber(const Instruction &I) {
    if (!I.getType()->isIntOrIntVectorTy() || !isOriginalAddress(&I))
      return false;
    if (isa<LoadInst>(I) || isa<ExtractValueInst>(I)) {
      Pointers Found;
      findValue(I, Found);
      return any_of(Found, [](const HeldPointer &P) {
        return P.To.Kind == RuleMemory::Number;
      });
    }
    if (!isa<PHINode>(I) && !isa<SelectInst>(I) && !isa<InsertElementInst>(I) &&
        !isa<ShuffleVectorInst>(I))
      return false;
    return any_of(I.operands(), [&](const Use &U) {
      return !isa<Constant>(U) && held(U).empty() &&
             !(isa<SelectInst>(I) && U.getOperandNo() == 0);
    });
  }

  bool usesOriginal(const Instruction &I) {
    // What is not followed can be there as well.
    auto mayRead = [&](const Value *Ptr) {
      return any_of(held(Ptr), [&](const HeldPointer &P) {
        return isOriginal(P.To) || P.To.Kind == RuleMemory::Unknown;
      });
    };
    if (joinsNumber(I))
      return true;
    if (auto Load = dyn_cast<LoadInst>(&I))
      return mayRead(Load->getPointerOperand()) && !readsOwnValue(*Load);
    if (auto Store = dyn_cast<StoreInst>(&I))
      return isOriginalAddress(Store->getPointerOperand());
    if (auto Copy = dyn_cast<AnyMemTransferInst>(&I))
      return isOriginalAddress(Copy->getDest()) ||
             (mayRead(Copy->getSource()) &&
              !isAlreadyWritten(I, Copy->getSource(), 0, sizeOf(*Copy)));
    if (auto CB = dyn_cast<CallBase>(&I))
      return !isMarker(*CB) && !isDeallocationCall(CB, TLI) &&
             any_of(CB->args(),
                    [&](const Use &U) { return leadsToOriginal(U, I); });
    if (none_of(I.operands(),
                [&](const Use &U) { return isOriginalAddress(U); }))
      return false;
    // Where in the same memory an address is, and what a constant makes of it,
    // is known from the call itself. Anything else can come from the program.
    if (isa<ICmpInst>(I) || isa<BinaryOperator>(I)) {
      std::set<RuleMemory> Of;
      for (const Use &U : I.operands()) {
        if (isa<Constant>(U))
          continue;
        bool Followed = false;
        for (const HeldPointer &P : held(U)) {
          // A pointer can be loaded from memory that has numbers as well.
          if (P.To.Kind == RuleMemory::Number)
            continue;
          Followed = true;
          if (!isNull(P))
            Of.insert(anyFrom(P.To));
        }
        if (!Followed)
          return true;
      }
      return Of.size() > 1;
    }
    if (auto GEP = dyn_cast<GetElementPtrInst>(&I))
      return !GEP->hasAllConstantIndices();
    // These are followed.
    return !(isa<PHINode>(I) || isa<SelectInst>(I) || isa<FreezeInst>(I) ||
             isa<PtrToIntInst>(I) || isa<IntToPtrInst>(I) ||
             isa<BitCastInst>(I) || isa<TruncInst>(I) || isa<ZExtInst>(I) ||
             isa<SExtInst>(I) || isa<AddrSpaceCastInst>(I) ||
             isa<ExtractValueInst>(I) || isa<InsertValueInst>(I) ||
             isa<ExtractElementInst>(I) || isa<InsertElementInst>(I) ||
             isa<ShuffleVectorInst>(I));
  }

  /// Whether the call prints. That it changes the file is not considered.
  static bool isPrint(const CallBase &CB) {
    StringRef Name = getFuncNameFromCall(&CB);
    return isCertainPrint(Name) || StringSwitch<bool>(Name)
                                       .Case("fwrite", true)
                                       .Case("fputs", true)
                                       .Case("fputc", true)
                                       .Case("putc", true)
                                       .Case("putchar", true)
                                       .Case("puts", true)
                                       .Case("fflush", true)
                                       .Default(false);
  }

  /// Whether a call of printf or a function like it can write through one of
  /// its arguments, or the format is not constant.
  static bool mayStoreCount(const CallBase &CB) {
    unsigned Idx = StringSwitch<unsigned>(getFuncNameFromCall(&CB))
                       .Case("printf", 0)
                       .Case("vprintf", 0)
                       .Case("fprintf", 1)
                       .Case("vfprintf", 1)
                       .Case("sprintf", 1)
                       .Case("dprintf", 1)
                       .Case("snprintf", 2)
                       .Default(~0u);
    if (Idx == ~0u)
      return false;
    StringRef Format;
    if (Idx >= CB.arg_size() ||
        !getConstantStringInfo(CB.getArgOperand(Idx), Format))
      return true;
    for (size_t At = Format.find('%'); At < Format.size();
         At = Format.find('%', At + 1)) {
      At = Format.find_first_not_of("0123456789$-+ #'*.hlLqjzt", At + 1);
      if (At < Format.size() && Format[At] == 'n')
        return true;
    }
    return false;
  }

  static bool isMath(StringRef Name) {
    return isMemFreeLibMFunction(Name) || StringSwitch<bool>(Name)
                                              .Case("sincos", true)
                                              .Case("sincosf", true)
                                              .Case("sincosl", true)
                                              .Case("lgamma_r", true)
                                              .Case("lgammaf_r", true)
                                              .Case("lgammal_r", true)
                                              .Case("frexp", true)
                                              .Case("frexpf", true)
                                              .Case("frexpl", true)
                                              .Case("modf", true)
                                              .Case("modff", true)
                                              .Case("modfl", true)
                                              .Default(false);
  }

  /// Whether the call is of a function that accesses only what its arguments
  /// point to and keeps no pointer: an allocation, a deallocation, a math
  /// function, a print or another function of the C library.
  bool isHarmless(const CallBase &CB) const {
    StringRef Name = getFuncNameFromCall(&CB);
    return isAllocationCall(&CB, TLI) || isDeallocationCall(&CB, TLI) ||
           isReallocation(CB) || isMath(Name) || isPrint(CB) ||
           StringSwitch<bool>(Name)
               .Case("posix_memalign", true)
               .Case("snprintf", true)
               .Case("strlen", true)
               .Case("strcmp", true)
               .Case("strncmp", true)
               .Case("memcmp", true)
               .Case("bcmp", true)
               .Default(false);
  }

  /// Whether what the call does is known. No other function is looked at, and
  /// it can do anything. What its attributes say is used only if it gets and
  /// returns numbers: that it only reads what it finds, for example, does not
  /// tell what it reads.
  bool isKnown(const CallBase &CB) const {
    if (isDebugFunction(CB.getCalledFunction()))
      return true;
    if (isa<IntrinsicInst>(CB))
      return isMarker(CB) || isa<AnyMemIntrinsic>(CB) ||
             CB.doesNotAccessMemory() || CB.onlyAccessesInaccessibleMemory();
    auto isAddress = [](Type *T) {
      return !T->isIntOrIntVectorTy() && mayHoldPointer(T);
    };
    bool GetsAddress = any_of(
        CB.args(), [&](const Use &U) { return isAddress(U->getType()); });
    // Enzyme can have declared that a math function writes no memory. One that
    // gets an address does.
    StringRef Name = getFuncNameFromCall(&CB);
    if (GetsAddress && CB.onlyReadsMemory() && isMath(Name))
      return false;
    // This also sets a global variable.
    if (Name == "lgamma" || Name == "lgammaf" || Name == "lgammal")
      if (F.getParent()->getNamedValue("signgam") ||
          F.getParent()->getNamedValue("__signgam"))
        return false;
    if (mayStoreCount(CB))
      return false;
    return isHarmless(CB) || extractBLAS(Name) ||
           (CB.doesNotAccessMemory() && !isAddress(CB.getType()) &&
            !GetsAddress);
  }

  static void access(SmallVectorImpl<Access> &Accesses, const RuleMemory &M,
                     ByteRange Range) {
    // Where in it can be compared only for what is one piece of memory.
    if (M.Kind != RuleMemory::Argument && M.Kind != RuleMemory::Global)
      Range = {any(), AnySize};
    unsigned Count = 0;
    for (const Access &Known : Accesses)
      if (Known.first == M) {
        if (Known.second.From == Range.From && Known.second.Size >= Range.Size)
          return;
        Count++;
      }
    if (Count >= 32)
      Range = {any(), AnySize};
    if (Count <= 32)
      Accesses.push_back({M, Range});
  }
  /// \p Size is the number of bytes from \p Ptr, or -1 if some can be before.
  void read(const Value *Ptr, int64_t Size) {
    for (const HeldPointer &P : held(Ptr))
      if (P.To.isShared())
        access(Reads, anyFrom(P.To),
               Size < 0 ? ByteRange{any(), AnySize}
                        : ByteRange{P.Offset, Size});
  }
  void write(const Value *Ptr, int64_t Size) {
    for (const HeldPointer &P : held(Ptr)) {
      if (P.To.isShared())
        access(Writes, anyFrom(P.To),
               Size < 0 ? ByteRange{any(), AnySize}
                        : ByteRange{P.Offset, Size});
    }
  }

  /// Whether \p Load reads only what this same call of the rule has written:
  /// a store to the same address, or a memset or memcpy of all it can read,
  /// comes before it on every path.
  bool readsOwnValue(const LoadInst &Load) {
    const Value *Ptr = Load.getPointerOperand();
    // Null, where the program does not come, has no list of its users.
    if (isa<ConstantData>(Ptr))
      return false;
    for (const User *U : Ptr->users()) {
      auto Store = dyn_cast<StoreInst>(U);
      if (Store && Store->getPointerOperand() == Ptr &&
          DL.getTypeStoreSize(Store->getValueOperand()->getType()) ==
              DL.getTypeStoreSize(Load.getType()) &&
          Store->getFunction() == &F && DT.dominates(Store, &Load))
        return true;
    }
    return isAlreadyWritten(
               Load, Ptr, 0,
               DL.getTypeStoreSize(Load.getType()).getKnownMinValue()) ||
           any_of(Fills, [&](const AnyMemIntrinsic *Fill) {
             return DT.dominates(Fill, &Load) && isWithin(Load, *Fill);
           });
  }
  /// Whether one instruction has always written the \p Size bytes from
  /// \p Start of \p Ptr when \p Before runs.
  bool isAlreadyWritten(const Instruction &Before, const Value *Ptr,
                        int64_t Start, int64_t Size) const {
    auto Base = baseOf(Ptr);
    auto Found = CertainWrites.find(Base.first);
    Start += Base.second;
    return Size != AnySize && Found != CertainWrites.end() &&
           any_of(Found->second, [&](const Write &W) {
             return W.I != &Before && W.Start <= Start &&
                    Start + Size <= W.Start + W.Size &&
                    DT.dominates(W.I, &Before);
           });
  }

  /// Whether \p Load reads only bytes that \p Fill writes.
  bool isWithin(const LoadInst &Load, const AnyMemIntrinsic &Fill) {
    const SCEV *Offset = SE.getMinusSCEV(
        SE.getSCEV(const_cast<Value *>(Load.getPointerOperand())),
        SE.getSCEV(Fill.getRawDest()));
    TypeSize Size = DL.getTypeStoreSize(Load.getType());
    if (isa<SCEVCouldNotCompute>(Offset) || Size.isScalable())
      return false;
    // The first and the last byte offset over all iterations.
    const SCEV *First = Offset, *Last = Offset;
    for (const Loop *L = LI.getLoopFor(Load.getParent()); L;
         L = L->getParentLoop()) {
      if (SE.isLoopInvariant(First, L) && SE.isLoopInvariant(Last, L))
        continue;
      auto FirstRec = dyn_cast<SCEVAddRecExpr>(First);
      auto LastRec = dyn_cast<SCEVAddRecExpr>(Last);
      const SCEV *Count = SE.getBackedgeTakenCount(L);
      if (!FirstRec || FirstRec->getLoop() != L || !FirstRec->isAffine() ||
          !LastRec || LastRec->getLoop() != L || !LastRec->isAffine() ||
          isa<SCEVCouldNotCompute>(Count) ||
          SE.getTypeSizeInBits(Count->getType()) >
              SE.getTypeSizeInBits(Offset->getType()) ||
          !SE.isKnownNonNegative(FirstRec->getStepRecurrence(SE)) ||
          !SE.isKnownNonNegative(LastRec->getStepRecurrence(SE)))
        return false;
      First = FirstRec->getStart();
      Last = LastRec->evaluateAtIteration(
          SE.getNoopOrZeroExtend(Count, Offset->getType()), SE);
    }
    const SCEV *Length = SE.getSCEV(const_cast<Value *>(Fill.getLength()));
    if (Length->getType() != Offset->getType())
      return false;
    const SCEV *Rest = SE.getMinusSCEV(
        Length, SE.getAddExpr(Last, SE.getConstant(Offset->getType(),
                                                   Size.getFixedValue())));
    return SE.isKnownNonNegative(First) && SE.isKnownNonNegative(Rest);
  }

  void findAccesses(Instruction &I) {
    if (!I.mayReadOrWriteMemory() || isa<FenceInst>(I))
      return;
    auto sizeOfType = [&](Type *T) -> int64_t {
      TypeSize Size = DL.getTypeStoreSize(T);
      return Size.isScalable() ? AnySize : (int64_t)Size.getFixedValue();
    };
    if (auto Load = dyn_cast<LoadInst>(&I)) {
      if (!readsOwnValue(*Load))
        read(Load->getPointerOperand(), sizeOfType(I.getType()));
      return;
    }
    if (auto Store = dyn_cast<StoreInst>(&I)) {
      write(Store->getPointerOperand(),
            sizeOfType(Store->getValueOperand()->getType()));
      return;
    }
    if (isa<AtomicRMWInst>(&I) || isa<AtomicCmpXchgInst>(&I)) {
      read(I.getOperand(0), sizeOfType(I.getOperand(1)->getType()));
      write(I.getOperand(0), sizeOfType(I.getOperand(1)->getType()));
      return;
    }
    if (auto Mem = dyn_cast<AnyMemIntrinsic>(&I)) {
      write(Mem->getDest(), sizeOf(*Mem));
      if (auto Copy = dyn_cast<AnyMemTransferInst>(Mem))
        if (!isAlreadyWritten(I, Copy->getSource(), 0, sizeOf(*Mem)))
          read(Copy->getSource(), sizeOf(*Mem));
      return;
    }
    auto CB = dyn_cast<CallBase>(&I);
    if (!CB) {
      access(Reads, {RuleMemory::Unknown}, {});
      access(Writes, {RuleMemory::Unknown}, {});
      return;
    }
    if (isMarker(*CB) || isDebugFunction(CB->getCalledFunction()))
      return;
    // A second deallocation of the same memory finds the first, so freeing it
    // counts as reading and writing it. So does reallocating it.
    for (unsigned i = 0; i < CB->arg_size(); i++) {
      const Value *Arg = CB->getArgOperand(i);
      if (!Arg->getType()->isPtrOrPtrVectorTy() || isReadNone(CB, i))
        continue;
      if (!isWriteOnly(CB, i))
        read(Arg, -1);
      if (!isPrint(*CB) && !isReadOnly(CB, i)) {
        write(Arg, -1);
        if (!isDeallocationCall(CB, TLI) && !isReallocation(*CB) &&
            !comparesBytes(*CB))
          for (const HeldPointer &P : held(Arg))
            FilledByCalls.insert(anyFrom(P.To));
      }
    }
  }

  /// Whether \p V was computed from what a shadow holds.
  bool dependsOnShadow(const Value *V) const {
    if (auto Arg = dyn_cast<llvm::Argument>(V)) {
      if (Parameters[Arg->getArgNo()] >= 0 || Arg->getType()->isPointerTy())
        return false;
      bool IsTape = TakesTape && Arg->getArgNo() + 1 == F.arg_size();
      return !IsTape || !Augmented || Augmented->ReturnsVarying;
    }
    return VaryingValues.count(V);
  }
  /// Whether \p V differs between the shadows: it depends on what one holds or
  /// on its address.
  bool varies(const Value *V) {
    return dependsOnShadow(V) || any_of(held(V), [&](const HeldPointer &P) {
             return !P.Guess && isShadow(P.To);
           });
  }
  /// Whether the \p Size bytes that \p P points to may hold something that
  /// depends on the shadow. When a pass begins, shared memory does not, which
  /// is checked.
  bool holdsVarying(const HeldPointer &P, int64_t Size) {
    RuleMemory M = anyFrom(P.To);
    if (isShadow(M) || M.Kind == RuleMemory::Unknown)
      return true;
    if (M.isShared())
      return any_of(VaryingMemory, [&](const auto &Varying) {
        if (!Varying.first.isShared() || !mayBeSame(Varying.first, M))
          return false;
        // Where in it can be compared only for what is one piece of memory.
        return Varying.first == M && M.Kind != RuleMemory::Loaded
                   ? mayOverlap(Varying.second, {P.Offset, Size})
                   : !Varying.second.empty();
      });
    if (M.Kind != RuleMemory::Tape && M.Kind != RuleMemory::Local)
      return false;
    if (M.Kind == RuleMemory::Tape &&
        mayOverlap(Augmented->Varying[M.Arg], {P.Offset, Size}))
      return true;
    return mayOverlap(VaryingMemory[M], {P.Offset, Size}) ||
           !VaryingMemory[{RuleMemory::Unknown}].empty();
  }
  bool pointsToVarying(const Value *Ptr, int64_t Size) {
    return dependsOnShadow(Ptr) || any_of(held(Ptr), [&](const HeldPointer &P) {
             return holdsVarying(P, Size);
           });
  }
  /// Whether the call \p I that gets \p V can find something there that depends
  /// on the shadow.
  bool leadsToVarying(const Value *V, const Instruction &I) {
    if (varies(V))
      return true;
    if (!V->getType()->isPtrOrPtrVectorTy())
      return false;
    Pointers Todo = held(V);
    std::set<RuleMemory> Seen;
    while (!Todo.empty()) {
      RuleMemory To = Todo.pop_back_val().To;
      if (holdsVarying({{}, To, any()}, AnySize))
        return true;
      if (Seen.insert(To).second && !To.isShared())
        loadFrom({{}, To, any()}, AnySize, /*Pointer*/ true, &I, Todo);
    }
    return false;
  }

  /// Whether the rule can return from \p From without running \p Without.
  bool canReturn(BasicBlock *From, const BasicBlock *Without) const {
    SmallVector<BasicBlock *, 8> Todo = {From};
    SmallPtrSet<BasicBlock *, 8> Seen;
    while (!Todo.empty()) {
      BasicBlock *BB = Todo.pop_back_val();
      if (isa<ReturnInst>(BB->getTerminator()))
        return true;
      for (BasicBlock *Next : successors(BB))
        if (Next != Without && Seen.insert(Next).second)
          Todo.push_back(Next);
    }
    return false;
  }

  /// Find what depends on the shadow, and check that the rule leaves none of it
  /// in memory that all calls share.
  void findVarying() {
    do {
      Changed = false;
      for (BasicBlock *BB : Returning) {
        for (Instruction &I : *BB) {
          if (computesVarying(I))
            Changed |= VaryingValues.insert(&I).second;
          findStoredVarying(I);
        }
        Instruction *End = BB->getTerminator();
        if (End->getNumSuccessors() > 1 &&
            any_of(End->operands(),
                   [&](const Use &U) {
                     return !isa<BasicBlock>(U) && varies(U);
                   }) &&
            VaryingBranches.insert(BB).second) {
          findControlled(BB, VaryingBlocks);
          Changed = true;
        }
      }
    } while (Changed);
  }

  /// Whether which value \p PN takes depends on what a shadow holds.
  bool choosesVarying(const PHINode &PN) const {
    return any_of(PN.blocks(), [&](const BasicBlock *From) {
      return VaryingBranches.count(From) || VaryingBlocks.count(From);
    });
  }

  /// Whether element \p Lane of the vector \p V differs between the shadows.
  /// LLVM can compute a value and its derivative as one vector.
  bool laneVaries(const Value *V, int Lane,
                  std::set<std::pair<const Value *, int>> &Seen) {
    if (Lane < 0 || !varies(V))
      return false;
    auto I = dyn_cast<Instruction>(V);
    if (!I || VaryingBlocks.count(I->getParent()))
      return true;
    // What else a loop makes of it tells.
    if (!Seen.insert({V, Lane}).second)
      return false;
    if (auto Insert = dyn_cast<InsertElementInst>(I)) {
      auto At = dyn_cast<ConstantInt>(Insert->getOperand(2));
      if (!At)
        return true;
      return At->getValue() == (uint64_t)Lane
                 ? varies(Insert->getOperand(1))
                 : laneVaries(Insert->getOperand(0), Lane, Seen);
    }
    auto countOf = [](const Value *In) {
      auto VT = dyn_cast<FixedVectorType>(In->getType());
      return VT ? (int)VT->getNumElements() : 0;
    };
    if (auto Shuffle = dyn_cast<ShuffleVectorInst>(I)) {
      int From = Shuffle->getMaskValue(Lane), Size = countOf(I->getOperand(0));
      return Size == 0 || laneVaries(I->getOperand(From >= Size),
                                     From >= Size ? From - Size : From, Seen);
    }
    if (auto PN = dyn_cast<PHINode>(I))
      return choosesVarying(*PN) ||
             any_of(PN->incoming_values(),
                    [&](const Use &U) { return laneVaries(U, Lane, Seen); });
    auto Call = dyn_cast<IntrinsicInst>(I);
    if (!isa<BinaryOperator, UnaryOperator, CastInst, CmpInst, SelectInst>(I) &&
        !(Call && isTriviallyVectorizable(Call->getIntrinsicID())))
      return true;
    // Each element is computed from those at the same place.
    return any_of(Call ? Call->args() : I->operands(), [&](const Use &U) {
      if (!U->getType()->isVectorTy())
        return varies(U);
      return countOf(U) != countOf(I) || laneVaries(U, Lane, Seen);
    });
  }

  /// Whether the result of \p I depends on what a shadow holds. That it is an
  /// address in a shadow is known from the pointers it holds.
  bool computesVarying(Instruction &I) {
    auto depends = [&](const Use &U) { return dependsOnShadow(U); };
    auto differs = [&](const Use &U) { return varies(U); };
    if (I.getType()->isVoidTy() || isa<AllocaInst>(I))
      return false;
    // How often it ran last.
    if (VaryingBlocks.count(I.getParent()) &&
        any_of(I.users(), [&](const User *U) {
          return !VaryingBlocks.count(cast<Instruction>(U)->getParent());
        }))
      return true;
    if (auto Phi = dyn_cast<PHINode>(&I))
      return any_of(Phi->operands(), depends) || choosesVarying(*Phi);
    if (auto Load = dyn_cast<LoadInst>(&I))
      return pointsToVarying(
          Load->getPointerOperand(),
          DL.getTypeStoreSize(I.getType()).getKnownMinValue());
    if (auto CB = dyn_cast<CallBase>(&I)) {
      if (isMarker(*CB))
        return any_of(CB->args(), depends);
      if (allocates(*CB))
        return false;
      return any_of(CB->args(),
                    [&](const Use &U) { return leadsToVarying(U, I); });
    }
    if (I.mayReadOrWriteMemory())
      return true;
    if (auto Extract = dyn_cast<ExtractElementInst>(&I))
      if (auto At = dyn_cast<ConstantInt>(Extract->getIndexOperand()))
        if (At->getValue().ult(1024) && !mayHoldPointer(I.getType())) {
          std::set<std::pair<const Value *, int>> Seen;
          return laneVaries(Extract->getVectorOperand(), At->getZExtValue(),
                            Seen);
        }
    // Whether a shadow is the original is the same in all calls, and so is
    // which of two addresses in the same memory comes first.
    if (auto Cmp = dyn_cast<CmpInst>(&I))
      if (Cmp->getOperand(0)->getType()->isPtrOrPtrVectorTy())
        return any_of(I.operands(),
                      Cmp->isEquality() || isDistance(I)
                          ? function_ref<bool(const Use &)>(depends)
                          : function_ref<bool(const Use &)>(differs));
    if (mayHoldPointer(I.getType()))
      return any_of(I.operands(), depends);
    return any_of(I.operands(), differs);
  }

  /// Note that \p I stores something that depends on the shadow in the \p Size
  /// bytes from \p Ptr, or around it if that is -1.
  void storeVarying(const Instruction &I, const Value *Ptr, int64_t Size) {
    for (const HeldPointer &P : held(Ptr)) {
      RuleMemory M = anyFrom(P.To);
      if (M.Kind == RuleMemory::Unknown)
        M = {RuleMemory::Unknown};
      if (M.isShared() || M.Kind == RuleMemory::Local ||
          M.Kind == RuleMemory::Tape)
        Changed |=
            addRange(VaryingMemory[M], Size < 0 ? ByteRange{any(), AnySize}
                                                : ByteRange{P.Offset, Size});
      if (M.isShared() &&
          (Size < 0 || Size == AnySize || !isOverwritten(I, Ptr, 0, Size)))
        addConflict(BatchedRule::Conflict::Leaves, M);
    }
  }

  void findStoredVarying(Instruction &I) {
    if (!I.mayWriteToMemory())
      return;
    bool Controlled = VaryingBlocks.count(I.getParent());
    if (auto Store = dyn_cast<StoreInst>(&I)) {
      const Value *V = Store->getValueOperand();
      const Value *Ptr = Store->getPointerOperand();
      if (Controlled || dependsOnShadow(V) || dependsOnShadow(Ptr))
        storeVarying(I, Ptr,
                     DL.getTypeStoreSize(V->getType()).getKnownMinValue());
    } else if (auto Mem = dyn_cast<AnyMemIntrinsic>(&I)) {
      auto Copy = dyn_cast<AnyMemTransferInst>(Mem);
      auto Set = dyn_cast<AnyMemSetInst>(Mem);
      if (Controlled || varies(Mem->getLength()) ||
          dependsOnShadow(Mem->getDest()) || (Set && varies(Set->getValue())) ||
          (Copy && pointsToVarying(Copy->getSource(), sizeOf(*Mem))))
        storeVarying(I, Mem->getDest(), sizeOf(*Mem));
    } else if (auto CB = dyn_cast<CallBase>(&I)) {
      if (isMarker(*CB) || isPrint(*CB) || isAllocationCall(CB, TLI) ||
          isDeallocationCall(CB, TLI))
        return;
      if (Controlled || any_of(CB->args(), [&](const Use &U) {
            return leadsToVarying(U, I);
          })) {
        for (unsigned i = 0; i < CB->arg_size(); i++)
          if (CB->getArgOperand(i)->getType()->isPtrOrPtrVectorTy() &&
              !isReadOnly(CB, i))
            storeVarying(I, CB->getArgOperand(i), -1);
        // What it moves to new memory.
        if (isReallocation(*CB))
          storeVarying(I, CB, -1);
      }
    } else {
      // An atomic operation, or one that is not known.
      for (const Use &U : I.operands())
        if (U->getType()->isPtrOrPtrVectorTy())
          storeVarying(I, U, -1);
    }
  }
};
} // namespace

BatchedRule analyzeBatchedRule(EnzymeLogic &Logic, Function &F, Function &Rule,
                               ArrayRef<int> Parameters, bool TakesTape,
                               int TapeIndex, int ResultIndex, int ShadowIndex,
                               const BatchedRule *Augmented, StringRef Pass) {
  auto &FAM = Logic.PPC.FAM;
  BatchedRule Result;
  // Those of the arguments, then those of their shadows.
  SmallVector<bool, 8> Restrict(2 * F.arg_size(), false);
  Result.Escapes.assign(F.arg_size(), Rule.isDeclaration());
  for (unsigned i = 0; i < Parameters.size(); i++)
    if (Parameters[i] >= 0)
      Restrict[Parameters[i]] =
          isRestrict(&F, Parameters[i]) || isRestrict(&Rule, i);
    else if (int Of = shadowedArgument(Rule, Parameters, i); Of >= 0)
      Restrict[F.arg_size() + Of] = isRestrict(&Rule, i);

  SmallVector<RuleAccesses::Access, 4> Reads, Writes;
  SmallVector<BatchedRule::Conflict, 1> Others;
  if (Rule.isDeclaration()) {
    // Compiled elsewhere: only its attributes are known.
    RuleMemory Other = {RuleMemory::Unknown, 0, &Rule};
    if (!Rule.doesNotAccessMemory() || mayHoldPointer(Rule.getReturnType()) ||
        any_of(Rule.args(), [](const Argument &Arg) {
          return mayHoldPointer(Arg.getType());
        })) {
      Reads.push_back({Other, {}});
      Writes.push_back({Other, {}});
    }
  } else {
    Function *Flat = flattenRule(Rule, FAM);
    {
      RuleAccesses Accesses(*Flat, Parameters, Restrict, TakesTape, TapeIndex,
                            ResultIndex, ShadowIndex, Augmented, FAM);
      Reads = Accesses.Reads;
      Writes = Accesses.Writes;
      Others = Accesses.Conflicts;
      // Nothing follows a pass that comes after an augmented one.
      if (!Augmented)
        Accesses.describe(TapeIndex, Result);
    }
    for (unsigned i = 0; i < Parameters.size(); i++)
      if (Parameters[i] >= 0 && Flat->getArg(i)->getType()->isPointerTy() &&
          PointerMayBeCaptured(Flat->getArg(i), /*ReturnCaptures*/ true,
                               /*StoreCaptures*/ true))
        Result.Escapes[Parameters[i]] = true;
    FAM.clear(*Flat, Flat->getName());
    Flat->eraseFromParent();
  }

  auto overlap = [&](const RuleMemory &A, const RuleMemory &B) {
    if (A.Kind == RuleMemory::Global && B.Kind == RuleMemory::Global)
      return false;
    // The program can have put the memory of an original result into its own.
    if (A.Kind == RuleMemory::Original)
      return B.Kind == RuleMemory::Loaded || B.Kind == RuleMemory::Unknown;
    // Memory accessed through a __restrict pointer and written is not accessed
    // through any other. All calls get the same arguments, so this holds
    // between them as it does within one. An address that is not followed can
    // still come from the pointer, unless the rule only accesses memory with
    // it.
    for (auto [Own, Other] : {std::make_pair(&A, &B), std::make_pair(&B, &A)})
      if (Own->Kind == RuleMemory::Argument && Restrict[Own->Arg] &&
          (Other->Kind != RuleMemory::Unknown ||
           !(Result.Escapes[Own->Arg] ||
             (Augmented && Augmented->Escapes[Own->Arg]))))
        return false;
    return true;
  };
  std::string Name = (Pass + " " + ruleName(Rule)).str();
  auto add = [&](BatchedRule::Conflict::KindTy Kind, const RuleMemory &Written,
                 const RuleMemory &Read) {
    for (auto &C : Result.Conflicts)
      if (C.Kind == Kind && C.Written == Written && C.Read == Read)
        return;
    Result.Conflicts.push_back({Kind, Name, Written, Read});
  };
  // That some memory certainly conflicts says enough of it.
  SmallVector<RuleMemory, 2> Certain;
  for (auto &W : Writes)
    for (auto &R : Reads)
      if (W.first == R.first && mayOverlap(W.second, R.second)) {
        Certain.push_back(W.first);
        add(BatchedRule::Conflict::Calls, W.first, W.first);
      }
  for (auto &W : Writes)
    for (auto &R : Reads)
      if (!(W.first == R.first) && !is_contained(Certain, W.first) &&
          !is_contained(Certain, R.first) && overlap(W.first, R.first))
        add(BatchedRule::Conflict::Calls, W.first, R.first);
  bool WritesUnknown = any_of(Result.Conflicts, [](auto &C) {
    return C.Written.Kind == RuleMemory::Unknown;
  });
  for (auto &C : Others)
    if (C.Kind != BatchedRule::Conflict::Leaves ||
        !(is_contained(Certain, C.Written) ||
          (WritesUnknown && C.Written.Kind == RuleMemory::Unknown)))
      add(C.Kind, C.Written, C.Read);
  return Result;
}

std::string declaredName(const Function &F, unsigned Idx) {
  std::string Name = F.getArg(Idx)->getName().str();
  // Release builds of clang drop the names. Take them from the debug info,
  // whose numbers match unless the ABI split or added a parameter.
  if (Name.empty())
    if (auto SP = F.getSubprogram())
      if (auto Ty = SP->getType())
        if (Ty->getTypeArray().size() == F.arg_size() + 1)
          for (auto Node : SP->getRetainedNodes())
            if (auto Var = dyn_cast<DILocalVariable>(Node))
              if (Var->getArg() == Idx + 1)
                Name = Var->getName().str();
  return Name;
}

std::string parameterName(const Function &F, unsigned Idx) {
  std::string Name = declaredName(F, Idx);
  std::string Res = "parameter " + std::to_string(Idx + 1);
  if (!Name.empty())
    Res += " (" + Name + ")";
  return Res;
}

static std::string describe(const Function &F, const RuleMemory &M) {
  switch (M.Kind) {
  case RuleMemory::Argument:
    return "the memory of " + parameterName(F, M.Arg);
  case RuleMemory::Loaded:
    if (M.Object)
      return "memory behind a pointer stored in the global variable " +
             demangle(M.Object->getName().str());
    return "memory behind a pointer stored in " + parameterName(F, M.Arg);
  case RuleMemory::Global:
    return "the global variable " + demangle(M.Object->getName().str());
  case RuleMemory::Original:
    return "the original result";
  default:
    if (auto Callee = cast_or_null<Function>(M.Object))
      return "memory in the function " + ruleName(*Callee) +
             (Callee->isDeclaration()
                  ? ", which Enzyme cannot see into"
                  : ", which calls itself or cannot be inlined");
    if (M.Arg)
      return "memory at an address that the program passes as an integer";
    return "memory through an address that Enzyme cannot trace";
  }
}

void EnzymeLogic::checkBatchedRule(RequestContext context, Function *todiff,
                                   const Function *batched) {
  auto Found = BatchedRules.find(batched);
  if (Found == BatchedRules.end() || Found->second.Conflicts.empty())
    return;

  // Pointers that differ at this call need no declaration. The rule can also
  // be used without a call of the function, for example for its address.
  auto Call = dyn_cast_or_null<CallBase>(context.req);
  if (Call && (getFunctionFromCall(Call) != todiff ||
               Call->arg_size() != todiff->arg_size()))
    Call = nullptr;
  auto addressOf = [&](const RuleMemory &M) -> const Value * {
    if (M.Kind == RuleMemory::Global)
      return M.Object;
    if (M.Kind == RuleMemory::Argument &&
        Call->getArgOperand(M.Arg)->getType()->isPointerTy())
      return Call->getArgOperand(M.Arg);
    return nullptr;
  };

  using Conflict = BatchedRule::Conflict;
  std::string Details;
  raw_string_ostream SS(Details);
  bool Overlap = false, Hidden = false, InPlace = false, Keeps = false,
       Shares = false, Copies = false, Original = false, Works = false,
       Numbers = false;
  for (auto &C : Found->second.Conflicts) {
    if (Call && !(C.Written == C.Read)) {
      const Value *A = addressOf(C.Written), *B = addressOf(C.Read);
      if (A && B &&
          PPC.getAAResultsFromFunction(Call->getFunction())
              .isNoAlias(MemoryLocation::getBeforeOrAfter(A),
                         MemoryLocation::getBeforeOrAfter(B)))
        continue;
    }
    std::string Written = describe(*todiff, C.Written);
    SS << "\n  The " << C.Pass;
    switch (C.Kind) {
    case Conflict::Size:
      SS << " is too large, with all functions that it calls, for Enzyme to "
            "find out which memory it uses.";
      continue;
    case Conflict::Leaves:
      SS << " leaves something in " << Written
         << " that depends on the shadow. All shadows would find that of the "
            "last one there.";
      Keeps = true;
      continue;
    case Conflict::SharedShadow:
      SS << " gives a shadow the address of " << Written
         << ". All shadows would share it.";
      Shares = true;
      continue;
    case Conflict::Copied:
      SS << " copies into a shadow what can be the address of " << Written
         << ", where the original does not hold the same. All shadows would "
            "share it.";
      Shares = Copies = true;
      continue;
    case Conflict::OtherNumber:
      SS << " copies into a shadow a number that the original does not get at "
            "the same place. If it says where the program has memory for the "
            "shadow, all shadows would share that.";
      Numbers = true;
      Shares = true;
      continue;
    case Conflict::OriginalInShadow:
      SS << " gives a shadow the address of memory of the original result. The "
            "program gets the original result of the last call only.";
      continue;
    case Conflict::OriginalInReverse:
      SS << " uses memory of the original result other than to free an address "
            "in the tape. The program gets the original result of the last "
            "call only.";
      Original = true;
      continue;
    case Conflict::Calls:
      break;
    }
    if (C.Written == C.Read) {
      SS << " reads and writes " << Written << ".";
      InPlace |= C.Written.Kind == RuleMemory::Argument;
      Works |= C.Written.Kind == RuleMemory::Global;
      continue;
    }
    SS << " writes " << Written << " and reads " << describe(*todiff, C.Read)
       << ", which may overlap.";
    // Only of a parameter can a program declare that it overlaps no other.
    if (C.Written.Kind > RuleMemory::Global || C.Read.Kind > RuleMemory::Global)
      continue;
    if (C.Written.Kind == RuleMemory::Argument ||
        C.Read.Kind == RuleMemory::Argument)
      Overlap = true;
    else if (C.Written.Kind == RuleMemory::Loaded ||
             C.Read.Kind == RuleMemory::Loaded)
      Hidden = true;
  }
  if (SS.str().empty())
    return;
  if (Hidden)
    SS << "\n  If the memory never overlaps, pass the pointers as parameters "
          "of their own and declare those __restrict.";
  else if (Overlap)
    SS << "\n  If the parameters never overlap, declare them __restrict.";
  if (InPlace)
    SS << "\n  A rule that overwrites its input works for one shadow at a "
          "time only. Register a version that takes all shadows at once with "
          "the text \"width_<n>\" behind its functions. One that reads back "
          "its own result can compute it in a local variable instead.";
  if (Keeps)
    SS << "\n  What a pass keeps for later belongs in the tape or in a shadow, "
          "which each shadow has its own of.";
  if (Keeps || Works)
    SS << "\n  An array that a pass only computes in can be a local one.";
  if (Original)
    SS << "\n  If the reverse pass needs values of the original result, keep a "
          "copy of them in the tape.";
  if (Copies)
    SS << "\n  If these are numbers, copy them to the same place of the "
          "original "
          "and of the shadow from where the program has them, a list with "
          "memcpy. What the program declares as an int is taken for a number "
          "if "
          "the program is optimized, and what a loop copies as floating-point "
          "numbers always is.";
  if (Numbers)
    SS << "\n  If that is no such place, compute it once for both, or copy it "
          "from the original. Any other that the reverse pass needs can be in "
          "the tape.";
  if (Shares)
    SS << "\n  Memory for a shadow can be allocated in the rule or be a part "
          "of the shadow of an argument.";

  std::string Message;
  raw_string_ostream MS(Message);
  MS << "Cannot use the custom rule of " << demangle(todiff->getName().str())
     << " for several shadows at once (enzyme_width). It is written for one "
        "shadow and would be called once for each, which can give a wrong "
        "result here."
     << SS.str();
  if (!EmitNoDerivativeError(MS.str(), todiff, context)) {
    std::string Text = MS.str();
    EmitFailure("NoDerivative", todiff->getSubprogram(), todiff, Text);
  }
}
