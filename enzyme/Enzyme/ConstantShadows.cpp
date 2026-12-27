//===- ConstantShadows.cpp - Custom rules and constant arguments ----------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the analysis that finds what a custom rule for reverse mode
// does with the shadow of a constant argument.
//
//===----------------------------------------------------------------------===//

#include "ConstantShadows.h"

#include "llvm/ADT/SetVector.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/IR/ValueMap.h"
#include "llvm/Transforms/Scalar/EarlyCSE.h"
#include "llvm/Transforms/Scalar/GVN.h"
#include "llvm/Transforms/Scalar/SROA.h"
#include "llvm/Transforms/Scalar/SimplifyCFG.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"

#include "BatchedRules.h"
#include "GradientUtils.h"
#include "LibraryFuncs.h"
#include "Utils.h"

using namespace llvm;
using namespace llvm::PatternMatch;

namespace {
/// A pointer to memory that is constant, and its shadow, which is the same.
struct Pair {
  Value *Shadow, *Primal;
};

/// Whether a value of type \p T is or contains a pointer.
bool hasPointer(Type *T) {
  if (auto ST = dyn_cast<StructType>(T)) {
    for (Type *E : ST->elements())
      if (hasPointer(E))
        return true;
    return false;
  }
  if (auto AT = dyn_cast<ArrayType>(T))
    return hasPointer(AT->getElementType());
  return T->isPtrOrPtrVectorTy();
}

/// Whether a value of type \p T is or contains a floating-point number.
bool hasNumber(Type *T) {
  if (auto ST = dyn_cast<StructType>(T)) {
    for (Type *E : ST->elements())
      if (hasNumber(E))
        return true;
    return false;
  }
  if (auto AT = dyn_cast<ArrayType>(T))
    return hasNumber(AT->getElementType());
  return T->isFPOrFPVectorTy();
}

/// Whether \p I computes an address, or an integer that holds one, from its
/// operand \p U, or loads another address through it.
bool derivesAddress(const Instruction &I, const Use &U) {
  if (isa<GetElementPtrInst, CastInst, PHINode, FreezeInst, BinaryOperator,
          ExtractValueInst, InsertValueInst, ExtractElementInst,
          InsertElementInst, ShuffleVectorInst>(I))
    return true;
  if (isa<SelectInst>(I))
    return U.getOperandNo() != 0;
  // The shadow of a struct holds the shadows of its pointers, here the pointers
  // themselves.
  if (auto Load = dyn_cast<LoadInst>(&I))
    return !Load->isVolatile() && hasPointer(Load->getType());
  return false;
}

/// The values that are computed from \p Roots.
SetVector<Value *> derivedAddresses(ArrayRef<Value *> Roots) {
  SetVector<Value *> Found(Roots.begin(), Roots.end());
  for (size_t i = 0; i < Found.size(); i++)
    for (const Use &U : Found[i]->uses())
      if (auto I = dyn_cast<Instruction>(U.getUser()))
        if (derivesAddress(*I, U))
          Found.insert(I);
  return Found;
}

/// Add to \p Equal the pairs that are equal if \p Cond is \p Is.
void impliedPairs(Value *Cond, bool Is, ArrayRef<Pair> Pairs,
                  SmallVectorImpl<Pair> &Equal, unsigned Depth = 0) {
  if (Depth > 6)
    return;
  Value *A, *B;
  if (match(Cond, m_Not(m_Value(A))))
    return impliedPairs(A, !Is, Pairs, Equal, Depth + 1);
  if (Is ? match(Cond, m_LogicalAnd(m_Value(A), m_Value(B)))
         : match(Cond, m_LogicalOr(m_Value(A), m_Value(B)))) {
    impliedPairs(A, Is, Pairs, Equal, Depth + 1);
    impliedPairs(B, Is, Pairs, Equal, Depth + 1);
    return;
  }
  auto Cmp = dyn_cast<ICmpInst>(Cond);
  if (!Cmp ||
      Cmp->getPredicate() != (Is ? ICmpInst::ICMP_EQ : ICmpInst::ICMP_NE))
    return;
  auto strip = [](Value *V) {
    if (auto Cast = dyn_cast<PtrToIntInst>(V))
      V = Cast->getPointerOperand();
    return V->stripPointerCasts();
  };
  A = strip(Cmp->getOperand(0));
  B = strip(Cmp->getOperand(1));
  for (const Pair &P : Pairs)
    if ((A == P.Shadow && B == P.Primal) || (A == P.Primal && B == P.Shadow))
      Equal.push_back(P);
}

/// The metadata of the stores that markComparedStores finds.
constexpr char ComparedStore[] = "enzyme_compared";

/// Mark the stores through a shadow in \p F whose value depends on whether that
/// is the argument itself. An optimization merges the stores of both cases:
///   if (dx == x) *x = v; else *dx = 0;
void markComparedStores(Function &F, ArrayRef<Pair> Pairs) {
  DominatorTree DT(F);
  for (const Pair &P : Pairs) {
    auto implied = [&](Value *Cond, bool Is) {
      SmallVector<Pair, 2> Equal;
      impliedPairs(Cond, Is, P, Equal);
      return !Equal.empty();
    };
    SmallVector<BasicBlockEdge, 2> Edges;
    for (BasicBlock &BB : F)
      if (auto Br = dyn_cast<BranchInst>(BB.getTerminator()))
        if (Br->isConditional() && Br->getSuccessor(0) != Br->getSuccessor(1))
          for (bool Is : {true, false})
            if (implied(Br->getCondition(), Is))
              Edges.push_back({&BB, Br->getSuccessor(Is ? 0 : 1)});
    auto depends = [&](Value *Stored) {
      SmallVector<Value *, 8> Todo = {Stored};
      SmallPtrSet<Instruction *, 16> Seen;
      while (!Todo.empty() && Seen.size() < 64) {
        auto I = dyn_cast<Instruction>(Todo.pop_back_val());
        if (!I || isa<LoadInst>(I) || !Seen.insert(I).second)
          continue;
        if (auto Sel = dyn_cast<SelectInst>(I))
          if (implied(Sel->getCondition(), true) ||
              implied(Sel->getCondition(), false))
            return true;
        if (auto Phi = dyn_cast<PHINode>(I))
          for (BasicBlock *Pred : Phi->blocks())
            for (const BasicBlockEdge &E : Edges)
              if ((E.getStart() == Pred && E.getEnd() == Phi->getParent()) ||
                  DT.dominates(E, Pred))
                return true;
        Todo.append(I->op_begin(), I->op_end());
      }
      return false;
    };
    for (Value *V : derivedAddresses(P.Shadow))
      for (User *U : V->users())
        if (auto Store = dyn_cast<StoreInst>(U))
          if (Store->getPointerOperand() == V &&
              depends(Store->getValueOperand()))
            Store->setMetadata(ComparedStore, MDNode::get(F.getContext(), {}));
  }
}

/// Where \p F has found that a shadow is the argument itself, use the latter.
/// Which of the two it uses there says nothing: the program can mean the
/// argument, and an earlier optimization can have replaced one by the other.
void usePrimalWhereEqual(Function &F, ArrayRef<Pair> Pairs) {
  DominatorTree DT(F);
  for (BasicBlock &BB : F) {
    auto Br = dyn_cast<BranchInst>(BB.getTerminator());
    if (!Br || !Br->isConditional() ||
        Br->getSuccessor(0) == Br->getSuccessor(1))
      continue;
    for (bool Is : {true, false}) {
      SmallVector<Pair, 2> Equal;
      impliedPairs(Br->getCondition(), Is, Pairs, Equal);
      for (const Pair &P : Equal)
        if (P.Shadow->getType() == P.Primal->getType())
          replaceDominatedUsesWith(
              P.Shadow, P.Primal, DT,
              BasicBlockEdge(&BB, Br->getSuccessor(Is ? 0 : 1)));
    }
  }
}

/// Let the comparisons in \p F see that each of \p Shadows is its value in
/// \p Primals. Everything else keeps using the shadow. Return the comparisons
/// with something else that can tell whether that is so.
SmallVector<WeakTrackingVH, 4> compareAsPrimal(Function &F,
                                               ArrayRef<Value *> Shadows,
                                               ArrayRef<Value *> Primals) {
  ValueToValueMapTy Twins;
  for (unsigned i = 0; i < Shadows.size(); i++)
    Twins[Shadows[i]] = Primals[i];
  auto Derived = derivedAddresses(Shadows);
  SmallVector<Instruction *, 16> Copies;
  for (Value *V : Derived)
    if (auto I = dyn_cast<Instruction>(V)) {
      Instruction *Copy = I->clone();
      Copy->insertBefore(I);
      Twins[I] = Copy;
      Copies.push_back(Copy);
    }
  for (Instruction *Copy : Copies)
    RemapInstruction(Copy, Twins,
                     RF_NoModuleLevelChanges | RF_IgnoreMissingLocals);
  SmallVector<ICmpInst *, 4> Comparisons;
  SmallVector<WeakTrackingVH, 4> Tells;
  for (Instruction &I : instructions(F))
    if (auto Cmp = dyn_cast<ICmpInst>(&I)) {
      bool First = Derived.count(Cmp->getOperand(0)),
           Second = Derived.count(Cmp->getOperand(1));
      if (First || Second)
        Comparisons.push_back(Cmp);
      if (First != Second && !isa<Constant>(Cmp->getOperand(First ? 1 : 0)))
        Tells.push_back(Cmp);
    }
  for (ICmpInst *Cmp : Comparisons)
    for (Use &U : Cmp->operands())
      if (Derived.count(U))
        U.set(Twins[U]);
  return Tells;
}

/// Finds what is done with shadows that are the arguments themselves.
class UseFinder {
  TargetLibraryInfo &TLI;
  RulePass Pass;
  bool ReturnsShadow, Compares;
  ConstantShadowUse Result;

  void add(ConstantShadowUse::KindTy Kind, const Instruction &I,
           std::string Callee = "") {
    if (Kind <= Result.Kind)
      return;
    std::string Where;
    if (const DILocation *Loc = I.getDebugLoc())
      Where = (Loc->getFilename() + ":" + Twine(Loc->getLine())).str();
    Result = {Kind, std::move(Where), std::move(Callee)};
  }

  void visitCall(const CallBase &CB, const Use &U) {
    if (auto II = dyn_cast<IntrinsicInst>(&CB))
      if (II->isAssumeLikeIntrinsic())
        return;
    if (auto MI = dyn_cast<AnyMemIntrinsic>(&CB)) {
      if (auto Len = dyn_cast<ConstantInt>(MI->getLength()))
        if (Len->isZero())
          return;
      if (U.getOperandNo() == 0)
        add(ConstantShadowUse::Writes, CB);
      else if (Pass != RulePass::Augmented)
        add(ConstantShadowUse::Unknown, CB);
      return;
    }
    StringRef Name = getFuncNameFromCall(&CB);
    if (isCertainPrint(Name))
      return;
    if (isDeallocationCall(&CB, TLI))
      return add(ConstantShadowUse::Writes, CB);
    if (CB.isArgOperand(&U)) {
      unsigned Idx = CB.getArgOperandNo(&U);
      if (CB.doesNotAccessMemory(Idx) && isNoCapture(&CB, Idx))
        return;
      if (Pass == RulePass::Augmented && isReadOnly(&CB, Idx) &&
          isNoCapture(&CB, Idx))
        return;
    }
    add(ConstantShadowUse::Unknown, CB, demangle(Name.str()));
  }

public:
  /// \p Compares says whether a comparison is left that could tell that a
  /// shadow is the argument.
  UseFinder(TargetLibraryInfo &TLI, RulePass Pass, bool ReturnsShadow,
            bool Compares)
      : TLI(TLI), Pass(Pass), ReturnsShadow(ReturnsShadow), Compares(Compares) {
  }

  ConstantShadowUse find(Value *Shadow) {
    Result = {};
    for (Value *V : derivedAddresses(Shadow))
      for (const Use &U : V->uses()) {
        auto I = dyn_cast<Instruction>(U.getUser());
        if (!I)
          continue;
        if (auto Load = dyn_cast<LoadInst>(I)) {
          if (Pass != RulePass::Augmented && hasNumber(Load->getType()) &&
              !Load->use_empty())
            add(ConstantShadowUse::Reads, *I);
        } else if (derivesAddress(*I, U)) {
          // Its own uses follow.
        } else if (auto Store = dyn_cast<StoreInst>(I)) {
          if (U.getOperandNo() == Store->getPointerOperandIndex() &&
              Store->getMetadata(ComparedStore))
            continue;
          add(U.getOperandNo() == Store->getPointerOperandIndex()
                  ? ConstantShadowUse::Writes
                  : ConstantShadowUse::Unknown,
              *I);
        } else if (isa<AtomicRMWInst, AtomicCmpXchgInst>(I)) {
          add(ConstantShadowUse::Writes, *I);
        } else if (auto CB = dyn_cast<CallBase>(I)) {
          visitCall(*CB, U);
        } else if (isa<ReturnInst>(I)) {
          // A pointer into constant memory has itself as its shadow, too.
          if (Pass != RulePass::Reverse && !ReturnsShadow)
            add(ConstantShadowUse::Unknown, *I);
        }
      }
    if (Compares && Result.Kind > ConstantShadowUse::Unknown)
      Result.Kind = ConstantShadowUse::Unknown;
    return Result;
  }
};
} // namespace

/// Look at a copy so that the analysis sees through ABI wrappers and the
/// argument spills that clang emits at -O0. Keep the actual rule unchanged.
static Function *flattenRule(Function &Rule, FunctionAnalysisManager &FAM) {
  ValueToValueMapTy VMap;
  Function *Flat = CloneFunction(&Rule, VMap);
  auto &TLI = FAM.getResult<TargetLibraryAnalysis>(Rule);
  for (Argument &Arg : Flat->args())
    Arg.removeAttr(Attribute::NoAlias);
  inlineRuleCalls(*Flat, TLI);
#if LLVM_VERSION_MAJOR >= 16
  auto PA = SROAPass(SROAOptions::ModifyCFG).run(*Flat, FAM);
#else
  auto PA = SROAPass().run(*Flat, FAM);
#endif
  FAM.invalidate(*Flat, PA);
  return Flat;
}

SmallVector<unsigned, 4>
augmentedShadowWrites(Function &F, Function &Rule, unsigned Width,
                      ArrayRef<bool> Floating, FunctionAnalysisManager &FAM) {
  SmallVector<unsigned, 4> Result;
  if (Rule.isDeclaration() || Rule.onlyReadsMemory())
    return Result;
  // A scalar floating-point argument contributes no shadow parameter. A
  // hidden result slot belongs to the rule itself, not to F.
  unsigned At = Rule.hasStructRetAttr() && !F.hasStructRetAttr() ? 1 : 0;
  SmallVector<std::pair<unsigned, unsigned>, 4> Places;
  for (Argument &Arg : F.args()) {
    Type *T = Arg.getType();
    if (At >= Rule.arg_size() || Rule.getArg(At)->getType() != T)
      return Result;
    ++At;
    if (T->isFPOrFPVectorTy())
      continue;
    if (At >= Rule.arg_size() ||
        Rule.getArg(At)->getType() != GradientUtils::getShadowType(T, Width))
      return Result;
    if (T->isPointerTy() && !Arg.hasByValAttr() && !isReadOnly(&Rule, At))
      Places.push_back({Arg.getArgNo(), At});
    ++At;
  }
  if (Places.empty())
    return Result;

  Function *Flat = flattenRule(Rule, FAM);
  for (auto [Of, Place] : Places) {
    auto *Shadow = Flat->getArg(Place);
    for (Instruction &I : instructions(Flat)) {
      Value *Dest;
      if (auto *Store = dyn_cast<StoreInst>(&I)) {
        // Integer stores may initialize tags or pointer fields in a
        // mixed record. Require a floating-point store or pointee type.
        if (!Store->getValueOperand()->getType()->isFPOrFPVectorTy() &&
            !Floating[Of])
          continue;
        Dest = Store->getPointerOperand();
      } else if (auto *Set = dyn_cast<MemSetInst>(&I)) {
        if (!Floating[Of] || match(Set->getLength(), m_Zero()))
          continue;
        Dest = Set->getRawDest();
      } else
        continue;
      const Value *Base = getUnderlyingObject(Dest);
      if (auto *Lane = dyn_cast<ExtractValueInst>(Base))
        Base = Lane->getAggregateOperand();
      if (Base != Shadow)
        continue;
      Result.push_back(Of);
      break;
    }
  }
  FAM.clear(*Flat, Flat->getName());
  Flat->eraseFromParent();
  return Result;
}

SmallVector<ConstantShadowUse, 4>
findConstantShadowUses(Function &F, Function &Rule, ArrayRef<bool> Constant,
                       unsigned Width, RulePass Pass,
                       FunctionAnalysisManager &FAM) {
  SmallVector<ConstantShadowUse, 4> Uses(F.arg_size());
  // The place of each shadow among the parameters of the rule. That of an
  // argument is the one before.
  SmallVector<std::pair<unsigned, unsigned>, 4> Places;
  unsigned At = 0;
  for (Argument &Arg : F.args()) {
    Type *T = Arg.getType();
    if (At >= Rule.arg_size() || Rule.getArg(At)->getType() != T)
      return Uses;
    At++;
    if (T->isFPOrFPVectorTy() && Pass != RulePass::Forward)
      continue;
    if (At >= Rule.arg_size() ||
        Rule.getArg(At)->getType() != GradientUtils::getShadowType(T, Width))
      return Uses;
    // A rule gets the address of a copy of a struct passed by value, so that
    // its shadow is not used after the call.
    if (Constant[Arg.getArgNo()] && T->isPointerTy() && !Arg.hasByValAttr())
      Places.push_back({Arg.getArgNo(), At});
    At++;
  }
  if (Places.empty())
    return Uses;

  if (Rule.isDeclaration()) {
    for (auto [Of, Place] : Places)
      if (!Rule.hasParamAttribute(Place, Attribute::ReadNone))
        Uses[Of] = {ConstantShadowUse::Unknown, "", ruleName(Rule)};
    return Uses;
  }

  Function *Flat = flattenRule(Rule, FAM);
  auto &TLI = FAM.getResult<TargetLibraryAnalysis>(Rule);
  auto run = [&](auto &&Simplify) {
    auto PA = Simplify.run(*Flat, FAM);
    FAM.invalidate(*Flat, PA);
  };
  run(EarlyCSEPass());

  SmallVector<Value *, 4> Shadows, Primals;
  SmallVector<Pair, 4> Pairs;
  IRBuilder<> B(&Flat->getEntryBlock(),
                Flat->getEntryBlock().getFirstInsertionPt());
  for (auto &Place : Places) {
    Argument *Shadow = Flat->getArg(Place.second);
    Value *Primal = Flat->getArg(Place.second - 1), *All = Primal;
    if (Width == 1)
      Pairs.push_back({Shadow, Primal});
    else {
      All = UndefValue::get(Shadow->getType());
      for (unsigned W = 0; W < Width; W++)
        All = B.CreateInsertValue(All, Primal, {W});
      for (User *U : Shadow->users())
        if (auto EV = dyn_cast<ExtractValueInst>(U))
          Pairs.push_back({EV, Primal});
    }
    Shadows.push_back(Shadow);
    Primals.push_back(All);
  }
  markComparedStores(*Flat, Pairs);
  usePrimalWhereEqual(*Flat, Pairs);
  auto Comparisons = compareAsPrimal(*Flat, Shadows, Primals);
  FAM.invalidate(*Flat, PreservedAnalyses::none());

  // Leave only what the rule does if the comparisons say so.
  for (int i = 0; i < 2; i++) {
    run(EarlyCSEPass());
    run(GVNPass(GVNOptions().setPRE(false).setLoadPRE(false)));
    run(SimplifyCFGPass());
  }
  removeUnreachableBlocks(*Flat);

  bool Compares = false;
  for (Value *Cmp : Comparisons)
    Compares |= Cmp && isa<Instruction>(Cmp);
  UseFinder Finder(TLI, Pass, hasPointer(F.getReturnType()), Compares);
  for (auto &Place : Places)
    Uses[Place.first] = Finder.find(Flat->getArg(Place.second));
  FAM.clear(*Flat, Flat->getName());
  Flat->eraseFromParent();
  return Uses;
}
