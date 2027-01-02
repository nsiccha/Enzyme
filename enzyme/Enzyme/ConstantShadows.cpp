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

#include <climits>

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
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

/// The address that an operand of a comparison holds.
Value *comparedAddress(Value *V) {
  if (auto Cast = dyn_cast<PtrToIntInst>(V))
    V = Cast->getPointerOperand();
  return V->stripPointerCasts();
}

/// Whether \p A is loaded through a shadow in the way in which \p B is loaded
/// through the argument.
bool corresponds(Value *A, Value *B, ArrayRef<Pair> Pairs, unsigned Depth = 0) {
  A = A->stripPointerCasts();
  B = B->stripPointerCasts();
  for (const Pair &P : Pairs)
    if (A == P.Shadow && B == P.Primal)
      return true;
  auto I = dyn_cast<Instruction>(A), J = dyn_cast<Instruction>(B);
  if (Depth > 6 || !I || !J || !I->isSameOperationAs(J))
    return false;
  if (auto Load = dyn_cast<LoadInst>(I)) {
    if (!Load->isSimple())
      return false;
  } else if (!isa<GetElementPtrInst>(I))
    return false;
  return corresponds(I->getOperand(0), J->getOperand(0), Pairs, Depth + 1) &&
         std::equal(I->op_begin() + 1, I->op_end(), J->op_begin() + 1);
}

/// Add the pairs of pointers inside of structs that \p F compares, as in
///   if (dx->data != x->data)
void addComparedPairs(Function &F, SmallVectorImpl<Pair> &Pairs) {
  SmallVector<Pair, 4> Found;
  for (Instruction &I : instructions(F)) {
    auto Cmp = dyn_cast<ICmpInst>(&I);
    if (!Cmp || !Cmp->isEquality())
      continue;
    Value *A = comparedAddress(Cmp->getOperand(0)),
          *B = comparedAddress(Cmp->getOperand(1));
    for (const Pair &P : {Pair{A, B}, Pair{B, A}})
      if (isa<LoadInst>(P.Shadow) && corresponds(P.Shadow, P.Primal, Pairs))
        Found.push_back(P);
  }
  Pairs.append(Found.begin(), Found.end());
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
  A = comparedAddress(Cmp->getOperand(0));
  B = comparedAddress(Cmp->getOperand(1));
  for (const Pair &P : Pairs)
    if ((A == P.Shadow && B == P.Primal) || (A == P.Primal && B == P.Shadow))
      Equal.push_back(P);
}

/// The conditional edges of \p F on which one of \p Pairs is equal, with it.
SmallVector<std::pair<BasicBlockEdge, Pair>, 4>
equalEdges(Function &F, ArrayRef<Pair> Pairs) {
  SmallVector<std::pair<BasicBlockEdge, Pair>, 4> Edges;
  for (BasicBlock &BB : F) {
    Instruction *Br = BB.getTerminator();
    if (!Br || !isConditionalBranch(Br) ||
        Br->getSuccessor(0) == Br->getSuccessor(1))
      continue;
    for (bool Is : {true, false}) {
      SmallVector<Pair, 2> Equal;
      impliedPairs(getBranchCondition(Br), Is, Pairs, Equal);
      for (const Pair &P : Equal)
        Edges.push_back({{&BB, Br->getSuccessor(Is ? 0 : 1)}, P});
    }
  }
  return Edges;
}

/// The function that gives the address of a load that readPrimalWhereEqual
/// finds. LLVM drops metadata when it merges two loads.
constexpr char PrimalAddress[] = "enzyme_primal_address";

/// Where \p F has found that a shadow is the argument itself, let it read the
/// latter. An optimization can have replaced one by the other there. A write
/// there changes constant memory under either name.
void readPrimalWhereEqual(Function &F, ArrayRef<Pair> Pairs) {
  DominatorTree DT(F);
  SetVector<LoadInst *> Loads;
  for (auto &[Edge, P] : equalEdges(F, Pairs))
    for (Value *V : derivedAddresses(P.Shadow))
      for (User *U : V->users())
        if (auto Load = dyn_cast<LoadInst>(U))
          if (hasNumber(Load->getType()) &&
              DT.dominates(Edge, Load->getParent()))
            Loads.insert(Load);
  if (Loads.empty())
    return;
  auto T = getInt8PtrTy(F.getContext());
  auto Address = F.getParent()->getOrInsertFunction(PrimalAddress, T, T);
  for (LoadInst *Load : Loads) {
    IRBuilder<> B(Load);
    Value *Ptr = Load->getPointerOperand();
    if (Ptr->getType()->getPointerAddressSpace() != 0)
      continue;
    auto Call = B.CreateCall(Address, B.CreatePointerCast(Ptr, T));
    Call->setDoesNotAccessMemory();
    Call->setDoesNotThrow();
    Call->addFnAttr(Attribute::WillReturn);
    Load->setOperand(0, B.CreatePointerCast(Call, Ptr->getType()));
  }
}

/// The metadata of the writes that say nothing about the shadow by themselves.
constexpr char ComparedStore[] = "enzyme_compared";

/// The metadata of what a reverse pass does only if the tape says so.
constexpr char OnlyByTape[] = "enzyme_only_by_tape";

/// The function that stands for a write to a shadow where that is the argument
/// itself. Its second parameter says whether a derivative is written.
constexpr char WriteWhereEqual[] = "enzyme_write_where_equal";

/// Whether \p V is computed from one of \p Roots, or loaded through one.
bool computedFrom(Value *V, const SmallPtrSetImpl<Value *> &Roots) {
  SmallVector<Value *, 8> Todo = {V};
  SmallPtrSet<Value *, 16> Seen;
  while (!Todo.empty() && Seen.size() < 128) {
    Value *Next = Todo.pop_back_val();
    if (Roots.count(Next))
      return true;
    if (auto I = dyn_cast<Instruction>(Next))
      if (Seen.insert(I).second)
        Todo.append(I->op_begin(), I->op_end());
  }
  return false;
}

/// Find the writes in the reverse pass \p F where that has found that a shadow
/// is the argument itself. Which of the two it names there says nothing,
/// because an optimization can have replaced one by the other:
///   if (dx == x) *dx += d;
///   if (dx == x) *x = old;
/// The first is wrong. The second gives the argument its value back. So only a
/// value that is computed from \p Derivatives is certain to be a derivative.
void showWritesWhereEqual(Function &F, ArrayRef<Pair> Pairs,
                          const SmallPtrSetImpl<Value *> &Derivatives) {
  DominatorTree DT(F);
  MapVector<Instruction *, std::pair<Value *, bool>> Writes;
  for (auto &[Edge, P] : equalEdges(F, Pairs))
    for (Value *V : derivedAddresses({P.Primal, P.Shadow}))
      for (Use &U : V->uses()) {
        auto I = dyn_cast<Instruction>(U.getUser());
        if (!I || !DT.dominates(Edge, I->getParent()))
          continue;
        bool Certain = false;
        if (auto Store = dyn_cast<StoreInst>(I)) {
          if (U.getOperandNo() != Store->getPointerOperandIndex())
            continue;
          Value *Stored = Store->getValueOperand();
          if (hasPointer(Stored->getType()))
            continue;
          Certain = computedFrom(Stored, Derivatives);
          if (!Certain && !hasNumber(Stored->getType()))
            continue;
        } else if (auto RMW = dyn_cast<AtomicRMWInst>(I)) {
          Certain = computedFrom(RMW->getValOperand(), Derivatives);
          if (!Certain && !hasNumber(RMW->getType()))
            continue;
        } else if (auto MI = dyn_cast<AnyMemIntrinsic>(I)) {
          if (U.getOperandNo() != 0)
            continue;
          if (auto Copy = dyn_cast<AnyMemTransferInst>(MI))
            Certain = computedFrom(Copy->getRawSource(), Derivatives);
        } else if (auto CB = dyn_cast<CallBase>(I)) {
          if (isa<IntrinsicInst>(CB) || !CB->isArgOperand(&U) ||
              CB->onlyReadsMemory() ||
              CB->onlyReadsMemory(CB->getArgOperandNo(&U)) ||
              isCertainPrint(getFuncNameFromCall(CB)))
            continue;
        } else
          continue;
        auto &Write = Writes[I];
        Write = {P.Shadow, Write.second || Certain};
      }
  if (Writes.empty())
    return;
  auto &Ctx = F.getContext();
  auto T = getInt8PtrTy(Ctx);
  auto Callee = F.getParent()->getOrInsertFunction(
      WriteWhereEqual, Type::getVoidTy(Ctx), T, Type::getInt1Ty(Ctx));
  for (auto &[I, Write] : Writes) {
    if (Write.first->getType()->getPointerAddressSpace() != 0)
      continue;
    IRBuilder<> B(I);
    auto Call = B.CreateCall(
        Callee, {B.CreatePointerCast(Write.first, T), B.getInt1(Write.second)});
    if (!Write.second && isa<StoreInst, AnyMemIntrinsic>(I))
      I->setMetadata(ComparedStore, MDNode::get(Ctx, {}));
    // It has an effect, but changes nothing that the function can load.
    Call->setOnlyAccessesInaccessibleMemory();
    Call->setDoesNotThrow();
    Call->addFnAttr(Attribute::WillReturn);
  }
}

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
      if (Instruction *Br = BB.getTerminator())
        if (isConditionalBranch(Br) && Br->getSuccessor(0) != Br->getSuccessor(1))
          for (bool Is : {true, false})
            if (implied(getBranchCondition(Br), Is))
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

/// Mark the writes in the reverse pass \p F that happen only if a value that
/// the augmented pass has kept is zero, or is not. It can say whether a shadow
/// is the argument itself. \p Tape is the first parameter that holds such
/// values.
void markWritesByTape(Function &F, unsigned Tape) {
  auto isKept = [&](Value *V) {
    while (isa<CastInst, FreezeInst>(V) || isa<LoadInst>(V))
      V = cast<Instruction>(V)->getOperand(0);
    if (auto EV = dyn_cast<ExtractValueInst>(V))
      V = EV->getAggregateOperand();
    if (auto GEP = dyn_cast<GetElementPtrInst>(V))
      V = GEP->getPointerOperand();
    auto Arg = dyn_cast<Argument>(V);
    return Arg && Arg->getArgNo() >= Tape;
  };
  auto isKeptAnswer = [&](Value *Cond) {
    Value *V;
    while (match(Cond, m_Not(m_Value(V))))
      Cond = V;
    if (auto Cmp = dyn_cast<ICmpInst>(Cond))
      return Cmp->isEquality() && isa<Constant>(Cmp->getOperand(1)) &&
             isKept(Cmp->getOperand(0));
    return isKept(Cond);
  };
  DominatorTree DT(F);
  auto None = MDNode::get(F.getContext(), {});
  for (BasicBlock &BB : F) {
    Instruction *Br = BB.getTerminator();
    if (!Br || !isConditionalBranch(Br) ||
        Br->getSuccessor(0) == Br->getSuccessor(1) ||
        !isKeptAnswer(getBranchCondition(Br)))
      continue;
    for (BasicBlock *Next : llvm::successors(&BB))
      for (BasicBlock &To : F)
        if (DT.dominates(BasicBlockEdge(&BB, Next), &To))
          for (Instruction &I : To)
            I.setMetadata(OnlyByTape, None);
  }
}

/// Where \p F has found that a shadow is the argument itself, use the latter.
/// Which of the two it uses there says nothing: the program can mean the
/// argument, and an earlier optimization can have replaced one by the other.
void usePrimalWhereEqual(Function &F, ArrayRef<Pair> Pairs) {
  DominatorTree DT(F);
  for (auto &[Edge, P] : equalEdges(F, Pairs))
    if (P.Shadow->getType() == P.Primal->getType())
      replaceDominatedUsesWith(P.Shadow, P.Primal, DT, Edge);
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
      insertBeforeInst(Copy, I);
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
  bool ReturnsShadow, Compares, MayBeKept = false;
  ConstantShadowUse Result;

  void add(ConstantShadowUse::KindTy Kind, const Instruction &I,
           std::string Callee = "") {
    if (Kind > ConstantShadowUse::Unknown && MayBeKept &&
        I.getMetadata(OnlyByTape))
      Kind = ConstantShadowUse::Unknown;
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
      if (U.getOperandNo() == 0 && MI->getMetadata(ComparedStore))
        return;
      if (U.getOperandNo() == 0)
        add(ConstantShadowUse::Writes, CB);
      else if (Pass != RulePass::Augmented)
        add(ConstantShadowUse::Unknown, CB);
      return;
    }
    StringRef Name = getFuncNameFromCall(&CB);
    if (isCertainPrint(Name) || Name == PrimalAddress)
      return;
    if (Name == WriteWhereEqual)
      return add(cast<ConstantInt>(CB.getArgOperand(1))->isOne()
                     ? ConstantShadowUse::Writes
                     : ConstantShadowUse::Unknown,
                 CB);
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

  /// What is done with \p Shadow. \p Kept says whether the augmented pass has
  /// compared it, so that the tape can tell whether it is the argument.
  ConstantShadowUse find(Value *Shadow, bool Kept) {
    Result = {};
    MayBeKept = Kept;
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

/// The place of an address behind the pointer it is computed from, or -1.
static int offsetIn(Value *Ptr, const DataLayout &DL) {
  int64_t At = 0;
  if (GetPointerBaseWithConstantOffset(Ptr, At, DL) !=
          getUnderlyingObject(Ptr) ||
      At < 0 || At > INT_MAX / 2)
    return -1;
  return At;
}

/// Whether \p F reads or writes a floating-point number behind \p Base, in the
/// bytes from \p From up to \p To. A negative \p From stands for any place.
static bool usesFloatAt(Function &F, const Value *Base, int From, int To) {
  auto &DL = F.getParent()->getDataLayout();
  for (Instruction &I : instructions(F)) {
    Value *Ptr = getLoadStorePointerOperand(&I);
    if (!Ptr || !getLoadStoreType(&I)->isFPOrFPVectorTy() ||
        getUnderlyingObject(Ptr) != Base)
      continue;
    int At = offsetIn(Ptr, DL);
    int Size = DL.getTypeStoreSize(getLoadStoreType(&I)).getFixedValue();
    if (From < 0 || At < 0 || (At < To && From < At + Size))
      return true;
  }
  return false;
}

SmallVector<unsigned, 4>
augmentedShadowWrites(Function &F, Function &Rule, unsigned Width,
                      function_ref<bool(unsigned, int)> FloatAt,
                      FunctionAnalysisManager &FAM) {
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
  auto &DL = Flat->getParent()->getDataLayout();
  // The type analysis does not look into a function that has a rule. How the
  // rule and the function use the memory also tells what is in it.
  Function *Self = nullptr;
  auto holdsFloat = [&](unsigned Of, unsigned Place, int From, int To) {
    if (From < 0 && FloatAt(Of, -1))
      return true;
    for (int At = std::max(From, 0); At < To; At++)
      if (FloatAt(Of, At))
        return true;
    if (usesFloatAt(*Flat, Flat->getArg(Place - 1), From, To) ||
        usesFloatAt(*Flat, Flat->getArg(Place), From, To))
      return true;
    if (F.isDeclaration())
      return false;
    if (!Self)
      Self = flattenRule(F, FAM);
    return usesFloatAt(*Self, Self->getArg(Of), From, To);
  };
  for (auto [Of, Place] : Places) {
    auto *Shadow = Flat->getArg(Place);
    for (Instruction &I : instructions(Flat)) {
      Value *Dest;
      int Size = 1;
      bool Float = false;
      if (auto *Store = dyn_cast<StoreInst>(&I)) {
        // Integer stores may initialize tags or pointer fields in a
        // mixed record. Require a floating-point store or pointee type.
        Dest = Store->getPointerOperand();
        Size = DL.getTypeStoreSize(Store->getValueOperand()->getType())
                   .getFixedValue();
        Float = Store->getValueOperand()->getType()->isFPOrFPVectorTy();
      } else if (auto *Set = dyn_cast<MemSetInst>(&I)) {
        Dest = Set->getRawDest();
        if (auto *Len = dyn_cast<ConstantInt>(Set->getLength()))
          Size = Len->getLimitedValue(4096);
        if (!Size)
          continue;
      } else
        continue;
      const Value *Base = getUnderlyingObject(Dest);
      if (auto *Lane = dyn_cast<ExtractValueInst>(Base))
        Base = Lane->getAggregateOperand();
      if (Base != Shadow)
        continue;
      int From = offsetIn(Dest, DL);
      if (!Float && !holdsFloat(Of, Place, From, From < 0 ? 0 : From + Size))
        continue;
      Result.push_back(Of);
      break;
    }
  }
  for (Function *Clone : {Flat, Self})
    if (Clone) {
      FAM.clear(*Clone, Clone->getName());
      Clone->eraseFromParent();
    }
  return Result;
}

/// Whether \p Augmented compares the shadow that is its parameter \p Place with
/// the argument before. Only then can it keep the answer for the reverse pass.
static bool comparesShadow(Function &Augmented, unsigned Place) {
  auto Shadows = derivedAddresses(Augmented.getArg(Place)),
       Primals = derivedAddresses(Augmented.getArg(Place - 1));
  for (Instruction &I : instructions(Augmented)) {
    if (!isa<ICmpInst, BinaryOperator>(I))
      continue;
    Value *A = I.getOperand(0), *B = I.getOperand(1);
    if ((Shadows.count(A) && Primals.count(B)) ||
        (Shadows.count(B) && Primals.count(A)))
      return true;
  }
  return false;
}

SmallVector<ConstantShadowUse, 4>
findConstantShadowUses(Function &F, Function &Rule, Function *Augmented,
                       ArrayRef<bool> Constant, unsigned Width, RulePass Pass,
                       FunctionAnalysisManager &FAM) {
  SmallVector<ConstantShadowUse, 4> Uses(F.arg_size());
  // The place of each shadow among the parameters of the rule. That of an
  // argument is the one before.
  SmallVector<std::pair<unsigned, unsigned>, 4> Places;
  // What a reverse pass gets derivatives from: the shadows of arguments that
  // are not constant, and the derivative of the result, which follows the
  // arguments.
  SmallVector<unsigned, 4> DerivativePlaces;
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
    if (!Constant[Arg.getArgNo()])
      DerivativePlaces.push_back(At);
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

  // The shadows that the augmented pass may have compared for this one.
  SmallSet<unsigned, 4> Kept;
  if (Augmented && At < Rule.arg_size()) {
    const bool Known = !Augmented->isDeclaration();
    Function *First = Known ? flattenRule(*Augmented, FAM) : nullptr;
    for (auto &Place : Places)
      if (!Known || (Place.second < First->arg_size() &&
                     comparesShadow(*First, Place.second)))
        Kept.insert(Place.second);
    if (First) {
      FAM.clear(*First, First->getName());
      First->eraseFromParent();
    }
  }

  Function *Flat = flattenRule(Rule, FAM);
  auto &TLI = FAM.getResult<TargetLibraryAnalysis>(Rule);
  auto run = [&](auto &&Simplify) {
    auto PA = Simplify.run(*Flat, FAM);
    FAM.invalidate(*Flat, PA);
  };
  run(EarlyCSEPass());

  unsigned Tape = At;
  if (hasNumber(F.getReturnType()) && At < Flat->arg_size())
    DerivativePlaces.push_back(Tape++);
  SmallPtrSet<Value *, 8> Derivatives;
  for (unsigned Place : DerivativePlaces)
    Derivatives.insert(Flat->getArg(Place));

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
  // The function can write to its arguments, and so do the passes that run it.
  // The reverse pass has no such reason to write where the two are the same.
  if (Pass != RulePass::Reverse) {
    markComparedStores(*Flat, Pairs);
    usePrimalWhereEqual(*Flat, Pairs);
  }
  addComparedPairs(*Flat, Pairs);
  readPrimalWhereEqual(*Flat, Pairs);
  if (Pass == RulePass::Reverse) {
    showWritesWhereEqual(*Flat, Pairs, Derivatives);
    if (!Kept.empty() && Tape < Flat->arg_size())
      markWritesByTape(*Flat, Tape);
  }
  auto Comparisons = compareAsPrimal(*Flat, Shadows, Primals);
  FAM.invalidate(*Flat, PreservedAnalyses::none());

  // Leave only what the rule does if the comparisons say so.
  for (int i = 0; i < 2; i++) {
    run(EarlyCSEPass());
    run(gvnWithoutPRE());
    run(SimplifyCFGPass());
  }
  removeUnreachableBlocks(*Flat);

  bool Compares = false;
  for (Value *Cmp : Comparisons)
    Compares |= Cmp && isa<Instruction>(Cmp);
  UseFinder Finder(TLI, Pass, hasPointer(F.getReturnType()), Compares);
  for (auto &Place : Places)
    Uses[Place.first] =
        Finder.find(Flat->getArg(Place.second), Kept.count(Place.second));
  FAM.clear(*Flat, Flat->getName());
  Flat->eraseFromParent();
  for (const char *Name : {PrimalAddress, WriteWhereEqual})
    if (Function *Marker = F.getParent()->getFunction(Name))
      Marker->eraseFromParent();
  return Uses;
}
