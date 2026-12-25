//=- SlotPromotion.cpp - Promote stack slots at the cost of their uses ----===//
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
// This file promotes stack slots to SSA values.
//
// Which slots: an alloca of one value in the entry block whose only users are
// loads and stores of its own type that are neither volatile nor atomic, that
// no metadata refers to, and whose loads carry no !nonnull, !noundef or !range
// (LLVM's promotion turns those into assumptions). With typed pointers, a slot
// that holds a pointer may also be loaded and stored through a cast of its
// address, as another pointer type of the same address space. Of these, the
// slots that are used in more than one block, unless they have one store that
// dominates every load, or one store of a constant or an argument, which then
// is what every load reads: LLVM promotes every other slot at the cost of its
// uses.
//
// Why not LLVM's promotion for them: for one slot it walks every block in
// which the slot is live, and the dominator subtree of every block that stores
// to the slot or gets a PHI node for it. A Reverse derivative keeps a value of
// its forward part in a slot until its reverse part reads it, so such a slot
// is live in most of the function, and there is one per kept value.
//
// How (Cytron et al., "Efficiently computing static single assignment form
// and the control dependence graph", 1991): PHI nodes belong in the iterated
// dominance frontier of the blocks that store to the slot, and a read then
// takes the value of the nearest block above it in the dominator tree that
// stores to the slot or has such a PHI node. Neither needs a walk over blocks:
//  1. The dominance frontier of every block is computed once per function.
//     The iterated frontier of one slot is read from it.
//  2. The blocks of one slot that store to it or are in that frontier are
//     sorted by their number in a depth-first walk of the dominator tree. The
//     nearest of them above a block is found by a search in that order.
//  3. A PHI node is made when a load, or a PHI node that is made, reads it.
//     That leaves out the blocks of the frontier in which the slot is dead,
//     as LLVM's promotion does.
//  4. A slot that is read before anything was stored to it reads undef, as
//     with LLVM's promotion.
//  5. A PHI node that merges one value with undef or with itself is replaced by
//     that value where the value dominates it, as LLVM's promotion does. The
//     stack address that a slot holds is such a value: a PHI node of it would
//     keep the memory at that address from being promoted. A value that is
//     read from a slot left for LLVM is not known yet, so such a PHI node stays
//     for the passes after this one.
// The cost for one slot is that of its loads, its stores, the blocks of its
// iterated frontier and the edges into its PHI nodes. A slot whose iterated
// frontier is much larger than its number of uses is left for LLVM.
//
//===----------------------------------------------------------------------===//

#include "SlotPromotion.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/DominanceFrontier.h"
#include "llvm/Analysis/InstructionSimplify.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"

#include <algorithm>
#include <utility>
#include <vector>

using namespace llvm;

namespace {

struct Slot {
  AllocaInst *AI;
  /// Casts of the address of the slot through which it is loaded and stored.
  SmallVector<BitCastInst *, 1> Casts;
  /// The loads and stores of the slot in the layout order of the function.
  std::vector<Instruction *> Accesses;
};

/// Whether a value of type \p VT is the content of a slot of type \p Ty: the
/// same type, or with typed pointers another pointer type of its address
/// space.
bool sameContent(Type *VT, Type *Ty) {
  if (VT == Ty)
    return true;
  return VT->isPointerTy() && Ty->isPointerTy() &&
         VT->getPointerAddressSpace() == Ty->getPointerAddressSpace();
}

/// Whether the user \p U of the address \p Addr of a slot of type \p Ty is a
/// load or a store of the whole slot that promotion may remove without leaving
/// anything behind.
bool isPlainAccess(const User *U, const Value *Addr, Type *Ty) {
  if (auto *LI = dyn_cast<LoadInst>(U)) {
    if (!LI->isSimple() || !sameContent(LI->getType(), Ty))
      return false;
    return !LI->getMetadata(LLVMContext::MD_nonnull) &&
           !LI->getMetadata(LLVMContext::MD_noundef) &&
           !LI->getMetadata(LLVMContext::MD_range);
  }
  if (auto *SI = dyn_cast<StoreInst>(U)) {
    // A store of the address is not a store to the slot.
    return SI->isSimple() && SI->getPointerOperand() == Addr &&
           SI->getValueOperand() != Addr &&
           sameContent(SI->getValueOperand()->getType(), Ty);
  }
  return false;
}

/// Whether \p AI is only loaded and stored whole, directly or through casts of
/// its address, which are appended to \p Casts.
bool isPlainSlot(AllocaInst *AI, SmallVectorImpl<BitCastInst *> &Casts) {
  if (AI->isUsedByMetadata() || AI->isArrayAllocation() ||
      AI->isUsedWithInAlloca() || AI->isSwiftError())
    return false;
  Type *Ty = AI->getAllocatedType();
  for (User *U : AI->users()) {
    if (auto *BC = dyn_cast<BitCastInst>(U)) {
      if (BC->isUsedByMetadata())
        return false;
      for (const User *CU : BC->users())
        if (!isPlainAccess(CU, BC, Ty))
          return false;
      Casts.push_back(BC);
    } else if (!isPlainAccess(U, AI, Ty)) {
      return false;
    }
  }
  return true;
}

void insertBefore(Instruction *I, Instruction *Before) {
#if LLVM_VERSION_MAJOR >= 17
  I->insertInto(Before->getParent(), Before->getIterator());
#else
  I->insertBefore(Before);
#endif
}

/// \p V as the type \p To of the same content, converted before \p Before.
Value *asType(Value *V, Type *To, Instruction *Before) {
  if (V->getType() == To)
    return V;
  if (isa<UndefValue>(V))
    return UndefValue::get(To);
  Instruction *C = CastInst::Create(Instruction::BitCast, V, To);
  insertBefore(C, Before);
  return C;
}

/// A block that stores to the slot being promoted, or that is in the iterated
/// dominance frontier of the blocks that do.
struct DefBlock {
  /// The numbers of the block in a depth-first walk of the dominator tree.
  unsigned In, Out;
  BasicBlock *BB;
  /// The last store of the block to the slot, if it has one.
  StoreInst *LastStore;
  /// Whether the block is in the iterated dominance frontier.
  bool Frontier;
  /// The PHI node of the block for the slot, once something reads it.
  PHINode *Phi;
  /// The nearest of these blocks that strictly dominates this one, or -1.
  int Above;
};

/// Where a load or a PHI node takes the content of the slot from: the value of
/// a store, read when it is needed because promotion replaces loads, or a
/// value that is not a load of the slot.
struct Source {
  StoreInst *Store;
  Value *V;
};

class Promoter {
  DominatorTree &DT;
  DominanceFrontier DF;
  bool HaveFrontiers = false;
  /// The PHI nodes of every slot promoted so far.
  SmallVector<PHINode *, 32> Made;

  // The slot being promoted.
  Type *Ty = nullptr;
  Value *Undef = nullptr;
  StringRef Name;
  SmallVector<DefBlock, 8> Defs;
  SmallDenseMap<BasicBlock *, unsigned, 8> DefOf;
  /// Defs in the order of In.
  SmallVector<unsigned, 8> Order;
  /// Defs whose PHI node has no incoming values yet.
  SmallVector<unsigned, 8> ToFill;
  /// The values of stores through a cast, as the type of the slot.
  SmallDenseMap<StoreInst *, Value *, 4> Converted;

  /// The nearest of Defs that is, or dominates, the block with the number
  /// \p In. The walk at the end passes the blocks of Defs that are nested in
  /// one another and all lie before that block.
  int nearest(unsigned In) const {
    auto It = std::upper_bound(
        Order.begin(), Order.end(), In,
        [this](unsigned N, unsigned D) { return N < Defs[D].In; });
    if (It == Order.begin())
      return -1;
    int D = *(It - 1);
    while (D >= 0 && Defs[D].Out < In)
      D = Defs[D].Above;
    return D;
  }

  PHINode *phi(unsigned D) {
    if (!Defs[D].Phi) {
      BasicBlock *BB = Defs[D].BB;
      PHINode *P = PHINode::Create(Ty, pred_size(BB), Name);
      insertBefore(P, &BB->front());
      Defs[D].Phi = P;
      ToFill.push_back(D);
      Made.push_back(P);
    }
    return Defs[D].Phi;
  }

  /// The content of the slot where the block \p D of Defs ends; \p D is -1
  /// when nothing was stored on any way there.
  Source atEnd(int D) {
    if (D < 0)
      return {nullptr, Undef};
    if (Defs[D].LastStore)
      return {Defs[D].LastStore, nullptr};
    return {nullptr, phi(D)};
  }

  /// The content of the slot on entry to \p BB.
  Source onEntry(BasicBlock *BB, unsigned In) {
    int D = nearest(In);
    if (D >= 0 && Defs[D].BB == BB) {
      if (Defs[D].Frontier)
        return {nullptr, phi(D)};
      D = Defs[D].Above;
    }
    return atEnd(D);
  }

  Value *value(Source S) {
    if (!S.Store)
      return S.V;
    Value *V = S.Store->getValueOperand();
    if (V->getType() == Ty)
      return V;
    Value *&C = Converted[S.Store];
    if (!C)
      C = asType(V, Ty, S.Store);
    return C;
  }

public:
  Promoter(DominatorTree &DT) : DT(DT) {}

  /// Whether LLVM replaces every load of a slot with \p V when a store of
  /// \p V is the only one, wherever that store is: a load it does not reach
  /// reads undef, which may be \p V. LLVM 18 and earlier do so for any
  /// constant or argument, LLVM 20 only for one that cannot be poison.
  static bool readEverywhere(const Value *V) {
    if (isa<Instruction>(V))
      return false;
#if LLVM_VERSION_MAJOR >= 19
    return isGuaranteedNotToBePoison(V);
#else
    return true;
#endif
  }

  /// Whether \p S is a slot for this file and not for LLVM: used in more than
  /// one block, and without one store that dominates every load or stores what
  /// every load reads.
  bool wanted(const Slot &S) const {
    unsigned Stores = 0, Blocks = 0;
    const BasicBlock *Last = nullptr;
    const StoreInst *Only = nullptr;
    for (const Instruction *A : S.Accesses) {
      if (auto *SI = dyn_cast<StoreInst>(A)) {
        ++Stores;
        Only = SI;
      }
      if (A->getParent() != Last) {
        Last = A->getParent();
        ++Blocks;
      }
    }
    if (Blocks < 2)
      return false;
    if (Stores != 1)
      return true;
    // LLVM turns a store through a cast of the address into a store of a cast
    // of the value, which is an instruction.
    if (S.Casts.empty() && readEverywhere(Only->getValueOperand()))
      return false;
    const DomTreeNode *SN = DT.getNode(Only->getParent());
    if (!SN)
      return true;
    bool Stored = false;
    for (const Instruction *A : S.Accesses) {
      if (A == Only) {
        Stored = true;
      } else if (A->getParent() == Only->getParent()) {
        if (!Stored)
          return true;
      } else if (const DomTreeNode *LN = DT.getNode(A->getParent())) {
        if (LN->getDFSNumIn() < SN->getDFSNumIn() ||
            LN->getDFSNumOut() > SN->getDFSNumOut())
          return true;
      }
    }
    return false;
  }

  /// Promote \p S. Returns false, with the function unchanged, when the
  /// iterated dominance frontier of its stores is too large for its uses.
  bool promote(Slot &S) {
    Ty = S.AI->getAllocatedType();
    Undef = UndefValue::get(Ty);
    Name = S.AI->getName();
    Defs.clear();
    DefOf.clear();
    Order.clear();
    ToFill.clear();
    Converted.clear();

    // Within a block a load after a store takes the stored value. A load
    // before the first store of its block takes the content on entry to the
    // block. Code that nothing reaches reads undef and stores nothing.
    SmallVector<std::pair<LoadInst *, Source>, 16> Loads;
    SmallVector<LoadInst *, 16> OnEntry;
    size_t I = 0, N = S.Accesses.size();
    while (I < N) {
      BasicBlock *BB = S.Accesses[I]->getParent();
      const DomTreeNode *Node = DT.getNode(BB);
      StoreInst *Last = nullptr;
      for (; I < N && S.Accesses[I]->getParent() == BB; ++I) {
        if (auto *LI = dyn_cast<LoadInst>(S.Accesses[I])) {
          if (!Node)
            Loads.push_back({LI, {nullptr, Undef}});
          else if (Last)
            Loads.push_back({LI, {Last, nullptr}});
          else
            OnEntry.push_back(LI);
        } else {
          Last = cast<StoreInst>(S.Accesses[I]);
        }
      }
      if (Node && Last) {
        DefOf[BB] = Defs.size();
        Defs.push_back({Node->getDFSNumIn(), Node->getDFSNumOut(), BB, Last,
                        false, nullptr, -1});
      }
    }

    // The iterated dominance frontier of the blocks that store.
    if (!Defs.empty() && !HaveFrontiers) {
      DF.analyze(DT);
      HaveFrontiers = true;
    }
    size_t Limit = 32 + 4 * N;
    for (size_t W = 0; W < Defs.size(); ++W) {
      auto It = DF.find(Defs[W].BB);
      if (It == DF.end())
        continue;
      for (BasicBlock *Y : It->second) {
        auto Ins = DefOf.try_emplace(Y, Defs.size());
        if (!Ins.second) {
          Defs[Ins.first->second].Frontier = true;
          continue;
        }
        if (Defs.size() >= Limit)
          return false;
        const DomTreeNode *Node = DT.getNode(Y);
        Defs.push_back({Node->getDFSNumIn(), Node->getDFSNumOut(), Y, nullptr,
                        true, nullptr, -1});
      }
    }

    // In the order of the walk of the dominator tree, the blocks that are
    // still open when one is entered are the ones that dominate it.
    for (unsigned D = 0; D < Defs.size(); ++D)
      Order.push_back(D);
    std::sort(Order.begin(), Order.end(), [this](unsigned A, unsigned B) {
      return Defs[A].In < Defs[B].In;
    });
    SmallVector<unsigned, 8> Open;
    for (unsigned D : Order) {
      while (!Open.empty() && Defs[Open.back()].Out < Defs[D].In)
        Open.pop_back();
      Defs[D].Above = Open.empty() ? -1 : (int)Open.back();
      Open.push_back(D);
    }

    BasicBlock *AskedBB = nullptr;
    Source Asked = {nullptr, nullptr};
    for (LoadInst *LI : OnEntry) {
      if (LI->getParent() != AskedBB) {
        AskedBB = LI->getParent();
        Asked = onEntry(AskedBB, DT.getNode(AskedBB)->getDFSNumIn());
      }
      Loads.push_back({LI, Asked});
    }

    // The value of a store can be a load of the slot. It is replaced below
    // like every other load, in whatever read it meanwhile.
    while (!ToFill.empty()) {
      unsigned D = ToFill.pop_back_val();
      BasicBlock *BB = Defs[D].BB;
      for (BasicBlock *Pred : predecessors(BB)) {
        const DomTreeNode *Node = DT.getNode(Pred);
        // Nothing comes from a block that nothing reaches.
        Source From = {nullptr, PoisonValue::get(Ty)};
        if (Node)
          From = atEnd(nearest(Node->getDFSNumIn()));
        Defs[D].Phi->addIncoming(value(From), Pred);
      }
    }

    for (auto &LS : Loads) {
      LoadInst *LI = LS.first;
      Value *V = value(LS.second);
      // A load that is its own content is in code nothing reaches.
      if (V == LI)
        V = Undef;
      LI->replaceAllUsesWith(asType(V, LI->getType(), LI));
    }
    for (Instruction *A : S.Accesses)
      A->eraseFromParent();
    for (BitCastInst *BC : S.Casts)
      BC->eraseFromParent();
    S.AI->eraseFromParent();
    return true;
  }

  /// Replace the PHI nodes that LLVM finds to be one value. This waits until
  /// every slot is promoted, because an incoming value can be a load of
  /// another slot. A PHI node is made before the ones it reads, so the walk
  /// from the back mostly meets the read ones first. One that reads a replaced
  /// PHI node may now merge a single value. It is looked at again in the next
  /// round, once however many of its edges changed, since each look costs all
  /// its edges.
  void simplifyPhis(const DataLayout &DL) {
    SimplifyQuery Q(DL, /*TLI*/ (const TargetLibraryInfo *)nullptr, &DT);
    SmallPtrSet<PHINode *, 32> Left(Made.begin(), Made.end());
    while (!Made.empty()) {
      SmallSetVector<PHINode *, 32> Again;
      for (PHINode *P : llvm::reverse(Made)) {
        // Replaced in the last round, after it was put on the list.
        if (!Left.count(P))
          continue;
#if LLVM_VERSION_MAJOR >= 15
        Value *V = simplifyInstruction(P, Q);
#else
        Value *V = SimplifyInstruction(P, Q);
#endif
        if (!V)
          continue;
        for (User *U : P->users())
          if (auto *Reader = dyn_cast<PHINode>(U))
            if (Reader != P && Left.count(Reader))
              Again.insert(Reader);
        P->replaceAllUsesWith(V);
        Left.erase(P);
        P->eraseFromParent();
      }
      Made.assign(Again.begin(), Again.end());
    }
  }
};

} // namespace

unsigned promoteStackSlots(Function &F, DominatorTree &DT) {
  if (F.empty())
    return 0;
  BasicBlock *Entry = &F.getEntryBlock();

  DenseMap<const AllocaInst *, unsigned> Index;
  std::vector<Slot> Slots;
  for (Instruction &I : *Entry)
    if (auto *AI = dyn_cast<AllocaInst>(&I)) {
      Slot S = {AI, {}, {}};
      if (isPlainSlot(AI, S.Casts)) {
        Index[AI] = Slots.size();
        Slots.push_back(std::move(S));
      }
    }
  if (Slots.empty())
    return 0;

  // One walk over the function gives each slot its loads and stores in layout
  // order, so that no block is scanned for one slot.
  for (BasicBlock &BB : F)
    for (Instruction &I : BB) {
      const Value *Ptr = nullptr;
      if (auto *LI = dyn_cast<LoadInst>(&I))
        Ptr = LI->getPointerOperand();
      else if (auto *SI = dyn_cast<StoreInst>(&I))
        Ptr = SI->getPointerOperand();
      else
        continue;
      if (auto *BC = dyn_cast<BitCastInst>(Ptr))
        Ptr = BC->getOperand(0);
      if (auto *AI = dyn_cast<AllocaInst>(Ptr)) {
        auto It = Index.find(AI);
        if (It != Index.end())
          Slots[It->second].Accesses.push_back(&I);
      }
    }

  DT.updateDFSNumbers();
  Promoter P(DT);
  unsigned Promoted = 0;
  for (Slot &S : Slots)
    if (P.wanted(S) && P.promote(S))
      ++Promoted;
  P.simplifyPhis(F.getParent()->getDataLayout());
  return Promoted;
}

unsigned promoteStackSlots(Function &F) {
  if (F.empty())
    return 0;
  DominatorTree DT(F);
  return promoteStackSlots(F, DT);
}

SlotPromotionNewPM::Result
SlotPromotionNewPM::run(Function &F, FunctionAnalysisManager &FAM) {
  if (!promoteStackSlots(F, FAM.getResult<DominatorTreeAnalysis>(F)))
    return PreservedAnalyses::all();
  PreservedAnalyses PA;
  PA.preserveSet<CFGAnalyses>();
  return PA;
}

llvm::AnalysisKey SlotPromotionNewPM::Key;
