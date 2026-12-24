//=- SlotPromotion.cpp - Promote stack slots by where they are live -------===//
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
// This file promotes stack slots to SSA values with LLVM's SSAUpdater.
//
// Which slots: an alloca of one value in the entry block whose only users are
// loads and stores of its own type that are neither volatile nor atomic, that
// no metadata refers to, and whose loads carry no !nonnull, !noundef or !range
// (LLVM's promotion turns those into assumptions). Of these, the slots with
// more than one store and with uses in more than one block: LLVM promotes
// every other slot at a cost of its uses.
//
// Why not LLVM's promotion for them: it finds the blocks that need a PHI node
// for one slot with a walk over the whole dominator subtree of each block that
// stores to the slot. A Reverse derivative has a slot per differentiable value
// and its blocks form long chains, so that walk is most of the function, once
// per slot.
//
// How:
//  1. One walk over the function gives each slot its loads and stores in
//     layout order, so that no block is scanned for one slot.
//  2. Within a block a load after a store takes the stored value. A load
//     before the first store of its block needs the value on entry to the
//     block, and the last store of a block is the value the block leaves.
//  3. SSAUpdater supplies the values on entry. From a block that needs one it
//     walks back to the blocks that leave a value, so it visits the blocks in
//     which the slot is live and no others.
//  4. A slot that is read before anything was stored to it reads undef, as
//     with LLVM's promotion. The entry block leaves undef for that purpose
//     when it has no store of its own.
//
// SSAUpdater looks through all PHI nodes of a block for one that already
// computes the value it needs, and resets a mark on every block of its walk
// after each PHI node that does not. With many slots meeting in one block that
// is the number of slots squared times the length of the walk. The PHI nodes
// made here are therefore kept out of their blocks until all slots are done:
// the search then only meets the PHI nodes the function had before.
//
//===----------------------------------------------------------------------===//

#include "SlotPromotion.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/Transforms/Utils/SSAUpdater.h"

#include <utility>
#include <vector>

using namespace llvm;

namespace {

struct Slot {
  AllocaInst *AI;
  /// The loads and stores of the slot in the layout order of the function.
  std::vector<Instruction *> Accesses;
};

/// Whether every user of \p AI is a load or a store of the whole slot that
/// promotion may remove without leaving anything behind.
bool isPlainSlot(const AllocaInst *AI) {
  if (AI->isUsedByMetadata() || AI->isArrayAllocation() ||
      AI->isUsedWithInAlloca() || AI->isSwiftError())
    return false;
  Type *Ty = AI->getAllocatedType();
  for (const User *U : AI->users()) {
    if (auto *LI = dyn_cast<LoadInst>(U)) {
      if (!LI->isSimple() || LI->getType() != Ty)
        return false;
      if (LI->getMetadata(LLVMContext::MD_nonnull) ||
          LI->getMetadata(LLVMContext::MD_noundef) ||
          LI->getMetadata(LLVMContext::MD_range))
        return false;
    } else if (auto *SI = dyn_cast<StoreInst>(U)) {
      // A store of the slot's own address is not a store to the slot.
      if (!SI->isSimple() || SI->getValueOperand() == AI ||
          SI->getValueOperand()->getType() != Ty)
        return false;
    } else {
      return false;
    }
  }
  return true;
}

/// The value that replaces the load \p L once every load of the slot is gone:
/// a load can have been replaced by another load of the same slot. Null when
/// loads replace each other in a circle, which only code that nothing reaches
/// can do.
Value *finalValue(DenseMap<Value *, Value *> &Replaced, Instruction *L) {
  Value *V = L;
  size_t Steps = 0, Limit = Replaced.size();
  auto It = Replaced.find(V);
  while (It != Replaced.end()) {
    if (++Steps > Limit)
      return nullptr;
    V = It->second;
    It = Replaced.find(V);
  }
  // Later loads that were replaced by this one reach the end in one step.
  if (Steps > 1)
    Replaced[L] = V;
  return V;
}

/// Promote one slot. PHI nodes that SSAUpdater made are appended to
/// \p Detached with their block and are no longer in it on return.
void promoteSlot(Slot &S, BasicBlock *Entry,
                 std::vector<std::pair<PHINode *, BasicBlock *>> &Detached) {
  Type *Ty = S.AI->getAllocatedType();
  Value *Undef = UndefValue::get(Ty);
  SmallVector<PHINode *, 8> NewPHIs;
  SSAUpdater SSA(&NewPHIs);
  SSA.Initialize(Ty, S.AI->getName());

  DenseMap<Value *, Value *> Replaced;
  SmallVector<LoadInst *, 8> NeedEntryValue;
  bool EntryStores = false;
  size_t I = 0, N = S.Accesses.size();
  while (I < N) {
    BasicBlock *BB = S.Accesses[I]->getParent();
    Value *Current = nullptr;
    for (; I < N && S.Accesses[I]->getParent() == BB; ++I) {
      if (auto *LI = dyn_cast<LoadInst>(S.Accesses[I])) {
        if (Current) {
          LI->replaceAllUsesWith(Current);
          Replaced[LI] = Current;
        } else if (BB == Entry) {
          LI->replaceAllUsesWith(Undef);
          Replaced[LI] = Undef;
        } else {
          NeedEntryValue.push_back(LI);
        }
      } else {
        // Read the operand now: an earlier load of this block that it named
        // has been replaced already.
        Current = cast<StoreInst>(S.Accesses[I])->getValueOperand();
      }
    }
    if (Current) {
      SSA.AddAvailableValue(BB, Current);
      EntryStores |= BB == Entry;
    }
  }
  if (!EntryStores)
    SSA.AddAvailableValue(Entry, Undef);

  BasicBlock *AskedBB = nullptr;
  Value *Asked = nullptr;
  for (LoadInst *LI : NeedEntryValue) {
    if (LI->getParent() != AskedBB) {
      AskedBB = LI->getParent();
      Asked = SSA.GetValueInMiddleOfBlock(AskedBB);
    }
    // A load that is its own value on entry is in code nothing reaches.
    Value *V = Asked == LI ? Undef : Asked;
    LI->replaceAllUsesWith(V);
    Replaced[LI] = V;
  }

  // A load that was stored back to the slot can have become the value a block
  // leaves, or an operand of a new PHI node, after it was replaced.
  for (Instruction *A : S.Accesses) {
    if (!A->use_empty()) {
      Value *V = finalValue(Replaced, A);
      A->replaceAllUsesWith(V ? V : Undef);
    }
    A->eraseFromParent();
  }
  S.AI->eraseFromParent();

  for (PHINode *P : NewPHIs) {
    Detached.push_back({P, P->getParent()});
    P->removeFromParent();
  }
}

} // namespace

unsigned promoteStackSlots(Function &F) {
  if (F.empty())
    return 0;
  BasicBlock *Entry = &F.getEntryBlock();

  DenseMap<const AllocaInst *, unsigned> Index;
  std::vector<Slot> Slots;
  for (Instruction &I : *Entry)
    if (auto *AI = dyn_cast<AllocaInst>(&I))
      if (isPlainSlot(AI)) {
        Index[AI] = Slots.size();
        Slots.push_back({AI, {}});
      }
  if (Slots.empty())
    return 0;

  for (BasicBlock &BB : F)
    for (Instruction &I : BB) {
      const Value *Ptr = nullptr;
      if (auto *LI = dyn_cast<LoadInst>(&I))
        Ptr = LI->getPointerOperand();
      else if (auto *SI = dyn_cast<StoreInst>(&I))
        Ptr = SI->getPointerOperand();
      else
        continue;
      if (auto *AI = dyn_cast<AllocaInst>(Ptr)) {
        auto It = Index.find(AI);
        if (It != Index.end())
          Slots[It->second].Accesses.push_back(&I);
      }
    }

  unsigned Promoted = 0;
  std::vector<std::pair<PHINode *, BasicBlock *>> Detached;
  for (Slot &S : Slots) {
    unsigned Stores = 0, Blocks = 0;
    const BasicBlock *Last = nullptr;
    for (const Instruction *A : S.Accesses) {
      Stores += isa<StoreInst>(A);
      if (A->getParent() != Last) {
        Last = A->getParent();
        ++Blocks;
      }
    }
    if (Stores < 2 || Blocks < 2)
      continue;
    promoteSlot(S, Entry, Detached);
    ++Promoted;
  }

  for (auto &PB : Detached) {
#if LLVM_VERSION_MAJOR >= 17
    PB.first->insertInto(PB.second, PB.second->begin());
#else
    PB.first->insertBefore(&*PB.second->begin());
#endif
  }
  return Promoted;
}

SlotPromotionNewPM::Result
SlotPromotionNewPM::run(Function &F, FunctionAnalysisManager &FAM) {
  if (!promoteStackSlots(F))
    return PreservedAnalyses::all();
  PreservedAnalyses PA;
  PA.preserveSet<CFGAnalyses>();
  return PA;
}

llvm::AnalysisKey SlotPromotionNewPM::Key;
