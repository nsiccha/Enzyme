//=- SlotPromotion.h - Promote stack slots by where they are live ---------===//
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
// This file declares promoteStackSlots, which turns the stack slots of a
// function that are stored to more than once and used in more than one block
// into SSA values, at a cost per slot of the blocks in which the slot is live.
//
// A Reverse derivative holds one slot per differentiable value, one per
// recorded branch and one per value that its reverse part reads again. LLVM's
// own promotion walks, for each such slot, the blocks in which the slot is
// live and the blocks that the blocks storing to it dominate, which for a
// derivative of thousands of blocks is most of the function, for every slot.
// See SlotPromotion.cpp for what is promoted and how.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_SLOT_PROMOTION_H
#define ENZYME_SLOT_PROMOTION_H

#include <llvm/Config/llvm-config.h>

#include "PassUtils.h"
#include "llvm/IR/PassManager.h"

namespace llvm {
class DominatorTree;
class Function;
} // namespace llvm

/// Promote the stack slots of the entry block of \p F that are only loaded and
/// stored whole and are used in more than one block, unless one store of the
/// slot dominates all its loads. Every other slot is left for LLVM. Returns
/// the number of slots promoted. The control flow of \p F does not change.
unsigned promoteStackSlots(llvm::Function &F);

/// The same with the dominator tree of \p F, which stays valid.
unsigned promoteStackSlots(llvm::Function &F, llvm::DominatorTree &DT);

class SlotPromotionNewPM final : public PassParent<SlotPromotionNewPM> {
  friend PassParent<SlotPromotionNewPM>;

private:
  static llvm::AnalysisKey Key;

public:
  using Result = llvm::PreservedAnalyses;
  SlotPromotionNewPM() {}

  Result run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);

  static bool isRequired() { return true; }
};

#endif // ENZYME_SLOT_PROMOTION_H
