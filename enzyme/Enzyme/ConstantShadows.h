//===- ConstantShadows.h - Custom rules and constant arguments ------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the analysis that finds what a custom rule for reverse
// mode does with the shadow of a constant argument. Such an argument has none,
// so the rule gets the argument itself. It has to compare the two addresses to
// see that. A rule that does not would add a derivative to constant data, or
// take the data for a derivative.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_CONSTANT_SHADOWS_H
#define ENZYME_CONSTANT_SHADOWS_H

#include <string>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/PassManager.h"

/// What a custom rule does with the shadow of an argument where that is the
/// argument itself.
struct ConstantShadowUse {
  enum KindTy {
    /// Nothing that depends on whether there is a derivative.
    None,
    /// Enzyme cannot see what.
    Unknown,
    /// It takes the numbers for derivatives.
    Reads,
    /// It changes the memory.
    Writes
  };
  KindTy Kind = None;
  /// The file and line, if the program has debug information.
  std::string Where;
  /// For Unknown: the function that gets the address, if that is why. The rule
  /// itself if it is defined elsewhere.
  std::string Callee;
};

/// The functions of a custom rule: the two passes for reverse mode, and the one
/// for forward mode.
enum class RulePass { Augmented, Reverse, Forward };

/// Which arguments have a shadow written as floating-point data by the
/// augmented pass. \p FloatAt says whether there is a floating-point number at
/// a byte offset behind an argument of F, or at every offset for -1.
llvm::SmallVector<unsigned, 4>
augmentedShadowWrites(llvm::Function &F, llvm::Function &Rule, unsigned Width,
                      llvm::function_ref<bool(unsigned, int)> FloatAt,
                      llvm::FunctionAnalysisManager &FAM);

/// Find what \p Rule, the function for \p Pass of the custom rule of \p F for
/// \p Width shadows, does with the shadow of each argument of F for which \p
/// Constant is set, if all of these are constant. For the reverse pass, \p
/// Augmented is the pass before, which can keep what it found for it. The
/// result has an entry for each argument of F.
llvm::SmallVector<ConstantShadowUse, 4>
findConstantShadowUses(llvm::Function &F, llvm::Function &Rule,
                       llvm::Function *Augmented, llvm::ArrayRef<bool> Constant,
                       unsigned Width, RulePass Pass,
                       llvm::FunctionAnalysisManager &FAM);

#endif // ENZYME_CONSTANT_SHADOWS_H
