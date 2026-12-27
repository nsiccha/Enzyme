//===- NumberParts.h - Floating-point numbers that are copied in parts ----===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares what handles programs that copy a floating-point number
// in parts, as a loop over its bytes does. Enzyme takes each part for an
// integer, which has no derivative.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_NUMBER_PARTS_H
#define ENZYME_NUMBER_PARTS_H

#include "llvm/IR/Function.h"
#include "llvm/IR/PassManager.h"

class GradientUtils;

/// Load a number at once where F loads its parts and puts them together, and
/// store it at once where F stores all of its parts next to each other.
/// Returns whether F changed. Type analysis takes memory for integers where a
/// function loads single bytes, so this runs before it looks at a function.
bool mergeNumberParts(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);

/// Report an error where the function that gutils differentiates still puts a
/// number together from parts that it loads from differentiated memory, or
/// stores a part of a differentiated number there.
void checkNumberParts(GradientUtils *gutils);

#endif
