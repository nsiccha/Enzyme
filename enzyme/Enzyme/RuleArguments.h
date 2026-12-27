//===- RuleArguments.h - Arguments that custom rules may receive ----------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the analysis that finds which pointers handed to a call
// may reach a custom rule, in the call itself or through the functions it
// calls.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_RULE_ARGUMENTS_H
#define ENZYME_RULE_ARGUMENTS_H

#include "llvm/ADT/DenseMap.h"
#include "llvm/IR/Argument.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Module.h"

#include "Utils.h"

/// Whether a custom rule may receive a pointer that is passed to a call: the
/// call runs the rule itself, or the function it calls hands the pointer on to
/// one.
///
/// Enzyme knows what the derivative of a function it generates needs. It makes
/// the shadow of a local allocation only in the reverse pass and tells the
/// forward pass so (nowrite_shadows), and it passes an undefined address for
/// the primal of an argument that the function only writes through. A rule
/// cannot be told. It may compare the shadow with the primal in its augmented
/// forward pass, which is how a rule registered from C sees whether an argument
/// is constant, access the memory of both in either pass, or keep the addresses
/// in its tape.
///
/// An address that a call returns is not handed on by that call. Its operand
/// counts as captured, and the caller follows the returned address.
///
/// The answers are kept per argument, so each argument is scanned once.
class RuleArguments {
public:
  /// What a rule may do with a shadow in the augmented forward pass.
  enum class Use {
    /// No rule receives the shadow.
    None,
    /// The call runs a rule whose augmented forward pass only compares the
    /// address and reads through it. It cannot tell the shadow of the reverse
    /// pass from another one that holds the same zeros.
    Looks,
    /// A rule may write through the address or keep it.
    Keeps,
  };

  /// How a rule may use the shadow of operand idx of the call.
  Use shadowUse(const llvm::CallBase &call, unsigned idx);

  /// Whether a rule may use the primal of operand idx of the call, so that it
  /// has to be passed in both passes even if the called function only writes
  /// through it. The call may run the rule itself, or the called function may
  /// hand the operand on to one.
  bool usesPrimal(const llvm::CallBase &call, unsigned idx);

  /// Whether the function of arg may hand arg to a rule that uses the primal.
  bool usesPrimal(const llvm::Argument &arg);

  /// Whether a registered rule receives the primal of operand idx of the call.
  bool receivesPrimal(const llvm::CallBase &call, unsigned idx);

  /// Whether the augmented forward pass of a registered rule may keep the
  /// address of the primal of operand idx of the call, in its tape for example,
  /// instead of only using it while it runs. The memory then has to stay at
  /// that address until the reverse pass is done with it.
  bool keepsPrimal(const llvm::CallBase &call, unsigned idx);

  /// Whether a registered rule may come by the address that is used here other
  /// than as an operand of the user: from what the user returns, or from memory
  /// that the user stores it in, such as a struct or the captures of a lambda.
  bool findsPrimal(const llvm::Use &use);

  /// Whether the module has registered rules.
  bool hasRules(const llvm::Module &M);

  /// Forget all answers.
  void clear();

private:
  /// Whether the derivative of the call may run a registered rule.
  bool runsRule(const llvm::CallBase &call);

  using Answers = llvm::DenseMap<const llvm::Argument *, bool>;
  /// For the parameters of functions that have a rule: whether it only looks at
  /// the shadow.
  Answers looks;
  Answers shadows;
  Answers primals;
  /// For the parameters of functions that have a rule: whether it may keep the
  /// address of the primal.
  Answers keeps;
  Answers rulePrimals;
  Answers keptPrimals;
  llvm::DenseMap<const llvm::Function *, bool> ruleRunners;
  llvm::DenseMap<const llvm::Module *, bool> modules;
};

#endif // ENZYME_RULE_ARGUMENTS_H
