//===- RuleArguments.cpp - Arguments that custom rules may receive --------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "RuleArguments.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Metadata.h"

#include "GradientUtils.h"
#include "Utils.h"

using namespace llvm;

/// Whether a load yields the address of the storage of a Julia array, which
/// is part of the array (as in computeForwardingProperties).
static bool loadsArrayStorage(const LoadInst *load) {
  return EnzymeJuliaAddrLoad && load->getType()->isPointerTy() &&
         load->getType()->getPointerAddressSpace() == 13;
}

/// Whether a call only computes an address from its operands, such as
/// julia.gc_loaded, whose first operand is declared as not captured.
static bool isPointerArithmeticCall(const Instruction *I) {
  return isa<CallInst>(I) && isPointerArithmeticInst(I);
}

/// Whether the augmented forward pass registered for F only compares the
/// shadow of parameter idx and reads through it. The functions it calls are
/// followed, also because a rule that returns a struct in memory is registered
/// through a wrapper that returns the struct by value once it has been called.
static bool onlyLooksAtShadow(const Function &F, unsigned idx) {
  if (hasMetadata(&F, "enzyme_splitderivative"))
    return false;
  auto md = dyn_cast_or_null<MDTuple>(F.getMetadata("enzyme_augment"));
  if (!md || md->getNumOperands() != 1)
    return false;
  auto cmd = dyn_cast_or_null<ConstantAsMetadata>(md->getOperand(0));
  auto augment =
      cmd ? dyn_cast<Function>(cmd->getValue()->stripPointerCasts()) : nullptr;
  if (!augment || augment->isVarArg() || F.isVarArg())
    return false;

  // The rule takes each argument of F followed by its shadow, except one of
  // floating-point type, which has none, behind the address of a struct it
  // returns in memory.
  unsigned params =
      augment->hasStructRetAttr() && !F.hasStructRetAttr() ? 1 : 0;
  const Argument *shadow = nullptr;
  for (const Argument &arg : F.args()) {
    unsigned count = arg.getType()->isFPOrFPVectorTy() ? 1 : 2;
    if (params + count > augment->arg_size())
      return false;
    for (unsigned i = 0; i < count; i++)
      if (augment->getArg(params + i)->getType() != arg.getType())
        return false;
    if (arg.getArgNo() == idx && count == 2)
      shadow = augment->getArg(params + 1);
    params += count;
  }
  if (!shadow || params != augment->arg_size())
    return false;

  // The wrapper calls a rule without a body here, whose attributes then answer.
  // Without the wrapper they have to answer too.
  if (shadow->hasNoCaptureAttr() && isReadOnly(augment, shadow->getArgNo()))
    return true;
  if (!augment->hasExactDefinition())
    return false;

  SmallPtrSet<const Value *, 4> seen = {shadow};
  SmallVector<const Value *, 4> todo = {shadow};
  while (!todo.empty()) {
    const Value *val = todo.pop_back_val();
    for (const llvm::Use &use : val->uses()) {
      auto user = cast<Instruction>(use.getUser());
      if (isa<CmpInst>(user))
        continue;
      if (auto load = dyn_cast<LoadInst>(user)) {
        if (loadsArrayStorage(load))
          return false;
        continue;
      }
      if (isa<GetElementPtrInst>(user) || isa<BitCastInst>(user) ||
          isa<AddrSpaceCastInst>(user) || isa<PHINode>(user) ||
          isa<SelectInst>(user) || isPointerArithmeticCall(user)) {
        if (seen.insert(user).second)
          todo.push_back(user);
        continue;
      }
      auto call = dyn_cast<CallBase>(user);
      if (!call || !call->isArgOperand(&use))
        return false;
      unsigned op = call->getArgOperandNo(&use);
      if (isNoCapture(call, op) && isReadOnly(call, op))
        continue;
      auto callee = getFunctionFromCall(call);
      if (!callee || !callee->hasExactDefinition() || callee->isVarArg() ||
          op >= callee->arg_size() ||
          callee->getArg(op)->getType() != val->getType())
        return false;
      if (seen.insert(callee->getArg(op)).second)
        todo.push_back(callee->getArg(op));
    }
  }
  return true;
}

/// Whether V has a rule that applies where shadows may be made only in the
/// reverse pass. A rule for forward mode alone (enzyme_derivative) does not.
template <typename T> static bool hasReverseRule(const T *V) {
  return hasMetadata(V, "enzyme_augment") ||
         hasMetadata(V, "enzyme_gradient") ||
         hasMetadata(V, "enzyme_splitderivative");
}

/// What of an operand a rule may receive.
enum class Part { Shadow, Primal };

/// Whether the derivative of the call uses the primals of all its operands.
static bool usesAllPrimals(const CallBase &call) {
  if (!shouldDisableNoWrite(&call))
    return false;
  // Enzyme.jl gives this value of the attribute to a function without a rule,
  // so that the primals of a call to it are at hand where that call moves into
  // the reverse pass (see calleeDifferentiatedByBody). Its derivative does not
  // read them, so neither does that of a function which passes them on.
  const Function *F = getFunctionFromCall(&call);
  return !F || hasCustomRuleMetadata(&call) || hasCustomRuleMetadata(F) ||
         call.getAttributes()
             .getAttributes(AttributeList::FunctionIndex)
             .hasAttribute("enzyme_preserve_primal") ||
         !F->hasFnAttribute("enzyme_preserve_primal") ||
         F->getFnAttribute("enzyme_preserve_primal").getValueAsString() !=
             "enzymejl_shared_callee";
}

/// Whether the call itself may hand this part of operand idx to a rule. If not,
/// and it calls a function with a body, param is the parameter of that function
/// which receives the operand.
static bool reachesRule(const CallBase &call, unsigned idx, Part part,
                        const Argument *&param) {
  param = nullptr;
  const Function *F = getFunctionFromCall(&call);
  // An inactive call has no derivative.
  if (call.hasFnAttr("enzyme_inactive") ||
      (F && F->hasFnAttribute("enzyme_inactive")))
    return false;
  // The derivative of an unknown callee may call a rule.
  if (!F)
    return true;
  StringRef name = getFuncNameFromCall(&call);
  if (part == Part::Shadow ? hasReverseRule(&call) || hasReverseRule(F) ||
                                 customCallHandlers.count(name)
                           : usesAllPrimals(call))
    return true;
  if (name == "__kmpc_fork_call") {
    // The task gets the operands after it, behind two thread numbers.
    if (idx < 3)
      return false;
    F = dyn_cast<Function>(call.getArgOperand(2)->stripPointerCasts());
    if (!F)
      return true;
    idx--;
  }
  if (F->empty())
    return false;
  if (idx >= F->arg_size())
    return true;
  param = F->getArg(idx);
  return false;
}

/// Whether the function of arg itself may hand arg to a rule. If not, passed
/// gets the parameters of other functions it hands arg to.
static bool scan(const Argument *arg, Part part,
                 SmallVectorImpl<const Argument *> &passed) {
  SmallPtrSet<const Value *, 8> seen = {arg};
  SmallVector<const Value *, 8> todo = {arg};
  while (!todo.empty()) {
    const Value *val = todo.pop_back_val();
    for (const llvm::Use &use : val->uses()) {
      auto user = cast<Instruction>(use.getUser());
      if (auto call = dyn_cast<CallBase>(user)) {
        if (call->isCallee(&use))
          return true;
        // Operand bundles only keep the memory alive.
        if (!call->isArgOperand(&use))
          continue;
        unsigned op = call->getArgOperandNo(&use);
        if (!isa<IntrinsicInst>(call) && !isPointerArithmeticCall(call)) {
          const Argument *param = nullptr;
          if (reachesRule(*call, op, part, param))
            return true;
          if (param)
            passed.push_back(param);
        }
        if (!isPointerArithmeticCall(call) &&
            (isNoCapture(call, op) || call->getType()->isFPOrFPVectorTy()))
          continue;
      } else if (auto store = dyn_cast<StoreInst>(user)) {
        // Whoever loads the address may pass it to a rule.
        if (store->getValueOperand() == val)
          return true;
      } else if (auto load = dyn_cast<LoadInst>(user)) {
        if (!loadsArrayStorage(load))
          continue;
      } else if (isa<CmpInst>(user)) {
        continue;
      } else if (isa<AtomicRMWInst>(user) || isa<AtomicCmpXchgInst>(user)) {
        if (use.getOperandNo() != 0)
          return true;
        continue;
      } else if (isa<ReturnInst>(user)) {
        // The caller follows what the call returns, as below.
        continue;
      }
      // Any other result may be an address based on val.
      if (!user->getType()->isVoidTy() && seen.insert(user).second)
        todo.push_back(user);
    }
  }
  return false;
}

/// Whether a function called with the pointer as root may hand it to a rule.
static bool passesOn(const Argument *root, Part part,
                     DenseMap<const Argument *, bool> &known) {
  auto found = known.find(root);
  if (found != known.end())
    return found->second;

  // Scan every argument that root reaches, then spread a rule to the
  // arguments that lead to it.
  SmallVector<const Argument *, 4> args = {root};
  SmallPtrSet<const Argument *, 4> seen = {root};
  DenseMap<const Argument *, SmallVector<const Argument *, 1>> passedFrom;
  SmallVector<const Argument *, 4> todo;
  for (size_t i = 0; i < args.size(); i++) {
    const Argument *arg = args[i];
    SmallVector<const Argument *, 4> passed;
    if (scan(arg, part, passed)) {
      todo.push_back(arg);
      continue;
    }
    for (auto param : passed) {
      auto found = known.find(param);
      if (found != known.end()) {
        if (found->second)
          todo.push_back(arg);
        continue;
      }
      passedFrom[param].push_back(arg);
      if (seen.insert(param).second)
        args.push_back(param);
    }
  }
  for (auto arg : args)
    known[arg] = false;
  while (!todo.empty()) {
    const Argument *arg = todo.pop_back_val();
    bool &reached = known[arg];
    if (reached)
      continue;
    reached = true;
    auto from = passedFrom.find(arg);
    if (from != passedFrom.end())
      todo.append(from->second.begin(), from->second.end());
  }
  return known[root];
}

RuleArguments::Use RuleArguments::shadowUse(const CallBase &call,
                                            unsigned idx) {
  const Argument *param = nullptr;
  if (reachesRule(call, idx, Part::Shadow, param)) {
    const Function *F = getFunctionFromCall(&call);
    if (!F || hasReverseRule(&call) || idx >= F->arg_size() ||
        customCallHandlers.count(getFuncNameFromCall(&call)))
      return Use::Keeps;
    // Both passes have to agree, so the first answer stays, even if the rule
    // itself has been differentiated in between.
    auto found = looks.find(F->getArg(idx));
    if (found == looks.end())
      found = looks.insert({F->getArg(idx), onlyLooksAtShadow(*F, idx)}).first;
    return found->second ? Use::Looks : Use::Keeps;
  }
  return param && passesOn(param, Part::Shadow, shadows) ? Use::Keeps
                                                         : Use::None;
}

bool RuleArguments::usesPrimal(const CallBase &call, unsigned idx) {
  const Argument *param = nullptr;
  return reachesRule(call, idx, Part::Primal, param) ||
         (param && usesPrimal(*param));
}

bool RuleArguments::usesPrimal(const Argument &arg) {
  return passesOn(&arg, Part::Primal, primals);
}

void RuleArguments::clear() {
  looks.clear();
  shadows.clear();
  primals.clear();
}
