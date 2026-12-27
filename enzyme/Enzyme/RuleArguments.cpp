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
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Metadata.h"

#include "BatchedRules.h"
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

/// The augmented forward pass registered for F, or null if there is none that
/// can be looked at.
static const Function *getAugmentedRule(const Function &F) {
  // Other widths may capture either address even if the scalar rule does not.
  if (hasMetadata(&F, "enzyme_splitderivative") ||
      !ruleWidths(F, "enzyme_augment").empty())
    return nullptr;
  auto md = dyn_cast_or_null<MDTuple>(F.getMetadata("enzyme_augment"));
  if (!md || md->getNumOperands() != 1)
    return nullptr;
  auto cmd = dyn_cast_or_null<ConstantAsMetadata>(md->getOperand(0));
  return cmd ? dyn_cast<Function>(cmd->getValue()->stripPointerCasts())
             : nullptr;
}

/// The parameter of the augmented forward pass registered for F that receives
/// parameter idx of F, or its shadow. Null if it cannot be told.
static const Argument *getRuleParameter(const Function &F, unsigned idx,
                                        bool shadow) {
  const Function *augment = getAugmentedRule(F);
  if (!augment || augment->isVarArg() || F.isVarArg())
    return nullptr;

  // The rule takes each argument of F followed by its shadow, except one of
  // floating-point type, which has none, behind the address of a struct it
  // returns in memory.
  unsigned params =
      augment->hasStructRetAttr() && !F.hasStructRetAttr() ? 1 : 0;
  const Argument *res = nullptr;
  for (const Argument &arg : F.args()) {
    unsigned count = arg.getType()->isFPOrFPVectorTy() ? 1 : 2;
    if (params + count > augment->arg_size())
      return nullptr;
    for (unsigned i = 0; i < count; i++)
      if (augment->getArg(params + i)->getType() != arg.getType())
        return nullptr;
    if (arg.getArgNo() == idx && count == 2)
      res = augment->getArg(params + (shadow ? 1 : 0));
    params += count;
  }
  return params == augment->arg_size() ? res : nullptr;
}

/// Whether the augmented forward pass registered for F only compares the
/// shadow of parameter idx and reads through it. The functions it calls are
/// followed, also because a rule that returns a struct in memory is registered
/// through a wrapper that returns the struct by value once it has been called.
static bool onlyLooksAtShadow(const Function &F, unsigned idx) {
  const Argument *shadow = getRuleParameter(F, idx, /*shadow*/ true);
  if (!shadow)
    return false;
  const Function *augment = shadow->getParent();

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

/// Whether the augmented forward pass registered for F may keep the address it
/// receives for parameter idx. Comparing the address and accessing the memory
/// behind it does not keep it. The functions the rule calls are followed for
/// the reason given at onlyLooksAtShadow.
static bool keepsPrimalAddress(const Function &F, unsigned idx) {
  const Argument *primal = getRuleParameter(F, idx, /*shadow*/ false);
  if (!primal)
    return true;

  SmallPtrSet<const Value *, 4> seen = {primal};
  SmallVector<const Value *, 4> todo = {primal};
  while (!todo.empty()) {
    const Value *val = todo.pop_back_val();
    if (auto arg = dyn_cast<Argument>(val)) {
      if (arg->hasNoCaptureAttr())
        continue;
      // Every definition that the linker may pick stores the same addresses.
      const Function *F = arg->getParent();
      if (F->isDeclaration() || F->isInterposable())
        return true;
    }
    for (const llvm::Use &use : val->uses()) {
      auto user = cast<Instruction>(use.getUser());
      if (isa<CmpInst>(user) || isa<LoadInst>(user))
        continue;
      if (auto store = dyn_cast<StoreInst>(user)) {
        if (store->getValueOperand() == val)
          return true;
        continue;
      }
      if (isa<AtomicRMWInst>(user) || isa<AtomicCmpXchgInst>(user)) {
        if (use.getOperandNo() != 0)
          return true;
        continue;
      }
      if (isa<GetElementPtrInst>(user) || isa<BitCastInst>(user) ||
          isa<AddrSpaceCastInst>(user) || isa<PHINode>(user) ||
          isa<SelectInst>(user)) {
        if (seen.insert(user).second)
          todo.push_back(user);
        continue;
      }
      auto call = dyn_cast<CallBase>(user);
      if (!call || !call->isArgOperand(&use))
        return true;
      unsigned op = call->getArgOperandNo(&use);
      if (isNoCapture(call, op))
        continue;
      auto callee = getFunctionFromCall(call);
      if (!callee || callee->isVarArg() || op >= callee->arg_size() ||
          callee->getArg(op)->getType() != val->getType())
        return true;
      if (seen.insert(callee->getArg(op)).second)
        todo.push_back(callee->getArg(op));
    }
  }
  return false;
}

/// Whether V has a rule that applies where shadows may be made only in the
/// reverse pass. A rule for forward mode alone (enzyme_derivative) does not.
template <typename T> static bool hasReverseRule(const T *V) {
  return hasMetadata(V, "enzyme_augment") ||
         hasMetadata(V, "enzyme_gradient") ||
         hasMetadata(V, "enzyme_splitderivative");
}

/// What of an operand a rule may receive.
enum class Part {
  Shadow,
  Primal,
  /// The primal, by a registered rule.
  RulePrimal,
  /// The primal, by a rule whose augmented forward pass may keep its address.
  KeptPrimal,
};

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
  // The derivative of an unknown callee may call a rule. In Julia only the
  // registered call handlers do.
  if (!F)
    return (part != Part::RulePrimal && part != Part::KeptPrimal) ||
           !EnzymeJuliaAddrLoad;
  StringRef name = getFuncNameFromCall(&call);
  if (part == Part::RulePrimal || part == Part::KeptPrimal) {
    if (hasReverseRule(&call))
      return true;
    if (hasReverseRule(F))
      return part == Part::RulePrimal || keepsPrimalAddress(*F, idx);
    // What the rules of Enzyme.jl may keep are objects of Julia, which its
    // garbage collector leaves alone for as long as the tape refers to them.
    if (customCallHandlers.count(name))
      return false;
  } else if (part == Part::Shadow) {
    if (hasReverseRule(&call) || hasReverseRule(F) ||
        customCallHandlers.count(name))
      return true;
  } else if (usesAllPrimals(call)) {
    return true;
  }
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

bool RuleArguments::receivesPrimal(const CallBase &call, unsigned idx) {
  const Argument *param = nullptr;
  return reachesRule(call, idx, Part::RulePrimal, param) ||
         (param && passesOn(param, Part::RulePrimal, rulePrimals));
}

bool RuleArguments::keepsPrimal(const CallBase &call, unsigned idx) {
  const Argument *param = nullptr;
  if (reachesRule(call, idx, Part::RulePrimal, param)) {
    const Function *F = getFunctionFromCall(&call);
    if (!F || hasReverseRule(&call) || !hasReverseRule(F) ||
        idx >= F->arg_size())
      return true;
    // Both passes have to agree, as in shadowUse.
    auto found = keeps.find(F->getArg(idx));
    if (found == keeps.end())
      found = keeps.insert({F->getArg(idx), keepsPrimalAddress(*F, idx)}).first;
    return found->second;
  }
  return param && passesOn(param, Part::KeptPrimal, keptPrimals);
}

bool RuleArguments::hasRules(const Module &M) {
  auto [found, inserted] = modules.try_emplace(&M, false);
  if (!inserted)
    return found->second;
  for (const Function &F : M) {
    if (hasReverseRule(&F))
      return found->second = true;
    for (const Instruction &I : instructions(F))
      if (I.hasMetadataOtherThanDebugLoc() && isa<CallBase>(I) &&
          hasReverseRule(&I))
        return found->second = true;
  }
  return false;
}

bool RuleArguments::runsRule(const CallBase &root) {
  // The functions whose bodies are looked at, each with those that call it.
  SmallVector<const Function *, 4> functions;
  DenseMap<const Function *, SmallVector<const Function *, 1>> callers;
  SmallVector<const Function *, 4> todo;
  // Whether the call runs a rule itself. If not, its callee is looked at.
  auto visit = [&](const CallBase &call, const Function *caller) {
    if (isa<IntrinsicInst>(call) || call.hasFnAttr("enzyme_inactive"))
      return false;
    if (hasReverseRule(&call))
      return true;
    const Function *F = getFunctionFromCall(&call);
    if (F && getFuncNameFromCall(&call) == "__kmpc_fork_call")
      F = dyn_cast<Function>(call.getArgOperand(2)->stripPointerCasts());
    if (!F)
      return !EnzymeJuliaAddrLoad;
    if (F->hasFnAttribute("enzyme_inactive"))
      return false;
    if (hasReverseRule(F))
      return true;
    auto known = ruleRunners.find(F);
    if (known != ruleRunners.end())
      return known->second;
    auto [from, inserted] = callers.try_emplace(F);
    if (caller)
      from->second.push_back(caller);
    if (inserted)
      functions.push_back(F);
    return false;
  };
  if (visit(root, nullptr))
    return true;
  if (functions.empty())
    return false;
  for (size_t i = 0; i < functions.size(); i++) {
    const Function *F = functions[i];
    for (const Instruction &I : instructions(*F))
      if (auto call = dyn_cast<CallBase>(&I))
        if (visit(*call, F)) {
          todo.push_back(F);
          break;
        }
  }
  for (const Function *F : functions)
    ruleRunners[F] = false;
  while (!todo.empty()) {
    const Function *F = todo.pop_back_val();
    bool &runs = ruleRunners[F];
    if (runs)
      continue;
    runs = true;
    todo.append(callers[F].begin(), callers[F].end());
  }
  return ruleRunners[functions[0]];
}

bool RuleArguments::findsPrimal(const llvm::Use &root) {
  if (!hasRules(*cast<Instruction>(root.getUser())->getModule()))
    return false;

  // Follow the values that may be based on the address, and the objects that
  // may hold it.
  SmallPtrSet<const Value *, 8> seen;
  SmallVector<const Value *, 8> todo;
  // Whether anyone may load the address from where ptr points.
  auto isStoredTo = [&](const Value *ptr) {
    SmallVector<const Value *, 4> objects;
    getUnderlyingObjects(ptr, objects, /*LI*/ nullptr, /*MaxLookup*/ 0);
    for (const Value *object : objects) {
      if (isa<ConstantData>(object))
        continue;
      if (isa<Constant>(object))
        return true;
      if (seen.insert(object).second)
        todo.push_back(object);
    }
    return false;
  };
  // Whether the use hands the address, or an object that holds it, to a rule.
  auto leadsToRule = [&](const llvm::Use &use) {
    bool isAddress = &use == &root;
    auto user = cast<Instruction>(use.getUser());
    if (isa<CmpInst>(user))
      return false;
    if (auto store = dyn_cast<StoreInst>(user))
      return use.getOperandNo() == 0 && isStoredTo(store->getPointerOperand());
    if (auto copy = dyn_cast<MemTransferInst>(user))
      return !isAddress && use.getOperandNo() == 1 &&
             isStoredTo(copy->getRawDest());
    if (isAddress && isa<LoadInst>(user))
      return false;
    auto call = dyn_cast<CallBase>(user);
    if (call && !isa<IntrinsicInst>(call) && call->isArgOperand(&use)) {
      // receivesPrimal tells what the function does with the address itself.
      if (!isAddress && runsRule(*call))
        return true;
      if (isNoCapture(call, call->getArgOperandNo(&use)))
        return false;
      // The function may store the address where another one finds it.
      if (!call->onlyReadsMemory()) {
        if (!call->onlyAccessesArgMemory() &&
            !call->onlyAccessesInaccessibleMemOrArgMem())
          return true;
        for (const Value *arg : call->args())
          if (arg != use.get() && arg->getType()->isPointerTy() &&
              isStoredTo(arg))
            return true;
      }
    }
    Type *type = user->getType();
    if (!type->isVoidTy() && !type->isFPOrFPVectorTy() &&
        seen.insert(user).second)
      todo.push_back(user);
    return false;
  };
  if (leadsToRule(root))
    return true;
  while (!todo.empty())
    for (const llvm::Use &use : todo.pop_back_val()->uses())
      if (leadsToRule(use))
        return true;
  return false;
}

void RuleArguments::clear() {
  looks.clear();
  shadows.clear();
  primals.clear();
  keeps.clear();
  rulePrimals.clear();
  keptPrimals.clear();
  ruleRunners.clear();
  modules.clear();
}
