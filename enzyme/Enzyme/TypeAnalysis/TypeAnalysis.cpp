//===- TypeAnalysis.cpp - Implementation of Type Analysis   ------------===//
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
// This file contains the implementation of Type Analysis, a utility for
// computing the underlying data type of LLVM values.
//
//===----------------------------------------------------------------------===//
#include <cstdint>
#include <deque>
#include <limits>
#include <optional>

#include <llvm/Config/llvm-config.h>

#include "llvm/Demangle/Demangle.h"
#include "llvm/Demangle/ItaniumDemangle.h"

#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/ModuleSlotTracker.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Value.h"

#include "llvm/ProfileData/InstrProf.h"

#include "llvm/IR/InstIterator.h"

#include "llvm/Support/CommandLine.h"
#include "llvm/Support/KnownBits.h"
#include "llvm/Support/TimeProfiler.h"
#include "llvm/Support/raw_ostream.h"

#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"

#include "llvm/IR/InlineAsm.h"

#include "../EnzymeLogic.h"
#include "../FlangRuntime.h"
#include "../Utils.h"
#include "TypeAnalysis.h"

#include "../FunctionUtils.h"
#include "../LibraryFuncs.h"

#include "TBAA.h"

#include <math.h>

#if LLVM_VERSION_MAJOR >= 14
#define getAttribute getAttributeAtIndex
#define hasAttribute hasAttributeAtIndex
#define addAttribute addAttributeAtIndex
#endif

using namespace llvm;

extern "C" {
/// Maximum offset for type trees to keep
llvm::cl::opt<int> MaxIntOffset("enzyme-max-int-offset", cl::init(100),
                                cl::Hidden,
                                cl::desc("Maximum type tree offset"));

llvm::cl::opt<unsigned> EnzymeMaxTypeDepth("enzyme-max-type-depth", cl::init(6),
                                           cl::Hidden,
                                           cl::desc("Maximum type tree depth"));

llvm::cl::opt<bool> EnzymePrintType("enzyme-print-type", cl::init(false),
                                    cl::Hidden,
                                    cl::desc("Print type analysis algorithm"));

llvm::cl::opt<bool> RustTypeRules("enzyme-rust-type", cl::init(false),
                                  cl::Hidden,
                                  cl::desc("Enable rust-specific type rules"));

llvm::cl::opt<bool> EnzymeStrictAliasing(
    "enzyme-strict-aliasing", cl::init(true), cl::Hidden,
    cl::desc("Assume strict aliasing of types / type stability"));

llvm::cl::opt<bool> EnzymeDeclaredPointeeTypes(
    "enzyme-declared-pointee-types", cl::init(true), cl::Hidden,
    cl::desc("Type a memory copy that nothing else types from the pointee "
             "type its pointers were declared with (pointer TBAA)"));

llvm::cl::opt<bool> EnzymePaddingLoads(
    "enzyme-padding-loads", cl::init(true), cl::Hidden,
    cl::desc("Type an integer load that nothing else types as Anything when "
             "every byte it reads is padding in the declared type of the "
             "stack object it reads (an alloca, a byval argument, or a stack "
             "slot moved to the heap)"));

llvm::cl::opt<bool> EnzymeTypeAnalysisRetry(
    "enzyme-type-analysis-retry", cl::init(true), cl::Hidden,
    cl::desc("After a type conflict, analyze again keeping in memory only "
             "the kind of each stored byte, not what a pointer stored there "
             "points to (and then also for loads)"));
}

const llvm::StringMap<llvm::Intrinsic::ID> LIBM_FUNCTIONS = {
    {"sinc", Intrinsic::not_intrinsic},
    {"sincn", Intrinsic::not_intrinsic},
    {"cos", Intrinsic::cos},
    {"sin", Intrinsic::sin},
    {"cospi", Intrinsic::not_intrinsic},
    {"sinpi", Intrinsic::not_intrinsic},
#if LLVM_VERSION_MAJOR >= 19
    {"tan", Intrinsic::tan},
    {"acos", Intrinsic::acos},
#else
    {"tan", Intrinsic::not_intrinsic},
    {"acos", Intrinsic::not_intrinsic},
#endif
    {"__nv_frcp_rd", Intrinsic::not_intrinsic},
    {"__nv_frcp_rn", Intrinsic::not_intrinsic},
    {"__nv_frcp_ru", Intrinsic::not_intrinsic},
    {"__nv_frcp_rz", Intrinsic::not_intrinsic},
    {"__nv_drcp_rd", Intrinsic::not_intrinsic},
    {"__nv_drcp_rn", Intrinsic::not_intrinsic},
    {"__nv_drcp_ru", Intrinsic::not_intrinsic},
    {"__nv_drcp_rz", Intrinsic::not_intrinsic},
#if LLVM_VERSION_MAJOR >= 19
    {"asin", Intrinsic::asin},
#else
    {"asin", Intrinsic::not_intrinsic},
#endif
    {"__nv_asin", Intrinsic::not_intrinsic},
#if LLVM_VERSION_MAJOR >= 19
    {"atan", Intrinsic::atan},
#else
    {"atan", Intrinsic::not_intrinsic},
#endif
    {"atan2", Intrinsic::not_intrinsic},
    {"__nv_atan2", Intrinsic::not_intrinsic},
#if LLVM_VERSION_MAJOR >= 19
    {"cosh", Intrinsic::cosh},
    {"sinh", Intrinsic::sinh},
    {"tanh", Intrinsic::tanh},
#else
    {"cosh", Intrinsic::not_intrinsic},
    {"sinh", Intrinsic::not_intrinsic},
    {"tanh", Intrinsic::not_intrinsic},
#endif
    {"acosh", Intrinsic::not_intrinsic},
    {"asinh", Intrinsic::not_intrinsic},
    {"atanh", Intrinsic::not_intrinsic},
    {"exp", Intrinsic::exp},
    {"exp2", Intrinsic::exp2},
#if LLVM_VERSION_MAJOR >= 18
    {"exp10", Intrinsic::exp10},
#else
    {"exp10", Intrinsic::not_intrinsic},
#endif
    {"log", Intrinsic::log},
    {"log10", Intrinsic::log10},
    {"expm1", Intrinsic::not_intrinsic},
    {"log1p", Intrinsic::not_intrinsic},
    {"log2", Intrinsic::log2},
    {"logb", Intrinsic::not_intrinsic},
    {"pow", Intrinsic::pow},
    {"sqrt", Intrinsic::sqrt},
    {"rsqrt", Intrinsic::not_intrinsic},
    {"cbrt", Intrinsic::not_intrinsic},
    {"rcbrt", Intrinsic::not_intrinsic},
    {"hypot", Intrinsic::not_intrinsic},

    {"__mulsc3", Intrinsic::not_intrinsic},
    {"__muldc3", Intrinsic::not_intrinsic},
    {"__multc3", Intrinsic::not_intrinsic},
    {"__mulxc3", Intrinsic::not_intrinsic},

    {"__divsc3", Intrinsic::not_intrinsic},
    {"__divdc3", Intrinsic::not_intrinsic},
    {"__divtc3", Intrinsic::not_intrinsic},
    {"__divxc3", Intrinsic::not_intrinsic},

    {"Faddeeva_erf", Intrinsic::not_intrinsic},
    {"Faddeeva_erfc", Intrinsic::not_intrinsic},
    {"Faddeeva_erfcx", Intrinsic::not_intrinsic},
    {"Faddeeva_erfi", Intrinsic::not_intrinsic},
    {"Faddeeva_dawson", Intrinsic::not_intrinsic},
    {"Faddeeva_erf_re", Intrinsic::not_intrinsic},
    {"Faddeeva_erfc_re", Intrinsic::not_intrinsic},
    {"Faddeeva_erfcx_re", Intrinsic::not_intrinsic},
    {"Faddeeva_erfi_re", Intrinsic::not_intrinsic},
    {"Faddeeva_dawson_re", Intrinsic::not_intrinsic},
    {"erf", Intrinsic::not_intrinsic},
    {"erfi", Intrinsic::not_intrinsic},
    {"erfc", Intrinsic::not_intrinsic},
    {"erfcx", Intrinsic::not_intrinsic},
    {"erfinv", Intrinsic::not_intrinsic},
    {"erfcinv", Intrinsic::not_intrinsic},
    {"normcdf", Intrinsic::not_intrinsic},
    {"normcdfinv", Intrinsic::not_intrinsic},
    {"ncdf", Intrinsic::not_intrinsic},
    {"ncdfinv", Intrinsic::not_intrinsic},

    {"__fd_sincos_1", Intrinsic::not_intrinsic},
    {"sincospi", Intrinsic::not_intrinsic},
    {"cmplx_inv", Intrinsic::not_intrinsic},

    // bessel functions
    {"j0", Intrinsic::not_intrinsic},
    {"j1", Intrinsic::not_intrinsic},
    {"jn", Intrinsic::not_intrinsic},
    {"y0", Intrinsic::not_intrinsic},
    {"y1", Intrinsic::not_intrinsic},
    {"yn", Intrinsic::not_intrinsic},
    {"tgamma", Intrinsic::not_intrinsic},
    {"lgamma", Intrinsic::not_intrinsic},
    {"logabsgamma", Intrinsic::not_intrinsic},
    {"ceil", Intrinsic::ceil},
    {"__nv_ceil", Intrinsic::ceil},
    {"floor", Intrinsic::floor},
    {"fmod", Intrinsic::not_intrinsic},
    {"trunc", Intrinsic::trunc},
    {"round", Intrinsic::round},
    {"rint", Intrinsic::rint},
    {"nearbyint", Intrinsic::nearbyint},
    {"remainder", Intrinsic::not_intrinsic},
    {"copysign", Intrinsic::copysign},
    {"nextafter", Intrinsic::not_intrinsic},
    {"nexttoward", Intrinsic::not_intrinsic},
    {"fdim", Intrinsic::not_intrinsic},
    {"fmax", Intrinsic::maxnum},
    {"fmin", Intrinsic::minnum},
    {"fabs", Intrinsic::fabs},
    {"fma", Intrinsic::fma},
    {"ilogb", Intrinsic::not_intrinsic},
    {"scalbn", Intrinsic::not_intrinsic},
    {"scalbln", Intrinsic::not_intrinsic},
    {"powi", Intrinsic::powi},
    {"cabs", Intrinsic::not_intrinsic},
    {"ldexp", Intrinsic::not_intrinsic},
    {"fmod", Intrinsic::not_intrinsic},
    {"finite", Intrinsic::not_intrinsic},
    {"isinf", Intrinsic::not_intrinsic},
    {"isnan", Intrinsic::not_intrinsic},
    {"lround", Intrinsic::lround},
    {"llround", Intrinsic::llround},
    {"lrint", Intrinsic::lrint},
    {"llrint", Intrinsic::llrint}};

static bool isItaniumEncoding(StringRef S) {
  // Itanium encoding requires 1 or 3 leading underscores, followed by 'Z'.
  return startsWith(S, "_Z") || startsWith(S, "___Z");
}

bool dontAnalyze(StringRef str) {
  if (isItaniumEncoding(str)) {
    if (str.empty())
      return false;

    ItaniumPartialDemangler Parser;
    char *data = (char *)malloc(str.size() + 1);
    memcpy(data, str.data(), str.size());
    data[str.size()] = 0;
    bool hasError = Parser.partialDemangle(data);
    if (hasError) {
      free(data);
      return false;
    }

    // auto basename = Parser.getFunctionBaseName(0, 0);
    // auto base = Parser.getFunctionDeclContextName(0, 0);
    // auto fn = Parser.getFunctionName(0, 0);
    // llvm::errs() << " err: " << base << " - " << basename << " fn - " << fn
    //              << "\n";
    free(data);
  }
  return false;
}

TypeAnalyzer::TypeAnalyzer(const FnTypeInfo &fn, TypeAnalysis &TA,
                           uint8_t direction)
    : MST(EnzymePrintType ? new ModuleSlotTracker(fn.Function->getParent())
                          : nullptr),
      notForAnalysis(getGuaranteedUnreachable(fn.Function)), intseen(),
      fntypeinfo(fn), interprocedural(TA), direction(direction), Invalid(false),
      PHIRecur(nullptr),
      TLI(TA.Logic.PPC.FAM.getResult<TargetLibraryAnalysis>(*fn.Function)),
      DT(TA.Logic.PPC.FAM.getResult<DominatorTreeAnalysis>(*fn.Function)),
      PDT(TA.Logic.PPC.FAM.getResult<PostDominatorTreeAnalysis>(*fn.Function)),
      LI(TA.Logic.PPC.FAM.getResult<LoopAnalysis>(*fn.Function)),
      SE(TA.Logic.PPC.FAM.getResult<ScalarEvolutionAnalysis>(*fn.Function)) {

  assert(fntypeinfo.KnownValues.size() ==
         fntypeinfo.Function->getFunctionType()->getNumParams());

  // Add all instructions in the function
  for (BasicBlock &BB : *fntypeinfo.Function) {
    if (notForAnalysis.count(&BB))
      continue;
    for (Instruction &I : BB) {
      workList.insert(&I);
    }
  }
  // Add all operands referenced in the function
  // This is done to investigate any referenced globals/etc
  for (BasicBlock &BB : *fntypeinfo.Function) {
    for (Instruction &I : BB) {
      for (auto &Op : I.operands()) {
        addToWorkList(Op);
      }
    }
  }
}

TypeAnalyzer::TypeAnalyzer(
    const FnTypeInfo &fn, TypeAnalysis &TA,
    const llvm::SmallPtrSetImpl<llvm::BasicBlock *> &notForAnalysis,
    const TypeAnalyzer &Prev, uint8_t direction, llvm::PHINode *PHIRecur)
    : MST(Prev.MST),
      notForAnalysis(notForAnalysis.begin(), notForAnalysis.end()), intseen(),
      fntypeinfo(fn), interprocedural(TA), direction(direction), Invalid(false),
      PHIRecur(PHIRecur), TLI(Prev.TLI), DT(Prev.DT), PDT(Prev.PDT),
      LI(Prev.LI), SE(Prev.SE) {
  assert(fntypeinfo.KnownValues.size() ==
         fntypeinfo.Function->getFunctionType()->getNumParams());
}

static SmallPtrSet<BasicBlock *, 1>
findLoopIndices(llvm::Value *val, LoopInfo &LI, DominatorTree &DT,
                SmallPtrSet<PHINode *, 1> &seen) {
  if (isa<Constant>(val))
    return {};
  if (auto CI = dyn_cast<CastInst>(val))
    return findLoopIndices(CI->getOperand(0), LI, DT, seen);
  if (auto CI = dyn_cast<UnaryOperator>(val))
    return findLoopIndices(CI->getOperand(0), LI, DT, seen);
  if (auto bo = dyn_cast<BinaryOperator>(val)) {
    auto inset0 = findLoopIndices(bo->getOperand(0), LI, DT, seen);
    auto inset1 = findLoopIndices(bo->getOperand(1), LI, DT, seen);
    inset0.insert(inset1.begin(), inset1.end());
    return inset0;
  }
  if (auto LDI = dyn_cast<LoadInst>(val)) {
    if (auto AI = dyn_cast<AllocaInst>(LDI->getPointerOperand())) {
      StoreInst *SI = nullptr;
      bool failed = false;
      for (auto u : AI->users()) {
        if (auto SIu = dyn_cast<StoreInst>(u)) {
          if (SI && SIu->getValueOperand() == AI) {
            failed = true;
            break;
          }
          SI = SIu;
        } else if (!isa<LoadInst>(u)) {
          if (!cast<Instruction>(u)->mayReadOrWriteMemory() &&
              cast<Instruction>(u)->use_empty())
            continue;
          if (auto CI = dyn_cast<CallBase>(u)) {
            if (auto F = CI->getCalledFunction()) {
              auto funcName = F->getName();
              if (funcName == "__kmpc_for_static_init_4" ||
                  funcName == "__kmpc_for_static_init_4u" ||
                  funcName == "__kmpc_for_static_init_8" ||
                  funcName == "__kmpc_for_static_init_8u") {
                continue;
              }
            }
          }
          failed = true;
          break;
        }
      }
      if (SI && !failed && DT.dominates(SI, LDI)) {
        return findLoopIndices(SI->getValueOperand(), LI, DT, seen);
      }
    }
  }
  if (auto pn = dyn_cast<PHINode>(val)) {
    auto L = LI.getLoopFor(pn->getParent());
    if (L && L->getHeader() == pn->getParent())
      return {pn->getParent()};
    if (seen.contains(pn))
      return {};
    SmallPtrSet<BasicBlock *, 1> ops;
    seen.insert(pn);
    for (unsigned i = 0; i < pn->getNumIncomingValues(); ++i) {
      auto a = pn->getIncomingValue(i);
      auto seti = findLoopIndices(a, LI, DT, seen);
      ops.insert(seti.begin(), seti.end());
    }
    return ops;
  }
  return {};
}

std::set<int64_t>
FnTypeInfo::knownIntegralValues(llvm::Value *val, const DominatorTree &DT,
                                std::map<Value *, std::set<int64_t>> &intseen,
                                ScalarEvolution &SE) const {
  if (auto constant = dyn_cast<ConstantInt>(val)) {
#if LLVM_VERSION_MAJOR > 14
    if (constant->getValue().getSignificantBits() > 64)
      return {};
#else
    if (constant->getValue().getMinSignedBits() > 64)
      return {};
#endif
    return {constant->getSExtValue()};
  }

  if (isa<ConstantPointerNull>(val)) {
    return {0};
  }

  assert(KnownValues.size() == Function->getFunctionType()->getNumParams());

  if (auto arg = dyn_cast<llvm::Argument>(val)) {
    auto found = KnownValues.find(arg);
    if (found == KnownValues.end()) {
      for (const auto &pair : KnownValues) {
        llvm::errs() << " KnownValues[" << *pair.first << "] - "
                     << pair.first->getParent()->getName() << "\n";
      }
      llvm::errs() << " arg: " << *arg << " - " << arg->getParent()->getName()
                   << "\n";
    }
    assert(found != KnownValues.end());
    return found->second;
  }

  if (intseen.find(val) != intseen.end())
    return intseen[val];
  intseen[val] = {};

  if (auto ci = dyn_cast<CastInst>(val)) {
    intseen[val] = knownIntegralValues(ci->getOperand(0), DT, intseen, SE);
  }

  auto insert = [&](int64_t v) {
    if (intseen[val].size() == 0) {
      intseen[val].insert(v);
    } else {
      if (intseen[val].size() == 1) {
        if (abs(*intseen[val].begin()) > MaxIntOffset) {
          if (abs(*intseen[val].begin()) > abs(v)) {
            intseen[val].clear();
            intseen[val].insert(v);
          } else {
            return;
          }
        } else {
          if (abs(v) > MaxIntOffset) {
            return;
          } else {
            intseen[val].insert(v);
          }
        }
      } else {
        if (abs(v) > MaxIntOffset) {
          return;
        } else {
          intseen[val].insert(v);
        }
      }
    }
  };
  if (auto II = dyn_cast<IntrinsicInst>(val)) {
    switch (II->getIntrinsicID()) {
#if LLVM_VERSION_MAJOR >= 12
    case Intrinsic::abs:
      for (auto val :
           knownIntegralValues(II->getArgOperand(0), DT, intseen, SE))
        insert(abs(val));
      break;
#endif
    case Intrinsic::nvvm_read_ptx_sreg_tid_x:
    case Intrinsic::nvvm_read_ptx_sreg_tid_y:
    case Intrinsic::nvvm_read_ptx_sreg_tid_z:
    case Intrinsic::nvvm_read_ptx_sreg_ctaid_x:
    case Intrinsic::nvvm_read_ptx_sreg_ctaid_y:
    case Intrinsic::nvvm_read_ptx_sreg_ctaid_z:
    case Intrinsic::amdgcn_workitem_id_x:
    case Intrinsic::amdgcn_workitem_id_y:
    case Intrinsic::amdgcn_workitem_id_z:
      insert(0);
      break;
    default:
      break;
    }
  }
  if (auto LI = dyn_cast<LoadInst>(val)) {
    if (auto AI = dyn_cast<AllocaInst>(LI->getPointerOperand())) {
      StoreInst *SI = nullptr;
      bool failed = false;
      for (auto u : AI->users()) {
        if (auto SIu = dyn_cast<StoreInst>(u)) {
          if (SI && SIu->getValueOperand() == AI) {
            failed = true;
            break;
          }
          SI = SIu;
        } else if (!isa<LoadInst>(u)) {
          if (!cast<Instruction>(u)->mayReadOrWriteMemory() &&
              cast<Instruction>(u)->use_empty())
            continue;
          if (auto CI = dyn_cast<CallBase>(u)) {
            if (auto F = CI->getCalledFunction()) {
              auto funcName = F->getName();
              if (funcName == "__kmpc_for_static_init_4" ||
                  funcName == "__kmpc_for_static_init_4u" ||
                  funcName == "__kmpc_for_static_init_8" ||
                  funcName == "__kmpc_for_static_init_8u") {
                continue;
              }
            }
          }
          failed = true;
          break;
        }
      }
      if (SI && !failed && DT.dominates(SI, LI)) {
        for (auto val :
             knownIntegralValues(SI->getValueOperand(), DT, intseen, SE)) {
          insert(val);
        }
      }
    }
  }
  if (auto pn = dyn_cast<PHINode>(val)) {
    if (SE.isSCEVable(pn->getType()))
      if (auto S = dyn_cast<SCEVAddRecExpr>(SE.getSCEV(pn))) {
        if (auto StartC = dyn_cast<SCEVConstant>(S->getStart())) {
          auto L = S->getLoop();
          auto BE = SE.getBackedgeTakenCount(L);
          if (BE != SE.getCouldNotCompute()) {
            if (auto Iters = dyn_cast<SCEVConstant>(BE)) {
              uint64_t ival = Iters->getAPInt().getZExtValue();
              // If strict aliasing and the loop header does not dominate all
              // blocks at low optimization levels the last "iteration" will
              // actually exit leading to one extra backedge that would be wise
              // to ignore.
              if (EnzymeStrictAliasing) {
                bool rotated = false;
                BasicBlock *Latch = L->getLoopLatch();
                rotated = Latch && L->isLoopExiting(Latch);
                if (!rotated) {
                  if (ival > 0)
                    ival--;
                }
              }

              uint64_t istart = 0;

              if (S->isAffine()) {
                if (auto StepC = dyn_cast<SCEVConstant>(S->getOperand(1))) {
                  APInt StartI = StartC->getAPInt();
                  APInt A = StepC->getAPInt();

                  if (A.sle(-1)) {
                    A = -A;
                    StartI = -StartI;
                  }

                  if (A.sge(1)) {
                    if (StartI.sge(MaxIntOffset)) {
                      ival = std::min(ival, (uint64_t)0);
                    } else {
                      ival = std::min(
                          ival,
                          (MaxIntOffset - StartI + A).udiv(A).getZExtValue());
                    }

                    if (StartI.slt(-MaxIntOffset)) {
                      istart = std::max(
                          istart,
                          (-MaxIntOffset - StartI).udiv(A).getZExtValue());
                    }

                  } else {
                    ival = std::min(ival, (uint64_t)0);
                  }
                } else {
                  ival = std::min(ival, (uint64_t)0);
                }
              }

              for (uint64_t i = istart; i <= ival; i++) {
                if (auto Val = dyn_cast<SCEVConstant>(S->evaluateAtIteration(
                        SE.getConstant(Iters->getType(), i, /*signed*/ false),
                        SE))) {
                  if (Val->getAPInt().getSignificantBits() <= 64)
                    insert(Val->getAPInt().getSExtValue());
                }
              }
              return intseen[val];
            }
          }
        }
      }

    for (unsigned i = 0; i < pn->getNumIncomingValues(); ++i) {
      auto a = pn->getIncomingValue(i);
      auto b = pn->getIncomingBlock(i);

      // do not consider loop incoming edges
      if (pn->getParent() == b || DT.dominates(pn, b)) {
        continue;
      }

      auto inset = knownIntegralValues(a, DT, intseen, SE);

      // TODO this here is not fully justified yet
      for (auto pval : inset) {
        if (pval < 20 && pval > -20) {
          insert(pval);
        }
      }

      // if we are an iteration variable, suppose that it could be zero in that
      // range
      // TODO: could actually check the range intercepts 0
      if (auto bo = dyn_cast<BinaryOperator>(a)) {
        if (bo->getOperand(0) == pn || bo->getOperand(1) == pn) {
          if (bo->getOpcode() == BinaryOperator::Add ||
              bo->getOpcode() == BinaryOperator::Sub) {
            insert(0);
          }
        }
      }
    }
    return intseen[val];
  }

  if (auto bo = dyn_cast<BinaryOperator>(val)) {
    auto inset0 = knownIntegralValues(bo->getOperand(0), DT, intseen, SE);
    auto inset1 = knownIntegralValues(bo->getOperand(1), DT, intseen, SE);
    if (bo->getOpcode() == BinaryOperator::Mul) {

      if (inset0.size() == 1 || inset1.size() == 1) {
        for (auto val0 : inset0) {
          for (auto val1 : inset1) {

            insert(val0 * val1);
          }
        }
      }
      if (inset0.count(0) || inset1.count(0)) {
        intseen[val].insert(0);
      }
    }

    if (bo->getOpcode() == BinaryOperator::Add) {
      if (inset0.size() == 1 || inset1.size() == 1) {
        for (auto val0 : inset0) {
          for (auto val1 : inset1) {
            insert(val0 + val1);
          }
        }
      }
    }
    if (bo->getOpcode() == BinaryOperator::Sub) {
      if (inset0.size() == 1 || inset1.size() == 1) {
        for (auto val0 : inset0) {
          for (auto val1 : inset1) {
            insert(val0 - val1);
          }
        }
      }
    }

    if (bo->getOpcode() == BinaryOperator::SDiv) {
      if (inset0.size() == 1 || inset1.size() == 1) {
        for (auto val0 : inset0) {
          for (auto val1 : inset1) {
            if (val1 != 0 &&
                !(val0 == std::numeric_limits<int64_t>::min() && val1 == -1))
              insert(val0 / val1);
          }
        }
      }
    }

    // Strength reduction rewrites `4 * i + 2` as `(i << 2) | 2`, so index
    // arithmetic feeding a getelementptr frequently arrives as a bitwise
    // or/and/xor of known constants.
    if (bo->getOpcode() == BinaryOperator::Or) {
      if (inset0.size() == 1 || inset1.size() == 1) {
        for (auto val0 : inset0) {
          for (auto val1 : inset1) {
            insert(val0 | val1);
          }
        }
      }
    }

    if (bo->getOpcode() == BinaryOperator::And) {
      if (inset0.size() == 1 || inset1.size() == 1) {
        for (auto val0 : inset0) {
          for (auto val1 : inset1) {
            insert(val0 & val1);
          }
        }
      }
    }

    if (bo->getOpcode() == BinaryOperator::Xor) {
      if (inset0.size() == 1 || inset1.size() == 1) {
        for (auto val0 : inset0) {
          for (auto val1 : inset1) {
            insert(val0 ^ val1);
          }
        }
      }
    }

    if (bo->getOpcode() == BinaryOperator::Shl) {
      if (inset0.size() == 1 || inset1.size() == 1) {
        for (auto val0 : inset0) {
          for (auto val1 : inset1) {
            insert(val0 << val1);
          }
        }
      }
    }

    // TODO note C++ doesnt guarantee behavior of >> being arithmetic or logical
    //     and should replace with llvm apint internal
    if (bo->getOpcode() == BinaryOperator::AShr ||
        bo->getOpcode() == BinaryOperator::LShr) {
      if (inset0.size() == 1 || inset1.size() == 1) {
        for (auto val0 : inset0) {
          for (auto val1 : inset1) {
            insert(val0 >> val1);
          }
        }
      }
    }
  }

  return intseen[val];
}

/// Return true when Range is a non-empty subset of [1, 4096] or [-4096, -2],
/// matching the small-integer constant rule in getConstantAnalysis.
static bool isSmallIntegerConstantRange(const ConstantRange &Range) {
  if (Range.isEmptySet() || Range.isFullSet())
    return false;
  unsigned BW = Range.getBitWidth();
  if (BW < 16)
    return true;
  ConstantRange PosRange(APInt(BW, 1), APInt(BW, 4097));
  if (PosRange.contains(Range))
    return true;
  ConstantRange NegRange(APInt(BW, -4096, /*isSigned=*/true),
                         APInt(BW, -1, /*isSigned=*/true));
  return NegRange.contains(Range);
}

static bool hasSmallIntegerRange(Value *Val, ScalarEvolution &SE) {
  auto *IT = dyn_cast<IntegerType>(Val->getType());
  if (!IT || IT->getBitWidth() < 16 || !SE.isSCEVable(IT))
    return false;
  const SCEV *S = SE.getSCEV(Val);
  return isSmallIntegerConstantRange(SE.getSignedRange(S)) ||
         isSmallIntegerConstantRange(SE.getUnsignedRange(S));
}

/// Given a constant value, deduce any type information applicable
void getConstantAnalysis(Constant *Val, TypeAnalyzer &TA,
                         ValueTypes &analysis) {
  auto found = analysis.find(Val);
  if (found != analysis.end())
    return;

  auto &DL = TA.fntypeinfo.Function->getParent()->getDataLayout();

  // Undefined value is an anything everywhere
  if (isa<UndefValue>(Val) || isa<ConstantAggregateZero>(Val)) {
    analysis[Val].insert({-1}, BaseType::Anything);
    return;
  }

  // Null pointer is a pointer to anything, everywhere
  if (isa<ConstantPointerNull>(Val)) {
    TypeTree &Result = analysis[Val];
    Result.insert({-1}, BaseType::Pointer);
    Result.insert({-1, -1}, BaseType::Anything);
    return;
  }

  // Known pointers are pointers at offset 0
  if (isa<Function>(Val) || isa<BlockAddress>(Val)) {
    analysis[Val].insert({-1}, BaseType::Pointer);
    return;
  }

  // Any constants == 0 are considered Anything
  // other floats are assumed to be that type
  if (auto FP = dyn_cast<ConstantFP>(Val)) {
    if (FP->isExactlyValue(0.0)) {
      analysis[Val].insert({-1}, BaseType::Anything);
      return;
    }
    analysis[Val].insert({-1}, ConcreteType(FP->getType()->getScalarType()));
    return;
  }

  if (auto ci = dyn_cast<ConstantInt>(Val)) {
    // Constants in range [1, 4096] are assumed to be integral since
    // any float or pointers they may represent are ill-formed
    if (!ci->isNegative() && ci->getLimitedValue() >= 1 &&
        ci->getLimitedValue() <= 4096) {
      analysis[Val].insert({-1}, BaseType::Integer);
      return;
    }

    // Constants explicitly marked as negative that aren't -1 are considered
    // integral if >= -4096
    if (ci->isNegative() && !ci->isMinusOne() && ci->getValue().sge(-4096)) {
      analysis[Val].insert({-1}, BaseType::Integer);
      return;
    }

    // Values of size < 16 (half size) are considered integral
    // since they cannot possibly represent a float or pointer
    if (cast<IntegerType>(ci->getType())->getBitWidth() < 16) {
      analysis[Val].insert({-1}, BaseType::Integer);
      return;
    }
    // All other constant-ints could be any type
    analysis[Val].insert({-1}, BaseType::Anything);
    return;
  }

  // Type of an aggregate is the aggregation of
  // the subtypes
  if (auto CA = dyn_cast<ConstantAggregate>(Val)) {
    TypeTree &Result = analysis[Val];
    for (unsigned i = 0, size = CA->getNumOperands(); i < size; ++i) {
      assert(TA.fntypeinfo.Function);
      auto Op = CA->getOperand(i);
      // TODO check this for i1 constant aggregates packing/etc
      auto ObjSize = (TA.fntypeinfo.Function->getParent()
                          ->getDataLayout()
                          .getTypeSizeInBits(Op->getType()) +
                      7) /
                     8;

      int Off = (int)getAggregateElementOffset(DL, Val->getType(), i);
      if (auto VT = dyn_cast<VectorType>(Val->getType()))
        if (VT->getElementType()->isIntegerTy(1))
          Off = i / 8;

      getConstantAnalysis(Op, TA, analysis);
      auto mid = analysis[Op];
      if (TA.fntypeinfo.Function->getParent()
              ->getDataLayout()
              .getTypeSizeInBits(CA->getType()) >= 16) {
        mid.ReplaceIntWithAnything();
      }

      Result |= mid.ShiftIndices(DL, /*init offset*/ 0,
                                 /*maxSize*/ ObjSize,
                                 /*addOffset*/ Off);
    }
    Result.CanonicalizeInPlace(
        (TA.fntypeinfo.Function->getParent()->getDataLayout().getTypeSizeInBits(
             CA->getType()) +
         7) /
            8,
        DL);
    return;
  }

  // Type of an sequence is the aggregation of
  // the subtypes
  if (auto CD = dyn_cast<ConstantDataSequential>(Val)) {
    TypeTree &Result = analysis[Val];
    for (unsigned i = 0, size = CD->getNumElements(); i < size; ++i) {
      assert(TA.fntypeinfo.Function);
      auto Op = CD->getElementAsConstant(i);
      // TODO check this for i1 constant aggregates packing/etc
      auto ObjSize = (TA.fntypeinfo.Function->getParent()
                          ->getDataLayout()
                          .getTypeSizeInBits(Op->getType()) +
                      7) /
                     8;

      int Off = (int)getAggregateElementOffset(DL, Val->getType(), i);

      getConstantAnalysis(Op, TA, analysis);
      auto mid = analysis[Op];
      if (TA.fntypeinfo.Function->getParent()
              ->getDataLayout()
              .getTypeSizeInBits(CD->getType()) >= 16) {
        mid.ReplaceIntWithAnything();
      }
      Result |= mid.ShiftIndices(DL, /*init offset*/ 0,
                                 /*maxSize*/ ObjSize,
                                 /*addOffset*/ Off);
    }
    Result.CanonicalizeInPlace(
        (TA.fntypeinfo.Function->getParent()->getDataLayout().getTypeSizeInBits(
             CD->getType()) +
         7) /
            8,
        DL);
    return;
  }

  // ConstantExprs are handled by considering the
  // equivalent instruction
  if (auto CE = dyn_cast<ConstantExpr>(Val)) {
    if (CE->isCast()) {
      if (CE->getType()->isPointerTy() && isa<ConstantInt>(CE->getOperand(0))) {
        analysis[Val] = TypeTree(BaseType::Anything).Only(-1, nullptr);
        return;
      }
      getConstantAnalysis(CE->getOperand(0), TA, analysis);
      analysis[Val] = analysis[CE->getOperand(0)];
      return;
    }
    if (CE->getOpcode() == Instruction::GetElementPtr) {
      // Seed analysis[Val] before visiting so recursive getAnalysis(&gep)
      // calls inside visitGEPOperator (e.g. for null-base or non-inbounds
      // ConstantExpr GEPs) terminate instead of overflowing the stack.
      analysis[Val];
      TA.visitGEPOperator(*cast<GEPOperator>(CE));
      return;
    }

    auto I = CE->getAsInstruction();
    insertBeforeInst(I,
                     TA.fntypeinfo.Function->getEntryBlock().getTerminator());

    // Just analyze this new "instruction" and none of the others
    {
      TypeAnalyzer tmpAnalysis(TA.fntypeinfo, TA.interprocedural,
                               TA.notForAnalysis, TA);
      tmpAnalysis.visit(*I);
      analysis[Val] = tmpAnalysis.getAnalysis(I);

      if (tmpAnalysis.workList.remove(I)) {
        TA.workList.insert(CE);
      }
    }

    I->eraseFromParent();
    return;
  }

  if (auto GV = dyn_cast<GlobalVariable>(Val)) {
    if (auto MD = GV->getMetadata("enzyme_type")) {
      analysis[Val] |= TypeTree::fromMD(MD);
      return;
    }

    if (GV->getName() == "__cxa_thread_atexit_impl") {
      analysis[Val] = TypeTree(BaseType::Pointer).Only(-1, nullptr);
      return;
    }

    // from julia code
    if (GV->getName() == "small_typeof" || GV->getName() == "jl_small_typeof") {
      TypeTree T;
      T.insert({-1}, BaseType::Pointer);
      T.insert({-1, -1}, BaseType::Pointer);
      analysis[Val] = T;
      return;
    }

    // from julia code, the world age counter is an integer
    if (GV->getName() == "jl_world_counter" ||
        GV->getName() == "ijl_world_counter") {
      TypeTree T;
      T.insert({-1}, BaseType::Pointer);
      T.insert({-1, -1}, BaseType::Integer);
      analysis[Val] = T;
      return;
    }

    if (startsWith(GV->getName(), getInstrProfCountersVarPrefix())) {
      TypeTree T;
      T.insert({-1}, BaseType::Pointer);
      T.insert({-1, -1}, BaseType::Integer);
      analysis[Val] = T;
      return;
    }

    // Flang character literals (@_QQcl...) hold character data.
    if (startsWith(GV->getName(), "_QQcl")) {
      TypeTree T;
      T.insert({-1}, BaseType::Pointer);
      T.insert({-1, -1}, BaseType::Integer);
      analysis[Val] = T;
      return;
    }
    // A fixed constant global is a pointer to its initializer
    if (GV->isConstant() && GV->hasInitializer()) {
      // Record that this global is a pointer before analyzing its initializer.
      // An initializer which refers back to its own global (such as a relative
      // pointer jump table) would otherwise recurse forever, as the type of a
      // global is only recorded once its initializer has been fully analyzed.
      // Seeding with the fact that a global is a pointer is always correct, so
      // any type deduced from it remains sound, and the seed is refined into
      // the full type below once the initializer has been analyzed.
      TypeTree seed;
      seed.insert({-1}, ConcreteType(BaseType::Pointer));
      GV->setMetadata("enzyme_type", seed.toMD(GV->getContext()));

      getConstantAnalysis(GV->getInitializer(), TA, analysis);
      TypeTree constTT = analysis[GV->getInitializer()].Only(-1, nullptr);
      constTT.insert({-1}, ConcreteType(BaseType::Pointer));
      GV->setMetadata("enzyme_type", constTT.toMD(GV->getContext()));
      analysis[Val] |= constTT;
      return;
    }

    TypeTree &Result = analysis[Val];
    Result.insert({-1}, ConcreteType(BaseType::Pointer));

    if (!isa<StructType>(GV->getValueType()) ||
        !cast<StructType>(GV->getValueType())->isOpaque()) {
      auto globalSize = (DL.getTypeSizeInBits(GV->getValueType()) + 7) / 8;
      // Since halfs are 16bit (2 byte) and pointers are >=32bit (4 byte) any
      // Single byte object must be integral
      if (globalSize == 1) {
        Result.insert({-1, -1}, ConcreteType(BaseType::Integer));
        return;
      }
    }

    // Otherwise, we simply know that this is a pointer, and
    // not what it is a pointer to
    return;
  }

  // No other information can be ascertained
  analysis[Val] = TypeTree();
  return;
}

static bool AllJuliaTypes(Type *T) {
  if (auto PT = dyn_cast<PointerType>(T)) {
    unsigned AS = PT->getPointerAddressSpace();
    if (AS == 10 || AS == 11 || AS == 13) {
      return true;
    }
  }
  if (auto AT = dyn_cast<ArrayType>(T)) {
    return AllJuliaTypes(AT->getElementType());
  }
  if (auto ST = dyn_cast<StructType>(T)) {
    auto len = ST->getNumElements();
    if (len != 0) {
      for (size_t i = 0; i < len; i++) {
        if (!AllJuliaTypes(ST->getElementType(i)))
          return false;
      }
      return true;
    }
  }
  return false;
}

/// Type of a pointer to an LLVM flang descriptor (CFI_cdesc_t). All fields
/// but base_addr are integral; dims are included only when the rank is known
/// from the allocation type, as a pointer may follow them.
static TypeTree fortranDescriptorTree(Value *desc, const DataLayout &DL) {
  TypeTree TT;
  TT.insert({-1}, BaseType::Pointer);
  TT.insert({-1, 0}, BaseType::Pointer);
  const int HeaderSize = 24;
  int end = HeaderSize;

  Type *T = nullptr;
  auto base = getBaseObject(desc);
  if (auto AI = dyn_cast<AllocaInst>(base))
    T = AI->getAllocatedType();
  else if (auto GV = dyn_cast<GlobalVariable>(base))
    T = GV->getValueType();
  if (auto ST = dyn_cast_or_null<StructType>(T))
    if (ST->getNumElements() >= 8 &&
        DL.getStructLayout(ST)->getElementOffset(7) == HeaderSize)
      if (auto dims = dyn_cast<ArrayType>(ST->getElementType(7)))
        end += DL.getTypeAllocSize(dims);

  for (int i = DL.getPointerSize(); i < end; i++)
    TT.insert({-1, i}, BaseType::Integer);
  return TT;
}

static bool AnyJuliaTypes(Type *T) {
  if (auto PT = dyn_cast<PointerType>(T)) {
    unsigned AS = PT->getPointerAddressSpace();
    if (AS == 10 || AS == 11 || AS == 13) {
      return true;
    }
  }
  if (auto AT = dyn_cast<ArrayType>(T)) {
    return AnyJuliaTypes(AT->getElementType());
  }
  if (auto ST = dyn_cast<StructType>(T)) {
    auto len = ST->getNumElements();
    for (size_t i = 0; i < len; i++) {
      if (AnyJuliaTypes(ST->getElementType(i)))
        return true;
    }
  }
  return false;
}

static void AugmentWithJuliaObjectType(TypeTree &TT, Type *T,
                                       const DataLayout &DL) {
  if (AllJuliaTypes(T)) {
    TT.remove({-1});
    TT.remove({0});
    TT.insert({-1}, BaseType::Pointer);
    return;
  }
  if (!AnyJuliaTypes(T))
    return;
  auto outAll = TT[{-1}];
  if (outAll != BaseType::Unknown)
    return;

  std::vector<std::pair<Type *, size_t>> todo;
  todo.emplace_back(T, 0);
  while (!todo.empty()) {
    auto cur = todo.back();
    todo.pop_back();
    T = cur.first;
    auto offset = cur.second;
    if (!AnyJuliaTypes(T))
      continue;
    if (isa<PointerType>(T)) {
      TT.remove(std::vector<int>{(int)offset});
      TT.insert(std::vector<int>{(int)offset}, BaseType::Pointer);
      continue;
    }
    if (auto AT = dyn_cast<ArrayType>(T)) {
      // Array elements are laid out at successive multiples of the element's
      // alloc size, which is what a gep [0, 1] into the array would compute.
      size_t stride = DL.getTypeAllocSize(AT->getElementType());
      for (size_t i = 0; i < AT->getNumElements(); i++) {
        todo.emplace_back(AT->getElementType(), offset + i * stride);
      }

      continue;
    }
    if (auto ST = dyn_cast<StructType>(T)) {
      // The struct layout already records each field's offset, which is what a
      // gep [0, i] into the struct would compute.
      auto SL = DL.getStructLayout(ST);
      for (size_t i = 0; i < ST->getNumElements(); i++) {
        todo.emplace_back(ST->getElementType(i),
                          offset + (size_t)SL->getElementOffset(i));
      }

      continue;
    }
  }
}

const TypeTree &TypeAnalyzer::getAnalysis(Value *Val) {
  // Integers with fewer than 16 bits (size of half)
  // must be integral, since it cannot possibly represent a float or pointer
  if (!isa<UndefValue>(Val) && Val->getType()->isIntegerTy() &&
      cast<IntegerType>(Val->getType())->getBitWidth() < 16) {
    static const TypeTree SmallInt =
        TypeTree(BaseType::Integer).Only(-1, nullptr);
    return SmallInt;
  }
  if (auto C = dyn_cast<Constant>(Val)) {
    getConstantAnalysis(C, *this, analysis);
    if (EnzymeJuliaAddrLoad)
      AugmentWithJuliaObjectType(
          analysis[Val], Val->getType(),
          fntypeinfo.Function->getParent()->getDataLayout());
    return analysis[Val];
  }

  // Check that this value is from the function being analyzed
  if (auto I = dyn_cast<Instruction>(Val)) {
    if (I->getParent()->getParent() != fntypeinfo.Function) {
      llvm::errs() << " function: " << *fntypeinfo.Function << "\n";
      llvm::errs() << " instParent: " << *I->getParent()->getParent() << "\n";
      llvm::errs() << " inst: " << *I << "\n";
    }
    assert(I->getParent()->getParent() == fntypeinfo.Function);
  }
  if (auto Arg = dyn_cast<Argument>(Val)) {
    if (Arg->getParent() != fntypeinfo.Function) {
      llvm::errs() << " function: " << *fntypeinfo.Function << "\n";
      llvm::errs() << " argParent: " << *Arg->getParent() << "\n";
      llvm::errs() << " arg: " << *Arg << "\n";
    }
    assert(Arg->getParent() == fntypeinfo.Function);
  }

  if (EnzymeJuliaAddrLoad)
    AugmentWithJuliaObjectType(
        analysis[Val], Val->getType(),
        fntypeinfo.Function->getParent()->getDataLayout());

  // Return current results
  if (isa<Argument>(Val) || isa<Instruction>(Val))
    return analysis[Val];

  // Unhandled/unknown Value
  std::string str;
  raw_string_ostream ss(str);
  ss << "Error Unknown Value: " << *Val;
  if (CustomErrorHandler) {
    Value *ErrVal = (isa<Instruction>(Val) || isa<Argument>(Val) ||
                     isa<Function>(Val) || isa<GlobalVariable>(Val))
                        ? Val
                        : static_cast<Value *>(fntypeinfo.Function);
    CustomErrorHandler(str.c_str(), wrap(ErrVal), ErrorType::InternalError,
                       nullptr, nullptr, nullptr);
    return analysis[Val];
  }
  EmitFailure("UnknownValue", DiagnosticLocation(), fntypeinfo.Function,
              ss.str());
  return analysis[Val];
}

void TypeAnalyzer::addToWorkList(Value *Val) {
  // Only consider instructions/arguments
  if (!isa<Instruction>(Val) && !isa<Argument>(Val) &&
      !isa<ConstantExpr>(Val) && !isa<GlobalVariable>(Val))
    return;

  // Verify this value comes from the function being analyzed
  if (auto I = dyn_cast<Instruction>(Val)) {
    if (fntypeinfo.Function != I->getParent()->getParent())
      return;
    if (notForAnalysis.count(I->getParent()))
      return;
    if (fntypeinfo.Function != I->getParent()->getParent()) {
      llvm::errs() << "function: " << *fntypeinfo.Function << "\n";
      llvm::errs() << "instf: " << *I->getParent()->getParent() << "\n";
      llvm::errs() << "inst: " << *I << "\n";
    }
    assert(fntypeinfo.Function == I->getParent()->getParent());
  } else if (auto Arg = dyn_cast<Argument>(Val)) {
    if (fntypeinfo.Function != Arg->getParent()) {
      llvm::errs() << "fn: " << *fntypeinfo.Function << "\n";
      llvm::errs() << "argparen: " << *Arg->getParent() << "\n";
      llvm::errs() << "val: " << *Arg << "\n";
    }
    assert(fntypeinfo.Function == Arg->getParent());
  }

  // Add to workList
  workList.insert(Val);
}

void TypeAnalyzer::updateAnalysis(Value *Val, TypeTree Data, Value *Origin) {
  if (Val->getType()->isVoidTy())
    return;
  // The query under way starts again at a later step (deferConflict)
  if (interprocedural.retryPending)
    return;
  // ConstantData's and Functions don't have analysis updated
  // We don't do "Constant" as globals are "Constant" types
  if (isa<ConstantData>(Val) || isa<Function>(Val)) {
    return;
  }

  if (auto GV = dyn_cast<GlobalVariable>(Val)) {
    if (hasMetadata(GV, "enzyme_ta_norecur")) {
      if (EnzymePrintType)
        llvm::errs() << "Skipping updateAnalysis " << GV->getName() << "\n";
      return;
    }
  }

  if (auto CE = dyn_cast<ConstantExpr>(Val)) {
    if (CE->isCast() && isa<ConstantInt>(CE->getOperand(0))) {
      return;
    }
    if (CE->getOpcode() == Instruction::GetElementPtr &&
        isa<ConstantPointerNull>(CE->getOperand(0)))
      return;
    // A cast of a global that type analysis must not recurse into is as
    // opaque as the global itself. The Julia frontend seeds every cache slot
    // of a GC-tracked pointer type with a cast of its `jl_nothing` global
    // (its undefined value for such a type), and LLVM uniques constant
    // expressions, so a fact learned from one cache's phi would otherwise
    // reach the seed of every other cache of that type: a cache of
    // Vector{Int} elements against a cache of Vector{Float64} elements
    // raised "Illegal updateAnalysis" on that shared constant.
    if (CE->isCast())
      if (auto GV = dyn_cast<GlobalVariable>(
              CE->getOperand(0)->stripPointerCasts()))
        if (hasMetadata(GV, "enzyme_ta_norecur")) {
          if (EnzymePrintType)
            llvm::errs() << "Skipping updateAnalysis of cast of "
                         << GV->getName() << "\n";
          return;
        }
  }

  if (auto I = dyn_cast<Instruction>(Val)) {
    if (fntypeinfo.Function != I->getParent()->getParent()) {
      llvm::errs() << "function: " << *fntypeinfo.Function << "\n";
      llvm::errs() << "instf: " << *I->getParent()->getParent() << "\n";
      llvm::errs() << "inst: " << *I << "\n";
    }
    assert(fntypeinfo.Function == I->getParent()->getParent());
    assert(Origin);
    if (!EnzymeStrictAliasing) {
      if (auto OI = dyn_cast<Instruction>(Origin)) {
        if (OI->getParent() != I->getParent() &&
            !PDT.dominates(OI->getParent(), I->getParent())) {
          bool allocationWithAllUsersInBlock = false;
          if (auto AI = dyn_cast<AllocaInst>(I)) {
            allocationWithAllUsersInBlock = true;
            for (auto U : AI->users()) {
              auto P = cast<Instruction>(U)->getParent();
              if (P == OI->getParent())
                continue;
              if (PDT.dominates(OI->getParent(), P))
                continue;
              allocationWithAllUsersInBlock = false;
              break;
            }
          }
          if (!allocationWithAllUsersInBlock) {
            if (EnzymePrintType) {
              llvm::errs() << " skipping update into ";
              I->print(llvm::errs(), *MST);
              llvm::errs() << " of " << Data.str() << " from ";
              OI->print(llvm::errs(), *MST);
              llvm::errs() << "\n";
            }
            return;
          }
        }
      }
    }
  } else if (auto Arg = dyn_cast<Argument>(Val)) {
    assert(fntypeinfo.Function == Arg->getParent());
    if (!EnzymeStrictAliasing)
      if (auto OI = dyn_cast<Instruction>(Origin)) {
        auto I = &*fntypeinfo.Function->getEntryBlock().begin();
        if (OI->getParent() != I->getParent() &&
            !PDT.dominates(OI->getParent(), I->getParent())) {
          if (EnzymePrintType) {
            llvm::errs() << " skipping update into ";
            Arg->print(llvm::errs(), *MST);
            llvm::errs() << " of " << Data.str() << " from ";
            OI->print(llvm::errs(), *MST);
            llvm::errs() << "\n";
          }
          return;
        }
      }
  }

  // Attempt to update the underlying analysis
  bool LegalOr = true;
  if (analysis.find(Val) == analysis.end() && isa<Constant>(Val)) {
    if (!isa<ConstantExpr>(Val) ||
        cast<ConstantExpr>(Val)->getOpcode() != Instruction::GetElementPtr)
      getConstantAnalysis(cast<Constant>(Val), *this, analysis);
  }

  auto &DL = fntypeinfo.Function->getParent()->getDataLayout();
  auto RegSize = (DL.getTypeSizeInBits(Val->getType()) + 7) / 8;
  Data.CanonicalizeInPlace(RegSize, DL);

  if (auto GV = dyn_cast<GlobalVariable>(Val)) {
    if (!isa<StructType>(GV->getValueType()) ||
        !cast<StructType>(GV->getValueType())->isOpaque()) {
      auto allocSize = (DL.getTypeSizeInBits(GV->getValueType()) + 7) / 8;
      if (EnzymePrintType) {
        llvm::errs() << " pre global update input " << Data.str()
                     << " for global of size " << allocSize << "\n";
      }
      Data = Data.Lookup(allocSize, DL)
                 .Only(-1, dyn_cast_or_null<Instruction>(Origin));
      if (EnzymePrintType) {
        llvm::errs() << " post global update input " << Data.str()
                     << " for global of size " << allocSize << "\n";
      }
    }
  }

  // Most updates add nothing. The previous tree is only needed to report an
  // update that does, or fails, so do not copy a large record for the others.
  TypeTree &Current = analysis[Val];
  bool Contained = Current.contains(Data);
  TypeTree prev;
  if (!Contained || EnzymePrintType)
    prev = Current;
  bool Changed =
      !Contained && Current.checkedOrIn(Data, /*PointerIntSame*/ false, LegalOr);

  // Print the update being made, if requested
  if (EnzymePrintType) {
    llvm::errs() << "updating analysis of val: ";
    Val->print(llvm::errs(), *MST);
    llvm::errs() << " current: " << prev.str() << " new " << Data.str();
    if (Origin) {
      llvm::errs() << " from ";
      Origin->print(llvm::errs(), *MST);
    }
    llvm::errs() << " Changed=" << Changed << " legal=" << LegalOr << "\n";
  }

  if (!LegalOr) {
    if (direction != BOTH) {
      Invalid = true;
      return;
    }
    if (deferConflict())
      return;
    std::string str;
    raw_string_ostream ss(str);
    if (!CustomErrorHandler) {
      llvm::errs() << *fntypeinfo.Function->getParent() << "\n";
      llvm::errs() << *fntypeinfo.Function << "\n";
      dump(ss);
    }
    ss << "Illegal updateAnalysis prev:" << prev.str() << " new: " << Data.str()
       << "\n";
    ss << "val: " << *Val;
    if (Origin)
      ss << " origin=" << *Origin;

    if (CustomErrorHandler) {
      CustomErrorHandler(str.c_str(), wrap(Val), ErrorType::IllegalTypeAnalysis,
                         (void *)this, wrap(Origin), nullptr);
    }
    if (auto I = dyn_cast<Instruction>(Val)) {
      EmitFailure("IllegalUpdateAnalysis", I->getDebugLoc(), I, ss.str());
      exit(1);
    } else if (auto I = dyn_cast_or_null<Instruction>(Origin)) {
      EmitFailure("IllegalUpdateAnalysis", I->getDebugLoc(), I, ss.str());
      exit(1);
    } else {
      EmitFailure("IllegalUpdateAnalysis", DiagnosticLocation(),
                  fntypeinfo.Function, ss.str());
      exit(1);
    }
  }

  if (Changed) {

    if (auto GV = dyn_cast<GlobalVariable>(Val)) {
      if (GV->getValueType()->isSized()) {
        auto Size = (DL.getTypeSizeInBits(GV->getValueType()) + 7) / 8;
        Data = analysis[Val].Lookup(Size, DL).Only(-1, nullptr);
        Data.insert({-1}, BaseType::Pointer);
        analysis[Val] = Data;
        Origin = Val;
      }
    }
    // Add val so it can explicitly propagate this new info, if able to
    if (Val != Origin)
      addToWorkList(Val);

    // Add users and operands of the value so they can update from the new
    // operand/use
    for (User *U : Val->users()) {
      if (U != Origin) {

        if (auto I = dyn_cast<Instruction>(U)) {
          if (fntypeinfo.Function != I->getParent()->getParent()) {
            continue;
          }
        }

        addToWorkList(U);

        // per the handling of phi's
        if (auto BO = dyn_cast<BinaryOperator>(U)) {
          for (User *U2 : BO->users()) {
            if (isa<PHINode>(U2) && U2 != Origin) {
              addToWorkList(U2);
            }
          }
        }

        // A constant GEP of the GEP U may be analyzed relative to Val, of
        // which it is not a user.
        if (auto GU = dyn_cast<GEPOperator>(U)) {
          for (User *U2 : GU->users()) {
            auto G2 = dyn_cast<GEPOperator>(U2);
            if (G2 && G2 != Origin && G2->getPointerOperand() == GU &&
                G2->hasAllConstantIndices())
              addToWorkList(G2);
          }
        }
      }
    }

    if (User *US = dyn_cast<User>(Val)) {
      for (Value *Op : US->operands()) {
        if (Op != Origin) {
          addToWorkList(Op);
        }
      }
    }
  }
}

/// Analyze type info given by the arguments, possibly adding to work queue
void TypeAnalyzer::prepareArgs() {
  // Propagate input type information for arguments
  for (auto &pair : fntypeinfo.Arguments) {
    assert(pair.first->getParent() == fntypeinfo.Function);
    updateAnalysis(pair.first, pair.second, pair.first);
  }

  // Get type and other information about argument
  // getAnalysis may add more information so this
  // is necessary/useful
  for (Argument &Arg : fntypeinfo.Function->args()) {
    updateAnalysis(&Arg, getAnalysis(&Arg), &Arg);
  }

  // Propagate return value type information
  for (BasicBlock &BB : *fntypeinfo.Function) {
    for (Instruction &I : BB) {
      if (ReturnInst *RI = dyn_cast<ReturnInst>(&I)) {
        if (Value *RV = RI->getReturnValue()) {
          updateAnalysis(RV, fntypeinfo.Return, RV);
          updateAnalysis(RV, getAnalysis(RV), RV);
        }
      }
    }
  }
}

// An enzyme_type annotation may only name offsets within the value it
// annotates. A violation is reported through the error handler when one is
// installed, so that the frontend can turn it into a catchable error, and
// otherwise stops the analysis with a diagnostic.
static void checkEnzymeTypeExtent(TypeAnalyzer *TA, const TypeTree &TT,
                                  size_t RegSize, Instruction &I, Value *Val) {
  for (const auto &pair : TT.getMapping()) {
    if (pair.first[0] == -1 || (size_t)pair.first[0] < RegSize)
      continue;
    std::string str;
    raw_string_ostream ss(str);
    ss << "enzyme_type " << TT.str() << " names offset " << pair.first[0]
       << " beyond the " << RegSize << " bytes of " << *Val << " in " << I;
    if (CustomErrorHandler)
      CustomErrorHandler(str.c_str(), wrap(&I), ErrorType::IllegalTypeAnalysis,
                         (void *)TA, wrap(Val), nullptr);
    EmitFailure("BadEnzymeType", I.getDebugLoc(), &I, ss.str());
    llvm::report_fatal_error("Canonicalization failed");
  }
}

/// Analyze type info given by the TBAA, possibly adding to work queue
void TypeAnalyzer::considerTBAA() {
  auto &DL = fntypeinfo.Function->getParent()->getDataLayout();

  for (BasicBlock &BB : *fntypeinfo.Function) {
    if (notForAnalysis.count(&BB))
      continue;
    for (Instruction &I : BB) {
      if (auto MD = I.getMetadata("enzyme_type")) {
        auto TT = TypeTree::fromMD(MD);

        auto RegSize = (DL.getTypeSizeInBits(I.getType()) + 7) / 8;
        checkEnzymeTypeExtent(this, TT, RegSize, I, &I);
        updateAnalysis(&I, TT, &I);
      }

      // The frontend's type for the bytes a load or store accesses. Unlike the
      // type of the memory behind the pointer's base, it does not depend on
      // the accessed offset being within MaxTypeOffset.
      if (isa<LoadInst>(I) || isa<StoreInst>(I)) {
        if (auto MD = I.getMetadata("enzyme_truetype")) {
          Value *Val = isa<LoadInst>(I) ? (Value *)&I : I.getOperand(0);
          Value *Ptr = isa<LoadInst>(I) ? I.getOperand(0) : I.getOperand(1);
          size_t Size = (DL.getTypeSizeInBits(Val->getType()) + 7) / 8;
          TypeTree TT = TypeTree::fromTrueTypeMD(MD, Size, DL);
          if (TT.isKnown()) {
            // Only the accessed bytes of the memory are described: a type
            // for "all offsets" of the value is one for those bytes alone.
            TypeTree PT = TT;
            if (TT[{-1}].isKnown())
              PT = TT.ShiftIndices(DL, /*start*/ 0, Size, /*addOffset*/ 0);
            PT |= TypeTree(BaseType::Pointer);
            updateAnalysis(Ptr, PT.Only(-1, &I), &I);
            updateAnalysis(Val, TT, &I);
          }
        }
      } else if (isa<ExtractValueInst>(I)) {
        if (auto MD = I.getMetadata("enzyme_truetype")) {
          size_t Size = (DL.getTypeSizeInBits(I.getType()) + 7) / 8;
          updateAnalysis(&I, TypeTree::fromTrueTypeMD(MD, Size, DL), &I);
        }
      }

      if (CallBase *call = dyn_cast<CallBase>(&I)) {
#if LLVM_VERSION_MAJOR >= 14
        size_t num_args = call->arg_size();
#else
        size_t num_args = call->getNumArgOperands();
#endif

        if (call->getAttributes().hasAttribute(AttributeList::ReturnIndex,
                                               "enzyme_type")) {
          auto attr = call->getAttributes().getAttribute(
              AttributeList::ReturnIndex, "enzyme_type");
          auto TT =
              TypeTree::parse(attr.getValueAsString(), call->getContext());

          auto RegSize = I.getType()->isVoidTy()
                             ? 0
                             : (DL.getTypeSizeInBits(I.getType()) + 7) / 8;
          checkEnzymeTypeExtent(this, TT, RegSize, I, call);
          updateAnalysis(call, TT, call);
        }
        for (size_t i = 0; i < num_args; i++) {
          if (call->getAttributes().hasParamAttr(i, "enzyme_type")) {
            auto attr = call->getAttributes().getParamAttr(i, "enzyme_type");
            auto TT =
                TypeTree::parse(attr.getValueAsString(), call->getContext());
            auto argTy = call->getArgOperand(i)->getType();
            auto RegSize = (DL.getTypeSizeInBits(argTy) + 7) / 8;
            checkEnzymeTypeExtent(this, TT, RegSize, I, call->getArgOperand(i));
            updateAnalysis(call->getArgOperand(i), TT, call);
          }
        }

        Function *F = call->getCalledFunction();

        if (F) {
          if (F->getAttributes().hasAttribute(AttributeList::ReturnIndex,
                                              "enzyme_type")) {
            auto attr = F->getAttributes().getAttribute(
                AttributeList::ReturnIndex, "enzyme_type");
            auto TT =
                TypeTree::parse(attr.getValueAsString(), call->getContext());
            auto RegSize = I.getType()->isVoidTy()
                               ? 0
                               : (DL.getTypeSizeInBits(I.getType()) + 7) / 8;
            checkEnzymeTypeExtent(this, TT, RegSize, I, call);
            updateAnalysis(call, TT, call);
          }
          size_t f_num_args = F->arg_size();
          for (size_t i = 0; i < f_num_args; i++) {
            if (F->getAttributes().hasParamAttr(i, "enzyme_type")) {
              auto attr = F->getAttributes().getParamAttr(i, "enzyme_type");
              auto TT =
                  TypeTree::parse(attr.getValueAsString(), call->getContext());
              auto argTy = call->getArgOperand(i)->getType();
              auto RegSize = (DL.getTypeSizeInBits(argTy) + 7) / 8;
              checkEnzymeTypeExtent(this, TT, RegSize, I,
                                    call->getArgOperand(i));
              updateAnalysis(call->getArgOperand(i), TT, call);
            }
          }
        }

        if (auto castinst = dyn_cast<ConstantExpr>(call->getCalledOperand())) {
          if (castinst->isCast())
            if (auto fn = dyn_cast<Function>(castinst->getOperand(0))) {
              F = fn;
            }
        }
        if (F && F->getName().contains("__enzyme_float")) {
          assert(num_args == 1 || num_args == 2);
          assert(call->getArgOperand(0)->getType()->isPointerTy());
          TypeTree TT;
          ssize_t num = 1;
          if (num_args == 2) {
            assert(isa<ConstantInt>(call->getArgOperand(1)));
            auto CI = cast<ConstantInt>(call->getArgOperand(1));
            if (CI->isNegative())
              num = -1;
            else
              num = CI->getLimitedValue();
          }
          if (num == -1)
            TT.insert({(int)num}, Type::getFloatTy(call->getContext()));
          else
            for (size_t i = 0; i < (size_t)num; i += 4)
              TT.insert({(int)i}, Type::getFloatTy(call->getContext()));
          TT.insert({}, BaseType::Pointer);
          updateAnalysis(call->getOperand(0), TT.Only(-1, call), call);
        }
        if (F && F->getName().contains("__enzyme_double")) {
          assert(num_args == 1 || num_args == 2);
          assert(call->getArgOperand(0)->getType()->isPointerTy());
          TypeTree TT;
          size_t num = 1;
          if (num_args == 2) {
            assert(isa<ConstantInt>(call->getArgOperand(1)));
            num = cast<ConstantInt>(call->getArgOperand(1))->getLimitedValue();
          }
          for (size_t i = 0; i < num; i += 8)
            TT.insert({(int)i}, Type::getDoubleTy(call->getContext()));
          TT.insert({}, BaseType::Pointer);
          updateAnalysis(call->getOperand(0), TT.Only(-1, call), call);
        }
        if (F && F->getName().contains("__enzyme_integer")) {
          assert(num_args == 1 || num_args == 2);
          assert(call->getArgOperand(0)->getType()->isPointerTy());
          size_t num = 1;
          if (num_args == 2) {
            assert(isa<ConstantInt>(call->getArgOperand(1)));
            num = cast<ConstantInt>(call->getArgOperand(1))->getLimitedValue();
          }
          TypeTree TT;
          for (size_t i = 0; i < num; i++)
            TT.insert({(int)i}, BaseType::Integer);
          TT.insert({}, BaseType::Pointer);
          updateAnalysis(call->getOperand(0), TT.Only(-1, call), call);
        }
        if (F && F->getName().contains("__enzyme_pointer")) {
          assert(num_args == 1 || num_args == 2);
          assert(call->getArgOperand(0)->getType()->isPointerTy());
          TypeTree TT;
          size_t num = 1;
          if (num_args == 2) {
            assert(isa<ConstantInt>(call->getArgOperand(1)));
            num = cast<ConstantInt>(call->getArgOperand(1))->getLimitedValue();
          }
          for (size_t i = 0; i < num;
               i += ((DL.getPointerSizeInBits() + 7) / 8))
            TT.insert({(int)i}, BaseType::Pointer);
          TT.insert({}, BaseType::Pointer);
          updateAnalysis(call->getOperand(0), TT.Only(-1, call), call);
        }
        if (F) {
          static const StringSet<> JuliaKnownTypes = {
              "julia.gc_alloc_obj",
              "jl_alloc_array_1d",
              "jl_alloc_array_2d",
              "jl_alloc_array_3d",
              "ijl_alloc_array_1d",
              "ijl_alloc_array_2d",
              "ijl_alloc_array_3d",
              "jl_gc_alloc_typed",
              "ijl_gc_alloc_typed",
              "jl_alloc_genericmemory",
              "ijl_alloc_genericmemory",
              "jl_alloc_genericmemory_unchecked",
              "ijl_alloc_genericmemory_unchecked",
              "julia.gc_alloc_memory",
              "jl_new_array",
              "ijl_new_array"};
          if (JuliaKnownTypes.count(F->getName())) {
            visitCallBase(*call);
            continue;
          }
        }
      }

      TypeTree vdptr = parseTBAA(I, DL, MST);

      // If we don't have any useful information,
      // don't bother updating
      if (!vdptr.isKnownPastPointer())
        continue;

      if (CallBase *call = dyn_cast<CallBase>(&I)) {
        if (call->getCalledFunction() &&
            (call->getCalledFunction()->getIntrinsicID() == Intrinsic::memcpy ||
             call->getCalledFunction()->getIntrinsicID() ==
                 Intrinsic::memmove)) {
          int64_t copySize = 1;
          for (auto val : fntypeinfo.knownIntegralValues(call->getOperand(2),
                                                         DT, intseen, SE)) {
            copySize = max(copySize, val);
          }
          TypeTree update =
              vdptr
                  .ShiftIndices(DL, /*init offset*/ 0,
                                /*max size*/ copySize, /*new offset*/ 0)
                  .Only(-1, call);

          updateAnalysis(call->getOperand(0), update, call);
          updateAnalysis(call->getOperand(1), update, call);
          continue;
        } else if (call->getCalledFunction() &&
                   (call->getCalledFunction()->getIntrinsicID() ==
                        Intrinsic::memset ||
                    call->getCalledFunction()->getName() ==
                        "memset_pattern16")) {
          int64_t copySize = 1;
          for (auto val : fntypeinfo.knownIntegralValues(call->getOperand(2),
                                                         DT, intseen, SE)) {
            copySize = max(copySize, val);
          }
          TypeTree update =
              vdptr
                  .ShiftIndices(DL, /*init offset*/ 0,
                                /*max size*/ copySize, /*new offset*/ 0)
                  .Only(-1, call);

          updateAnalysis(call->getOperand(0), update, call);
          continue;
#if LLVM_VERSION_MAJOR >= 20
        } else if (call->getCalledFunction() &&
                   (call->getCalledFunction()->getIntrinsicID() ==
                    Intrinsic::experimental_memset_pattern)) {
          int64_t copySize = 1;
          for (auto val : fntypeinfo.knownIntegralValues(call->getOperand(2),
                                                         DT, intseen, SE)) {
            copySize = max(copySize, val);
          }
          TypeTree update =
              vdptr
                  .ShiftIndices(DL, /*init offset*/ 0,
                                /*max size*/ copySize, /*new offset*/ 0)
                  .Only(-1, call);

          updateAnalysis(call->getOperand(0), update, call);
          continue;
#endif
        } else if (call->getCalledFunction() &&
                   call->getCalledFunction()->getIntrinsicID() ==
                       Intrinsic::masked_gather) {
          auto VT = cast<VectorType>(call->getType());
          auto LoadSize = (DL.getTypeSizeInBits(VT) + 7) / 8;
          TypeTree req = vdptr.Only(-1, call);
          updateAnalysis(call, req.Lookup(LoadSize, DL), call);
          // TODO use mask to propagate up to relevant pointer
        } else if (call->getCalledFunction() &&
                   call->getCalledFunction()->getIntrinsicID() ==
                       Intrinsic::masked_scatter) {
          // TODO use mask to propagate up to relevant pointer
        } else if (call->getCalledFunction() &&
                   call->getCalledFunction()->getIntrinsicID() ==
                       Intrinsic::masked_load) {
          auto VT = cast<VectorType>(call->getType());
          auto LoadSize = (DL.getTypeSizeInBits(VT) + 7) / 8;
          TypeTree req = vdptr.Only(-1, call);
          updateAnalysis(call, req.Lookup(LoadSize, DL), call);
          // TODO use mask to propagate up to relevant pointer
        } else if (call->getCalledFunction() &&
                   call->getCalledFunction()->getIntrinsicID() ==
                       Intrinsic::masked_store) {
          // TODO use mask to propagate up to relevant pointer
        } else if (isMemFreeLibMFunction(getFuncNameFromCall(call))) {
          // Clang 20 and later tag libm calls with the TBAA of errno, the only
          // memory such a call may touch; it describes neither an operand nor
          // the returned value, so there is nothing to record.
        } else if (call->getType()->isPointerTy()) {
          updateAnalysis(call, vdptr.Only(-1, call), call);
        } else {
          llvm::errs() << " unknown tbaa call instruction user inst: " << I
                       << " vdptr: " << vdptr.str() << "\n";
        }
      } else if (auto SI = dyn_cast<StoreInst>(&I)) {
        auto StoreSize =
            (DL.getTypeSizeInBits(SI->getValueOperand()->getType()) + 7) / 8;
        updateAnalysis(SI->getPointerOperand(),
                       vdptr
                           // Don't propagate "Anything" into ptr
                           .PurgeAnything()
                           // Cut off any values outside of store
                           .ShiftIndices(DL, /*init offset*/ 0,
                                         /*max size*/ StoreSize,
                                         /*new offset*/ 0)
                           .Only(-1, SI),
                       SI);
        TypeTree req = vdptr.Only(-1, SI);
        updateAnalysis(SI->getValueOperand(), req.Lookup(StoreSize, DL), SI);
      } else if (auto *LI = dyn_cast<LoadInst>(&I)) {
        auto LoadSize = (DL.getTypeSizeInBits(LI->getType()) + 7) / 8;
        updateAnalysis(LI->getPointerOperand(),
                       vdptr
                           // Don't propagate "Anything" into ptr
                           .PurgeAnything()
                           // Cut off any values outside of load
                           .ShiftIndices(DL, /*init offset*/ 0,
                                         /*max size*/ LoadSize,
                                         /*new offset*/ 0)
                           .Only(-1, LI),
                       LI);
        TypeTree req = vdptr.Only(-1, LI);
        updateAnalysis(LI, req.Lookup(LoadSize, DL), LI);
      } else if (auto *atomicModify = dyn_cast<AtomicRMWInst>(&I)) {
        auto accessSize =
            (DL.getTypeSizeInBits(atomicModify->getValOperand()->getType()) +
             7) /
            8;
        updateAnalysis(atomicModify->getPointerOperand(),
                       vdptr.PurgeAnything()
                           .ShiftIndices(DL, /*init offset*/ 0,
                                         /*max size*/ accessSize,
                                         /*new offset*/ 0)
                           .Only(-1, atomicModify),
                       atomicModify);
        TypeTree valueType =
            vdptr.Only(-1, atomicModify).Lookup(accessSize, DL);
        if (atomicModify->getOperation() == AtomicRMWInst::Xchg)
          updateAnalysis(atomicModify->getValOperand(), valueType,
                         atomicModify);
        updateAnalysis(atomicModify, valueType, atomicModify);
      } else if (auto *compareExchange = dyn_cast<AtomicCmpXchgInst>(&I)) {
        auto accessSize = (DL.getTypeSizeInBits(
                               compareExchange->getNewValOperand()->getType()) +
                           7) /
                          8;
        updateAnalysis(compareExchange->getPointerOperand(),
                       vdptr.PurgeAnything()
                           .ShiftIndices(DL, /*init offset*/ 0,
                                         /*max size*/ accessSize,
                                         /*new offset*/ 0)
                           .Only(-1, compareExchange),
                       compareExchange);
        TypeTree valueType =
            vdptr.Only(-1, compareExchange).Lookup(accessSize, DL);
        updateAnalysis(compareExchange->getCompareOperand(), valueType,
                       compareExchange);
        updateAnalysis(compareExchange->getNewValOperand(), valueType,
                       compareExchange);
        TypeTree resultType = valueType.ShiftIndices(
            DL, /*init offset*/ 0, /*max size*/ accessSize, /*new offset*/ 0);
        int flagOffset =
            (int)getAggregateElementOffset(DL, compareExchange->getType(), {1});
        resultType |=
            TypeTree(BaseType::Integer).Only(flagOffset, compareExchange);
        updateAnalysis(compareExchange, resultType, compareExchange);
      } else {
        std::string str;
        raw_string_ostream ss(str);
        ss << "unknown tbaa instruction user: inst: " << I
           << " vdptr: " << vdptr.str();
        if (CustomErrorHandler) {
          CustomErrorHandler(str.c_str(), wrap(&I), ErrorType::InternalError,
                             nullptr, nullptr, nullptr);
          continue;
        }
        EmitFailure("UnknownTBAAUser", I.getDebugLoc(), &I, ss.str());
        continue;
      }
    }
  }
}

/// Fold the declared pointee type \p Next into \p Declared. Two different
/// declarations leave nothing to go on.
static void joinDeclaredPointee(ConcreteType Next, ConcreteType &Declared,
                                bool &Conflict) {
  if (!Next.isKnown())
    return;
  if (!Declared.isKnown())
    Declared = Next;
  else if (Declared != Next)
    Conflict = true;
}

/// The declaration belongs to the pointer, whichever address space or (before
/// opaque pointers) pointer type it is spelled in.
static bool isPointerRespelling(const Value *V) {
  auto *Op = dyn_cast<Operator>(V);
  return Op && (Op->getOpcode() == Instruction::BitCast ||
                Op->getOpcode() == Instruction::AddrSpaceCast);
}

const TypeAnalyzer::PointerDeclaration &
TypeAnalyzer::pointerDeclaration(Value *Ptr) {
  auto Found = pointerDeclarations.find(Ptr);
  if (Found != pointerDeclarations.end())
    return Found->second;

  PointerDeclaration PD;
  // The pointer was read out of memory declared to hold a pointer to this
  // type,
  if (auto *LI = dyn_cast<LoadInst>(Ptr))
    joinDeclaredPointee(
        getDeclaredPointeeFromTBAAString(
            getAccessTypeNameTBAA(LI->getMetadata(LLVMContext::MD_tbaa)), *LI,
            MST),
        PD.Type, PD.Conflict);
  for (User *U : Ptr->users()) {
    if (auto *SI = dyn_cast<StoreInst>(U)) {
      // or written into such memory,
      if (SI->getValueOperand() != Ptr || notForAnalysis.count(SI->getParent()))
        continue;
      joinDeclaredPointee(
          getDeclaredPointeeFromTBAAString(
              getAccessTypeNameTBAA(SI->getMetadata(LLVMContext::MD_tbaa)), *SI,
              MST),
          PD.Type, PD.Conflict);
    } else if (auto *Sel = dyn_cast<SelectInst>(U)) {
      // or is one of the values a pointer takes that is.
      if (Sel->getCondition() != Ptr)
        PD.Merges.push_back(U);
    } else if (isa<PHINode>(U) || isPointerRespelling(U)) {
      PD.Merges.push_back(U);
    }
  }
  return pointerDeclarations.emplace(Ptr, std::move(PD)).first->second;
}

ConcreteType TypeAnalyzer::declaredPointee(Value *Root) {
  auto Found = declaredPointees.find(Root);
  if (Found != declaredPointees.end())
    return Found->second;

  // Past this many pointers the declaration is not worth the walk.
  unsigned Budget = 64;
  bool Conflict = false;
  ConcreteType Declared(BaseType::Unknown);

  SmallPtrSet<Value *, 8> Seen;
  SmallVector<Value *, 8> Todo = {Root};
  while (!Todo.empty() && !Conflict) {
    Value *Ptr = Todo.pop_back_val();
    while (isPointerRespelling(Ptr))
      Ptr = cast<Operator>(Ptr)->getOperand(0);
    // A null or undefined pointer is no object of any type.
    if (isa<ConstantPointerNull>(Ptr) || isa<UndefValue>(Ptr))
      continue;
    if (!Seen.insert(Ptr).second)
      continue;
    // A global is typed by its initializer, and its users span the module.
    if (isa<Constant>(Ptr)) {
      Conflict = true;
      break;
    }

    // What declares this pointer, or a pointer it becomes: `p = cond ? a : b`
    // followed by a store of `p` declares `a` as much as `p`.
    ConcreteType Here(BaseType::Unknown);
    SmallPtrSet<Value *, 8> SeenForward;
    SmallVector<Value *, 8> Forward = {Ptr};
    while (!Forward.empty() && !Conflict) {
      Value *Next = Forward.pop_back_val();
      if (!SeenForward.insert(Next).second)
        continue;
      if (Budget == 0) {
        Conflict = true;
        break;
      }
      --Budget;
      const PointerDeclaration &PD = pointerDeclaration(Next);
      Conflict |= PD.Conflict;
      joinDeclaredPointee(PD.Type, Here, Conflict);
      Forward.append(PD.Merges.begin(), PD.Merges.end());
    }
    if (Here.isKnown()) {
      joinDeclaredPointee(Here, Declared, Conflict);
      continue;
    }

    // An undeclared pointer chosen among several is declared only if every
    // one of them is: the others say nothing about this one.
    if (auto *PN = dyn_cast<PHINode>(Ptr)) {
      for (Value *In : PN->incoming_values())
        Todo.push_back(In);
    } else if (auto *Sel = dyn_cast<SelectInst>(Ptr)) {
      Todo.push_back(Sel->getTrueValue());
      Todo.push_back(Sel->getFalseValue());
    } else {
      Conflict = true;
    }
  }

  if (Conflict)
    Declared = ConcreteType(BaseType::Unknown);
  declaredPointees.emplace(Root, Declared);
  return Declared;
}

bool TypeAnalyzer::considerDeclaredPointees() {
  // A hypothesis run only refines what its parent run will decide. What is
  // declared does not change while the analysis runs, and a copy typed here
  // or by anything else stays typed, so one pass sees every candidate.
  if (!EnzymeDeclaredPointeeTypes || PHIRecur || Invalid || direction != BOTH ||
      declaredPointeesConsidered)
    return false;
  declaredPointeesConsidered = true;

  auto &DL = fntypeinfo.Function->getParent()->getDataLayout();
  bool Changed = false;

  for (BasicBlock &BB : *fntypeinfo.Function) {
    if (notForAnalysis.count(&BB))
      continue;
    for (Instruction &I : BB) {
      auto *Copy = dyn_cast<CallBase>(&I);
      if (!Copy)
        continue;
      if (!isa<MemTransferInst>(Copy)) {
        StringRef Name = getFuncNameFromCall(Copy);
        if ((Name != "memcpy" && Name != "memmove") || Copy->arg_size() < 3)
          continue;
      }
      Value *Dst = Copy->getArgOperand(0);
      Value *Src = Copy->getArgOperand(1);
      if (!Dst->getType()->isPointerTy() || !Src->getType()->isPointerTy())
        continue;

      // Only a copy whose first element nothing else types. This is what the
      // derivative of the copy asks for: a copy of a length known only at
      // run time is differentiated as one of the type its first byte has.
      size_t Size = 1;
      if (auto *Len = dyn_cast<ConstantInt>(Copy->getArgOperand(2)))
        Size = Len->getLimitedValue();
      if (Size == 0)
        continue;
      TypeTree Known = getAnalysis(Dst).Data0().ShiftIndices(DL, 0, Size, 0);
      Known |=
          getAnalysis(Src).Data0().PurgeAnything().ShiftIndices(DL, 0, Size, 0);
      if (Known.isKnownPastPointer())
        continue;

      // Either pointer may carry the declaration, for instance a source read
      // out of a `double *` field and a fresh allocation as the destination.
      // A copy between two different declarations stays untyped.
      ConcreteType Declared(BaseType::Unknown);
      bool Conflict = false;
      joinDeclaredPointee(declaredPointee(Dst), Declared, Conflict);
      joinDeclaredPointee(declaredPointee(Src), Declared, Conflict);
      if (Conflict || !Declared.isKnown())
        continue;

      if (EnzymePrintType) {
        llvm::errs() << "declared pointee " << Declared.str() << " types ";
        if (MST)
          Copy->print(llvm::errs(), *MST);
        else
          llvm::errs() << *Copy;
        llvm::errs() << "\n";
      }

      TypeTree Pointee = TypeTree(Declared).Only(0, Copy);
      Pointee |= TypeTree(BaseType::Pointer);
      Pointee = Pointee.Only(-1, Copy);
      updateAnalysis(Dst, Pointee, Copy);
      updateAnalysis(Src, Pointee, Copy);
      Changed = true;
    }
  }
  return Changed;
}

/// Whether bytes [Off, Off + Size) of an object of type \p T, which lie
/// inside it, are all padding in its layout: bytes that no element of a
/// struct covers, and those of an element past its store size (an x86_fp80
/// is stored in 10 of its 16 bytes).
static bool onlyPaddingBytes(Type *T, uint64_t Off, uint64_t Size,
                             const DataLayout &DL) {
  if (auto *ST = dyn_cast<StructType>(T)) {
    if (ST->isOpaque())
      return false;
    const StructLayout *SL = DL.getStructLayout(ST);
    for (unsigned i = 0, e = ST->getNumElements(); i < e; ++i) {
      Type *ET = ST->getElementType(i);
      uint64_t Start = SL->getElementOffset(i);
      uint64_t End = Start + (uint64_t)DL.getTypeAllocSize(ET);
      uint64_t Lo = std::max(Off, Start);
      uint64_t Hi = std::min(Off + Size, End);
      if (Lo < Hi && !onlyPaddingBytes(ET, Lo - Start, Hi - Lo, DL))
        return false;
    }
    return true;
  }
  if (auto *AT = dyn_cast<ArrayType>(T)) {
    Type *ET = AT->getElementType();
    uint64_t ESize = DL.getTypeAllocSize(ET);
    if (ESize == 0)
      return false;
    for (uint64_t Pos = Off; Pos < Off + Size;) {
      uint64_t Begin = Pos / ESize * ESize;
      uint64_t Hi = std::min(Off + Size, Begin + ESize);
      if (!onlyPaddingBytes(ET, Pos - Begin, Hi - Pos, DL))
        return false;
      Pos = Hi;
    }
    return true;
  }
  return Off >= (uint64_t)DL.getTypeStoreSize(T);
}

bool TypeAnalyzer::considerPaddingLoads() {
  // Anything joins with every other type to Anything, so it can only fill in
  // what every other source of types left unknown, after them: given any
  // earlier, it would hide the type of data a later access puts there.
  if (!EnzymePaddingLoads || PHIRecur || Invalid || direction != BOTH ||
      paddingLoadsConsidered)
    return false;
  paddingLoadsConsidered = true;

  auto &DL = fntypeinfo.Function->getParent()->getDataLayout();
  bool Changed = false;

  for (BasicBlock &BB : *fntypeinfo.Function) {
    if (notForAnalysis.count(&BB))
      continue;
    for (Instruction &I : BB) {
      auto *Load = dyn_cast<LoadInst>(&I);
      if (!Load || !Load->getType()->isIntOrIntVectorTy() ||
          isa<ScalableVectorType>(Load->getType()))
        continue;
      // A load may also read data, such as an int and the padding after it
      // as one i64: its data bytes keep their type, and only the bytes that
      // nothing typed are considered.
      TypeTree Known = getAnalysis(Load);
      if (Known[{-1}] != BaseType::Unknown)
        continue;

      // The object the load reads at a constant offset, and the type it was
      // declared with. Only a stack object's declaration fixes its layout: a
      // pointer into the heap or into an argument may point anywhere.
      int64_t Offset = 0;
      Value *Base = GetPointerBaseWithConstantOffset(Load->getPointerOperand(),
                                                     Offset, DL);
      Type *Declared = nullptr;
      uint64_t Count = 1;
      // A stack slot that preprocessing moved to the heap, as it does for a
      // function differentiated in split mode, records its declared type but
      // not how many elements it held.
      bool CountUnknown = false;
      if (auto *Alloca = dyn_cast<AllocaInst>(Base)) {
        auto *Len = dyn_cast<ConstantInt>(Alloca->getArraySize());
        if (!Len)
          continue;
        Declared = Alloca->getAllocatedType();
        Count = Len->getZExtValue();
      } else if (auto *Arg = dyn_cast<Argument>(Base)) {
        if (Arg->hasByValAttr())
          Declared = Arg->getParamByValType();
      } else if (auto *Call = dyn_cast<CallInst>(Base)) {
        Declared = fromStackSlotType(hasMetadata(Call, "enzyme_fromstack"));
        CountUnknown = true;
      }
      if (!Declared || !Declared->isSized() || Count == 0)
        continue;
      auto DeclaredSize = DL.getTypeAllocSize(Declared);
      if (DeclaredSize.isScalable())
        continue;
      uint64_t ElementSize = DeclaredSize;
      uint64_t LoadSize = (DL.getTypeSizeInBits(Load->getType()) + 7) / 8;
      if (Offset < 0 || ElementSize == 0)
        continue;
      // Within the object, an access lies in the elements it reaches.
      if (CountUnknown)
        Count = ((uint64_t)Offset + LoadSize + ElementSize - 1) / ElementSize;
      if ((uint64_t)Offset + LoadSize > ElementSize * Count)
        continue;
      Type *Object = Count == 1 ? Declared : ArrayType::get(Declared, Count);
      TypeTree Padding;
      bool AllPadding = true;
      for (uint64_t B = 0; B < LoadSize; ++B) {
        if (Known[{(int)B}] == BaseType::Unknown &&
            onlyPaddingBytes(Object, Offset + B, 1, DL))
          Padding.insert({(int)B}, BaseType::Anything);
        else
          AllPadding = false;
      }
      if (!Padding.isKnown())
        continue;
      if (AllPadding)
        Padding = TypeTree(BaseType::Anything).Only(-1, Load);

      if (EnzymePrintType) {
        llvm::errs() << "padding load ";
        if (MST)
          Load->print(llvm::errs(), *MST);
        else
          llvm::errs() << *Load;
        if (!AllPadding)
          llvm::errs() << " bytes " << Padding.str();
        llvm::errs() << "\n";
      }
      updateAnalysis(Load, Padding, Load);
      Changed = true;
    }
  }
  return Changed;
}

void TypeAnalyzer::acceptHypothesis(PHINode *phi, const TypeTree &Result,
                                    TypeAnalyzer &trial) {
  updateAnalysis(phi, Result, phi);

  // Besides what the trial found, offer every value its own tree: updating a
  // value with a tree also brings the tree into canonical form. Leave out the
  // values for which that did nothing before and that nothing has accessed
  // since, as it would do nothing again. Go through them in the order of the
  // map, which is that of their addresses.
  SmallVector<Value *, 16> values;
  for (auto &pair : trial.analysis)
    values.push_back(pair.first);
  llvm::append_range(values, analysis.getTouched());
  llvm::sort(values, std::less<Value *>());
  values.erase(std::unique(values.begin(), values.end()), values.end());

  for (Value *val : values) {
    auto found = trial.analysis.find(val);
    if (found == trial.analysis.end())
      continue;
    updateAnalysis(val, found->second, phi);
    // A value that now has the offered tree already contains the canonical form
    // of it. Without strict aliasing, whether an update applies depends on phi.
    auto now = analysis.find(val);
    if (EnzymeStrictAliasing && now != analysis.end() &&
        now->second == found->second)
      analysis.settle(val);
  }
}

static int countAddresses(const SCEV *S, TypeAnalyzer &TA);

TypeTree TypeAnalyzer::carriedAddress(PHINode &phi) {
  auto &DL = fntypeinfo.Function->getParent()->getDataLayout();

  // Every value that reaches phi is either known to be a pointer, or a value
  // on the way from one to phi that is a pointer if what it is computed from
  // is. By induction over the iterations phi is then a pointer, too. Loops may
  // be nested, so follow other PHIs as well.
  SmallPtrSet<Value *, 8> seen;
  seen.insert(&phi);
  SmallVector<Value *, 8> todo(phi.incoming_values());
  TypeTree Result;
  bool found = false;
  // Whether the address is still in the object that it started in. An integer
  // may also be the distance to another object, which holds something else.
  bool sameObject = true;
  // An integer that holds an address with its sign reversed, as `offset - src`,
  // makes a distance of an address.
  auto isOffset = [&](Value *V) {
    return isa<ConstantInt>(V) ||
           (getAnalysis(V).Inner0() == BaseType::Integer &&
            SE.isSCEVable(V->getType()) &&
            countAddresses(SE.getSCEV(V), *this) == 0);
  };
  // As in visitBinaryOperation, a large constant may be an address itself.
  auto isSmall = [](Value *V) {
    auto *CI = dyn_cast<ConstantInt>(V);
    return CI && (CI->isNegative() || CI->getLimitedValue() <= 4096);
  };
  while (!todo.empty()) {
    Value *V = todo.pop_back_val();
    if (!seen.insert(V).second)
      continue;

    const TypeTree &Known = getAnalysis(V);
    if (Known.isKnown()) {
      if (Known.Inner0() != BaseType::Pointer)
        return TypeTree();
      // The address moves, so keep only what holds at every offset from it.
      bool Legal = true;
      TypeTree Kept = Known.KeepMinusOne(Legal);
      if (!Legal)
        return TypeTree();
      if (found)
        Result &= Kept;
      else
        Result = std::move(Kept);
      found = true;
      continue;
    }

    if (auto *PN = dyn_cast<PHINode>(V)) {
      todo.append(PN->op_begin(), PN->op_end());
      continue;
    }
    if (auto *SI = dyn_cast<SelectInst>(V)) {
      todo.push_back(SI->getTrueValue());
      todo.push_back(SI->getFalseValue());
      continue;
    }
    if (isa<FreezeInst>(V)) {
      todo.push_back(cast<FreezeInst>(V)->getOperand(0));
      continue;
    }
    if (isa<IntToPtrInst>(V) || isa<PtrToIntInst>(V) || isa<BitCastInst>(V)) {
      auto *Cast = cast<CastInst>(V);
      Type *From = Cast->getSrcTy();
      Type *To = Cast->getDestTy();
      if (From->isVectorTy() || To->isVectorTy() ||
          DL.getTypeSizeInBits(From) != DL.getTypeSizeInBits(To))
        return TypeTree();
      todo.push_back(Cast->getOperand(0));
      continue;
    }
    if (auto *gep = dyn_cast<GEPOperator>(V)) {
      if (!gepKeepsPointer(*gep))
        return TypeTree();
      if (!gep->isInBounds() && !gep->hasAllConstantIndices()) {
        for (Value *Idx : gep->indices())
          if (!isOffset(Idx))
            return TypeTree();
        sameObject = false;
      }
      todo.push_back(gep->getPointerOperand());
      continue;
    }
    if (auto *BO = dyn_cast<BinaryOperator>(V)) {
      Value *LHS = BO->getOperand(0);
      Value *RHS = BO->getOperand(1);
      if ((BO->getOpcode() == BinaryOperator::Add ||
           (BO->getOpcode() == BinaryOperator::Sub &&
            (isSmall(RHS) || !isa<ConstantInt>(RHS)))) &&
          isOffset(RHS)) {
        sameObject &= isSmall(RHS);
        todo.push_back(LHS);
        continue;
      }
      if (BO->getOpcode() == BinaryOperator::Add && isOffset(LHS)) {
        sameObject &= isSmall(LHS);
        todo.push_back(RHS);
        continue;
      }
    }
    return TypeTree();
  }
  // Null alone, whose contents are `Anything`, says nothing: a loop may count
  // up from it.
  if (Result.Inner0() != BaseType::Pointer ||
      Result[{-1, -1}] == BaseType::Anything)
    return TypeTree();
  if (!sameObject)
    return TypeTree(BaseType::Pointer).Only(-1, &phi);
  return Result;
}

void TypeAnalyzer::runPHIHypotheses() {
  if (PHIRecur)
    return;
  bool Changed;
  do {
    Changed = false;
    for (BasicBlock &BB : *fntypeinfo.Function) {
      for (Instruction &inst : BB) {
        if (interprocedural.retryPending)
          return;
        if (PHINode *phi = dyn_cast<PHINode>(&inst)) {
          // An address carried as an integer that is only used by masked
          // accesses: those do not say that it is a pointer, as an access
          // whose mask is false accepts any address.
          if (direction & DOWN && phi->getType()->isIntegerTy() &&
              !getAnalysis(phi).isKnown()) {
            TypeTree Address = carriedAddress(*phi);
            if (Address.isKnown()) {
              if (EnzymePrintType)
                llvm::errs() << "carried address " << Address.str() << " types "
                             << *phi << "\n";
              updateAnalysis(phi, Address, phi);
              Changed |= getAnalysis(phi).isKnown();
            }
          }

          if (direction & DOWN && phi->getType()->isIntOrIntVectorTy() &&
              !getAnalysis(phi).isKnown()) {
            // Assume that this is an integer, does that mean we can prove that
            // the incoming operands are integral

            TypeAnalyzer tmpAnalysis(fntypeinfo, interprocedural,
                                     notForAnalysis, *this, DOWN, phi);
            tmpAnalysis.intseen = intseen;
            tmpAnalysis.analysis.startFrom(analysis);
            tmpAnalysis.analysis[phi] =
                TypeTree(BaseType::Integer).Only(-1, phi);
            for (auto U : phi->users()) {
              if (auto I = dyn_cast<Instruction>(U)) {
                tmpAnalysis.visit(*I);
              }
            }
            tmpAnalysis.run();
            if (!tmpAnalysis.Invalid) {
              TypeTree Result = tmpAnalysis.getAnalysis(phi);
              for (auto &op : phi->incoming_values()) {
                Result &= tmpAnalysis.getAnalysis(op);
              }
              if (Result == TypeTree(BaseType::Integer).Only(-1, phi) ||
                  Result == TypeTree(BaseType::Anything).Only(-1, phi)) {
                acceptHypothesis(phi, Result, tmpAnalysis);
                Changed = true;
              }
            }
          }

          if (direction & DOWN && phi->getType()->isFPOrFPVectorTy() &&
              !getAnalysis(phi).isKnown()) {
            // Assume that this is an integer, does that mean we can prove that
            // the incoming operands are integral
            TypeAnalyzer tmpAnalysis(fntypeinfo, interprocedural,
                                     notForAnalysis, *this, DOWN, phi);
            tmpAnalysis.intseen = intseen;
            tmpAnalysis.analysis.startFrom(analysis);
            tmpAnalysis.analysis[phi] =
                TypeTree(phi->getType()->getScalarType()).Only(-1, phi);
            for (auto U : phi->users()) {
              if (auto I = dyn_cast<Instruction>(U)) {
                tmpAnalysis.visit(*I);
              }
            }
            tmpAnalysis.run();
            if (!tmpAnalysis.Invalid) {
              TypeTree Result = tmpAnalysis.getAnalysis(phi);
              for (auto &op : phi->incoming_values()) {
                Result &= tmpAnalysis.getAnalysis(op);
              }
              if (Result ==
                      TypeTree(phi->getType()->getScalarType()).Only(-1, phi) ||
                  Result == TypeTree(BaseType::Anything).Only(-1, phi)) {
                acceptHypothesis(phi, Result, tmpAnalysis);
                Changed = true;
              }
            }
          }
        }
      }
    }
  } while (Changed);
  return;
}

void TypeAnalyzer::run() {

  TimeTraceScope timeScope("Type Analysis", fntypeinfo.Function->getName());

  // This function runs a full round of type analysis.
  // This works by doing two stages of analysis,
  // with a "deduced integer types for unused" values
  // sandwiched in-between. This is done because we only
  // perform that check for values without types.
  //
  // For performance reasons in each round of type analysis
  // only analyze any call instances after all other potential
  // updates have been done. This is to minimize the number
  // of expensive interprocedural analyses
  std::deque<CallBase *> pendingCalls;

  do {
    while (!Invalid && !interprocedural.retryPending && workList.size()) {
      auto todo = *workList.begin();
      workList.erase(workList.begin());
      if (auto call = dyn_cast<CallBase>(todo)) {
        StringRef funcName = getFuncNameFromCall(call);
        auto ci = getFunctionFromCall(call);
        if (ci && !ci->empty()) {
          if (interprocedural.CustomRules.find(funcName) ==
              interprocedural.CustomRules.end()) {
            pendingCalls.push_back(call);
            continue;
          }
        }
      }
      visitValue(*todo);
    }

    if (pendingCalls.size() > 0 && !interprocedural.retryPending) {
      auto todo = pendingCalls.front();
      pendingCalls.pop_front();
      visitValue(*todo);
      continue;
    } else
      break;

  } while (1);

  if (interprocedural.retryPending)
    return;

  runPHIHypotheses();

  do {

    while (!Invalid && !interprocedural.retryPending && workList.size()) {
      auto todo = *workList.begin();
      workList.erase(workList.begin());
      if (auto ci = dyn_cast<CallBase>(todo)) {
        pendingCalls.push_back(ci);
        continue;
      }
      visitValue(*todo);
    }

    if (pendingCalls.size() > 0 && !interprocedural.retryPending) {
      auto todo = pendingCalls.front();
      pendingCalls.pop_front();
      visitValue(*todo);
      continue;
    } else
      break;

  } while (1);

  // Like the hypotheses above, declared pointee types only fill in what every
  // other source of types left unknown, so they come last. They are
  // considered once: the second run propagates what they added. Padding
  // loads come after what declared pointees add has propagated.
  if (!interprocedural.retryPending &&
      (considerDeclaredPointees() || considerPaddingLoads()))
    run();
}

void TypeAnalyzer::visitValue(Value &val) {
  if (auto CE = dyn_cast<ConstantExpr>(&val)) {
    visitConstantExpr(*CE);
  }

  if (isa<Constant>(&val)) {
    return;
  }

  if (!isa<Argument>(&val) && !isa<Instruction>(&val))
    return;

  if (auto *FPMO = dyn_cast<FPMathOperator>(&val)) {
    if (FPMO->getOpcode() == Instruction::FNeg) {
      Value *op = FPMO->getOperand(0);
      auto ty = op->getType()->getScalarType();
      assert(ty->isFloatingPointTy());
      ConcreteType dt(ty);
      updateAnalysis(op, TypeTree(ty).Only(-1, nullptr),
                     cast<Instruction>(&val));
      updateAnalysis(FPMO, TypeTree(ty).Only(-1, nullptr),
                     cast<Instruction>(&val));
      return;
    }
  }

  if (auto inst = dyn_cast<Instruction>(&val)) {
    visit(*inst);
  }
}

void TypeAnalyzer::visitConstantExpr(ConstantExpr &CE) {
  if (CE.isCast()) {
    if (direction & DOWN)
      updateAnalysis(&CE, getAnalysis(CE.getOperand(0)), &CE);
    if (direction & UP)
      updateAnalysis(CE.getOperand(0), getAnalysis(&CE), &CE);
    return;
  }
  if (CE.getOpcode() == Instruction::GetElementPtr) {
    visitGEPOperator(*cast<GEPOperator>(&CE));
    return;
  }
  auto I = CE.getAsInstruction();
  insertBeforeInst(I, fntypeinfo.Function->getEntryBlock().getTerminator());
  analysis[I] = analysis[&CE];
  visit(*I);
  updateAnalysis(&CE, analysis[I], &CE);
  analysis.erase(I);
  if (workList.remove(I)) {
    workList.insert(&CE);
  }
  SE.forgetValue(I);
  I->eraseFromParent();
}

static bool holdsNumberBeside(const DataLayout &dl, Type *T,
                              const TypeTree &TT);

static bool partlyKnown(const DataLayout &dl, Type *T, const TypeTree &TT);

void TypeAnalyzer::visitCmpInst(CmpInst &cmp) {
  // No directionality check needed as always true
  updateAnalysis(&cmp, TypeTree(BaseType::Integer).Only(-1, &cmp), &cmp);
  if (direction & UP) {
    // An address that is only used as an integer, such as a uintptr_t in a
    // bounds check, can be compared with a value known to be an integer. That
    // makes neither the address an integer nor the other value a pointer.
    auto isIntegerOnlyAddress = [&](Value *Address, Value *Other) {
      return Address->getType()->isIntOrIntVectorTy() &&
             !isa<Constant>(Address) &&
             getAnalysis(Address).Inner0() == BaseType::Pointer &&
             getAnalysis(Other).Inner0() == BaseType::Integer &&
             mustRemainInteger(Address);
    };
    if (isIntegerOnlyAddress(cmp.getOperand(0), cmp.getOperand(1)) ||
        isIntegerOnlyAddress(cmp.getOperand(1), cmp.getOperand(0)))
      return;
    // What the first byte of the other operand holds says nothing about an
    // integer that is known to hold a number beside other values.
    auto &dl = fntypeinfo.Function->getParent()->getDataLayout();
    for (int i = 0; i < 2; ++i) {
      Value *op = cmp.getOperand(i);
      if (holdsNumberBeside(dl, op->getType(), getAnalysis(op)))
        continue;
      // Nor, byte by byte, about one with bytes of which nothing is known yet.
      if (interprocedural.byByte && !isa<Constant>(op) &&
          partlyKnown(dl, op->getType(), getAnalysis(op)))
        continue;
      updateAnalysis(
          op,
          TypeTree(getAnalysis(cmp.getOperand(1 - i)).Inner0().PurgeAnything())
              .Only(-1, &cmp),
          &cmp);
    }
  }
}

void TypeAnalyzer::visitAllocaInst(AllocaInst &I) {
  // No directionality check needed as always true
  updateAnalysis(I.getArraySize(), TypeTree(BaseType::Integer).Only(-1, &I),
                 &I);

  auto ptr = TypeTree(BaseType::Pointer);

  if (auto CI = dyn_cast<ConstantInt>(I.getArraySize())) {
    auto &DL = I.getParent()->getParent()->getParent()->getDataLayout();
    auto LoadSize = CI->getZExtValue() *
                    (DL.getTypeSizeInBits(I.getAllocatedType()) + 7) / 8;
    // Only propagate mappings in range that aren't "Anything" into the pointer
    ptr |= getAnalysis(&I).Lookup(LoadSize, DL);
  }
  updateAnalysis(&I, ptr.Only(-1, &I), &I);
}

bool TypeAnalyzer::checkHypothesisPointerOperand(Value *Ptr, Instruction *I) {
  if (!PHIRecur)
    return true;

  TypeTree PtrTree = getAnalysis(Ptr);
  auto CT = PtrTree.Inner0();
  if (!CT.isKnown() || CT == BaseType::Pointer || CT == BaseType::Anything)
    return true;

  if (getBaseObject(Ptr) != PHIRecur)
    return true;

  // During runPHIHypotheses, the address operand of a memory operation rooted
  // at PHIRecur became a concrete non-pointer (e.g. speculating that
  //   %p = phi i64 [ %ptrtoint, %bb0 ], [ 8, %bb1 ]  ; Rust NonNull::dangling
  // is an Integer and forwarding Integer through inttoptr/gep to a
  // dereference). Memory operations only constrain their address in the UP
  // direction, so the DOWN-only hypothesis analyzer refutes the guess here.
  if (EnzymePrintType) {
    llvm::errs() << " illegal non-pointer address " << PtrTree.str()
                 << " in PHI hypothesis ";
    PHIRecur->print(llvm::errs(), *MST);
    llvm::errs() << " for ";
    I->print(llvm::errs(), *MST);
    llvm::errs() << "\n";
  }
  Invalid = true;
  return false;
}

// A pointer in Julia's boxed array storage identifies an object. Elements
// in this buffer can have different concrete Julia types.
static bool boxedJuliaElement(Value *address, Value *value) {
  auto *ty = dyn_cast<PointerType>(value->getType());
  return ty && ty->getAddressSpace() == 10 &&
         address->getType()->getPointerAddressSpace() == 13;
}

/// The address of a pointer whose pointee can differ between the objects
/// that hold it: it holds a pointer, and nothing is known of what that
/// pointer points to.
static TypeTree opaquePointerSlot(Instruction &I) {
  auto address = TypeTree(BaseType::Pointer);
  address |= TypeTree(BaseType::Pointer).Only(0, &I);
  return address.Only(-1, &I);
}

/// Whether \p Name is the TBAA type name Clang 20 and later give a pointer
/// after its pointee (CodeGenTBAA::getTypeInfoHelper): "p1 double",
/// "p1 _ZTS5owner", or "any p2 pointer" for a pointer to a type-erased one.
static bool namesPointerPointee(StringRef Name) {
  Name.consume_front("any ");
  unsigned Depth = 0;
  return Name.consume_front("p") && !Name.consumeInteger(10, Depth) &&
         Depth != 0 && Name.consume_front(" ");
}

bool TypeAnalysis::namesPointeesInTBAA(const Module &M) {
  auto Found = pointeeNamingTBAA.find(&M);
  if (Found != pointeeNamingTBAA.end())
    return Found->second;

  bool Names = false;
  for (const Function &F : M) {
    for (const BasicBlock &BB : F) {
      for (const Instruction &I : BB) {
        auto *Tag = I.getMetadata(LLVMContext::MD_tbaa);
        if (!Tag)
          continue;
        Names = namesPointerPointee(getAccessTypeNameTBAA(Tag));
        // A record whose own pointer fields the module never reads alone
        // still lists their types.
        if (!Names && isStructPathTBAA(Tag))
          if (auto *Base = TBAAStructTagNode(Tag).getBaseType()) {
            TBAAStructTypeNode Record(Base);
            for (unsigned i = 0, e = Record.getNumFields(); i < e && !Names;
                 ++i)
              if (auto *Id = dyn_cast<MDString>(Record.getFieldType(i).getId()))
                Names = namesPointerPointee(Id->getString());
          }
        if (Names)
          break;
      }
      if (Names)
        break;
    }
    if (Names)
      break;
  }
  return pointeeNamingTBAA[&M] = Names;
}

bool TypeAnalyzer::deferConflict() {
  // Only a query under way starts again. An update made after its analysis
  // finished (a later query of a constant expression) reports as before.
  if (!EnzymeTypeAnalysisRetry || interprocedural.queryDepth == 0 ||
      interprocedural.nextAttempt() == 0)
    return false;
  if (EnzymePrintType)
    llvm::errs() << "type conflict at memory retry step "
                 << interprocedural.memoryRetry << " in "
                 << fntypeinfo.Function->getName()
                 << ": the query starts again at the next step\n";
  interprocedural.retryPending = true;
  return true;
}

bool TypeAnalyzer::typeErasedPointerSlot(Instruction &I, Value *V) {
  // Without names for pointees every pointer is an `any pointer`, so the tag
  // says nothing about what the pointer may point to. With them, `any
  // pointer` is a `void *`, a function pointer, or a pointer to a record
  // without a name (`typedef struct {...} T`): only the first holds objects
  // of different types, and the others lose nothing a load does not recover.
  return V->getType()->isPointerTy() &&
         getAccessTypeNameTBAA(I.getMetadata(LLVMContext::MD_tbaa)) ==
             "any pointer" &&
         interprocedural.namesPointeesInTBAA(*I.getModule());
}

void TypeAnalyzer::visitLoadInst(LoadInst &I) {
  if (!checkHypothesisPointerOperand(I.getPointerOperand(), &I))
    return;

  if (I.getMetadata("enzyme_opaque_element") &&
      boxedJuliaElement(I.getPointerOperand(), &I)) {
    if (direction & UP)
      updateAnalysis(I.getPointerOperand(), opaquePointerSlot(I), &I);
    if (direction & DOWN)
      updateAnalysis(&I, TypeTree(BaseType::Pointer).Only(-1, &I), &I);
    return;
  }

  auto &DL = I.getParent()->getParent()->getParent()->getDataLayout();
  auto LoadSize = (DL.getTypeSizeInBits(I.getType()) + 7) / 8;

  // At memoryRetry step 2 a load and the place exchange only what kind each
  // loaded byte is (TypeTree::KindsOnly): one place read back as pointers to
  // objects of different layouts does not merge them.
  bool kindsOnly = interprocedural.memoryRetry >= 2;
  if (direction & UP) {
    // Only propagate mappings in range that aren't "Anything" into the pointer
    auto ptr = getAnalysis(&I).PurgeAnything().ShiftIndices(
        DL, /*start*/ 0, LoadSize, /*addOffset*/ 0);
    if (kindsOnly)
      ptr = ptr.KindsOnly();
    ptr |= TypeTree(BaseType::Pointer);
    updateAnalysis(I.getOperand(0), ptr.Only(-1, &I), &I);
  }
  // A conflict the update above left to a later memoryRetry step
  // (deferConflict) leaves the address with the type it had, which need not
  // be a pointer: a pointer loaded from a place that another use reads as a
  // double, as one Julia value of a union type is a boxed Float64 on one path
  // and an Array on another. The query starts again at the next step, so
  // read nothing through the address.
  if (interprocedural.retryPending)
    return;
  if (direction & DOWN) {
    auto loaded = getAnalysis(I.getOperand(0)).Lookup(LoadSize, DL);
    if (kindsOnly)
      loaded = loaded.KindsOnly();
    updateAnalysis(&I, loaded, &I);
  }
}

void TypeAnalyzer::visitStoreInst(StoreInst &I) {
  auto &DL = I.getParent()->getParent()->getParent()->getDataLayout();
  auto StoreSize =
      (DL.getTypeSizeInBits(I.getValueOperand()->getType()) + 7) / 8;

  // Rust specific rule, if storing an integer equal to the alignment
  // of a store, assuming nothing (or assume it is a pointer)
  // https://doc.rust-lang.org/src/core/ptr/non_null.rs.html#70-78
  if (RustTypeRules)
    if (auto CI = dyn_cast<ConstantInt>(I.getValueOperand())) {
      auto alignment = I.getAlign().value();

      if (CI->getLimitedValue() == alignment) {
        return;
      }
    }

  if (!checkHypothesisPointerOperand(I.getPointerOperand(), &I))
    return;

  if (I.getMetadata("enzyme_opaque_element") &&
      boxedJuliaElement(I.getPointerOperand(), I.getValueOperand())) {
    if (direction & UP) {
      updateAnalysis(I.getPointerOperand(), opaquePointerSlot(I), &I);
      updateAnalysis(I.getValueOperand(),
                     TypeTree(BaseType::Pointer).Only(-1, &I), &I);
    }
    return;
  }

  // A `void *` field of a C or C++ record can hold objects of different
  // layouts over time, as a list owning a `double` array and an `int64_t`
  // array through `void *data` does. Storing a pointer there records only
  // that the field holds a pointer, so the layouts of the objects stored
  // through it are not merged into one. The stored pointer still takes the
  // type the field has, and a load through the field still exchanges types
  // with it: a typed read there is what types an untyped copy of the same
  // field elsewhere (a generic vector grown with memcpy).
  if (typeErasedPointerSlot(I, I.getValueOperand())) {
    if (direction & UP) {
      updateAnalysis(I.getPointerOperand(), opaquePointerSlot(I), &I);
      // The query under way starts again at a later step (deferConflict),
      // and the address may not be a pointer: see visitLoadInst
      if (interprocedural.retryPending)
        return;
      updateAnalysis(I.getValueOperand(),
                     getAnalysis(I.getPointerOperand())
                         .Lookup(StoreSize, DL, /*skipAnything*/ true),
                     &I);
    }
    return;
  }

  // Only propagate mappings in range that aren't "Anything" into the pointer
  auto ptr = TypeTree(BaseType::Pointer);
  auto purged = getAnalysis(I.getValueOperand())
                    .PurgeAnything()
                    .ShiftIndices(DL, /*start*/ 0, StoreSize, /*addOffset*/ 0)
                    .ReplaceMinus();
  // From memoryRetry step 1 a store tells the place only what kind each
  // stored byte is (TypeTree::KindsOnly), as the type-erased rule above does:
  // one place that holds pointers to objects of different layouts over time
  // does not merge them. The value still takes the place's type below.
  if (interprocedural.memoryRetry >= 1)
    purged = purged.KindsOnly();
  ptr |= purged;

  if (direction & UP) {
    updateAnalysis(I.getPointerOperand(), ptr.Only(-1, &I), &I);
    // The query under way starts again at a later step (deferConflict), and
    // the address may not be a pointer: see visitLoadInst
    if (interprocedural.retryPending)
      return;

    // Note that we also must purge anything from ptr => value in case we store
    // to a nullptr which has type [-1, -1]: Anything. While storing to a
    // nullptr is obviously bad, this doesn't mean the value we're storing is an
    // Anything
    updateAnalysis(I.getValueOperand(),
                   getAnalysis(I.getPointerOperand())
                       .Lookup(StoreSize, DL, /*skipAnything*/ true),
                   &I);
  }
}

// Give a list of sets representing the legal set of values at a given index
// return a set of all possible combinations of those values
template <typename T>
std::set<SmallVector<T, 4>> getSet(ArrayRef<std::set<T>> todo, size_t idx) {
  assert(idx < todo.size());
  std::set<SmallVector<T, 4>> out;
  if (idx == 0) {
    for (auto val : todo[0]) {
      out.insert({val});
    }
    return out;
  }

  auto old = getSet(todo, idx - 1);
  for (const auto &oldv : old) {
    for (auto val : todo[idx]) {
      auto nex = oldv;
      nex.push_back(val);
      out.insert(nex);
    }
  }
  return out;
}

// What `V` is in an iteration of AR's loop in which the induction `AR` equals
// `C`: the loop's other inductions with the same step are a fixed distance from
// AR, so they are known then too. Other values are returned as they are.
static const SCEV *valueWhere(Value *V, const SCEVAddRecExpr *AR, const SCEV *C,
                              ScalarEvolution &SE) {
  auto *S = SE.getSCEV(V);
  auto *L = AR->getLoop();
  if (S->getType() != AR->getType() || SE.isLoopInvariant(S, L))
    return S;
  auto *Distance = SE.getMinusSCEV(S, AR);
  if (SE.isLoopInvariant(Distance, L))
    return SE.getAddExpr(C, Distance);
  return S;
}

// Whether the condition `Cond` cannot be `Taken` in an iteration in which the
// induction `AR` equals `C`.
static bool conditionExcludes(Value *Cond, bool Taken, const SCEVAddRecExpr *AR,
                              const SCEV *C, ScalarEvolution &SE,
                              unsigned Depth = 0) {
  using namespace PatternMatch;
  if (Depth > 6)
    return false;
  Value *A, *B;
  if (match(Cond, m_Not(m_Value(A))))
    return conditionExcludes(A, !Taken, AR, C, SE, Depth + 1);
  bool IsAnd = match(Cond, m_LogicalAnd(m_Value(A), m_Value(B)));
  if (IsAnd || match(Cond, m_LogicalOr(m_Value(A), m_Value(B)))) {
    // A true `and` needs both operands true, a false `or` both false, so one
    // operand that cannot be so is enough. Otherwise either operand will do.
    bool First = conditionExcludes(A, Taken, AR, C, SE, Depth + 1);
    if (First == (IsAnd == Taken))
      return First;
    return conditionExcludes(B, Taken, AR, C, SE, Depth + 1);
  }
  if (auto *CI = dyn_cast<ConstantInt>(Cond))
    return CI->isOne() != Taken;
  if (auto *PN = dyn_cast<PHINode>(Cond)) {
    // The conditions merged inside the iteration. The loop's header would merge
    // those of the iteration before. A phi can have many inputs, so use up most
    // of the depth: a phi of phis is not followed.
    auto *L = AR->getLoop();
    if (!L->contains(PN) || PN->getParent() == L->getHeader())
      return false;
    for (Value *In : PN->incoming_values())
      if (!conditionExcludes(In, Taken, AR, C, SE, Depth + 4))
        return false;
    return true;
  }
  auto *Cmp = dyn_cast<ICmpInst>(Cond);
  if (!Cmp || !Cmp->getOperand(0)->getType()->isIntegerTy())
    return false;
  auto *LHS = valueWhere(Cmp->getOperand(0), AR, C, SE);
  auto *RHS = valueWhere(Cmp->getOperand(1), AR, C, SE);
  // A comparison of values that do not follow AR says nothing about C.
  if (LHS == SE.getSCEV(Cmp->getOperand(0)) &&
      RHS == SE.getSCEV(Cmp->getOperand(1)))
    return false;
  return SE.isKnownPredicate(
      Taken ? Cmp->getInversePredicate() : Cmp->getPredicate(), LHS, RHS);
}

// Whether the end of `From` cannot lead to `To` in an iteration in which the
// induction `AR` equals `C`.
static bool edgeExcludes(BasicBlock *From, BasicBlock *To,
                         const SCEVAddRecExpr *AR, const SCEV *C,
                         ScalarEvolution &SE) {
  auto *T = From->getTerminator();
  if (isConditionalBranch(T))
    return T->getSuccessor(0) != T->getSuccessor(1) &&
           conditionExcludes(getBranchCondition(T), T->getSuccessor(0) == To,
                             AR, C, SE);
  if (auto *SI = dyn_cast<SwitchInst>(T))
    if (auto *V =
            dyn_cast<SCEVConstant>(valueWhere(SI->getCondition(), AR, C, SE)))
      return SI->findCaseValue(V->getValue())->getCaseSuccessor() != To;
  return false;
}

// Whether `BB`, a block of AR's loop other than its header, is never entered in
// an iteration in which the induction `AR` equals `C`.
//
// ScalarEvolution answers that from the conditions on the one path into BB, up
// to the nearest block with several predecessors, and reads no switch. A
// compiler repeats a condition on every path into such a block when it threads
// the paths around one another, so also follow each path back through the
// iteration: BB is entered with C only if some path reaches the loop's header
// without passing a branch or switch that rules C out.
static bool excludedByGuards(BasicBlock *BB, const SCEVAddRecExpr *AR,
                             const SCEV *C, ScalarEvolution &SE) {
  if (SE.isBasicBlockEntryGuardedByCond(BB, ICmpInst::ICMP_NE, AR, C))
    return true;
  auto *L = AR->getLoop();
  SmallPtrSet<BasicBlock *, 8> Seen;
  SmallVector<BasicBlock *, 8> Todo;
  Seen.insert(BB);
  Todo.push_back(BB);
  while (!Todo.empty()) {
    auto *To = Todo.pop_back_val();
    if (To == L->getHeader())
      return false;
    for (auto *From : predecessors(To)) {
      // Only an unreachable block can enter the loop past its header.
      if (!L->contains(From) || Seen.count(From) ||
          edgeExcludes(From, To, AR, C, SE))
        continue;
      Seen.insert(From);
      Todo.push_back(From);
    }
  }
  return true;
}

// For a loop index whose trip count is not a constant, knownIntegralValues
// gives only the start value: a representative of the values the index takes,
// not all of them. A branch that guards a getelementptr inside the loop can
// rule that representative out, as `if (i > 1) out[i - 2]` does in a loop from
// i = 1. Typing the getelementptr at an offset it never addresses can then
// read another field of the same allocation, such as a header stored in front
// of the elements, and conflict with what the getelementptr is used as.
//
// Keep only the values of `idx` that the conditions guarding the entry of
// `at`'s block allow. If they rule out every value, take the first later
// value of the induction (within MaxIntOffset) that they allow instead. If
// there is none, return no value, which leaves the offset unknown.
static std::set<int> guardAllowedIndices(Value *idx, const std::set<int> &vals,
                                         Instruction *at, ScalarEvolution &SE) {
  if (!at || vals.empty() || !SE.isSCEVable(idx->getType()))
    return vals;
  auto *AR = dyn_cast<SCEVAddRecExpr>(SE.getSCEV(idx));
  auto *BB = at->getParent();
  // The header is entered once per iteration with every value of the
  // induction, so no condition guards it against one of them.
  if (!AR || !AR->getLoop()->contains(BB) || AR->getLoop()->getHeader() == BB)
    return vals;
  auto excluded = [&](int64_t v) {
    auto *C = SE.getConstant(idx->getType(), (uint64_t)v, /*isSigned*/ true);
    return excludedByGuards(BB, AR, C, SE);
  };
  std::set<int> allowed;
  for (auto v : vals)
    if (!excluded(v))
      allowed.insert(v);
  if (!allowed.empty() || !AR->isAffine())
    return allowed;
  for (int k = 1; k <= MaxIntOffset; k++) {
    auto *V = dyn_cast<SCEVConstant>(AR->evaluateAtIteration(
        SE.getConstant(AR->getType(), k, /*isSigned*/ false), SE));
    if (!V || V->getAPInt().getSignificantBits() > 64)
      break;
    int64_t v = V->getAPInt().getSExtValue();
    if (v < 0 || v > MaxIntOffset)
      break;
    if (!excluded(v)) {
      allowed.insert(v);
      break;
    }
  }
  return allowed;
}

/// Return true when Ptr is guaranteed to point to a non-null allocated object
/// (so it cannot be null or an integer offset cast via inttoptr).
static bool isProvablyNonNullObject(const Value *Ptr, const Function *F) {
  if (!Ptr->getType()->isPointerTy())
    return false;
  if (NullPointerIsDefined(F, Ptr->getType()->getPointerAddressSpace()))
    return false;
  const Value *Base = Ptr->stripInBoundsOffsets();
  if (!Base->getType()->isPointerTy() ||
      NullPointerIsDefined(F, Base->getType()->getPointerAddressSpace()))
    return false;
  if (isa<AllocaInst>(Base))
    return true;
  if (auto *GO = dyn_cast<GlobalObject>(Base))
    return !GO->isAbsoluteSymbolRef() && !GO->hasExternalWeakLinkage();
  if (auto *A = dyn_cast<Argument>(Base))
    return A->getDereferenceableBytes() > 0 ||
           A->getPointeeInMemoryValueType() != nullptr;
  if (auto *CB = dyn_cast<CallBase>(Base))
    return CB->getRetDereferenceableBytes() > 0;
  if (auto *LI = dyn_cast<LoadInst>(Base))
    if (MDNode *MD = LI->getMetadata(LLVMContext::MD_dereferenceable))
      return mdconst::extract<ConstantInt>(MD->getOperand(0))
                 ->getLimitedValue() > 0;
  return false;
}

void TypeAnalyzer::visitGetElementPtrInst(GetElementPtrInst &gep) {
  visitGEPOperator(*cast<GEPOperator>(&gep));
}

/// How many bytes behind a GEP's result its uses read or write, when every use
/// is a load or a store through it, or a memory intrinsic of constant length
/// on it, directly or through pointer casts; -1 when a use may reach further,
/// as a call, a phi or another GEP can. The GEP then needs only that much of
/// its base object's layout.
static int accessedExtent(const GEPOperator &gep, const DataLayout &DL) {
  auto inst = dyn_cast<GetElementPtrInst>(&gep);
  if (!inst)
    return -1;
  uint64_t extent = 0;
  unsigned casts = 0;
  SmallVector<const Instruction *, 2> todo = {inst};
  while (!todo.empty()) {
    auto cur = todo.pop_back_val();
    for (const Use &U : cur->uses()) {
      auto user = U.getUser();
      uint64_t size;
      if (auto LI = dyn_cast<LoadInst>(user)) {
        size = (DL.getTypeSizeInBits(LI->getType()) + 7) / 8;
      } else if (auto SI = dyn_cast<StoreInst>(user)) {
        if (U.getOperandNo() != SI->getPointerOperandIndex())
          return -1;
        size =
            (DL.getTypeSizeInBits(SI->getValueOperand()->getType()) + 7) / 8;
      } else if (auto MI = dyn_cast<MemIntrinsic>(user)) {
        auto len = dyn_cast<ConstantInt>(MI->getLength());
        if (!len)
          return -1;
        size = len->getLimitedValue();
      } else if (isa<BitCastInst>(user) || isa<AddrSpaceCastInst>(user)) {
        if (!user->getType()->isPointerTy() || ++casts > 8)
          return -1;
        todo.push_back(cast<Instruction>(user));
        continue;
      } else {
        return -1;
      }
      extent = std::max(extent, size);
    }
  }
  if (extent == 0 || extent > (uint64_t)std::numeric_limits<int>::max())
    return -1;
  return (int)extent;
}

/// The smaller of two byte bounds, where -1 means unbounded
static int smallerSize(int a, int b) {
  if (a == -1)
    return b;
  if (b == -1)
    return a;
  return std::min(a, b);
}

bool TypeAnalyzer::gepKeepsPointer(GEPOperator &gep) {
  // A pointer stays one if the GEP is in bounds, the pointer is a provably
  // non-null allocated object, or all indices are integral/unknown
  if (gep.isInBounds() ||
      isProvablyNonNullObject(gep.getPointerOperand(), fntypeinfo.Function))
    return true;
  for (auto I = gep.idx_begin(), E = gep.idx_end(); I != E; I++) {
    auto CT = getAnalysis(I->get()).Inner0();
    if (CT != BaseType::Integer && CT != BaseType::Anything)
      return false;
  }
  return true;
}

void TypeAnalyzer::visitGEPOperator(GEPOperator &gep) {
  auto inst = dyn_cast<Instruction>(&gep);
  if (isa<UndefValue>(gep.getPointerOperand())) {
    updateAnalysis(&gep, TypeTree(BaseType::Anything).Only(-1, inst), &gep);
    return;
  }
  if (isa<ConstantPointerNull>(gep.getPointerOperand())) {
    bool nonZero = false;
    bool legal = true;
    for (auto I = gep.idx_begin(), E = gep.idx_end(); I != E; I++) {
      auto ind = I->get();
      if (auto CI = dyn_cast<ConstantInt>(ind)) {
        if (!CI->isZero()) {
          nonZero = true;
          continue;
        }
      }
      auto CT = getAnalysis(ind).Inner0();
      if (CT == BaseType::Integer) {
        continue;
      }
      legal = false;
      break;
    }
    if (legal && nonZero) {
      updateAnalysis(&gep, TypeTree(BaseType::Integer).Only(-1, inst), &gep);
      return;
    }
  }
  if (auto GV = dyn_cast<GlobalVariable>(gep.getPointerOperand())) {
    // from julia code, do not propagate int to operands
    if (GV->getName() == "small_typeof" || GV->getName() == "jl_small_typeof") {
      TypeTree T;
      T.insert({-1}, BaseType::Pointer);
      T.insert({-1, -1}, BaseType::Pointer);
      updateAnalysis(&gep, T, &gep);
      return;
    }
  }

  if (gep.idx_begin() == gep.idx_end()) {
    if (direction & DOWN)
      updateAnalysis(&gep, getAnalysis(gep.getPointerOperand()), &gep);
    if (direction & UP)
      updateAnalysis(gep.getPointerOperand(), getAnalysis(&gep), &gep);
    return;
  }

  auto &DL = fntypeinfo.Function->getParent()->getDataLayout();

  // Not copied: only updated by the update of the pointer operand below, after
  // its last use.
  const TypeTree &pointerAnalysis = getAnalysis(gep.getPointerOperand());
  bool isNonNullObjectPtr =
      isProvablyNonNullObject(gep.getPointerOperand(), fntypeinfo.Function);

  // If we know that the pointer operand is indeed a pointer, then the indicies
  // must be integers Note that we can't do this if we don't know the pointer
  // operand is a pointer since doing 1[pointer] is legal
  //  sadly this still may not work since (nullptr)[fn] => fn where fn is
  //  pointer and not int (whereas nullptr is a pointer) However if we are
  //  inbounds you are only allowed to have nullptr[0] or nullptr[nullptr],
  //  making this valid
  // Assuming nullptr[nullptr] doesn't occur in practice, the following
  // is valid. We could make it always valid by checking the pointer
  // operand explicitly is a pointer.
  if (direction & UP) {
    bool has_non_const_idx = false;
    for (auto I = gep.idx_begin(), E = gep.idx_end(); I != E; I++) {
      auto ind = I->get();
      if (!isa<ConstantInt>(ind)) {
        has_non_const_idx = true;
        break;
      }
    }

    if (has_non_const_idx &&
        (gep.isInBounds() || isNonNullObjectPtr ||
         (!EnzymeStrictAliasing &&
          pointerAnalysis.Inner0() == BaseType::Pointer &&
          getAnalysis(&gep).Inner0() == BaseType::Pointer))) {
      for (auto I = gep.idx_begin(), E = gep.idx_end(); I != E; I++) {
        auto ind = I->get();
        updateAnalysis(ind, TypeTree(BaseType::Integer).Only(-1, inst), &gep);
      }
    }
  }

  // If one of these is known to be a pointer, propagate it
  if (!gepKeepsPointer(gep))
    return;

  // Find the offsets first: they decide which part of the record is needed.
  bool knownOffsets = true;
  auto BitWidth = DL.getIndexSizeInBits(gep.getPointerAddressSpace());

  APInt constOffset(BitWidth, 0);

#if LLVM_VERSION_MAJOR >= 20
  SmallMapVector<Value *, APInt, 4> VariableOffsets;
#else
  MapVector<Value *, APInt> VariableOffsets;
#endif
  bool legalOffset =
      collectOffset(&gep, DL, BitWidth, VariableOffsets, constOffset);
  (void)legalOffset;
  assert(legalOffset);

  // A type tree has no negative offsets, so a GEP that only steps back by a
  // constant, as for &a[i - 1] in
  //   %hi = getelementptr [4 x i8], ptr %a, i64 %i
  //   %e  = getelementptr i8, ptr %hi, i64 -4
  // is related to the base of the GEP it steps back from.
  Value *base = gep.getPointerOperand();
  bool rebased = false;
  if (VariableOffsets.empty() && constOffset.isNegative())
    if (auto prev = dyn_cast<GEPOperator>(base))
      if (prev->getNumIndices() != 0 &&
          prev->getPointerAddressSpace() == gep.getPointerAddressSpace() &&
          gepKeepsPointer(*prev) &&
          collectOffset(prev, DL, BitWidth, VariableOffsets, constOffset)) {
        base = prev->getPointerOperand();
        rebased = true;
      }

  SmallVector<std::set<int>, 4> idnext;

  SmallPtrSet<BasicBlock *, 1> previousLoopInductionHeaders;
  {
    Value *ptr = base;
    while (true) {
      if (auto gepop = dyn_cast<GEPOperator>(ptr)) {
        for (auto I = gepop->idx_begin(), E = gepop->idx_end(); I != E; I++) {
          SmallPtrSet<PHINode *, 1> seen;
          for (auto loopInd : findLoopIndices(*I, LI, DT, seen)) {
            previousLoopInductionHeaders.insert(loopInd);
          }
        }
        ptr = gepop->getPointerOperand();
        continue;
      }
      if (auto CI = dyn_cast<CastInst>(ptr)) {
        ptr = CI->getOperand(0);
        continue;
      }
      break;
    }
  }

  for (auto &pair : VariableOffsets) {
    auto a = pair.first;
    auto iset = fntypeinfo.knownIntegralValues(a, DT, intseen, SE);
    std::set<int> vset;
    for (auto i : iset) {
      // Don't consider negative indices of gep
      if (i < 0)
        continue;
      vset.insert(i);
    }
    vset = guardAllowedIndices(a, vset, inst, SE);
    if (vset.size() == 0) {
      knownOffsets = false;
      break;
    }

    // If seen the same variable before with > 1 option, we will accidentally
    // do an offset for [option1, option2] * oldOffset + [option1, option2] *
    // newOffset
    //   instead of [option1, option2] * (oldOffset + newOffset).
    //   In this case abort
    //   TODO, in the future, mutually compute the offset together.
    if (vset.size() != 1) {
      SmallPtrSet<PHINode *, 1> seen;
      for (auto loopInd : findLoopIndices(pair.first, LI, DT, seen))
        if (previousLoopInductionHeaders.count(loopInd))
          knownOffsets = false;
      if (!knownOffsets)
        break;
    }
    idnext.push_back(vset);
  }

  // Stores pair ([whether first offset is zero], offset)
  std::vector<std::pair<bool, int64_t>> offsets;
  Value *firstIdx = *gep.idx_begin();
  if (knownOffsets && VariableOffsets.size() == 0) {
    bool firstIsZero = cast<ConstantInt>(firstIdx)->getLimitedValue() == 0;
    offsets.emplace_back(firstIsZero, constOffset.getSExtValue());
  } else if (knownOffsets) {
    bool firstIsZero = false;
    if (auto CI = dyn_cast<ConstantInt>(firstIdx))
      firstIsZero = CI->getLimitedValue() == 0;
    for (auto vec : getSet<int>(idnext, idnext.size() - 1)) {
      APInt nextOffset = constOffset;
      for (auto [varpair, const_value] : llvm::zip(VariableOffsets, vec)) {
        nextOffset += varpair.second * const_value;
        if (varpair.first == firstIdx)
          firstIsZero = const_value == 0;
      }
      offsets.emplace_back(firstIsZero, nextOffset.getSExtValue());
    }
  }

  if (direction & DOWN) {
    bool legal = true;
    auto keepMinus = pointerAnalysis.KeepMinusOne(legal);
    if (!legal) {
      // An integer PHI hypothesis can reach the pointer increment before
      // the load that refutes it. Reject the trial, as in updateAnalysis,
      // without reporting a conflict in the enclosing analysis.
      if (PHIRecur) {
        Invalid = true;
        return;
      }
      if (CustomErrorHandler) {
        if (deferConflict())
          return;
        CustomErrorHandler("Could not keep minus one", wrap(&gep),
                           ErrorType::IllegalTypeAnalysis, this, nullptr,
                           nullptr);
      } else {
        dump();
        llvm::errs() << " could not perform minus one for gep'd: " << gep
                     << "\n";
      }
    }
    updateAnalysis(&gep, std::move(keepMinus), &gep);
    // Don't propagate pointer type when the input pointer is null
    if (!isa<ConstantPointerNull>(gep.getPointerOperand())) {
      updateAnalysis(&gep, TypeTree(pointerAnalysis.Inner0()).Only(-1, inst),
                     &gep);
    }
  }
  TypeTree upTree;
  TypeTree downTree;

  TypeTree gepData0;
  TypeTree pointerData0;
  // A GEP takes the layout of its base object from its offset on. Within the
  // inference budget (MaxTypeOffset) that is a bounded copy. A layout the
  // frontend states past the budget (ensureKnownOffset) is copied whole: a
  // large Julia tuple passed by value and stored field by field into a stack
  // slot gave each of its thousands of field GEPs the rest of the tuple's
  // layout, and analysing one function took tens of gigabytes. There, the GEP
  // takes only the bytes its uses reach (accessedExtent).
  int extent = -1;
  if (knownOffsets && (direction & DOWN)) {
    const TypeTree &baseAnalysis = getAnalysis(base);
    if (baseAnalysis.offsetLimit() > MaxTypeOffset)
      extent = accessedExtent(gep, DL);
    // Negative offsets shift the data into the GEP. Use the complete
    // pointee there, and restrict positive offsets to the accessed range.
    if (offsets.size() == 1 && offsets[0].second >= 0 &&
        offsets[0].second <= std::numeric_limits<int>::max()) {
      int off = offsets[0].second;
      int maxSize = -1;
      if (offsets[0].first && !rebased && gep.getNumIndices() > 1)
        maxSize = DL.getTypeAllocSizeInBits(gep.getResultElementType()) / 8;
      pointerData0 =
          baseAnalysis.Data0InRange(off, smallerSize(maxSize, extent));
    } else
      pointerData0 = baseAnalysis.Data0();
  }
  if (direction & UP)
    updateAnalysis(gep.getPointerOperand(),
                   TypeTree(getAnalysis(&gep).Inner0()).Only(-1, inst), &gep);
  if (!knownOffsets)
    return;
  if (direction & UP)
    gepData0 = getAnalysis(&gep).Data0();

  bool seenIdx = false;
  // The first of the offsets' trees that does not merge with the ones before
  // it: two offsets put different types at one place of the pointer operand,
  // as two boxes of different types in one Julia array of an abstract
  // element type do.
  std::optional<TypeTree> upConflict;

  for (auto [firstIsZero, off] : offsets) {
    // Type trees are indexed by int.
    if (off > std::numeric_limits<int>::max() ||
        off < -(int64_t)std::numeric_limits<int>::max())
      continue;
    // For a negative `off`, byte 0 of `base` is byte `-off` of `gep`.
    int baseStart = std::max<int64_t>(off, 0);
    int gepStart = std::max<int64_t>(-off, 0);

    int maxSize = -1;
    if (firstIsZero && !rebased && gep.getNumIndices() > 1) {
      maxSize = DL.getTypeAllocSizeInBits(gep.getResultElementType()) / 8;
      if (off < 0)
        maxSize = std::max<int64_t>(maxSize + off, 0);
    }

    if (direction & DOWN) {
      auto shft = pointerData0.ShiftIndices(
          DL, /*init offset*/ baseStart,
          /*max size*/ smallerSize(maxSize, extent < 0 ? -1 : std::max(0, extent - gepStart)),
          /*newoffset*/ gepStart);
      if (seenIdx)
        downTree &= shft;
      else
        downTree = shft;
    }

    if (direction & UP) {
      auto shft = gepData0.ShiftIndices(DL, /*init offset*/ gepStart,
                                        /*max size*/ -1,
                                        /*new offset*/ baseStart);
      if (!seenIdx)
        upTree = shft;
      else if (!upConflict) {
        TypeTree merged = upTree;
        bool Legal = true;
        merged.checkedOrIn(shft, /*PointerIntSame*/ false, Legal);
        if (Legal)
          upTree = std::move(merged);
        else
          upConflict = std::move(shft);
      }
    }
    seenIdx = true;
  }
  if (direction & DOWN)
    updateAnalysis(&gep, downTree.Only(-1, inst), &gep);
  if (direction & UP) {
    updateAnalysis(base, upTree.Only(-1, inst), &gep);
    // updateAnalysis handles the conflict as any other, where a union here
    // would abort: an invalid hypothesis, a query that starts again at the
    // next memory retry step, or at the last step a type analysis error.
    if (upConflict)
      updateAnalysis(base, upConflict->Only(-1, inst),
                     &gep);
  }
}

// Two boxed Julia objects can meet at a control-flow join even when
// the fields reached through their pointers have different layouts.
static const Value *juliaAllocationType(Value *value) {
  auto *call = dyn_cast<CallInst>(value);
  if (!call || !call->getCalledFunction())
    return nullptr;
  auto *callee = call->getCalledFunction();
  auto name = callee->getName();
  // Julia also boxes scalars through runtime calls. Each constructor
  // identifies one concrete type, even when it returns a cached object.
  if (call->arg_size() == 1 &&
      (startsWith(name, "jl_box_") || startsWith(name, "ijl_box_")))
    return callee;
  if (call->arg_size() != 3 || name != "julia.gc_alloc_obj")
    return nullptr;
  Value *tag = call->getArgOperand(2)->stripPointerCasts();
  if (isa<GlobalVariable>(tag))
    return tag;
  // Julia's JIT also embeds a type object's address directly, instead of
  // referring to an LLVM global. These are the same concrete allocation tags.
  if (auto *expr = dyn_cast<ConstantExpr>(tag))
    if (expr->getOpcode() == Instruction::IntToPtr)
      if (auto *address = dyn_cast<ConstantInt>(expr->getOperand(0)))
        if (!address->isZero() &&
            address->getBitWidth() ==
                call->getModule()->getDataLayout().getPointerSizeInBits(
                    cast<PointerType>(tag->getType())->getAddressSpace()))
          return address;
  return nullptr;
}

static bool mayJoinDistinctJuliaBoxes(PHINode &phi) {
  auto *ty = dyn_cast<PointerType>(phi.getType());
  if (!ty || ty->getAddressSpace() != 10)
    return false;
  const Value *first = nullptr;
  bool unknown = false;
  for (Value *incoming : phi.incoming_values()) {
    auto *tag = juliaAllocationType(incoming);
    if (!tag) {
      // A recursive constructor can return one of several concrete boxes.
      unknown |= isa<CallBase>(incoming);
      continue;
    }
    if (first && tag != first)
      return true;
    first = tag;
  }
  return first && unknown;
}

/// The entries of \p T at its outermost level: what is known about each byte
/// of the value itself, without what it points to.
static TypeTree OutermostEntries(const TypeTree &T) {
  TypeTree Result;
  for (const auto &pair : T.getMapping())
    if (pair.first.size() == 1)
      Result.insert(pair.first, pair.second);
  return Result;
}

/// Whether \p T says no more than that every byte may be anything, as for a
/// constant such as 0, 0.0, -1 or undef.
static bool IsAnythingEverywhere(const TypeTree &T) {
  return T.getMapping().size() == 1 &&
         T.getMapping().begin()->first == std::vector<int>({-1}) &&
         T.getMapping().begin()->second == BaseType::Anything;
}

/// Intersect facts about a finite value using the same outer offsets on both
/// sides. Separate updates can give a vector {0:double, 8:double} while another
/// value has {-1:double}; a constant such as <1.0, 0.0> also has explicit offsets.
/// An exact-key intersection would lose the float facts in either case.
static void IntersectValueTypes(TypeTree &LHS, const TypeTree &RHS, Type *Ty,
                                const DataLayout &DL) {
  if (LHS.getMapping().empty() || RHS.getMapping().empty() ||
      ((LHS.getMapping().rbegin()->first.empty() ||
        LHS.getMapping().rbegin()->first.front() == -1) &&
       (RHS.getMapping().rbegin()->first.empty() ||
        RHS.getMapping().rbegin()->first.front() == -1))) {
    LHS &= RHS;
    return;
  }
  auto RegSize = (DL.getTypeSizeInBits(Ty) + 7) / 8;
  LHS = LHS.ShiftIndices(DL, 0, RegSize);
  LHS &= RHS.ShiftIndices(DL, 0, RegSize);
  LHS.CanonicalizeInPlace(RegSize, DL);
}

void TypeAnalyzer::visitPHINode(PHINode &phi) {
  if (direction & UP) {
    TypeTree upVal = getAnalysis(&phi);
    // only propagate anything's up if there is one
    // incoming value
    Value *seen = phi.getIncomingValue(0);
    for (size_t i = 0, end = phi.getNumIncomingValues(); i < end; ++i) {
      if (seen != phi.getIncomingValue(i)) {
        seen = nullptr;
        break;
      }
    }

    if (!seen) {
      upVal = upVal.PurgeAnything();
    }

    if ((EnzymeStrictAliasing && !mayJoinDistinctJuliaBoxes(phi)) || seen) {
      auto L = LI.getLoopFor(phi.getParent());
      bool isHeader = L && L->getHeader() == phi.getParent();
      TypeTree flatUp;
      if (isHeader) {
        for (const auto &pair : upVal.getMapping()) {
          if (pair.first.size() == 1)
            flatUp.insert(pair.first, pair.second);
        }
      }
      for (size_t i = 0, end = phi.getNumIncomingValues(); i < end; ++i) {
        if (!isHeader || !L->contains(phi.getIncomingBlock(i))) {
          updateAnalysis(phi.getIncomingValue(i), upVal, &phi);
        } else {
          updateAnalysis(phi.getIncomingValue(i), flatUp, &phi);
        }
      }
    } else {
      if (EnzymePrintType) {
        for (size_t i = 0, end = phi.getNumIncomingValues(); i < end; ++i) {
          llvm::errs() << " skipping update into ";
          phi.getIncomingValue(i)->print(llvm::errs(), *MST);
          llvm::errs() << " of " << upVal.str() << " from ";
          phi.print(llvm::errs(), *MST);
          llvm::errs() << "\n";
        }
      }
    }
  }

  assert(phi.getNumIncomingValues() > 0);

  // TODO generalize this (and for recursive, etc)

  for (int i = 0; i < 2; i++) {

    std::deque<Value *> vals;
    std::set<Value *> seen{&phi};
    for (auto &op : phi.incoming_values()) {
      vals.push_back(op);
    }
    SmallVector<BinaryOperator *, 4> bos;

    // Unique values that propagate into this phi
    SmallVector<Value *, 4> UniqueValues;

    while (vals.size()) {
      Value *todo = vals.front();
      vals.pop_front();

      if (auto bo = dyn_cast<BinaryOperator>(todo)) {
        if (bo->getOpcode() == BinaryOperator::Add) {
          if (isa<Constant>(bo->getOperand(0))) {
            bos.push_back(bo);
            todo = bo->getOperand(1);
          }
          if (isa<Constant>(bo->getOperand(1))) {
            bos.push_back(bo);
            todo = bo->getOperand(0);
          }
        }
      }

      if (seen.count(todo))
        continue;
      seen.insert(todo);

      if (auto nphi = dyn_cast<PHINode>(todo)) {
        if (i == 0) {
          for (auto &op : nphi->incoming_values()) {
            vals.push_back(op);
          }
          continue;
        }
      }
      if (auto sel = dyn_cast<SelectInst>(todo)) {
        vals.push_back(sel->getOperand(1));
        vals.push_back(sel->getOperand(2));
        continue;
      }
      UniqueValues.push_back(todo);
    }

    TypeTree PhiTypes;
    bool set = false;
    bool PhiFromAnythingConstant = false;

    for (size_t i = 0, size = UniqueValues.size(); i < size; ++i) {
      TypeTree newData = getAnalysis(UniqueValues[i]);
      if (UniqueValues.size() == 2) {
        if (auto BO = dyn_cast<BinaryOperator>(UniqueValues[i])) {
          if (BO->getOpcode() == BinaryOperator::Add ||
              BO->getOpcode() == BinaryOperator::Mul) {
            TypeTree otherData = getAnalysis(UniqueValues[1 - i]);
            // If we are adding/muling to a constant to derive this, we can
            // assume it to be an integer rather than Anything
            if (isa<Constant>(UniqueValues[1 - i])) {
              otherData = TypeTree(BaseType::Integer).Only(-1, &phi);
            }
            if (BO->getOperand(0) == &phi) {
              set = true;
              PhiTypes = otherData;
              bool Legal = true;
              PhiTypes.binopIn(Legal, getAnalysis(BO->getOperand(1)),
                               BO->getOpcode());
              if (!Legal) {
                if (deferConflict())
                  return;
                std::string str;
                raw_string_ostream ss(str);
                if (!CustomErrorHandler) {
                  llvm::errs() << *fntypeinfo.Function->getParent() << "\n";
                  llvm::errs() << *fntypeinfo.Function << "\n";
                  dump(ss);
                }
                ss << "Illegal updateBinop Analysis " << *BO << "\n";
                ss << "Illegal binopIn(0): " << *BO
                   << " lhs: " << PhiTypes.str()
                   << " rhs: " << getAnalysis(BO->getOperand(0)).str() << "\n";
                if (CustomErrorHandler) {
                  CustomErrorHandler(str.c_str(), wrap(BO),
                                     ErrorType::IllegalTypeAnalysis,
                                     (void *)this, wrap(BO), nullptr);
                }
                EmitFailure("IllegalUpdateAnalysis", BO->getDebugLoc(), BO,
                            ss.str());
                report_fatal_error("Performed illegal updateAnalysis");
              }
              break;
            } else if (BO->getOperand(1) == &phi) {
              set = true;
              PhiTypes = getAnalysis(BO->getOperand(0));
              bool Legal = true;
              PhiTypes.binopIn(Legal, otherData, BO->getOpcode());
              if (!Legal) {
                if (deferConflict())
                  return;
                std::string str;
                raw_string_ostream ss(str);
                if (!CustomErrorHandler) {
                  llvm::errs() << *fntypeinfo.Function->getParent() << "\n";
                  llvm::errs() << *fntypeinfo.Function << "\n";
                  dump(ss);
                }
                ss << "Illegal updateBinop Analysis " << *BO << "\n";
                ss << "Illegal binopIn(1): " << *BO
                   << " lhs: " << PhiTypes.str() << " rhs: " << otherData.str()
                   << "\n";
                if (CustomErrorHandler) {
                  CustomErrorHandler(str.c_str(), wrap(BO),
                                     ErrorType::IllegalTypeAnalysis,
                                     (void *)this, wrap(BO), nullptr);
                }
                EmitFailure("IllegalUpdateAnalysis", BO->getDebugLoc(), BO,
                            ss.str());
                report_fatal_error("Performed illegal updateAnalysis");
              }
              break;
            }
          } else if (BO->getOpcode() == BinaryOperator::Sub) {
            // Repeated subtraction from a type X yields the type X back
            TypeTree otherData = getAnalysis(UniqueValues[1 - i]);
            // If we are subtracting from a constant to derive this, we can
            // assume it to be an integer rather than Anything
            if (isa<Constant>(UniqueValues[1 - i])) {
              otherData = TypeTree(BaseType::Integer).Only(-1, &phi);
            }
            if (BO->getOperand(0) == &phi) {
              set = true;
              PhiTypes = otherData;
              break;
            }
          }
        }
      }
      // A constant that may be anything, such as 0, -1 or undef, says nothing
      // about any byte of the phi. Joined by key, {[-1]:Anything} still
      // keeps the other value's types where it has a [-1] entry, but drops
      // them all where it has one entry per byte (an int and its padding
      // loaded as one i64); join it byte by byte instead, keeping the other
      // value's outermost entries as a [-1] entry would.
      bool AnythingConstant =
          isa<Constant>(UniqueValues[i]) && IsAnythingEverywhere(newData);
      if (set) {
        if (AnythingConstant) {
          PhiTypes = OutermostEntries(PhiTypes);
        } else if (PhiFromAnythingConstant) {
          PhiTypes = OutermostEntries(newData);
        } else {
          auto &DL = fntypeinfo.Function->getParent()->getDataLayout();
          IntersectValueTypes(PhiTypes, newData, phi.getType(), DL);
        }
        PhiFromAnythingConstant = PhiFromAnythingConstant && AnythingConstant;
        // TODO consider the or of anything (see selectinst)
        // however, this cannot be done yet for risk of turning
        // phi's that add floats into anything
        // PhiTypes |= newData.JustAnything();
      } else {
        set = true;
        PhiTypes = newData;
        PhiFromAnythingConstant = AnythingConstant;
      }
    }

    assert(set);
    // If we are only add / sub / etc to derive a value based off 0
    // we can start by assuming the type of 0 is integer rather
    // than assuming it could be anything (per null)
    if (bos.size() > 0 && UniqueValues.size() == 1 &&
        isa<ConstantInt>(UniqueValues[0]) &&
        (cast<ConstantInt>(UniqueValues[0])->isZero() ||
         cast<ConstantInt>(UniqueValues[0])->isOne())) {
      PhiTypes = TypeTree(BaseType::Integer).Only(-1, &phi);
    }
    for (BinaryOperator *bo : bos) {
      TypeTree vd1 = isa<Constant>(bo->getOperand(0))
                         ? getAnalysis(bo->getOperand(0)).Data0()
                         : PhiTypes.Data0();
      TypeTree vd2 = isa<Constant>(bo->getOperand(1))
                         ? getAnalysis(bo->getOperand(1)).Data0()
                         : PhiTypes.Data0();
      bool Legal = true;
      vd1.binopIn(Legal, vd2, bo->getOpcode());
      if (!Legal) {
        if (deferConflict())
          return;
        std::string str;
        raw_string_ostream ss(str);
        if (!CustomErrorHandler) {
          llvm::errs() << *fntypeinfo.Function->getParent() << "\n";
          llvm::errs() << *fntypeinfo.Function << "\n";
          dump(ss);
        }
        ss << "Illegal updateBinop Analysis " << *bo << "\n";
        ss << "Illegal binopIn(consts): " << *bo << " lhs: " << vd1.str()
           << " rhs: " << vd2.str() << "\n";
        if (CustomErrorHandler) {
          CustomErrorHandler(str.c_str(), wrap(bo),
                             ErrorType::IllegalTypeAnalysis, (void *)this,
                             wrap(bo), nullptr);
        }
        EmitFailure("IllegalUpdateAnalysis", bo->getDebugLoc(), bo, ss.str());
        report_fatal_error("Performed illegal updateAnalysis");
      }
      PhiTypes &= vd1.Only(bo->getType()->isIntegerTy() ? -1 : 0, &phi);
    }

    if (direction & DOWN) {
      if (phi.getType()->isIntOrIntVectorTy()) {
        auto cur = PhiTypes.Inner0();
        if ((cur == BaseType::Anything && mustRemainInteger(&phi)) ||
            ((cur == BaseType::Unknown || cur == BaseType::Anything) &&
             hasSmallIntegerRange(&phi, SE))) {
          PhiTypes = TypeTree(BaseType::Integer).Only(-1, &phi);
        }
      }
      updateAnalysis(&phi, PhiTypes, &phi);
    }
  }
}

void TypeAnalyzer::visitTruncInst(TruncInst &I) {
  auto &DL = fntypeinfo.Function->getParent()->getDataLayout();
  size_t inSize = (DL.getTypeSizeInBits(I.getOperand(0)->getType()) + 7) / 8;
  size_t outSize = (DL.getTypeSizeInBits(I.getType()) + 7) / 8;
  if (direction & DOWN)
    if (outSize != 1)
      updateAnalysis(&I,
                     getAnalysis(I.getOperand(0))
                         .ShiftIndices(DL, /*off*/ 0, inSize, /*addOffset*/ 0)
                         .ShiftIndices(DL, /*off*/ 0, outSize, /*addOffset*/ 0),
                     &I);
  // Don't propagate up a trunc float -> i8
  if (direction & UP)
    if (outSize != 1 || inSize == 1)
      updateAnalysis(
          I.getOperand(0),
          getAnalysis(&I).ShiftIndices(DL, /*off*/ 0, outSize, /*addOffset*/ 0),
          &I);
}

void TypeAnalyzer::visitZExtInst(ZExtInst &I) {
  if (direction & DOWN) {
    TypeTree Result;
    if (cast<IntegerType>(I.getOperand(0)->getType()->getScalarType())
            ->getBitWidth() == 1) {
      Result = TypeTree(BaseType::Anything).Only(-1, &I);
    } else {
      Result = getAnalysis(I.getOperand(0));
    }

    if (I.getType()->isIntOrIntVectorTy() &&
        Result.Inner0() == BaseType::Anything) {
      if (mustRemainInteger(&I)) {
        Result = TypeTree(BaseType::Integer).Only(-1, &I);
      }
    }
    updateAnalysis(&I, Result, &I);
  }
  // The Anything of an extended i1 is a statement about the result alone, so
  // it must not replace what is known of the operand (e.g. a compare).
  if ((direction & UP) && !I.getOperand(0)->getType()->isIntOrIntVectorTy(1)) {
    // The result is wider than the operand, and only its low bytes are the
    // operand's.
    auto &DL = fntypeinfo.Function->getParent()->getDataLayout();
    size_t inSize = (DL.getTypeSizeInBits(I.getOperand(0)->getType()) + 7) / 8;
    updateAnalysis(
        I.getOperand(0),
        getAnalysis(&I).ShiftIndices(DL, /*off*/ 0, inSize, /*addOffset*/ 0),
        &I);
  }
}

void TypeAnalyzer::visitSExtInst(SExtInst &I) {
  // This is only legal on integer types [not pointers per sign]
  // nor floatings points. Likewise, there's no direction check
  // necessary since this is always valid.
  updateAnalysis(&I, TypeTree(BaseType::Integer).Only(-1, &I), &I);
  updateAnalysis(I.getOperand(0), TypeTree(BaseType::Integer).Only(-1, &I), &I);
}

// Julia can compare either a tagged pointer or the raw address of its type.
static const Value *juliaTypeTestOperand(const Value *V) {
  if (auto *cast = dyn_cast<PtrToIntInst>(V))
    V = cast->getOperand(0);
  V = V->stripPointerCasts();
  auto *call = dyn_cast<CallInst>(V);
  if (call && call->getCalledFunction() && call->arg_size() == 1 &&
      call->getCalledFunction()->getName() == "julia.pointer_from_objref")
    return call->getArgOperand(0)->stripPointerCasts();
  return V;
}

// Layout reached in a type-dispatch arm describes that arm's concrete box.
// Julia uses an address-space cast for field accesses and, with typed pointers,
// a bitcast in the tracked address space for a memcpy source.
static bool juliaTypeTestOf(const Value *test, const Value *object) {
  auto *call = dyn_cast<CallInst>(juliaTypeTestOperand(test));
  return call && call->getCalledFunction() && call->arg_size() == 1 &&
         call->getCalledFunction()->getName() == "julia.typeof" &&
         call->getArgOperand(0) == object;
}

// The edge out of a type test on \p object into the arm that contains \p BB:
// the innermost such edge that dominates it. The typeof value can be reused by
// a later dispatch after the original arms have rejoined, so this inspects the
// branches dominating the block, not only the block that computed typeof.
static std::optional<std::pair<const Instruction *, unsigned>>
juliaTypeTestEdge(const BasicBlock *BB, const Value *object,
                  const DominatorTree &DT) {
  for (auto *node = DT.getNode(BB); node; node = node->getIDom()) {
    auto *br = node->getBlock()->getTerminator();
    auto *cmp = br && isConditionalBranch(br)
                    ? dyn_cast<ICmpInst>(getBranchCondition(br))
                    : nullptr;
    bool typeTest = cmp && cmp->isEquality() &&
                    (juliaTypeTestOf(cmp->getOperand(0), object) ||
                     juliaTypeTestOf(cmp->getOperand(1), object));
    if (auto *sw = dyn_cast_or_null<SwitchInst>(br))
      typeTest = juliaTypeTestOf(sw->getCondition(), object);
    if (typeTest)
      for (unsigned i = 0; i < br->getNumSuccessors(); ++i)
        if (DT.dominates(BasicBlockEdge(br->getParent(), br->getSuccessor(i)),
                         BB))
          return std::make_pair(static_cast<const Instruction *>(br), i);
  }
  return {};
}

// Whether a use of a Julia object says nothing about the layout of its memory:
// a comparison of its address or the typeof that dispatches on it. Any other
// use in an arm, including a PHI or a store that passes the object on, can
// bring that arm's layout to the object.
static bool juliaUseLeavesLayout(const User *user, const Value *object) {
  if (isa<ICmpInst>(user))
    return true;
  auto *call = dyn_cast<CallInst>(user);
  return call && juliaTypeTestOf(call, object);
}

enum class JuliaTypeArm {
  // Not a cast in an arm of a type test on the object.
  None,
  // No other arm of a type test on the object uses its memory.
  Only,
  // Another arm does, and can find another layout there.
  Shared
};

// Layout reached in a type-dispatch arm describes that arm's concrete box.
// Julia uses an address-space cast for field accesses and, with typed pointers,
// a bitcast in the tracked address space for a memcpy source.
static JuliaTypeArm juliaTypeDispatchCast(Instruction &I,
                                          const DominatorTree &DT) {
  auto *srcTy = dyn_cast<PointerType>(I.getOperand(0)->getType());
  auto *dstTy = dyn_cast<PointerType>(I.getType());
  if (!srcTy || !dstTy || srcTy->getAddressSpace() != 10 ||
      (dstTy->getAddressSpace() != 10 && dstTy->getAddressSpace() != 11))
    return JuliaTypeArm::None;
  auto *src = I.getOperand(0);
  bool hasTypeTest = false;
  for (const User *user : src->users())
    if (auto *call = dyn_cast<CallInst>(user))
      if (juliaTypeTestOf(call, src)) {
        hasTypeTest = true;
        break;
      }
  if (!hasTypeTest)
    return JuliaTypeArm::None;
  auto arm = juliaTypeTestEdge(I.getParent(), src, DT);
  if (!arm)
    return JuliaTypeArm::None;
  // A use outside every arm, such as a PHI where the arms join, holds for all
  // of them.
  for (const User *U : src->users()) {
    auto *user = dyn_cast<Instruction>(U);
    if (!user || user == &I || juliaUseLeavesLayout(user, src))
      continue;
    auto other = juliaTypeTestEdge(user->getParent(), src, DT);
    if (other && *other != *arm)
      return JuliaTypeArm::Shared;
  }
  return JuliaTypeArm::Only;
}

// What the frontend declared for a value where the value is defined: the
// enzyme_type of the instruction, call or parameter that produces it. Unlike
// facts reached through the value's uses, or an argument's type taken from its
// callers, it holds on every arm of a dispatch on the value's type, for example
// the array layout that Julia 1.10 shares between Vector and Matrix.
static TypeTree juliaDeclaredType(Value *V) {
  TypeTree TT;
  bool Legal = true;
  if (auto *arg = dyn_cast<Argument>(V)) {
    auto list = arg->getParent()->getAttributes();
    if (list.hasParamAttr(arg->getArgNo(), "enzyme_type"))
      TT.checkedOrIn(
          TypeTree::parse(list.getParamAttr(arg->getArgNo(), "enzyme_type")
                              .getValueAsString(),
                          arg->getContext()),
          /*PointerIntSame*/ false, Legal);
  }
  if (auto *I = dyn_cast<Instruction>(V))
    if (auto *MD = I->getMetadata("enzyme_type"))
      TT.checkedOrIn(TypeTree::fromMD(MD), /*PointerIntSame*/ false, Legal);
  if (auto *call = dyn_cast<CallBase>(V)) {
    AttributeList attributes[] = {
        call->getAttributes(), call->getCalledFunction()
                                   ? call->getCalledFunction()->getAttributes()
                                   : AttributeList()};
    for (auto &list : attributes)
      if (list.hasAttribute(AttributeList::ReturnIndex, "enzyme_type"))
        TT.checkedOrIn(
            TypeTree::parse(
                list.getAttribute(AttributeList::ReturnIndex, "enzyme_type")
                    .getValueAsString(),
                call->getContext()),
            /*PointerIntSame*/ false, Legal);
  }
  return Legal ? TT : TypeTree();
}

void TypeAnalyzer::visitAddrSpaceCastInst(AddrSpaceCastInst &I) {
  auto arm = juliaTypeDispatchCast(I, DT);
  if (arm != JuliaTypeArm::None) {
    updateAnalysis(&I, TypeTree(BaseType::Pointer).Only(-1, &I), &I);
    // The arm's layout must not reach the object, whose other arms can have
    // another one. What was declared for the object holds on every arm. When
    // no other arm uses the object's memory, so does all that is known of the
    // object: a Union{Nothing, Matrix{Float64}} has one layout to find.
    if (direction & DOWN) {
      auto declared = juliaDeclaredType(I.getOperand(0));
      if (declared.isKnown())
        updateAnalysis(&I, declared, &I);
      if (arm == JuliaTypeArm::Only)
        updateAnalysis(&I, getAnalysis(I.getOperand(0)), &I);
    }
    return;
  }
  if (direction & DOWN)
    updateAnalysis(&I, getAnalysis(I.getOperand(0)), &I);
  if (direction & UP)
    updateAnalysis(I.getOperand(0), getAnalysis(&I), &I);
}

void TypeAnalyzer::visitFPExtInst(FPExtInst &I) {
  // No direction check as always true
  updateAnalysis(
      &I, TypeTree(ConcreteType(I.getType()->getScalarType())).Only(-1, &I),
      &I);
  updateAnalysis(
      I.getOperand(0),
      TypeTree(ConcreteType(I.getOperand(0)->getType()->getScalarType()))
          .Only(-1, &I),
      &I);
}

void TypeAnalyzer::visitFPTruncInst(FPTruncInst &I) {
  // No direction check as always true
  updateAnalysis(
      &I, TypeTree(ConcreteType(I.getType()->getScalarType())).Only(-1, &I),
      &I);
  updateAnalysis(
      I.getOperand(0),
      TypeTree(ConcreteType(I.getOperand(0)->getType()->getScalarType()))
          .Only(-1, &I),
      &I);
}

void TypeAnalyzer::visitFPToUIInst(FPToUIInst &I) {
  // No direction check as always true
  updateAnalysis(&I, TypeTree(BaseType::Integer).Only(-1, &I), &I);
  updateAnalysis(
      I.getOperand(0),
      TypeTree(ConcreteType(I.getOperand(0)->getType()->getScalarType()))
          .Only(-1, &I),
      &I);
}

void TypeAnalyzer::visitFPToSIInst(FPToSIInst &I) {
  // No direction check as always true
  updateAnalysis(&I, TypeTree(BaseType::Integer).Only(-1, &I), &I);
  updateAnalysis(
      I.getOperand(0),
      TypeTree(ConcreteType(I.getOperand(0)->getType()->getScalarType()))
          .Only(-1, &I),
      &I);
}

void TypeAnalyzer::visitUIToFPInst(UIToFPInst &I) {
  // No direction check as always true
  updateAnalysis(I.getOperand(0), TypeTree(BaseType::Integer).Only(-1, &I), &I);
  updateAnalysis(
      &I, TypeTree(ConcreteType(I.getType()->getScalarType())).Only(-1, &I),
      &I);
}

void TypeAnalyzer::visitSIToFPInst(SIToFPInst &I) {
  // No direction check as always true
  updateAnalysis(I.getOperand(0), TypeTree(BaseType::Integer).Only(-1, &I), &I);
  updateAnalysis(
      &I, TypeTree(ConcreteType(I.getType()->getScalarType())).Only(-1, &I),
      &I);
}

void TypeAnalyzer::visitPtrToIntInst(PtrToIntInst &I) {
  // An address already typed as an integer (e.g. by an integer TBAA store)
  // need not carry its pointee's layout when all its uses remain integers.
  // Do not propagate that integer type back into the pointer. Otherwise keep
  // pointer propagation, including through comparisons with other addresses.
  if (getAnalysis(&I).Inner0().isIntegral() && mustRemainInteger(&I)) {
    return;
  }
  // Note it is illegal to assume here that either is a pointer or an int
  if (direction & DOWN)
    updateAnalysis(&I, getAnalysis(I.getOperand(0)), &I);
  if (direction & UP)
    updateAnalysis(I.getOperand(0), getAnalysis(&I), &I);
}

void TypeAnalyzer::visitIntToPtrInst(IntToPtrInst &I) {
  // Note it is illegal to assume here that either is a pointer or an int
  if (direction & DOWN) {
    if (isa<ConstantInt>(I.getOperand(0))) {
      updateAnalysis(&I, TypeTree(BaseType::Anything).Only(-1, &I), &I);
    } else {
      updateAnalysis(&I, getAnalysis(I.getOperand(0)), &I);
    }
  }
  if (direction & UP)
    updateAnalysis(I.getOperand(0), getAnalysis(&I), &I);
}

void TypeAnalyzer::visitFreezeInst(FreezeInst &I) {
  if (direction & DOWN)
    updateAnalysis(&I, getAnalysis(I.getOperand(0)), &I);
  if (direction & UP)
    updateAnalysis(I.getOperand(0), getAnalysis(&I), &I);
}

void TypeAnalyzer::visitBitCastInst(BitCastInst &I) {
  auto arm = juliaTypeDispatchCast(I, DT);
  if (arm != JuliaTypeArm::None) {
    // As for an address-space cast in a type-dispatch arm.
    updateAnalysis(&I, TypeTree(BaseType::Pointer).Only(-1, &I), &I);
    if (direction & DOWN) {
      auto declared = juliaDeclaredType(I.getOperand(0));
      if (declared.isKnown())
        updateAnalysis(&I, declared, &I);
      if (arm == JuliaTypeArm::Only)
        updateAnalysis(&I, getAnalysis(I.getOperand(0)), &I);
    }
    return;
  }
  if (direction & DOWN)
    updateAnalysis(&I, getAnalysis(I.getOperand(0)), &I);
  if (direction & UP)
    updateAnalysis(I.getOperand(0), getAnalysis(&I), &I);
}

void TypeAnalyzer::visitSelectInst(SelectInst &I) {
  if (direction & UP) {
    auto Data = getAnalysis(&I).PurgeAnything();
    if (EnzymeStrictAliasing || (I.getTrueValue() == I.getFalseValue())) {
      updateAnalysis(I.getTrueValue(), Data, &I);
      updateAnalysis(I.getFalseValue(), Data, &I);
    } else {
      if (EnzymePrintType) {
        llvm::errs() << " skipping update into ";
        I.getTrueValue()->print(llvm::errs(), *MST);
        llvm::errs() << " of " << Data.str() << " from ";
        I.print(llvm::errs(), *MST);
        llvm::errs() << "\n";
        llvm::errs() << " skipping update into ";
        I.getFalseValue()->print(llvm::errs(), *MST);
        llvm::errs() << " of " << Data.str() << " from ";
        I.print(llvm::errs(), *MST);
        llvm::errs() << "\n";
      }
    }
  }
  if (direction & DOWN) {
    // special case for min/max result is still that operand [even if something
    // is 0]
    if (auto cmpI = dyn_cast<CmpInst>(I.getCondition())) {
      // is relational equiv to not is equality
      if (!cmpI->isEquality())
        if ((cmpI->getOperand(0) == I.getTrueValue() &&
             cmpI->getOperand(1) == I.getFalseValue()) ||
            (cmpI->getOperand(1) == I.getTrueValue() &&
             cmpI->getOperand(0) == I.getFalseValue())) {
          auto &DL = fntypeinfo.Function->getParent()->getDataLayout();
          TypeTree T = getAnalysis(I.getTrueValue());
          TypeTree F = getAnalysis(I.getFalseValue());
          auto vd = T.Inner0();
          vd &= F.Inner0();
          if (vd.isKnown() && takesFirst(DL, I.getType(), T) &&
              takesFirst(DL, I.getType(), F)) {
            updateAnalysis(&I, TypeTree(vd).Only(-1, &I), &I);
            return;
          }
        }
    }
    // If getTrueValue and getFalseValue are the same type (per the and)
    // it is safe to assume the result is as well
    TypeTree vd = getAnalysis(I.getTrueValue()).PurgeAnything();
    auto &DL = fntypeinfo.Function->getParent()->getDataLayout();
    IntersectValueTypes(vd, getAnalysis(I.getFalseValue()).PurgeAnything(),
                       I.getType(), DL);

    // A regular and operation, however is not sufficient. One of the operands
    // could be anything whereas the other is concrete, resulting in the
    // concrete type (e.g. select true, anything(0), integer(i64)) This is not
    // correct as the result of the select could always be anything (e.g. if it
    // is a pointer). As a result, explicitly or in any anything values
    // TODO this should be propagated elsewhere as well (specifically returns,
    // phi)
    TypeTree any = getAnalysis(I.getTrueValue()).JustAnything();
    IntersectValueTypes(any, getAnalysis(I.getFalseValue()).JustAnything(),
                       I.getType(), DL);
    vd |= any;
    // A floating-point select between a value and a constant that may be
    // anything (0.0, undef, zeroinitializer) has the value's type, as a phi of
    // the two does (visitPHINode): the constant's bytes are valid as any type,
    // so the result has that type whichever arm is chosen. Julia's IEEE
    // max(x, 0.0) is such a select: it tests the sign bit of x instead of
    // comparing x with 0.0, so the min/max case above does not apply. An
    // integer select still needs evidence that it remains an integer (below).
    if (I.getType()->isFPOrFPVectorTy()) {
      Value *Arms[2] = {I.getTrueValue(), I.getFalseValue()};
      for (int i = 0; i < 2; ++i)
        if (isa<Constant>(Arms[i]) &&
            IsAnythingEverywhere(getAnalysis(Arms[i])))
          vd |= OutermostEntries(getAnalysis(Arms[1 - i]).PurgeAnything());
    }
    // So has an integer that holds a number beside other values: a zero, as in
    // the larger of the integer and 0, is valid as each of them.
    if (I.getType()->isIntegerTy()) {
      Value *Arms[2] = {I.getTrueValue(), I.getFalseValue()};
      for (int i = 0; i < 2; ++i) {
        TypeTree TT = getAnalysis(Arms[1 - i]);
        if (IsAnythingEverywhere(getAnalysis(Arms[i])) &&
            holdsNumberBeside(DL, I.getType(), TT))
          vd |= OutermostEntries(TT);
      }
    }
    if (I.getType()->isIntOrIntVectorTy()) {
      auto getIntType = [&](Value *v) {
        return I.getType()->isIntegerTy() ? getAnalysis(v).Inner0()
                                          : getAnalysis(v)[{-1}];
      };
      auto cur = I.getType()->isIntegerTy() ? vd.Inner0() : vd[{-1}];
      if (cur == BaseType::Unknown || cur == BaseType::Anything) {
        if (hasSmallIntegerRange(&I, SE)) {
          vd = TypeTree(BaseType::Integer).Only(-1, &I);
        } else {
          auto t = getIntType(I.getTrueValue());
          auto f = getIntType(I.getFalseValue());
          if ((t == BaseType::Integer || t == BaseType::Anything) &&
              (f == BaseType::Integer || f == BaseType::Anything)) {
            if (mustRemainInteger(&I)) {
              // A number packed beside the integer stays one.
              int size = (DL.getTypeSizeInBits(I.getType()) + 7) / 8;
              const TypeTree &T = getAnalysis(I.getTrueValue());
              const TypeTree &F = getAnalysis(I.getFalseValue());
              auto isInt = [](ConcreteType CT) {
                return CT == BaseType::Integer || CT == BaseType::Anything;
              };
              // A byte without a type may belong to one, too (byByte).
              bool holdsNumber = false, part = false;
              if (I.getType()->isIntegerTy())
                for (int i = 0; i < size; ++i) {
                  holdsNumber |= T[{i}].isFloat() || F[{i}].isFloat();
                  part |= !isInt(T[{i}]) || !isInt(F[{i}]);
                }
              if (part && !holdsNumber) {
                holdsNumber = interprocedural.byByte;
                interprocedural.tookPart = true;
              }
              if (!holdsNumber)
                vd = TypeTree(BaseType::Integer).Only(-1, &I);
              for (int i = 0; holdsNumber && i < size; ++i) {
                if (!isInt(T[{i}]) || !isInt(F[{i}]))
                  continue;
                vd.remove({i});
                vd.insert({i}, BaseType::Integer);
              }
            }
          }
        }
      }
    }
    updateAnalysis(&I, vd, &I);
  }
}

void TypeAnalyzer::visitExtractElementInst(ExtractElementInst &I) {
  updateAnalysis(I.getIndexOperand(), TypeTree(BaseType::Integer).Only(-1, &I),
                 &I);

  auto &dl = fntypeinfo.Function->getParent()->getDataLayout();
  VectorType *vecType = cast<VectorType>(I.getVectorOperand()->getType());

  size_t bitsize = dl.getTypeSizeInBits(vecType->getElementType());
  size_t size = (bitsize + 7) / 8;

  if (auto CI = dyn_cast<ConstantInt>(I.getIndexOperand())) {
    size_t off = (CI->getZExtValue() * bitsize) / 8;

    if (direction & DOWN)
      updateAnalysis(&I,
                     getAnalysis(I.getVectorOperand())
                         .ShiftIndices(dl, off, size, /*addOffset*/ 0),
                     &I);

    if (direction & UP)
      updateAnalysis(I.getVectorOperand(),
                     getAnalysis(&I).ShiftIndices(dl, 0, size, off), &I);

  } else {
    if (direction & DOWN) {
      const TypeTree &vecAnalysis = getAnalysis(I.getVectorOperand());
      // TODO merge of anythings (see selectinst)
      TypeTree res = vecAnalysis.ShiftIndices(dl, 0, size, /*addOffset*/ 0);
      for (size_t i = 1, e = vecType->getElementCount().getKnownMinValue();
           i < e; ++i)
        res &= vecAnalysis.ShiftIndices(dl, (i * bitsize) / 8, size,
                                        /*addOffset*/ 0);
      updateAnalysis(&I, res, &I);
    }
    if (direction & UP) {
      // propagated upward to unknown location, no analysis
      // can be updated
    }
  }
}

void TypeAnalyzer::visitInsertElementInst(InsertElementInst &I) {
  updateAnalysis(I.getOperand(2), TypeTree(BaseType::Integer).Only(-1, &I), &I);

  auto &dl = fntypeinfo.Function->getParent()->getDataLayout();
  VectorType *vecType = cast<VectorType>(I.getOperand(0)->getType());
  if (vecType->getElementType()->isIntegerTy(1)) {
    if (direction & UP) {
      updateAnalysis(I.getOperand(0), TypeTree(BaseType::Integer).Only(-1, &I),
                     &I);
      updateAnalysis(I.getOperand(1), TypeTree(BaseType::Integer).Only(-1, &I),
                     &I);
    }
    if (direction & DOWN) {
      updateAnalysis(&I, TypeTree(BaseType::Integer).Only(-1, &I), &I);
    }
    return;
  }
#if LLVM_VERSION_MAJOR >= 12
  assert(!vecType->getElementCount().isScalable());
  size_t numElems = vecType->getElementCount().getKnownMinValue();
#else
  size_t numElems = vecType->getNumElements();
#endif
  size_t size = (dl.getTypeSizeInBits(vecType->getElementType()) + 7) / 8;
  size_t vecSize = (dl.getTypeSizeInBits(vecType) + 7) / 8;

  if (auto CI = dyn_cast<ConstantInt>(I.getOperand(2))) {
    size_t off = CI->getZExtValue() * size;

    if (direction & UP)
      updateAnalysis(I.getOperand(0),
                     getAnalysis(&I).Clear(off, off + size, vecSize), &I);

    if (direction & UP)
      updateAnalysis(I.getOperand(1),
                     getAnalysis(&I).ShiftIndices(dl, off, size, 0), &I);

    if (direction & DOWN) {
      auto new_res =
          getAnalysis(I.getOperand(0)).Clear(off, off + size, vecSize);
      auto shifted =
          getAnalysis(I.getOperand(1)).ShiftIndices(dl, 0, size, off);
      new_res |= shifted;
      updateAnalysis(&I, new_res, &I);
    }
  } else {
    if (direction & DOWN) {
      auto new_res = getAnalysis(I.getOperand(0));
      auto inserted = getAnalysis(I.getOperand(1));
      // TODO merge of anythings (see selectinst)
      for (size_t i = 0; i < numElems; ++i)
        new_res &= inserted.ShiftIndices(dl, 0, size, size * i);
      updateAnalysis(&I, new_res, &I);
    }
  }
}

void TypeAnalyzer::visitShuffleVectorInst(ShuffleVectorInst &I) {
  // See selectinst type propagation rule for a description
  // of the ncessity and correctness of this rule.
  VectorType *resType = cast<VectorType>(I.getType());

  auto &dl = fntypeinfo.Function->getParent()->getDataLayout();

  const size_t lhs = 0;
  const size_t rhs = 1;

#if LLVM_VERSION_MAJOR >= 12
  assert(!cast<VectorType>(I.getOperand(lhs)->getType())
              ->getElementCount()
              .isScalable());
  size_t numFirst = cast<VectorType>(I.getOperand(lhs)->getType())
                        ->getElementCount()
                        .getKnownMinValue();
#else
  size_t numFirst =
      cast<VectorType>(I.getOperand(lhs)->getType())->getNumElements();
#endif
  size_t size = (dl.getTypeSizeInBits(resType->getElementType()) + 7) / 8;

  auto mask = I.getShuffleMask();

  TypeTree result; //  = getAnalysis(&I);
  for (size_t i = 0; i < mask.size(); ++i) {
    int newOff;
    {
      newOff =
          (int)getAggregateElementOffset(dl, I.getOperand(0)->getType(), i);
      // there is a bug in LLVM, this is the correct offset
      if (cast<VectorType>(I.getOperand(lhs)->getType())
              ->getElementType()
              ->isIntegerTy(1)) {
        newOff = i / 8;
      }
    }
#if LLVM_VERSION_MAJOR > 16
    if (mask[i] == PoisonMaskElem)
#elif LLVM_VERSION_MAJOR >= 12
    if (mask[i] == UndefMaskElem)
#else
    if (mask[i] == -1)
#endif
    {
      if (direction & DOWN) {
        result |= TypeTree(BaseType::Anything)
                      .Only(-1, &I)
                      .ShiftIndices(dl, 0, size, newOff);
      }
    } else {
      if ((size_t)mask[i] < numFirst) {
        int oldOff = (int)getAggregateElementOffset(
            dl, I.getOperand(0)->getType(), mask[i]);
        // there is a bug in LLVM, this is the correct offset
        if (cast<VectorType>(I.getOperand(lhs)->getType())
                ->getElementType()
                ->isIntegerTy(1)) {
          oldOff = mask[i] / 8;
        }
        if (direction & UP) {
          updateAnalysis(I.getOperand(lhs),
                         getAnalysis(&I).ShiftIndices(dl, newOff, size, oldOff),
                         &I);
        }
        if (direction & DOWN) {
          result |= getAnalysis(I.getOperand(lhs))
                        .ShiftIndices(dl, oldOff, size, newOff);
        }
      } else {
        int oldOff = (int)getAggregateElementOffset(
            dl, I.getOperand(0)->getType(), mask[i] - numFirst);
        // there is a bug in LLVM, this is the correct offset
        if (cast<VectorType>(I.getOperand(lhs)->getType())
                ->getElementType()
                ->isIntegerTy(1)) {
          oldOff = (mask[i] - numFirst) / 8;
        }
        if (direction & UP) {
          updateAnalysis(I.getOperand(rhs),
                         getAnalysis(&I).ShiftIndices(dl, newOff, size, oldOff),
                         &I);
        }
        if (direction & DOWN) {
          result |= getAnalysis(I.getOperand(rhs))
                        .ShiftIndices(dl, oldOff, size, newOff);
        }
      }
    }
  }

  if (direction & DOWN) {
    updateAnalysis(&I, result, &I);
  }
}

void TypeAnalyzer::visitExtractValueInst(ExtractValueInst &I) {
  auto &dl = fntypeinfo.Function->getParent()->getDataLayout();

  int off = (int)getAggregateElementOffset(dl, I.getOperand(0)->getType(),
                                           I.getIndices());
  int size = dl.getTypeSizeInBits(I.getType()) / 8;

  if (direction & DOWN)
    updateAnalysis(&I,
                   getAnalysis(I.getOperand(0))
                       .ShiftIndices(dl, off, size, /*addOffset*/ 0),
                   &I);

  if (direction & UP)
    updateAnalysis(I.getOperand(0),
                   getAnalysis(&I).ShiftIndices(dl, 0, size, off), &I);
}

void TypeAnalyzer::visitAtomicCmpXchgInst(llvm::AtomicCmpXchgInst &I) {
  if (!checkHypothesisPointerOperand(I.getPointerOperand(), &I))
    return;

  const DataLayout &Layout =
      I.getParent()->getParent()->getParent()->getDataLayout();
  Value *PointerOperand = I.getPointerOperand();
  Value *CompareOperand = I.getCompareOperand();
  Value *NewValueOperand = I.getNewValOperand();
  auto ValueSize =
      (Layout.getTypeSizeInBits(CompareOperand->getType()) + 7) / 8;

  if (direction & UP) {
    TypeTree ResultPointer =
        getAnalysis(&I)
            .ShiftIndices(Layout, /*start*/ 0, ValueSize, /*addOffset*/ 0)
            .PurgeAnything();
    ResultPointer |= TypeTree(BaseType::Pointer);
    updateAnalysis(PointerOperand, ResultPointer.Only(-1, &I), &I);

    bool SkipCompareConstant =
        RustTypeRules && isa<ConstantInt>(CompareOperand) &&
        cast<ConstantInt>(CompareOperand)->getLimitedValue() ==
            I.getAlign().value();
    if (!SkipCompareConstant) {
      TypeTree ComparePointer =
          getAnalysis(CompareOperand)
              .PurgeAnything()
              .ShiftIndices(Layout, /*start*/ 0, ValueSize, /*addOffset*/ 0)
              .ReplaceMinus();
      ComparePointer |= TypeTree(BaseType::Pointer);
      updateAnalysis(PointerOperand, ComparePointer.Only(-1, &I), &I);
    }

    bool SkipNewValueConstant =
        RustTypeRules && isa<ConstantInt>(NewValueOperand) &&
        cast<ConstantInt>(NewValueOperand)->getLimitedValue() ==
            I.getAlign().value();
    if (!SkipNewValueConstant) {
      TypeTree NewValuePointer =
          getAnalysis(NewValueOperand)
              .PurgeAnything()
              .ShiftIndices(Layout, /*start*/ 0, ValueSize, /*addOffset*/ 0)
              .ReplaceMinus();
      NewValuePointer |= TypeTree(BaseType::Pointer);
      updateAnalysis(PointerOperand, NewValuePointer.Only(-1, &I), &I);
    }

    // The query under way starts again at a later step (deferConflict), and
    // the address may not be a pointer: see visitLoadInst
    if (interprocedural.retryPending)
      return;
    TypeTree PointeeType =
        getAnalysis(PointerOperand)
            .Lookup(ValueSize, Layout, /*skipAnything*/ true);
    updateAnalysis(CompareOperand, PointeeType, &I);
    updateAnalysis(NewValueOperand, PointeeType, &I);
    if (!SkipNewValueConstant)
      updateAnalysis(CompareOperand,
                     getAnalysis(NewValueOperand).PurgeAnything(), &I);
    if (!SkipCompareConstant)
      updateAnalysis(NewValueOperand,
                     getAnalysis(CompareOperand).PurgeAnything(), &I);
  }

  if (interprocedural.retryPending)
    return;
  if (direction & DOWN) {
    TypeTree LoadedType = getAnalysis(PointerOperand).Lookup(ValueSize, Layout);
    if (CompareOperand->getType()->isIntOrIntVectorTy() &&
        LoadedType[{-1}] == BaseType::Anything && mustRemainInteger(&I)) {
      LoadedType = TypeTree(BaseType::Integer).Only(-1, &I);
    }
    TypeTree ResultType = LoadedType.ShiftIndices(Layout, /*start*/ 0,
                                                  ValueSize, /*addOffset*/ 0);
    int FlagOffset = (int)getAggregateElementOffset(Layout, I.getType(), {1});
    ResultType |= TypeTree(BaseType::Integer).Only(FlagOffset, &I);
    updateAnalysis(&I, ResultType, &I);
  }
}

void TypeAnalyzer::visitInsertValueInst(InsertValueInst &I) {
  auto &dl = fntypeinfo.Function->getParent()->getDataLayout();
  auto AggTy = I.getOperand(0)->getType();

  int off = (int)getAggregateElementOffset(dl, AggTy, I.getIndices());

  // Compute the offset at the next logical element [e.g. adding 1 to the last
  // index, carrying the value on overflow]. Carrying past the outermost index
  // lands one past the aggregate itself.
  SmallVector<unsigned, 4> next(I.getIndices().begin(), I.getIndices().end());
  size_t endOff = dl.getTypeAllocSize(AggTy);
  for (ssize_t i = next.size() - 1; i >= 0; i--) {
    auto subTy = ExtractValueInst::getIndexedType(
        AggTy, ArrayRef<unsigned>(next).slice(0, i));
    unsigned numElements = isa<StructType>(subTy)
                               ? cast<StructType>(subTy)->getNumElements()
                               : cast<ArrayType>(subTy)->getNumElements();
    if (next[i] + 1 == numElements) {
      next.truncate(i);
      continue;
    }
    next[i]++;
    endOff = getAggregateElementOffset(dl, AggTy, next);
    break;
  }

  int agg_size = (dl.getTypeSizeInBits(I.getType()) + 7) / 8;
  int ins_size = (int)(endOff - off);
  int ins2_size =
      (dl.getTypeSizeInBits(I.getInsertedValueOperand()->getType()) + 7) / 8;

  if (direction & UP)
    updateAnalysis(I.getAggregateOperand(),
                   getAnalysis(&I).Clear(off, off + ins_size, agg_size), &I);
  if (direction & UP)
    updateAnalysis(I.getInsertedValueOperand(),
                   getAnalysis(&I).ShiftIndices(dl, off, ins2_size, 0), &I);
  auto new_res =
      getAnalysis(I.getAggregateOperand()).Clear(off, off + ins_size, agg_size);
  // A bounds check may expose an intermediate expression to an error path.
  // The saved index itself still has only integer uses.
  auto *value = I.getInsertedValueOperand();
  TypeTree inserted = getAnalysis(value);
  if (auto *index = dyn_cast<Instruction>(value))
    if (index->getMetadata("enzyme_taped_index") && mustRemainInteger(index))
      inserted = TypeTree(BaseType::Integer).Only(-1, index);
  auto shifted = inserted.ShiftIndices(dl, 0, ins_size, off);
  new_res |= shifted;
  if (direction & DOWN)
    updateAnalysis(&I, new_res, &I);
}

void TypeAnalyzer::dump(llvm::raw_ostream &ss) {
  ss << "<analysis>\n";
  // We don't care about correct MD node numbering here.
#if LLVM_VERSION_MAJOR >= 24
  ModuleSlotTracker MST(fntypeinfo.Function->getParent());
#else
  ModuleSlotTracker MST(fntypeinfo.Function->getParent(),
                        /*ShouldInitializeAllMetadata*/ false);
#endif
  for (auto &pair : analysis) {
    if (auto F = dyn_cast<Function>(pair.first))
      ss << "@" << F->getName();
    else
      pair.first->print(ss, MST);
    ss << ": " << pair.second.str()
       << ", intvals: " << to_string(knownIntegralValues(pair.first)) << "\n";
  }
  ss << "</analysis>\n";
}

void TypeAnalyzer::visitAtomicRMWInst(llvm::AtomicRMWInst &I) {
  if (!checkHypothesisPointerOperand(I.getPointerOperand(), &I))
    return;

  Value *Args[2] = {nullptr, I.getOperand(1)};
  TypeTree Ret = getAnalysis(&I);
  auto &DL = I.getParent()->getParent()->getParent()->getDataLayout();
  auto LoadSize = (DL.getTypeSizeInBits(I.getType()) + 7) / 8;
  TypeTree LHS = getAnalysis(I.getOperand(0)).Lookup(LoadSize, DL);
  TypeTree RHS = getAnalysis(I.getOperand(1));

  switch (I.getOperation()) {
  case AtomicRMWInst::Xchg: {
    auto tmp = LHS;
    LHS = RHS;
    RHS = tmp;
    bool Legal = true;
    LHS.checkedOrIn(Ret, /*PointerIntSame*/ false, Legal);
    if (!Legal) {
      std::string str;
      raw_string_ostream ss(str);
      if (!CustomErrorHandler) {
        dump(ss);
      }
      ss << I << "\n";
      ss << "Illegal visitAtomicRMWInst::orIn: " << LHS.str()
         << " right: " << Ret.str() << "\n";
      ss << *I.getOperand(0) << " " << getAnalysis(I.getOperand(0)).str()
         << "\n";
      ss << *I.getOperand(1) << " " << getAnalysis(I.getOperand(1)).str();
      if (CustomErrorHandler) {
        CustomErrorHandler(str.c_str(), wrap(&I),
                           ErrorType::IllegalTypeAnalysis, (void *)this,
                           wrap(&I), nullptr);
        return;
      }
      EmitFailure("IllegalUpdateAnalysis", I.getDebugLoc(), &I, ss.str());
      return;
    }
    Ret = tmp;
    break;
  }
  case AtomicRMWInst::Add:
    visitBinaryOperation(DL, I.getType(), BinaryOperator::Add, Args, Ret, LHS,
                         RHS, &I);
    break;
  case AtomicRMWInst::Sub:
    visitBinaryOperation(DL, I.getType(), BinaryOperator::Sub, Args, Ret, LHS,
                         RHS, &I);
    break;
  case AtomicRMWInst::And:
    visitBinaryOperation(DL, I.getType(), BinaryOperator::And, Args, Ret, LHS,
                         RHS, &I);
    break;
  case AtomicRMWInst::Or:
    visitBinaryOperation(DL, I.getType(), BinaryOperator::Or, Args, Ret, LHS,
                         RHS, &I);
    break;
  case AtomicRMWInst::Xor:
    visitBinaryOperation(DL, I.getType(), BinaryOperator::Xor, Args, Ret, LHS,
                         RHS, &I);
    break;
  case AtomicRMWInst::FAdd:
    visitBinaryOperation(DL, I.getType(), BinaryOperator::FAdd, Args, Ret, LHS,
                         RHS, &I);
    break;
  case AtomicRMWInst::FSub:
    visitBinaryOperation(DL, I.getType(), BinaryOperator::FSub, Args, Ret, LHS,
                         RHS, &I);
    break;
  case AtomicRMWInst::FMax:
  case AtomicRMWInst::FMin: {
    // fmax/fmin only operate on floating-point values, so the memory
    // operand, the value operand, and the result all carry the scalar
    // floating-point type.
    Type *ScalarTy = I.getType()->getScalarType();
    if (ScalarTy->isFloatingPointTy()) {
      TypeTree FltTT = TypeTree(ConcreteType(ScalarTy)).Only(-1, &I);
      LHS = FltTT;
      RHS = FltTT;
      Ret = FltTT;
    }
    break;
  }
  case AtomicRMWInst::Max:
  case AtomicRMWInst::Min:
  case AtomicRMWInst::UMax:
  case AtomicRMWInst::UMin:
  case AtomicRMWInst::Nand:
  default:
    break;
  }

  if (direction & UP) {
    TypeTree ptr = LHS.PurgeAnything()
                       .ShiftIndices(DL, /*start*/ 0, LoadSize, /*addOffset*/ 0)
                       .Only(-1, &I);
    ptr.insert({-1}, BaseType::Pointer);
    updateAnalysis(I.getOperand(0), ptr, &I);
    updateAnalysis(I.getOperand(1), RHS, &I);
  }

  if (direction & DOWN) {
    if (Ret[{-1}] == BaseType::Anything && LHS[{-1}] != BaseType::Anything)
      Ret = LHS;
    if (I.getType()->isIntOrIntVectorTy() && Ret[{-1}] == BaseType::Anything) {
      if (mustRemainInteger(&I)) {
        Ret = TypeTree(BaseType::Integer).Only(-1, &I);
      }
    }
    updateAnalysis(&I, Ret, &I);
  }
}

/// The float type of the result of a binary operator that only moves whole
/// floats between the lanes of an integer holding nothing but floats of that
/// type, or nullptr. SROA packs a small float aggregate (a pair of floats, such
/// as a ComplexF32) into an integer with zext, shl by the float width and a
/// disjoint or, and unpacks the upper float with lshr by the float width and
/// trunc. An and that selects whole lanes likewise keeps or zeroes each float.
/// Vacated lanes hold zero bits, a float zero, as for zext, whose result keeps
/// its operand's float type. ConcreteType::binopIn would make these
/// results unknown (float op integer) or reject them (float | float).
static Type *packedFloatLanes(const DataLayout &dl, Type *T,
                              Instruction::BinaryOps Opcode, Value *Args[2],
                              const TypeTree &LHS, const TypeTree &RHS) {
  if (!T || !T->isIntegerTy())
    return nullptr;
  unsigned width = T->getIntegerBitWidth();
  switch (Opcode) {
  case BinaryOperator::And: {
    for (unsigned i = 0; i < 2; ++i) {
      auto CI = dyn_cast_or_null<ConstantInt>(Args[i]);
      if (!CI)
        continue;
      Type *FT = (i == 0 ? RHS : LHS).allFloat(T, dl);
      if (FT && masksWholeLanes(CI->getValue(), dl.getTypeSizeInBits(FT)))
        return FT;
    }
    return nullptr;
  }
  case BinaryOperator::LShr:
  case BinaryOperator::Shl: {
    auto CI = dyn_cast_or_null<ConstantInt>(Args[1]);
    if (!CI)
      return nullptr;
    Type *FT = LHS.allFloat(T, dl);
    if (!FT)
      return nullptr;
    unsigned fbits = dl.getTypeSizeInBits(FT);
    if (fbits == 0 || width % fbits != 0)
      return nullptr;
    const APInt &amount = CI->getValue();
    if (!amount.ult(width) || amount.urem(fbits) != 0)
      return nullptr;
    return FT;
  }
  case BinaryOperator::Or: {
    if (!Args[0] || !Args[1] || !isStructurallyDisjointOr(Args[0], Args[1]))
      return nullptr;
    Type *FT = LHS.allFloat(T, dl);
    if (!FT || FT != RHS.allFloat(T, dl))
      return nullptr;
    unsigned fbits = dl.getTypeSizeInBits(FT);
    if (!masksWholeLanes(structurallyZeroBits(Args[0]), fbits) ||
        !masksWholeLanes(structurallyZeroBits(Args[1]), fbits))
      return nullptr;
    return FT;
  }
  default:
    return nullptr;
  }
}

/// What the type of the first byte of an integer says about its other bytes
enum class ByteTypes {
  /// They have that type, or the first byte has none.
  Same,
  /// Some of them have no type yet.
  Unknown,
  /// One of them has another type: the integer holds several values.
  Differ,
};

/// How many bytes a value of type CT has, 1 if any number of them has it
static int bytesOfType(const DataLayout &dl, ConcreteType CT) {
  if (auto FT = CT.isFloat())
    return (dl.getTypeSizeInBits(FT) + 7) / 8;
  return CT == BaseType::Pointer ? dl.getPointerSize() : 1;
}

/// Whether a byte belongs to an integer, or is zero
static bool isIntegerByte(ConcreteType CT) {
  return CT == BaseType::Integer || CT == BaseType::Anything;
}

/// A byte that is zero counts as part of the integer beside it.
static ByteTypes compareBytes(const DataLayout &dl, Type *T,
                              const TypeTree &TT) {
  if (!T || !T->isIntegerTy() || TT[{-1}].isKnown())
    return ByteTypes::Same;
  ConcreteType seen = TT[{0}];
  if (!seen.isKnown())
    return ByteTypes::Same;
  int size = (dl.getTypeSizeInBits(T) + 7) / 8;
  auto result = ByteTypes::Same;
  for (int i = bytesOfType(dl, seen); i < size;) {
    ConcreteType CT = TT[{i}];
    i += bytesOfType(dl, CT);
    if (!CT.isKnown()) {
      result = ByteTypes::Unknown;
    } else if (CT != seen) {
      if (!isIntegerByte(CT) || !isIntegerByte(seen))
        return ByteTypes::Differ;
      seen = BaseType::Integer;
    }
  }
  return result;
}

/// Whether the type of some bytes of an integer is known and that of others is
/// not. That a byte is zero says nothing.
static bool partlyKnown(const DataLayout &dl, Type *T, const TypeTree &TT) {
  if (!T->isIntegerTy() || TT[{-1}].isKnown())
    return false;
  int size = (dl.getTypeSizeInBits(T) + 7) / 8;
  bool known = false, unknown = false;
  for (int i = 0; i < size;) {
    ConcreteType CT = TT[{i}];
    unknown |= !CT.isKnown();
    known |= CT.isKnown() && CT != BaseType::Anything;
    i += bytesOfType(dl, CT);
  }
  return known && unknown;
}

/// Whether an integer holds a number beside values of another type
static bool holdsNumberBeside(const DataLayout &dl, Type *T,
                              const TypeTree &TT) {
  if (compareBytes(dl, T, TT) != ByteTypes::Differ)
    return false;
  int size = (dl.getTypeSizeInBits(T) + 7) / 8;
  for (int i = 0; i < size; ++i)
    if (TT[{i}].isFloat())
      return true;
  return false;
}

/// Whether all that is known of an integer is that some of its bytes are zero.
/// That says nothing about the others.
static bool onlyZerosKnown(const DataLayout &dl, Type *T, const TypeTree &TT) {
  if (!T || !T->isIntegerTy() || TT[{-1}].isKnown())
    return false;
  int size = (dl.getTypeSizeInBits(T) + 7) / 8;
  bool unknown = false;
  for (int i = 0; i < size; ++i) {
    ConcreteType CT = TT[{i}];
    if (CT.isKnown() && CT != BaseType::Anything)
      return false;
    unknown |= !CT.isKnown();
  }
  return unknown;
}

/// Where a byte of the result of an operator comes from: an operand, or one of
/// these, and its place there
using ByteSource = std::pair<int, int>;
/// The byte is zero by construction, which is Anything.
constexpr int ZeroByte = -1;
/// The byte is computed from those at its place in both operands.
constexpr int ComputedByte = -2;

/// The type of an integer with the bytes `from`. Sets keepsFloat if a float
/// arrives there as a whole.
static TypeTree typeOfBytes(const DataLayout &dl, ArrayRef<ByteSource> from,
                            const TypeTree &LHS, const TypeTree &RHS,
                            bool &keepsFloat) {
  int size = from.size();
  TypeTree Result;
  for (int b = 0; b < size;) {
    auto [arg, at] = from[b];
    ConcreteType CT = BaseType::Unknown;
    if (arg == ZeroByte)
      CT = BaseType::Anything;
    else if (arg != ComputedByte)
      CT = (arg == 0 ? LHS : RHS)[{at}];
    else if (isIntegerByte(LHS[{at}]) && isIntegerByte(RHS[{at}]))
      CT = BaseType::Integer;
    int whole = bytesOfType(dl, CT);
    // Part of a float or a pointer is neither.
    bool complete = at % whole == 0 && b + whole <= size;
    for (int i = 1; complete && i < whole; i++)
      complete = from[b + i] == ByteSource(arg, at + i);
    if (!complete) {
      b++;
      continue;
    }
    if (CT.isKnown())
      Result.insert({b}, CT);
    if (CT.isFloat())
      keepsFloat = true;
    b += whole;
  }
  Result.CanonicalizeInPlace(size, dl);
  return Result;
}

/// The type of an integer whose bytes an or or a shift by a constant only moves
/// around, as where a { float, int } is packed into an i64 with zext, shl and
/// or, and its int taken out again with lshr. The parts differ in type, so each
/// byte has the type that it has in the operand it comes from. A byte that is
/// zero by construction is Anything. Empty if the operator does more than that,
/// or if the types of the whole operands already say what the result is.
static TypeTree packedBytes(const DataLayout &dl, Type *T,
                            Instruction::BinaryOps Opcode, Value *Args[2],
                            const TypeTree &LHS, const TypeTree &RHS) {
  if (!T || !T->isIntegerTy() || dl.isBigEndian())
    return TypeTree();
  unsigned width = T->getIntegerBitWidth();
  if (width % 8 != 0 || width > 128)
    return TypeTree();
  int size = width / 8;
  SmallVector<ByteSource, 16> from(size, {ZeroByte, 0});
  // An or keeps its former type unless it puts a float beside something else.
  bool moves = false;
  switch (Opcode) {
  case BinaryOperator::Or: {
    if (!Args[0] || !Args[1] || !isStructurallyDisjointOr(Args[0], Args[1]))
      return TypeTree();
    for (int i = 0; i < 2; i++) {
      APInt zero = structurallyZeroBits(Args[i]);
      for (int b = 0; b < size; b++) {
        if (zero.extractBits(8, 8 * b).isAllOnes())
          continue;
        // The byte holds bits of both operands.
        if (from[b].first != ZeroByte)
          return TypeTree();
        from[b] = {i, b};
      }
    }
    break;
  }
  case BinaryOperator::LShr:
  case BinaryOperator::Shl: {
    auto CI = dyn_cast_or_null<ConstantInt>(Args[1]);
    if (!CI || !CI->getValue().ult(width) || CI->getValue().urem(8) != 0 ||
        LHS[{-1}].isKnown())
      return TypeTree();
    int by = CI->getZExtValue() / 8;
    if (Opcode == BinaryOperator::Shl)
      by = -by;
    for (int b = 0; b < size; b++)
      if (b + by >= 0 && b + by < size)
        from[b] = {0, b + by};
    moves = true;
    break;
  }
  default:
    return TypeTree();
  }

  TypeTree Result = typeOfBytes(dl, from, LHS, RHS, moves);
  return moves ? Result : TypeTree();
}

/// Whether no number that an operand holds is left in the result, as where a
/// hash is computed from a struct in an integer
static bool breaksNumbers(Instruction::BinaryOps Opcode, Value *Args[2]) {
  auto CI = dyn_cast_or_null<ConstantInt>(Args[1]);
  if (!CI)
    return false;
  const APInt &C = CI->getValue();
  switch (Opcode) {
  case BinaryOperator::Mul:
  case BinaryOperator::UDiv:
  case BinaryOperator::SDiv:
  case BinaryOperator::URem:
  case BinaryOperator::SRem:
    return C.ugt(1) && !C.isPowerOf2();
  case BinaryOperator::Shl:
  case BinaryOperator::LShr:
  case BinaryOperator::AShr:
    return C.ult(C.getBitWidth()) && C.urem(8) != 0;
  default:
    return false;
  }
}

/// The type of the result where an operand is an integer that holds several
/// values, of which the type of its first byte says nothing. An and, or or xor
/// changes each byte by itself, and leaves one alone for some constants, as
/// where a flag beside a float is changed. What a shift by a constant leaves of
/// an integer is one. Anything else mixes the values up and has no type.
static TypeTree mixedBytes(const DataLayout &dl, Type *T,
                           Instruction::BinaryOps Opcode, Value *Args[2],
                           const TypeTree &LHS, const TypeTree &RHS) {
  unsigned width = T->getIntegerBitWidth();
  if (width % 8 != 0 || width > 128 || dl.isBigEndian())
    return TypeTree();
  int size = width / 8;
  bool keepsFloat = false;
  switch (Opcode) {
  case BinaryOperator::And:
  case BinaryOperator::Or:
  case BinaryOperator::Xor: {
    SmallVector<ByteSource, 16> from;
    for (int b = 0; b < size; b++)
      from.push_back({ComputedByte, b});
    for (int i = 0; i < 2; i++) {
      if (!Args[i])
        continue;
      APInt zero = structurallyZeroBits(Args[i]);
      auto CI = dyn_cast<ConstantInt>(Args[i]);
      for (int b = 0; b < size; b++) {
        bool zeros = zero.extractBits(8, 8 * b).isAllOnes();
        bool ones = CI && CI->getValue().extractBits(8, 8 * b).isAllOnes();
        if (Opcode == BinaryOperator::And
                ? zeros
                : Opcode == BinaryOperator::Or && ones)
          from[b] = {ZeroByte, 0};
        else if ((Opcode == BinaryOperator::And ? ones : zeros) &&
                 from[b].first == ComputedByte)
          from[b] = {1 - i, b};
      }
    }
    TypeTree Result = typeOfBytes(dl, from, LHS, RHS, keepsFloat);
    for (int b = 0; b < size; b++)
      if (!isIntegerByte(Result[{b}]))
        return Result;
    return TypeTree(BaseType::Integer).Only(-1, nullptr);
  }
  case BinaryOperator::Shl:
  case BinaryOperator::LShr:
  case BinaryOperator::AShr: {
    auto CI = dyn_cast_or_null<ConstantInt>(Args[1]);
    if (!CI || !CI->getValue().ult(width))
      return TypeTree();
    int by = CI->getZExtValue() / 8;
    bool up = Opcode == BinaryOperator::Shl;
    for (int b = up ? 0 : by; b < (up ? size - by : size); b++)
      if (!isIntegerByte(LHS[{b}]))
        return TypeTree();
    return TypeTree(BaseType::Integer).Only(-1, nullptr);
  }
  default:
    return TypeTree();
  }
}

bool TypeAnalyzer::takesFirst(const DataLayout &dl, Type *T,
                              const TypeTree &V) {
  auto bytes = compareBytes(dl, T, V);
  if (bytes == ByteTypes::Unknown && !interprocedural.byByte)
    interprocedural.tookPart = true;
  return bytes == ByteTypes::Same ||
         (bytes == ByteTypes::Unknown && !interprocedural.byByte);
}

/// The place of a number of `size` bytes in the result of I if it is at byte
/// `at` of an operand and I leaves it whole, -1 otherwise
static int placeInResult(const DataLayout &dl, const Use &U, int at, int size) {
  auto &I = *cast<Instruction>(U.getUser());
  unsigned op = U.getOperandNo();
  if (!I.getType()->isIntOrIntVectorTy())
    return -1;
  if (isa<PHINode>(I) || isa<FreezeInst>(I) || isa<BitCastInst>(I))
    return at;
  if (isa<SelectInst>(I))
    return op == 0 ? -1 : at;
  int resultBits = dl.getTypeSizeInBits(I.getType());
  auto fits = [&](int place) {
    return place >= 0 && 8 * (place + size) <= resultBits ? place : -1;
  };
  if (auto II = dyn_cast<IntrinsicInst>(&I))
    switch (II->getIntrinsicID()) {
    case Intrinsic::expect:
    case Intrinsic::expect_with_probability:
      return op == 0 ? at : -1;
    case Intrinsic::smax:
    case Intrinsic::smin:
    case Intrinsic::umax:
    case Intrinsic::umin:
      return at;
    default:
      return -1;
    }
  if (isa<InsertElementInst>(I) || isa<ExtractElementInst>(I)) {
    bool insert = isa<InsertElementInst>(I);
    auto CI = dyn_cast<ConstantInt>(I.getOperand(insert ? 2 : 1));
    int bits =
        dl.getTypeSizeInBits(insert ? I.getOperand(1)->getType() : I.getType());
    if (!CI || bits % 8 != 0 || CI->getValue().ugt(64))
      return -1;
    int from = CI->getZExtValue() * bits / 8;
    if (!insert)
      return fits(at - from);
    if (op == 1)
      return fits(from + at);
    return at + size <= from || from + bits / 8 <= at ? at : -1;
  }
  if (!I.getType()->isIntegerTy())
    return -1;
  if (isa<TruncInst>(I) || isa<ZExtInst>(I) || isa<SExtInst>(I))
    return fits(at);
  auto BO = dyn_cast<BinaryOperator>(&I);
  if (!BO)
    return -1;
  Value *other = I.getOperand(1 - op);
  auto CI = dyn_cast<ConstantInt>(other);
  switch (BO->getOpcode()) {
  case BinaryOperator::And:
    return CI && CI->getValue().extractBits(8 * size, 8 * at).isAllOnes() ? at
                                                                          : -1;
  case BinaryOperator::Sub:
    if (op == 1)
      return -1;
    [[fallthrough]];
  case BinaryOperator::Or:
  case BinaryOperator::Xor:
  case BinaryOperator::Add:
    return structurallyZeroBits(other).extractBits(8 * size, 8 * at).isAllOnes()
               ? at
               : -1;
  case BinaryOperator::Shl:
  case BinaryOperator::LShr:
  case BinaryOperator::AShr: {
    if (op != 0 || !CI || !CI->getValue().ult(resultBits) ||
        CI->getZExtValue() % 8 != 0)
      return -1;
    int by = CI->getZExtValue() / 8;
    return fits(BO->getOpcode() == BinaryOperator::Shl ? at + by : at - by);
  }
  default:
    return -1;
  }
}

void TypeAnalyzer::checkPackedNumbers() {
  auto &dl = fntypeinfo.Function->getParent()->getDataLayout();
  if (dl.isBigEndian())
    return;
  // Each integer that holds a whole number, with the place and size of that
  SetVector<std::pair<Value *, std::pair<int, int>>> numbers;
  auto addNumbersOf = [&](Value &V) {
    if (!V.getType()->isIntOrIntVectorTy() ||
        isa<ScalableVectorType>(V.getType()))
      return;
    auto found = analysis.find(&V);
    if (found == analysis.end())
      return;
    int size = dl.getTypeSizeInBits(V.getType()) / 8;
    // A float that is widened with zeros has its type in all bytes.
    auto isZero = [&](int at, int bytes) {
      return V.getType()->isIntegerTy() &&
             (structurallyZeroBits(&V) | computeKnownBits(&V, dl).Zero)
                 .extractBits(8 * bytes, 8 * at)
                 .isAllOnes();
    };
    for (int at = 0; at < size;) {
      ConcreteType CT = found->second[{at}];
      int bytes = bytesOfType(dl, CT);
      if (CT.isFloat() && at + bytes <= size && !isZero(at, bytes))
        numbers.insert({&V, {at, bytes}});
      at += bytes;
    }
  };
  for (auto &arg : fntypeinfo.Function->args())
    addNumbersOf(arg);
  for (auto &I : instructions(*fntypeinfo.Function))
    addNumbersOf(I);

  for (size_t i = 0; i < numbers.size(); ++i) {
    Value *V = numbers[i].first;
    auto [at, size] = numbers[i].second;
    for (const Use &U : V->uses()) {
      auto I = dyn_cast<Instruction>(U.getUser());
      if (!I)
        continue;
      int place = placeInResult(dl, U, at, size);
      if (place != -1) {
        numbers.insert({I, {place, size}});
        continue;
      }
      auto call = dyn_cast<CallBase>(I);
      bool leaves = isa<ReturnInst>(I) || isa<InsertValueInst>(I) ||
                    (isa<StoreInst>(I) && U.getOperandNo() == 0) ||
                    (isa<AtomicRMWInst>(I) && U.getOperandNo() == 1) ||
                    (isa<AtomicCmpXchgInst>(I) && U.getOperandNo() == 2) ||
                    (call && !isa<IntrinsicInst>(I) && call->isArgOperand(&U));
      if (!leaves)
        continue;
      const TypeTree &TT = getAnalysis(V);
      bool lost = false;
      for (int b = at; b < at + size; ++b)
        lost |= isIntegerByte(TT[{b}]);
      if (!lost)
        continue;
      interprocedural.tookPart = true;
      if (deferConflict())
        return;
      std::string str;
      raw_string_ostream ss(str);
      ss << "Illegal type analysis: the number at byte " << at << " of " << *V
         << " " << TT.str() << " is taken for an integer in " << *I << "\n";
      if (CustomErrorHandler) {
        CustomErrorHandler(str.c_str(), wrap(V), ErrorType::IllegalTypeAnalysis,
                           (void *)this, wrap(I), nullptr);
        return;
      }
      EmitFailure("IllegalUpdateAnalysis", I->getDebugLoc(), I, ss.str());
      report_fatal_error("Performed illegal updateAnalysis");
    }
  }
}

/// How many addresses the integer S adds up: 1 for a pointer cast to an
/// integer, with or without an offset, 0 for an integer or the distance between
/// two pointers, and -1 for an address with its sign reversed, as in
/// `offset - src`. A term that is not known to be an address counts 0.
static int countAddresses(const SCEV *S, TypeAnalyzer &TA) {
  // Only the pointer-to-integer cast (PtrToAddr in LLVM 24) has a pointer
  // operand. Integer extensions and truncations contribute no address.
  if (auto *Cast = dyn_cast<SCEVCastExpr>(S))
    return Cast->getOperand()->getType()->isPointerTy();
  if (auto U = dyn_cast<SCEVUnknown>(S))
    return isa<PtrToIntOperator>(U->getValue()) ||
           TA.getAnalysis(U->getValue()).Inner0() == BaseType::Pointer;
  if (auto Sum = dyn_cast<SCEVAddExpr>(S)) {
    int count = 0;
    for (const SCEV *Op : Sum->operands())
      count += countAddresses(Op, TA);
    return count;
  }
  // A recurrence adds integers to what it starts with.
  if (auto AR = dyn_cast<SCEVAddRecExpr>(S))
    return countAddresses(AR->getStart(), TA);
  if (auto Mul = dyn_cast<SCEVMulExpr>(S))
    if (Mul->getNumOperands() == 2 && Mul->getOperand(0)->isAllOnesValue())
      return -countAddresses(Mul->getOperand(1), TA);
  return 0;
}

/// Add to Tree what an integer result says of an operand, unless the operand is
/// known to be something else: a program may use the bits of an address or of a
/// float as an integer.
static void orInIfLegal(TypeTree &Tree, const TypeTree &New) {
  TypeTree Merged = Tree;
  bool Legal = true;
  Merged.checkedOrIn(New, /*PointerIntSame*/ false, Legal);
  if (Legal)
    Tree = Merged;
}

void TypeAnalyzer::visitBinaryOperation(const DataLayout &dl, llvm::Type *T,
                                        llvm::Instruction::BinaryOps Opcode,
                                        Value *Args[2], TypeTree &Ret,
                                        TypeTree &LHS, TypeTree &RHS,
                                        Instruction *origin) {
  if (Opcode == BinaryOperator::FAdd || Opcode == BinaryOperator::FSub ||
      Opcode == BinaryOperator::FMul || Opcode == BinaryOperator::FDiv ||
      Opcode == BinaryOperator::FRem) {
    auto ty = T->getScalarType();
    assert(ty->isFloatingPointTy());
    ConcreteType dt(ty);
    if (direction & UP) {
      bool LegalOr = true;
      auto Data = TypeTree(dt).Only(-1, nullptr);
      LHS.checkedOrIn(Data, /*PointerIntSame*/ false, LegalOr);
      if (CustomErrorHandler && !LegalOr) {
        if (deferConflict())
          return;
        std::string str;
        raw_string_ostream ss(str);
        ss << "Illegal updateAnalysis prev:" << LHS.str()
           << " new: " << Data.str() << '\n';
        if (Args[0])
          ss << "val: " << *Args[0];
        ss << "origin: " << *origin;
        CustomErrorHandler(str.c_str(), wrap(Args[0] ? Args[0] : origin),
                           ErrorType::IllegalTypeAnalysis, (void *)this,
                           wrap(origin), nullptr);
      }
      RHS.checkedOrIn(Data, /*PointerIntSame*/ false, LegalOr);
      if (CustomErrorHandler && !LegalOr) {
        if (deferConflict())
          return;
        std::string str;
        raw_string_ostream ss(str);
        ss << "Illegal updateAnalysis prev:" << RHS.str()
           << " new: " << Data.str() << "\n";
        ss << "val: " << *Args[1];
        ss << "origin: " << *origin;
        CustomErrorHandler(str.c_str(), wrap(Args[1]),
                           ErrorType::IllegalTypeAnalysis, (void *)this,
                           wrap(origin), nullptr);
      }
    }
    if (direction & DOWN)
      Ret |= TypeTree(dt).Only(-1, nullptr);
  } else {
    auto AnalysisLHS = LHS.Data0();
    auto AnalysisRHS = RHS.Data0();
    auto AnalysisRet = Ret.Data0();
    if (onlyZerosKnown(dl, T, LHS))
      AnalysisLHS = TypeTree();
    if (onlyZerosKnown(dl, T, RHS))
      AnalysisRHS = TypeTree();
    if (onlyZerosKnown(dl, T, Ret))
      AnalysisRet = TypeTree();

    if (Opcode == BinaryOperator::Add || Opcode == BinaryOperator::Sub) {
      if (!takesFirst(dl, T, LHS))
        AnalysisLHS = TypeTree();
      if (!takesFirst(dl, T, RHS))
        AnalysisRHS = TypeTree();
    }
    if (!takesFirst(dl, T, Ret) && interprocedural.byByte)
      AnalysisRet = TypeTree();

    // LLVM hoists the part `offset - src` of an overlap check
    // `dst - src + offset < size` out of a loop. That part holds an address
    // with its sign reversed, which no type describes: it is not a pointer, and
    // not an integer either, because adding an address to it gives an integer.
    bool reversedAddress = false;
    int addresses = 0;
    if ((Opcode == BinaryOperator::Add || Opcode == BinaryOperator::Sub ||
         Opcode == BinaryOperator::Mul) &&
        isa<BinaryOperator>(origin) && SE.isSCEVable(T) &&
        !(AnalysisLHS[{}] == BaseType::Integer &&
          AnalysisRHS[{}] == BaseType::Integer)) {
      reversedAddress = countAddresses(SE.getSCEV(Args[0]), *this) < 0 ||
                        countAddresses(SE.getSCEV(Args[1]), *this) < 0;
      addresses = countAddresses(SE.getSCEV(origin), *this);
    }

    switch (Opcode) {
    case BinaryOperator::Sub:
      // ptr - ptr => int and int - int => int; thus int = a - b says only that
      // these are equal ptr - int => ptr and int - ptr => ptr; thus
      // howerver we do not want to propagate underlying ptr types since it's
      // legal to subtract unrelated pointer
      if (direction & UP) {
        if (AnalysisRet[{}] == BaseType::Integer && !reversedAddress) {
          orInIfLegal(
              LHS,
              TypeTree(AnalysisRHS[{}]).PurgeAnything().Only(-1, nullptr));
          orInIfLegal(
              RHS,
              TypeTree(AnalysisLHS[{}]).PurgeAnything().Only(-1, nullptr));
        }
        if (AnalysisRet[{}] == BaseType::Pointer) {
          if (AnalysisLHS[{}] == BaseType::Pointer) {
            RHS |= TypeTree(BaseType::Integer).Only(-1, nullptr);
          }
          if (AnalysisRHS[{}] == BaseType::Integer) {
            LHS |= TypeTree(BaseType::Pointer).Only(-1, nullptr);
          }
        }
      }
      break;

    case BinaryOperator::Add:
    case BinaryOperator::Mul:
      // if a + b or a * b == int, then a and b must be ints, unless one is an
      // address and the other an address with its sign reversed
      if (direction & UP) {
        if (AnalysisRet[{}] == BaseType::Integer && !reversedAddress) {
          orInIfLegal(LHS, TypeTree(BaseType::Integer).Only(-1, nullptr));
          orInIfLegal(RHS, TypeTree(BaseType::Integer).Only(-1, nullptr));
        }
      }
      break;

    case BinaryOperator::And:
    case BinaryOperator::Xor:
      if (direction & UP)
        for (int i = 0; i < 2; ++i) {
          Type *FT = nullptr;
          if (!(FT = Ret.allFloat(origin, dl)))
            continue;
          // If ^ against 0b10000000000 (negation) or & against 0b01111111111
          // (fabs) gives a float, the other operand is that float. A float
          // operand does not make the result of the & one: code masks a
          // float's bits this way also to use them as an integer, as libm
          // does to read its exponent.
          bool validXor = Opcode == BinaryOperator::Xor
                              ? containsOnlyAtMostTopBit(Args[i], FT, dl)
                              : clearsOnlyTopBit(Args[i], FT, dl);
          if (validXor) {
            bool Legal = true;
            ((i == 0) ? RHS : LHS)
                .checkedOrIn(TypeTree(FT).Only(-1, nullptr),
                             /*pointerintsame*/ false, Legal);

            if (!Legal) {
              if (deferConflict())
                return;
              std::string str;
              raw_string_ostream ss(str);
              if (!CustomErrorHandler) {
                llvm::errs() << *fntypeinfo.Function->getParent() << "\n";
                llvm::errs() << *fntypeinfo.Function << "\n";
                dump(ss);
              }
              ss << "Illegal updateBinop ("
                 << (Opcode == BinaryOperator::Xor ? "xor" : "and")
                 << " up) Analysis " << *origin << "\n";
              ss << " (i=" << i << ") " << (i == 0 ? "RHS" : "LHS") << " "
                 << ((i == 0) ? RHS : LHS).str() << " FT from ret: " << *FT
                 << "\n";
              if (CustomErrorHandler) {
                CustomErrorHandler(str.c_str(), wrap(origin),
                                   ErrorType::IllegalTypeAnalysis, (void *)this,
                                   wrap(origin), nullptr);
              }
              EmitFailure("IllegalUpdateAnalysis", origin->getDebugLoc(),
                          origin, ss.str());
              report_fatal_error("Performed illegal updateAnalysis");
            }
          }
        }
      break;
    case BinaryOperator::Or:
      for (int i = 0; i < 2; ++i) {
        Type *FT = nullptr;
        if (!(FT = Ret.allFloat(origin, dl)))
          continue;
        // If | against a number only or'ing the exponent, the result is a float
        bool validXor = false;
        if (auto CIT = dyn_cast_or_null<ConstantInt>(Args[i])) {
          if (dl.getTypeSizeInBits(FT) != dl.getTypeSizeInBits(CIT->getType()))
            continue;
          auto CI = CIT->getValue();
#if LLVM_VERSION_MAJOR > 16
          if (CI.isZero())
#else
          if (CI.isNullValue())
#endif
          {
            validXor = true;
          } else if (
              !CI.isNegative() &&
              ((FT->isFloatTy()
#if LLVM_VERSION_MAJOR > 16
                && (CI & ~0b01111111100000000000000000000000ULL).isZero()
#else
                && (CI & ~0b01111111100000000000000000000000ULL).isNullValue()
#endif
                    ) ||
               (FT->isDoubleTy()
#if LLVM_VERSION_MAJOR > 16
                &&
                (CI &
                 ~0b0111111111110000000000000000000000000000000000000000000000000000ULL)
                    .isZero()
#else
                &&
                (CI &
                 ~0b0111111111110000000000000000000000000000000000000000000000000000ULL)
                    .isNullValue()
#endif
                    ))) {
            validXor = true;
          }
        } else if (auto CV = dyn_cast_or_null<ConstantVector>(Args[i])) {
          validXor = true;
          if (dl.getTypeSizeInBits(FT) !=
              dl.getTypeSizeInBits(CV->getType()->getElementType()))
            continue;
          for (size_t laneIndex = 0, end = CV->getNumOperands();
               laneIndex < end; ++laneIndex) {
            auto *laneConstant =
                dyn_cast<ConstantInt>(CV->getOperand(laneIndex));
            if (!laneConstant) {
              validXor = false;
              break;
            }
            auto CI = laneConstant->getValue();

#if LLVM_VERSION_MAJOR > 16
            if (CI.isZero())
#else
            if (CI.isNullValue())
#endif
            {
            } else if (
                !CI.isNegative() &&
                ((FT->isFloatTy()
#if LLVM_VERSION_MAJOR > 16
                  && (CI & ~0b01111111100000000000000000000000ULL).isZero()
#else
                  && (CI & ~0b01111111100000000000000000000000ULL).isNullValue()
#endif
                      ) ||
                 (FT->isDoubleTy()
#if LLVM_VERSION_MAJOR > 16
                  &&
                  (CI &
                   ~0b0111111111110000000000000000000000000000000000000000000000000000ULL)
                      .isZero()
#else
                  &&
                  (CI &
                   ~0b0111111111110000000000000000000000000000000000000000000000000000ULL)
                      .isNullValue()
#endif
                      ))) {
            } else
              validXor = false;
          }
        } else if (auto CV = dyn_cast_or_null<ConstantDataVector>(Args[i])) {
          validXor = true;
          if (dl.getTypeSizeInBits(FT) !=
              dl.getTypeSizeInBits(CV->getElementType()))
            continue;
          for (size_t i = 0, end = CV->getNumElements(); i < end; ++i) {
            auto CI = CV->getElementAsAPInt(i);
#if LLVM_VERSION_MAJOR > 16
            if (CI.isZero())
#else
            if (CI.isNullValue())
#endif
            {
            } else if (
                !CI.isNegative() &&
                ((FT->isFloatTy()
#if LLVM_VERSION_MAJOR > 16
                  && (CI & ~0b01111111100000000000000000000000ULL).isZero()
#else
                  && (CI & ~0b01111111100000000000000000000000ULL).isNullValue()
#endif
                      ) ||
                 (FT->isDoubleTy()
#if LLVM_VERSION_MAJOR > 16
                  &&
                  (CI &
                   ~0b0111111111110000000000000000000000000000000000000000000000000000ULL)
                      .isZero()
#else
                  &&
                  (CI &
                   ~0b0111111111110000000000000000000000000000000000000000000000000000ULL)
                      .isNullValue()
#endif
                      ))) {
            } else
              validXor = false;
          }
        }
        if (validXor) {
          ((i == 0) ? RHS : LHS) |= TypeTree(FT).Only(-1, nullptr);
        }
      }
      break;
    default:
      break;
    }

    if (direction & DOWN) {
      // A value computed from an address that is already typed as an integer
      // (e.g. by an integer TBAA store) stays one when all its uses do, as the
      // address itself does in visitPtrToIntInst.
      if (AnalysisRet[{}] == BaseType::Integer && isa<BinaryOperator>(origin) &&
          mustRemainInteger(origin))
        return;
      if (Type *FT = packedFloatLanes(dl, T, Opcode, Args, LHS, RHS)) {
        Ret = TypeTree(ConcreteType(FT)).Only(-1, nullptr);
        return;
      }
      // A shift moves the bytes, but while only an integer is known in them,
      // the result counts as one.
      bool shiftsPart =
          (Opcode == BinaryOperator::Shl || Opcode == BinaryOperator::LShr) &&
          AnalysisLHS[{}] == BaseType::Integer &&
          compareBytes(dl, T, LHS) == ByteTypes::Unknown &&
          takesFirst(dl, T, LHS);
      TypeTree Packed =
          shiftsPart ? TypeTree() : packedBytes(dl, T, Opcode, Args, LHS, RHS);
      if (Packed.isKnown()) {
        Ret = Packed;
        return;
      }
      bool takesLHS = takesFirst(dl, T, LHS), takesRHS = takesFirst(dl, T, RHS);
      if ((!takesLHS || !takesRHS) && !breaksNumbers(Opcode, Args)) {
        TypeTree Mixed = mixedBytes(dl, T, Opcode, Args, LHS, RHS);
        // The result has a type as a whole from before the types of all bytes
        // of the operand were known: the query starts again byte by byte. A
        // small result, as of `x & 1`, is an integer whatever x holds.
        ConcreteType former = isa<BinaryOperator>(origin)
                                  ? getAnalysis(origin)[{-1}]
                                  : ConcreteType(BaseType::Unknown);
        if (!interprocedural.byByte && former.isKnown() &&
            former != BaseType::Anything && Mixed[{-1}] != former &&
            !hasSmallIntegerRange(origin, SE)) {
          interprocedural.tookPart = true;
          updateAnalysis(origin, takesLHS ? RHS : LHS, origin);
          return;
        }
        Ret = Mixed;
        return;
      }
      TypeTree Result = AnalysisLHS;
      bool Legal = true;
      Result.binopIn(Legal, AnalysisRHS, Opcode);
      if (!Legal) {
        if (deferConflict())
          return;
        std::string str;
        raw_string_ostream ss(str);
        if (!CustomErrorHandler) {
          llvm::errs() << *fntypeinfo.Function->getParent() << "\n";
          llvm::errs() << *fntypeinfo.Function << "\n";
          dump(ss);
        }
        ss << "Illegal updateBinop Analysis " << *origin << "\n";
        ss << "Illegal binopIn(down): " << Opcode << " lhs: " << Result.str()
           << " rhs: " << AnalysisRHS.str() << "\n";
        if (CustomErrorHandler) {
          CustomErrorHandler(str.c_str(), wrap(origin),
                             ErrorType::IllegalTypeAnalysis, (void *)this,
                             wrap(origin), nullptr);
        }
        EmitFailure("IllegalUpdateAnalysis", origin->getDebugLoc(), origin,
                    ss.str());
        report_fatal_error("Performed illegal updateAnalysis");
      }
      if (Opcode == BinaryOperator::And) {
        for (int i = 0; i < 2; ++i) {
          bool isNegMask = false;
          if (Args[i]) {
            if (auto CI = dyn_cast<ConstantInt>(Args[i])) {
              // Masks wider than 64 bits (e.g. on i128) cannot be a small
              // negative number, and getSExtValue would assert on them.
              if (CI->getValue().getSignificantBits() <= 64) {
                int64_t andval = CI->getSExtValue();
                if (andval < 0 && andval >= -64) {
                  Result = (i == 0 ? AnalysisRHS : AnalysisLHS);
                  isNegMask = true;
                }
              }
            }
            if (!isNegMask) {
              for (auto andval :
                   fntypeinfo.knownIntegralValues(Args[i], DT, intseen, SE)) {
                if (andval <= 16 && andval >= 0) {
                  Result = TypeTree(BaseType::Integer);
                } else if (andval < 0 && andval >= -64) {
                  // If a small negative number, this just masks off the lower
                  // bits in this case we can say that this is the same as the
                  // other operand
                  Result = (i == 0 ? AnalysisRHS : AnalysisLHS);
                  isNegMask = true;
                }
              }
            }
          }
          // If we and a constant against an integer, the result remains an
          // integer
          if (!isNegMask && Args[i] && isa<ConstantInt>(Args[i]) &&
              (i == 0 ? AnalysisRHS : AnalysisLHS).Inner0() ==
                  BaseType::Integer) {
            Result = TypeTree(BaseType::Integer);
          }
        }
      } else if (Opcode == BinaryOperator::Add ||
                 Opcode == BinaryOperator::Sub) {
        for (int i = 0; i < 2; ++i) {
          if (i == 1 || Opcode == BinaryOperator::Add)
            if (auto CI = dyn_cast_or_null<ConstantInt>(Args[i])) {
              if (CI->isNegative() || CI->isZero() ||
                  CI->getLimitedValue() <= 4096) {
                // If add/sub with zero, small, or negative number, the result
                // is equal to the type of the other operand (and we don't need
                // to assume this was an "anything")
                Result = (i == 0 ? AnalysisRHS : AnalysisLHS);
              }
            }
        }
      } else if (Opcode == BinaryOperator::Mul) {
        for (int i = 0; i < 2; ++i) {
          // If we mul a constant against an integer, the result remains an
          // integer
          if (Args[i] && isa<ConstantInt>(Args[i]) &&
              (i == 0 ? AnalysisRHS : AnalysisLHS)[{}] == BaseType::Integer) {
            Result = TypeTree(BaseType::Integer);
          }
        }
      } else if (Opcode == BinaryOperator::URem) {
        if (auto CI = dyn_cast_or_null<ConstantInt>(Args[1])) {
          // If rem with a small integer, the result is also a small integer
          if (CI->getLimitedValue() <= 4096) {
            Result = TypeTree(BaseType::Integer);
          }
        }
      } else if (Opcode == BinaryOperator::Xor) {
        for (int i = 0; i < 2; ++i) {
          Type *FT;
          if (!(FT = (i == 0 ? RHS : LHS).allFloat(T, dl)))
            continue;
          // If ^ against 0b10000000000, the result is a float
          bool validXor = containsOnlyAtMostTopBit(Args[i], FT, dl);
          if (validXor) {
            Result = ConcreteType(FT);
          }
        }
      } else if (Opcode == BinaryOperator::Or) {
        for (int i = 0; i < 2; ++i) {
          Type *FT;
          if (!(FT = (i == 0 ? RHS : LHS).allFloat(T, dl)))
            continue;
          // If & against 0b10000000000, the result is a float
          bool validXor = false;
          if (auto CIT = dyn_cast_or_null<ConstantInt>(Args[i])) {
            if (dl.getTypeSizeInBits(FT) !=
                dl.getTypeSizeInBits(CIT->getType()))
              continue;
            auto CI = CIT->getValue();
#if LLVM_VERSION_MAJOR > 16
            if (CI.isZero())
#else
            if (CI.isNullValue())
#endif
            {
              validXor = true;
            } else if (
                !CI.isNegative() &&
                ((FT->isFloatTy()
#if LLVM_VERSION_MAJOR > 16
                  && (CI & ~0b01111111100000000000000000000000ULL).isZero()
#else
                  && (CI & ~0b01111111100000000000000000000000ULL).isNullValue()
#endif
                      ) ||
                 (FT->isDoubleTy()
#if LLVM_VERSION_MAJOR > 16
                  &&
                  (CI &
                   ~0b0111111111110000000000000000000000000000000000000000000000000000ULL)
                      .isZero()
#else
                  &&
                  (CI &
                   ~0b0111111111110000000000000000000000000000000000000000000000000000ULL)
                      .isNullValue()
#endif
                      ))) {
              validXor = true;
            }
          } else if (auto CV = dyn_cast_or_null<ConstantVector>(Args[i])) {
            validXor = true;
            if (dl.getTypeSizeInBits(FT) !=
                dl.getTypeSizeInBits(CV->getType()->getElementType()))
              continue;
            for (size_t laneIndex = 0, end = CV->getNumOperands();
                 laneIndex < end; ++laneIndex) {
              auto *laneConstant =
                  dyn_cast<ConstantInt>(CV->getOperand(laneIndex));
              if (!laneConstant) {
                validXor = false;
                break;
              }
              auto CI = laneConstant->getValue();
#if LLVM_VERSION_MAJOR > 16
              if (CI.isZero())
#else
              if (CI.isNullValue())
#endif
              {
              } else if (
                  !CI.isNegative() &&
                  ((FT->isFloatTy()
#if LLVM_VERSION_MAJOR > 16
                    && (CI & ~0b01111111100000000000000000000000ULL).isZero()
#else
                    &&
                    (CI & ~0b01111111100000000000000000000000ULL).isNullValue()
#endif
                        ) ||
                   (FT->isDoubleTy()
#if LLVM_VERSION_MAJOR > 16
                    &&
                    (CI &
                     ~0b0111111111110000000000000000000000000000000000000000000000000000ULL)
                        .isZero()
#else
                    &&
                    (CI &
                     ~0b0111111111110000000000000000000000000000000000000000000000000000ULL)
                        .isNullValue()
#endif
                        ))) {
              } else
                validXor = false;
            }
          } else if (auto CV = dyn_cast_or_null<ConstantDataVector>(Args[i])) {
            validXor = true;
            if (dl.getTypeSizeInBits(FT) !=
                dl.getTypeSizeInBits(CV->getElementType()))
              continue;
            for (size_t i = 0, end = CV->getNumElements(); i < end; ++i) {
              auto CI = CV->getElementAsAPInt(i);
#if LLVM_VERSION_MAJOR > 16
              if (CI.isZero())
#else
              if (CI.isNullValue())
#endif
              {
              } else if (
                  !CI.isNegative() &&
                  ((FT->isFloatTy()
#if LLVM_VERSION_MAJOR > 16
                    && (CI & ~0b01111111100000000000000000000000ULL).isZero()
#else
                    &&
                    (CI & ~0b01111111100000000000000000000000ULL).isNullValue()
#endif
                        ) ||
                   (FT->isDoubleTy()
#if LLVM_VERSION_MAJOR > 16
                    &&
                    (CI &
                     ~0b0111111111110000000000000000000000000000000000000000000000000000ULL)
                        .isZero()
#else
                    &&
                    (CI &
                     ~0b0111111111110000000000000000000000000000000000000000000000000000ULL)
                        .isNullValue()
#endif
                        ))) {
              } else
                validXor = false;
            }
          }
          if (validXor) {
            Result = ConcreteType(FT);
          }
        }
      }

      // binopIn would take `dst + (offset - src)` for a pointer, as dst is.
      if (reversedAddress || addresses < 0)
        Result = addresses == 0 && mustRemainInteger(origin)
                     ? TypeTree(BaseType::Integer)
                     : TypeTree();

      Ret = Result.Only(-1, nullptr);
    }
  }
}
void TypeAnalyzer::visitBinaryOperator(BinaryOperator &I) {
  Value *Args[2] = {I.getOperand(0), I.getOperand(1)};
  TypeTree Ret = getAnalysis(&I);
  TypeTree LHS = getAnalysis(I.getOperand(0));
  TypeTree RHS = getAnalysis(I.getOperand(1));
  auto &DL = I.getParent()->getParent()->getParent()->getDataLayout();
  bool smallInt = false;
  if ((direction & DOWN) && I.getType()->isIntegerTy()) {
    auto cur = Ret[{-1}];
    if ((cur == BaseType::Unknown || cur == BaseType::Anything) &&
        hasSmallIntegerRange(&I, SE)) {
      smallInt = true;
      Ret = TypeTree(BaseType::Integer).Only(-1, &I);
    }
  }
  visitBinaryOperation(DL, I.getType(), I.getOpcode(), Args, Ret, LHS, RHS, &I);

  if (direction & UP) {
    updateAnalysis(I.getOperand(0), LHS, &I);
    updateAnalysis(I.getOperand(1), RHS, &I);
  }

  if (direction & DOWN) {
    if (I.getType()->isIntOrIntVectorTy()) {
      auto cur = Ret[{-1}];
      if ((cur == BaseType::Unknown || cur == BaseType::Anything) &&
          (smallInt || hasSmallIntegerRange(&I, SE))) {
        Ret = TypeTree(BaseType::Integer).Only(-1, &I);
      } else if (cur == BaseType::Anything && mustRemainInteger(&I)) {
        Ret = TypeTree(BaseType::Integer).Only(-1, &I);
      }
    }
    updateAnalysis(&I, Ret, &I);
  }
}

void TypeAnalyzer::visitMemTransferInst(llvm::MemTransferInst &MTI) {
  visitMemTransferCommon(MTI);
}

void TypeAnalyzer::visitMemTransferCommon(llvm::CallBase &MTI) {
  if (MTI.getType()->isIntegerTy()) {
    updateAnalysis(&MTI, TypeTree(BaseType::Integer).Only(-1, &MTI), &MTI);
  }

  if (!checkHypothesisPointerOperand(MTI.getArgOperand(0), &MTI) ||
      !checkHypothesisPointerOperand(MTI.getArgOperand(1), &MTI))
    return;

  if (!(direction & UP))
    return;

  // If memcpy / memmove of pointer, we can propagate type information from src
  // to dst up to the length and vice versa
  size_t sz = 1;
  for (auto val :
       fntypeinfo.knownIntegralValues(MTI.getArgOperand(2), DT, intseen, SE)) {
    if (val >= 0) {
      sz = max(sz, (size_t)val);
    }
  }

  auto &dl = MTI.getParent()->getParent()->getParent()->getDataLayout();
  TypeTree res = getAnalysis(MTI.getArgOperand(0))
                     .PurgeAnything()
                     .Data0()
                     .ShiftIndices(dl, 0, sz, 0);
  TypeTree res2 = getAnalysis(MTI.getArgOperand(1))
                      .PurgeAnything()
                      .Data0()
                      .ShiftIndices(dl, 0, sz, 0);

  bool Legal = true;
  res.checkedOrIn(res2, /*PointerIntSame*/ false, Legal);
  if (!Legal) {
    if (deferConflict())
      return;
    std::string str;
    raw_string_ostream ss(str);
    if (!CustomErrorHandler) {
      llvm::errs() << *fntypeinfo.Function->getParent() << "\n";
      llvm::errs() << *fntypeinfo.Function << "\n";
      dump(ss);
    }
    ss << "Illegal updateMemTransfer Analysis " << MTI << "\n";
    ss << "Illegal orIn: " << res.str() << " right: " << res2.str() << "\n";
    ss << *MTI.getArgOperand(0) << " "
       << getAnalysis(MTI.getArgOperand(0)).str() << "\n";
    ss << *MTI.getArgOperand(1) << " "
       << getAnalysis(MTI.getArgOperand(1)).str() << "\n";

    if (CustomErrorHandler) {
      CustomErrorHandler(str.c_str(), wrap(&MTI),
                         ErrorType::IllegalTypeAnalysis, (void *)this,
                         wrap(&MTI), nullptr);
    }
    EmitFailure("IllegalUpdateAnalysis", MTI.getDebugLoc(), &MTI, ss.str());
    report_fatal_error("Performed illegal updateAnalysis");
  }
  res.insert({}, BaseType::Pointer);
  res = res.Only(-1, &MTI);
  updateAnalysis(MTI.getArgOperand(0), res, &MTI);
  updateAnalysis(MTI.getArgOperand(1), res, &MTI);
#if LLVM_VERSION_MAJOR >= 14
  for (unsigned i = 2; i < MTI.arg_size(); ++i)
#else
  for (unsigned i = 2; i < MTI.getNumArgOperands(); ++i)
#endif
  {
    updateAnalysis(MTI.getArgOperand(i),
                   TypeTree(BaseType::Integer).Only(-1, &MTI), &MTI);
  }
}

void TypeAnalyzer::visitIntrinsicInst(llvm::IntrinsicInst &I) {
  switch (I.getIntrinsicID()) {
#if LLVM_VERSION_MAJOR >= 16
  // The address of a thread-local global points at the same object as the
  // global itself.
  case Intrinsic::threadlocal_address:
    if (direction & UP)
      updateAnalysis(I.getOperand(0), getAnalysis(&I), &I);
    if (direction & DOWN)
      updateAnalysis(&I, getAnalysis(I.getOperand(0)), &I);
    return;
#endif
  case Intrinsic::ctpop:
  case Intrinsic::ctlz:
  case Intrinsic::cttz:
  case Intrinsic::nvvm_read_ptx_sreg_tid_x:
  case Intrinsic::nvvm_read_ptx_sreg_tid_y:
  case Intrinsic::nvvm_read_ptx_sreg_tid_z:
  case Intrinsic::nvvm_read_ptx_sreg_ntid_x:
  case Intrinsic::nvvm_read_ptx_sreg_ntid_y:
  case Intrinsic::nvvm_read_ptx_sreg_ntid_z:
  case Intrinsic::nvvm_read_ptx_sreg_ctaid_x:
  case Intrinsic::nvvm_read_ptx_sreg_ctaid_y:
  case Intrinsic::nvvm_read_ptx_sreg_ctaid_z:
  case Intrinsic::nvvm_read_ptx_sreg_nctaid_x:
  case Intrinsic::nvvm_read_ptx_sreg_nctaid_y:
  case Intrinsic::nvvm_read_ptx_sreg_nctaid_z:
  case Intrinsic::nvvm_read_ptx_sreg_warpsize:
  case Intrinsic::amdgcn_workitem_id_x:
  case Intrinsic::amdgcn_workitem_id_y:
  case Intrinsic::amdgcn_workitem_id_z:
    // No direction check as always valid
    updateAnalysis(&I, TypeTree(BaseType::Integer).Only(-1, &I), &I);
    return;

#if LLVM_VERSION_MAJOR < 22 || defined(ENZYME_LLVM22_PRERELEASE)
  case Intrinsic::nvvm_barrier0_popc:
  case Intrinsic::nvvm_barrier0_and:
  case Intrinsic::nvvm_barrier0_or:
#else
  case Intrinsic::nvvm_barrier_cta_red_and_aligned_all:
  case Intrinsic::nvvm_barrier_cta_red_and_aligned_count:
  case Intrinsic::nvvm_barrier_cta_red_or_aligned_all:
  case Intrinsic::nvvm_barrier_cta_red_or_aligned_count:
  case Intrinsic::nvvm_barrier_cta_red_popc_aligned_all:
  case Intrinsic::nvvm_barrier_cta_red_popc_aligned_count:
#endif
    // No direction check as always valid
    updateAnalysis(&I, TypeTree(BaseType::Integer).Only(-1, &I), &I);
    updateAnalysis(I.getOperand(0), TypeTree(BaseType::Integer).Only(-1, &I),
                   &I);
    return;

  case Intrinsic::nvvm_wmma_m16n16k16_store_d_f32_col:
  case Intrinsic::nvvm_wmma_m16n16k16_store_d_f32_col_stride:
  case Intrinsic::nvvm_wmma_m16n16k16_store_d_f32_row:
  case Intrinsic::nvvm_wmma_m16n16k16_store_d_f32_row_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_store_d_f32_col:
  case Intrinsic::nvvm_wmma_m32n8k16_store_d_f32_col_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_store_d_f32_row:
  case Intrinsic::nvvm_wmma_m32n8k16_store_d_f32_row_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_store_d_f32_col:
  case Intrinsic::nvvm_wmma_m8n32k16_store_d_f32_col_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_store_d_f32_row:
  case Intrinsic::nvvm_wmma_m8n32k16_store_d_f32_row_stride: {
    TypeTree TT;
    TT.insert({-1}, BaseType::Pointer);
    TT.insert({-1, 0}, Type::getFloatTy(I.getContext()));
    updateAnalysis(I.getOperand(0), TT, &I);
    for (int i = 1; i <= 9; i++)
      updateAnalysis(
          I.getOperand(i),
          TypeTree(ConcreteType(Type::getFloatTy(I.getContext()))).Only(-1, &I),
          &I);
    return;
  }

  case Intrinsic::nvvm_wmma_m16n16k16_store_d_f16_col:
  case Intrinsic::nvvm_wmma_m16n16k16_store_d_f16_col_stride:
  case Intrinsic::nvvm_wmma_m16n16k16_store_d_f16_row:
  case Intrinsic::nvvm_wmma_m16n16k16_store_d_f16_row_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_store_d_f16_col:
  case Intrinsic::nvvm_wmma_m32n8k16_store_d_f16_col_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_store_d_f16_row:
  case Intrinsic::nvvm_wmma_m32n8k16_store_d_f16_row_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_store_d_f16_col:
  case Intrinsic::nvvm_wmma_m8n32k16_store_d_f16_col_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_store_d_f16_row:
  case Intrinsic::nvvm_wmma_m8n32k16_store_d_f16_row_stride: {
    TypeTree TT;
    TT.insert({-1}, BaseType::Pointer);
    TT.insert({-1, 0}, Type::getHalfTy(I.getContext()));
    updateAnalysis(I.getOperand(0), TT, &I);
    for (int i = 1; i <= 9; i++)
      updateAnalysis(
          I.getOperand(i),
          TypeTree(ConcreteType(Type::getHalfTy(I.getContext()))).Only(-1, &I),
          &I);
    return;
  }

  case Intrinsic::nvvm_wmma_m16n16k16_load_c_f32_col:
  case Intrinsic::nvvm_wmma_m16n16k16_load_c_f32_col_stride:
  case Intrinsic::nvvm_wmma_m16n16k16_load_c_f32_row:
  case Intrinsic::nvvm_wmma_m16n16k16_load_c_f32_row_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_load_c_f32_col:
  case Intrinsic::nvvm_wmma_m32n8k16_load_c_f32_col_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_load_c_f32_row:
  case Intrinsic::nvvm_wmma_m32n8k16_load_c_f32_row_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_load_c_f32_col:
  case Intrinsic::nvvm_wmma_m8n32k16_load_c_f32_col_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_load_c_f32_row:
  case Intrinsic::nvvm_wmma_m8n32k16_load_c_f32_row_stride: {
    TypeTree TT;
    TT.insert({-1}, BaseType::Pointer);
    TT.insert({-1, 0}, Type::getFloatTy(I.getContext()));
    updateAnalysis(I.getOperand(0), TT, &I);
    updateAnalysis(
        &I,
        TypeTree(ConcreteType(Type::getFloatTy(I.getContext()))).Only(-1, &I),
        &I);
    return;
  }

  case Intrinsic::nvvm_wmma_m16n16k16_load_a_f16_col:
  case Intrinsic::nvvm_wmma_m16n16k16_load_a_f16_col_stride:
  case Intrinsic::nvvm_wmma_m16n16k16_load_a_f16_row:
  case Intrinsic::nvvm_wmma_m16n16k16_load_a_f16_row_stride:
  case Intrinsic::nvvm_wmma_m16n16k16_load_b_f16_col:
  case Intrinsic::nvvm_wmma_m16n16k16_load_b_f16_col_stride:
  case Intrinsic::nvvm_wmma_m16n16k16_load_b_f16_row:
  case Intrinsic::nvvm_wmma_m16n16k16_load_b_f16_row_stride:
  case Intrinsic::nvvm_wmma_m16n16k16_load_c_f16_col:
  case Intrinsic::nvvm_wmma_m16n16k16_load_c_f16_col_stride:
  case Intrinsic::nvvm_wmma_m16n16k16_load_c_f16_row:
  case Intrinsic::nvvm_wmma_m16n16k16_load_c_f16_row_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_load_a_f16_col:
  case Intrinsic::nvvm_wmma_m32n8k16_load_a_f16_col_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_load_a_f16_row:
  case Intrinsic::nvvm_wmma_m32n8k16_load_a_f16_row_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_load_b_f16_col:
  case Intrinsic::nvvm_wmma_m32n8k16_load_b_f16_col_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_load_b_f16_row:
  case Intrinsic::nvvm_wmma_m32n8k16_load_b_f16_row_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_load_c_f16_col:
  case Intrinsic::nvvm_wmma_m32n8k16_load_c_f16_col_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_load_c_f16_row:
  case Intrinsic::nvvm_wmma_m32n8k16_load_c_f16_row_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_load_a_f16_col:
  case Intrinsic::nvvm_wmma_m8n32k16_load_a_f16_col_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_load_a_f16_row:
  case Intrinsic::nvvm_wmma_m8n32k16_load_a_f16_row_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_load_b_f16_col:
  case Intrinsic::nvvm_wmma_m8n32k16_load_b_f16_col_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_load_b_f16_row:
  case Intrinsic::nvvm_wmma_m8n32k16_load_b_f16_row_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_load_c_f16_col:
  case Intrinsic::nvvm_wmma_m8n32k16_load_c_f16_col_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_load_c_f16_row:
  case Intrinsic::nvvm_wmma_m8n32k16_load_c_f16_row_stride: {
    TypeTree TT;
    TT.insert({-1}, BaseType::Pointer);
    TT.insert({-1, 0}, Type::getHalfTy(I.getContext()));
    updateAnalysis(I.getOperand(0), TT, &I);
    updateAnalysis(
        &I,
        TypeTree(ConcreteType(Type::getHalfTy(I.getContext()))).Only(-1, &I),
        &I);
    return;
  }

  case Intrinsic::nvvm_wmma_m16n16k16_load_c_s32_col:
  case Intrinsic::nvvm_wmma_m16n16k16_load_c_s32_col_stride:
  case Intrinsic::nvvm_wmma_m16n16k16_load_a_s8_col:
  case Intrinsic::nvvm_wmma_m16n16k16_load_a_s8_col_stride:
  case Intrinsic::nvvm_wmma_m16n16k16_load_a_u8_col_stride:
  case Intrinsic::nvvm_wmma_m16n16k16_load_a_u8_col:
  case Intrinsic::nvvm_wmma_m16n16k16_load_a_s8_row:
  case Intrinsic::nvvm_wmma_m16n16k16_load_a_s8_row_stride:
  case Intrinsic::nvvm_wmma_m16n16k16_load_a_u8_row_stride:
  case Intrinsic::nvvm_wmma_m16n16k16_load_a_u8_row:
  case Intrinsic::nvvm_wmma_m16n16k16_load_b_s8_col:
  case Intrinsic::nvvm_wmma_m16n16k16_load_b_s8_col_stride:
  case Intrinsic::nvvm_wmma_m16n16k16_load_b_u8_col_stride:
  case Intrinsic::nvvm_wmma_m16n16k16_load_b_u8_col:
  case Intrinsic::nvvm_wmma_m16n16k16_load_b_s8_row:
  case Intrinsic::nvvm_wmma_m16n16k16_load_b_s8_row_stride:
  case Intrinsic::nvvm_wmma_m16n16k16_load_b_u8_row_stride:
  case Intrinsic::nvvm_wmma_m16n16k16_load_b_u8_row:
  case Intrinsic::nvvm_wmma_m16n16k16_load_c_s32_row:
  case Intrinsic::nvvm_wmma_m16n16k16_load_c_s32_row_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_load_a_s8_col:
  case Intrinsic::nvvm_wmma_m32n8k16_load_a_s8_col_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_load_a_u8_col_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_load_a_u8_col:
  case Intrinsic::nvvm_wmma_m32n8k16_load_a_s8_row:
  case Intrinsic::nvvm_wmma_m32n8k16_load_a_s8_row_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_load_a_u8_row_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_load_a_u8_row:
  case Intrinsic::nvvm_wmma_m32n8k16_load_b_s8_col:
  case Intrinsic::nvvm_wmma_m32n8k16_load_b_s8_col_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_load_b_u8_col_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_load_b_u8_col:
  case Intrinsic::nvvm_wmma_m32n8k16_load_b_s8_row:
  case Intrinsic::nvvm_wmma_m32n8k16_load_b_s8_row_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_load_b_u8_row_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_load_b_u8_row:
  case Intrinsic::nvvm_wmma_m32n8k16_load_c_s32_col:
  case Intrinsic::nvvm_wmma_m32n8k16_load_c_s32_col_stride:
  case Intrinsic::nvvm_wmma_m32n8k16_load_c_s32_row:
  case Intrinsic::nvvm_wmma_m32n8k16_load_c_s32_row_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_load_a_s8_col:
  case Intrinsic::nvvm_wmma_m8n32k16_load_a_s8_col_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_load_a_u8_col_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_load_a_u8_col:
  case Intrinsic::nvvm_wmma_m8n32k16_load_a_s8_row:
  case Intrinsic::nvvm_wmma_m8n32k16_load_a_s8_row_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_load_a_u8_row_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_load_a_u8_row:
  case Intrinsic::nvvm_wmma_m8n32k16_load_b_s8_col:
  case Intrinsic::nvvm_wmma_m8n32k16_load_b_s8_col_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_load_b_u8_col_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_load_b_u8_col:
  case Intrinsic::nvvm_wmma_m8n32k16_load_b_s8_row:
  case Intrinsic::nvvm_wmma_m8n32k16_load_b_s8_row_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_load_b_u8_row_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_load_b_u8_row:
  case Intrinsic::nvvm_wmma_m8n32k16_load_c_s32_col:
  case Intrinsic::nvvm_wmma_m8n32k16_load_c_s32_col_stride:
  case Intrinsic::nvvm_wmma_m8n32k16_load_c_s32_row:
  case Intrinsic::nvvm_wmma_m8n32k16_load_c_s32_row_stride:
  case Intrinsic::nvvm_wmma_m8n8k128_load_a_b1_row:
  case Intrinsic::nvvm_wmma_m8n8k128_load_a_b1_row_stride:
  case Intrinsic::nvvm_wmma_m8n8k128_load_b_b1_col:
  case Intrinsic::nvvm_wmma_m8n8k128_load_b_b1_col_stride:
  case Intrinsic::nvvm_wmma_m8n8k128_load_c_s32_col:
  case Intrinsic::nvvm_wmma_m8n8k128_load_c_s32_col_stride:
  case Intrinsic::nvvm_wmma_m8n8k128_load_c_s32_row:
  case Intrinsic::nvvm_wmma_m8n8k128_load_c_s32_row_stride:
  case Intrinsic::nvvm_wmma_m8n8k32_load_a_s4_row:
  case Intrinsic::nvvm_wmma_m8n8k32_load_a_s4_row_stride:
  case Intrinsic::nvvm_wmma_m8n8k32_load_a_u4_row_stride:
  case Intrinsic::nvvm_wmma_m8n8k32_load_a_u4_row:
  case Intrinsic::nvvm_wmma_m8n8k32_load_b_s4_col:
  case Intrinsic::nvvm_wmma_m8n8k32_load_b_s4_col_stride:
  case Intrinsic::nvvm_wmma_m8n8k32_load_b_u4_col_stride:
  case Intrinsic::nvvm_wmma_m8n8k32_load_b_u4_col:
  case Intrinsic::nvvm_wmma_m8n8k32_load_c_s32_col:
  case Intrinsic::nvvm_wmma_m8n8k32_load_c_s32_col_stride:
  case Intrinsic::nvvm_wmma_m8n8k32_load_c_s32_row:
  case Intrinsic::nvvm_wmma_m8n8k32_load_c_s32_row_stride: {
    // TODO
    return;
  }

  case Intrinsic::nvvm_wmma_m16n16k16_mma_col_col_f16_f16:
  case Intrinsic::nvvm_wmma_m16n16k16_mma_col_row_f16_f16:
  case Intrinsic::nvvm_wmma_m16n16k16_mma_row_col_f16_f16:
  case Intrinsic::nvvm_wmma_m16n16k16_mma_row_row_f16_f16:
  case Intrinsic::nvvm_wmma_m32n8k16_mma_col_col_f16_f16:
  case Intrinsic::nvvm_wmma_m32n8k16_mma_col_row_f16_f16:
  case Intrinsic::nvvm_wmma_m32n8k16_mma_row_col_f16_f16:
  case Intrinsic::nvvm_wmma_m32n8k16_mma_row_row_f16_f16:
  case Intrinsic::nvvm_wmma_m8n32k16_mma_col_col_f16_f16:
  case Intrinsic::nvvm_wmma_m8n32k16_mma_col_row_f16_f16:
  case Intrinsic::nvvm_wmma_m8n32k16_mma_row_col_f16_f16:
  case Intrinsic::nvvm_wmma_m8n32k16_mma_row_row_f16_f16: {
    for (int i = 0; i < 16; i++)
      updateAnalysis(
          I.getOperand(i),
          TypeTree(ConcreteType(Type::getHalfTy(I.getContext()))).Only(-1, &I),
          &I);
    for (int i = 16; i < 16 + 8; i++)
      updateAnalysis(
          I.getOperand(i),
          TypeTree(ConcreteType(Type::getHalfTy(I.getContext()))).Only(-1, &I),
          &I);
    updateAnalysis(
        &I,
        TypeTree(ConcreteType(Type::getHalfTy(I.getContext()))).Only(-1, &I),
        &I);
    return;
  }

  case Intrinsic::nvvm_wmma_m16n16k16_mma_col_col_f16_f32:
  case Intrinsic::nvvm_wmma_m16n16k16_mma_col_row_f16_f32:
  case Intrinsic::nvvm_wmma_m16n16k16_mma_row_col_f16_f32:
  case Intrinsic::nvvm_wmma_m16n16k16_mma_row_row_f16_f32:
  case Intrinsic::nvvm_wmma_m32n8k16_mma_col_col_f16_f32:
  case Intrinsic::nvvm_wmma_m32n8k16_mma_col_row_f16_f32:
  case Intrinsic::nvvm_wmma_m32n8k16_mma_row_col_f16_f32:
  case Intrinsic::nvvm_wmma_m32n8k16_mma_row_row_f16_f32:
  case Intrinsic::nvvm_wmma_m8n32k16_mma_col_col_f16_f32:
  case Intrinsic::nvvm_wmma_m8n32k16_mma_col_row_f16_f32:
  case Intrinsic::nvvm_wmma_m8n32k16_mma_row_col_f16_f32:
  case Intrinsic::nvvm_wmma_m8n32k16_mma_row_row_f16_f32: {
    for (int i = 0; i < 16; i++)
      updateAnalysis(
          I.getOperand(i),
          TypeTree(ConcreteType(Type::getHalfTy(I.getContext()))).Only(-1, &I),
          &I);
    for (int i = 16; i < 16 + 8; i++)
      updateAnalysis(
          I.getOperand(i),
          TypeTree(ConcreteType(Type::getFloatTy(I.getContext()))).Only(-1, &I),
          &I);
    updateAnalysis(
        &I,
        TypeTree(ConcreteType(Type::getHalfTy(I.getContext()))).Only(-1, &I),
        &I);
    return;
  }

  case Intrinsic::nvvm_wmma_m16n16k16_mma_col_col_f32_f16:
  case Intrinsic::nvvm_wmma_m16n16k16_mma_col_row_f32_f16:
  case Intrinsic::nvvm_wmma_m16n16k16_mma_row_col_f32_f16:
  case Intrinsic::nvvm_wmma_m16n16k16_mma_row_row_f32_f16:
  case Intrinsic::nvvm_wmma_m32n8k16_mma_col_col_f32_f16:
  case Intrinsic::nvvm_wmma_m32n8k16_mma_col_row_f32_f16:
  case Intrinsic::nvvm_wmma_m32n8k16_mma_row_col_f32_f16:
  case Intrinsic::nvvm_wmma_m32n8k16_mma_row_row_f32_f16:
  case Intrinsic::nvvm_wmma_m8n32k16_mma_col_col_f32_f16:
  case Intrinsic::nvvm_wmma_m8n32k16_mma_col_row_f32_f16:
  case Intrinsic::nvvm_wmma_m8n32k16_mma_row_col_f32_f16:
  case Intrinsic::nvvm_wmma_m8n32k16_mma_row_row_f32_f16: {
    for (int i = 0; i < 16; i++)
      updateAnalysis(
          I.getOperand(i),
          TypeTree(ConcreteType(Type::getHalfTy(I.getContext()))).Only(-1, &I),
          &I);
    for (int i = 16; i < 16 + 8; i++)
      updateAnalysis(
          I.getOperand(i),
          TypeTree(ConcreteType(Type::getHalfTy(I.getContext()))).Only(-1, &I),
          &I);
    updateAnalysis(
        &I,
        TypeTree(ConcreteType(Type::getFloatTy(I.getContext()))).Only(-1, &I),
        &I);
    return;
  }

  case Intrinsic::nvvm_wmma_m16n16k16_mma_col_col_f32_f32:
  case Intrinsic::nvvm_wmma_m16n16k16_mma_col_row_f32_f32:
  case Intrinsic::nvvm_wmma_m16n16k16_mma_row_col_f32_f32:
  case Intrinsic::nvvm_wmma_m16n16k16_mma_row_row_f32_f32:
  case Intrinsic::nvvm_wmma_m32n8k16_mma_col_col_f32_f32:
  case Intrinsic::nvvm_wmma_m32n8k16_mma_col_row_f32_f32:
  case Intrinsic::nvvm_wmma_m32n8k16_mma_row_col_f32_f32:
  case Intrinsic::nvvm_wmma_m32n8k16_mma_row_row_f32_f32:
  case Intrinsic::nvvm_wmma_m8n32k16_mma_col_col_f32_f32:
  case Intrinsic::nvvm_wmma_m8n32k16_mma_col_row_f32_f32:
  case Intrinsic::nvvm_wmma_m8n32k16_mma_row_col_f32_f32:
  case Intrinsic::nvvm_wmma_m8n32k16_mma_row_row_f32_f32: {
    for (int i = 0; i < 16; i++)
      updateAnalysis(
          I.getOperand(i),
          TypeTree(ConcreteType(Type::getHalfTy(I.getContext()))).Only(-1, &I),
          &I);
    for (int i = 16; i < 16 + 8; i++)
      updateAnalysis(
          I.getOperand(i),
          TypeTree(ConcreteType(Type::getFloatTy(I.getContext()))).Only(-1, &I),
          &I);
    updateAnalysis(
        &I,
        TypeTree(ConcreteType(Type::getFloatTy(I.getContext()))).Only(-1, &I),
        &I);
    return;
  }

#if LLVM_VERSION_MAJOR < 20
  case Intrinsic::nvvm_ldg_global_i:
  case Intrinsic::nvvm_ldg_global_p:
  case Intrinsic::nvvm_ldg_global_f:
#endif
  case Intrinsic::nvvm_ldu_global_i:
  case Intrinsic::nvvm_ldu_global_p:
  case Intrinsic::nvvm_ldu_global_f: {
    auto &DL = I.getParent()->getParent()->getParent()->getDataLayout();
    auto LoadSize = (DL.getTypeSizeInBits(I.getType()) + 7) / 8;

    if (direction & UP) {
      TypeTree ptr(BaseType::Pointer);
      ptr |= getAnalysis(&I).PurgeAnything().ShiftIndices(
          DL, /*start*/ 0, LoadSize, /*addOffset*/ 0);
      updateAnalysis(I.getOperand(0), ptr.Only(-1, &I), &I);
    }
    // The query under way starts again at a later step (deferConflict), and
    // the address may not be a pointer: see visitLoadInst
    if (interprocedural.retryPending)
      return;
    if (direction & DOWN)
      updateAnalysis(&I, getAnalysis(I.getOperand(0)).Lookup(LoadSize, DL), &I);
    return;
  }

  case Intrinsic::log:
  case Intrinsic::log2:
  case Intrinsic::log10:
  case Intrinsic::exp:
  case Intrinsic::exp2:
  case Intrinsic::sin:
  case Intrinsic::cos:
#if LLVM_VERSION_MAJOR >= 18
  case Intrinsic::exp10:
#endif
#if LLVM_VERSION_MAJOR >= 19
  case Intrinsic::sinh:
  case Intrinsic::cosh:
  case Intrinsic::tanh:
  case Intrinsic::tan:
  case Intrinsic::asin:
  case Intrinsic::acos:
  case Intrinsic::atan:
#endif
  case Intrinsic::floor:
  case Intrinsic::ceil:
  case Intrinsic::trunc:
  case Intrinsic::rint:
  case Intrinsic::nearbyint:
  case Intrinsic::round:
  case Intrinsic::sqrt:
  case Intrinsic::nvvm_rsqrt_approx_f:
  case Intrinsic::nvvm_rsqrt_approx_d:
  case Intrinsic::nvvm_rsqrt_approx_ftz_f:
#if LLVM_VERSION_MAJOR >= 19
  case Intrinsic::nvvm_rsqrt_approx_ftz_d:
#endif
#if LLVM_VERSION_MAJOR >= 21
  case Intrinsic::nvvm_fabs:
  case Intrinsic::nvvm_fabs_ftz:
#else
  case Intrinsic::nvvm_fabs_f:
  case Intrinsic::nvvm_fabs_d:
  case Intrinsic::nvvm_fabs_ftz_f:
#endif
  case Intrinsic::fabs:
    // No direction check as always valid
    updateAnalysis(
        &I, TypeTree(ConcreteType(I.getType()->getScalarType())).Only(-1, &I),
        &I);
    // No direction check as always valid
    updateAnalysis(
        I.getOperand(0),
        TypeTree(ConcreteType(I.getOperand(0)->getType()->getScalarType()))
            .Only(-1, &I),
        &I);
    return;

#if LLVM_VERSION_MAJOR >= 20
  case Intrinsic::sincos: {
    // {sin(x), cos(x)}: two values of the type of x.
    // No direction check as always valid
    Type *T = I.getOperand(0)->getType()->getScalarType();
    updateAnalysis(I.getOperand(0), TypeTree(ConcreteType(T)).Only(-1, &I), &I);
    if (!I.getOperand(0)->getType()->isVectorTy()) {
      auto &DL = I.getParent()->getParent()->getParent()->getDataLayout();
      auto *ST = cast<StructType>(I.getType());
      auto *SL = DL.getStructLayout(ST);
      TypeTree res;
      for (unsigned i = 0; i < 2; i++)
        res |= TypeTree(ConcreteType(T))
                   .Only((int)(size_t)SL->getElementOffset(i), &I);
      updateAnalysis(&I, res, &I);
    }
    return;
  }
#endif

  case Intrinsic::lround:
  case Intrinsic::llround:
  case Intrinsic::lrint:
  case Intrinsic::llrint:
#if LLVM_VERSION_MAJOR >= 12
  case Intrinsic::fptosi_sat:
  case Intrinsic::fptoui_sat:
#endif
    // A floating point value converted to an integer, as with fptosi.
    // No direction check as always valid
    updateAnalysis(&I, TypeTree(BaseType::Integer).Only(-1, &I), &I);
    // No direction check as always valid
    updateAnalysis(
        I.getOperand(0),
        TypeTree(ConcreteType(I.getOperand(0)->getType()->getScalarType()))
            .Only(-1, &I),
        &I);
    return;

  case Intrinsic::fmuladd:
  case Intrinsic::fma:
    // No direction check as always valid
    updateAnalysis(
        &I, TypeTree(ConcreteType(I.getType()->getScalarType())).Only(-1, &I),
        &I);
    // No direction check as always valid
    updateAnalysis(
        I.getOperand(0),
        TypeTree(ConcreteType(I.getOperand(0)->getType()->getScalarType()))
            .Only(-1, &I),
        &I);
    // No direction check as always valid
    updateAnalysis(
        I.getOperand(1),
        TypeTree(ConcreteType(I.getOperand(1)->getType()->getScalarType()))
            .Only(-1, &I),
        &I);
    // No direction check as always valid
    updateAnalysis(
        I.getOperand(2),
        TypeTree(ConcreteType(I.getOperand(2)->getType()->getScalarType()))
            .Only(-1, &I),
        &I);
    return;

  case Intrinsic::powi:
    // No direction check as always valid
    updateAnalysis(
        &I, TypeTree(ConcreteType(I.getType()->getScalarType())).Only(-1, &I),
        &I);
    // No direction check as always valid
    updateAnalysis(
        I.getOperand(0),
        TypeTree(ConcreteType(I.getOperand(0)->getType()->getScalarType()))
            .Only(-1, &I),
        &I);
    // No direction check as always valid
    updateAnalysis(I.getOperand(1), TypeTree(BaseType::Integer).Only(-1, &I),
                   &I);
    return;

#if LLVM_VERSION_MAJOR >= 12
  case Intrinsic::vector_reduce_fadd:
  case Intrinsic::vector_reduce_fmul:
#else
  case Intrinsic::experimental_vector_reduce_v2_fadd:
  case Intrinsic::experimental_vector_reduce_v2_fmul:
#endif
  case Intrinsic::copysign:
  case Intrinsic::maxnum:
  case Intrinsic::minnum:
#if LLVM_VERSION_MAJOR >= 15
  case Intrinsic::maximum:
  case Intrinsic::minimum:
#endif
#if LLVM_VERSION_MAJOR >= 20
  case Intrinsic::maximumnum:
  case Intrinsic::minimumnum:
#endif
  case Intrinsic::nvvm_fmax_f:
  case Intrinsic::nvvm_fmax_d:
  case Intrinsic::nvvm_fmax_ftz_f:
  case Intrinsic::nvvm_fmin_f:
  case Intrinsic::nvvm_fmin_d:
  case Intrinsic::nvvm_fmin_ftz_f:
  case Intrinsic::pow:
#if LLVM_VERSION_MAJOR >= 20
  case Intrinsic::atan2:
#endif
    // No direction check as always valid
    updateAnalysis(
        &I, TypeTree(ConcreteType(I.getType()->getScalarType())).Only(-1, &I),
        &I);
    // No direction check as always valid
    updateAnalysis(
        I.getOperand(0),
        TypeTree(ConcreteType(I.getOperand(0)->getType()->getScalarType()))
            .Only(-1, &I),
        &I);
    // No direction check as always valid
    updateAnalysis(
        I.getOperand(1),
        TypeTree(ConcreteType(I.getOperand(1)->getType()->getScalarType()))
            .Only(-1, &I),
        &I);
    return;
#if LLVM_VERSION_MAJOR >= 12
  case Intrinsic::smax:
  case Intrinsic::smin:
  case Intrinsic::umax:
  case Intrinsic::umin:
    if (direction & UP) {
      auto returnType = getAnalysis(&I)[{-1}];
      if (returnType == BaseType::Integer || returnType == BaseType::Pointer) {
        updateAnalysis(I.getOperand(0), TypeTree(returnType).Only(-1, &I), &I);
        updateAnalysis(I.getOperand(1), TypeTree(returnType).Only(-1, &I), &I);
      }
    }
    if (direction & DOWN) {
      auto opType0 = getAnalysis(I.getOperand(0))[{-1}];
      auto opType1 = getAnalysis(I.getOperand(1))[{-1}];
      if (opType0 == opType1 &&
          (opType0 == BaseType::Integer || opType0 == BaseType::Pointer)) {
        updateAnalysis(&I, TypeTree(opType0).Only(-1, &I), &I);
      } else if (opType0 == BaseType::Integer &&
                 opType1 == BaseType::Anything) {
        updateAnalysis(&I, TypeTree(BaseType::Integer).Only(-1, &I), &I);
      } else if (opType1 == BaseType::Integer &&
                 opType0 == BaseType::Anything) {
        updateAnalysis(&I, TypeTree(BaseType::Integer).Only(-1, &I), &I);
      }
    }
    return;
#endif
  case Intrinsic::umul_with_overflow:
  case Intrinsic::smul_with_overflow:
  case Intrinsic::ssub_with_overflow:
  case Intrinsic::usub_with_overflow:
  case Intrinsic::sadd_with_overflow:
  case Intrinsic::uadd_with_overflow: {
    // val, bool
    auto analysis = getAnalysis(&I).Data0();

    BinaryOperator::BinaryOps opcode;
    // TODO update to use better rules in regular binop
    switch (I.getIntrinsicID()) {
    case Intrinsic::ssub_with_overflow:
    case Intrinsic::usub_with_overflow: {
      // TODO propagate this info
      // ptr - ptr => int and int - int => int; thus int = a - b says only that
      // these are equal ptr - int => ptr and int - ptr => ptr; thus
      analysis = ConcreteType(BaseType::Unknown);
      opcode = BinaryOperator::Sub;
      break;
    }

    case Intrinsic::smul_with_overflow:
    case Intrinsic::umul_with_overflow: {
      opcode = BinaryOperator::Mul;
      // Integer overflow multiplication only operates on integers
      analysis = TypeTree(BaseType::Integer);
      break;
    }
    case Intrinsic::sadd_with_overflow:
    case Intrinsic::uadd_with_overflow: {
      opcode = BinaryOperator::Add;
      // if a + b or a * b == int, then a and b must be ints
      analysis = analysis.JustInt();
      break;
    }
    default:
      llvm_unreachable("unknown binary operator");
    }

    // TODO update with newer binop protocol (see binop)
    if (direction & UP)
      updateAnalysis(I.getOperand(0), analysis.Only(-1, &I), &I);
    if (direction & UP)
      updateAnalysis(I.getOperand(1), analysis.Only(-1, &I), &I);

    TypeTree vd = getAnalysis(I.getOperand(0)).Data0();
    bool Legal = true;
    vd.binopIn(Legal, getAnalysis(I.getOperand(1)).Data0(), opcode);
    if (!Legal) {
      if (deferConflict())
        return;
      std::string str;
      raw_string_ostream ss(str);
      if (!CustomErrorHandler) {
        llvm::errs() << *fntypeinfo.Function->getParent() << "\n";
        llvm::errs() << *fntypeinfo.Function << "\n";
        dump(ss);
      }
      ss << "Illegal updateBinopIntr Analysis " << I << "\n";
      ss << "Illegal binopIn(intr): " << I << " lhs: " << vd.str()
         << " rhs: " << getAnalysis(I.getOperand(1)).str() << "\n";
      if (CustomErrorHandler) {
        CustomErrorHandler(str.c_str(), wrap(&I),
                           ErrorType::IllegalTypeAnalysis, (void *)this,
                           wrap(&I), nullptr);
      }
      EmitFailure("IllegalUpdateAnalysis", I.getDebugLoc(), &I, ss.str());
      report_fatal_error("Performed illegal updateAnalysis");
    }
    auto &dl = I.getParent()->getParent()->getParent()->getDataLayout();
    int sz = (dl.getTypeSizeInBits(I.getOperand(0)->getType()) + 7) / 8;
    if (opcode == BinaryOperator::Mul && vd[{}] == BaseType::Unknown) {
      vd = TypeTree(BaseType::Integer);
    }
    TypeTree overall = vd.Only(-1, &I).ShiftIndices(dl, 0, sz, 0);

    int sz2 = (dl.getTypeSizeInBits(I.getType()) + 7) / 8;
    auto btree = TypeTree(BaseType::Integer)
                     .Only(-1, &I)
                     .ShiftIndices(dl, 0, sz2 - sz, sz);
    overall |= btree;

    if (direction & DOWN)
      updateAnalysis(&I, overall, &I);
    return;
  }
  case Intrinsic::memset:
    checkHypothesisPointerOperand(I.getOperand(0), &I);
    return;
  case Intrinsic::masked_load:
    checkHypothesisPointerOperand(I.getOperand(0), &I);
    return;
  case Intrinsic::masked_store:
    checkHypothesisPointerOperand(I.getOperand(1), &I);
    return;
  default:
    return;
  }
}

/// This template class is defined to take the templated type T
/// update the analysis of the first argument (val) to be type T
/// As such, below we have several template specializations
/// to convert various c/c++ to TypeAnalysis types
template <typename T> struct TypeHandler {};

template <> struct TypeHandler<double> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {
    TA.updateAnalysis(
        val,
        TypeTree(ConcreteType(Type::getDoubleTy(call.getContext())))
            .Only(-1, &call),
        &call);
  }
};

template <> struct TypeHandler<float> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {
    TA.updateAnalysis(
        val,
        TypeTree(ConcreteType(Type::getFloatTy(call.getContext())))
            .Only(-1, &call),
        &call);
  }
};

template <> struct TypeHandler<long double> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {
    TA.updateAnalysis(
        val,
        TypeTree(ConcreteType(Type::getX86_FP80Ty(call.getContext())))
            .Only(-1, &call),
        &call);
  }
};

#if defined(__FLOAT128__) || defined(__SIZEOF_FLOAT128__)
template <> struct TypeHandler<__float128> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {
    TA.updateAnalysis(
        val,
        TypeTree(ConcreteType(Type::getFP128Ty(call.getContext())))
            .Only(-1, &call),
        &call);
  }
};
#endif

template <> struct TypeHandler<double *> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {
    TypeTree vd = TypeTree(Type::getDoubleTy(call.getContext())).Only(0, &call);
    vd |= TypeTree(BaseType::Pointer);
    TA.updateAnalysis(val, vd.Only(-1, &call), &call);
  }
};

template <> struct TypeHandler<float *> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {
    TypeTree vd = TypeTree(Type::getFloatTy(call.getContext())).Only(0, &call);
    vd |= TypeTree(BaseType::Pointer);
    TA.updateAnalysis(val, vd.Only(-1, &call), &call);
  }
};

template <> struct TypeHandler<long double *> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {
    TypeTree vd =
        TypeTree(Type::getX86_FP80Ty(call.getContext())).Only(0, &call);
    vd |= TypeTree(BaseType::Pointer);
    TA.updateAnalysis(val, vd.Only(-1, &call), &call);
  }
};

#if defined(__FLOAT128__) || defined(__SIZEOF_FLOAT128__)
template <> struct TypeHandler<__float128 *> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {
    TypeTree vd = TypeTree(Type::getFP128Ty(call.getContext())).Only(0, &call);
    vd |= TypeTree(BaseType::Pointer);
    TA.updateAnalysis(val, vd.Only(-1, &call), &call);
  }
};
#endif

template <> struct TypeHandler<void> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {}
};

template <> struct TypeHandler<void *> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {
    TypeTree vd = TypeTree(BaseType::Pointer);
    TA.updateAnalysis(val, vd.Only(-1, &call), &call);
  }
};

template <> struct TypeHandler<int> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {
    TypeTree vd = TypeTree(BaseType::Integer);
    TA.updateAnalysis(val, vd.Only(-1, &call), &call);
  }
};

template <> struct TypeHandler<int *> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {
    TypeTree vd = TypeTree(BaseType::Integer).Only(0, &call);
    vd |= TypeTree(BaseType::Pointer);
    TA.updateAnalysis(val, vd.Only(-1, &call), &call);
  }
};

template <> struct TypeHandler<unsigned int> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {
    TypeTree vd = TypeTree(BaseType::Integer);
    TA.updateAnalysis(val, vd.Only(-1, &call), &call);
  }
};

template <> struct TypeHandler<unsigned int *> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {
    TypeTree vd = TypeTree(BaseType::Integer).Only(0, &call);
    vd |= TypeTree(BaseType::Pointer);
    TA.updateAnalysis(val, vd.Only(-1, &call), &call);
  }
};

template <> struct TypeHandler<long int> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {
    TypeTree vd = TypeTree(BaseType::Integer);
    TA.updateAnalysis(val, vd.Only(-1, &call), &call);
  }
};

template <> struct TypeHandler<long int *> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {
    TypeTree vd = TypeTree(BaseType::Integer).Only(0, &call);
    vd |= TypeTree(BaseType::Pointer);
    TA.updateAnalysis(val, vd.Only(-1, &call), &call);
  }
};

template <> struct TypeHandler<long unsigned int> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {
    TypeTree vd = TypeTree(BaseType::Integer);
    TA.updateAnalysis(val, vd.Only(-1, &call), &call);
  }
};

template <> struct TypeHandler<long unsigned int *> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {
    TypeTree vd = TypeTree(BaseType::Integer).Only(0, &call);
    vd |= TypeTree(BaseType::Pointer);
    TA.updateAnalysis(val, vd.Only(-1, &call), &call);
  }
};

template <> struct TypeHandler<long long int> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {
    TypeTree vd = TypeTree(BaseType::Integer);
    TA.updateAnalysis(val, vd.Only(-1, &call), &call);
  }
};

template <> struct TypeHandler<long long int *> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {
    TypeTree vd = TypeTree(BaseType::Integer).Only(0, &call);
    vd |= TypeTree(BaseType::Pointer);
    TA.updateAnalysis(val, vd.Only(-1, &call), &call);
  }
};

template <> struct TypeHandler<long long unsigned int> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {
    TypeTree vd = TypeTree(BaseType::Integer);
    TA.updateAnalysis(val, vd.Only(-1, &call), &call);
  }
};

template <> struct TypeHandler<long long unsigned int *> {
  static void analyzeType(Value *val, CallBase &call, TypeAnalyzer &TA) {
    TypeTree vd = TypeTree(BaseType::Integer).Only(0, &call);
    vd |= TypeTree(BaseType::Pointer);
    TA.updateAnalysis(val, vd.Only(-1, &call), &call);
  }
};

template <typename... Arg0> struct FunctionArgumentIterator {
  static void analyzeFuncTypesHelper(unsigned idx, CallBase &call,
                                     TypeAnalyzer &TA) {}
};

template <typename Arg0, typename... Args>
struct FunctionArgumentIterator<Arg0, Args...> {
  static void analyzeFuncTypesHelper(unsigned idx, CallBase &call,
                                     TypeAnalyzer &TA) {
    TypeHandler<Arg0>::analyzeType(call.getOperand(idx), call, TA);
    FunctionArgumentIterator<Args...>::analyzeFuncTypesHelper(idx + 1, call,
                                                              TA);
  }
};

template <typename RT, typename... Args>
void analyzeFuncTypesNoFn(CallBase &call, TypeAnalyzer &TA) {
  TypeHandler<RT>::analyzeType(&call, call, TA);
  FunctionArgumentIterator<Args...>::analyzeFuncTypesHelper(0, call, TA);
}

template <typename RT, typename... Args>
void analyzeFuncTypes(RT (*fn)(Args...), CallBase &call, TypeAnalyzer &TA) {
  analyzeFuncTypesNoFn<RT, Args...>(call, TA);
}

void analyzeIntelSubscriptIntrinsic(IntrinsicInst &II, TypeAnalyzer &TA) {
  assert(isIntelSubscriptIntrinsic(II));
#if LLVM_VERSION_MAJOR >= 14
  assert(II.arg_size() == 5);
#else
  assert(II.getNumArgOperands() == 5);
#endif

  constexpr size_t idxArgsIndices[4] = {0, 1, 2, 4};
  constexpr size_t ptrArgIndex = 3;

  // Update analysis of index parameters

  if (TA.direction & TypeAnalyzer::UP) {
    for (auto i : idxArgsIndices) {
      auto idx = II.getOperand(i);
      TA.updateAnalysis(idx, TypeTree(BaseType::Integer).Only(-1, &II), &II);
    }
  }

  // Update analysis of ptr parameter

  auto &DL = TA.fntypeinfo.Function->getParent()->getDataLayout();
  auto pointerAnalysis = TA.getAnalysis(II.getOperand(ptrArgIndex));

  if (TA.direction & TypeAnalyzer::DOWN) {
    bool legal = true;
    auto keepMinus = pointerAnalysis.KeepMinusOne(legal);
    if (!legal) {
      if (CustomErrorHandler)
        CustomErrorHandler("Could not keep minus one", wrap(&II),
                           ErrorType::IllegalTypeAnalysis, &TA, nullptr,
                           nullptr);
      else {
        TA.dump();
        llvm::errs()
            << " could not perform minus one for llvm.intel.subscript'd: " << II
            << "\n";
      }
    }
    TA.updateAnalysis(&II, keepMinus, &II);
    TA.updateAnalysis(&II, TypeTree(pointerAnalysis.Inner0()).Only(-1, &II),
                      &II);
  }

  if (TA.direction & TypeAnalyzer::UP) {
    TA.updateAnalysis(II.getOperand(ptrArgIndex),
                      TypeTree(TA.getAnalysis(&II).Inner0()).Only(-1, &II),
                      &II);
  }

  SmallVector<std::set<int64_t>, 4> idnext;
  // The first operand is used to denote the axis of a multidimensional array,
  // but it is not used for address calculation, and so we skip it here.
  constexpr size_t offsetCalculationIndices[3] = {1, 2, 4};
  for (auto i : offsetCalculationIndices) {
    auto idx = II.getOperand(i);
    auto iset = TA.knownIntegralValues(idx);
    std::set<int64_t> vset;
    for (auto i : iset) {
      // Don't consider negative indices of llvm.intel.subscript
      if (i < 0)
        continue;
      vset.insert(i);
    }
    idnext.push_back(vset);
    if (idnext.back().size() == 0)
      return;
  }
  assert(idnext.size() != 0);

  TypeTree upTree;
  TypeTree downTree;

  TypeTree intrinsicData0;
  TypeTree pointerData0;
  if (TA.direction & TypeAnalyzer::UP)
    intrinsicData0 = TA.getAnalysis(&II).Data0();
  if (TA.direction & TypeAnalyzer::DOWN)
    pointerData0 = pointerAnalysis.Data0();

  bool firstLoop = true;

  for (auto vec : getSet<int64_t>(idnext, idnext.size() - 1)) {
    auto baseIndex = vec[0];
    auto stride = vec[1];
    auto index = vec[2];

    int offset = static_cast<int>(stride * (index - baseIndex));
    if (offset < 0) {
      continue; // The intrinsic doesn't handle negative offsets
    }

    if (TA.direction & TypeAnalyzer::DOWN) {
      auto shft = pointerData0.ShiftIndices(DL, /*init offset*/ offset,
                                            /*max size*/ -1, /*newoffset*/ 0);
      if (firstLoop)
        downTree = shft;
      else
        downTree &= shft;
    }

    if (TA.direction & TypeAnalyzer::UP) {
      auto shft =
          intrinsicData0.ShiftIndices(DL, /*init offset*/ 0, /*max size*/ -1,
                                      /*new offset*/ offset);
      if (firstLoop)
        upTree = shft;
      else
        upTree |= shft;
    }
    firstLoop = false;
  }
  if (TA.direction & TypeAnalyzer::DOWN)
    TA.updateAnalysis(&II, downTree.Only(-1, &II), &II);
  if (TA.direction & TypeAnalyzer::UP)
    TA.updateAnalysis(II.getOperand(ptrArgIndex), upTree.Only(-1, &II), &II);
}

void TypeAnalyzer::visitCallBase(CallBase &call) {
  assert(fntypeinfo.KnownValues.size() ==
         fntypeinfo.Function->getFunctionType()->getNumParams());

  if (auto iasm = dyn_cast<InlineAsm>(call.getCalledOperand())) {
    // NO direction check as always valid
    if (StringRef(iasm->getAsmString()).contains("cpuid")) {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
#if LLVM_VERSION_MAJOR >= 14
      for (auto &arg : call.args())
#else
      for (auto &arg : call.arg_operands())
#endif
      {
        updateAnalysis(arg, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      }
    }
  }

  if (call.hasFnAttr("enzyme_ta_norecur"))
    return;

  Function *ci = getFunctionFromCall(&call);

  if (ci) {
    if (ci->getAttributes().hasAttribute(AttributeList::FunctionIndex,
                                         "enzyme_ta_norecur"))
      return;

    StringRef funcName = getFuncNameFromCall(&call);

    auto blasMetaData = extractBLAS(funcName);
    if (blasMetaData) {
      BlasInfo blas = *blasMetaData;
#include "BlasTA.inc"
    }

    // clang-format off
    const char* NoTARecurStartsWith[] = {
      "std::__u::basic_ostream<wchar_t, std::__u::char_traits<wchar_t>>& std::__u::operator<<",
    };
    // clang-format on
    {
      std::string demangledName = llvm::demangle(funcName.str());
      // replace all '> >' with '>>'
      size_t start = 0;
      while ((start = demangledName.find("> >", start)) != std::string::npos) {
        demangledName.replace(start, 3, ">>");
      }
      for (auto Name : NoTARecurStartsWith)
        if (startsWith(demangledName, Name))
          return;
    }

    // Manual TT specification is non-interprocedural and already handled once
    // at the start.

    // When compiling Enzyme against standard LLVM, and not Intel's
    // modified version of LLVM, the intrinsic `llvm.intel.subscript` is
    // not fully understood by LLVM. One of the results of this is that the
    // visitor dispatches to visitCallBase, rather than visitIntrinsicInst, when
    // presented with the intrinsic - hence why we are handling it here.
    if (startsWith(funcName, "llvm.intel.subscript")) {
      assert(isa<IntrinsicInst>(call));
      analyzeIntelSubscriptIntrinsic(cast<IntrinsicInst>(call), *this);
      return;
    }

    // Julia's atomic modify pseudo-intrinsic (introduced in Julia 1.13):
    //   {old, new} = julia.atomicmodify.iN.pAS(ptr, op, ordering, syncscope,
    //                                          args...)
    // which atomically performs old = *ptr; new = op(old, args...);
    // *ptr = new. Both result elements and the return of op have the type of
    // the pointee of ptr, and op is analyzed interprocedurally to relate the
    // forwarded arguments with the modified memory.
    if (startsWith(funcName, "julia.atomicmodify.")) {
      auto &DL = fntypeinfo.Function->getParent()->getDataLayout();
      auto *RT = cast<StructType>(call.getType());
      auto *SL = DL.getStructLayout(RT);
      auto LoadSize = (DL.getTypeSizeInBits(RT->getElementType(0)) + 7) / 8;
      int Off[2] = {(int)SL->getElementOffset(0), (int)SL->getElementOffset(1)};
      Value *ptr = call.getArgOperand(0);

      // What is known about the modified location from the pointer. Anything
      // else known about it (both result elements, the return of op) is
      // merged into the pointee of ptr through updateAnalysis, which reports
      // conflicting (float/integer) information instead of asserting, and
      // reaches the other users of the location on a later iteration.
      TypeTree Pointee = getAnalysis(ptr).Lookup(LoadSize, DL).PurgeAnything();
      auto updateLocation = [&](const TypeTree &Loc) {
        if (!(direction & UP))
          return;
        TypeTree Ptr = Loc.ShiftIndices(DL, /*start*/ 0, LoadSize,
                                        /*addOffset*/ 0)
                           .Only(-1, &call);
        Ptr.insert({-1}, BaseType::Pointer);
        updateAnalysis(ptr, Ptr, &call);
      };
      auto updateResult = [&](const TypeTree &Loc) {
        if (!(direction & DOWN))
          return;
        for (int i = 0; i < 2; i++)
          updateAnalysis(&call, Loc.ShiftIndices(DL, 0, LoadSize, Off[i]),
                         &call);
      };

      TypeTree Ret = getAnalysis(&call);
      for (int i = 0; i < 2; i++)
        updateLocation(
            Ret.ShiftIndices(DL, Off[i], LoadSize, 0).PurgeAnything());
      updateResult(Pointee);

      Function *op = dyn_cast<Function>(call.getArgOperand(1));
      if (op && !op->empty() && !op->isVarArg() &&
          call.arg_size() - 3 == op->getFunctionType()->getNumParams()) {
        // As for visitIPOCall, skip the interprocedural analysis of op once
        // everything it could tell about the location and the forwarded
        // arguments has been derived.
        bool unknown = false;
        for (size_t i = 0; i < LoadSize;) {
          auto CT = Pointee[{(int)i}];
          if (auto flt = CT.isFloat()) {
            i += (DL.getTypeSizeInBits(flt) + 7) / 8;
          } else if (CT == BaseType::Pointer) {
            i += DL.getPointerSize(0);
          } else if (CT == BaseType::Integer) {
            i++;
          } else {
            unknown = true;
            break;
          }
        }
        for (size_t i = 4; !unknown && i < call.arg_size(); i++) {
          Value *arg = call.getArgOperand(i);
          if (!isa<ConstantData>(arg) && !getAnalysis(arg).IsFullyDetermined())
            unknown = true;
        }

        if (unknown) {
          // The same call information visitIPOCall derives through
          // getCallInfo, with op's first parameter fed from the location
          // rather than from a call operand.
          FnTypeInfo typeInfo(op);
          size_t argnum = 0;
          for (auto &arg : op->args()) {
            Value *src = argnum == 0 ? nullptr : call.getArgOperand(argnum + 3);
            TypeTree dt = src ? getAnalysis(src) : Pointee;
            if (arg.getType()->isIntOrIntVectorTy() &&
                dt.Inner0() == BaseType::Anything &&
                mustRemainInteger(&arg, nullptr, /*offsetsIntoObjects*/ true))
              dt = TypeTree(BaseType::Integer).Only(-1, &call);
            typeInfo.Arguments.insert(
                std::pair<Argument *, TypeTree>(&arg, dt));
            std::set<int64_t> bounded;
            if (src)
              for (auto v :
                   fntypeinfo.knownIntegralValues(src, DT, intseen, SE)) {
                if (abs(v) > MaxIntOffset)
                  continue;
                bounded.insert(v);
              }
            typeInfo.KnownValues.insert(
                std::pair<Argument *, std::set<int64_t>>(&arg, bounded));
            ++argnum;
          }
          // The new value stored to the location is op's return.
          typeInfo.Return = Pointee;
          typeInfo = preventTypeAnalysisLoops(typeInfo, fntypeinfo.Function);

          if (EnzymePrintType) {
            llvm::errs() << " starting IPO of ";
            call.print(llvm::errs(), *MST);
            llvm::errs() << "\n";
          }

          TypeResults STR = interprocedural.analyzeFunction(typeInfo);
          // The query under way starts again at a later step
          if (interprocedural.retryPending)
            return;

          if (EnzymePrintType) {
            llvm::errs() << " ending IPO of ";
            call.print(llvm::errs(), *MST);
            llvm::errs() << "\n";
          }

          TypeTree OpRet = STR.getReturnAnalysis().PurgeAnything();
          updateLocation(OpRet);
          updateResult(OpRet);
          if (direction & UP) {
            argnum = 0;
            for (auto &arg : op->args()) {
              if (argnum != 0)
                updateAnalysis(call.getArgOperand(argnum + 3), STR.query(&arg),
                               &call);
              ++argnum;
            }
          }
        }
      }
      return;
    }

#define CONSIDER(fn)                                                           \
  if (funcName == #fn) {                                                       \
    analyzeFuncTypes(::fn, call, *this);                                       \
    return;                                                                    \
  }

#define CONSIDER2(fn, ...)                                                     \
  if (funcName == #fn) {                                                       \
    analyzeFuncTypesNoFn<__VA_ARGS__>(call, *this);                            \
    return;                                                                    \
  }

    auto customrule = interprocedural.CustomRules.find(funcName);
    if (customrule != interprocedural.CustomRules.end()) {
      auto returnAnalysis = getAnalysis(&call);
      SmallVector<TypeTree, 4> args;
      SmallVector<std::set<int64_t>, 4> knownValues;
#if LLVM_VERSION_MAJOR >= 14
      for (auto &arg : call.args())
#else
      for (auto &arg : call.arg_operands())
#endif
      {
        args.push_back(getAnalysis(arg));
        knownValues.push_back(
            fntypeinfo.knownIntegralValues((Value *)arg, DT, intseen, SE));
      }

      bool err = customrule->second(direction, returnAnalysis, args,
                                    knownValues, &call, this);
      if (err) {
        Invalid = true;
        return;
      }
      updateAnalysis(&call, returnAnalysis, &call);
      size_t argnum = 0;
#if LLVM_VERSION_MAJOR >= 14
      for (auto &arg : call.args())
#else
      for (auto &arg : call.arg_operands())
#endif
      {
        updateAnalysis(arg, args[argnum], &call);
        argnum++;
      }
      return;
    }

    // All these are always valid => no direction check
    // CONSIDER(malloc)
    // TODO consider handling other allocation functions integer inputs
    if (isRustPrintFunction(funcName) || isRustFmtFunction(funcName)) {
      return;
    }
    /// GEMM
    if (funcName == "dgemm_64" || funcName == "dgemm_64_" ||
        funcName == "dgemm" || funcName == "dgemm_") {
      TypeTree ptrint;
      ptrint.insert({-1}, BaseType::Pointer);
      ptrint.insert({-1, 0}, BaseType::Integer);
      // transa, transb, m, n, k, lda, ldb, ldc
      for (int i : {0, 1, 2, 3, 4, 7, 9, 12})
        updateAnalysis(call.getArgOperand(i), ptrint, &call);

      TypeTree ptrdbl;
      ptrdbl.insert({-1}, BaseType::Pointer);
      ptrdbl.insert({-1, 0}, Type::getDoubleTy(call.getContext()));

      // alpha, a, b, beta, c
      for (int i : {5, 6, 8, 10, 11})
        updateAnalysis(call.getArgOperand(i), ptrdbl, &call);
      return;
    }

    if (funcName == "__kmpc_fork_call") {
      Function *fn = dyn_cast<Function>(call.getArgOperand(2));

      if (auto castinst = dyn_cast<ConstantExpr>(call.getArgOperand(2)))
        if (castinst->isCast())
          fn = dyn_cast<Function>(castinst->getOperand(0));

      if (fn) {
#if LLVM_VERSION_MAJOR >= 14
        if (call.arg_size() - 3 != fn->getFunctionType()->getNumParams() - 2)
          return;
#else
        if (call.getNumArgOperands() - 3 !=
            fn->getFunctionType()->getNumParams() - 2)
          return;
#endif

        if (direction & UP) {
          FnTypeInfo typeInfo(fn);

          TypeTree IntPtr;
          IntPtr.insert({-1, -1}, BaseType::Integer);
          IntPtr.insert({-1}, BaseType::Pointer);

          int argnum = 0;
          for (auto &arg : fn->args()) {
            if (argnum <= 1) {
              typeInfo.Arguments.insert(
                  std::pair<Argument *, TypeTree>(&arg, IntPtr));
              typeInfo.KnownValues.insert(
                  std::pair<Argument *, std::set<int64_t>>(&arg, {0}));
            } else {
              typeInfo.Arguments.insert(std::pair<Argument *, TypeTree>(
                  &arg, getAnalysis(call.getArgOperand(argnum - 2 + 3))));
              std::set<int64_t> bounded;
              for (auto v : fntypeinfo.knownIntegralValues(
                       call.getArgOperand(argnum - 2 + 3), DT, intseen, SE)) {
                if (abs(v) > MaxIntOffset)
                  continue;
                bounded.insert(v);
              }
              typeInfo.KnownValues.insert(
                  std::pair<Argument *, std::set<int64_t>>(&arg, bounded));
            }

            ++argnum;
          }

          if (EnzymePrintType) {
            llvm::errs() << " starting omp IPO of ";
            call.print(llvm::errs(), *MST);
            llvm::errs() << "\n";
          }

          auto a = fn->arg_begin();
          ++a;
          ++a;
          TypeResults STR = interprocedural.analyzeFunction(typeInfo);
          // The query under way starts again at a later step
          if (interprocedural.retryPending)
            return;
#if LLVM_VERSION_MAJOR >= 14
          for (unsigned i = 3; i < call.arg_size(); ++i)
#else
          for (unsigned i = 3; i < call.getNumArgOperands(); ++i)
#endif
          {
            auto dt = STR.query(a);
            updateAnalysis(call.getArgOperand(i), dt, &call);
            ++a;
          }
        }
      }
      return;
    }
    if (funcName == "__kmpc_for_static_init_4" ||
        funcName == "__kmpc_for_static_init_4u" ||
        funcName == "__kmpc_for_static_init_8" ||
        funcName == "__kmpc_for_static_init_8u") {
      TypeTree ptrint;
      ptrint.insert({-1}, BaseType::Pointer);
      size_t numBytes = 4;
      if (funcName == "__kmpc_for_static_init_8" ||
          funcName == "__kmpc_for_static_init_8u")
        numBytes = 8;
      for (size_t i = 0; i < numBytes; i++)
        ptrint.insert({-1, (int)i}, BaseType::Integer);
      updateAnalysis(call.getArgOperand(3), ptrint, &call);
      updateAnalysis(call.getArgOperand(4), ptrint, &call);
      updateAnalysis(call.getArgOperand(5), ptrint, &call);
      updateAnalysis(call.getArgOperand(6), ptrint, &call);
      updateAnalysis(call.getArgOperand(7),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getArgOperand(8),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "omp_get_max_threads" || funcName == "omp_get_thread_num" ||
        funcName == "omp_get_num_threads" ||
        funcName == "__kmpc_global_thread_num") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "_ZNSt6localeC1Ev") {
      TypeTree ptrint;
      ptrint.insert({-1}, BaseType::Pointer);
      ptrint.insert({-1, 0}, BaseType::Integer);
      updateAnalysis(call.getOperand(0), ptrint, &call);
      return;
    }

    if (startsWith(funcName, "_ZNKSt3__14hash") ||
        startsWith(funcName, "_ZNKSt3__u4hash")) {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }

    if (startsWith(funcName, "_ZNKSt3__112basic_string") ||
        startsWith(funcName, "_ZNSt3__112basic_string") ||
        startsWith(funcName, "_ZNSt3__112__hash_table") ||
        startsWith(funcName, "_ZNKSt3__115basic_stringbuf") ||
        startsWith(funcName, "_ZNKSt3__u12basic_string") ||
        startsWith(funcName, "_ZNSt3__u12basic_string") ||
        startsWith(funcName, "_ZNSt3__u12__hash_table") ||
        startsWith(funcName, "_ZNKSt3__u15basic_stringbuf")) {
      return;
    }

    if (funcName == "__dynamic_cast" || isStdErrorCategoryFunction(funcName) ||
        funcName == "_ZSt18_Rb_tree_decrementPKSt18_Rb_tree_node_base" ||
        funcName == "_ZSt18_Rb_tree_incrementPKSt18_Rb_tree_node_base" ||
        funcName == "_ZSt18_Rb_tree_decrementPSt18_Rb_tree_node_base" ||
        funcName == "_ZSt18_Rb_tree_incrementPSt18_Rb_tree_node_base") {
      updateAnalysis(&call, TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "memcmp") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(2),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }

    /// CUDA
    if (funcName == "cuDeviceGet") {
      // cuResult
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "cuDeviceGetName") {
      // cuResult
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "cudaRuntimeGetVersion" ||
        funcName == "cuDriverGetVersion" || funcName == "cuDeviceGetCount") {
      // cuResult
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      TypeTree ptrint;
      ptrint.insert({-1}, BaseType::Pointer);
      ptrint.insert({-1, 0}, BaseType::Integer);
      updateAnalysis(call.getOperand(0), ptrint, &call);
      return;
    }
    if (funcName == "cuMemGetInfo_v2") {
      // cuResult
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      TypeTree ptrint;
      ptrint.insert({-1}, BaseType::Pointer);
      ptrint.insert({-1, 0}, BaseType::Integer);
      updateAnalysis(call.getOperand(0), ptrint, &call);
      updateAnalysis(call.getOperand(1), ptrint, &call);
      return;
    }
    if (funcName == "cuDevicePrimaryCtxRetain" ||
        funcName == "cuCtxGetCurrent") {
      // cuResult
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "cuStreamQuery") {
      // cuResult
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "cuMemAllocAsync" || funcName == "cuMemAlloc" ||
        funcName == "cuMemAlloc_v2" || funcName == "cudaMalloc" ||
        funcName == "cudaMallocAsync" || funcName == "cudaMallocHost" ||
        funcName == "cudaMallocFromPoolAsync") {
      TypeTree ptrptr;
      ptrptr.insert({-1}, BaseType::Pointer);
      ptrptr.insert({-1, 0}, BaseType::Pointer);
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0), ptrptr, &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "jl_hrtime" || funcName == "ijl_hrtime") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "jl_get_task_tid" || funcName == "ijl_get_task_tid") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "jl_get_binding_or_error" ||
        funcName == "ijl_get_binding_or_error") {
      updateAnalysis(&call, TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "julia.gc_loaded") {
      if (direction & UP)
        updateAnalysis(call.getArgOperand(1), getAnalysis(&call), &call);
      if (direction & DOWN)
        updateAnalysis(&call, getAnalysis(call.getArgOperand(1)), &call);
      return;
    }
    if (funcName == "julia.pointer_from_objref") {
      if (direction & UP)
        updateAnalysis(call.getArgOperand(0), getAnalysis(&call), &call);
      if (direction & DOWN)
        updateAnalysis(&call, getAnalysis(call.getArgOperand(0)), &call);
      return;
    }
    if (funcName == "_ZNSt6chrono3_V212steady_clock3nowEv") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }

    /// MPI
    if (startsWith(funcName, "PMPI_"))
      funcName = funcName.substr(1);
    if (funcName == "MPI_Init") {
      TypeTree ptrint;
      ptrint.insert({-1}, BaseType::Pointer);
      ptrint.insert({-1, 0}, BaseType::Integer);
      updateAnalysis(call.getOperand(0), ptrint, &call);
      TypeTree ptrptrptr;
      ptrptrptr.insert({-1}, BaseType::Pointer);
      ptrptrptr.insert({-1, -1}, BaseType::Pointer);
      ptrptrptr.insert({-1, -1, 0}, BaseType::Pointer);
      updateAnalysis(call.getOperand(1), ptrptrptr, &call);
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "MPI_Comm_size" || funcName == "MPI_Comm_rank" ||
        funcName == "MPI_Get_processor_name") {
      TypeTree ptrint;
      ptrint.insert({-1}, BaseType::Pointer);
      ptrint.insert({-1, 0}, BaseType::Integer);
      updateAnalysis(call.getOperand(1), ptrint, &call);
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "MPI_Barrier" || funcName == "MPI_Finalize") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "MPI_Send" || funcName == "MPI_Ssend" ||
        funcName == "MPI_Bsend" || funcName == "MPI_Recv" ||
        funcName == "MPI_Brecv" || funcName == "PMPI_Send" ||
        funcName == "PMPI_Ssend" || funcName == "PMPI_Bsend" ||
        funcName == "PMPI_Recv" || funcName == "PMPI_Brecv") {
      TypeTree buf = TypeTree(BaseType::Pointer);

      if (Constant *C = dyn_cast<Constant>(call.getOperand(2))) {
        while (ConstantExpr *CE = dyn_cast<ConstantExpr>(C)) {
          C = CE->getOperand(0);
        }
        if (auto GV = dyn_cast<GlobalVariable>(C)) {
          if (GV->getName() == "ompi_mpi_double") {
            buf.insert({0}, Type::getDoubleTy(C->getContext()));
          } else if (GV->getName() == "ompi_mpi_float") {
            buf.insert({0}, Type::getFloatTy(C->getContext()));
          } else if (GV->getName() == "ompi_mpi_cxx_bool") {
            buf.insert({0}, BaseType::Integer);
          }
        } else if (auto CI = dyn_cast<ConstantInt>(C)) {
          // MPICH
          if (CI->getValue() == 1275070475) {
            buf.insert({0}, Type::getDoubleTy(C->getContext()));
          } else if (CI->getValue() == 1275069450) {
            buf.insert({0}, Type::getFloatTy(C->getContext()));
          }
        }
      }
      updateAnalysis(call.getOperand(0), buf.Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(3),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(4),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "MPI_Isend" || funcName == "MPI_Irecv" ||
        funcName == "PMPI_Isend" || funcName == "PMPI_Irecv") {
      TypeTree buf = TypeTree(BaseType::Pointer);

      if (Constant *C = dyn_cast<Constant>(call.getOperand(2))) {
        while (ConstantExpr *CE = dyn_cast<ConstantExpr>(C)) {
          C = CE->getOperand(0);
        }
        if (auto GV = dyn_cast<GlobalVariable>(C)) {
          if (GV->getName() == "ompi_mpi_double") {
            buf.insert({0}, Type::getDoubleTy(C->getContext()));
          } else if (GV->getName() == "ompi_mpi_float") {
            buf.insert({0}, Type::getFloatTy(C->getContext()));
          } else if (GV->getName() == "ompi_mpi_cxx_bool") {
            buf.insert({0}, BaseType::Integer);
          }
        } else if (auto CI = dyn_cast<ConstantInt>(C)) {
          // MPICH
          if (CI->getValue() == 1275070475) {
            buf.insert({0}, Type::getDoubleTy(C->getContext()));
          } else if (CI->getValue() == 1275069450) {
            buf.insert({0}, Type::getFloatTy(C->getContext()));
          }
        }
      }
      updateAnalysis(call.getOperand(0), buf.Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(3),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(4),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(6),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "MPI_Wait") {
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "MPI_Waitany") {
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(2),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(3),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "MPI_Waitall") {
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(2),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "MPI_Bcast") {
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(3),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (canonicalizeMPIName(funcName) == "MPI_Reduce") {
      bool fortranABI = isFortranMPICall(funcName);
      TypeTree buf = TypeTree(BaseType::Pointer);

      // The C ABI passes the datatype handle by value, allowing the buffer
      // element type to be deduced from it. The Fortran ABI passes it by
      // reference, where its classification remains a pointer.
      if (!fortranABI) {
        if (Constant *C = dyn_cast<Constant>(call.getOperand(3))) {
          while (ConstantExpr *CE = dyn_cast<ConstantExpr>(C)) {
            C = CE->getOperand(0);
          }
          if (auto GV = dyn_cast<GlobalVariable>(C)) {
            if (GV->getName() == "ompi_mpi_double") {
              buf.insert({0}, Type::getDoubleTy(C->getContext()));
            } else if (GV->getName() == "ompi_mpi_float") {
              buf.insert({0}, Type::getFloatTy(C->getContext()));
            } else if (GV->getName() == "ompi_mpi_cxx_bool") {
              buf.insert({0}, BaseType::Integer);
            }
          } else if (auto CI = dyn_cast<ConstantInt>(C)) {
            // MPICH
            if (CI->getValue() == 1275070475) {
              buf.insert({0}, Type::getDoubleTy(C->getContext()));
            } else if (CI->getValue() == 1275069450) {
              buf.insert({0}, Type::getFloatTy(C->getContext()));
            }
          }
        }
      }
      // int MPI_Reduce(const void *sendbuf, void *recvbuf, int count,
      // MPI_Datatype datatype,
      //         MPI_Op op, int root, MPI_Comm comm)
      // sendbuf
      updateAnalysis(call.getOperand(0), buf.Only(-1, &call), &call);
      // recvbuf
      updateAnalysis(call.getOperand(1), buf.Only(-1, &call), &call);
      if (!fortranABI) {
        // The C ABI passes the count argument by value and returns an error
        // code. The Fortran ABI passes it by reference (with an extra
        // trailing `ierr` argument) and is void, so the operand keeps just
        // its pointer classification; the pointee type is deduced from the
        // stores that initialize it.
        // count
        updateAnalysis(call.getOperand(2),
                       TypeTree(BaseType::Integer).Only(-1, &call), &call);
        // datatype
        // op
        // comm
        // result
        updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call),
                       &call);
      }
      // The data copied between the send and receive buffers has the same
      // underlying element type. Propagate type information between the two
      // buffers so that a buffer whose contents are otherwise unobserved
      // (e.g. a dummy argument that is only referenced by the MPI call)
      // inherits it.
      if (direction & UP) {
        auto &dl = call.getParent()->getParent()->getParent()->getDataLayout();
        TypeTree res = getAnalysis(call.getOperand(0))
                           .PurgeAnything()
                           .Data0()
                           .ShiftIndices(dl, 0, 1, 0);
        TypeTree res2 = getAnalysis(call.getOperand(1))
                            .PurgeAnything()
                            .Data0()
                            .ShiftIndices(dl, 0, 1, 0);
        bool Legal = true;
        res.checkedOrIn(res2, /*PointerIntSame*/ false, Legal);
        if (Legal) {
          res.insert({}, BaseType::Pointer);
          res = res.Only(-1, &call);
          updateAnalysis(call.getOperand(0), res, &call);
          updateAnalysis(call.getOperand(1), res, &call);
        }
      }
      return;
    }
    if (canonicalizeMPIName(funcName) == "MPI_Allreduce") {
      bool fortranABI = isFortranMPICall(funcName);
      TypeTree buf = TypeTree(BaseType::Pointer);

      // The C ABI passes the datatype handle by value, allowing the buffer
      // element type to be deduced from it. The Fortran ABI passes it by
      // reference, where its classification remains a pointer.
      if (!fortranABI) {
        if (Constant *C = dyn_cast<Constant>(call.getOperand(3))) {
          while (ConstantExpr *CE = dyn_cast<ConstantExpr>(C)) {
            C = CE->getOperand(0);
          }
          if (auto GV = dyn_cast<GlobalVariable>(C)) {
            if (GV->getName() == "ompi_mpi_double") {
              buf.insert({0}, Type::getDoubleTy(C->getContext()));
            } else if (GV->getName() == "ompi_mpi_float") {
              buf.insert({0}, Type::getFloatTy(C->getContext()));
            } else if (GV->getName() == "ompi_mpi_cxx_bool") {
              buf.insert({0}, BaseType::Integer);
            }
          } else if (auto CI = dyn_cast<ConstantInt>(C)) {
            // MPICH
            if (CI->getValue() == 1275070475) {
              buf.insert({0}, Type::getDoubleTy(C->getContext()));
            } else if (CI->getValue() == 1275069450) {
              buf.insert({0}, Type::getFloatTy(C->getContext()));
            }
          }
        }
      }
      // int MPI_Allreduce(const void *sendbuf, void *recvbuf, int count,
      //             MPI_Datatype datatype, MPI_Op op, MPI_Comm comm)
      // sendbuf
      updateAnalysis(call.getOperand(0), buf.Only(-1, &call), &call);
      // recvbuf
      updateAnalysis(call.getOperand(1), buf.Only(-1, &call), &call);
      if (!fortranABI) {
        // The C ABI passes the count argument by value and returns an error
        // code. The Fortran ABI passes it by reference (with an extra
        // trailing `ierr` argument) and is void, so the operand keeps just
        // its pointer classification; the pointee type is deduced from the
        // stores that initialize it.
        // count
        updateAnalysis(call.getOperand(2),
                       TypeTree(BaseType::Integer).Only(-1, &call), &call);
        // datatype
        // op
        // comm
        // result
        updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call),
                       &call);
      }
      // The data copied between the send and receive buffers has the same
      // underlying element type. Propagate type information between the two
      // buffers so that a buffer whose contents are otherwise unobserved
      // (e.g. a dummy argument that is only referenced by the MPI call)
      // inherits it.
      if (direction & UP) {
        auto &dl = call.getParent()->getParent()->getParent()->getDataLayout();
        TypeTree res = getAnalysis(call.getOperand(0))
                           .PurgeAnything()
                           .Data0()
                           .ShiftIndices(dl, 0, 1, 0);
        TypeTree res2 = getAnalysis(call.getOperand(1))
                            .PurgeAnything()
                            .Data0()
                            .ShiftIndices(dl, 0, 1, 0);
        bool Legal = true;
        res.checkedOrIn(res2, /*PointerIntSame*/ false, Legal);
        if (Legal) {
          res.insert({}, BaseType::Pointer);
          res = res.Only(-1, &call);
          updateAnalysis(call.getOperand(0), res, &call);
          updateAnalysis(call.getOperand(1), res, &call);
        }
      }
      return;
    }
    if (funcName == "MPI_Sendrecv_replace") {
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(3),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(4),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(5),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(6),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(8),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "MPI_Sendrecv") {
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(3),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(4),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(5),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(6),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(7),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(8),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(9),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(11),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (canonicalizeMPIName(funcName) == "MPI_Gather" ||
        canonicalizeMPIName(funcName) == "MPI_Scatter") {
      bool fortranABI = isFortranMPICall(funcName);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(3),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      if (!fortranABI) {
        // The C ABI passes the count and root arguments by value and returns
        // an error code. The Fortran ABI passes them all by reference (with
        // an extra trailing `ierr` argument) and is void, so those operands
        // keep just their pointer classification; their pointee types are
        // deduced from the stores that initialize them.
        updateAnalysis(call.getOperand(1),
                       TypeTree(BaseType::Integer).Only(-1, &call), &call);
        updateAnalysis(call.getOperand(4),
                       TypeTree(BaseType::Integer).Only(-1, &call), &call);
        updateAnalysis(call.getOperand(6),
                       TypeTree(BaseType::Integer).Only(-1, &call), &call);
        updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call),
                       &call);
      }
      // The data copied between the send and receive buffers has the same
      // underlying element type. Propagate type information between the two
      // buffers so that a buffer whose contents are otherwise unobserved
      // (e.g. a dummy argument that is only referenced by the MPI call)
      // inherits it.
      if (direction & UP) {
        auto &dl = call.getParent()->getParent()->getParent()->getDataLayout();
        TypeTree res = getAnalysis(call.getOperand(0))
                           .PurgeAnything()
                           .Data0()
                           .ShiftIndices(dl, 0, 1, 0);
        TypeTree res2 = getAnalysis(call.getOperand(3))
                            .PurgeAnything()
                            .Data0()
                            .ShiftIndices(dl, 0, 1, 0);
        bool Legal = true;
        res.checkedOrIn(res2, /*PointerIntSame*/ false, Legal);
        if (Legal) {
          res.insert({}, BaseType::Pointer);
          res = res.Only(-1, &call);
          updateAnalysis(call.getOperand(0), res, &call);
          updateAnalysis(call.getOperand(3), res, &call);
        }
      }
      return;
    }
    if (funcName == "MPI_Allgather") {
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(3),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(4),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    /// END MPI

    // Prob Prog
    if (ci->hasFnAttribute("enzyme_notypeanalysis")) {
      return;
    }

    // void _FortranAAssign(Descriptor &to, const Descriptor &from,
    //                      const char *sourceFile, int sourceLine)
    if (funcName == "_FortranAAssign" && call.arg_size() == 4) {
      auto &DL = call.getParent()->getParent()->getParent()->getDataLayout();
      for (int i = 0; i < 2; i++) {
        updateAnalysis(call.getOperand(i),
                       fortranDescriptorTree(call.getOperand(i), DL), &call);
      }
      updateAnalysis(call.getOperand(2),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(3),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }

    // The descriptor arguments of the other flang runtime functions that act
    // on descriptors (see FlangRuntime.h).
    if (auto replay = getFlangShadowReplay(funcName)) {
      auto &DL = call.getParent()->getParent()->getParent()->getDataLayout();
      for (int i : replay->shadowArgs) {
        if (i < 0 || (unsigned)i >= call.arg_size() ||
            !call.getOperand(i)->getType()->isPointerTy())
          continue;
        // The second argument of PointerAssociateScalar is a data address.
        if (i == 1 && funcName == "_FortranAPointerAssociateScalar")
          continue;
        updateAnalysis(call.getOperand(i),
                       fortranDescriptorTree(call.getOperand(i), DL), &call);
      }
      return;
    }

    // CHARACTER arguments of the LLVM flang I/O runtime (see
    // flang/Runtime/io-api.h): a pointer followed by its length, for internal
    // units, formats, file names, specifier values and ASCII items. The
    // memory they point to holds characters, i.e. integers.
    if (startsWith(funcName, "_FortranAio")) {
      SmallVector<unsigned, 2> charArgs;
      StringRef io = funcName.substr(strlen("_FortranAio"));
      if (io == "BeginInternalListOutput" || io == "BeginInternalListInput" ||
          io == "BeginExternalFormattedOutput" ||
          io == "BeginExternalFormattedInput" || io == "BeginInquireFile")
        charArgs = {0};
      else if (io == "BeginInternalFormattedOutput" ||
               io == "BeginInternalFormattedInput")
        charArgs = {0, 2};
      else if (io == "OutputAscii" || io == "InputAscii" ||
               io == "OutputCharacter" || io == "InputCharacter" ||
               (startsWith(io, "Set") && call.arg_size() == 3))
        charArgs = {1};
      bool known = !charArgs.empty();
      for (unsigned i : charArgs) {
        if (i + 1 >= call.arg_size() ||
            !call.getOperand(i)->getType()->isPointerTy() ||
            !call.getOperand(i + 1)->getType()->isIntegerTy()) {
          known = false;
          break;
        }
      }
      if (known) {
        // The bytes per character: OutputCharacter and InputCharacter take
        // the kind as their last argument, the others are default kind.
        uint64_t kind = 1;
        if (io == "OutputCharacter" || io == "InputCharacter") {
          auto *ckind = call.arg_size() > 3
                            ? dyn_cast<ConstantInt>(call.getOperand(3))
                            : nullptr;
          kind = ckind ? ckind->getLimitedValue() : 0;
        }
        for (unsigned i : charArgs) {
          // Only the characters are typed: a CHARACTER item may be a
          // component at the start of a derived type with other components
          // (e.g. pointers) behind it. A length or kind that is not a
          // constant types just the pointer.
          TypeTree chars;
          chars.insert({-1}, BaseType::Pointer);
          if (auto *len = dyn_cast<ConstantInt>(call.getOperand(i + 1))) {
            uint64_t n =
                std::min(len->getLimitedValue(), (uint64_t)MaxTypeOffset) *
                kind;
            for (uint64_t b = 0; b < n && b < (uint64_t)MaxTypeOffset; b++)
              chars.insert({-1, (int)b}, BaseType::Integer);
          }
          updateAnalysis(call.getOperand(i), chars, &call);
          updateAnalysis(call.getOperand(i + 1),
                         TypeTree(BaseType::Integer).Only(-1, &call), &call);
        }
        return;
      }
    }

    if (funcName == "memcpy" || funcName == "memmove") {
      // TODO have this call common mem transfer to copy data
      visitMemTransferCommon(call);
      return;
    }
    if (startsWith(funcName, "__atomic_load_") && call.arg_size() == 2 &&
        call.getArgOperand(0)->getType()->isPointerTy()) {
      if (!checkHypothesisPointerOperand(call.getArgOperand(0), &call))
        return;
      auto &DL = call.getParent()->getParent()->getParent()->getDataLayout();
      auto LoadSize = (DL.getTypeSizeInBits(call.getType()) + 7) / 8;
      updateAnalysis(call.getArgOperand(1),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      if (direction & UP) {
        auto ptr = getAnalysis(&call).PurgeAnything().ShiftIndices(
            DL, /*start*/ 0, LoadSize, /*addOffset*/ 0);
        ptr |= TypeTree(BaseType::Pointer);
        updateAnalysis(call.getArgOperand(0), ptr.Only(-1, &call), &call);
      } else {
        updateAnalysis(call.getArgOperand(0),
                       TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      }
      // The query under way starts again at a later step (deferConflict),
      // and the address may not be a pointer: see visitLoadInst
      if (interprocedural.retryPending)
        return;
      if (direction & DOWN)
        updateAnalysis(&call,
                       getAnalysis(call.getArgOperand(0)).Lookup(LoadSize, DL),
                       &call);
      return;
    }
    if (startsWith(funcName, "__atomic_store_") && call.arg_size() == 3 &&
        call.getArgOperand(0)->getType()->isPointerTy()) {
      if (!checkHypothesisPointerOperand(call.getArgOperand(0), &call))
        return;
      auto &DL = call.getParent()->getParent()->getParent()->getDataLayout();
      Value *PtrOp = call.getArgOperand(0);
      Value *ValOp = call.getArgOperand(1);
      auto StoreSize = (DL.getTypeSizeInBits(ValOp->getType()) + 7) / 8;
      updateAnalysis(call.getArgOperand(2),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      if (direction & UP) {
        auto ptr = TypeTree(BaseType::Pointer);
        auto purged = getAnalysis(ValOp)
                          .PurgeAnything()
                          .ShiftIndices(DL, /*start*/ 0, StoreSize,
                                        /*addOffset*/ 0)
                          .ReplaceMinus();
        ptr |= purged;
        updateAnalysis(PtrOp, ptr.Only(-1, &call), &call);
        // The query under way starts again at a later step (deferConflict),
        // and the address may not be a pointer: see visitLoadInst
        if (interprocedural.retryPending)
          return;
        updateAnalysis(ValOp,
                       getAnalysis(PtrOp).Lookup(StoreSize, DL, /*skipAnything*/ true),
                       &call);
      } else {
        updateAnalysis(PtrOp, TypeTree(BaseType::Pointer).Only(-1, &call),
                       &call);
      }
      return;
    }
    if (startsWith(funcName, "__atomic_exchange_") && call.arg_size() == 3 &&
        call.getArgOperand(0)->getType()->isPointerTy()) {
      if (!checkHypothesisPointerOperand(call.getArgOperand(0), &call))
        return;
      auto &DL = call.getParent()->getParent()->getParent()->getDataLayout();
      Value *PtrOp = call.getArgOperand(0);
      Value *ValOp = call.getArgOperand(1);
      auto ValSize = (DL.getTypeSizeInBits(ValOp->getType()) + 7) / 8;
      updateAnalysis(call.getArgOperand(2),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      // The query under way starts again at a later step (deferConflict),
      // and the address may not be a pointer: see visitLoadInst
      if (interprocedural.retryPending)
        return;
      if (direction & UP) {
        TypeTree ValTT = getAnalysis(ValOp).PurgeAnything();
        bool Legal = true;
        ValTT.checkedOrIn(
            getAnalysis(PtrOp).Lookup(ValSize, DL).PurgeAnything(),
            /*PointerIntSame*/ false, Legal);
        if (Legal)
          ValTT.checkedOrIn(getAnalysis(&call).PurgeAnything(),
                            /*PointerIntSame*/ false, Legal);
        if (ValOp->getType()->isIntOrIntVectorTy() &&
            (ValTT[{-1}] == BaseType::Anything ||
             ValTT[{-1}] == BaseType::Unknown) &&
            mustRemainInteger(ValOp)) {
          ValTT = TypeTree(BaseType::Integer).Only(-1, &call);
        }
        TypeTree PtrTT = ValTT.ShiftIndices(DL, 0, ValSize, 0).Only(-1, &call);
        PtrTT.insert({-1}, BaseType::Pointer);
        updateAnalysis(PtrOp, PtrTT, &call);
        updateAnalysis(ValOp, ValTT, &call);
      } else {
        updateAnalysis(PtrOp, TypeTree(BaseType::Pointer).Only(-1, &call),
                       &call);
      }
      if (interprocedural.retryPending)
        return;
      if (direction & DOWN) {
        TypeTree RetTT = getAnalysis(PtrOp).Lookup(ValSize, DL).PurgeAnything();
        bool Legal = true;
        RetTT.checkedOrIn(getAnalysis(ValOp).PurgeAnything(),
                          /*PointerIntSame*/ false, Legal);
        updateAnalysis(&call, RetTT, &call);
      }
      return;
    }
    if (startsWith(funcName, "__atomic_compare_exchange_") &&
        call.arg_size() >= 5 &&
        call.getArgOperand(0)->getType()->isPointerTy() &&
        call.getArgOperand(1)->getType()->isPointerTy()) {
      if (!checkHypothesisPointerOperand(call.getArgOperand(0), &call) ||
          !checkHypothesisPointerOperand(call.getArgOperand(1), &call))
        return;
      auto &DL = call.getParent()->getParent()->getParent()->getDataLayout();
      Value *PtrOp = call.getArgOperand(0);
      Value *ExpOp = call.getArgOperand(1);
      Value *DesOp = call.getArgOperand(2);
      auto ValSize = (DL.getTypeSizeInBits(DesOp->getType()) + 7) / 8;
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      for (unsigned i = 3; i < call.arg_size(); ++i)
        updateAnalysis(call.getArgOperand(i),
                       TypeTree(BaseType::Integer).Only(-1, &call), &call);
      // The query under way starts again at a later step (deferConflict),
      // and the address may not be a pointer: see visitLoadInst
      if (interprocedural.retryPending)
        return;
      if (direction & UP) {
        TypeTree ValTT = getAnalysis(DesOp).PurgeAnything();
        bool Legal = true;
        ValTT.checkedOrIn(
            getAnalysis(PtrOp).Lookup(ValSize, DL).PurgeAnything(),
            /*PointerIntSame*/ false, Legal);
        if (Legal)
          ValTT.checkedOrIn(
              getAnalysis(ExpOp).Lookup(ValSize, DL).PurgeAnything(),
              /*PointerIntSame*/ false, Legal);
        if (DesOp->getType()->isIntOrIntVectorTy() &&
            (ValTT[{-1}] == BaseType::Anything ||
             ValTT[{-1}] == BaseType::Unknown) &&
            mustRemainInteger(DesOp)) {
          ValTT = TypeTree(BaseType::Integer).Only(-1, &call);
        }
        TypeTree PtrTT = ValTT.ShiftIndices(DL, 0, ValSize, 0).Only(-1, &call);
        PtrTT.insert({-1}, BaseType::Pointer);
        updateAnalysis(PtrOp, PtrTT, &call);
        updateAnalysis(ExpOp, PtrTT, &call);
        updateAnalysis(DesOp, ValTT, &call);
      } else {
        updateAnalysis(PtrOp, TypeTree(BaseType::Pointer).Only(-1, &call),
                       &call);
        updateAnalysis(ExpOp, TypeTree(BaseType::Pointer).Only(-1, &call),
                       &call);
      }
      return;
    }
    if ((funcName == "__atomic_load" || funcName == "__atomic_store" ||
         funcName == "__atomic_exchange" ||
         funcName == "__atomic_compare_exchange") &&
        call.arg_size() >= 4 &&
        call.getArgOperand(0)->getType()->isIntegerTy()) {
      if (call.getType()->isIntegerTy())
        updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call),
                       &call);
      updateAnalysis(call.getArgOperand(0),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      unsigned ptrCount =
          (funcName == "__atomic_load" || funcName == "__atomic_store") ? 2 : 3;
      for (unsigned i = 1; i <= ptrCount && i < call.arg_size(); ++i) {
        if (call.getArgOperand(i)->getType()->isPointerTy() &&
            !checkHypothesisPointerOperand(call.getArgOperand(i), &call))
          return;
      }
      for (unsigned i = 1 + ptrCount; i < call.arg_size(); ++i) {
        if (call.getArgOperand(i)->getType()->isIntegerTy())
          updateAnalysis(call.getArgOperand(i),
                         TypeTree(BaseType::Integer).Only(-1, &call), &call);
      }
      if (direction & UP) {
        size_t sz = 1;
        for (auto val : fntypeinfo.knownIntegralValues(call.getArgOperand(0),
                                                       DT, intseen, SE)) {
          if (val >= 0)
            sz = max(sz, (size_t)val);
        }
        auto &dl = call.getParent()->getParent()->getParent()->getDataLayout();
        TypeTree merged;
        bool Legal = true;
        for (unsigned i = 1; i <= ptrCount && i < call.arg_size(); ++i) {
          Value *p = call.getArgOperand(i);
          if (!p->getType()->isPointerTy())
            continue;
          TypeTree sub =
              getAnalysis(p).PurgeAnything().Data0().ShiftIndices(dl, 0, sz, 0);
          merged.checkedOrIn(sub, /*PointerIntSame*/ false, Legal);
        }
        if (Legal) {
          merged.insert({}, BaseType::Pointer);
          merged = merged.Only(-1, &call);
          for (unsigned i = 1; i <= ptrCount && i < call.arg_size(); ++i) {
            Value *p = call.getArgOperand(i);
            if (p->getType()->isPointerTy())
              updateAnalysis(p, merged, &call);
          }
        }
      } else {
        for (unsigned i = 1; i <= ptrCount && i < call.arg_size(); ++i) {
          Value *p = call.getArgOperand(i);
          if (p->getType()->isPointerTy())
            updateAnalysis(p, TypeTree(BaseType::Pointer).Only(-1, &call),
                           &call);
        }
      }
      return;
    }
    if (funcName == "posix_memalign") {
      TypeTree ptrptr;
      ptrptr.insert({-1}, BaseType::Pointer);
      ptrptr.insert({-1, 0}, BaseType::Pointer);
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0), ptrptr, &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(2),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "calloc") {
      updateAnalysis(&call, TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (auto opidx = getAllocationIndexFromCall(&call)) {
      auto ptr = TypeTree(BaseType::Pointer);
      unsigned index = (size_t)*opidx;
      if (auto CI = dyn_cast<ConstantInt>(call.getOperand(index))) {
        auto &DL = call.getParent()->getParent()->getParent()->getDataLayout();
        auto LoadSize = CI->getZExtValue();
        // Only propagate mappings in range that aren't "Anything" into the
        // pointer
        ptr |= getAnalysis(&call).Lookup(LoadSize, DL);
      }
      updateAnalysis(&call, ptr.Only(-1, &call), &call);
      updateAnalysis(call.getOperand(index),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "malloc") {
      auto ptr = TypeTree(BaseType::Pointer);
      if (auto CI = dyn_cast<ConstantInt>(call.getOperand(0))) {
        auto &DL = call.getParent()->getParent()->getParent()->getDataLayout();
        auto LoadSize = CI->getZExtValue();
        // Only propagate mappings in range that aren't "Anything" into the
        // pointer
        ptr |= getAnalysis(&call).Lookup(LoadSize, DL);
      }
      updateAnalysis(&call, ptr.Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "__size_returning_new_experiment") {
      auto ptr = TypeTree(BaseType::Pointer);
      auto &DL = call.getParent()->getParent()->getParent()->getDataLayout();
      if (auto CI = dyn_cast<ConstantInt>(call.getOperand(0))) {
        auto LoadSize = CI->getZExtValue();
        // Only propagate mappings in range that aren't "Anything" into the
        // pointer
        ptr |= getAnalysis(&call).Lookup(LoadSize, DL);
      }
      ptr = ptr.Only(0, &call);
      ptr |= TypeTree(BaseType::Integer).Only(DL.getPointerSize(), &call);
      updateAnalysis(&call, ptr.Only(0, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "julia.gc_alloc_obj" || funcName == "jl_gc_alloc_typed" ||
        funcName == "ijl_gc_alloc_typed") {
      auto ptr = TypeTree(BaseType::Pointer);
      if (auto CI = dyn_cast<ConstantInt>(call.getOperand(1))) {
        auto &DL = call.getParent()->getParent()->getParent()->getDataLayout();
        auto LoadSize = CI->getZExtValue();
        // Only propagate mappings in range that aren't "Anything" into the
        // pointer
        ptr |= getAnalysis(&call).Lookup(LoadSize, DL);
      }
      updateAnalysis(&call, ptr.Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "julia.except_enter" || funcName == "ijl_excstack_state" ||
        funcName == "jl_excstack_state") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "jl_array_copy" || funcName == "ijl_array_copy" ||
        funcName == "jl_inactive_inout" ||
        funcName == "jl_genericmemory_copy_slice" ||
        funcName == "ijl_genericmemory_copy_slice") {
      if (direction & DOWN)
        updateAnalysis(&call, getAnalysis(call.getOperand(0)), &call);
      if (direction & UP)
        updateAnalysis(call.getOperand(0), getAnalysis(&call), &call);
      return;
    }

    if (isAllocationFunction(funcName, TLI)) {
      size_t Idx = 0;
      for (auto &Arg : ci->args()) {
        if (Arg.getType()->isIntegerTy()) {
          updateAnalysis(call.getOperand(Idx),
                         TypeTree(BaseType::Integer).Only(-1, &call), &call);
        }
        Idx++;
      }
      assert(ci->getReturnType()->isPointerTy());
      auto ptr = TypeTree(BaseType::Pointer);
      if (shadowHandlers.find(funcName) == shadowHandlers.end() &&
          funcName != "swift_allocObject") {
        // aligned_alloc(alignment, size) takes the size second.
        if (auto CI = dyn_cast<ConstantInt>(
                call.getOperand(funcName == "aligned_alloc" ? 1 : 0))) {
          auto &DL =
              call.getParent()->getParent()->getParent()->getDataLayout();
          auto LoadSize = CI->getZExtValue();
          // Only propagate mappings in range that aren't "Anything" into the
          // pointer
          ptr |= getAnalysis(&call).Lookup(LoadSize, DL);
        }
      }
      updateAnalysis(&call, ptr.Only(-1, &call), &call);
      return;
    }
    if (funcName == "malloc_usable_size" || funcName == "malloc_size" ||
        funcName == "_msize") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "realloc") {
      size_t sz = 1;
      for (auto val : fntypeinfo.knownIntegralValues(call.getArgOperand(1), DT,
                                                     intseen, SE)) {
        if (val >= 0) {
          sz = max(sz, (size_t)val);
        }
      }

      auto &dl = call.getParent()->getParent()->getParent()->getDataLayout();
      TypeTree res = getAnalysis(call.getArgOperand(0))
                         .PurgeAnything()
                         .Data0()
                         .ShiftIndices(dl, 0, sz, 0);
      TypeTree res2 =
          getAnalysis(&call).PurgeAnything().Data0().ShiftIndices(dl, 0, sz, 0);

      res.orIn(res2, /*PointerIntSame*/ false);
      res.insert({}, BaseType::Pointer);
      res = res.Only(-1, &call);
      if (direction & DOWN) {
        updateAnalysis(&call, res, &call);
      }
      if (direction & UP) {
        updateAnalysis(call.getOperand(0), res, &call);
      }
      return;
    }
    if (funcName == "sigaction") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(2),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "mmap") {
      updateAnalysis(&call, TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(2),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(3),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(4),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(5),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "munmap") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "pthread_mutex_lock" ||
        funcName == "pthread_mutex_trylock" ||
        funcName == "pthread_rwlock_rdlock" ||
        funcName == "pthread_rwlock_unlock" ||
        funcName == "pthread_attr_init" || funcName == "pthread_attr_destroy" ||
        funcName == "pthread_rwlock_unlock" ||
        funcName == "pthread_mutex_unlock") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      return;
    }
    if (isDeallocationFunction(funcName, TLI)) {
      bool cudaFree = isCudaDeallocationFunction(funcName);
      size_t Idx = 0;
      for (auto &Arg : ci->args()) {
        // The allocation freed by the CUDA driver API is a CUdeviceptr, an
        // integer at the LLVM level, but still a pointer.
        if (Idx == 0 && cudaFree) {
          if (!checkHypothesisPointerOperand(call.getOperand(Idx), &call))
            return;
          updateAnalysis(call.getOperand(Idx),
                         TypeTree(BaseType::Pointer).Only(-1, &call), &call);
          Idx++;
          continue;
        }
        if (Arg.getType()->isIntegerTy()) {
          updateAnalysis(call.getOperand(Idx),
                         TypeTree(BaseType::Integer).Only(-1, &call), &call);
        }
        if (Arg.getType()->isPointerTy()) {
          // Without strict aliasing the update below may be skipped (the
          // free need not post-dominate the pointer), so check explicitly
          // during a PHI hypothesis whether the freed value is a non-pointer.
          if (!checkHypothesisPointerOperand(call.getOperand(Idx), &call))
            return;
          updateAnalysis(call.getOperand(Idx),
                         TypeTree(BaseType::Pointer).Only(-1, &call), &call);
        }
        Idx++;
      }
      if (!ci->getReturnType()->isVoidTy()) {
        updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call),
                       &call);
        return;
      }
      assert(ci->getReturnType()->isVoidTy());
      return;
    }
    if (funcName == "memchr" || funcName == "memrchr") {
      updateAnalysis(&call, TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(2),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "strlen" || funcName == "wcslen") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      if (call.arg_size() >= 1)
        updateAnalysis(call.getArgOperand(0),
                       TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "strnlen") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      if (call.arg_size() >= 1)
        updateAnalysis(call.getArgOperand(0),
                       TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      if (call.arg_size() >= 2)
        updateAnalysis(call.getArgOperand(1),
                       TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "strcmp" || funcName == "strcoll" ||
        funcName == "strcasecmp" || funcName == "strspn" ||
        funcName == "strcspn") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      if (call.arg_size() >= 1)
        updateAnalysis(call.getArgOperand(0),
                       TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      if (call.arg_size() >= 2)
        updateAnalysis(call.getArgOperand(1),
                       TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "strncmp" || funcName == "strncasecmp") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      if (call.arg_size() >= 1)
        updateAnalysis(call.getArgOperand(0),
                       TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      if (call.arg_size() >= 2)
        updateAnalysis(call.getArgOperand(1),
                       TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      if (call.arg_size() >= 3)
        updateAnalysis(call.getArgOperand(2),
                       TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "strchr" || funcName == "strrchr") {
      updateAnalysis(&call, TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      if (call.arg_size() >= 1)
        updateAnalysis(call.getArgOperand(0),
                       TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      if (call.arg_size() >= 2)
        updateAnalysis(call.getArgOperand(1),
                       TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "strstr" || funcName == "strpbrk") {
      updateAnalysis(&call, TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      if (call.arg_size() >= 1)
        updateAnalysis(call.getArgOperand(0),
                       TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      if (call.arg_size() >= 2)
        updateAnalysis(call.getArgOperand(1),
                       TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "bcmp") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(2),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "getcwd") {
      updateAnalysis(&call, TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "sysconf") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "dladdr") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "__errno_location") {
      TypeTree ptrint;
      ptrint.insert({-1, -1}, BaseType::Integer);
      ptrint.insert({-1}, BaseType::Pointer);
      updateAnalysis(&call, ptrint, &call);
      return;
    }
    if (funcName == "getenv") {
      TypeTree ptrint;
      ptrint.insert({-1, -1}, BaseType::Integer);
      ptrint.insert({-1}, BaseType::Pointer);
      updateAnalysis(&call, ptrint, &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "getcwd") {
      updateAnalysis(&call, TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "mprotect") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(2),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "memcmp") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(2),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "signal") {
      updateAnalysis(&call, TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "write" || funcName == "read" || funcName == "writev" ||
        funcName == "readv") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      // FD type not going to be defined here
      // updateAnalysis(call.getOperand(0),
      // TypeTree(BaseType::Pointer).Only(-1),
      //               &call);
      updateAnalysis(call.getOperand(1),
                     TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(2),
                     TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "strtol" || funcName == "strtoul" ||
        funcName == "strtoll" || funcName == "strtoull" ||
        funcName == "__isoc23_strtol" || funcName == "__isoc23_strtoul" ||
        funcName == "__isoc23_strtoll" || funcName == "__isoc23_strtoull") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      if (call.arg_size() >= 1)
        updateAnalysis(call.getArgOperand(0),
                       TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      if (call.arg_size() >= 2)
        updateAnalysis(call.getArgOperand(1),
                       TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      if (call.arg_size() >= 3)
        updateAnalysis(call.getArgOperand(2),
                       TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "open" || funcName == "open64") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      if (call.arg_size() >= 1)
        updateAnalysis(call.getArgOperand(0),
                       TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      if (call.arg_size() >= 2)
        updateAnalysis(call.getArgOperand(1),
                       TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "close") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      if (call.arg_size() >= 1)
        updateAnalysis(call.getArgOperand(0),
                       TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "sched_getaffinity") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      if (call.arg_size() >= 1)
        updateAnalysis(call.getArgOperand(0),
                       TypeTree(BaseType::Integer).Only(-1, &call), &call);
      if (call.arg_size() >= 2)
        updateAnalysis(call.getArgOperand(1),
                       TypeTree(BaseType::Integer).Only(-1, &call), &call);
      if (call.arg_size() >= 3)
        updateAnalysis(call.getArgOperand(2),
                       TypeTree(BaseType::Pointer).Only(-1, &call), &call);
      return;
    }
    if (funcName == "gsl_sf_legendre_array_e") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
      return;
    }

    // CONSIDER(__lgamma_r_finite)

    CONSIDER2(frexp, double, double, int *)
    CONSIDER(frexpf)
    CONSIDER(frexpl)
    CONSIDER2(ldexp, double, double, int)
    CONSIDER2(modf, double, double, double *)
    CONSIDER(modff)
    CONSIDER(modfl)

    CONSIDER2(remquo, double, double, double, int *)
    CONSIDER(remquof)
    CONSIDER(remquol)

    if (isMemFreeLibMFunction(funcName)) {
#if LLVM_VERSION_MAJOR >= 14
      for (size_t i = 0; i < call.arg_size(); ++i)
#else
      for (size_t i = 0; i < call.getNumArgOperands(); ++i)
#endif
      {
        Type *T = call.getArgOperand(i)->getType();
        if (T->isFloatingPointTy()) {
          updateAnalysis(
              call.getArgOperand(i),
              TypeTree(ConcreteType(
                           call.getArgOperand(i)->getType()->getScalarType()))
                  .Only(-1, &call),
              &call);
        } else if (T->isIntegerTy()) {
          updateAnalysis(call.getArgOperand(i),
                         TypeTree(BaseType::Integer).Only(-1, &call), &call);
        } else if (auto ST = dyn_cast<StructType>(T)) {
          assert(ST->getNumElements() >= 1);
          for (size_t i = 1; i < ST->getNumElements(); ++i) {
            assert(ST->getTypeAtIndex((unsigned)0) == ST->getTypeAtIndex(i));
          }
          if (ST->getTypeAtIndex((unsigned)0)->isFloatingPointTy())
            updateAnalysis(
                call.getArgOperand(i),
                TypeTree(ConcreteType(
                             ST->getTypeAtIndex((unsigned)0)->getScalarType()))
                    .Only(-1, &call),
                &call);
          else if (ST->getTypeAtIndex((unsigned)0)->isIntegerTy()) {
            updateAnalysis(call.getArgOperand(i),
                           TypeTree(BaseType::Integer).Only(-1, &call), &call);
          } else {
            std::string str;
            raw_string_ostream ss(str);
            ss << "Unknown type for libm: " << *T << " - " << call;
            if (CustomErrorHandler) {
              CustomErrorHandler(str.c_str(), wrap(&call),
                                 ErrorType::InternalError, nullptr, nullptr,
                                 nullptr);
              return;
            }
            EmitFailure("UnknownLibmType", call.getDebugLoc(), &call, ss.str());
            return;
          }
        } else if (auto AT = dyn_cast<ArrayType>(T)) {
          assert(AT->getNumElements() >= 1);
          if (AT->getElementType()->isFloatingPointTy())
            updateAnalysis(
                call.getArgOperand(i),
                TypeTree(ConcreteType(AT->getElementType()->getScalarType()))
                    .Only(-1, &call),
                &call);
          else if (AT->getElementType()->isIntegerTy()) {
            updateAnalysis(call.getArgOperand(i),
                           TypeTree(BaseType::Integer).Only(-1, &call), &call);
          } else {
            std::string str;
            raw_string_ostream ss(str);
            ss << "Unknown type for libm: " << *T << " - " << call;
            if (CustomErrorHandler) {
              CustomErrorHandler(str.c_str(), wrap(&call),
                                 ErrorType::InternalError, nullptr, nullptr,
                                 nullptr);
              return;
            }
            EmitFailure("UnknownLibmType", call.getDebugLoc(), &call, ss.str());
            return;
          }
        } else {
          std::string str;
          raw_string_ostream ss(str);
          ss << "Unknown type for libm: " << *T << " - " << call;
          if (CustomErrorHandler) {
            CustomErrorHandler(str.c_str(), wrap(&call),
                               ErrorType::InternalError, nullptr, nullptr,
                               nullptr);
            return;
          }
          EmitFailure("UnknownLibmType", call.getDebugLoc(), &call, ss.str());
          return;
        }
      }
      Type *T = call.getType();
      if (T->isFloatingPointTy()) {
        updateAnalysis(&call,
                       TypeTree(ConcreteType(call.getType()->getScalarType()))
                           .Only(-1, &call),
                       &call);
      } else if (T->isIntegerTy()) {
        updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call),
                       &call);
      } else if (T->isVoidTy()) {
      } else if (auto ST = dyn_cast<StructType>(T)) {
        assert(ST->getNumElements() >= 1);
        TypeTree TT;
        auto &DL = call.getParent()->getParent()->getParent()->getDataLayout();
        for (size_t i = 0; i < ST->getNumElements(); ++i) {
          auto T = ST->getTypeAtIndex(i);
          ConcreteType CT(BaseType::Unknown);

          size_t Offset = getAggregateElementOffset(DL, ST, i);

          size_t nextOffset;
          if (i + 1 == ST->getNumElements())
            nextOffset = (DL.getTypeSizeInBits(ST) + 7) / 8;
          else
            nextOffset = getAggregateElementOffset(DL, ST, i + 1);

          if (T->isFloatingPointTy()) {
            CT = T;
          } else if (T->isIntegerTy()) {
            CT = BaseType::Integer;
          }
          if (CT != BaseType::Unknown) {
            TypeTree mid = TypeTree(CT).Only(-1, &call);
            TT |= mid.ShiftIndices(DL, /*init offset*/ 0,
                                   /*maxSize*/ nextOffset - Offset,
                                   /*addOffset*/ Offset);
          }
        }
        auto Size = (DL.getTypeSizeInBits(ST) + 7) / 8;
        TT.CanonicalizeInPlace(Size, DL);
        updateAnalysis(&call, TT, &call);
      } else if (auto AT = dyn_cast<ArrayType>(T)) {
        assert(AT->getNumElements() >= 1);
        if (AT->getElementType()->isFloatingPointTy())
          updateAnalysis(
              &call,
              TypeTree(ConcreteType(AT->getElementType()->getScalarType()))
                  .Only(-1, &call),
              &call);
        else {
          std::string str;
          raw_string_ostream ss(str);
          ss << "Unknown type for libm: " << *T << " - " << call;
          if (CustomErrorHandler) {
            CustomErrorHandler(str.c_str(), wrap(&call),
                               ErrorType::InternalError, nullptr, nullptr,
                               nullptr);
            return;
          }
          EmitFailure("UnknownLibmType", call.getDebugLoc(), &call, ss.str());
          return;
        }
      } else {
        std::string str;
        raw_string_ostream ss(str);
        ss << "Unknown type for libm: " << *T << " - " << call;
        if (CustomErrorHandler) {
          CustomErrorHandler(str.c_str(), wrap(&call), ErrorType::InternalError,
                             nullptr, nullptr, nullptr);
          return;
        }
        EmitFailure("UnknownLibmType", call.getDebugLoc(), &call, ss.str());
        return;
      }
      return;
    }
    if (funcName == "__lgamma_r_finite") {
      updateAnalysis(
          call.getArgOperand(0),
          TypeTree(ConcreteType(Type::getDoubleTy(call.getContext())))
              .Only(-1, &call),
          &call);
      updateAnalysis(call.getArgOperand(1),
                     TypeTree(BaseType::Integer).Only(0, &call).Only(-1, &call),
                     &call);
      updateAnalysis(
          &call,
          TypeTree(ConcreteType(Type::getDoubleTy(call.getContext())))
              .Only(-1, &call),
          &call);
    }
    if (funcName == "__fd_sincos_1" || funcName == "__fd_sincos_1f" ||
        funcName == "__fd_sincos_1l") {
      updateAnalysis(call.getArgOperand(0),
                     TypeTree(ConcreteType(call.getArgOperand(0)->getType()))
                         .Only(-1, &call),
                     &call);
      updateAnalysis(&call,
                     TypeTree(ConcreteType(call.getArgOperand(0)->getType()))
                         .Only(-1, &call),
                     &call);
    }
    if (funcName == "frexp" || funcName == "frexpf" || funcName == "frexpl") {

      updateAnalysis(
          &call, TypeTree(ConcreteType(call.getType())).Only(-1, &call), &call);
      updateAnalysis(call.getOperand(0),
                     TypeTree(ConcreteType(call.getType())).Only(-1, &call),
                     &call);
      TypeTree ival(BaseType::Pointer);
      size_t objSize = 1;

#if LLVM_VERSION_MAJOR < 17
      auto &DL = fntypeinfo.Function->getParent()->getDataLayout();
      objSize = DL.getTypeSizeInBits(
                    call.getOperand(1)->getType()->getPointerElementType()) /
                8;
#endif
      for (size_t i = 0; i < objSize; ++i) {
        ival.insert({(int)i}, BaseType::Integer);
      }
      updateAnalysis(call.getOperand(1), ival.Only(-1, &call), &call);
      return;
    }

    if (funcName == "__cxa_guard_acquire" || funcName == "printf" ||
        funcName == "vprintf" || funcName == "puts" || funcName == "fputc" ||
        funcName == "fprintf") {
      updateAnalysis(&call, TypeTree(BaseType::Integer).Only(-1, &call), &call);
    }

    if (dontAnalyze(funcName))
      return;

    if (!ci->empty() && !hasMetadata(ci, "enzyme_gradient") &&
        !hasMetadata(ci, "enzyme_derivative")) {
      visitIPOCall(call, *ci);
    }
  }
}

TypeTree TypeAnalyzer::getReturnAnalysis() {
  bool set = false;
  TypeTree vd;
  for (BasicBlock &BB : *fntypeinfo.Function) {
    for (auto &inst : BB) {
      if (auto ri = dyn_cast<ReturnInst>(&inst)) {
        if (auto rv = ri->getReturnValue()) {
          if (set == false) {
            set = true;
            vd = getAnalysis(rv);
            continue;
          }
          vd &= getAnalysis(rv);
          // TODO insert the selectinst anything propagation here
          // however this needs to be done simultaneously with preventing
          // anything from propagating up through the return value (if there
          // are multiple possible returns)
        }
      }
    }
  }
  if (fntypeinfo.Function->getAttributes().hasAttribute(
          AttributeList::ReturnIndex, "enzyme_type")) {
    auto attr = fntypeinfo.Function->getAttributes().getAttribute(
        AttributeList::ReturnIndex, "enzyme_type");
    auto TT = TypeTree::parse(attr.getValueAsString(),
                              fntypeinfo.Function->getContext());

    auto &dl = fntypeinfo.Function->getParent()->getDataLayout();
    for (const auto &pair : TT.getMapping()) {
      size_t chunk = 1;
      if (auto flt = pair.second.isFloat()) {
        chunk = dl.getTypeSizeInBits(flt) / 8;
      } else if (pair.second == BaseType::Pointer) {
        chunk = dl.getPointerSizeInBits() / 8;
      }

      for (size_t i = 0; i < chunk; i++) {
        auto v2(pair.first);
        v2.back() += i;
        auto found = vd.getMapping().find(v2);
        if (found == vd.getMapping().end())
          continue;
        vd.remove(v2);
      }

      vd.insert(pair.first, pair.second);
    }
  }

  return vd;
}

/// Whether every object the pointer may be based on is one a GEP index can
/// only be an offset into: not null, undef or poison, and not an integer cast
/// to a pointer, where the index would supply the address itself.
static bool isOffsetIntoObject(Value *Ptr) {
  SmallVector<const Value *, 4> Objects;
  getUnderlyingObjects(Ptr, Objects);
  if (Objects.empty())
    return false;
  for (const Value *Obj : Objects) {
    if (isa<ConstantPointerNull>(Obj) || isa<UndefValue>(Obj) ||
        isa<IntToPtrInst>(Obj))
      return false;
    if (auto CE = dyn_cast<ConstantExpr>(Obj))
      if (CE->getOpcode() == Instruction::IntToPtr)
        return false;
  }
  return true;
}

/// An aggregate that a call returns, or that an argument receives, can hold
/// an integer field that the analysis of the other side leaves as Anything:
/// the length of an empty container whose caller passes a literal 0 is one.
/// Anything absorbs every later fact, so the integer uses of the field would
/// not refine it. As for an integer return or argument, give such a field the
/// Integer type when the aggregate is only taken apart and every value taken
/// from the field must remain an integer, by the same check a value that
/// crosses a call gets.
void TypeAnalyzer::refineAggregateIntegerFields(Value *Agg, TypeTree &dt) {
  Type *T = Agg->getType();
  if (!T->isStructTy() && !T->isArrayTy())
    return;
  // A fact about the whole aggregate covers every field; leave it.
  if (dt[{-1}] != BaseType::Unknown)
    return;
  const DataLayout &DL = fntypeinfo.Function->getParent()->getDataLayout();
  // (offset, size) of each integer field taken out, and whether every value
  // taken from it must remain an integer.
  std::map<std::pair<int, int>, bool> Fields;
  for (auto U : Agg->users()) {
    auto EV = dyn_cast<ExtractValueInst>(U);
    if (!EV || EV->getAggregateOperand() != Agg)
      return;
    Type *FT = EV->getType();
    if (FT->isStructTy() || FT->isArrayTy() || FT->isVectorTy())
      return;
    if (!FT->isIntegerTy())
      continue;
    int Off = (int)getAggregateElementOffset(DL, T, EV->getIndices());
    int Size = (int)((DL.getTypeSizeInBits(FT) + 7) / 8);
    bool Returned = false;
    bool Integer =
        mustRemainInteger(EV, &Returned, /*offsetsIntoObjects*/ true) &&
        !Returned;
    auto Key = std::make_pair(Off, Size);
    auto Found = Fields.find(Key);
    if (Found == Fields.end())
      Fields[Key] = Integer;
    else
      Found->second &= Integer;
  }
  for (auto &Field : Fields) {
    if (!Field.second)
      continue;
    int Off = Field.first.first, Size = Field.first.second;
    bool Anything = true;
    for (int i = Off; i < Off + Size; ++i)
      if (dt[{i}] != BaseType::Anything) {
        Anything = false;
        break;
      }
    if (!Anything)
      continue;
    for (int i = Off; i < Off + Size; ++i) {
      dt.remove({i});
      dt.insert({i}, BaseType::Integer);
    }
  }
}

/// Whether no path through BB returns from its function, so that the type
/// analysis of that function skips BB. BB may belong to a callee, whose
/// arguments mustRemainInteger follows.
bool TypeAnalyzer::cannotReturn(BasicBlock *BB) {
  Function *F = BB->getParent();
  if (F == fntypeinfo.Function)
    return notForAnalysis.count(BB);
  auto found = calleeNotForAnalysis.find(F);
  if (found == calleeNotForAnalysis.end())
    found =
        calleeNotForAnalysis.emplace(F, getGuaranteedUnreachable(F)).first;
  return found->second.count(BB);
}

/// Helper function that calculates whether a given value must only be
/// an integer and cannot be cast/stored to be used as a ptr/integer.
/// With offsetsIntoObjects, which the checks of a value that crosses a call
/// pass, the index of a GEP without inbounds also counts as an integer use
/// when the GEP's base is an object (isOffsetIntoObject).
bool TypeAnalyzer::mustRemainInteger(Value *val, bool *returned,
                                     bool offsetsIntoObjects) {
  std::map<Value *, std::pair<bool, bool>> &seen =
      offsetsIntoObjects ? mriseenOffsets : mriseen;
  const DataLayout &DL = fntypeinfo.Function->getParent()->getDataLayout();
  if (seen.find(val) != seen.end()) {
    if (returned)
      *returned |= seen[val].second;
    return seen[val].first;
  }
  seen[val] = std::make_pair(true, false);
  for (auto u : val->users()) {
    // Match the type-analysis worklist. Passing an integer to an error
    // handler on a path that cannot return does not make it escape on
    // any path we analyze.
    if (auto *I = dyn_cast<Instruction>(u))
      if (cannotReturn(I->getParent()))
        continue;
    if (auto SI = dyn_cast<StoreInst>(u)) {
      if (parseTBAA(*SI, DL, MST).Inner0().isIntegral())
        continue;
      seen[val].first = false;
      continue;
    }
    // The value of an integer, not its bits.
    if (isa<SIToFPInst>(u) || isa<UIToFPInst>(u))
      continue;
    if (isa<CastInst>(u)) {
      if (!u->getType()->isIntOrIntVectorTy()) {
        seen[val].first = false;
        continue;
      } else if (!mustRemainInteger(u, returned, offsetsIntoObjects)) {
        seen[val].first = false;
        seen[val].second |= seen[u].second;
        continue;
      } else
        continue;
    }
    if (isa<BinaryOperator>(u) || isa<IntrinsicInst>(u) || isa<PHINode>(u) ||
#if LLVM_VERSION_MAJOR <= 17
        isa<UDivOperator>(u) || isa<SDivOperator>(u) ||
#endif
        isa<LShrOperator>(u) || isa<AShrOperator>(u) || isa<AddOperator>(u) ||
        isa<MulOperator>(u) || isa<ShlOperator>(u)) {
      if (!mustRemainInteger(u, returned, offsetsIntoObjects)) {
        seen[val].first = false;
        seen[val].second |= seen[u].second;
      }
      continue;
    }
    if (auto SI = dyn_cast<SelectInst>(u)) {
      if (SI->getTrueValue() != val && SI->getFalseValue() != val)
        continue;
      if (!mustRemainInteger(u, returned, offsetsIntoObjects)) {
        seen[val].first = false;
        seen[val].second |= seen[u].second;
      }
      continue;
    }
    // A tape insertion preserves the integer role of a saved address index.
    // Check all other uses as usual, including any reinterpretation.
    if (auto *iv = dyn_cast<InsertValueInst>(u)) {
      auto *inst = dyn_cast<Instruction>(val);
      if (inst && iv->getInsertedValueOperand() == inst &&
          inst->getMetadata("enzyme_taped_index"))
        continue;
    }
    // An index of a GEP is an offset from its base, whose provenance the
    // result keeps. Without inbounds the base must be an object, not null or
    // an integer cast to a pointer, for the index to be no address itself;
    // LLVM drops inbounds when it hoists the data - 1 of a 1-based read.
    if (auto gep = dyn_cast<GetElementPtrInst>(u)) {
      if (gep->getPointerOperand() != val &&
          (gep->isInBounds() ||
           isProvablyNonNullObject(gep->getPointerOperand(), gep->getFunction()) ||
           (offsetsIntoObjects &&
            isOffsetIntoObject(gep->getPointerOperand())))) {
        continue;
      }
    }
    if (returned && isa<ReturnInst>(u)) {
      *returned = true;
      seen[val].second = true;
      continue;
    }
    if (auto CI = dyn_cast<CallBase>(u)) {
      if (auto F = CI->getCalledFunction()) {
        if (!F->empty()) {
          int argnum = 0;
          bool subreturned = false;
          for (auto &arg : F->args()) {
            if (CI->getArgOperand(argnum) == val &&
                !mustRemainInteger(&arg, &subreturned, offsetsIntoObjects)) {
              seen[val].first = false;
              seen[val].second |= seen[&arg].second;
              continue;
            }
            ++argnum;
          }
          if (subreturned &&
              !mustRemainInteger(CI, returned, offsetsIntoObjects)) {
            seen[val].first = false;
            seen[val].second |= seen[CI].second;
            continue;
          }
          continue;
        }
      }
    }
    if (isa<CmpInst>(u))
      continue;
    seen[val].first = false;
    seen[val].second = true;
  }
  if (returned && seen[val].second)
    *returned = true;
  return seen[val].first;
}

FnTypeInfo TypeAnalyzer::getCallInfo(CallBase &call, Function &fn) {
  FnTypeInfo typeInfo(&fn);

  size_t argnum = 0;
  for (auto &arg : fn.args()) {
    if (argnum >= call.arg_size()) {
      typeInfo.Arguments.insert(
          std::pair<Argument *, TypeTree>(&arg, TypeTree()));
      std::set<int64_t> bounded;
      typeInfo.KnownValues.insert(
          std::pair<Argument *, std::set<int64_t>>(&arg, bounded));
      ++argnum;
      continue;
    }
    const TypeTree &callerTree = getAnalysis(call.getArgOperand(argnum));
    // The frontend may declare that the callee reaches only the first N bytes
    // behind a pointer parameter (Julia: an immutable passed by reference).
    // What the caller knows past them describes other objects, such as the
    // next element of the tuple the pointer points into. Kept, it would make
    // the call into each element of a large record its own analysis and its
    // own derivative of the same callee.
    int64_t pointeeSize = -1;
    if (arg.getType()->isPointerTy() &&
        fn.getAttributes().hasParamAttr(argnum, "enzyme_pointee_size") &&
        fn.getAttributes()
            .getParamAttr(argnum, "enzyme_pointee_size")
            .getValueAsString()
            .getAsInteger(10, pointeeSize))
      pointeeSize = -1;
    TypeTree dt = (pointeeSize >= 0 &&
                   pointeeSize <= std::numeric_limits<int>::max())
                      ? callerTree.PointeeBelow((int)pointeeSize)
                      : callerTree;
    if (arg.getType()->isIntOrIntVectorTy() &&
        dt.Inner0() == BaseType::Anything) {
      if (mustRemainInteger(&arg, nullptr, /*offsetsIntoObjects*/ true)) {
        dt = TypeTree(BaseType::Integer).Only(-1, &call);
      }
    }
    refineAggregateIntegerFields(&arg, dt);
    typeInfo.Arguments.insert(std::pair<Argument *, TypeTree>(&arg, dt));
    std::set<int64_t> bounded;
    for (auto v : fntypeinfo.knownIntegralValues(call.getArgOperand(argnum), DT,
                                                 intseen, SE)) {
      if (abs(v) > MaxIntOffset)
        continue;
      bounded.insert(v);
    }
    typeInfo.KnownValues.insert(
        std::pair<Argument *, std::set<int64_t>>(&arg, bounded));
    ++argnum;
  }

  typeInfo.Return = getAnalysis(&call);
  return typeInfo;
}

void TypeAnalyzer::visitIPOCall(CallBase &call, Function &fn) {
#if LLVM_VERSION_MAJOR >= 14
  if (call.arg_size() != fn.getFunctionType()->getNumParams())
    return;
#else
  if (call.getNumArgOperands() != fn.getFunctionType()->getNumParams())
    return;
#endif

  assert(fntypeinfo.KnownValues.size() ==
         fntypeinfo.Function->getFunctionType()->getNumParams());

  bool hasDown = direction & DOWN;
  bool hasUp = direction & UP;

  if (hasDown) {
    if (call.getType()->isVoidTy())
      hasDown = false;
    else {
      if (getAnalysis(&call).IsFullyDetermined())
        hasDown = false;
    }
  }
  if (hasUp) {
    bool unknown = false;
#if LLVM_VERSION_MAJOR >= 14
    for (auto &arg : call.args())
#else
    for (auto &arg : call.arg_operands())
#endif
    {
      if (isa<ConstantData>(arg))
        continue;
      if (!getAnalysis(arg).IsFullyDetermined()) {
        unknown = true;
        break;
      }
    }
    if (!unknown)
      hasUp = false;
  }

  // Fast path where all information has already been derived
  if (!hasUp && !hasDown)
    return;

  FnTypeInfo typeInfo = getCallInfo(call, fn);
  typeInfo = preventTypeAnalysisLoops(typeInfo, call.getParent()->getParent());

  if (EnzymePrintType) {
    llvm::errs() << " starting IPO of ";
    call.print(llvm::errs(), *MST);
    llvm::errs() << "\n";
  }

  TypeResults STR = interprocedural.analyzeFunction(typeInfo);
  // The query under way starts again at a later step
  if (interprocedural.retryPending)
    return;

  if (EnzymePrintType) {
    llvm::errs() << " ending IPO of ";
    call.print(llvm::errs(), *MST);
    llvm::errs() << "\n";
  }

  if (hasUp) {
    auto a = fn.arg_begin();
#if LLVM_VERSION_MAJOR >= 14
    for (auto &arg : call.args())
#else
    for (auto &arg : call.arg_operands())
#endif
    {
      auto dt = STR.query(a);
      if (EnzymePrintType) {
        llvm::errs() << " updating ";
        arg->print(llvm::errs(), *MST);
        llvm::errs() << " = " << dt.str() << "  via IPO of ";
        call.print(llvm::errs(), *MST);
        llvm::errs() << " arg ";
        a->print(llvm::errs(), *MST);
        llvm::errs() << "\n";
      }
      updateAnalysis(arg, dt, &call);
      ++a;
    }
  }

  if (hasDown) {
    TypeTree vd = STR.getReturnAnalysis();
    if (call.getType()->isIntOrIntVectorTy() &&
        vd.Inner0() == BaseType::Anything) {
      bool returned = false;
      if (mustRemainInteger(&call, &returned, /*offsetsIntoObjects*/ true) &&
          !returned) {
        // A number packed beside the integer stays one.
        auto &DL = call.getParent()->getParent()->getParent()->getDataLayout();
        int size = (DL.getTypeSizeInBits(call.getType()) + 7) / 8;
        bool holdsNumber = false;
        for (int i = 0; i < size; ++i)
          holdsNumber |= vd[{i}].isFloat() != nullptr;
        if (!holdsNumber)
          vd = TypeTree(BaseType::Integer).Only(-1, &call);
        for (int i = 0; holdsNumber && i < size; ++i) {
          if (vd[{i}] != BaseType::Anything)
            continue;
          vd.remove({i});
          vd.insert({i}, BaseType::Integer);
        }
      }
    }
    refineAggregateIntegerFields(&call, vd);
    updateAnalysis(&call, vd, &call);
  }
}

TypeResults TypeAnalysis::analyzeFunction(const FnTypeInfo &fn) {
  // A query made while another is analysed belongs to that query and its step
  if (queryDepth != 0)
    return analyzeFunctionAtStep(fn);

  // Each step is analysed from the start under a rule fixed before it begins,
  // so its result does not depend on the order in which values are visited.
  // A query answered at a later step before is answered there again.
  unsigned step = retryStepOf(fn);
  while (true) {
    attempt = step;
    memoryRetry = attempts[step].memoryRetry;
    byByte = attempts[step].byByte;
    if (step != 0)
      std::swap(analyzedFunctions, retriedFunctions[step - 1]);
    TypeResults result = analyzeFunctionAtStep(fn);
    bool retry = retryPending;
    // The analyses the conflict stopped are incomplete; those that finished
    // before it are answers to their own queries and stay.
    if (retry)
      for (const auto &query : abandonedQueries)
        analyzedFunctions.erase(query);
    abandonedQueries.clear();
    if (step != 0)
      std::swap(analyzedFunctions, retriedFunctions[step - 1]);
    unsigned next = nextAttempt();
    attempt = 0;
    memoryRetry = 0;
    byByte = false;
    retryPending = false;
    if (!retry) {
      if (step != 0)
        retriedQueries[fn] = step;
      return result;
    }
    // deferConflict defers nothing at the last step, so this ends there
    assert(next > step);
    step = next;
  }
}

const TypeAnalysis::Attempt TypeAnalysis::attempts[numAttempts] = {
    {0, false}, {0, true}, {1, false}, {2, false}, {2, true}};

unsigned TypeAnalysis::nextAttempt() const {
  for (unsigned i = attempt + 1; i < numAttempts; ++i)
    if (tookPart || !attempts[i].byByte)
      return i;
  return 0;
}

unsigned TypeAnalysis::retryStepOf(const FnTypeInfo &fn) const {
  auto found = retriedQueries.find(fn);
  return found == retriedQueries.end() ? 0 : found->second;
}

const std::map<FnTypeInfo, std::shared_ptr<TypeAnalyzer>> &
TypeAnalysis::analysesOf(const FnTypeInfo &fn) const {
  unsigned step = retryStepOf(fn);
  return step == 0 ? analyzedFunctions : retriedFunctions[step - 1];
}

TypeResults TypeAnalysis::analyzeFunctionAtStep(const FnTypeInfo &fn) {
  assert(fn.KnownValues.size() ==
         fn.Function->getFunctionType()->getNumParams());
  assert(fn.Function);
  auto found = analyzedFunctions.find(fn);
  if (found != analyzedFunctions.end()) {
    auto &analysis = *found->second;
    if (analysis.fntypeinfo.Function != fn.Function) {
      llvm::errs() << " queryFunc: " << *fn.Function << "\n";
      llvm::errs() << " analysisFunc: " << *analysis.fntypeinfo.Function
                   << "\n";
    }
    assert(analysis.fntypeinfo.Function == fn.Function);

    return TypeResults(analysis);
  }

  if (fn.Function->empty())
    return TypeResults(nullptr);

  auto res = analyzedFunctions.emplace(fn, new TypeAnalyzer(fn, *this));
  auto &analysis = *res.first->second;

  if (EnzymePrintType) {
    llvm::errs() << "analyzing function " << fn.Function->getName();
    if (memoryRetry != 0)
      llvm::errs() << " at memory retry step " << memoryRetry;
    if (byByte)
      llvm::errs() << " byte by byte";
    llvm::errs() << "\n";
    for (auto &pair : fn.Arguments) {
      llvm::errs() << " + knowndata: ";
      pair.first->print(llvm::errs(), *analysis.MST);
      llvm::errs() << " : " << pair.second.str();
      auto found = fn.KnownValues.find(pair.first);
      if (found != fn.KnownValues.end()) {
        llvm::errs() << " - " << to_string(found->second);
      }
      llvm::errs() << "\n";
    }
    llvm::errs() << " + retdata: " << fn.Return.str() << "\n";
  }

  ++queryDepth;
  analysis.prepareArgs();
  analysis.considerTBAA();
  analysis.run();
  if (!retryPending && !analysis.Invalid)
    analysis.checkPackedNumbers();
  --queryDepth;

  // A conflict stopped this analysis before it finished: the query that
  // started it begins again at the next step (analyzeFunction).
  if (retryPending) {
    abandonedQueries.push_back(fn);
    return TypeResults(analysis);
  }

  if (analysis.fntypeinfo.Function != fn.Function) {
    llvm::errs() << " queryFunc: " << *fn.Function << "\n";
    llvm::errs() << " analysisFunc: " << *analysis.fntypeinfo.Function << "\n";
  }
  assert(analysis.fntypeinfo.Function == fn.Function);

  {
    auto &analysis = *analyzedFunctions.find(fn)->second;
    if (analysis.fntypeinfo.Function != fn.Function) {
      llvm::errs() << " queryFunc: " << *fn.Function << "\n";
      llvm::errs() << " analysisFunc: " << *analysis.fntypeinfo.Function
                   << "\n";
    }
    assert(analysis.fntypeinfo.Function == fn.Function);
  }

  // Store the steady state result (if changed) to avoid
  // a second analysis later.
  analyzedFunctions.emplace(TypeResults(analysis).getAnalyzedTypeInfo(),
                            res.first->second);

  return TypeResults(analysis);
}

TypeResults::TypeResults(TypeAnalyzer &analyzer) : analyzer(&analyzer) {}
TypeResults::TypeResults(std::nullptr_t) : analyzer(nullptr) {}

FnTypeInfo TypeResults::getAnalyzedTypeInfo() const {
  FnTypeInfo res(analyzer->fntypeinfo.Function);
  for (auto &arg : analyzer->fntypeinfo.Function->args()) {
    res.Arguments.insert(std::pair<Argument *, TypeTree>(&arg, query(&arg)));
  }
  res.Return = getReturnAnalysis();
  res.KnownValues = analyzer->fntypeinfo.KnownValues;
  return res;
}

FnTypeInfo TypeResults::getCallInfo(CallBase &CI, Function &fn) const {
  return analyzer->getCallInfo(CI, fn);
}

const TypeTree &TypeResults::query(Value *val) const {
#ifndef NDEBUG
  if (auto inst = dyn_cast<Instruction>(val)) {
    assert(inst->getParent()->getParent() == analyzer->fntypeinfo.Function);
  }
  if (auto arg = dyn_cast<Argument>(val)) {
    assert(arg->getParent() == analyzer->fntypeinfo.Function);
  }
#endif
  return analyzer->getAnalysis(val);
}

// A tape can have thousands of entries. Read-only queries can borrow its
// analyzed tree. Only an explicit type on the instruction needs local storage.
static std::optional<TypeTree> readTrueType(const TypeResults &TR, Value *Val) {
  auto *I = dyn_cast<Instruction>(Val);
  if (!I)
    return std::nullopt;
  auto *MD = hasMetadata(I, "enzyme_truetype");
  if (!MD || !Val->getType()->isSized())
    return std::nullopt;
  const auto &DL = TR.getFunction()->getParent()->getDataLayout();
  size_t Size = (DL.getTypeSizeInBits(Val->getType()) + 7) / 8;
  return TypeTree::fromTrueTypeMD(MD, Size, DL);
}

TypeTree TypeResults::queryOrTrueType(Value *val) const {
  if (auto MetadataType = readTrueType(*this, val))
    return std::move(*MetadataType);
  return query(val);
}

// Returns last non-padding/alignment location of the corresponding subtype T.
size_t skippedBytes(SmallSet<size_t, 8> &offs, Type *T, const DataLayout &DL,
                    size_t offset = 0) {
  auto ST = dyn_cast<StructType>(T);
  if (!ST)
    return (DL.getTypeSizeInBits(T) + 7) / 8;

  auto SL = DL.getStructLayout(ST);
  size_t prevOff = 0;
  for (size_t idx = 0; idx < ST->getNumElements(); idx++) {
    auto off = SL->getElementOffset(idx);
    if (off > prevOff)
      for (size_t i = prevOff; i < off; i++)
        offs.insert(offset + i);
    size_t subSize = skippedBytes(offs, ST->getElementType(idx), DL, prevOff);
    prevOff = off + subSize;
  }
  return prevOff;
}

bool TypeResults::allFloat(Value *val) const {
  assert(val);
  assert(val->getType());
  auto MetadataType = readTrueType(*this, val);
  const TypeTree &q = MetadataType ? *MetadataType : query(val);
  auto dt = q[{-1}];
  if (dt != BaseType::Anything && dt != BaseType::Unknown)
    return dt.isFloat();

  if (!val->getType()->isSized())
    return false;
  auto &dl = analyzer->fntypeinfo.Function->getParent()->getDataLayout();
  SmallSet<size_t, 8> offs;
  size_t ObjSize = skippedBytes(offs, val->getType(), dl);

  for (size_t i = 0; i < ObjSize;) {
    dt = q[{(int)i}];
    if (auto FT = dt.isFloat()) {
      i += (dl.getTypeSizeInBits(FT) + 7) / 8;
      continue;
    }
    if (offs.count(i)) {
      i++;
      continue;
    }
    return false;
  }
  return true;
}

bool TypeResults::anyFloat(Value *val, bool anythingIsFloat) const {
  assert(val);
  assert(val->getType());
  auto MetadataType = readTrueType(*this, val);
  const TypeTree &q = MetadataType ? *MetadataType : query(val);
  auto dt = q[{-1}];
  if (!anythingIsFloat && dt == BaseType::Anything)
    return false;
  if (dt != BaseType::Anything && dt != BaseType::Unknown)
    return dt.isFloat();

  if (!val->getType()->isSized())
    return false;
  auto &dl = analyzer->fntypeinfo.Function->getParent()->getDataLayout();
  SmallSet<size_t, 8> offs;
  size_t ObjSize = skippedBytes(offs, val->getType(), dl);

  for (size_t i = 0; i < ObjSize;) {
    dt = q[{(int)i}];
    if (dt == BaseType::Integer) {
      i++;
      continue;
    }
    if (!anythingIsFloat && dt == BaseType::Anything) {
      i++;
      continue;
    }
    if (dt == BaseType::Pointer) {
      i += dl.getPointerSize(0);
      continue;
    }
    if (offs.count(i)) {
      i++;
      continue;
    }
    return true;
  }
  return false;
}

bool TypeResults::anyFloat(StoreInst *SI, bool anythingIsFloat) const {
  assert(SI && "StoreInst must not be null");
  auto *sval = SI->getValueOperand();
  if (auto *MD = hasMetadata(SI, "enzyme_truetype")) {
    auto &dl = analyzer->fntypeinfo.Function->getParent()->getDataLayout();
    size_t size = (dl.getTypeSizeInBits(sval->getType()) + 7) / 8;
    return TypeTree::fromTrueTypeMD(MD, size, dl)
        .anyFloat(sval, dl, anythingIsFloat);
  }
  return anyFloat(sval, anythingIsFloat);
}

// Whether the part of type `T` at `offset` of a value of type tree `q` may hold
// a pointer. What is of unknown type may, unless it is a floating-point part of
// an aggregate.
static bool anyPointerAt(const TypeTree &q, Type *T, size_t offset,
                         const DataLayout &DL, bool inAggregate = false) {
  if (auto ST = dyn_cast<StructType>(T)) {
    auto SL = DL.getStructLayout(ST);
    for (unsigned i = 0; i < ST->getNumElements(); i++)
      if (anyPointerAt(q, ST->getElementType(i),
                       offset + (size_t)SL->getElementOffset(i), DL, true))
        return true;
    return false;
  }
  if (auto AT = dyn_cast<ArrayType>(T)) {
    size_t size = DL.getTypeAllocSize(AT->getElementType());
    for (size_t i = 0; i < AT->getNumElements(); i++)
      if (anyPointerAt(q, AT->getElementType(), offset + i * size, DL, true))
        return true;
    return false;
  }

  bool isNumber = inAggregate && T->isFPOrFPVectorTy();
  size_t end = offset + (DL.getTypeSizeInBits(T) + 7) / 8;
  for (size_t i = offset; i < end;) {
    auto dt = q[{(int)i}];
    if (auto FT = dt.isFloat()) {
      i += (DL.getTypeSizeInBits(FT) + 7) / 8;
      continue;
    }
    if (dt == BaseType::Integer || (isNumber && dt != BaseType::Pointer)) {
      i++;
      continue;
    }
    return true;
  }
  return false;
}

bool TypeResults::anyPointer(Value *val) const {
  assert(val);
  assert(val->getType());
  auto MetadataType = readTrueType(*this, val);
  const TypeTree &q = MetadataType ? *MetadataType : query(val);
  auto dt = q[{-1}];
  if (dt != BaseType::Anything && dt != BaseType::Unknown)
    return dt == BaseType::Pointer;
  if (!val->getType()->isSized())
    return false;

  auto &dl = analyzer->fntypeinfo.Function->getParent()->getDataLayout();
  return anyPointerAt(q, val->getType(), 0, dl);
}

void TypeResults::dump(llvm::raw_ostream &ss) const { analyzer->dump(ss); }

ConcreteType TypeResults::intType(size_t num, Value *val, llvm::Instruction *I,
                                  GradientUtils *gutils,
                                  llvm::IRBuilder<> *BuilderIfShouldErr,
                                  bool pointerIntSame) const {
  assert(val);
  assert(val->getType());
  auto MetadataType = readTrueType(*this, val);
  const TypeTree &q = MetadataType ? *MetadataType : query(val);
  auto dt = q[{0}];
  /*
  size_t ObjSize = 1;
  if (val->getType()->isSized())
    ObjSize = (fn.Function->getParent()->getDataLayout().getTypeSizeInBits(
        val->getType()) +7) / 8;
  */
  dt.orIn(q[{-1}], pointerIntSame);
  for (size_t i = 1; i < num; ++i) {
    dt.orIn(q[{(int)i}], pointerIntSame);
  }

  if (BuilderIfShouldErr && (!dt.isKnown() || dt == BaseType::Anything)) {
    std::string str;
    raw_string_ostream ss(str);
    ss << "Cannot deduce type of integer " << *val << "\n  within " << *I
       << "\n  num:" << num << " q:" << q.str() << " \n";

    EmitNoTypeError(str, *I, nullptr, *BuilderIfShouldErr);
  }
  return dt;
}

Type *TypeResults::addingType(size_t num, Value *val, size_t start) const {
  assert(val);
  assert(val->getType());
  auto MetadataType = readTrueType(*this, val);
  const TypeTree &q = MetadataType ? *MetadataType : query(val);
  Type *ty = q[{-1}].isFloat();
  for (size_t i = start; i < num && !ty; ++i)
    ty = q[{(int)i}].isFloat();
  return ty;
}

SmallVector<std::pair<size_t, Type *>, 2>
TypeResults::numbersIn(Value *val, size_t start, size_t end) const {
  auto MetadataType = readTrueType(*this, val);
  const TypeTree &q = MetadataType ? *MetadataType : query(val);
  auto &DL = getFunction()->getParent()->getDataLayout();
  SmallVector<std::pair<size_t, Type *>, 2> numbers;
  // No number is larger than 16 bytes, so none lies across a multiple of 16.
  for (size_t i = start / 16 * 16; i < end;) {
    size_t next = i + 1;
    if (auto FT = q[{(int)i}].isFloat()) {
      next = i + (DL.getTypeSizeInBits(FT) + 7) / 8;
      // Where another number starts before this one ends, only the first bytes
      // of this one are here. The type of a number may also be known for each
      // of its bytes. Those are no other numbers.
      size_t inner = i + 1;
      for (Type *before = FT; inner < next; ++inner) {
        Type *here = q[{(int)inner}].isFloat();
        if (here && here != before)
          break;
        before = here;
      }
      if (inner == next && next > start)
        numbers.emplace_back(i, FT);
      next = inner;
    }
    i = next;
  }
  return numbers;
}

ConcreteType TypeResults::firstPointer(size_t num, Value *val, Instruction *I,
                                       GradientUtils *gutils,
                                       llvm::IRBuilder<> *BuilderIfShouldErr,
                                       bool pointerIntSame) const {
  assert(val);
  assert(val->getType());
  auto q = query(val).Data0();
  if (!(val->getType()->isPointerTy() || q[{}] == BaseType::Pointer)) {
    llvm::errs() << *analyzer->fntypeinfo.Function << "\n";
    dump();
    llvm::errs() << "val: " << *val << "\n";
  }
  assert(val->getType()->isPointerTy() || q[{}] == BaseType::Pointer);

  auto dt = q[{-1}];
  for (size_t i = 0; i < num; ++i) {
    bool Legal = true;
    dt.checkedOrIn(q[{(int)i}], pointerIntSame, Legal);
    if (!Legal) {
      std::string str;
      raw_string_ostream ss(str);
      ss << "Illegal firstPointer, num: " << num << " q: " << q.str() << "\n";
      ss << " at " << *val << " from " << *I << "\n";
      if (CustomErrorHandler) {
        CustomErrorHandler(str.c_str(), wrap(I), ErrorType::IllegalFirstPointer,
                           &analyzer, nullptr, nullptr);
      }
      llvm::errs() << ss.str() << "\n";
      llvm_unreachable("Illegal firstPointer");
    }
  }

  if (BuilderIfShouldErr && (!dt.isKnown() || dt == BaseType::Anything)) {
    std::string str;
    raw_string_ostream ss(str);
    ss << "Cannot deduce type of integer " << *val << "\n  within " << *I
       << "\n  num:" << num << " q:" << q.str() << " \n";

    EmitNoTypeError(str, *I, gutils, *BuilderIfShouldErr);
  }
  return dt;
}

TypeTree defaultTypeTreeForLLVM(llvm::Type *ET, llvm::Instruction *I,
                                bool intIsPointer) {
  if (ET->isIntOrIntVectorTy()) {
    if (intIsPointer)
      return TypeTree(BaseType::Pointer).Only(-1, I);
    else
      return TypeTree(BaseType::Integer).Only(-1, I);
  }
  if (ET->isFPOrFPVectorTy()) {
    return TypeTree(ConcreteType(ET->getScalarType())).Only(-1, I);
  }
  if (ET->isPointerTy()) {
    return TypeTree(BaseType::Pointer).Only(-1, I);
  }
  if (auto ST = dyn_cast<StructType>(ET)) {
    auto &DL = I->getParent()->getParent()->getParent()->getDataLayout();

    TypeTree Out;

    for (size_t i = 0; i < ST->getNumElements(); i++) {
      auto SubT =
          defaultTypeTreeForLLVM(ST->getElementType(i), I, intIsPointer);
      auto size = (DL.getTypeSizeInBits(ST->getElementType(i)) + 7) / 8;
      int Off = (int)getAggregateElementOffset(DL, ST, i);
      Out |= SubT.ShiftIndices(DL, 0, size, Off);
    }
    return Out;
  }
  if (auto AT = dyn_cast<ArrayType>(ET)) {
    auto SubT = defaultTypeTreeForLLVM(AT->getElementType(), I, intIsPointer);
    auto &DL = I->getParent()->getParent()->getParent()->getDataLayout();

    TypeTree Out;
    for (size_t i = 0; i < AT->getNumElements(); i++) {
      int Off = (int)getAggregateElementOffset(DL, AT, i);
      auto size = (DL.getTypeSizeInBits(AT->getElementType()) + 7) / 8;
      Out |= SubT.ShiftIndices(DL, 0, size, Off);
    }
    return Out;
  }
  if (auto AT = dyn_cast<VectorType>(ET)) {
#if LLVM_VERSION_MAJOR >= 12
    assert(!AT->getElementCount().isScalable());
    size_t numElems = AT->getElementCount().getKnownMinValue();
#else
    size_t numElems = AT->getNumElements();
#endif
    auto SubT = defaultTypeTreeForLLVM(AT->getElementType(), I, intIsPointer);
    auto &DL = I->getParent()->getParent()->getParent()->getDataLayout();

    TypeTree Out;
    for (size_t i = 0; i < numElems; i++) {
      int Off = (int)getAggregateElementOffset(DL, AT, i);
      auto size = (DL.getTypeSizeInBits(AT->getElementType()) + 7) / 8;
      Out |= SubT.ShiftIndices(DL, 0, size, Off);
    }
    return Out;
  }
  // Unhandled/unknown Type
  std::string str;
  raw_string_ostream ss(str);
  ss << "Error Unknown Type: " << *ET;
  if (CustomErrorHandler) {
    CustomErrorHandler(str.c_str(), wrap(I), ErrorType::InternalError, nullptr,
                       nullptr, nullptr);
    return TypeTree();
  }
  if (I) {
    EmitFailure("UnknownType", I->getDebugLoc(), I, ss.str());
    return TypeTree();
  }
  llvm::report_fatal_error(llvm::StringRef(str), /*gen_crash_diag=*/false);
}

Function *TypeResults::getFunction() const {
  return analyzer->fntypeinfo.Function;
}

TypeTree TypeResults::getReturnAnalysis() const {
  return analyzer->getReturnAnalysis();
}

std::set<int64_t> TypeResults::knownIntegralValues(Value *val) const {
  return analyzer->knownIntegralValues(val);
}

std::set<int64_t> TypeAnalyzer::knownIntegralValues(Value *val) {
  return fntypeinfo.knownIntegralValues(val, DT, intseen, SE);
}

void TypeAnalysis::clear() {
  analyzedFunctions.clear();
  for (auto &analyses : retriedFunctions)
    analyses.clear();
  retriedQueries.clear();
  abandonedQueries.clear();
  attempt = 0;
  memoryRetry = 0;
  byByte = false;
  tookPart = false;
  retryPending = false;
  pointeeNamingTBAA.clear();
}

FnTypeInfo preventTypeAnalysisLoops(const FnTypeInfo &oldTypeInfo_,
                                    llvm::Function *todiff) {
  FnTypeInfo oldTypeInfo = oldTypeInfo_;
  for (auto &pair : oldTypeInfo.KnownValues) {
    if (pair.second.size() != 0) {
      bool recursiveUse = false;
      std::set<std::pair<Value *, Value *>> seen;
      SetVector<std::pair<Value *, Value *>> todo;
      for (auto user : pair.first->users())
        todo.insert(std::make_pair(user, pair.first));
      while (todo.size()) {
        auto spair = todo.pop_back_val();
        if (seen.count(spair))
          continue;
        seen.insert(spair);
        auto [v, prev] = spair;
        if (isa<BinaryOperator>(v) || isa<PHINode>(v) || isa<Argument>(v)) {
          for (auto user : v->users())
            todo.insert(std::make_pair(user, v));
          continue;
        }
        if (auto ci = dyn_cast<CallBase>(v)) {
          if (ci->getCalledFunction() == todiff &&
              ci->getArgOperand(pair.first->getArgNo()) == prev) {
            if (prev == pair.first)
              continue;
            recursiveUse = true;
            break;
          }
        }
      }
      if (recursiveUse) {
        pair.second.clear();
      }
    }
  }
  return oldTypeInfo;
}
