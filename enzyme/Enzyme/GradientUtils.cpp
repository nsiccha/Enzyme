//===- GradientUtils.cpp - Helper class and utilities for AD     ---------===//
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
// This file define two helper classes GradientUtils and subclass
// DiffeGradientUtils. These classes contain utilities for managing the cache,
// recomputing statements, and in the case of DiffeGradientUtils, managing
// adjoint values and shadow pointers.
//
//===----------------------------------------------------------------------===//

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "GradientUtils.h"
#include "MustExitScalarEvolution.h"
#include "PoolAllocations.h"
#include "Utils.h"
#include "VTableShadows.h"

#include "DifferentialUseAnalysis.h"
#include "FunctionUtils.h"
#include "LibraryFuncs.h"
#include "TypeAnalysis/TBAA.h"

#include "llvm/Analysis/IVDescriptors.h"
#include "llvm/Analysis/VectorUtils.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Value.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DepthFirstIterator.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"

#include "llvm/Support/AMDGPUMetadata.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/GenericDomTreeConstruction.h"
#include "llvm/Support/SaveAndRestore.h"
#include "llvm/Support/TimeProfiler.h"
#if __has_include("llvm/Transforms/Utils/MetadataUtils.h")
#include "llvm/Transforms/Utils/MetadataUtils.h"
#endif

#if LLVM_VERSION_MAJOR >= 14
#define addAttribute addAttributeAtIndex
#define hasAttribute hasAttributeAtIndex
#endif

using namespace llvm;

StringMap<std::function<Value *(IRBuilder<> &, CallInst *, ArrayRef<Value *>,
                                GradientUtils *)>>
    shadowHandlers;
StringMap<std::function<CallInst *(IRBuilder<> &, Value *)>> shadowErasers;

StringMap<
    std::pair<std::function<bool(IRBuilder<> &, CallInst *, GradientUtils &,
                                 Value *&, Value *&, Value *&)>,
              std::function<void(IRBuilder<> &, CallInst *,
                                 DiffeGradientUtils &, Value *)>>>
    customCallHandlers;

StringMap<std::function<bool(IRBuilder<> &, CallInst *, GradientUtils &,
                             Value *&, Value *&)>>
    customFwdCallHandlers;

extern "C" {
llvm::cl::opt<bool>
    EnzymeNewCache("enzyme-new-cache", cl::init(true), cl::Hidden,
                   cl::desc("Use new cache decision algorithm"));

llvm::cl::opt<bool> EnzymeMinCutCache("enzyme-mincut-cache", cl::init(true),
                                      cl::Hidden,
                                      cl::desc("Use Enzyme Mincut algorithm"));

llvm::cl::opt<bool> EnzymeLoopInvariantCache(
    "enzyme-loop-invariant-cache", cl::init(true), cl::Hidden,
    cl::desc("Attempt to hoist cache outside of loop"));

llvm::cl::opt<bool> EnzymeRecomputeBranchPredicates(
    "enzyme-recompute-branch-predicates", cl::init(true), cl::Hidden,
    cl::desc("Decide which edge into a merge the forward pass took from "
             "recomputed branch conditions rather than a cache"));

llvm::cl::opt<bool> EnzymeReverseLoopEntryRecompute(
    "enzyme-reverse-loop-entry-recompute", cl::init(true), cl::Hidden,
    cl::desc("Recompute a value defined outside a loop once per entry of that "
             "loop's reverse, rather than at each use inside it"));

llvm::cl::opt<bool> EnzymeReverseLoopEntryMerges(
    "enzyme-reverse-loop-entry-merges", cl::init(true), cl::Hidden,
    cl::desc("With enzyme-reverse-loop-entry-recompute, also compute a merge of "
             "branches once per entry of a loop's reverse"));

llvm::cl::opt<bool> EnzymeSelectStrongZero(
    "enzyme-select-strong-zero", cl::init(true), cl::Hidden,
    cl::desc("Protect zero adjoints from singular arithmetic in reverse for "
             "values used only conditionally or through select arms"));

llvm::cl::opt<bool> EnzymeInactiveDynamic(
    "enzyme-inactive-dynamic", cl::init(true), cl::Hidden,
    cl::desc("Force wholy inactive dynamic loops to have 0 iter reverse pass"));

llvm::cl::opt<bool>
    EnzymeSharedForward("enzyme-shared-forward", cl::init(false), cl::Hidden,
                        cl::desc("Forward Shared Memory from definitions"));

llvm::cl::opt<bool>
    EnzymeRegisterReduce("enzyme-register-reduce", cl::init(false), cl::Hidden,
                         cl::desc("Reduce the amount of register reduce"));
llvm::cl::opt<bool>
    EnzymeSpeculatePHIs("enzyme-speculate-phis", cl::init(false), cl::Hidden,
                        cl::desc("Speculatively execute phi computations"));
llvm::cl::opt<bool> EnzymeFreeInternalAllocations(
    "enzyme-free-internal-allocations", cl::init(true), cl::Hidden,
    cl::desc("Always free internal allocations (disable if allocation needs "
             "access outside)"));

llvm::cl::opt<unsigned> EnzymeMaxTapeFieldsByValue(
    "enzyme-max-tape-fields-by-value", cl::init(16), cl::Hidden,
    cl::desc("Tapes of subcalls with more scalar fields than this are passed "
             "to the reverse pass by pointer instead of being loaded into "
             "SSA in the caller"));

llvm::cl::opt<bool>
    EnzymeRematerialize("enzyme-rematerialize", cl::init(true), cl::Hidden,
                        cl::desc("Rematerialize allocations/shadows in the "
                                 "reverse rather than caching"));

llvm::cl::opt<bool>
    EnzymeVectorSplitPhi("enzyme-vector-split-phi", cl::init(true), cl::Hidden,
                         cl::desc("Split phis according to vector size"));

llvm::cl::opt<bool>
    EnzymePrintDiffUse("enzyme-print-diffuse", cl::init(false), cl::Hidden,
                       cl::desc("Print differential use analysis"));
}

SmallVector<unsigned int, 9> MD_ToCopy = {
    LLVMContext::MD_dbg,
    LLVMContext::MD_tbaa,
    LLVMContext::MD_tbaa_struct,
    LLVMContext::MD_range,
    LLVMContext::MD_nonnull,
    LLVMContext::MD_dereferenceable,
    LLVMContext::MD_dereferenceable_or_null};

static bool isPotentialLastLoopValue(llvm::Value *val,
                                     const llvm::BasicBlock *loc,
                                     const llvm::LoopInfo &LI) {
  if (llvm::Instruction *inst = llvm::dyn_cast<llvm::Instruction>(val)) {
    const llvm::Loop *InstLoop = LI.getLoopFor(inst->getParent());
    if (InstLoop == nullptr) {
      return false;
    }
    for (const llvm::Loop *L = LI.getLoopFor(loc); L; L = L->getParentLoop()) {
      if (L == InstLoop)
        return false;
    }
    return true;
  }
  return false;
}

GradientUtils::GradientUtils(
    EnzymeLogic &Logic, Function *newFunc_, Function *oldFunc_,
    TargetLibraryInfo &TLI_, TypeAnalysis &TA_, TypeResults TR_,
    ValueToValueMapTy &invertedPointers_,
    const SmallPtrSetImpl<Value *> &constantvalues_,
    const SmallPtrSetImpl<Value *> &activevals_, DIFFE_TYPE ReturnActivity,
    bool shadowReturnUsed_, ArrayRef<DIFFE_TYPE> ArgDiffeTypes_,
    llvm::ValueMap<const llvm::Value *, AssertingReplacingVH> &originalToNewFn_,
    DerivativeMode mode, bool runtimeActivity, bool strongZero, unsigned width,
    bool omp)
    : CacheUtility(TLI_, newFunc_), Logic(Logic), mode(mode), oldFunc(oldFunc_),
      invertedPointers(),
      OrigDT(oldFunc_->empty()
                 ? ((DominatorTree *)nullptr)
                 : &Logic.PPC.FAM.getResult<llvm::DominatorTreeAnalysis>(
                       *oldFunc_)),
      OrigPDT(oldFunc_->empty()
                  ? ((PostDominatorTree *)nullptr)
                  : &Logic.PPC.FAM.getResult<llvm::PostDominatorTreeAnalysis>(
                        *oldFunc_)),
      OrigLI(oldFunc_->empty()
                 ? ((LoopInfo *)nullptr)
                 : &Logic.PPC.FAM.getResult<llvm::LoopAnalysis>(*oldFunc_)),
      OrigSE(oldFunc_->empty()
                 ? ((ScalarEvolution *)nullptr)
                 : &Logic.PPC.FAM.getResult<llvm::ScalarEvolutionAnalysis>(
                       *oldFunc_)),
      notForAnalysis(getGuaranteedUnreachable(oldFunc_)),
      ATA(oldFunc_->empty()
              ? nullptr
              : new ActivityAnalyzer(
                    Logic.PPC, Logic.PPC.getAAResultsFromFunction(oldFunc_),
                    notForAnalysis, TLI_, constantvalues_, activevals_,
                    ReturnActivity)),
      overwritten_args_map_ptr(nullptr), unnecessaryValuesP(nullptr),
      tid(nullptr), numThreads(nullptr),
      OrigAA(oldFunc_->empty() ? ((AAResults *)nullptr)
                               : &Logic.PPC.getAAResultsFromFunction(oldFunc_)),
      TA(TA_), TR(TR_), omp(omp), runtimeActivity(runtimeActivity),
      strongZero(strongZero), width(width), shadowReturnUsed(shadowReturnUsed_),
      ArgDiffeTypes(ArgDiffeTypes_) {
  cachesAreTape = mode == DerivativeMode::ReverseModePrimal ||
                  mode == DerivativeMode::ReverseModeGradient ||
                  mode == DerivativeMode::ForwardModeSplit;
  if (oldFunc_->empty())
    return;
  if (oldFunc_->getSubprogram()) {
    assert(originalToNewFn_.hasMD());
  }

  for (BasicBlock &BB : *oldFunc) {
    for (Instruction &I : BB) {
      if (auto CI = dyn_cast<CallInst>(&I)) {
        originalCalls.push_back(CI);
      }
    }
  }

  originalToNewFn.getMDMap() = originalToNewFn_.getMDMap();

  if (oldFunc_->getSubprogram()) {
    assert(originalToNewFn.hasMD());
  }
  for (auto pair : invertedPointers_) {
    invertedPointers.insert(std::make_pair(
        (const Value *)pair.first, InvertedPointerVH(this, pair.second)));
  }
  originalToNewFn.insert(originalToNewFn_.begin(), originalToNewFn_.end());
  for (BasicBlock &oBB : *oldFunc) {
    for (Instruction &oI : oBB) {
      newToOriginalFn[originalToNewFn[&oI]] = &oI;
    }
    newToOriginalFn[originalToNewFn[&oBB]] = &oBB;
  }
  for (Argument &oArg : oldFunc->args()) {
    newToOriginalFn[originalToNewFn[&oArg]] = &oArg;
    // The derivative may read an argument that oldFunc only writes through or
    // ignores, if it hands the argument to a rule that does.
    auto nArg = dyn_cast<Argument>((Value *)originalToNewFn[&oArg]);
    if (nArg &&
        (newFunc->hasParamAttribute(nArg->getArgNo(), Attribute::WriteOnly) ||
         newFunc->hasParamAttribute(nArg->getArgNo(), Attribute::ReadNone)) &&
        Logic.PPC.RuleArgs.usesPrimal(oArg)) {
      nArg->removeAttr(Attribute::WriteOnly);
      nArg->removeAttr(Attribute::ReadNone);
    }
  }
  for (BasicBlock &BB : *newFunc) {
    originalBlocks.push_back(&BB);
  }
  tape = nullptr;
  tapeidx = 0;
  lastTapeIndex = nullptr;
  assert(originalBlocks.size() > 0);

  SmallVector<BasicBlock *, 4> ReturningBlocks;
  for (BasicBlock &BB : *oldFunc) {
    if (isa<ReturnInst>(BB.getTerminator()))
      ReturningBlocks.push_back(&BB);
  }
  for (BasicBlock &BB : *oldFunc) {
    bool legal = true;
    for (auto BRet : ReturningBlocks) {
      if (!(BRet == &BB || OrigDT->dominates(&BB, BRet))) {
        legal = false;
        break;
      }
    }
    if (legal)
      BlocksDominatingAllReturns.insert(&BB);
  }
}

// Julia (julia#60924) attaches these bundles to allocation calls to have
// late-gc-lowering zero the GC pointer fields (or a region) of the new object
// right after it is allocated. Their inputs are offsets and sizes.
static bool isJuliaAllocZeroingBundle(StringRef tag) {
  return tag == "julia.gc_alloc_ptr_offsets" ||
         tag == "julia.gc_alloc_zeroinit" ||
         tag == "julia.gc_alloc_zeroinit_indirect";
}

// Whether a particular value is neded in rooting the reverse pass
bool GradientUtils::usedInRooting(const llvm::CallBase *orig,
                                  ArrayRef<ValueType> types,
                                  const llvm::Value *val, bool shadow) const {
  SmallVector<OperandBundleDef, 2> OrigDefs;
  orig->getOperandBundlesAsDefs(OrigDefs);
  SmallVector<OperandBundleDef, 2> Defs;
  for (auto bund : OrigDefs) {
    // Only handle jl_roots & gc-transition tags (for now).
    StringRef tag = bund.getTag();
    if (tag == "jl_roots") {
      bool anyPrimal = false;
      bool anyShadow = false;
      for (auto ty : types) {
        if (ty == ValueType::Primal || ty == ValueType::Both)
          anyPrimal = true;
        if (ty == ValueType::Shadow || ty == ValueType::Both)
          anyShadow = true;
      }

      // In the future we can reduce the number of roots
      // we preserve by identifying which operands they
      // correspond to. For now, fall back and preserve all
      // primals and shadows
      // assert(bund.inputs().size() == types.size());
      for (auto inp : bund.inputs()) {
        if (inp != val)
          continue;

        if (anyPrimal && !shadow)
          return true;
        if (anyShadow && shadow)
          return true;
      }
    } else if (isJuliaAllocZeroingBundle(tag)) {
      // Allocation zeroing info, not needed for rooting.
      continue;
    } else if (tag == "gc-transition") {
      if (shadow)
        continue;
      for (auto inp : bund.inputs()) {
        if (inp != val)
          continue;
        return true;
      }
    } else {
      errs() << "unsupported tag " << bund.getTag() << " for " << *orig << "\n";
      llvm_unreachable("unsupported tag");
    }
  }
  return false;
}

SmallVector<OperandBundleDef, 2>
GradientUtils::getInvertedBundles(CallInst *orig, ArrayRef<ValueType> types,
                                  IRBuilder<> &Builder2, bool lookup,
                                  const ValueToValueMapTy &available) {
  assert(!(lookup && (mode == DerivativeMode::ForwardMode ||
                      mode == DerivativeMode::ForwardModeError)));

  SmallVector<OperandBundleDef, 2> OrigDefs;
  orig->getOperandBundlesAsDefs(OrigDefs);
  SmallVector<OperandBundleDef, 2> Defs;
  for (auto bund : OrigDefs) {
    // Only handle jl_roots & gc-transition tags (for now).
    StringRef tag = bund.getTag();
    if (tag == "jl_roots") {
      // In the future we can reduce the number of roots
      // we preserve by identifying which operands they
      // correspond to. For now, fall back and preserve all
      // primals and shadows
      // assert(bund.inputs().size() == types.size());
      bool anyPrimal = false;
      bool anyShadow = false;
      for (auto ty : types) {
        if (ty == ValueType::Primal || ty == ValueType::Both)
          anyPrimal = true;
        if (ty == ValueType::Shadow || ty == ValueType::Both)
          anyShadow = true;
      }

      SmallVector<Value *, 2> bunds;
      for (auto inp : bund.inputs()) {
        if (anyPrimal) {
          Value *newv = getNewFromOriginal(inp);
          if (lookup)
            newv = lookupM(newv, Builder2, available);
          bunds.push_back(newv);
        }
        if (anyShadow && !isConstantValue(inp)) {
          Value *shadow = invertPointerM(inp, Builder2);
          if (lookup)
            shadow = lookupM(shadow, Builder2);
          bunds.push_back(shadow);
        }
      }
      Defs.push_back(OperandBundleDef(tag.str(), bunds));
    } else if (tag == "gc-transition" || isJuliaAllocZeroingBundle(tag)) {
      SmallVector<Value *, 2> bunds;
      for (auto inp : bund.inputs()) {
        Value *newv = getNewFromOriginal(inp);
        if (lookup)
          newv = lookupM(newv, Builder2, available);
        bunds.push_back(newv);
      }
      Defs.push_back(OperandBundleDef(tag.str(), bunds));
    } else {
      errs() << "unsupported tag " << tag << " for " << *orig << "\n";
      llvm_unreachable("unsupported tag");
    }
  }
  return Defs;
}

bool GradientUtils::canZeroAllocationWithBundle(const CallInst *orig) {
  if (getFuncNameFromCall(orig) != "julia.gc_alloc_obj")
    return false;
  for (unsigned i = 0, e = orig->getNumOperandBundles(); i != e; ++i) {
    auto tag = orig->getOperandBundleAt(i).getTagName();
    if (tag == "julia.gc_alloc_ptr_offsets" || tag == "julia.gc_alloc_zeroinit")
      return true;
  }
  return false;
}

void GradientUtils::markAllocationZeroed(CallInst *alloc) {
#if LLVM_VERSION_MAJOR >= 15
  alloc->removeFnAttr(Attribute::AllocKind);
  alloc->addFnAttr(
      Attribute::get(alloc->getContext(), Attribute::AllocKind,
                     uint64_t(AllocFnKind::Alloc | AllocFnKind::Zeroed)));
#endif
}

SmallVector<OperandBundleDef, 1> GradientUtils::getAllocationZeroingBundles(
    CallInst *orig, IRBuilder<> &Builder2, bool lookup, Value *zeroAllSize) {
  if (zeroAllSize) {
    // julia.gc_alloc_zeroinit and julia.gc_alloc_ptr_offsets are mutually
    // exclusive; zeroing the whole object covers the pointer fields.
    Value *ops[] = {ConstantInt::get(zeroAllSize->getType(), 0), zeroAllSize};
    return {OperandBundleDef("julia.gc_alloc_zeroinit", ops)};
  }
  SmallVector<OperandBundleDef, 2> OrigDefs;
  orig->getOperandBundlesAsDefs(OrigDefs);
  SmallVector<OperandBundleDef, 1> Defs;
  for (auto &bund : OrigDefs) {
    if (!isJuliaAllocZeroingBundle(bund.getTag()))
      continue;
    SmallVector<Value *, 2> bunds;
    for (auto inp : bund.inputs()) {
      Value *newv = getNewFromOriginal(inp);
      if (lookup)
        newv = lookupM(newv, Builder2);
      bunds.push_back(newv);
    }
    Defs.push_back(OperandBundleDef(bund.getTag().str(), bunds));
  }
  return Defs;
}

Value *GradientUtils::getNewIfOriginal(Value *originst) const {
  assert(originst);
  auto f = originalToNewFn.find(originst);
  if (f == originalToNewFn.end()) {
    return originst;
  }
  assert(f != originalToNewFn.end());
  if (f->second == nullptr) {
    llvm::errs() << *oldFunc << "\n";
    llvm::errs() << *newFunc << "\n";
    llvm::errs() << *originst << "\n";
  }
  assert(f->second);
  return f->second;
}

/// Emit an inaccessible-memory readonly call to an OpenMP zero-argument query
/// function, preserving any existing integer return width in `module` and
/// normalizing the result to `i64`.
static Value *callOMPZeroArgInt64Query(Module *module, BasicBlock *insertBlock,
                                       StringRef funcName) {
  IRBuilder<> B(insertBlock);
  Type *int64Type = Type::getInt64Ty(B.getContext());
  FunctionType *funcType =
      FunctionType::get(int64Type, ArrayRef<Type *>(), /*isVarArg=*/false);
  if (Function *existing = module->getFunction(funcName)) {
    if (existing->arg_empty() && existing->getReturnType()->isIntegerTy())
      funcType = existing->getFunctionType();
  }
  FunctionCallee callee = module->getOrInsertFunction(funcName, funcType);
  CallInst *call = B.CreateCall(callee);
  if (Function *calledFunc = getFunctionFromCall(call)) {
#if LLVM_VERSION_MAJOR >= 16
    calledFunc->setOnlyAccessesInaccessibleMemory();
    calledFunc->setOnlyReadsMemory();
#else
    calledFunc->addFnAttr(Attribute::InaccessibleMemOnly);
    calledFunc->addFnAttr(Attribute::ReadOnly);
#endif
  }
#if LLVM_VERSION_MAJOR >= 16
  call->setOnlyAccessesInaccessibleMemory();
  call->setOnlyReadsMemory();
#else
  call->addAttribute(AttributeList::FunctionIndex,
                     Attribute::InaccessibleMemOnly);
  call->addAttribute(AttributeList::FunctionIndex, Attribute::ReadOnly);
#endif
  return B.CreateZExtOrTrunc(call, int64Type);
}

Value *GradientUtils::ompThreadId() {
  if (tid)
    return tid;
  return tid = callOMPZeroArgInt64Query(newFunc->getParent(), inversionAllocs,
                                        "omp_get_thread_num");
}

Value *GradientUtils::ompNumThreads() {
  if (numThreads)
    return numThreads;
  return numThreads = callOMPZeroArgInt64Query(
             newFunc->getParent(), inversionAllocs, "omp_get_max_threads");
}

Value *GradientUtils::getOrInsertTotalMultiplicativeProduct(Value *val,
                                                            LoopContext &lc) {
  // TODO optimize if val is invariant to loopContext
  assert(val->getType()->isFPOrFPVectorTy());
  for (auto &I : *lc.header) {
    if (auto PN = dyn_cast<PHINode>(&I)) {
      if (PN->getType() != val->getType())
        continue;
      if (fictiousPHIs.find(PN) != fictiousPHIs.end())
        continue;

      int Idx = PN->getBasicBlockIndex(lc.preheader);
      if (Idx < 0) {

        std::string str;
        raw_string_ostream ss(str);

        ss << " Could not find block for index, PN: " << *PN << "\n";
        ss << " preheader: " << *lc.preheader << "\n";
        ss << " header: " << *lc.header << "\n";
        ss << " fn: " << *lc.header->getParent() << "\n";

        if (CustomErrorHandler) {
          CustomErrorHandler(str.c_str(), wrap(PN), ErrorType::InternalError,
                             nullptr, nullptr, nullptr);
        } else {
          EmitFailure("GetIndexError", PN->getDebugLoc(), PN, ss.str());
        }
      }
      Value *ival = PN->getIncomingValue(Idx);
      if (auto CDV = dyn_cast<ConstantDataVector>(ival)) {
        if (CDV->isSplat())
          ival = CDV->getSplatValue();
      }
      if (auto C = dyn_cast<ConstantFP>(ival)) {
        if (!C->isExactlyValue(APFloat(C->getType()->getFltSemantics(), "1"))) {
          continue;
        }
      } else
        continue;
      for (auto IB : PN->blocks()) {
        if (IB == lc.preheader)
          continue;

        if (auto BO =
                dyn_cast<BinaryOperator>(PN->getIncomingValueForBlock(IB))) {
          if (BO->getOpcode() != BinaryOperator::FMul)
            goto continueOutermost;
          if (BO->getOperand(0) == PN && BO->getOperand(1) == val)
            return BO;
          if (BO->getOperand(1) == PN && BO->getOperand(0) == val)
            return BO;
        } else
          goto continueOutermost;
      }
    } else
      break;
  continueOutermost:;
  }

  IRBuilder<> lbuilder(lc.header, lc.header->begin());
  auto PN = lbuilder.CreatePHI(val->getType(), 2);
  Constant *One = ConstantFP::get(val->getType()->getScalarType(), "1");
  if (VectorType *VTy = dyn_cast<VectorType>(val->getType())) {
    One = ConstantVector::getSplat(VTy->getElementCount(), One);
  }
  PN->addIncoming(One, lc.preheader);
  lbuilder.SetInsertPoint(getFirstNonPHI(lc.header));
  if (auto inst = dyn_cast<Instruction>(val)) {
    if (DT.dominates(PN, inst))
      lbuilder.SetInsertPoint(inst->getNextNode());
  }
  Value *red = lbuilder.CreateFMul(PN, val);
  for (auto pred : predecessors(lc.header)) {
    if (pred == lc.preheader)
      continue;
    PN->addIncoming(red, pred);
  }
  return red;
}

Value *GradientUtils::getOrInsertConditionalIndex(Value *val, LoopContext &lc,
                                                  bool pickTrue) {
  assert(val->getType()->isIntOrIntVectorTy(1));
  // TODO optimize if val is invariant to loopContext
  for (auto &I : *lc.header) {
    if (auto PN = dyn_cast<PHINode>(&I)) {
      if (PN->getNumIncomingValues() == 0)
        continue;
      if (PN->getType() != lc.incvar->getType())
        continue;
      if (fictiousPHIs.find(PN) != fictiousPHIs.end())
        continue;
      Value *ival = PN->getIncomingValueForBlock(lc.preheader);
      if (auto C = dyn_cast<Constant>(ival)) {
        if (!C->isNullValue()) {
          continue;
        }
      } else
        continue;
      for (auto IB : PN->blocks()) {
        if (IB == lc.preheader)
          continue;

        if (auto SI = dyn_cast<SelectInst>(PN->getIncomingValueForBlock(IB))) {
          if (SI->getCondition() != val)
            goto continueOutermost;
          if (pickTrue && SI->getFalseValue() == PN) {
            // TODO handle vector of
            if (SI->getTrueValue() == lc.incvar)
              return SI;
          }
          if (!pickTrue && SI->getTrueValue() == PN) {
            // TODO handle vector of
            if (SI->getFalseValue() == lc.incvar)
              return SI;
          }
        } else
          goto continueOutermost;
      }
    } else
      break;
  continueOutermost:;
  }

  IRBuilder<> lbuilder(lc.header, lc.header->begin());
  // A vector condition selects per lane, so the index is a vector too.
  Type *IdxTy = lc.incvar->getType();
  if (auto *VTy = dyn_cast<VectorType>(val->getType()))
    IdxTy = VectorType::get(IdxTy, VTy->getElementCount());
  auto PN = lbuilder.CreatePHI(IdxTy, 2);
  PN->addIncoming(Constant::getNullValue(IdxTy), lc.preheader);
  lbuilder.SetInsertPoint(lc.incvar->getNextNode());
  Value *red = lc.incvar;
  if (VectorType *VTy = dyn_cast<VectorType>(val->getType())) {
#if LLVM_VERSION_MAJOR >= 12
    red = lbuilder.CreateVectorSplat(VTy->getElementCount(), red);
#else
    red = lbuilder.CreateVectorSplat(VTy->getNumElements(), red);
#endif
  }
  if (auto inst = dyn_cast<Instruction>(val)) {
    if (DT.dominates(PN, inst))
      lbuilder.SetInsertPoint(inst->getNextNode());
  }
  assert(red->getType() == PN->getType());
  red = lbuilder.CreateSelect(val, pickTrue ? red : PN, pickTrue ? PN : red);
  for (auto pred : predecessors(lc.header)) {
    if (pred == lc.preheader)
      continue;
    PN->addIncoming(red, pred);
  }
  return red;
}

/// Whether a value of type \p Ty can carry a pointer.
static bool carriesPointer(Type *Ty) {
  if (Ty->isPtrOrPtrVectorTy())
    return true;
  if (auto ST = dyn_cast<StructType>(Ty))
    return llvm::any_of(ST->elements(), carriesPointer);
  if (auto AT = dyn_cast<ArrayType>(Ty))
    return carriesPointer(AT->getElementType());
  return false;
}

/// Whether the memory the pointer \p V refers to, whose types are \p TT, is
/// known to hold nothing but integers. Such memory has no derivative, so a
/// constant pointer to it can serve as its own derivative pointer.
static bool pointsToIntegersOnly(const Value *V, const TypeTree &TT,
                                 const DataLayout &DL) {
  if (TT[{-1, -1}] == BaseType::Integer)
    return true;
  bool CanBeNull = false;
#if LLVM_VERSION_MAJOR >= 24
  uint64_t Bytes = V->getPointerDereferenceableBytes(DL, CanBeNull,
                                                     /*CanBeFreed*/ nullptr);
#else
  bool CanBeFreed = false;
  uint64_t Bytes = V->getPointerDereferenceableBytes(DL, CanBeNull, CanBeFreed);
#endif
  if (Bytes == 0)
    return false;
  for (uint64_t Byte = 0; Byte < Bytes; ++Byte)
    if (TT[{-1, (int)Byte}] != BaseType::Integer)
      return false;
  return true;
}

bool GradientUtils::constantArgumentsOf(Value *V,
                                        SmallVectorImpl<unsigned> &Formals) {
  if (!carriesPointer(V->getType()))
    return false;
  if (V->getType()->isPointerTy() &&
      pointsToIntegersOnly(V, TR.query(V),
                           oldFunc->getParent()->getDataLayout()))
    return false;
  bool Recovered = false;
  // Follow the value back to where it came from: through address
  // computations and casts, and through the memory it was loaded from, since
  // what a constant argument points to is constant as far as it reaches.
  const size_t MaxValues = 64;
  SmallPtrSet<Value *, 8> Seen;
  SmallVector<Value *, 8> Todo = {V};
  while (!Todo.empty() && Seen.size() < MaxValues) {
    Value *Cur = Todo.pop_back_val();
    if (!Seen.insert(Cur).second)
      continue;
    if (auto Inst = dyn_cast<Instruction>(Cur))
      Recovered |= Inst->getMetadata(ConstantArgumentDataAttr) != nullptr;
    if (auto Arg = dyn_cast<Argument>(Cur)) {
      if (Arg->getParent() == oldFunc &&
          Arg->getArgNo() < ArgDiffeTypes.size() &&
          ArgDiffeTypes[Arg->getArgNo()] == DIFFE_TYPE::CONSTANT &&
          !llvm::is_contained(Formals, Arg->getArgNo()))
        Formals.push_back(Arg->getArgNo());
    } else if (auto Phi = dyn_cast<PHINode>(Cur)) {
      Todo.append(Phi->op_begin(), Phi->op_end());
    } else if (auto Sel = dyn_cast<SelectInst>(Cur)) {
      Todo.push_back(Sel->getTrueValue());
      Todo.push_back(Sel->getFalseValue());
    } else if (auto Ins = dyn_cast<InsertValueInst>(Cur)) {
      Todo.push_back(Ins->getAggregateOperand());
      Todo.push_back(Ins->getInsertedValueOperand());
    } else if (isa<GetElementPtrInst>(Cur) || isa<CastInst>(Cur) ||
               isa<LoadInst>(Cur) || isa<ExtractValueInst>(Cur) ||
               isa<FreezeInst>(Cur)) {
      Todo.push_back(cast<Instruction>(Cur)->getOperand(0));
    }
  }
  return Recovered;
}

std::string GradientUtils::mismatchedActivityMessage(const Instruction &user,
                                                     const Value &constant) {
  std::string str;
  raw_string_ostream ss(str);
  ss << "Mismatched activity for: ";
  // Printing a value on its own first numbers every unnamed value of its
  // function. A custom error handler may accept many mismatches of a function,
  // each with a message, so number oldFunc, which does not change, only once.
  // Printing a function would leave the numbers of that function behind.
  if (user.getFunction() == oldFunc && !isa<Function>(constant)) {
    if (!oldFuncSlots)
#if LLVM_VERSION_MAJOR >= 24
      oldFuncSlots = std::make_unique<ModuleSlotTracker>(oldFunc->getParent());
#else
      oldFuncSlots = std::make_unique<ModuleSlotTracker>(
          oldFunc->getParent(), /*ShouldInitializeAllMetadata*/ false);
#endif
    user.print(ss, *oldFuncSlots);
    ss << " const val: ";
    constant.print(ss, *oldFuncSlots);
  } else {
    ss << user << " const val: " << constant;
  }
  return ss.str();
}

void GradientUtils::mixedActivity(Instruction &I, Value *V,
                                  const std::string &Message) {
  SmallVector<unsigned, 2> Formals;
  bool ConstantArgument = constantArgumentsOf(V, Formals);
  if (Logic.MixedActivitySink) {
    Logic.MixedActivitySink->push_back(
        MixedActivityRecord{llvm::WeakVH(&I), oldFunc, Message, Formals});
    return;
  }
  ConstantArgument |= I.getMetadata(ConstantArgumentAddressMD) != nullptr;
  for (unsigned Formal : Formals)
    ConstantArgument |=
        oldFunc->getAttributes().hasParamAttr(Formal, ConstantArgumentDataAttr);
  ReportMixedActivity(I, Message, ConstantArgument);
}

bool GradientUtils::onlyActiveUseInLoopIsPHI(const Instruction *val,
                                             const PHINode *phi) const {
  auto L = OrigLI->getLoopFor(phi->getParent());
  assert(L);
  for (auto U : val->users()) {
    auto I = cast<Instruction>(U);
    if (I == phi)
      continue;
    if (!L->contains(I->getParent()))
      continue;
    if (isConstantInstruction(I))
      continue;
    return false;
  }
  return true;
}

/// The operations of an FAdd recurrence from its header phi to its loop exit
/// value, each with a single use. RecurrenceDescriptor::getReductionOpChain
/// accepts only the recurrence's own opcode, so it returns no chain for a sum
/// that subtracts its terms (s = s - t), although isReductionPHI accepts that
/// as an FAdd recurrence, @simd marks the fsub reassoc, and InstCombine writes
/// s + (-c) * t that way. Mirrors that walk with fsub links allowed; the
/// caller still checks which operand carries the sum.
static SmallVector<Instruction *, 4> additiveReductionChain(PHINode *Phi,
                                                            Instruction *Exit) {
  auto isLink = [](Instruction *I) {
    return I && (I->getOpcode() == Instruction::FAdd ||
                 I->getOpcode() == Instruction::FSub);
  };
  if (!Exit || !Exit->hasNUses(2) || !Phi->hasOneUse())
    return {};
  SmallVector<Instruction *, 4> chain;
  auto Cur = dyn_cast<Instruction>(*Phi->user_begin());
  while (isLink(Cur)) {
    chain.push_back(Cur);
    if (Cur == Exit)
      return chain;
    if (!Cur->hasOneUse())
      return {};
    Cur = dyn_cast<Instruction>(*Cur->user_begin());
  }
  return {};
}

/// Whether `I` calls a math function that libEnzyme differentiates with its
/// own rule (`exp`, `log1p`, ...; a front end names one with "enzyme_math"),
/// reading and writing no memory and taking and returning only floating-point
/// values. Its derivative then depends only on its own arguments, as an
/// arithmetic instruction's does.
static bool isKnownMathCall(const Instruction *I) {
  auto CI = dyn_cast<CallInst>(I);
  if (!CI || isa<IntrinsicInst>(CI) || !CI->doesNotAccessMemory() ||
      !CI->getType()->isFPOrFPVectorTy())
    return false;
  for (auto &A : CI->args())
    if (!A->getType()->isFPOrFPVectorTy())
      return false;
  auto name = getFuncNameFromCall(CI);
  return !customCallHandlers.count(name) && isMemFreeLibMFunction(name);
}

void GradientUtils::findReassociableAdjoints(Loop *L,
                                             SmallPtrSetImpl<Value *> &result) {
  // Memory recurrences, nested loops and atomic accumulation need a separate
  // independence proof. SSA adjoints of invariant scalar loads are covered:
  // their memory adjoints are updated outside this loop, by the ordinary rule.
  if (!L->getSubLoops().empty() || AtomicAdd)
    return;
  for (auto BB : L->blocks())
    for (auto &I : *BB) {
      // A known math call may throw a domain error in Julia (the log of a
      // negative number). That ends the primal before any reverse pass, so it
      // cannot observe the order of the adjoint sums.
      if (I.mayWriteToMemory() || (I.mayThrow() && !isKnownMathCall(&I)))
        return;
      if (auto LI = dyn_cast<LoadInst>(&I))
        if (!LI->isSimple())
          return;
    }

  SmallPtrSet<Instruction *, 16> recurrence;
  SmallVector<Value *, 16> work;
  for (auto &Phi : L->getHeader()->phis()) {
    if (isConstantValue(&Phi))
      continue;
    RecurrenceDescriptor RD;
    if (!RecurrenceDescriptor::isReductionPHI(&Phi, L, RD) ||
        RD.getRecurrenceKind() != RecurKind::FAdd ||
        !RD.getFastMathFlags().allowReassoc())
      return;
    auto chain = additiveReductionChain(&Phi, RD.getLoopExitInstr());
    if (chain.empty())
      return;
    SmallPtrSet<Instruction *, 8> members;
    members.insert(&Phi);
    members.insert(chain.begin(), chain.end());
    for (auto I : chain) {
      if ((I->getOpcode() != Instruction::FAdd &&
           I->getOpcode() != Instruction::FSub) ||
          !I->getFastMathFlags().allowReassoc())
        return;
      auto A = dyn_cast<Instruction>(I->getOperand(0));
      auto B = dyn_cast<Instruction>(I->getOperand(1));
      bool carriesA = A && members.count(A);
      bool carriesB = B && members.count(B);
      if (carriesA == carriesB ||
          (carriesB && I->getOpcode() == Instruction::FSub))
        return;
      work.push_back(I->getOperand(carriesA ? 1 : 0));
    }
    // A prefix sum observed inside the loop is not an independent reduction.
    for (auto I : members)
      for (auto U : I->users()) {
        auto UI = dyn_cast<Instruction>(U);
        if (!UI || (!members.count(UI) &&
                    (L->contains(UI) || I != RD.getLoopExitInstr())))
          return;
      }
    recurrence.insert(members.begin(), members.end());
  }
  if (recurrence.empty())
    return;

  // Walk the per-iteration expressions back to invariant SSA inputs. No
  // loop-carried value may enter a contribution, even through a predicate.
  SmallPtrSet<Instruction *, 32> contributors;
  SmallPtrSet<Value *, 8> invariants;
  while (!work.empty()) {
    auto V = work.pop_back_val();
    if (isConstantValue(V))
      continue;
    if (L->isLoopInvariant(V)) {
      invariants.insert(V);
      continue;
    }
    auto I = dyn_cast<Instruction>(V);
    if (!I || isa<PHINode>(I) || recurrence.count(I))
      return;
    if (!contributors.insert(I).second)
      continue;
    if (isa<LoadInst>(I))
      continue;
    // An opaque/custom call can couple its adjoints in ways this SSA proof
    // does not establish. Inlined arithmetic, pure LLVM intrinsics and known
    // math calls suffice.
    if (auto CI = dyn_cast<CallInst>(I)) {
      if ((!isa<IntrinsicInst>(CI) || !CI->doesNotAccessMemory()) &&
          !isKnownMathCall(CI))
        return;
      for (auto &A : CI->args())
        work.push_back(A);
    } else {
      if (!isa<BinaryOperator>(I) && !isa<UnaryOperator>(I) &&
          !isa<CastInst>(I) && !isa<SelectInst>(I) && !isa<CmpInst>(I))
        return;
      for (auto &A : I->operands())
        work.push_back(A);
    }
  }

  // Remove shared expressions and inputs with another differentiated use.
  // Propagating the exclusions backwards visits each edge once, including
  // shared DAGs; doing a use-tree search for every input would be quadratic.
  SmallVector<Instruction *, 16> excluded;
  SmallPtrSet<Instruction *, 16> seen;
  for (auto I : contributors)
    for (auto U : I->users()) {
      auto UI = dyn_cast<Instruction>(U);
      if (!UI || (!contributors.count(UI) && !recurrence.count(UI) &&
                  !isConstantInstruction(UI))) {
        excluded.push_back(I);
        break;
      }
    }
  for (auto BB : L->blocks())
    for (auto &I : *BB)
      if (!contributors.count(&I) && !recurrence.count(&I) &&
          !isConstantInstruction(&I))
        for (auto &A : I.operands())
          invariants.erase(A);
  while (!excluded.empty()) {
    auto I = excluded.pop_back_val();
    if (!seen.insert(I).second)
      continue;
    for (auto &A : I->operands()) {
      invariants.erase(A);
      if (auto AI = dyn_cast<Instruction>(A))
        if (contributors.count(AI))
          excluded.push_back(AI);
    }
  }
  result.insert(invariants.begin(), invariants.end());
}

bool GradientUtils::canReassociateAdjoint(Value *V, BasicBlock *reverseBlock) {
  auto F = reverseBlockToPrimal.find(reverseBlock);
  if (F == reverseBlockToPrimal.end() || !OrigLI)
    return false;
  auto L = OrigLI->getLoopFor(isOriginal(F->second));
  if (!L || !L->isLoopInvariant(V))
    return false;
  // A front end marks with "enzyme.simd" a loop whose source lets floating-point
  // reductions be reordered (Julia's @simd), since LLVM records that permission
  // only on a sum the loop itself computes. The reverse of the loop only adds to
  // the adjoint of a value defined before it, and reads it once the whole reverse
  // loop has run, so those additions are such a reduction whatever memory the
  // loop accesses.
  if (!AtomicAdd && findOptionMDForLoop(L, "enzyme.simd"))
    return true;
  auto found = reassociableAdjoints.find(L);
  if (found == reassociableAdjoints.end()) {
    auto &values = reassociableAdjoints[L];
    findReassociableAdjoints(L, values);
    return values.count(V);
  }
  return found->second.count(V);
}

bool GradientUtils::reverseOfLoopIsParallel(Loop *L) {
  // The source of a loop annotated parallel declares that two of its
  // iterations never access the same memory unless both only read it. The
  // reverse of an iteration reads and zeroes the shadows of the locations it
  // stored to, and adds into the shadows of the locations it loaded from.
  // Shadows mirror their primals, so only those additions can meet: two
  // iterations that loaded the same location both add into its shadow. The
  // reverse is parallel too when every active load reads one location per
  // iteration, and a different one in each iteration.
  if (!OrigSE || !L->getSubLoops().empty() || !L->isAnnotatedParallel())
    return false;
  auto &DL = oldFunc->getParent()->getDataLayout();
  const SCEV *address = nullptr;
  for (auto BB : L->blocks())
    for (auto &I : *BB) {
      if (!I.mayReadOrWriteMemory())
        continue;
      if (auto SI = dyn_cast<StoreInst>(&I)) {
        if (!SI->isSimple())
          return false;
        continue;
      }
      auto LI = dyn_cast<LoadInst>(&I);
      if (!LI || !LI->isSimple())
        return false;
      if (isConstantValue(LI))
        continue;
      auto AR =
          dyn_cast<SCEVAddRecExpr>(OrigSE->getSCEV(LI->getPointerOperand()));
      if (!AR || AR->getLoop() != L || !AR->isAffine())
        return false;
      auto step = dyn_cast<SCEVConstant>(AR->getStepRecurrence(*OrigSE));
      auto TS = DL.getTypeStoreSize(LI->getType());
      if (!step || TS.isScalable())
        return false;
#if LLVM_VERSION_MAJOR >= 16
      uint64_t size = TS.getFixedValue();
#else
      uint64_t size = TS.getFixedSize();
#endif
      if (step->getAPInt().abs().ult(size))
        return false;
      if (address && address != AR)
        return false;
      address = AR;
    }
  return true;
}

void GradientUtils::markParallelReverseLoops() {
  if (!OrigLI)
    return;
  SmallVector<Loop *, 4> parallel;
  for (auto L : OrigLI->getLoopsInPreorder())
    if (reverseOfLoopIsParallel(L))
      parallel.push_back(L);
  if (parallel.empty())
    return;
  DominatorTree DT(*newFunc);
  LoopInfo NewLI(DT);
  auto &Ctx = newFunc->getContext();
  for (auto OL : parallel) {
    auto found = reverseBlocks.find(getNewFromOriginal(OL->getHeader()));
    if (found == reverseBlocks.end() || found->second.empty())
      continue;
    auto RL = NewLI.getLoopFor(found->second.front());
    if (!RL || !RL->getSubLoops().empty() || !RL->getLoopLatch())
      continue;
    // Tag the accesses of the reverse of OL's blocks. Those of Enzyme's own
    // stack slots, such as an adjoint summed over the iterations, are left
    // out: promotion to registers removes them, and a slot that stays in
    // memory leaves the loop sequential. Anything else keeps it sequential.
    SmallVector<Instruction *, 16> accesses;
    bool other = false;
    for (auto BB : RL->blocks()) {
      auto primal = reverseBlockToPrimal.find(BB);
      BasicBlock *orig = primal == reverseBlockToPrimal.end()
                             ? nullptr
                             : isOriginal(primal->second);
      bool own = orig && OL->contains(orig);
      for (auto &I : *BB) {
        if (!I.mayReadOrWriteMemory())
          continue;
        Value *ptr = nullptr;
        if (auto LI = dyn_cast<LoadInst>(&I)) {
          if (LI->isSimple())
            ptr = LI->getPointerOperand();
        } else if (auto SI = dyn_cast<StoreInst>(&I)) {
          if (SI->isSimple())
            ptr = SI->getPointerOperand();
        }
        if (ptr && isa<AllocaInst>(getUnderlyingObject(ptr)))
          continue;
        if (!ptr || !own) {
          other = true;
          break;
        }
        accesses.push_back(&I);
      }
      if (other)
        break;
    }
    if (other || accesses.empty())
      continue;
    MDNode *group = MDNode::getDistinct(Ctx, {});
    for (auto I : accesses)
      I->setMetadata(
          LLVMContext::MD_access_group,
          uniteAccessGroups(I->getMetadata(LLVMContext::MD_access_group),
                            group));
    auto latch = RL->getLoopLatch()->getTerminator();
    SmallVector<Metadata *, 4> ops = {nullptr};
    if (auto old = latch->getMetadata(LLVMContext::MD_loop))
      for (unsigned i = 1; i < old->getNumOperands(); i++)
        ops.push_back(old->getOperand(i));
    ops.push_back(MDNode::get(
        Ctx, {MDString::get(Ctx, "llvm.loop.parallel_accesses"), group}));
    auto id = MDNode::getDistinct(Ctx, ops);
    id->replaceOperandWith(0, id);
    latch->setMetadata(LLVMContext::MD_loop, id);
  }
}

bool GradientUtils::assumeDynamicLoopOfSizeOne(Loop *L) const {
  if (!EnzymeInactiveDynamic)
    return false;
  auto OL = OrigLI->getLoopFor(isOriginal(L->getHeader()));
  assert(OL);
  for (auto OB : OL->getBlocks()) {
    for (auto &OI : *OB) {
      if (!isConstantInstruction(&OI))
        return false;
      if (auto SI = dyn_cast<StoreInst>(&OI)) {
        if (!isConstantValue(SI->getPointerOperand()))
          return false;
      }
      if (auto MTI = dyn_cast<MemTransferInst>(&OI)) {
        if (!isConstantValue(MTI->getArgOperand(0)))
          return false;
      }
    }
  }
  return true;
}

bool GradientUtils::isReplayedOnceLatch(const Instruction *term,
                                        DerivativeMode mode) const {
  if (mode != DerivativeMode::ReverseModePrimal &&
      mode != DerivativeMode::ReverseModeGradient)
    return false;
  if (!isConditionalBranch(term))
    return false;
  const BasicBlock *BB = term->getParent();
  assert(BB->getParent() == oldFunc);
  auto found = replayedOnceLatches.find(BB);
  if (found != replayedOnceLatches.end())
    return found->second;

  auto compute = [&]() {
    Loop *L = OrigLI->getLoopFor(BB);
    if (!L || L->getLoopLatch() != BB || L->getExitingBlock() != BB)
      return false;
    BasicBlock *exit = nullptr;
    if (term->getSuccessor(0) == L->getHeader())
      exit = term->getSuccessor(1);
    else if (term->getSuccessor(1) == L->getHeader())
      exit = term->getSuccessor(0);
    if (!exit || L->contains(exit))
      return false;
    // A dedicated exit: the reverse of the exit block never needs to know
    // whether it was entered from the loop.
    for (auto pred : predecessors(exit))
      if (pred != BB)
        return false;

    // A latch that never runs keeps the full replay. Every other latch's loop
    // gets a context in forceAugmentedReturns.
    if (notForAnalysis.count(const_cast<BasicBlock *>(BB)))
      return false;
    Loop *NL = LI.getLoopFor(getNewFromOriginal(BB));
    if (!NL)
      return false;
    // Whether scalar evolution cannot compute the loop's limit. Once the loop
    // has a context, take the answer getContext recorded, which is the one
    // the reverse pass uses, and do not query scalar evolution again:
    // forceAugmentedReturns creates every loop's context and then inserts
    // placeholder phis without incoming values, one of which can stand among
    // the leading phis of a block (before an allocation that starts the
    // block). LLVM 20's loop guards (LoopGuards::collectFromPHI, reached from
    // howFarToZero) read the first incoming block of each leading phi of a
    // block above the loop, so a trip-count query from then on reads
    // uninitialized memory. Without a context, newFunc is still the clone of
    // oldFunc, without placeholders.
    auto context = loopContexts.find(NL);
    if (context != loopContexts.end()) {
      if (!context->second.dynamic)
        return false;
    } else {
      auto self = const_cast<GradientUtils *>(this);
      if (self->computeLoopLimit(NL).first != self->SE.getCouldNotCompute())
        return false;
    }
    if (!assumeDynamicLoopOfSizeOne(NL))
      return false;

    for (auto OB : L->getBlocks()) {
      for (auto &I : *OB) {
        // A replay of a single iteration must not change memory that the
        // loop would have written.
        if (I.mayWriteToMemory())
          return false;
        // A phi outside the loop with an incoming value from inside it is
        // never recomputed (legalRecompute, isPotentialLastLoopValue), so a
        // value of the loop used only through such phis reaches the replay
        // from the tape. Any other use outside the loop could be recomputed
        // from the replay's single iteration.
        for (auto U : I.users()) {
          auto UI = cast<Instruction>(U);
          if (L->contains(UI->getParent()))
            continue;
          if (!isa<PHINode>(UI))
            return false;
        }
      }
    }
    return true;
  };
  return replayedOnceLatches[BB] = compute();
}

void GradientUtils::replayLatchesOnce() {
  assert(mode == DerivativeMode::ReverseModeGradient);
  for (BasicBlock &OBB : *oldFunc) {
    auto term = OBB.getTerminator();
    if (!isReplayedOnceLatch(term, mode))
      continue;
    BasicBlock *OHeader = OrigLI->getLoopFor(&OBB)->getHeader();
    BasicBlock *OExit =
        term->getSuccessor(0) == OHeader ? term->getSuccessor(1)
                                         : term->getSuccessor(0);
    BasicBlock *NBB = getNewFromOriginal(&OBB);
    BasicBlock *NHeader = getNewFromOriginal(OHeader);
    BasicBlock *NExit = getNewFromOriginal(OExit);
    auto NBI = NBB->getTerminator();
    if (!NBI || !isConditionalBranch(NBI) ||
        !((NBI->getSuccessor(0) == NHeader && NBI->getSuccessor(1) == NExit) ||
          (NBI->getSuccessor(0) == NExit && NBI->getSuccessor(1) == NHeader))) {
      std::string str;
      raw_string_ostream ss(str);
      ss << "replayed-once latch " << OBB.getName()
         << " no longer branches to its header and exit: " << *NBB << "\n";
      report_fatal_error(StringRef(ss.str()));
    }
    // The condition was not needed in the reverse, so it was not cached and
    // its replay was erased. A constant condition keeps every phi of the
    // header valid; the back edge folds away after differentiation.
    setBranchCondition(NBI, ConstantInt::getBool(NBI->getContext(),
                                                 NBI->getSuccessor(0) == NExit));
  }
}

DebugLoc GradientUtils::getNewFromOriginal(const DebugLoc L) const {
  if (L.get() == nullptr)
    return nullptr;
  if (!oldFunc->getSubprogram())
    return L;
  assert(originalToNewFn.hasMD());
  auto opt = originalToNewFn.getMappedMD(L.getAsMDNode());
  if (!opt)
    return L;
  assert(opt);
#if LLVM_VERSION_MAJOR >= 23
  return DebugLoc(cast<DILocation>(*opt));
#else
  return DebugLoc(cast<MDNode>(*opt));
#endif
}

Value *GradientUtils::getNewFromOriginal(const Value *originst) const {
  assert(originst);
  if (isa<ConstantData>(originst))
    return const_cast<Value *>(originst);
  auto f = originalToNewFn.find(originst);
  if (f == originalToNewFn.end()) {
    if (isa<GlobalValue>(originst))
      return const_cast<Value *>(originst);
    errs() << *oldFunc << "\n";
    errs() << *newFunc << "\n";
    dumpMap(originalToNewFn, [&](const Value *const &v) -> bool {
      if (isa<Instruction>(originst))
        return isa<Instruction>(v);
      if (isa<BasicBlock>(originst))
        return isa<BasicBlock>(v);
      if (isa<Function>(originst))
        return isa<Function>(v);
      if (isa<Argument>(originst))
        return isa<Argument>(v);
      if (isa<Constant>(originst))
        return isa<Constant>(v);
      return true;
    });
    llvm::errs() << *originst << "\n";
  }
  assert(f != originalToNewFn.end());
  if (f->second == nullptr) {
    errs() << *oldFunc << "\n";
    errs() << *newFunc << "\n";
    errs() << *originst << "\n";
  }
  assert(f->second);
  return f->second;
}

Instruction *
GradientUtils::getNewFromOriginal(const Instruction *newinst) const {
  auto ninst = getNewFromOriginal((Value *)newinst);
  if (!isa<Instruction>(ninst)) {
    errs() << *oldFunc << "\n";
    errs() << *newFunc << "\n";
    errs() << *ninst << " - " << *newinst << "\n";
  }
  return cast<Instruction>(ninst);
}

BasicBlock *GradientUtils::getNewFromOriginal(const BasicBlock *newinst) const {
  return cast<BasicBlock>(getNewFromOriginal((Value *)newinst));
}

Value *GradientUtils::hasUninverted(const Value *inverted) const {
  auto element = shadowElements.find(inverted);
  if (element != shadowElements.end())
    return element->second;
  for (auto v : invertedPointers) {
    if (v.second == inverted)
      return const_cast<Value *>(v.first);
  }
  return nullptr;
}

bool GradientUtils::isPlaceholderForNonPHI(const PHINode *PN) const {
  auto Found = fictiousPHIs.find(const_cast<PHINode *>(PN));
  if (Found == fictiousPHIs.end())
    return false;
  return !isa_and_nonnull<PHINode>((Value *)Found->second);
}

BasicBlock *GradientUtils::getOriginalFromNew(const BasicBlock *newinst) const {
  assert(newinst->getParent() == newFunc);
  auto found = newToOriginalFn.find(newinst);
  assert(found != newToOriginalFn.end());
  Value *res = found->second;
  return cast<BasicBlock>(res);
}

Value *GradientUtils::isOriginal(const Value *newinst) const {
  if (isa<Constant>(newinst) || isa<UndefValue>(newinst))
    return const_cast<Value *>(newinst);
#ifndef NDEBUG
  if (auto arg = dyn_cast<Argument>(newinst)) {
    assert(arg->getParent() == newFunc);
  }
  if (auto inst = dyn_cast<Instruction>(newinst)) {
    assert(inst->getParent()->getParent() == newFunc);
  }
#endif
  auto found = newToOriginalFn.find(newinst);
  if (found == newToOriginalFn.end())
    return nullptr;
  return found->second;
}

Instruction *GradientUtils::isOriginal(const Instruction *newinst) const {
  return cast_or_null<Instruction>(isOriginal((const Value *)newinst));
}

BasicBlock *GradientUtils::isOriginal(const BasicBlock *newinst) const {
  return cast_or_null<BasicBlock>(isOriginal((const Value *)newinst));
}

static bool safeToRecomputeOnAllPaths(Value *cond, BasicBlock *ctx,
                                      DominatorTree &DT);

BasicBlock *GradientUtils::incomingUnwrapScope(PHINode *phi, BasicBlock *pred,
                                               BasicBlock *scope) {
  // A scope selects which value of a loop that has been left is meant (see
  // fixLCSSA). Within one iteration of the loop of pred that is the same value
  // in pred and in every later block of that loop, so all merges on the way to
  // scope can share one block. With a scope of its own for each, unwrap_cache,
  // which tells scopes apart, would recompute every merge of a chain once for
  // each one that follows it.
  BasicBlock *shared = scope;
  if (!isOriginalBlock(*shared)) {
    auto found = reverseBlockToPrimal.find(shared);
    if (found == reverseBlockToPrimal.end())
      return pred;
    shared = found->second;
  }
  BasicBlock *merge = phi->getParent();
  Loop *predLoop = LI.getLoopFor(pred);
  // Otherwise the value may be one of a previous iteration.
  if (LI.getLoopFor(merge) != predLoop || LI.isLoopHeader(merge))
    return pred;
  for (Loop *L = LI.getLoopFor(shared); L != predLoop; L = L->getParentLoop()) {
    shared = L ? L->getLoopPreheader() : nullptr;
    if (!shared)
      return pred;
  }
  return DT.dominates(merge, shared) ? shared : pred;
}

void GradientUtils::inheritCaches(BasicBlock *from, BasicBlock *to) {
  auto &unwrapped = unwrap_cache[to];
  for (auto pair : unwrap_cache[from])
    unwrapped.insert(pair);
  auto &lookedUp = lookup_cache[to];
  for (auto pair : lookup_cache[from])
    lookedUp.insert(pair);
}

/// Mark an Enzyme-emitted (non-primal) call to a pointer-free, non-strictfp,
/// external memory-free libm function as readnone and nounwind at the call site
/// only, leaving the callee declaration and primal calls untouched.
static void markEmittedLibMCall(CallInst *CI) {
  if (CI->isStrictFP() || CI->getType()->isPointerTy())
    return;
  for (const Value *A : CI->args())
    if (A->getType()->isPointerTy())
      return;
  auto *F = getFunctionFromCall(CI);
  if (!F || !F->empty() || F->isIntrinsic() || F->isVarArg() ||
      F->hasFnAttribute(Attribute::StrictFP))
    return;
  if (!isMemFreeLibMFunction(getFuncNameFromCall(CI)))
    return;
  if (!CI->doesNotAccessMemory()) {
#if LLVM_VERSION_MAJOR >= 16
    CI->setOnlyReadsMemory();
    CI->setOnlyWritesMemory();
#else
    CI->removeFnAttr(Attribute::ReadOnly);
    CI->removeFnAttr(Attribute::WriteOnly);
    CI->removeFnAttr(Attribute::ArgMemOnly);
    CI->removeFnAttr(Attribute::InaccessibleMemOnly);
    CI->removeFnAttr(Attribute::InaccessibleMemOrArgMemOnly);
    CI->addFnAttr(Attribute::ReadNone);
#endif
  }
  if (!CI->doesNotThrow())
    CI->addFnAttr(Attribute::NoUnwind);
}

Value *GradientUtils::unwrapM(Value *const val, IRBuilder<> &BuilderM,
                              const ValueToValueMapTy &available,
                              UnwrapMode unwrapMode, BasicBlock *scope,
                              bool permitCache) {
  UnwrapFailures failed;
  return unwrapM(val, BuilderM, available, unwrapMode, scope, permitCache,
                 failed);
}

Value *GradientUtils::unwrapM(Value *const val, IRBuilder<> &BuilderM,
                              const ValueToValueMapTy &available,
                              UnwrapMode unwrapMode, BasicBlock *scope,
                              bool permitCache, UnwrapFailures &failed) {
  assert(val);
  assert(val->getName() != "<badref>");
  assert(val->getType());

  for (auto pair : available) {
    assert(pair.first);
    assert(pair.first->getType());
    if (pair.second) {
      assert(pair.second->getType());
      assert(pair.first->getType() == pair.second->getType());
    }
  }

  if (available.count(val)) {
    auto avail = available.lookup(val);
    // A null entry marks a value as explicitly unavailable (e.g. the phi
    // currently being unrolled, to prevent recursive unrolling).
    if (!avail)
      return nullptr;
    assert(avail->getType());
    if (avail->getType() != val->getType()) {
      llvm::errs() << "val: " << *val << "\n";
      llvm::errs() << "available[val]: " << *available.lookup(val) << "\n";
    }
    assert(available.lookup(val)->getType() == val->getType());
    return available.lookup(val);
  }

  if (auto inst = dyn_cast<Instruction>(val)) {
    if (inversionAllocs && inst->getParent() == inversionAllocs) {
      return val;
    }
    // if (inst->getParent() == &newFunc->getEntryBlock()) {
    //  return inst;
    //}
    if (inst->getParent()->getParent() == newFunc &&
        isOriginalBlock(*BuilderM.GetInsertBlock())) {
      if (BuilderM.GetInsertBlock()->size() &&
          BuilderM.GetInsertPoint() != BuilderM.GetInsertBlock()->end()) {
        if (DT.dominates(inst, &*BuilderM.GetInsertPoint())) {
          // llvm::errs() << "allowed " << *inst << "from domination\n";
          assert(inst->getType() == val->getType());
          return inst;
        }
      } else {
        if (DT.dominates(inst, &*BuilderM.GetInsertPoint())) {
          // llvm::errs() << "allowed " << *inst << "from block domination\n";
          assert(inst->getType() == val->getType());
          return inst;
        }
      }
    }
    assert(!TapesToPreventRecomputation.count(inst));
  }

  std::pair<Value *, BasicBlock *> idx = std::make_pair(val, scope);
  // assert(!startsWith(val->getName(), "$tapeload"));
  if (permitCache) {
    auto found0 = unwrap_cache.find(BuilderM.GetInsertBlock());
    if (found0 != unwrap_cache.end()) {
      auto found1 = found0->second.find(idx.first);
      if (found1 != found0->second.end()) {
        auto found2 = found1->second.find(idx.second);
        if (found2 != found1->second.end()) {

          auto cachedValue = found2->second;
          if (cachedValue == nullptr) {
            found1->second.erase(idx.second);
            if (found1->second.size() == 0) {
              found0->second.erase(idx.first);
            }
          } else {
            if (cachedValue->getType() != val->getType()) {
              llvm::errs() << "newFunc: " << *newFunc << "\n";
              llvm::errs() << "val: " << *val << "\n";
              llvm::errs() << "unwrap_cache[cidx]: " << *cachedValue << "\n";
            }
            assert(cachedValue->getType() == val->getType());
            return cachedValue;
          }
        }
      }
    }
  }

  // An operand that could not be recomputed is not tried again for each of its
  // uses: that is exponential in the number of merges it depends on.
  {
    auto found = failed.find(val);
    if (found != failed.end() && found->second.count(scope))
      goto endCheck;
  }

  // The augmented pass must answer AttemptFullUnwrap like the pass that reads
  // its tape, since both lay out loop caches by the result. That pass only has
  // a value chosen to be cached, not necessarily the operands it was computed
  // from.
  if (this->mode == DerivativeMode::ReverseModeGradient ||
      this->mode == DerivativeMode::ForwardModeSplit ||
      this->mode == DerivativeMode::ReverseModeCombined ||
      (this->mode == DerivativeMode::ReverseModePrimal &&
       unwrapMode == UnwrapMode::AttemptFullUnwrap))
    if (auto inst = dyn_cast<Instruction>(val)) {
      if (inst->getParent()->getParent() == newFunc) {
        if (unwrapMode == UnwrapMode::LegalFullUnwrap &&
            this->mode != DerivativeMode::ReverseModeCombined) {
          // TODO this isOriginal is a bottleneck, the new mapping of
          // knownRecompute should be precomputed and maintained to lookup
          // instead
          Instruction *orig = isOriginal(inst);
          // If a given value has been chosen to be cached, do not compute the
          // operands to unwrap it, instead simply emit a placeholder to be
          // replaced by the cache load later. This placeholder should only be
          // returned when the original value would be recomputed (e.g. this
          // function would not return null). Since this case assumes everything
          // can be recomputed, simply return the placeholder.
          if (orig && knownRecomputeHeuristic.find(orig) !=
                          knownRecomputeHeuristic.end()) {
            if (!knownRecomputeHeuristic[orig]) {
              assert(inst->getParent()->getParent() == newFunc);
              auto placeholder = BuilderM.CreatePHI(
                  val->getType(), 0, val->getName() + "_krcLFUreplacement");
              unwrappedLoads[placeholder] = inst;
              SmallVector<Metadata *, 1> avail;
              for (auto pair : available)
                if (pair.second)
                  avail.push_back(MDNode::get(
                      placeholder->getContext(),
                      {ValueAsMetadata::get(const_cast<Value *>(pair.first)),
                       ValueAsMetadata::get(pair.second)}));
              placeholder->setMetadata(
                  "enzyme_available",
                  MDNode::get(placeholder->getContext(), avail));
              if (!permitCache)
                return placeholder;
              return unwrap_cache[BuilderM.GetInsertBlock()][idx.first]
                                 [idx.second] = placeholder;
            }
          }
        } else if (unwrapMode == UnwrapMode::AttemptFullUnwrapWithLookup) {
          // TODO this isOriginal is a bottleneck, the new mapping of
          // knownRecompute should be precomputed and maintained to lookup
          // instead
          Instruction *orig = isOriginal(inst);
          // If a given value has been chosen to be cached, do not compute the
          // operands to unwrap it, instead simply emit a placeholder to be
          // replaced by the cache load later. This placeholder should only be
          // returned when the original value would be recomputed (e.g. this
          // function would not return null). See note below about the condition
          // as applied to this case.
          if (orig) {
            auto found = knownRecomputeHeuristic.find(orig);
            if (found != knownRecomputeHeuristic.end()) {
              if (!found->second) {
                if (mode == DerivativeMode::ReverseModeCombined) {
                  // Don't unnecessarily cache a value if the caching
                  // heuristic says we should preserve this precise (and not
                  // an lcssa wrapped) value
                  if (!isOriginalBlock(*BuilderM.GetInsertBlock())) {
                    Value *nval = inst;
                    if (scope)
                      nval = fixLCSSA(inst, scope);
                    if (nval == inst)
                      goto endCheck;
                  }
                } else {
                  // Note that this logic (original load must dominate or
                  // alternatively be in the reverse block) is only valid iff
                  // when applicable (here if in split mode), an overwritten
                  // load cannot be hoisted outside of a loop to be used as a
                  // loop limit. This optimization is currently done in the
                  // combined mode (e.g. if a load isn't modified between a
                  // prior insertion point and the actual load, it is legal to
                  // recompute).
                  if (!isOriginalBlock(*BuilderM.GetInsertBlock()) ||
                      DT.dominates(inst, &*BuilderM.GetInsertPoint())) {
                    assert(inst->getParent()->getParent() == newFunc);
                    auto placeholder = BuilderM.CreatePHI(
                        val->getType(), 0,
                        val->getName() + "_krcAFUWLreplacement");
                    unwrappedLoads[placeholder] = inst;
                    SmallVector<Metadata *, 1> avail;
                    for (auto pair : available)
                      if (pair.second)
                        avail.push_back(
                            MDNode::get(placeholder->getContext(),
                                        {ValueAsMetadata::get(
                                             const_cast<Value *>(pair.first)),
                                         ValueAsMetadata::get(pair.second)}));
                    placeholder->setMetadata(
                        "enzyme_available",
                        MDNode::get(placeholder->getContext(), avail));
                    if (!permitCache)
                      return placeholder;
                    return unwrap_cache[BuilderM.GetInsertBlock()][idx.first]
                                       [idx.second] = placeholder;
                  }
                }
              }
            }
          }
        } else if (unwrapMode != UnwrapMode::LegalFullUnwrapNoTapeReplace &&
                   mode != DerivativeMode::ReverseModeCombined) {
          // TODO this isOriginal is a bottleneck, the new mapping of
          // knownRecompute should be precomputed and maintained to lookup
          // instead

          // If a given value has been chosen to be cached, do not compute the
          // operands to unwrap it if it is not legal to do so. This prevents
          // the creation of unused versions of the instruction's operand, which
          // may be assumed to never be used and thus cause an error when they
          // are inadvertantly cached.
          Value *orig = isOriginal(val);
          if (orig && knownRecomputeHeuristic.find(orig) !=
                          knownRecomputeHeuristic.end()) {
            if (!knownRecomputeHeuristic[orig]) {
              return nullptr;
            }
          }
        }
      }
    }

#define getOpFullest(Builder, vtmp, frominst, lookupInst, check)               \
  ({                                                                           \
    Value *v = vtmp;                                                           \
    Type *vty = v->getType();                                                  \
    BasicBlock *origParent = frominst;                                         \
    Value *___res;                                                             \
    if (unwrapMode == UnwrapMode::LegalFullUnwrap ||                           \
        unwrapMode == UnwrapMode::LegalFullUnwrapNoTapeReplace ||              \
        unwrapMode == UnwrapMode::AttemptFullUnwrap ||                         \
        unwrapMode == UnwrapMode::AttemptFullUnwrapWithLookup) {               \
      if (v == val)                                                            \
        ___res = nullptr;                                                      \
      else                                                                     \
        ___res = unwrapM(v, Builder, available, unwrapMode, origParent,        \
                         permitCache, failed);                                 \
      if (!___res && unwrapMode == UnwrapMode::AttemptFullUnwrapWithLookup) {  \
        bool noLookup = false;                                                 \
        auto found = available.find(v);                                        \
        if (found != available.end() && !found->second)                        \
          noLookup = true;                                                     \
        if (auto opinst = dyn_cast<Instruction>(v))                            \
          if (isOriginalBlock(*Builder.GetInsertBlock())) {                    \
            if (!DT.dominates(opinst, &*Builder.GetInsertPoint()))             \
              noLookup = true;                                                 \
          }                                                                    \
        origParent = lookupInst;                                               \
        if (!noLookup)                                                         \
          ___res = lookupM(v, Builder, available, v != val, origParent);       \
      }                                                                        \
      if (___res)                                                              \
        assert(___res->getType() == vty && "uw");                              \
    } else {                                                                   \
      origParent = lookupInst;                                                 \
      assert(unwrapMode == UnwrapMode::AttemptSingleUnwrap);                   \
      auto found = available.find(v);                                          \
      if (found != available.end() && !found->second)                          \
        ___res = nullptr;                                                      \
      else {                                                                   \
        ___res = lookupM(v, Builder, available, v != val, origParent);         \
        if (___res && ___res->getType() != vty) {                              \
          llvm::errs() << *newFunc << "\n";                                    \
          llvm::errs() << " v = " << *v << " res = " << *___res << "\n";       \
        }                                                                      \
        if (___res)                                                            \
          assert(___res->getType() == vty && "lu");                            \
      }                                                                        \
    }                                                                          \
    ___res;                                                                    \
  })
#define getOpFull(Builder, vtmp, frominst)                                     \
  ({                                                                           \
    BasicBlock *parent = scope;                                                \
    if (parent == nullptr)                                                     \
      if (auto originst = dyn_cast<Instruction>(val))                          \
        parent = originst->getParent();                                        \
    getOpFullest(Builder, vtmp, frominst, parent, true);                       \
  })
#define getOpUnchecked(vtmp)                                                   \
  ({                                                                           \
    BasicBlock *parent = scope;                                                \
    getOpFullest(BuilderM, vtmp, parent, parent, false);                       \
  })
#define getOp(vtmp)                                                            \
  ({                                                                           \
    BasicBlock *parent = scope;                                                \
    if (parent == nullptr)                                                     \
      if (auto originst = dyn_cast<Instruction>(val))                          \
        parent = originst->getParent();                                        \
    getOpFullest(BuilderM, vtmp, parent, parent, true);                        \
  })

  if (isa<Argument>(val) || isa<Constant>(val)) {
    return val;
  } else if (auto op = dyn_cast<FreezeInst>(val)) {
    auto op0 = getOp(op->getOperand(0));
    if (op0 == nullptr)
      goto endCheck;
    auto toreturn = BuilderM.CreateFreeze(op0, op->getName() + "_unwrap");
    if (auto newi = dyn_cast<Instruction>(toreturn)) {
      newi->copyIRFlags(op);
      unwrappedLoads[newi] = val;
    }
    if (permitCache)
      unwrap_cache[BuilderM.GetInsertBlock()][idx.first][idx.second] = toreturn;
    assert(val->getType() == toreturn->getType());
    return toreturn;
  } else if (auto op = dyn_cast<CastInst>(val)) {
    auto op0 = getOp(op->getOperand(0));
    if (op0 == nullptr)
      goto endCheck;
    auto toreturn = BuilderM.CreateCast(op->getOpcode(), op0, op->getDestTy(),
                                        op->getName() + "_unwrap");
    if (auto newi = dyn_cast<Instruction>(toreturn)) {
      newi->copyIRFlags(op);
      unwrappedLoads[newi] = val;
      if (newi->getParent()->getParent() != op->getParent()->getParent())
        newi->setDebugLoc(nullptr);
    }
    if (permitCache)
      unwrap_cache[BuilderM.GetInsertBlock()][idx.first][idx.second] = toreturn;
    assert(val->getType() == toreturn->getType());
    return toreturn;
  } else if (auto op = dyn_cast<ExtractValueInst>(val)) {
    auto op0 = getOp(op->getAggregateOperand());
    if (op0 == nullptr)
      goto endCheck;
    auto toreturn = BuilderM.CreateExtractValue(op0, op->getIndices(),
                                                op->getName() + "_unwrap");
    if (permitCache)
      unwrap_cache[BuilderM.GetInsertBlock()][idx.first][idx.second] = toreturn;
    if (auto newi = dyn_cast<Instruction>(toreturn)) {
      newi->copyIRFlags(op);
      unwrappedLoads[newi] = val;
      if (newi->getParent()->getParent() != op->getParent()->getParent())
        newi->setDebugLoc(nullptr);
    }
    assert(val->getType() == toreturn->getType());
    return toreturn;
  } else if (auto op = dyn_cast<InsertValueInst>(val)) {
    // Unwrapped Aggregate, Indices, parent
    SmallVector<std::tuple<Value *, ArrayRef<unsigned>, InsertValueInst *>, 1>
        insertElements;

    Value *agg = op;
    while (auto op1 = dyn_cast<InsertValueInst>(agg)) {
      if (Value *orig = isOriginal(op1)) {
        if (knownRecomputeHeuristic.count(orig)) {
          if (!knownRecomputeHeuristic[orig]) {
            break;
          }
        }
      }
      Value *valOp = op1->getInsertedValueOperand();
      valOp = getOp(valOp);
      if (valOp == nullptr)
        goto endCheck;
      insertElements.push_back({valOp, op1->getIndices(), op1});
      agg = op1->getAggregateOperand();
    }

    Value *toreturn = getOp(agg);
    if (toreturn == nullptr)
      goto endCheck;
    for (auto &&[valOp, idcs, parent] : reverse(insertElements)) {
      toreturn = BuilderM.CreateInsertValue(toreturn, valOp, idcs,
                                            parent->getName() + "_unwrap");

      if (permitCache)
        unwrap_cache[BuilderM.GetInsertBlock()][parent][idx.second] = toreturn;
      if (auto newi = dyn_cast<Instruction>(toreturn)) {
        newi->copyIRFlags(parent);
        unwrappedLoads[newi] = val;
        if (newi->getParent()->getParent() != parent->getParent()->getParent())
          newi->setDebugLoc(nullptr);
      }
    }

    assert(val->getType() == toreturn->getType());
    return toreturn;
  } else if (auto op = dyn_cast<ExtractElementInst>(val)) {
    auto op0 = getOp(op->getOperand(0));
    if (op0 == nullptr)
      goto endCheck;
    auto op1 = getOp(op->getOperand(1));
    if (op1 == nullptr)
      goto endCheck;
    auto toreturn =
        BuilderM.CreateExtractElement(op0, op1, op->getName() + "_unwrap");
    if (permitCache)
      unwrap_cache[BuilderM.GetInsertBlock()][idx.first][idx.second] = toreturn;
    if (auto newi = dyn_cast<Instruction>(toreturn)) {
      newi->copyIRFlags(op);
      unwrappedLoads[newi] = val;
      if (newi->getParent()->getParent() != op->getParent()->getParent())
        newi->setDebugLoc(nullptr);
    }
    assert(val->getType() == toreturn->getType());
    return toreturn;
  } else if (auto op = dyn_cast<InsertElementInst>(val)) {
    auto op0 = getOp(op->getOperand(0));
    if (op0 == nullptr)
      goto endCheck;
    auto op1 = getOp(op->getOperand(1));
    if (op1 == nullptr)
      goto endCheck;
    auto op2 = getOp(op->getOperand(2));
    if (op2 == nullptr)
      goto endCheck;
    auto toreturn =
        BuilderM.CreateInsertElement(op0, op1, op2, op->getName() + "_unwrap");
    if (permitCache)
      unwrap_cache[BuilderM.GetInsertBlock()][idx.first][idx.second] = toreturn;
    if (auto newi = dyn_cast<Instruction>(toreturn)) {
      newi->copyIRFlags(op);
      unwrappedLoads[newi] = val;
      if (newi->getParent()->getParent() != op->getParent()->getParent())
        newi->setDebugLoc(nullptr);
    }
    assert(val->getType() == toreturn->getType());
    return toreturn;
  } else if (auto op = dyn_cast<ShuffleVectorInst>(val)) {
    auto op0 = getOp(op->getOperand(0));
    if (op0 == nullptr)
      goto endCheck;
    auto op1 = getOp(op->getOperand(1));
    if (op1 == nullptr)
      goto endCheck;
    auto toreturn = BuilderM.CreateShuffleVector(
        op0, op1, op->getShuffleMaskForBitcode(), op->getName() + "'_unwrap");
    if (permitCache)
      unwrap_cache[BuilderM.GetInsertBlock()][idx.first][idx.second] = toreturn;
    if (auto newi = dyn_cast<Instruction>(toreturn)) {
      newi->copyIRFlags(op);
      unwrappedLoads[newi] = val;
      if (newi->getParent()->getParent() != op->getParent()->getParent())
        newi->setDebugLoc(nullptr);
    }
    assert(val->getType() == toreturn->getType());
    return toreturn;
  } else if (auto op = dyn_cast<BinaryOperator>(val)) {
    auto op0 = getOp(op->getOperand(0));
    if (op0 == nullptr)
      goto endCheck;
    auto op1 = getOp(op->getOperand(1));
    if (op1 == nullptr)
      goto endCheck;
    if (op0->getType() != op1->getType()) {
      llvm::errs() << " op: " << *op << " op0: " << *op0 << " op1: " << *op1
                   << " p0: " << *op->getOperand(0)
                   << "  p1: " << *op->getOperand(1) << "\n";
    }
    assert(op0->getType() == op1->getType());
    auto toreturn = BuilderM.CreateBinOp(op->getOpcode(), op0, op1,
                                         op->getName() + "_unwrap");
    if (auto newi = dyn_cast<Instruction>(toreturn)) {
      newi->copyIRFlags(op);
      unwrappedLoads[newi] = val;
      if (newi->getParent()->getParent() != op->getParent()->getParent())
        newi->setDebugLoc(nullptr);
    }
    if (permitCache)
      unwrap_cache[BuilderM.GetInsertBlock()][idx.first][idx.second] = toreturn;
    assert(val->getType() == toreturn->getType());
    return toreturn;
  } else if (auto op = dyn_cast<ICmpInst>(val)) {
    auto op0 = getOp(op->getOperand(0));
    if (op0 == nullptr)
      goto endCheck;
    auto op1 = getOp(op->getOperand(1));
    if (op1 == nullptr)
      goto endCheck;
    auto toreturn = BuilderM.CreateICmp(op->getPredicate(), op0, op1,
                                        op->getName() + "_unwrap");
    if (auto newi = dyn_cast<Instruction>(toreturn)) {
      newi->copyIRFlags(op);
      unwrappedLoads[newi] = val;
      if (newi->getParent()->getParent() != op->getParent()->getParent())
        newi->setDebugLoc(nullptr);
    }
    if (permitCache)
      unwrap_cache[BuilderM.GetInsertBlock()][idx.first][idx.second] = toreturn;
    assert(val->getType() == toreturn->getType());
    return toreturn;
  } else if (auto op = dyn_cast<FCmpInst>(val)) {
    auto op0 = getOp(op->getOperand(0));
    if (op0 == nullptr)
      goto endCheck;
    auto op1 = getOp(op->getOperand(1));
    if (op1 == nullptr)
      goto endCheck;
    auto toreturn = BuilderM.CreateFCmp(op->getPredicate(), op0, op1,
                                        op->getName() + "_unwrap");
    if (auto newi = dyn_cast<Instruction>(toreturn)) {
      newi->copyIRFlags(op);
      unwrappedLoads[newi] = val;
      if (newi->getParent()->getParent() != op->getParent()->getParent())
        newi->setDebugLoc(nullptr);
    }
    if (permitCache)
      unwrap_cache[BuilderM.GetInsertBlock()][idx.first][idx.second] = toreturn;
    assert(val->getType() == toreturn->getType());
    return toreturn;
  } else if (isa<FPMathOperator>(val) &&
             cast<FPMathOperator>(val)->getOpcode() == Instruction::FNeg) {
    auto op = cast<FPMathOperator>(val);
    auto op0 = getOp(op->getOperand(0));
    if (op0 == nullptr)
      goto endCheck;
    auto toreturn = BuilderM.CreateFNeg(op0, op->getName() + "_unwrap");
    if (auto newi = dyn_cast<Instruction>(toreturn)) {
      newi->copyIRFlags(op);
      unwrappedLoads[newi] = val;
      if (newi->getParent()->getParent() !=
          cast<Instruction>(val)->getParent()->getParent())
        newi->setDebugLoc(nullptr);
    }
    if (permitCache)
      unwrap_cache[BuilderM.GetInsertBlock()][idx.first][idx.second] = toreturn;
    assert(val->getType() == toreturn->getType());
    return toreturn;
  } else if (auto op = dyn_cast<SelectInst>(val)) {
    auto op0 = getOp(op->getOperand(0));
    if (op0 == nullptr)
      goto endCheck;
    auto op1 = getOp(op->getOperand(1));
    if (op1 == nullptr)
      goto endCheck;
    auto op2 = getOp(op->getOperand(2));
    if (op2 == nullptr)
      goto endCheck;
    auto toreturn =
        BuilderM.CreateSelect(op0, op1, op2, op->getName() + "_unwrap");
    if (auto newi = dyn_cast<Instruction>(toreturn)) {
      newi->copyIRFlags(op);
      unwrappedLoads[newi] = val;
      if (newi->getParent()->getParent() != op->getParent()->getParent())
        newi->setDebugLoc(nullptr);
    }
    if (permitCache)
      unwrap_cache[BuilderM.GetInsertBlock()][idx.first][idx.second] = toreturn;
    assert(val->getType() == toreturn->getType());
    return toreturn;
  } else if (auto inst = dyn_cast<GetElementPtrInst>(val)) {
    auto ptr = getOp(inst->getPointerOperand());
    if (ptr == nullptr)
      goto endCheck;
    SmallVector<Value *, 4> ind;
    // llvm::errs() << "inst: " << *inst << "\n";
    for (unsigned i = 0; i < inst->getNumIndices(); ++i) {
      Value *a = inst->getOperand(1 + i);
      auto op = getOp(a);
      if (op == nullptr)
        goto endCheck;
      ind.push_back(op);
    }
    auto toreturn = BuilderM.CreateGEP(inst->getSourceElementType(), ptr, ind,
                                       inst->getName() + "_unwrap");
    if (isa<GetElementPtrInst>(toreturn))
      cast<GetElementPtrInst>(toreturn)->setIsInBounds(inst->isInBounds());
    if (auto newi = dyn_cast<Instruction>(toreturn)) {
      newi->copyIRFlags(inst);
      unwrappedLoads[newi] = val;
      if (newi->getParent()->getParent() != inst->getParent()->getParent())
        newi->setDebugLoc(nullptr);
    }
    if (permitCache)
      unwrap_cache[BuilderM.GetInsertBlock()][idx.first][idx.second] = toreturn;
    assert(val->getType() == toreturn->getType());
    return toreturn;
  } else if (auto load = dyn_cast<LoadInst>(val)) {
    // A cached load need not dominate this use (custom-rule return fields
    // can be produced on only one forward path). Use the normal lookup
    // fallback instead of returning the forward instruction or reloading it.
    if (load->getMetadata("enzyme_mustcache"))
      goto endCheck;

    if (load->getMetadata("enzyme_noneedunwrap"))
      return load;

    bool legalMove = unwrapMode == UnwrapMode::LegalFullUnwrap ||
                     unwrapMode == UnwrapMode::LegalFullUnwrapNoTapeReplace;
    if (!legalMove) {
      BasicBlock *parent = nullptr;
      if (isOriginalBlock(*BuilderM.GetInsertBlock()))
        parent = BuilderM.GetInsertBlock();
      if (!parent ||
          LI.getLoopFor(parent) == LI.getLoopFor(load->getParent()) ||
          DT.dominates(load, parent)) {
        legalMove = legalRecompute(load, available, &BuilderM);
      } else {
        legalMove =
            legalRecompute(load, available, &BuilderM, /*reverse*/ false,
                           /*legalRecomputeCache*/ false);
      }
      // legalRecompute treats every load of a rematerializable allocation as
      // reloadable, which holds only within the loop that rematerializes it.
      if (legalMove &&
          isRematerializedLoadOutsideLoop(load, BuilderM.GetInsertBlock()))
        legalMove = false;
    }
    if (!legalMove) {
      auto &warnMap = UnwrappedWarnings[load];
      if (!warnMap.count(BuilderM.GetInsertBlock())) {
        EmitWarning("UncacheableUnwrap", *load, "Load cannot be unwrapped ",
                    *load, " in ", BuilderM.GetInsertBlock()->getName(), " - ",
                    BuilderM.GetInsertBlock()->getParent()->getName(), " mode ",
                    unwrapMode);
        warnMap.insert(BuilderM.GetInsertBlock());
      }
      goto endCheck;
    }

    Value *pidx = getOp(load->getOperand(0));

    if (pidx == nullptr) {
      goto endCheck;
    }

    if (pidx->getType() != load->getOperand(0)->getType()) {
      llvm::errs() << "load: " << *load << "\n";
      llvm::errs() << "load->getOperand(0): " << *load->getOperand(0) << "\n";
      llvm::errs() << "idx: " << *pidx << " unwrapping: " << *val
                   << " mode=" << unwrapMode << "\n";
    }
    assert(pidx->getType() == load->getOperand(0)->getType());

    auto toreturn =
        BuilderM.CreateLoad(load->getType(), pidx, load->getName() + "_unwrap");
    llvm::SmallVector<unsigned int, 9> ToCopy2(MD_ToCopy);
    ToCopy2.push_back(LLVMContext::MD_noalias);
    ToCopy2.push_back(LLVMContext::MD_alias_scope);
    toreturn->copyMetadata(*load, ToCopy2);
    toreturn->copyIRFlags(load);
    // A load from the tape that took the place of a load of the program still
    // reads the tape.
    if (load->getParent()->getParent() == newFunc && !isCacheAccess(load))
      if (auto orig = isOriginal(load)) {
        SmallVector<Metadata *, 1> scopeMD = {
            getDerivativeAliasScope(orig->getOperand(0), -1)};
        if (auto prev = orig->getMetadata(LLVMContext::MD_alias_scope)) {
          for (auto &M : cast<MDNode>(prev)->operands()) {
            scopeMD.push_back(M);
          }
        }
        auto scope = MDNode::get(orig->getContext(), scopeMD);
        toreturn->setMetadata(LLVMContext::MD_alias_scope, scope);

        SmallVector<Metadata *, 1> MDs;
        for (size_t j = 0; j < getWidth(); j++) {
          MDs.push_back(getDerivativeAliasScope(orig->getOperand(0), j));
        }
        if (auto prev = orig->getMetadata(LLVMContext::MD_noalias)) {
          for (auto &M : cast<MDNode>(prev)->operands()) {
            MDs.push_back(M);
          }
        }
        auto noscope = MDNode::get(orig->getContext(), MDs);
        toreturn->setMetadata(LLVMContext::MD_noalias, noscope);
      }
    unwrappedLoads[toreturn] = load;
    if (toreturn->getParent()->getParent() != load->getParent()->getParent())
      toreturn->setDebugLoc(nullptr);
    else
      toreturn->setDebugLoc(getNewFromOriginal(load->getDebugLoc()));
    toreturn->setAlignment(load->getAlign());
    toreturn->setVolatile(load->isVolatile());
    toreturn->setOrdering(load->getOrdering());
    toreturn->setSyncScopeID(load->getSyncScopeID());
    if (toreturn->getParent()->getParent() != load->getParent()->getParent())
      toreturn->setDebugLoc(nullptr);
    else
      toreturn->setDebugLoc(getNewFromOriginal(load->getDebugLoc()));
    toreturn->setMetadata(LLVMContext::MD_tbaa,
                          load->getMetadata(LLVMContext::MD_tbaa));
    auto invar_group = load->getMetadata(LLVMContext::MD_invariant_group);
    if (!invar_group) {
      bool legal = true;
      if (load->getParent()->getParent() != newFunc)
        legal = false;
      else if (auto norig = isOriginal(load))
        for (const auto &pair : rematerializableAllocations) {
          for (auto V : pair.second.loads)
            if (V == norig) {
              legal = false;
              break;
            }
          if (!legal)
            break;
        }
      if (legal) {
        invar_group = MDNode::getDistinct(load->getContext(), {});
        setInvariantGroup(load, invar_group);
      }
    }
    setInvariantGroup(toreturn, invar_group);
    // TODO adding to cache only legal if no alias of any future writes
    if (permitCache)
      unwrap_cache[BuilderM.GetInsertBlock()][idx.first][idx.second] = toreturn;
    assert(val->getType() == toreturn->getType());
    return toreturn;
  } else if (auto op = dyn_cast<CallInst>(val)) {

    bool legalMove = unwrapMode == UnwrapMode::LegalFullUnwrap ||
                     unwrapMode == UnwrapMode::LegalFullUnwrapNoTapeReplace;
    if (!legalMove) {
      legalMove = legalRecompute(op, available, &BuilderM);
    }
    if (!legalMove)
      goto endCheck;

    SmallVector<Value *, 4> args;
#if LLVM_VERSION_MAJOR >= 14
    for (unsigned i = 0; i < op->arg_size(); ++i)
#else
    for (unsigned i = 0; i < op->getNumArgOperands(); ++i)
#endif
    {
      args.push_back(getOp(op->getArgOperand(i)));
      if (args[i] == nullptr)
        goto endCheck;
    }

    Value *fn = getOp(op->getCalledOperand());
    if (fn == nullptr)
      goto endCheck;

    auto toreturn =
        cast<CallInst>(BuilderM.CreateCall(op->getFunctionType(), fn, args));
    toreturn->copyIRFlags(op);
    toreturn->setAttributes(op->getAttributes());
    toreturn->setCallingConv(op->getCallingConv());
    toreturn->setTailCallKind(op->getTailCallKind());
    markEmittedLibMCall(toreturn);
    if (toreturn->getParent()->getParent() == op->getParent()->getParent())
      toreturn->setDebugLoc(getNewFromOriginal(op->getDebugLoc()));
    else
      toreturn->setDebugLoc(nullptr);
    if (permitCache)
      unwrap_cache[BuilderM.GetInsertBlock()][idx.first][idx.second] = toreturn;
    unwrappedLoads[toreturn] = val;
    return toreturn;
  } else if (auto phi = dyn_cast<PHINode>(val)) {
    if (phi->getNumIncomingValues() == 0) {
      auto uninverted = hasUninverted(phi);
      if (uninverted) {

        // This is a placeholder shadow for a load, rather than falling
        // back to the uncached variant, use the proper procedure for
        // an inverted load
        if (auto dli = dyn_cast<LoadInst>(uninverted)) {
          // Almost identical code to unwrap load (replacing use of shadow
          // where appropriate)
          if (dli->getMetadata("enzyme_noneedunwrap"))
            return dli;

          bool legalMove =
              unwrapMode == UnwrapMode::LegalFullUnwrap ||
              unwrapMode == UnwrapMode::LegalFullUnwrapNoTapeReplace;
          if (!legalMove) {
            // TODO actually consider whether this is legal to move to the new
            // location, rather than recomputable anywhere
            legalMove = legalRecompute(dli, available, &BuilderM);
          }
          if (!legalMove) {
            auto &warnMap = UnwrappedWarnings[phi];
            if (!warnMap.count(BuilderM.GetInsertBlock())) {
              EmitWarning("UncacheableUnwrap", *dli,
                          "Differential Load cannot be unwrapped ", *dli,
                          " in ", BuilderM.GetInsertBlock()->getName(),
                          " mode ", unwrapMode);
              warnMap.insert(BuilderM.GetInsertBlock());
            }
            return nullptr;
          }

          Value *pidx = nullptr;

          if (isOriginalBlock(*BuilderM.GetInsertBlock())) {
            pidx = invertPointerM(dli->getOperand(0), BuilderM);
          } else {
            pidx = lookupM(invertPointerM(dli->getOperand(0), BuilderM),
                           BuilderM, available,
                           /*tryLegalRecomputeCheck*/ true, scope);
          }

          if (pidx == nullptr)
            goto endCheck;

          if (pidx->getType() != getShadowType(dli->getOperand(0)->getType())) {
            llvm::errs() << "dli: " << *dli << "\n";
            llvm::errs() << "dli->getOperand(0): " << *dli->getOperand(0)
                         << "\n";
            llvm::errs() << "pidx: " << *pidx << "\n";
          }
          assert(pidx->getType() ==
                 getShadowType(dli->getOperand(0)->getType()));

          size_t s_idx = 0;
          Value *toreturn = applyChainRule(
              dli->getType(), BuilderM,
              [&](Value *pidx) {
                auto toreturn = BuilderM.CreateLoad(dli->getType(), pidx,
                                                    phi->getName() + "_unwrap");
                if (auto newi = dyn_cast<Instruction>(toreturn)) {
                  newi->copyIRFlags(dli);
                  unwrappedLoads[toreturn] = dli;
                }
                toreturn->setAlignment(dli->getAlign());
                toreturn->setVolatile(dli->isVolatile());
                toreturn->setOrdering(dli->getOrdering());
                toreturn->setSyncScopeID(dli->getSyncScopeID());
                llvm::SmallVector<unsigned int, 9> ToCopy2(MD_ToCopy);
                toreturn->copyMetadata(*dli, ToCopy2);
                SmallVector<Metadata *, 1> scopeMD = {
                    getDerivativeAliasScope(dli->getOperand(0), s_idx)};
                if (auto prev = dli->getMetadata(LLVMContext::MD_alias_scope)) {
                  for (auto &M : cast<MDNode>(prev)->operands()) {
                    scopeMD.push_back(M);
                  }
                }
                auto scope = MDNode::get(dli->getContext(), scopeMD);
                toreturn->setMetadata(LLVMContext::MD_alias_scope, scope);

                SmallVector<Metadata *, 1> MDs;
                for (ssize_t j = -1; j < getWidth(); j++) {
                  if (j != (ssize_t)s_idx)
                    MDs.push_back(
                        getDerivativeAliasScope(dli->getOperand(0), j));
                }
                if (auto prev = dli->getMetadata(LLVMContext::MD_noalias)) {
                  for (auto &M : cast<MDNode>(prev)->operands()) {
                    MDs.push_back(M);
                  }
                }
                if (MDs.size()) {
                  auto noscope = MDNode::get(dli->getContext(), MDs);
                  toreturn->setMetadata(LLVMContext::MD_noalias, noscope);
                }
                toreturn->setDebugLoc(getNewFromOriginal(dli->getDebugLoc()));
                s_idx++;
                return toreturn;
              },
              pidx);

          // TODO adding to cache only legal if no alias of any future writes
          if (permitCache)
            unwrap_cache[BuilderM.GetInsertBlock()][idx.first][idx.second] =
                toreturn;
          assert(val->getType() == toreturn->getType());
          return toreturn;
        }

        if (auto dli = dyn_cast<Instruction>(uninverted)) {
          if (hasNoCache(dli)) {
            auto found = invertedPointers.find(uninverted);
            assert(found != invertedPointers.end());
            assert(found->second == phi);
            invertedPointers.erase(found);
            auto ip = invertPointerM(dli, BuilderM);
            replaceAWithB(phi, ip);
            erase(phi);
            return unwrapM(ip, BuilderM, available, unwrapMode, scope,
                           permitCache, failed);
          }
        }
      }

      goto endCheck;
    }
    assert(phi->getNumIncomingValues() != 0);

    // As in lookupM, a merge outside all loops that dominates every return
    // is already available in the combined reverse pass. Rebuilding both a
    // branch condition and its incoming values can expand the same prefix
    // repeatedly under different predecessor scopes (e.g. a loop bound).
    // Keep explicit substitutions and register reduction on the usual path.
    if (unwrapMode == UnwrapMode::AttemptFullUnwrapWithLookup &&
        mode == DerivativeMode::ReverseModeCombined && available.empty() &&
        !EnzymeRegisterReduce && !isOriginalBlock(*BuilderM.GetInsertBlock()) &&
        BuilderM.GetInsertBlock() != inversionAllocs) {
      if (auto *orig = isOriginal(phi)) {
        auto *def = orig->getParent();
        if (!OrigLI->getLoopFor(def) && BlocksDominatingAllReturns.count(def))
          return phi;
      }
    }

    // If requesting loop bound and are requesting the total size.
    // Rather than generating a new lcssa variable, use the existing loop exact
    // bound var
    BasicBlock *ivctx = scope;
    if (!ivctx)
      ivctx = BuilderM.GetInsertBlock();
    if (newFunc == ivctx->getParent() && !isOriginalBlock(*ivctx)) {
      ivctx = originalForReverseBlock(*ivctx);
    }
    if ((ivctx == phi->getParent() || DT.dominates(phi, ivctx)) &&
        (!isOriginalBlock(*BuilderM.GetInsertBlock()) ||
         DT.dominates(phi, &*BuilderM.GetInsertPoint()))) {
      LoopContext lc;
      bool loopVar = false;
      if (getContext(phi->getParent(), lc) && lc.var == phi) {
        loopVar = true;
      } else {
        Value *V = nullptr;
        bool legal = true;
        for (auto &val : phi->incoming_values()) {
          if (isa<UndefValue>(val))
            continue;
          if (V == nullptr)
            V = val;
          else if (V != val) {
            legal = false;
            break;
          }
        }
        if (legal) {
          if (auto I = dyn_cast_or_null<PHINode>(V)) {
            if (getContext(I->getParent(), lc) && lc.var == I) {
              loopVar = true;
            }
          }
        }
      }
      if (loopVar) {
        if (!lc.dynamic) {
          Value *lim = getOp(lc.trueLimit);
          if (lim) {
            unwrap_cache[BuilderM.GetInsertBlock()][idx.first][idx.second] =
                lim;
            return lim;
          }
        } else if (unwrapMode == UnwrapMode::AttemptFullUnwrapWithLookup &&
                   reverseBlocks.size() > 0) {
          Value *lim = lookupExitedLoopLimit(lc, BuilderM, ivctx, available);
          unwrap_cache[BuilderM.GetInsertBlock()][idx.first][idx.second] = lim;
          return lim;
        }
      }
    }

    auto parent = phi->getParent();

    // Don't attempt to unroll a loop induction variable in other
    // circumstances
    std::set<BasicBlock *> prevIteration;
    BasicBlock *origParent = isOriginal(parent);
    assert(origParent);
    if (OrigLI->isLoopHeader(origParent)) {
      if (phi->getNumIncomingValues() != 2) {
        assert(unwrapMode != UnwrapMode::LegalFullUnwrap);
        goto endCheck;
      }
      auto OrigL = OrigLI->getLoopFor(origParent);
      for (auto PH : predecessors(parent)) {
        BasicBlock *origPH = isOriginal(PH);
        assert(origPH);
        if (OrigL->contains(origPH))
          prevIteration.insert(PH);
      }
      if (prevIteration.size() && !legalRecompute(phi, available, &BuilderM)) {
        assert(unwrapMode != UnwrapMode::LegalFullUnwrap);
        goto endCheck;
      }
    }
    for (auto &val : phi->incoming_values()) {
      auto inst = dyn_cast<Instruction>(val);
      if (!inst)
        continue;
      // inversionAllocs is merged into the entry block, so its values are in
      // no loop.
      if (inversionAllocs && inst->getParent() == inversionAllocs)
        continue;
      auto origInstParent = isOriginal(inst->getParent());
      assert(origInstParent);
      const llvm::Loop *InstLoop = OrigLI->getLoopFor(origInstParent);
      if (!InstLoop) {
        continue;
      }
      bool isParentLoop = false;
      for (const llvm::Loop *L = OrigLI->getLoopFor(origParent); L;
           L = L->getParentLoop()) {
        if (L == InstLoop) {
          isParentLoop = true;
          break;
        }
      }
      if (isParentLoop)
        continue;
      if (unwrapMode == UnwrapMode::LegalFullUnwrap) {
        llvm::errs() << " module: " << *newFunc->getParent() << "\n";
        llvm::errs() << " newFunc: " << *newFunc << "\n";
        llvm::errs() << " parent: " << *parent << "\n";
        llvm::errs() << " val: " << *val << "\n";
      }
      assert(unwrapMode != UnwrapMode::LegalFullUnwrap);
      goto endCheck;
    }

    if (phi->getNumIncomingValues() == 1) {
      assert(phi->getIncomingValue(0) != phi);
      auto toreturn = getOpUnchecked(phi->getIncomingValue(0));
      if (toreturn == nullptr || toreturn == phi) {
        assert(unwrapMode != UnwrapMode::LegalFullUnwrap);
        goto endCheck;
      }
      assert(val->getType() == toreturn->getType());
      return toreturn;
    }

    // Identical arithmetic on each incoming edge does not depend on which
    // edge was taken. Rebuild it directly, including when the insertion block
    // is already terminated and cannot host a reconstructed branch diamond.
    if (!OrigLI->isLoopHeader(origParent)) {
      if (auto first = dyn_cast<BinaryOperator>(phi->getIncomingValue(0))) {
        bool identical = true;
        for (auto &incoming : phi->incoming_values()) {
          auto other = dyn_cast<BinaryOperator>(incoming);
          if (!other || !first->isIdenticalTo(other)) {
            identical = false;
            break;
          }
        }
        for (auto &operand : first->operands()) {
          if (auto inst = dyn_cast<Instruction>(operand))
            if (!DT.dominates(inst, phi))
              identical = false;
        }
        // Unwrapping can request the value outside the original branch.
        // Do not speculate a potentially trapping operation such as sdiv.
        if (identical && isSafeToSpeculativelyExecute(first)) {
          auto result =
              unwrapM(first, BuilderM, available, unwrapMode,
                      scope ? scope : phi->getParent(), permitCache, failed);
          if (result) {
            if (permitCache)
              unwrap_cache[BuilderM.GetInsertBlock()][idx.first][idx.second] =
                  result;
            return result;
          }
        }
      }
    }

    std::set<BasicBlock *> targetToPreds;
    // Map of function edges to list of values possible
    std::map<std::pair</*pred*/ BasicBlock *, /*successor*/ BasicBlock *>,
             std::set<BasicBlock *>>
        done;
    {
      std::deque<std::tuple<
          std::pair</*pred*/ BasicBlock *, /*successor*/ BasicBlock *>,
          BasicBlock *>>
          Q; // newblock, target

      for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
        Q.push_back(
            std::make_pair(std::make_pair(phi->getIncomingBlock(i), parent),
                           phi->getIncomingBlock(i)));
        targetToPreds.insert(phi->getIncomingBlock(i));
      }

      for (std::tuple<
               std::pair</*pred*/ BasicBlock *, /*successor*/ BasicBlock *>,
               BasicBlock *>
               trace;
           Q.size() > 0;) {
        trace = Q.front();
        Q.pop_front();
        auto edge = std::get<0>(trace);
        auto block = edge.first;
        auto target = std::get<1>(trace);

        if (done[edge].count(target))
          continue;
        done[edge].insert(target);

        if (DT.dominates(block, phi->getParent()))
          continue;

        Loop *blockLoop = LI.getLoopFor(block);

        for (BasicBlock *Pred : predecessors(block)) {
          // Don't go up the backedge as we can use the last value if desired
          // via lcssa
          if (blockLoop && blockLoop->getHeader() == block &&
              blockLoop == LI.getLoopFor(Pred))
            continue;

          Q.push_back(
              std::tuple<std::pair<BasicBlock *, BasicBlock *>, BasicBlock *>(
                  std::make_pair(Pred, block), target));
        }
      }
    }

    std::set<BasicBlock *> blocks;
    for (auto pair : done) {
      const auto &edge = pair.first;
      blocks.insert(edge.first);
    }

    BasicBlock *oldB = BuilderM.GetInsertBlock();
    if (BuilderM.GetInsertPoint() != oldB->end()) {
      assert(unwrapMode != UnwrapMode::LegalFullUnwrap);
      goto endCheck;
    }

    BasicBlock *fwd = oldB;
    bool inReverseBlocks = false;
    if (!isOriginalBlock(*fwd)) {
      auto found = reverseBlockToPrimal.find(oldB);
      if (found == reverseBlockToPrimal.end()) {
        assert(unwrapMode != UnwrapMode::LegalFullUnwrap);
        goto endCheck;
      }
      fwd = found->second;
      inReverseBlocks =
          std::find(reverseBlocks[fwd].begin(), reverseBlocks[fwd].end(),
                    oldB) != reverseBlocks[fwd].end();
    }

    auto eraseBlocks = [&](ArrayRef<BasicBlock *> blocks, BasicBlock *bret) {
      SmallVector<BasicBlock *, 2> revtopo;
      {
        SmallPtrSet<BasicBlock *, 2> seen;
        std::function<void(BasicBlock *)> dfs = [&](BasicBlock *B) {
          if (seen.count(B))
            return;
          seen.insert(B);
          if (hasTerminator(B))
            for (auto S : successors(B))
              if (!seen.count(S))
                dfs(S);
          revtopo.push_back(B);
        };
        for (auto B : blocks)
          dfs(B);
        if (!seen.count(bret))
          revtopo.insert(revtopo.begin(), bret);
      }

      SmallVector<Instruction *, 4> toErase;
      for (auto B : revtopo) {
        if (B == bret)
          continue;
        for (auto &I : llvm::reverse(*B)) {
          toErase.push_back(&I);
        }
        unwrap_cache.erase(B);
        lookup_cache.erase(B);
        if (reverseBlocks.size() > 0) {
          auto tfwd = reverseBlockToPrimal[B];
          assert(tfwd);
          auto rfound = reverseBlocks.find(tfwd);
          assert(rfound != reverseBlocks.end());
          auto &tlst = rfound->second;
          auto found = std::find(tlst.begin(), tlst.end(), B);
          if (found != tlst.end())
            tlst.erase(found);
          reverseBlockToPrimal.erase(B);
        }
      }
      for (auto I : toErase) {
        erase(I);
      }
      for (auto B : revtopo)
        B->eraseFromParent();
    };

    if (targetToPreds.size() == 3) {
      for (auto block : blocks) {
        if (!DT.dominates(block, phi->getParent()))
          continue;
        std::set<BasicBlock *> foundtargets;
        std::set<BasicBlock *> uniqueTargets;
        for (BasicBlock *succ : successors(block)) {
          auto edge = std::make_pair(block, succ);
          for (BasicBlock *target : done[edge]) {
            if (foundtargets.find(target) != foundtargets.end()) {
              goto rnextpair;
            }
            foundtargets.insert(target);
            if (done[edge].size() == 1)
              uniqueTargets.insert(target);
          }
        }
        if (foundtargets.size() != 3)
          goto rnextpair;
        if (uniqueTargets.size() != 1)
          goto rnextpair;

        {
          BasicBlock *subblock = nullptr;
          for (auto block2 : blocks) {
            {
              // Every path to either of the two merged targets must pass
              // through the second split block, i.e. it must dominate both.
              // The predecessor check below only inspects the immediate
              // parents of block2 and misses a bypass edge further up (e.g.
              // the short-circuit in `a || b` when bounds checks add blocks
              // between the `a` test and the `b` load), which would reach one
              // of the targets without ever evaluating block2's condition.
              for (auto target : foundtargets) {
                if (uniqueTargets.find(target) != uniqueTargets.end())
                  continue;
                if (!DT.dominates(block2, target))
                  goto nextblock;
              }

              // The second split block must not have a parent with an edge
              // to a block other than to itself, which can reach any of its
              // two targets.
              for (auto P : predecessors(block2)) {
                for (auto S : successors(P)) {
                  if (S == block2)
                    continue;
                  auto edge = std::make_pair(P, S);
                  if (done.find(edge) != done.end()) {
                    for (auto target : done[edge]) {
                      if (foundtargets.find(target) != foundtargets.end() &&
                          uniqueTargets.find(target) == uniqueTargets.end())
                        goto nextblock;
                    }
                  }
                }
              }
              std::set<BasicBlock *> seen2;
              for (BasicBlock *succ : successors(block2)) {
                auto edge = std::make_pair(block2, succ);
                if (done[edge].size() != 1) {
                  // llvm::errs() << " -- failed from noonesize\n";
                  goto nextblock;
                }
                for (BasicBlock *target : done[edge]) {
                  if (seen2.find(target) != seen2.end()) {
                    // llvm::errs() << " -- failed from not uniqueTargets\n";
                    goto nextblock;
                  }
                  seen2.insert(target);
                  if (foundtargets.find(target) == foundtargets.end()) {
                    // llvm::errs() << " -- failed from not unknown target\n";
                    goto nextblock;
                  }
                  if (uniqueTargets.find(target) != uniqueTargets.end()) {
                    // llvm::errs() << " -- failed from not same target\n";
                    goto nextblock;
                  }
                }
              }
              if (seen2.size() != 2) {
                // llvm::errs() << " -- failed from not 2 seen\n";
                goto nextblock;
              }
              subblock = block2;
              break;
            }
          nextblock:;
          }

          if (subblock == nullptr)
            goto rnextpair;

          {
            auto bi1 = (isAnyBranch(block->getTerminator())
                            ? cast<Instruction>(block->getTerminator())
                            : nullptr);
            if (!bi1) {
              goto endCheck;
            }

            auto cond1 = getOp(getBranchCondition(bi1));
            if (cond1 == nullptr) {
              assert(unwrapMode != UnwrapMode::LegalFullUnwrap);
              goto endCheck;
            }
            auto bi2 = cast<Instruction>(subblock->getTerminator());
            // Only the forward paths into bi2's two successors ran `subblock`.
            // Computing its condition cond2 here, before the branch on cond1,
            // also recomputes it on the path to the third incoming block, from
            // values the forward pass never computed there. That is only safe
            // when every instruction it is recomputed from may be speculated;
            // a recomputed call can throw on those values (Julia's `sqrt` does
            // for a negative argument). Otherwise compute cond2 in `bsplit`
            // below, which only the reverse of the two paths reaches.
            bool cond2BeforeSplit = safeToRecomputeOnAllPaths(
                getBranchCondition(bi2), phi->getParent(), DT);
            Value *cond2 = nullptr;
            if (cond2BeforeSplit) {
              cond2 = getOp(getBranchCondition(bi2));
              if (cond2 == nullptr) {
                assert(unwrapMode != UnwrapMode::LegalFullUnwrap);
                goto endCheck;
              }
            }

            SmallVector<BasicBlock *, 3> predBlocks = {bi2->getSuccessor(0),
                                                       bi2->getSuccessor(1)};
            for (int i = 0; i < 2; i++) {
              auto edge = std::make_pair(block, bi1->getSuccessor(i));
              if (done[edge].size() == 1) {
                predBlocks.push_back(bi1->getSuccessor(i));
              }
            }

            SmallVector<Value *, 2> vals;

            SmallVector<BasicBlock *, 2> blocks;
            SmallVector<BasicBlock *, 2> endingBlocks;

            BasicBlock *bret = BasicBlock::Create(
                val->getContext(), oldB->getName() + "_phimerge", newFunc);

            BasicBlock *bsplit = BasicBlock::Create(
                val->getContext(), oldB->getName() + "_phisplt", newFunc);
            bsplit->moveAfter(oldB);
            if (inReverseBlocks)
              reverseBlocks[fwd].push_back(bsplit);
            reverseBlockToPrimal[bsplit] = fwd;
            BasicBlock *splitEnd = bsplit;
            if (!cond2BeforeSplit) {
              BasicBlock *condBlock = BuilderM.GetInsertBlock();
              inheritCaches(condBlock, bsplit);
              auto condIP = BuilderM.saveIP();
              BuilderM.SetInsertPoint(bsplit);
              cond2 = getOp(getBranchCondition(bi2));
              // Computing cond2 may itself have split `bsplit`: branch on it
              // where that computation ended.
              splitEnd = BuilderM.GetInsertBlock();
              BuilderM.restoreIP(condIP);
              if (cond2 == nullptr) {
                eraseBlocks({bsplit}, bret);
                assert(unwrapMode != UnwrapMode::LegalFullUnwrap);
                goto endCheck;
              }
            }

            BasicBlock *last = splitEnd;

            for (size_t i = 0; i < predBlocks.size(); i++) {
              BasicBlock *valparent = (i < 2) ? subblock : block;
              assert(done.find(std::make_pair(valparent, predBlocks[i])) !=
                     done.end());
              assert(done[std::make_pair(valparent, predBlocks[i])].size() ==
                     1);
              blocks.push_back(BasicBlock::Create(
                  val->getContext(), oldB->getName() + "_phirc", newFunc));
              blocks[i]->moveAfter(last);
              last = blocks[i];
              if (inReverseBlocks)
                reverseBlocks[fwd].push_back(blocks[i]);
              reverseBlockToPrimal[blocks[i]] = fwd;
              IRBuilder<> B(blocks[i]);

              // The reverse of bi2's two successors is entered from
              // `splitEnd`, so it may reuse what computing cond2 there
              // computed. Unwrapping a condition or an incoming value may have
              // ended oldB, so take the block that will branch, not oldB.
              BasicBlock *cacheFrom = (i < 2 && !cond2BeforeSplit)
                                          ? splitEnd
                                          : BuilderM.GetInsertBlock();
              auto PB = *done[std::make_pair(valparent, predBlocks[i])].begin();

              if (auto inst = dyn_cast<Instruction>(
                      phi->getIncomingValueForBlock(PB))) {
                // Recompute the phi computation with the conditional if:
                // 1) the instruction may read from memory AND does not
                //    dominate the current insertion point (thereby
                //    potentially making such recomputation without the
                //    condition illegal)
                // 2) the value is a call or load and option is set to not
                //    speculatively recompute values within a phi
                //            OR
                // 3) the value comes from a previous iteration.
                BasicBlock *nextScope = incomingUnwrapScope(
                    phi, PB, scope ? scope : BuilderM.GetInsertBlock());
                // if (inst->getParent() == nextScope) nextScope =
                // phi->getParent();
                if (prevIteration.count(PB)) {
                  assert(0 && "tri block prev iteration unhandled");
                } else if (!DT.dominates(inst->getParent(), phi->getParent()) ||
                           (!EnzymeSpeculatePHIs &&
                            (isa<CallInst>(inst) || isa<LoadInst>(inst)))) {
                  inheritCaches(cacheFrom, blocks[i]);
                  vals.push_back(getOpFull(B, inst, nextScope));
                } else
                  vals.push_back(getOpFull(BuilderM, inst, nextScope));
              } else
                vals.push_back(
                    getOpFull(BuilderM, phi->getIncomingValueForBlock(PB), PB));

              if (!vals[i]) {
                // `bsplit` last: the value blocks may use what it computed.
                SmallVector<BasicBlock *, 4> toErase(blocks.begin(),
                                                     blocks.end());
                toErase.push_back(bsplit);
                eraseBlocks(toErase, bret);
                assert(unwrapMode != UnwrapMode::LegalFullUnwrap);
                goto endCheck;
              }
              assert(val->getType() == vals[i]->getType());
              B.CreateBr(bret);
              endingBlocks.push_back(B.GetInsertBlock());
            }

            bret->moveAfter(last);

            BasicBlock *branchBlock = BuilderM.GetInsertBlock();
            BuilderM.CreateCondBr(
                cond1,
                (done[std::make_pair(block, bi1->getSuccessor(0))].size() == 1)
                    ? blocks[2]
                    : bsplit,
                (done[std::make_pair(block, bi1->getSuccessor(1))].size() == 1)
                    ? blocks[2]
                    : bsplit);

            BuilderM.SetInsertPoint(splitEnd);
            BuilderM.CreateCondBr(cond2, blocks[0], blocks[1]);

            BuilderM.SetInsertPoint(bret);
            if (inReverseBlocks)
              reverseBlocks[fwd].push_back(bret);
            reverseBlockToPrimal[bret] = fwd;
            auto toret = BuilderM.CreatePHI(val->getType(), vals.size());
            for (size_t i = 0; i < vals.size(); i++)
              toret->addIncoming(vals[i], endingBlocks[i]);
            assert(val->getType() == toret->getType());
            if (permitCache) {
              unwrap_cache[bret][idx.first][idx.second] = toret;
            }
            unwrappedLoads[toret] = val;
            inheritCaches(branchBlock, bret);
            return toret;
          }
        }
      rnextpair:;
      }
    }

    Instruction *equivalentTerminator = nullptr;

    if (prevIteration.size() == 1) {
      if (phi->getNumIncomingValues() == 2) {

        ValueToValueMapTy prevAvailable;
        for (const auto &pair : available)
          prevAvailable.insert(pair);
        LoopContext ctx;
        getContext(parent, ctx);
        // After this loop and others around it, what they computed belongs to
        // their last iterations. The values below are looked up for a block
        // inside of these loops, so they need the indices of all of them.
        if (!isOriginalBlock(*BuilderM.GetInsertBlock()) &&
            !LI.getLoopFor(ctx.header)->contains(fwd)) {
          ValueToValueMapTy atExit;
          for (const auto &pair : available)
            atExit.insert(pair);
          if (!lookupExitedLoopIndices(ctx, BuilderM, fwd, atExit))
            goto endCheck;
          if (atExit.size() != available.size())
            return unwrapM(val, BuilderM, atExit, unwrapMode, scope,
                           permitCache);
        }
        Value *prevIdx;
        if (prevAvailable.count(ctx.var))
          prevIdx = prevAvailable[ctx.var];
        else {
          if (!isOriginalBlock(*BuilderM.GetInsertBlock())) {
            // If we are using the phi in the reverse pass of a block inside the
            // loop itself the previous index variable (aka the previous inc) is
            // equivalent to the current load of antivaralloc
            if (LI.getLoopFor(ctx.header)->contains(fwd)) {
              prevIdx =
                  BuilderM.CreateLoad(ctx.var->getType(), ctx.antivaralloc);
            } else {
              // However, if we are using the phi of the reverse pass of a block
              // outside the loop we must be in the reverse pass of a block
              // after the loop. In which case, the previous index variable (aka
              // previous inc) is the total loop iteration count-1, aka the
              // trueLimit.
              Value *lim = nullptr;
              if (ctx.dynamic) {
                lim = lookupExitedLoopLimit(ctx, BuilderM, fwd, prevAvailable);
              } else {
                // prevAvailable has the index of each loop around this one, so
                // read the limit as in that iteration, not as after the loops.
                lim = lookupM(ctx.trueLimit, BuilderM, prevAvailable,
                              /*tryLegalRecomputeCheck*/ true, ctx.preheader);
              }
              if (!lim)
                goto endCheck;
              prevIdx = lim;
            }
          } else {
            prevIdx = ctx.var;
          }
        }
        // Prevent recursive unroll.
        prevAvailable[phi] = nullptr;
        SmallVector<Value *, 2> vals;

        SmallVector<BasicBlock *, 2> blocks;
        SmallVector<BasicBlock *, 2> endingBlocks;
        BasicBlock *last = oldB;

        BasicBlock *bret = BasicBlock::Create(
            val->getContext(), oldB->getName() + "_phimerge", newFunc);

        SmallVector<BasicBlock *, 2> preds(predecessors(phi->getParent()));

        for (auto tup : llvm::enumerate(preds)) {
          auto i = tup.index();
          BasicBlock *PB = tup.value();
          blocks.push_back(BasicBlock::Create(
              val->getContext(), oldB->getName() + "_phirc", newFunc));
          blocks[i]->moveAfter(last);
          last = blocks[i];
          if (reverseBlocks.size() > 0) {
            if (inReverseBlocks)
              reverseBlocks[fwd].push_back(blocks[i]);
            reverseBlockToPrimal[blocks[i]] = fwd;
          }
          IRBuilder<> B(blocks[i]);

          if (auto inst =
                  dyn_cast<Instruction>(phi->getIncomingValueForBlock(PB))) {
            // Recompute the phi computation with the conditional if:
            // 1) the instruction may read from memory AND does not dominate
            //    the current insertion point (thereby potentially making such
            //    recomputation without the condition illegal)
            // 2) the value is a call or load and option is set to not
            //    speculatively recompute values within a phi
            //                OR
            // 3) the value comes from a previous iteration.
            BasicBlock *nextScope = incomingUnwrapScope(
                phi, PB, scope ? scope : BuilderM.GetInsertBlock());
            // if (inst->getParent() == nextScope) nextScope = phi->getParent();
            if (prevIteration.count(PB)) {
              prevAvailable[ctx.incvar] = prevIdx;
              prevAvailable[ctx.var] =
                  B.CreateSub(prevIdx, ConstantInt::get(prevIdx->getType(), 1),
                              "", /*NUW*/ true, /*NSW*/ false);
              Value *___res;
              if (unwrapMode == UnwrapMode::LegalFullUnwrap ||
                  unwrapMode == UnwrapMode::LegalFullUnwrapNoTapeReplace ||
                  unwrapMode == UnwrapMode::AttemptFullUnwrap ||
                  unwrapMode == UnwrapMode::AttemptFullUnwrapWithLookup) {
                ___res = unwrapM(inst, B, prevAvailable, unwrapMode, nextScope,
                                 /*permitCache*/ false);
                if (!___res &&
                    unwrapMode == UnwrapMode::AttemptFullUnwrapWithLookup) {
                  bool noLookup = false;
                  if (isOriginalBlock(*B.GetInsertBlock())) {
                    if (!DT.dominates(inst, &*B.GetInsertPoint()))
                      noLookup = true;
                  }
                  if (!noLookup) {
                    BasicBlock *nS2 = nextScope;
                    Value *v = inst;
                    ___res = lookupM(v, B, prevAvailable, v != val, nS2);
                  }
                }
                if (___res)
                  assert(___res->getType() == inst->getType() && "uw");
              } else {
                BasicBlock *nS2 = nextScope;
                Value *v = inst;
                ___res = lookupM(v, B, prevAvailable, v != val, nS2);
                if (___res && ___res->getType() != v->getType()) {
                  llvm::errs() << *newFunc << "\n";
                  llvm::errs() << " v = " << *v << " res = " << *___res << "\n";
                }
                if (___res)
                  assert(___res->getType() == inst->getType() && "lu");
              }
              vals.push_back(___res);
            } else if (!DT.dominates(inst->getParent(), phi->getParent()) ||
                       (!EnzymeSpeculatePHIs &&
                        (isa<CallInst>(inst) || isa<LoadInst>(inst)))) {
              inheritCaches(BuilderM.GetInsertBlock(), blocks[i]);
              vals.push_back(getOpFull(B, inst, nextScope));
            } else
              vals.push_back(getOpFull(BuilderM, inst, nextScope));
          } else
            vals.push_back(phi->getIncomingValueForBlock(PB));

          if (!vals[i]) {
            eraseBlocks(blocks, bret);
            assert(unwrapMode != UnwrapMode::LegalFullUnwrap);
            goto endCheck;
          }
          assert(val->getType() == vals[i]->getType());
          B.CreateBr(bret);
          endingBlocks.push_back(B.GetInsertBlock());
        }

        // Coming from a previous iteration is equivalent to the current
        // iteration at zero.
        Value *cond;
        if (prevIteration.count(preds[0]))
          cond = BuilderM.CreateICmpNE(prevIdx,
                                       ConstantInt::get(prevIdx->getType(), 0));
        else
          cond = BuilderM.CreateICmpEQ(prevIdx,
                                       ConstantInt::get(prevIdx->getType(), 0));

        if (blocks[0]->size() == 1 && blocks[1]->size() == 1) {
          if (auto B1 = (isAnyBranch(blocks[0]->getTerminator())
                             ? cast<Instruction>(blocks[0]->getTerminator())
                             : nullptr))
            if (auto B2 = (isAnyBranch(blocks[1]->getTerminator())
                               ? cast<Instruction>(blocks[1]->getTerminator())
                               : nullptr))
              if (isUnconditionalBranch(B1) && isUnconditionalBranch(B2) &&
                  B1->getSuccessor(0) == bret && B2->getSuccessor(0) == bret) {
                eraseBlocks(blocks, bret);
                Value *toret = BuilderM.CreateSelect(
                    cond, vals[0], vals[1], phi->getName() + "_unwrap");
                if (permitCache) {
                  unwrap_cache[BuilderM.GetInsertBlock()][idx.first]
                              [idx.second] = toret;
                }
                if (auto instRet = dyn_cast<Instruction>(toret)) {
                  unwrappedLoads[instRet] = val;
                }
                return toret;
              }
        }

        bret->moveAfter(last);
        BasicBlock *branchBlock = BuilderM.GetInsertBlock();
        BuilderM.CreateCondBr(cond, blocks[0], blocks[1]);

        BuilderM.SetInsertPoint(bret);
        if (inReverseBlocks)
          reverseBlocks[fwd].push_back(bret);
        reverseBlockToPrimal[bret] = fwd;
        auto toret = BuilderM.CreatePHI(val->getType(), vals.size());
        for (size_t i = 0; i < vals.size(); i++)
          toret->addIncoming(vals[i], endingBlocks[i]);
        assert(val->getType() == toret->getType());
        if (permitCache) {
          unwrap_cache[bret][idx.first][idx.second] = toret;
        }
        inheritCaches(branchBlock, bret);
        unwrappedLoads[toret] = val;
        return toret;
      }
    }
    if (prevIteration.size() != 0) {
      llvm::errs() << "prev iteration: " << *phi << "\n";
      assert(unwrapMode != UnwrapMode::LegalFullUnwrap);
      goto endCheck;
    }

    for (auto block : blocks) {
      if (!DT.dominates(block, phi->getParent()))
        continue;
      std::set<BasicBlock *> foundtargets;
      for (BasicBlock *succ : successors(block)) {
        auto edge = std::make_pair(block, succ);
        if (done[edge].size() != 1) {
          goto nextpair;
        }
        BasicBlock *target = *done[edge].begin();
        if (foundtargets.find(target) != foundtargets.end()) {
          goto nextpair;
        }
        foundtargets.insert(target);
      }
      if (foundtargets.size() != targetToPreds.size()) {
        goto nextpair;
      }

      if (DT.dominates(block, parent)) {
        equivalentTerminator = block->getTerminator();
        goto fast;
      }
    nextpair:;
    }
    goto endCheck;

  fast:;
    assert(equivalentTerminator);

    if (isAnyBranch(equivalentTerminator) ||
        isa<SwitchInst>(equivalentTerminator)) {
      BasicBlock *oldB = BuilderM.GetInsertBlock();

      SmallVector<BasicBlock *, 2> predBlocks;
      Value *cond = nullptr;
      if (auto branch = (isAnyBranch(equivalentTerminator)
                             ? cast<Instruction>(equivalentTerminator)
                             : nullptr)) {
        cond = getBranchCondition(branch);
        predBlocks.push_back(branch->getSuccessor(0));
        predBlocks.push_back(branch->getSuccessor(1));
      } else {
        auto SI = cast<SwitchInst>(equivalentTerminator);
        cond = SI->getCondition();
        predBlocks.push_back(SI->getDefaultDest());
        for (auto scase : SI->cases()) {
          predBlocks.push_back(scase.getCaseSuccessor());
        }
      }
      cond = getOp(cond);
      if (!cond) {
        assert(unwrapMode != UnwrapMode::LegalFullUnwrap);
        goto endCheck;
      }

      SmallVector<Value *, 2> vals;

      SmallVector<BasicBlock *, 2> blocks;
      SmallVector<BasicBlock *, 2> endingBlocks;

      BasicBlock *last = oldB;

      assert(prevIteration.size() == 0);

      BasicBlock *bret = BasicBlock::Create(
          val->getContext(), oldB->getName() + "_phimerge", newFunc);

      for (size_t i = 0; i < predBlocks.size(); i++) {
        assert(done.find(std::make_pair(equivalentTerminator->getParent(),
                                        predBlocks[i])) != done.end());
        assert(done[std::make_pair(equivalentTerminator->getParent(),
                                   predBlocks[i])]
                   .size() == 1);
        BasicBlock *PB = *done[std::make_pair(equivalentTerminator->getParent(),
                                              predBlocks[i])]
                              .begin();
        blocks.push_back(BasicBlock::Create(
            val->getContext(), oldB->getName() + "_phirc", newFunc));
        blocks[i]->moveAfter(last);
        last = blocks[i];
        if (reverseBlocks.size() > 0) {
          if (inReverseBlocks)
            reverseBlocks[fwd].push_back(blocks[i]);
          reverseBlockToPrimal[blocks[i]] = fwd;
        }
        IRBuilder<> B(blocks[i]);

        if (auto inst =
                dyn_cast<Instruction>(phi->getIncomingValueForBlock(PB))) {
          // Recompute the phi computation with the conditional if:
          // 1) the instruction may reat from memory AND does not dominate
          //    the current insertion point (thereby potentially making such
          //    recomputation without the condition illegal)
          // 2) the value is a call or load and option is set to not
          //    speculatively recompute values within a phi
          //                OR
          // 3) the value comes from a previous iteration.
          BasicBlock *nextScope = incomingUnwrapScope(
              phi, PB, scope ? scope : BuilderM.GetInsertBlock());
          // if (inst->getParent() == nextScope) nextScope = phi->getParent();
          if (!DT.dominates(inst->getParent(), phi->getParent()) ||
              (!EnzymeSpeculatePHIs &&
               (isa<CallInst>(inst) || isa<LoadInst>(inst)))) {
            // Unwrapping the condition may have ended oldB: reuse what is
            // available where the branch on it will be.
            inheritCaches(BuilderM.GetInsertBlock(), blocks[i]);
            vals.push_back(getOpFull(B, inst, nextScope));
          } else
            vals.push_back(getOpFull(BuilderM, inst, nextScope));
        } else
          vals.push_back(phi->getIncomingValueForBlock(PB));

        if (!vals[i]) {
          eraseBlocks(blocks, bret);
          assert(unwrapMode != UnwrapMode::LegalFullUnwrap);
          goto endCheck;
        }
        assert(val->getType() == vals[i]->getType());
        B.CreateBr(bret);
        endingBlocks.push_back(B.GetInsertBlock());
      }

      // Fast path to not make a split block if no additional instructions
      // were made in the two blocks
      if (isAnyBranch(equivalentTerminator) && blocks[0]->size() == 1 &&
          blocks[1]->size() == 1) {
        if (auto B1 = (isAnyBranch(blocks[0]->getTerminator())
                           ? cast<Instruction>(blocks[0]->getTerminator())
                           : nullptr))
          if (auto B2 = (isAnyBranch(blocks[1]->getTerminator())
                             ? cast<Instruction>(blocks[1]->getTerminator())
                             : nullptr))
            if (isUnconditionalBranch(B1) && isUnconditionalBranch(B2) &&
                B1->getSuccessor(0) == bret && B2->getSuccessor(0) == bret) {
              eraseBlocks(blocks, bret);
              Value *toret = BuilderM.CreateSelect(cond, vals[0], vals[1],
                                                   phi->getName() + "_unwrap");
              if (permitCache) {
                unwrap_cache[BuilderM.GetInsertBlock()][idx.first][idx.second] =
                    toret;
              }
              if (auto instRet = dyn_cast<Instruction>(toret)) {
                unwrappedLoads[instRet] = val;
              }
              return toret;
            }
      }

      if (BuilderM.GetInsertPoint() != oldB->end()) {
        eraseBlocks(blocks, bret);
        assert(unwrapMode != UnwrapMode::LegalFullUnwrap);
        goto endCheck;
      }

      bret->moveAfter(last);
      if (isAnyBranch(equivalentTerminator)) {
        BuilderM.CreateCondBr(cond, blocks[0], blocks[1]);
      } else {
        auto SI = cast<SwitchInst>(equivalentTerminator);
        auto NSI = BuilderM.CreateSwitch(cond, blocks[0], SI->getNumCases());
        size_t idx = 1;
        for (auto scase : SI->cases()) {
          NSI->addCase(scase.getCaseValue(), blocks[idx]);
          idx++;
        }
      }
      BuilderM.SetInsertPoint(bret);
      if (inReverseBlocks)
        reverseBlocks[fwd].push_back(bret);
      reverseBlockToPrimal[bret] = fwd;
      auto toret = BuilderM.CreatePHI(val->getType(), vals.size());
      for (size_t i = 0; i < vals.size(); i++)
        toret->addIncoming(vals[i], endingBlocks[i]);
      assert(val->getType() == toret->getType());
      if (permitCache) {
        unwrap_cache[bret][idx.first][idx.second] = toret;
      }
      inheritCaches(oldB, bret);
      unwrappedLoads[toret] = val;
      return toret;
    }
    assert(unwrapMode != UnwrapMode::LegalFullUnwrap);
    goto endCheck;
  }

endCheck:
  assert(val);
  failed[val].insert(scope);
  if (unwrapMode == UnwrapMode::LegalFullUnwrap ||
      unwrapMode == UnwrapMode::LegalFullUnwrapNoTapeReplace ||
      unwrapMode == UnwrapMode::AttemptFullUnwrapWithLookup) {
    assert(val->getName() != "<badref>");
    Value *nval = val;
    if (auto opinst = dyn_cast<Instruction>(nval))
      if (isOriginalBlock(*BuilderM.GetInsertBlock())) {
        if (!DT.dominates(opinst, &*BuilderM.GetInsertPoint())) {
          if (unwrapMode != UnwrapMode::AttemptFullUnwrapWithLookup) {
            llvm::errs() << " oldF: " << *oldFunc << "\n";
            llvm::errs() << " opParen: " << *opinst->getParent()->getParent()
                         << "\n";
            llvm::errs() << " newF: " << *newFunc << "\n";
            llvm::errs() << " - blk: " << *BuilderM.GetInsertBlock();
            llvm::errs() << " opInst: " << *opinst << " mode=" << unwrapMode
                         << "\n";
          }
          assert(unwrapMode == UnwrapMode::AttemptFullUnwrapWithLookup);
          return nullptr;
        }
      }
    auto toreturn = lookupM(nval, BuilderM, available,
                            /*tryLegalRecomputeCheck*/ false, scope);
    assert(val->getType() == toreturn->getType());
    return toreturn;
  }

  if (auto inst = dyn_cast<Instruction>(val)) {
    if (isOriginalBlock(*BuilderM.GetInsertBlock())) {
      if (BuilderM.GetInsertBlock()->size() &&
          BuilderM.GetInsertPoint() != BuilderM.GetInsertBlock()->end()) {
        if (DT.dominates(inst, &*BuilderM.GetInsertPoint())) {
          assert(inst->getType() == val->getType());
          return inst;
        }
      } else {
        if (DT.dominates(inst, BuilderM.GetInsertBlock())) {
          assert(inst->getType() == val->getType());
          return inst;
        }
      }
    }
    assert(val->getName() != "<badref>");
    auto &warnMap = UnwrappedWarnings[inst];
    if (!warnMap.count(BuilderM.GetInsertBlock())) {
      EmitWarning("NoUnwrap", *inst, "Cannot unwrap ", *val, " in ",
                  BuilderM.GetInsertBlock()->getName());
      warnMap.insert(BuilderM.GetInsertBlock());
    }
  }
  return nullptr;
}

void GradientUtils::ensureLookupCached(Instruction *inst, bool shouldFree,
                                       BasicBlock *scope, MDNode *TBAA) {
  assert(inst);
  if (scopeMap.find(inst) != scopeMap.end())
    return;
  if (shouldFree)
    assert(reverseBlocks.size());

  if (scope == nullptr)
    scope = inst->getParent();

  LimitContext lctx(/*ReverseLimit*/ reverseBlocks.size() > 0, scope);

  AllocaInst *cache =
      createCacheForScope(lctx, inst->getType(), inst->getName(), shouldFree);
  assert(cache);
  Value *Val = inst;
  insert_or_assign(
      scopeMap, Val,
      std::pair<AssertingVH<AllocaInst>, LimitContext>(cache, lctx));
  storeInstructionInCache(lctx, inst, cache, TBAA);
}

bool GradientUtils::isIterationInvariant(const Value *V, const Loop *L,
                                         unsigned depth) {
  auto I = dyn_cast<Instruction>(V);
  if (!I || !L->contains(I->getParent()))
    return true;
  // Bound the walk through operands; giving up only keeps the per-iteration
  // cache.
  if (depth > 8)
    return false;

  if (auto LI = dyn_cast<LoadInst>(I)) {
    // An unordered load reads what the last write to its location stored. Its
    // value is the same in every iteration if the location is, and no
    // instruction executed during the loop (one of its instructions, or a
    // callee of one) writes there.
    if (!LI->isUnordered())
      return false;
    if (!isIterationInvariant(LI->getPointerOperand(), L, depth + 1))
      return false;
    auto found = loopWriters.find(L);
    if (found == loopWriters.end()) {
      SmallVector<Instruction *, 4> writers;
      for (auto BB : L->blocks())
        for (auto &W : *BB) {
          if (!W.mayWriteToMemory())
            continue;
          // As for the uncacheable-load analysis, a fence orders other
          // threads' accesses and writes nothing itself.
          if (isa<FenceInst>(&W))
            continue;
          writers.push_back(&W);
        }
      found = loopWriters.emplace(L, std::move(writers)).first;
    }
    const Value *base = getBaseObject(LI->getPointerOperand());
    for (auto W : found->second) {
      // A write through the object the load reads from counts as a write of
      // what it reads, whatever alias analysis concludes from attributes (it
      // takes a store through a `noalias readonly` argument to write nothing).
      const Value *dest = nullptr;
      if (auto SI = dyn_cast<StoreInst>(W))
        dest = SI->getPointerOperand();
      else if (auto RMW = dyn_cast<AtomicRMWInst>(W))
        dest = RMW->getPointerOperand();
      else if (auto CX = dyn_cast<AtomicCmpXchgInst>(W))
        dest = CX->getPointerOperand();
      else if (auto MI = dyn_cast<MemIntrinsic>(W))
        dest = MI->getDest();
      if (dest && getBaseObject(dest) == base)
        return false;
      if (writesToMemoryReadBy(&TR, *OrigAA, TLI, const_cast<LoadInst *>(LI),
                               W))
        return false;
    }
    return true;
  }

  // Instructions that compute their result from their operands alone.
  if (!isa<GetElementPtrInst>(I) && !isa<CastInst>(I) &&
      !isa<BinaryOperator>(I) && !isa<CmpInst>(I) &&
      !isa<ExtractValueInst>(I) && !isa<SelectInst>(I))
    return false;
  for (auto &op : I->operands())
    if (!isIterationInvariant(op, L, depth + 1))
      return false;
  return true;
}

BasicBlock *
GradientUtils::iterationInvariantCacheScope(const Instruction *orig) {
  assert(orig->getParent()->getParent() == oldFunc);
  auto found = iterationInvariantScopes.find(orig);
  if (found != iterationInvariantScopes.end())
    return found->second;

  BasicBlock *scope = nullptr;
  // Per-thread caches of OpenMP outlined regions keep their own layout.
  if (EnzymeLoopInvariantCache && !omp) {
    const Loop *outermost = nullptr;
    for (const Loop *L = OrigLI->getLoopFor(orig->getParent()); L;
         L = L->getParentLoop()) {
      if (!isIterationInvariant(orig, L))
        break;
      outermost = L;
    }
    // Preprocessing gives every loop a preheader, which lies in the loops
    // around `outermost` and no others, so a cache scoped there has one entry
    // per entry of `outermost`. Every execution of `orig` in that entry
    // stores the same value into it.
    if (outermost)
      if (auto preheader = outermost->getLoopPreheader())
        scope = cast<BasicBlock>(getNewFromOriginal(preheader));
  }
  iterationInvariantScopes[orig] = scope;
  return scope;
}

Value *GradientUtils::fixLCSSA(Instruction *inst, BasicBlock *forwardBlock,
                               bool legalInBlock) {
  assert(inst->getName() != "<badref>");

  if (auto lcssaPHI = dyn_cast<PHINode>(inst)) {
    auto found = lcssaPHIToOrig.find(lcssaPHI);
    if (found != lcssaPHIToOrig.end())
      inst = cast<Instruction>(found->second);
  }

  if (inst->getParent() == inversionAllocs)
    return inst;

  if (!isOriginalBlock(*forwardBlock)) {
    forwardBlock = originalForReverseBlock(*forwardBlock);
  }

  bool containsLastLoopValue = isPotentialLastLoopValue(inst, forwardBlock, LI);

  // If the instruction cannot represent a loop value, return the original
  // instruction if it either is guaranteed to be available within the block,
  // or it is not needed to guaranteed availability.
  if (!containsLastLoopValue) {
    if (!legalInBlock)
      return inst;
    if (forwardBlock == inst->getParent() || DT.dominates(inst, forwardBlock))
      return inst;
  }

  // llvm::errs() << " inst: " << *inst << "\n";
  // llvm::errs() << " seen: " << *inst->getParent() << "\n";
  assert(inst->getParent() != inversionAllocs);
  assert(isOriginalBlock(*inst->getParent()));

  if (lcssaFixes.find(inst) == lcssaFixes.end()) {
    lcssaFixes[inst][inst->getParent()] = inst;
    SmallPtrSet<BasicBlock *, 4> seen;
    std::deque<BasicBlock *> todo = {inst->getParent()};
    while (todo.size()) {
      BasicBlock *cur = todo.front();
      todo.pop_front();
      if (seen.count(cur))
        continue;
      seen.insert(cur);
      if (!hasTerminator(cur))
        continue;
      auto terminator = cur->getTerminator();
      for (auto Succ : successors(terminator)) {
        todo.push_back(Succ);
      }
    }
    for (auto &BB : *inst->getParent()->getParent()) {
      if (!seen.count(&BB) ||
          (inst->getParent() != &BB && DT.dominates(&BB, inst->getParent()))) {
        // OrigPDT.dominates(isOriginal(inst->getParent()),
        //                  isOriginal(&BB)))) {
        lcssaFixes[inst][&BB] = UndefValue::get(inst->getType());
      }
    }
  }

  {
    auto &fixes = lcssaFixes[inst];
    auto found = fixes.find(forwardBlock);
    if (found != fixes.end()) {
      // A cached value may since have been erased (the handle is then null).
      if (Value *V = found->second)
        return V;
      fixes.erase(found);
    }
  }

  // TODO replace forwardBlock with the first block dominated by inst,
  // that dominates (or is) forwardBlock to ensuring maximum reuse
  auto inspos = forwardBlock->front().getIterator();
#if LLVM_VERSION_MAJOR >= 18
#if LLVM_VERSION_MAJOR >= 21
#else
  if (forwardBlock->IsNewDbgInfoFormat)
#endif
  {
    if (!inspos.getHeadBit()) {
      auto srcmarker = forwardBlock->getMarker(inspos);
      if (srcmarker && !srcmarker->empty()) {
        inspos.setHeadBit(true);
      }
    }
  }
#endif
  IRBuilder<> lcssa(forwardBlock, inspos);
  auto lcssaPHI =
      lcssa.CreatePHI(inst->getType(), 1, inst->getName() + "!manual_lcssa");
  lcssaFixes[inst][forwardBlock] = lcssaPHI;
  lcssaPHIToOrig[lcssaPHI] = inst;
  for (auto pred : predecessors(forwardBlock)) {
    Value *val = nullptr;
    if (inst->getParent() == pred || DT.dominates(inst, pred)) {
      val = inst;
    }
    if (val == nullptr) {
      val = fixLCSSA(inst, pred, /*legalInBlock*/ true);
      assert(val->getType() == inst->getType());
    }
    assert(val->getType() == inst->getType());
    lcssaPHI->addIncoming(val, pred);
  }

  SmallPtrSet<Value *, 2> vals;
  SmallVector<Value *, 2> todo(lcssaPHI->incoming_values().begin(),
                               lcssaPHI->incoming_values().end());
  while (todo.size()) {
    Value *v = todo.back();
    todo.pop_back();
    if (v == lcssaPHI)
      continue;
    vals.insert(v);
  }
  assert(vals.size() > 0);

  if (vals.size() > 1) {
    todo.append(vals.begin(), vals.end());
    vals.clear();
    while (todo.size()) {
      Value *v = todo.back();
      todo.pop_back();

      if (auto PN = dyn_cast<PHINode>(v))
        if (lcssaPHIToOrig.find(PN) != lcssaPHIToOrig.end()) {
          v = lcssaPHIToOrig[PN];
        }
      vals.insert(v);
    }
  }
  assert(vals.size() > 0);
  Value *val = nullptr;
  if (vals.size() == 1)
    val = *vals.begin();

  if (val && (!legalInBlock || !isa<Instruction>(val) ||
              DT.dominates(cast<Instruction>(val), lcssaPHI))) {

    if (!isPotentialLastLoopValue(val, forwardBlock, LI)) {
      bool nonSelfUse = false;
      for (auto u : lcssaPHI->users()) {
        if (u != lcssaPHI) {
          nonSelfUse = true;
          break;
        }
      }
      if (!nonSelfUse) {
        // Remember val for forwardBlock instead of forgetting the block:
        // otherwise every later query for it walks all its predecessors
        // again, which is exponential in the number of joins on the way
        // (MITgcm). Only a val that is available in forwardBlock is valid
        // for any later query, whatever its legalInBlock.
        if (!isa<Instruction>(val) ||
            DT.dominates(cast<Instruction>(val), lcssaPHI))
          lcssaFixes[inst][forwardBlock] = val;
        else
          lcssaFixes[inst].erase(forwardBlock);
        while (lcssaPHI->getNumOperands())
          lcssaPHI->removeIncomingValue(lcssaPHI->getNumOperands() - 1, false);
        lcssaPHIToOrig.erase(lcssaPHI);
        lcssaPHI->eraseFromParent();
      }
      return val;
    }
  }
  return lcssaPHI;
}

namespace {
/// Identifies an argument of `oldFunc` (either its primal clone or its shadow)
/// that is available directly in the split consumer pass without storing
/// anything in the tape.
struct UncachedTapeArg {
  unsigned argNo;
  bool isShadow;
};
} // namespace

/// Returns true if `idx` encodes an `UncachedTapeArg` rather than a physical
/// tape slot (`>= -1` or `IndexMappingError`).
static bool isUncachedTapeArg(int idx) { return idx <= -2; }

/// Encodes `arg` as a negative `tapeIndices` entry `<= -2` so it is disjoint
/// from struct tape indices (`>= 0`), single-element non-struct tapes (`-1`),
/// and `IndexMappingError`.
static int encodeUncachedTapeArg(UncachedTapeArg arg) {
  assert(arg.argNo < (1U << 30) &&
         "argument index out of range for tape encoding");
  unsigned packed = (arg.argNo << 1) | (arg.isShadow ? 1U : 0U);
  return -2 - static_cast<int>(packed);
}

/// Decodes an `UncachedTapeArg` previously produced by `encodeUncachedTapeArg`.
static UncachedTapeArg decodeUncachedTapeArg(int idx) {
  assert(isUncachedTapeArg(idx) && "expected uncached tape arg index");
  unsigned packed = static_cast<unsigned>(-(idx + 2));
  return UncachedTapeArg{packed >> 1, (packed & 1U) != 0};
}

/// If `val` is an argument of `gutils.newFunc` corresponding to a primal or
/// shadow argument of `gutils.oldFunc`, returns its `UncachedTapeArg`
/// descriptor; otherwise returns `std::nullopt`.
static std::optional<UncachedTapeArg> findUncachedTapeArg(GradientUtils &gutils,
                                                          Value *val) {
  auto *arg = dyn_cast<Argument>(val);
  if (!arg || arg->getParent() != gutils.newFunc)
    return std::nullopt;

  auto foundOrig = gutils.newToOriginalFn.find(arg);
  if (foundOrig != gutils.newToOriginalFn.end()) {
    Value *origVal = foundOrig->second;
    if (auto *origArg = dyn_cast_or_null<Argument>(origVal))
      return UncachedTapeArg{origArg->getArgNo(), /*isShadow=*/false};
  }

  for (Argument &origArg : gutils.oldFunc->args()) {
    auto foundShadow = gutils.invertedPointers.find(&origArg);
    if (foundShadow != gutils.invertedPointers.end() &&
        &*foundShadow->second == arg)
      return UncachedTapeArg{origArg.getArgNo(), /*isShadow=*/true};
  }
  return std::nullopt;
}

/// Rebuilds the primal or shadow argument in `gutils.newFunc` corresponding to
/// `arg` on `gutils.oldFunc`.
static Value *rebuildUncachedTapeArg(GradientUtils &gutils,
                                     UncachedTapeArg arg) {
  assert(arg.argNo < gutils.oldFunc->arg_size() &&
         "encoded original argument index out of range");
  Argument *origArg = gutils.oldFunc->getArg(arg.argNo);
  if (!arg.isShadow)
    return gutils.getNewFromOriginal(static_cast<Value *>(origArg));

  auto foundShadow = gutils.invertedPointers.find(origArg);
  assert(foundShadow != gutils.invertedPointers.end() &&
         "missing shadow argument in split consumer pass");
  return &*foundShadow->second;
}

AllocaInst *GradientUtils::getOrCreateCallerTapeArena() {
  if (!callerTapeArena) {
    IRBuilder<> B(inversionAllocs);
    auto Ty = getCallerTapeArenaType(newFunc->getContext());
    callerTapeArena = B.CreateAlloca(Ty, nullptr, "caller.tape");
    // In an augmented function the alloca stands for the incoming arena
    // until its final signature is known. Only the combined owner initializes it.
    if (!collectCallerBuffers)
      B.CreateStore(Constant::getNullValue(Ty), callerTapeArena);
  }
  return callerTapeArena;
}

// Before taping, an address index is used only in inbounds GEPs and
// possibly in comparisons such as array bounds checks.
static bool isAddressIndex(const Value *value) {
  if (!value || !value->getType()->isIntegerTy())
    return false;
  bool indexed = false;
  for (const User *user : value->users()) {
    if (isa<ICmpInst>(user))
      continue;
    auto *gep = dyn_cast<GetElementPtrInst>(user);
    if (!gep || !gep->isInBounds())
      return false;
    indexed = true;
  }
  return indexed;
}

Value *GradientUtils::cacheForReverse(IRBuilder<> &BuilderQ, Value *malloc,
                                      int idx, bool replace,
                                      const Instruction *orig) {
  assert(malloc);
  assert(BuilderQ.GetInsertBlock()->getParent() == newFunc);
  assert(isOriginalBlock(*BuilderQ.GetInsertBlock()));
  assert(!hasNoCache(malloc));
  if (mode == DerivativeMode::ReverseModeCombined) {
    assert(!tape);
    return malloc;
  }

  // The block whose loops index this cache, when the value does not change
  // across iterations of some loops around it (iterationInvariantCacheScope).
  // The augmented pass, which writes the tape, and the reverse pass, which
  // reads it, decide this from the same original instruction. A cache that
  // already exists keeps its own scope.
  BasicBlock *hoisted = nullptr;
  if (!orig)
    if (auto inst = dyn_cast<Instruction>(malloc))
      orig = isOriginal(inst);
  if (orig)
    hoisted = iterationInvariantCacheScope(orig);
  if (hoisted)
    if (auto found = findInMap(scopeMap, malloc))
      if (found->second.Block != hoisted)
        hoisted = nullptr;

#ifndef NDEBUG
  if (auto CI = dyn_cast<CallInst>(malloc)) {
    if (auto F = CI->getCalledFunction()) {
      assert(F->getName() != "omp_get_thread_num");
    }
  }
#endif

  if (malloc->getType()->isTokenTy()) {
    llvm::errs() << " oldFunc: " << *oldFunc << "\n";
    llvm::errs() << " newFunc: " << *newFunc << "\n";
    llvm::errs() << " malloc: " << *malloc << "\n";
  }
  assert(!malloc->getType()->isTokenTy());
  {
    CountTrackedPointers T(malloc->getType());
    if (T.derived) {
      llvm::errs() << " oldFunc: " << *oldFunc << "\n";
      llvm::errs() << " newFunc: " << *newFunc << "\n";
      llvm::errs() << " malloc: " << *malloc << "\n";
    }
    assert(!T.derived);
  }

  if (tape || mode == DerivativeMode::ReverseModeGradient ||
      mode == DerivativeMode::ForwardModeSplit) {
    if (idx == IndexMappingError) {
      assert(malloc);
      return UndefValue::get(malloc->getType());
    }
    if (isUncachedTapeArg(idx)) {
      // The augmented primal stored nothing at this key because the value is
      // an argument of the function; rebuild it directly from `oldFunc`'s
      // argument mapping rather than reading from a tape.
      Value *rebuiltArg =
          rebuildUncachedTapeArg(*this, decodeUncachedTapeArg(idx));
      assert(rebuiltArg->getType() == malloc->getType() &&
             "rebuilt argument type must match requested cache type");
      if (auto *mallocInst =
              replace ? dyn_cast<Instruction>(malloc) : nullptr) {
        Value *origVal = nullptr;
        auto foundOrig = newToOriginalFn.find(mallocInst);
        if (foundOrig != newToOriginalFn.end()) {
          origVal = foundOrig->second;
          newToOriginalFn.erase(foundOrig);
        }
        mallocInst->replaceAllUsesWith(rebuiltArg);
        if (BuilderQ.GetInsertPoint() != BuilderQ.GetInsertBlock()->end() &&
            &*BuilderQ.GetInsertPoint() == mallocInst)
          BuilderQ.SetInsertPoint(mallocInst->getNextNode());
        erase(mallocInst);
        if (origVal)
          originalToNewFn[origVal] = rebuiltArg;
      }
      return rebuiltArg;
    }
    assert(tape && "expected non-null tape for cached value");
    if (idx >= 0 && !tape->getType()->isStructTy()) {
      llvm::errs() << "cacheForReverse incorrect tape type: " << *tape
                   << " idx: " << idx << "\n";
    }
    assert(idx < 0 || tape->getType()->isStructTy());
    if (idx >= 0 &&
        (unsigned)idx >= cast<StructType>(tape->getType())->getNumElements()) {
      llvm::errs() << "oldFunc: " << *oldFunc << "\n";
      llvm::errs() << "newFunc: " << *newFunc << "\n";
      if (malloc)
        llvm::errs() << "malloc: " << *malloc << "\n";
      llvm::errs() << "tape: " << *tape << "\n";
      llvm::errs() << "idx: " << idx << "\n";
    }
    assert(idx < 0 ||
           (unsigned)idx < cast<StructType>(tape->getType())->getNumElements());
    Value *ret =
        (idx < 0) ? tape : BuilderQ.CreateExtractValue(tape, {(unsigned)idx});

    // A value read back from the tape has the type of the value that was
    // stored there. Say so, as a lookup of a cached value does: differentiating
    // this function again otherwise meets an integer of unknown type, which may
    // be a pointer, so it counts as active and its arithmetic has no derivative.
    MDNode *tapeValueType = nullptr;
    if (isa<Instruction>(malloc))
      if (auto *origInst = isOriginal(malloc)) {
        TypeTree TT = TR.query(origInst);
        if (TT.isKnown())
          tapeValueType = TT.toMD(malloc->getContext());
      }

    if (ret->getType()->isEmptyTy()) {
      if (auto inst = dyn_cast_or_null<Instruction>(malloc)) {
        if (inst->getType() != ret->getType()) {
          llvm::errs() << "oldFunc: " << *oldFunc << "\n";
          llvm::errs() << "newFunc: " << *newFunc << "\n";
          llvm::errs() << "inst==malloc: " << *inst << "\n";
          llvm::errs() << "ret: " << *ret << "\n";
        }
        assert(inst->getType() == ret->getType());
        if (replace) {
          inst->replaceAllUsesWith(UndefValue::get(ret->getType()));
          erase(inst);
        }
      }
      Type *retType = ret->getType();
      if (replace)
        if (auto ri = dyn_cast<Instruction>(ret))
          erase(ri);
      return UndefValue::get(retType);
    }

    LimitContext ctx(/*ReverseLimit*/ reverseBlocks.size() > 0,
                     BuilderQ.GetInsertBlock());
    if (auto inst = dyn_cast<Instruction>(malloc))
      ctx = LimitContext(/*ReverseLimit*/ reverseBlocks.size() > 0,
                         inst->getParent());
    if (hoisted)
      ctx = LimitContext(/*ReverseLimit*/ reverseBlocks.size() > 0, hoisted);
    if (auto found = findInMap(scopeMap, malloc)) {
      ctx = found->second;
    }
    assert(isOriginalBlock(*ctx.Block));

    bool inLoop;
    if (ctx.ForceSingleIteration) {
      inLoop = true;
      ctx.ForceSingleIteration = false;
    } else {
      LoopContext lc;
      inLoop = getContext(ctx.Block, lc);
    }

    // The augmented pass may have stored this cache as a field of a packed
    // cache group: read it as one.
    const PackedTapeField *tapeField = nullptr;
    if (inLoop && packedTapeFields) {
      auto found = packedTapeFields->find(idx < 0 ? 0 : (unsigned)idx);
      if (found != packedTapeFields->end())
        tapeField = &found->second;
    }

    if (!inLoop) {
      ret->setName(malloc->getName() + "_fromtape");
      if (omp) {
        Value *tid = ompThreadId();
        Value *tPtr = BuilderQ.CreateInBoundsGEP(malloc->getType(), ret,
                                                 ArrayRef<Value *>(tid));
        ret = BuilderQ.CreateLoad(malloc->getType(), tPtr);
      }
    } else {
      if (idx >= 0)
        erase(cast<Instruction>(ret));
      IRBuilder<> entryBuilder(inversionAllocs);
      entryBuilder.setFastMathFlags(getFast());
      ret = (idx < 0) ? tape
                      : entryBuilder.CreateExtractValue(tape, {(unsigned)idx});

      assert(malloc);

      Type *innerType = nullptr;

#if LLVM_VERSION_MAJOR < 17
#if LLVM_VERSION_MAJOR >= 15
      if (ret->getContext().supportsTypedPointers()) {
#endif
        innerType = ret->getType();
        for (size_t i = 0,
                    limit = getSubLimits(
                                /*inForwardPass*/ true, nullptr,
                                LimitContext(
                                    /*ReverseLimit*/ reverseBlocks.size() > 0,
                                    hoisted ? hoisted
                                            : BuilderQ.GetInsertBlock()))
                                .size();
             i < limit; ++i) {
          if (!isa<PointerType>(innerType)) {
            llvm::errs() << "mod: "
                         << *BuilderQ.GetInsertBlock()->getParent()->getParent()
                         << "\n";
            llvm::errs() << "fn: " << *BuilderQ.GetInsertBlock()->getParent()
                         << "\n";
            llvm::errs() << "bq insertblock: " << *BuilderQ.GetInsertBlock()
                         << "\n";
            llvm::errs() << "ret: " << *ret << " type: " << *ret->getType()
                         << "\n";
            llvm::errs() << "innerType: " << *innerType << "\n";
            if (malloc)
              llvm::errs() << " malloc: " << *malloc << " i=" << i
                           << " / lim = " << limit << "\n";
          }
          assert(isa<PointerType>(innerType));
          innerType = innerType->getPointerElementType();
        }
#if LLVM_VERSION_MAJOR >= 15
      } else {
        if (EfficientBoolCache && malloc->getType()->isIntegerTy() &&
            cast<IntegerType>(malloc->getType())->getBitWidth() == 1)
          innerType = Type::getInt8Ty(malloc->getContext());
        else
          innerType = malloc->getType();
      }
#endif
#else
      if (EfficientBoolCache && malloc->getType()->isIntegerTy() &&
          cast<IntegerType>(malloc->getType())->getBitWidth() == 1)
        innerType = Type::getInt8Ty(malloc->getContext());
      else
        innerType = malloc->getType();
#endif

      if (EfficientBoolCache && malloc->getType()->isIntegerTy() &&
          cast<IntegerType>(malloc->getType())->getBitWidth() == 1 &&
          innerType != ret->getType()) {
        assert(innerType == Type::getInt8Ty(malloc->getContext()));
      } else {
        if (innerType != malloc->getType()) {
          std::string str;
          raw_string_ostream ss(str);
          ss << "Illegal loop cache type:\n";
          ss << *oldFunc << "\n";
          ss << *newFunc << "\n";
          ss << "innerType: " << *innerType << "\n";
          ss << "malloc->getType(): " << *malloc->getType() << "\n";
          ss << "ret: " << *ret << " - " << *ret->getType() << "\n";
          ss << "malloc: " << *malloc << "\n";
          if (CustomErrorHandler) {
            CustomErrorHandler(str.c_str(), wrap(malloc),
                               ErrorType::InternalError, nullptr, nullptr,
                               nullptr);
          } else {
            DebugLoc loc;
            if (auto I = dyn_cast<Instruction>(malloc))
              EmitFailure("LoopCache", I->getDebugLoc(), I, ss.str());
            else
              EmitFailure("LoopCache", DebugLoc(), newFunc, ss.str());
          }
          return UndefValue::get(malloc->getType());
        }
      }

      LimitContext lctx(/*ReverseLimit*/ reverseBlocks.size() > 0,
                        hoisted ? hoisted : BuilderQ.GetInsertBlock());
      bool borrowed = callerOwnedSlots &&
                      callerOwnedSlots->count(idx < 0 ? 0 : (unsigned)idx);
      AllocaInst *cache = createCacheForScope(
          lctx, malloc->getType(), "mdyncache_fromtape",
          ((DiffeGradientUtils *)this)->FreeMemory && !borrowed, false,
          /*extraSize*/ nullptr, tapeField);
      auto packedField = packedCacheFields.find(cache);
      if (tapeField && (packedField == packedCacheFields.end() ||
                        !packedField->second.table)) {
        std::string str;
        raw_string_ostream ss(str);
        ss << "A packed cache group's field read from the tape is not packed "
              "in this pass:\n";
        ss << "malloc: " << *malloc << " idx: " << idx << "\n";
        if (CustomErrorHandler) {
          CustomErrorHandler(str.c_str(), wrap(malloc),
                             ErrorType::InternalError, nullptr, nullptr,
                             nullptr);
        } else {
          if (auto I = dyn_cast<Instruction>(malloc))
            EmitFailure("LoopCache", I->getDebugLoc(), I, ss.str());
          else
            EmitFailure("LoopCache", DebugLoc(), newFunc, ss.str());
        }
        return UndefValue::get(malloc->getType());
      }
      assert(malloc);
      bool isi1 = malloc->getType()->isIntegerTy() &&
                  cast<IntegerType>(malloc->getType())->getBitWidth() == 1;
      assert(isa<PointerType>(cache->getType()));
#if LLVM_VERSION_MAJOR < 17
#if LLVM_VERSION_MAJOR >= 15
      if (cache->getContext().supportsTypedPointers()) {
#endif
        assert(cache->getType()->getPointerElementType() == ret->getType());
#if LLVM_VERSION_MAJOR >= 15
      }
#endif
#endif
      entryBuilder.CreateStore(ret, cache);
      // Every field of a group holds the group's table; its first one to be
      // read stores it in the group's own copy.
      if (packedField != packedCacheFields.end() && packedField->second.table &&
          packedTapeTablesStored.insert(packedField->second.table).second)
        entryBuilder.CreateStore(ret, packedField->second.table);

      auto v = lookupValueFromCache(malloc->getType(), /*forwardPass*/ true,
                                    BuilderQ, lctx, cache, isi1,
                                    /*available*/ ValueToValueMapTy());
      if (malloc) {
        assert(v->getType() == malloc->getType());
      }
      insert_or_assign(scopeMap, v,
                       std::make_pair(AssertingVH<AllocaInst>(cache), ctx));
      ret = cast<Instruction>(v);
    }

    if (malloc && !isa<UndefValue>(malloc)) {
      if (malloc->getType() != ret->getType()) {
        llvm::errs() << *oldFunc << "\n";
        llvm::errs() << *newFunc << "\n";
        llvm::errs() << *malloc << "\n";
        llvm::errs() << *ret << "\n";
      }
      assert(malloc->getType() == ret->getType());

      if (tapeValueType)
        if (auto *retInst = dyn_cast<Instruction>(ret))
          retInst->setMetadata("enzyme_type", tapeValueType);

      if (replace) {
        auto found = newToOriginalFn.find(malloc);
        if (found != newToOriginalFn.end()) {
          Value *orig = found->second;
          originalToNewFn[orig] = ret;
          newToOriginalFn.erase(malloc);
          newToOriginalFn[ret] = orig;
        }
      }

      if (auto found = findInMap(scopeMap, malloc)) {
        // There already exists an alloaction for this, we should fully remove
        // it
        if (!inLoop) {

          // Remove stores into
          SmallVector<Instruction *, 3> stores(
              scopeInstructions[found->first].begin(),
              scopeInstructions[found->first].end());
          scopeInstructions.erase(found->first);
          for (int i = stores.size() - 1; i >= 0; i--) {
            erase(stores[i]);
          }

          SmallVector<User *, 4> users;
          for (auto u : found->first->users()) {
            users.push_back(u);
          }
          for (auto u : users) {
            if (auto li = dyn_cast<LoadInst>(u)) {
              IRBuilder<> lb(li);
              if (replace) {

                Value *replacewith =
                    (idx < 0) ? tape
                              : lb.CreateExtractValue(tape, {(unsigned)idx});
                if (!inLoop && omp) {
                  Value *tid = ompThreadId();
                  Value *tPtr = lb.CreateInBoundsGEP(li->getType(), replacewith,
                                                     ArrayRef<Value *>(tid));
                  replacewith = lb.CreateLoad(li->getType(), tPtr);
                }
                if (li->getType() != replacewith->getType()) {
                  llvm::errs() << " oldFunc: " << *oldFunc << "\n";
                  llvm::errs() << " newFunc: " << *newFunc << "\n";
                  llvm::errs() << " malloc: " << *malloc << "\n";
                  llvm::errs() << " li: " << *li << "\n";
                  llvm::errs() << " u: " << *u << "\n";
                  llvm::errs() << " replacewith: " << *replacewith
                               << " idx=" << idx << " - tape=" << *tape << "\n";
                }
                assert(li->getType() == replacewith->getType());
                if (tapeValueType)
                  if (auto *replaceInst = dyn_cast<Instruction>(replacewith))
                    replaceInst->setMetadata("enzyme_type", tapeValueType);
                li->replaceAllUsesWith(replacewith);
              } else {
                auto phi =
                    lb.CreatePHI(li->getType(), 0, li->getName() + "_cfrphi");
                unwrappedLoads[phi] = malloc;
                li->replaceAllUsesWith(phi);
              }
              erase(li);
            } else {
              llvm::errs() << "newFunc: " << *newFunc << "\n";
              llvm::errs() << "malloc: " << *malloc << "\n";
              llvm::errs() << "scopeMap[malloc]: " << *found->first << "\n";
              llvm::errs() << "u: " << *u << "\n";
              assert(0 && "illegal use for out of loop scopeMap1");
            }
          }

          {
            AllocaInst *preerase = found->first;
            scopeMap.erase(malloc);
            erase(preerase);
          }
        } else {
          // The reads of the cache this pass made, emitted so far, index the
          // records of the tape's group from here on: the loads of the cache
          // below become the group's table.
          if (tapeField) {
            auto late = packedLateFields.find(found->first);
            if (late == packedLateFields.end()) {
              std::string str;
              raw_string_ostream ss(str);
              ss << "A cache this pass made is replaced by a packed cache "
                    "group's field from the tape, but cannot read it as one:\n";
              ss << "malloc: " << *malloc << " idx: " << idx << "\n";
              if (CustomErrorHandler) {
                CustomErrorHandler(str.c_str(), wrap(malloc),
                                   ErrorType::InternalError, nullptr, nullptr,
                                   nullptr);
              } else if (auto I = dyn_cast<Instruction>(malloc)) {
                EmitFailure("LoopCache", I->getDebugLoc(), I, ss.str());
              } else {
                EmitFailure("LoopCache", DebugLoc(), newFunc, ss.str());
              }
            } else {
              auto i64 = Type::getInt64Ty(malloc->getContext());
              late->second.widthStore->setOperand(
                  0, ConstantInt::get(i64, tapeField->width));
              late->second.fieldStore->setOperand(
                  0, ConstantInt::get(i64, tapeField->field));
            }
          }
          // A local packed buffer is loaded for its final free. Remove
          // those uses before erasing the stack slots and stores that the
          // augmented pass replaces with the cache on tape.
          SmallVector<CallInst *, 3> tofree(scopeFrees[found->first].begin(),
                                            scopeFrees[found->first].end());
          scopeFrees.erase(found->first);
          for (auto freeinst : tofree) {
            // This deque contains a list of operations
            // we can erasing upon erasing the free (and so on).
            // Since multiple operations can have the same operand,
            // this deque can contain the same value multiple times.
            // To remedy this we use a tracking value handle which will
            // be set to null when erased.
            std::deque<WeakTrackingVH> ops = {freeinst->getArgOperand(0)};
            erase(freeinst);

            while (ops.size()) {
              auto z = dyn_cast_or_null<Instruction>(ops[0]);
              ops.pop_front();
              // Do not erase the cache allocation itself, even if the
              // free was its last user (e.g. when the lookups of the cache
              // were erased again by a failed unwrap): scopeMap still holds
              // it, and it is erased below if requested.
              if (z && z != found->first && z->getNumUses() == 0 &&
                  !z->isUsedByMetadata()) {
                for (unsigned i = 0; i < z->getNumOperands(); ++i) {
                  ops.push_back(z->getOperand(i));
                }
                erase(z);
              }
            }
          }

          // Discard the temporary allocation and its stores in reverse order.
          SmallVector<Instruction *, 3> stores(
              scopeInstructions[found->first].begin(),
              scopeInstructions[found->first].end());
          scopeInstructions.erase(found->first);
          scopeAllocs.erase(found->first);
          for (int i = stores.size() - 1; i >= 0; i--) {
            erase(stores[i]);
          }

          // uses of the alloc
          SmallVector<User *, 4> users;
          for (auto u : found->first->users()) {
            users.push_back(u);
          }
          for (auto u : users) {
            if (auto li = dyn_cast<LoadInst>(u)) {
              // even with replace off, this can be replaced
              // as since we're in a loop this load is a load of cache
              // not of the final value (thereby overwriting the new
              // inst
              IRBuilder<> lb(li);
              auto replacewith =
                  (idx < 0) ? tape
                            : lb.CreateExtractValue(tape, {(unsigned)idx});
              li->replaceAllUsesWith(replacewith);
              erase(li);
            } else {
              llvm::errs() << "newFunc: " << *newFunc << "\n";
              llvm::errs() << "malloc: " << *malloc << "\n";
              llvm::errs() << "scopeMap[malloc]: " << *found->first << "\n";
              llvm::errs() << "u: " << *u << "\n";
              assert(0 && "illegal use for out of loop scopeMap2");
            }
          }

          AllocaInst *preerase = found->first;
          scopeMap.erase(malloc);
          if (replace)
            erase(preerase);
        }
      }
      if (replace)
        cast<Instruction>(malloc)->replaceAllUsesWith(ret);
      ret->takeName(malloc);
      if (replace) {
        auto malloci = cast<Instruction>(malloc);
        if (malloci == &*BuilderQ.GetInsertPoint()) {
          BuilderQ.SetInsertPoint(malloci->getNextNode());
        }
        erase(malloci);
      }
    }
    return ret;
  } else {
    assert(malloc);

    if (isUncachedTapeArg(idx))
      return malloc;

    assert(idx >= 0 && (unsigned)idx == addedTapeVals.size());

    if (isa<UndefValue>(malloc)) {
      addedTapeVals.push_back(malloc);
      return malloc;
    }

    // An argument of the function being differentiated is available unchanged
    // in the split consumer pass, so encode its original argument identity
    // directly in `tapeIndices` without allocating a tape slot.
    if (std::optional<UncachedTapeArg> uncachedArg =
            findUncachedTapeArg(*this, malloc)) {
      assert(lastTapeIndex && *lastTapeIndex == idx &&
             "expected newly inserted tapeIndices slot for uncached argument");
      *lastTapeIndex = encodeUncachedTapeArg(*uncachedArg);
      lastTapeIndex = nullptr;
      --tapeidx;
      return malloc;
    }

    // Packing adds a use that was absent when the index was computed.
    if (auto *inst = dyn_cast<Instruction>(malloc))
      if (isAddressIndex(isOriginal(inst)))
        inst->setMetadata("enzyme_taped_index",
                          MDNode::get(inst->getContext(), {}));

    LimitContext ctx(/*ReverseLimit*/ reverseBlocks.size() > 0,
                     BuilderQ.GetInsertBlock());
    if (auto inst = dyn_cast<Instruction>(malloc))
      ctx = LimitContext(/*ReverseLimit*/ reverseBlocks.size() > 0,
                         inst->getParent());
    if (hoisted)
      ctx = LimitContext(/*ReverseLimit*/ reverseBlocks.size() > 0, hoisted);
    if (auto found = findInMap(scopeMap, malloc)) {
      ctx = found->second;
    }

    bool inLoop;

    if (ctx.ForceSingleIteration) {
      inLoop = true;
      ctx.ForceSingleIteration = false;
    } else {
      LoopContext lc;
      inLoop = getContext(ctx.Block, lc);
    }

    if (!inLoop) {
      Value *toStoreInTape = malloc;
      if (omp) {
        Value *numThreads = ompNumThreads();
        Value *tid = ompThreadId();
        IRBuilder<> entryBuilder(inversionAllocs);

        auto firstallocation =
            CreateAllocation(entryBuilder, malloc->getType(), numThreads,
                             malloc->getName() + "_malloccache");
        Value *tPtr = entryBuilder.CreateInBoundsGEP(
            malloc->getType(), firstallocation, ArrayRef<Value *>(tid));
        if (auto inst = dyn_cast<Instruction>(malloc)) {
          // Store after all phis of the block when caching a phi.
          entryBuilder.SetInsertPoint(
              getFirstNonPHIOrPlaceholder(inst->getNextNode()));
        }
        entryBuilder.CreateStore(malloc, tPtr);
        toStoreInTape = firstallocation;
      }
      addedTapeVals.push_back(toStoreInTape);
      return malloc;
    }

    ensureLookupCached(
        cast<Instruction>(malloc),
        /*shouldFree=*/reverseBlocks.size() > 0,
        /*scope*/ hoisted,
        cast<Instruction>(malloc)->getMetadata(LLVMContext::MD_tbaa));
    auto found2 = scopeMap.find(malloc);
    assert(found2 != scopeMap.end());
    assert(found2->second.first);

    // A field of a packed cache group puts the group's table on the tape.
    // Note where it sits, for the passes that read the tape (packedTapeLayout).
    auto packedField = packedCacheFields.find(found2->second.first);
    if (packedField != packedCacheFields.end() && packedField->second.group)
      packedTapeCandidates[idx] =
          std::make_pair(packedField->second.group, packedField->second.index);

    const auto &allocations = scopeAllocs[found2->second.first];
    CallInst *allocation = allocations.front();
    // A single bounded cache of pointer-free values (integers, floating-point
    // numbers and fixed vectors, arrays or records of them) has exactly one
    // allocation and one matching reverse free. Leave ragged, pointer and
    // custom caches alone.
    if (collectCallerBuffers && allocations.size() == 1 &&
        isCallerOwnedCacheElement(malloc->getType()) &&
        allocation->getCalledFunction() &&
        allocation->getCalledFunction()->getName() == "malloc" &&
        allocation->arg_size() == 1 &&
        allocation->getArgOperand(0)->getType()->isIntegerTy(64) &&
        allocation->getType() == getInt8PtrTy(newFunc->getContext()) &&
        allocation->getMetadata("enzyme_cache_alloc") &&
        !allocation->getMetadata("enzyme_ompfor") &&
        getSubLimits(true, nullptr, ctx).size() == 1)
      callerBufferAllocations[idx] = allocation;
    Value *toadd = allocation;
    for (auto u : toadd->users()) {
      if (auto ci = dyn_cast<CastInst>(u)) {
        toadd = ci;
        break;
      }
    }

    // llvm::errs() << " malloc: " << *malloc << "\n";
    // llvm::errs() << " toadd: " << *toadd << "\n";
#if LLVM_VERSION_MAJOR < 17
#if LLVM_VERSION_MAJOR >= 15
    if (toadd->getContext().supportsTypedPointers()) {
#endif
      Type *innerType = toadd->getType();
      for (size_t i = 0,
                  limit = getSubLimits(
                              /*inForwardPass*/ true, nullptr,
                              LimitContext(
                                  /*ReverseLimit*/ reverseBlocks.size() > 0,
                                  hoisted ? hoisted
                                          : BuilderQ.GetInsertBlock()))
                              .size();
           i < limit; ++i) {
        innerType = innerType->getPointerElementType();
      }
      if (EfficientBoolCache && malloc->getType()->isIntegerTy() &&
          toadd->getType() != innerType &&
          cast<IntegerType>(malloc->getType())->getBitWidth() == 1) {
        assert(innerType == Type::getInt8Ty(toadd->getContext()));
      } else {
        if (innerType != malloc->getType()) {
          llvm::errs() << "oldFunc:" << *oldFunc << "\n";
          llvm::errs() << "newFunc: " << *newFunc << "\n";
          llvm::errs() << " toadd: " << *toadd << "\n";
          llvm::errs() << "innerType: " << *innerType << "\n";
          llvm::errs() << "malloc: " << *malloc << "\n";
        }
        assert(innerType == malloc->getType());
      }
#if LLVM_VERSION_MAJOR >= 15
    }
#endif
#endif
    addedTapeVals.push_back(toadd);
    return malloc;
  }
  llvm::errs()
      << "Fell through on cacheForReverse. This should never happen.\n";
  assert(false);
}

std::map<unsigned, PackedTapeField> GradientUtils::packedTapeLayout() const {
  std::map<unsigned, PackedTapeField> layout;
  std::map<const PackedCacheGroup *, unsigned> groups;
  for (const auto &candidate : packedTapeCandidates) {
    const PackedCacheGroup *group = candidate.second.first;
    assert(group->table && !group->allocations.empty());
    assert(candidate.first < addedTapeVals.size());
    assert(!addedTapeVals[candidate.first] ||
           addedTapeVals[candidate.first]->stripPointerCasts() ==
               group->allocations.front());
    // A group of one cache has records of one value and one table to free,
    // as the cache would have alone: the passes reading the tape read it as
    // an ungrouped cache.
    if (group->fields == 1)
      continue;
    auto number = groups.emplace(group, groups.size()).first->second;
    layout[candidate.first] =
        PackedTapeField{number, candidate.second.second, group->fields};
  }
  return layout;
}

BasicBlock *GradientUtils::prepRematerializedLoopEntry(LoopContext &lc) {
  auto header = lc.header;
  SmallPtrSet<Instruction *, 1> loopRematerializations;
  SmallPtrSet<Instruction *, 1> loopReallocations;
  SmallPtrSet<Instruction *, 1> loopShadowReallocations;
  SmallSetVector<Instruction *, 1> loopShadowZeroInits;
  SmallPtrSet<Instruction *, 1> loopShadowRematerializations;
  Loop *origLI = nullptr;
  for (const auto &pair : rematerializableAllocations) {
    if (pair.second.LI &&
        getNewFromOriginal(pair.second.LI->getHeader()) == header) {
      if (allocationsToBeRematerialized.count(pair.first)) {
        if (auto inst = dyn_cast<Instruction>(pair.first))
          if (pair.second.LI->contains(inst->getParent())) {
            loopReallocations.insert(inst);
          }
        for (auto I : pair.second.stores)
          loopRematerializations.insert(I);
        origLI = pair.second.LI;
      }
    }
  }
  for (const auto &pair : backwardsOnlyShadows) {
    if (pair.second.LI &&
        getNewFromOriginal(pair.second.LI->getHeader()) == header) {
      if (auto inst = dyn_cast<Instruction>(pair.first)) {
        bool restoreStores = false;
        if (pair.second.LI->contains(inst->getParent())) {
          // TODO later make it so primalInitialize can be restored
          // rather than cached from primal
          if (!pair.second.primalInitialize) {
            loopShadowReallocations.insert(inst);
            restoreStores = true;
          }
        } else {
          // if (pair.second.primalInitialize) {
          //  loopShadowZeroInits.insert(inst);
          //}
          restoreStores = true;
        }
        if (restoreStores) {
          for (auto I : pair.second.stores) {
            loopShadowRematerializations.insert(I);
          }
        }
        origLI = pair.second.LI;
      }
    }
  }
  if (loopRematerializations.size() != 0 || loopReallocations.size() != 0 ||
      loopShadowRematerializations.size() != 0 ||
      loopShadowReallocations.size() != 0 || loopShadowZeroInits.size() != 0) {
    auto found = rematerializedLoops_cache.find(header);
    if (found != rematerializedLoops_cache.end()) {
      return found->second;
    }

    BasicBlock *enterB =
        BasicBlock::Create(header->getContext(), "remat_enter", newFunc);
    rematerializedLoops_cache[header] = enterB;
    std::map<BasicBlock *, BasicBlock *> origToNewForward;
    for (auto B : origLI->getBlocks()) {
      BasicBlock *newB = BasicBlock::Create(
          B->getContext(), "remat_" + header->getName() + "_" + B->getName(),
          newFunc);
      origToNewForward[B] = newB;
      reverseBlockToPrimal[newB] = getNewFromOriginal(B);
      if (B == origLI->getHeader()) {
        IRBuilder<> NB(newB);
        for (auto inst : loopShadowZeroInits) {
          auto anti = lookupM(invertPointerM(inst, NB), NB);
          StringRef funcName;
          SmallVector<Value *, 8> args;
          if (auto orig = dyn_cast<CallInst>(inst)) {
#if LLVM_VERSION_MAJOR >= 14
            for (auto &arg : orig->args())
#else
            for (auto &arg : orig->arg_operands())
#endif
            {
              args.push_back(lookupM(getNewFromOriginal(arg), NB));
            }
            funcName = getFuncNameFromCall(orig);
          } else if (auto AI = dyn_cast<AllocaInst>(inst)) {
            funcName = "malloc";
            Value *sz = lookupM(getNewFromOriginal(AI->getArraySize()), NB);

            auto ci = ConstantInt::get(
                sz->getType(),
                B->getParent()
                        ->getParent()
                        ->getDataLayout()
                        .getTypeAllocSizeInBits(AI->getAllocatedType()) /
                    8);
            sz = NB.CreateMul(sz, ci);
            args.push_back(sz);
          }
          assert(funcName.size());

          applyChainRule(
              NB,
              [&](Value *anti) {
                zeroKnownAllocation(NB, anti, args, funcName, TLI,
                                    dyn_cast<CallInst>(inst));
              },
              anti);
        }
      }
    }

    ValueToValueMapTy available;

    {
      IRBuilder<> NB(enterB);
      NB.CreateBr(origToNewForward[origLI->getHeader()]);
    }

    std::function<void(Loop *, bool)> handleLoop = [&](Loop *OL, bool subLoop) {
      if (subLoop) {
        auto Header = OL->getHeader();
        IRBuilder<> NB(origToNewForward[Header]);
        LoopContext flc;
        getContext(getNewFromOriginal(Header), flc);

        auto iv = NB.CreatePHI(flc.var->getType(), 2, "fiv");
        auto inc = NB.CreateAdd(iv, ConstantInt::get(iv->getType(), 1));

        for (auto PH : predecessors(Header)) {
          if (notForAnalysis.count(PH))
            continue;

          if (OL->contains(PH))
            iv->addIncoming(inc, origToNewForward[PH]);
          else
            iv->addIncoming(ConstantInt::get(iv->getType(), 0),
                            origToNewForward[PH]);
        }
        available[flc.var] = iv;
        available[flc.incvar] = inc;
      }
      for (auto SL : OL->getSubLoops())
        handleLoop(SL, /*subLoop*/ true);
    };
    handleLoop(origLI, /*subLoop*/ false);

    for (auto B : origLI->getBlocks()) {
      auto newB = origToNewForward[B];
      IRBuilder<> NB(newB);

      // TODO fill available with relevant IV's surrounding and
      // IV's of inner loop phi's

      for (auto &I : *B) {
        // Only handle store, memset, and Julia write barriers
        if (loopRematerializations.count(&I)) {
          if (auto SI = dyn_cast<StoreInst>(&I)) {
            auto ts = NB.CreateStore(
                lookupM(getNewFromOriginal(SI->getValueOperand()), NB,
                        available),
                lookupM(getNewFromOriginal(SI->getPointerOperand()), NB,
                        available));
            llvm::SmallVector<unsigned int, 9> ToCopy2(MD_ToCopy);
            ToCopy2.push_back(LLVMContext::MD_noalias);
            ToCopy2.push_back(LLVMContext::MD_alias_scope);
            ts->copyMetadata(*SI, ToCopy2);
            ts->setAlignment(SI->getAlign());
            ts->setVolatile(SI->isVolatile());
            ts->setOrdering(SI->getOrdering());
            ts->setSyncScopeID(SI->getSyncScopeID());
            ts->setDebugLoc(getNewFromOriginal(I.getDebugLoc()));
          } else if (auto CI = dyn_cast<CallInst>(&I)) {
            StringRef funcName = getFuncNameFromCall(CI);
            if (funcName == "enzyme_zerotype")
              continue;
            if (isJuliaWriteBarrier(funcName) || isa<MemSetInst>(&I) ||
                isa<MemTransferInst>(&I)) {

              // TODO
              SmallVector<Value *, 2> args;
#if LLVM_VERSION_MAJOR >= 14
              for (auto &arg : CI->args())
#else
              for (auto &arg : CI->arg_operands())
#endif
                args.push_back(lookupM(getNewFromOriginal(arg), NB, available));

              SmallVector<ValueType, 2> BundleTypes(args.size(),
                                                    ValueType::Primal);

              auto Defs = getInvertedBundles(CI, BundleTypes, NB,
                                             /*lookup*/ true, available);
              auto cal = NB.CreateCall(CI->getFunctionType(),
                                       CI->getCalledOperand(), args, Defs);
              cal->setAttributes(CI->getAttributes());
              cal->setCallingConv(CI->getCallingConv());
              cal->setDebugLoc(getNewFromOriginal(I.getDebugLoc()));
            } else {
              assert(isDeallocationFunction(funcName, TLI));
              continue;
            }
          } else {
            assert(0 && "unhandlable loop rematerialization instruction");
          }
        } else if (loopReallocations.count(&I)) {
          LimitContext lctx(/*ReverseLimit*/ reverseBlocks.size() > 0,
                            &newFunc->getEntryBlock());

          auto inst = getNewFromOriginal((Value *)&I);

          auto found = scopeMap.find(inst);
          if (found == scopeMap.end()) {
            AllocaInst *cache = createCacheForScope(
                lctx, inst->getType(), inst->getName(), /*shouldFree*/ true);
            assert(cache);
            found = insert_or_assign(
                scopeMap, inst,
                std::pair<AssertingVH<AllocaInst>, LimitContext>(cache, lctx));
          }
          auto cache = found->second.first;
          if (auto MD = hasMetadata(&I, "enzyme_fromstack")) {
            auto replacement = NB.CreateAlloca(
                Type::getInt8Ty(I.getContext()),
                lookupM(getNewFromOriginal(I.getOperand(0)), NB, available));
            for (auto MD : {"enzyme_active", "enzyme_inactive", "enzyme_type",
                            "enzymejl_allocart", "enzymejl_allocart_name",
                            "enzymejl_gc_alloc_rt"})
              if (auto M = I.getMetadata(MD))
                replacement->setMetadata(MD, M);
            auto Alignment =
                cast<ConstantInt>(
                    cast<ConstantAsMetadata>(MD->getOperand(0))->getValue())
                    ->getLimitedValue();
            replacement->setAlignment(Align(Alignment));
            replacement->setDebugLoc(getNewFromOriginal(I.getDebugLoc()));
            storeInstructionInCache(lctx, NB, replacement, cache);
          } else if (auto CI = dyn_cast<CallInst>(&I)) {
            SmallVector<Value *, 2> args;
#if LLVM_VERSION_MAJOR >= 14
            for (auto &arg : CI->args())
#else
            for (auto &arg : CI->arg_operands())
#endif
              args.push_back(lookupM(getNewFromOriginal(arg), NB, available));

            SmallVector<ValueType, 2> BundleTypes(args.size(),
                                                  ValueType::Primal);

            auto Defs = getInvertedBundles(CI, BundleTypes, NB,
                                           /*lookup*/ true, available);
            auto cal = NB.CreateCall(CI->getCalledFunction(), args, Defs);
            llvm::SmallVector<unsigned int, 9> ToCopy2(MD_ToCopy);
            ToCopy2.push_back(LLVMContext::MD_noalias);
            ToCopy2.push_back(LLVMContext::MD_alias_scope);
            cal->copyMetadata(*CI, ToCopy2);
            cal->setName("remat_" + CI->getName());
            cal->setAttributes(CI->getAttributes());
            cal->setCallingConv(CI->getCallingConv());
            cal->setDebugLoc(getNewFromOriginal(I.getDebugLoc()));
            storeInstructionInCache(lctx, NB, cal, cache);
          } else {
            llvm::errs() << " realloc: " << I << "\n";
            llvm_unreachable("Unknown loop reallocation");
          }
        }
        if (loopShadowRematerializations.count(&I)) {
          if (auto SI = dyn_cast<StoreInst>(&I)) {
            Value *orig_ptr = SI->getPointerOperand();
            Value *orig_val = SI->getValueOperand();
            Type *valType = orig_val->getType();
            assert(!isConstantValue(orig_ptr));

            auto &DL = newFunc->getParent()->getDataLayout();

            bool constantval = isConstantValue(orig_val) ||
                               parseTBAA(I, DL, nullptr)[{-1}].isIntegral();

            // TODO allow recognition of other types that could contain
            // pointers [e.g. {void*, void*} or <2 x i64> ]
            auto storeSize = DL.getTypeSizeInBits(valType) / 8;

            //! Storing a floating point value
            Type *FT = nullptr;
            if (valType->isFPOrFPVectorTy()) {
              FT = valType->getScalarType();
            } else if (!valType->isPointerTy()) {
              if (looseTypeAnalysis) {
                auto fp = TR.firstPointer(storeSize, orig_ptr, &I, this,
                                          /*errifnotfound*/ nullptr,
                                          /*pointerIntSame*/ true);
                if (fp.isKnown()) {
                  FT = fp.isFloat();
                  llvm::errs() << "assuming type as " << fp.str()
                               << " for store: " << I << "\n";
                } else if (isa<ConstantInt>(orig_val) ||
                           valType->isIntOrIntVectorTy()) {
                  llvm::errs()
                      << "assuming type as integral for store: " << I << "\n";
                  FT = nullptr;
                } else {
                  TR.firstPointer(storeSize, orig_ptr, &I, this,
                                  /*errifnotfound*/ &NB,
                                  /*pointerIntSame*/ true);
                }
              } else {
                auto fp = TR.firstPointer(storeSize, orig_ptr, &I, this,
                                          /*errifnotfound*/ nullptr,
                                          /*pointerIntSame*/ true);
                if ((!fp.isKnown() || fp == BaseType::Anything) &&
                    isa<Constant>(orig_val) &&
                    cast<Constant>(orig_val)->isNullValue()) {
                  FT = nullptr;
                } else {
                  FT = TR.firstPointer(storeSize, orig_ptr, &I, this,
                                       /*errifnotfound*/ &NB,
                                       /*pointerIntSame*/ true)
                           .isFloat();
                }
              }
            }
            if (!FT) {
              Value *valueop = nullptr;
              if (constantval) {
                Value *val =
                    lookupM(getNewFromOriginal(orig_val), NB, available);
                valueop = val;
                if (getWidth() > 1) {
                  Value *array = UndefValue::get(getShadowType(val->getType()));
                  for (unsigned i = 0; i < getWidth(); ++i) {
                    array = NB.CreateInsertValue(array, val, {i});
                  }
                  valueop = array;
                }
              } else {
                valueop = lookupM(invertPointerM(orig_val, NB), NB, available);
              }
              SmallVector<Metadata *, 1> prevScopes;
              if (auto prev = SI->getMetadata(LLVMContext::MD_alias_scope)) {
                for (auto &M : cast<MDNode>(prev)->operands()) {
                  prevScopes.push_back(M);
                }
              }
              SmallVector<Metadata *, 1> prevNoAlias;
              if (auto prev = SI->getMetadata(LLVMContext::MD_noalias)) {
                for (auto &M : cast<MDNode>(prev)->operands()) {
                  prevNoAlias.push_back(M);
                }
              }
              auto align = SI->getAlign();
              setPtrDiffe(SI, orig_ptr, valueop, NB, align, 0, storeSize,
                          SI->isVolatile(), SI->getOrdering(),
                          SI->getSyncScopeID(),
                          /*mask*/ nullptr, prevNoAlias, prevScopes,
                          /*needs_post_cache*/ false, available);
            }
            // TODO shadow memtransfer
          } else if (auto MS = dyn_cast<MemSetInst>(&I)) {
            if (!isConstantValue(MS->getArgOperand(0))) {
              Value *shadow = lookupM(invertPointerM(MS->getArgOperand(0), NB),
                                      NB, available);
              Value *value = lookupM(getNewFromOriginal(MS->getArgOperand(1)),
                                     NB, available);
              Value *length = lookupM(getNewFromOriginal(MS->getArgOperand(2)),
                                      NB, available);
              Value *isVolatile = lookupM(
                  getNewFromOriginal(MS->getArgOperand(3)), NB, available);

              ValueType BundleTypes[4] = {ValueType::Shadow, ValueType::Primal,
                                          ValueType::Primal, ValueType::Primal};
              auto Defs = getInvertedBundles(MS, BundleTypes, NB,
                                             /*lookup*/ true, available);
              auto rule = [&](Value *dst) {
                auto cal =
                    NB.CreateCall(MS->getCalledFunction(),
                                  {dst, value, length, isVolatile}, Defs);
                llvm::SmallVector<unsigned int, 9> ToCopy2(MD_ToCopy);
                ToCopy2.push_back(LLVMContext::MD_noalias);
                ToCopy2.push_back(LLVMContext::MD_alias_scope);
                cal->copyMetadata(*MS, ToCopy2);
                cal->setAttributes(MS->getAttributes());
                cal->setCallingConv(MS->getCallingConv());
                cal->setDebugLoc(getNewFromOriginal(I.getDebugLoc()));
              };
              applyChainRule(NB, rule, shadow);
            }
          } else if (auto CI = dyn_cast<CallInst>(&I)) {
            StringRef funcName = getFuncNameFromCall(CI);
            if (isJuliaWriteBarrier(funcName)) {

              // TODO
              SmallVector<Value *, 3> args;
              auto shadowBarrier = getShadowJuliaWriteBarrier(
                  CI, args, [&](Value *arg) { return isConstantValue(arg); },
                  [&](Value *arg) {
                    return lookupM(invertPointerM(arg, NB), NB, available);
                  });

              if (shadowBarrier) {
                SmallVector<ValueType, 2> BundleTypes(args.size(),
                                                      ValueType::Primal);

                auto Defs = getInvertedBundles(CI, BundleTypes, NB,
                                               /*lookup*/ true, available);
                auto cal = NB.CreateCall(shadowBarrier, args, Defs);
                cal->setAttributes(CI->getAttributes());
                cal->setCallingConv(CI->getCallingConv());
                cal->setDebugLoc(getNewFromOriginal(I.getDebugLoc()));
              }
            } else {
              assert(isDeallocationFunction(funcName, TLI));
              continue;
            }
          } else {
            assert(0 &&
                   "unhandlable loop shadow rematerialization instruction");
          }
        } else if (loopShadowReallocations.count(&I)) {

          LimitContext lctx(/*ReverseLimit*/ reverseBlocks.size() > 0,
                            &newFunc->getEntryBlock());
          auto ipfound = invertedPointers.find(&I);
          PHINode *placeholder = cast<PHINode>(&*ipfound->second);

          auto found = scopeMap.find(placeholder);
          if (found == scopeMap.end()) {
            AllocaInst *cache = createCacheForScope(
                lctx, placeholder->getType(), placeholder->getName(),
                /*shouldFree*/ true);
            assert(cache);
            Value *placeholder_tmp = placeholder;
            found = insert_or_assign(
                scopeMap, placeholder_tmp,
                std::pair<AssertingVH<AllocaInst>, LimitContext>(cache, lctx));
          }
          auto cache = found->second.first;
          Value *anti = nullptr;

          if (auto orig = dyn_cast<CallInst>(&I)) {
            StringRef funcName = getFuncNameFromCall(orig);
            assert(funcName.size());

            SmallVector<Value *, 8> args;
#if LLVM_VERSION_MAJOR >= 14
            for (auto &arg : orig->args())
#else
            for (auto &arg : orig->arg_operands())
#endif
            {
              args.push_back(lookupM(getNewFromOriginal(arg), NB));
            }

            placeholder->setName("");
            if (shadowHandlers.find(funcName) != shadowHandlers.end()) {

              anti = shadowHandlers[funcName](NB, orig, args, this);
            } else {
              // On a Julia that zeroes allocations in late-gc-lowering, let it
              // zero the whole shadow instead of emitting a memset.
              bool zeroWithBundle = !hasMetadata(orig, "enzyme_fromstack") &&
                                    canZeroAllocationWithBundle(orig);
              auto Defs = getAllocationZeroingBundles(orig, NB, /*lookup*/ true,
                                                      zeroWithBundle ? args[1]
                                                                     : nullptr);
              auto rule = [&]() {
                Value *anti = NB.CreateCall(orig->getFunctionType(),
                                            orig->getCalledOperand(), args,
                                            Defs, orig->getName() + "'mi");
                cast<CallInst>(anti)->setAttributes(orig->getAttributes());
                // As isPoolShadow in CallDerivatives.cpp: the reverse pass
                // frees this shadow, and asks the same question of it.
                if (!poolAllocationsNeedPairing(*orig->getModule()) ||
                    mode == DerivativeMode::ReverseModeCombined ||
                    allocationsWithGuaranteedFree.count(orig))
                  markPoolAllocation(cast<CallInst>(anti));
                if (zeroWithBundle)
                  markAllocationZeroed(cast<CallInst>(anti));
                cast<CallInst>(anti)->setCallingConv(orig->getCallingConv());
                cast<CallInst>(anti)->setDebugLoc(
                    getNewFromOriginal(I.getDebugLoc()));

                cast<CallInst>(anti)->addAttribute(AttributeList::ReturnIndex,
                                                   Attribute::NoAlias);
                cast<CallInst>(anti)->addAttribute(AttributeList::ReturnIndex,
                                                   Attribute::NonNull);
                return anti;
              };

              anti = applyChainRule(orig->getType(), NB, rule);

              if (auto MD = hasMetadata(orig, "enzyme_fromstack")) {
                auto rule = [&](Value *anti) {
                  AllocaInst *replacement = NB.CreateAlloca(
                      Type::getInt8Ty(orig->getContext()), args[0]);
                  for (auto MD :
                       {"enzyme_active", "enzyme_inactive", "enzyme_type",
                        "enzymejl_allocart", "enzymejl_allocart_name"})
                    if (auto M = I.getMetadata(MD))
                      replacement->setMetadata(MD, M);
                  replacement->takeName(anti);
                  auto Alignment = cast<ConstantInt>(cast<ConstantAsMetadata>(
                                                         MD->getOperand(0))
                                                         ->getValue())
                                       ->getLimitedValue();
                  replacement->setAlignment(Align(Alignment));
                  replacement->setDebugLoc(getNewFromOriginal(I.getDebugLoc()));
                  return replacement;
                };

                Value *replacement = applyChainRule(
                    Type::getInt8Ty(orig->getContext()), NB, rule, anti);

                replaceAWithB(cast<Instruction>(anti), replacement);
                erase(cast<Instruction>(anti));
                anti = replacement;
              }

              if (!zeroWithBundle)
                applyChainRule(
                    NB,
                    [&](Value *anti) {
                      zeroKnownAllocation(NB, anti, args, funcName, TLI, orig);
                    },
                    anti);
            }
          } else {
            llvm_unreachable("Unknown shadow rematerialization value");
          }
          assert(anti);
          storeInstructionInCache(lctx, NB, anti, cache);
        }
      }

      llvm::SmallPtrSet<llvm::BasicBlock *, 8> origExitBlocks;
      getExitBlocks(origLI, origExitBlocks, notForAnalysis);
      // Remap a branch to the header to enter the incremented
      // reverse of that block.
      auto remap = [&](BasicBlock *rB) {
        // Remap of an exit branch is to go to the reverse
        // exiting block.
        if (origExitBlocks.count(rB)) {
          return reverseBlocks[getNewFromOriginal(B)].front();
        }
        // Reverse of an incrementing branch is go to the
        // reverse of the branching block.
        if (rB == origLI->getHeader())
          return reverseBlocks[getNewFromOriginal(B)].front();
        auto found = origToNewForward.find(rB);
        if (found == origToNewForward.end()) {
          llvm::errs() << *newFunc << "\n";
          llvm::errs() << *origLI << "\n";
          llvm::errs() << *rB << "\n";
        }
        assert(found != origToNewForward.end());
        return found->second;
      };

      // TODO clone terminator
      auto TI = B->getTerminator();
      assert(TI);
      if (notForAnalysis.count(B)) {
        NB.CreateUnreachable();
      } else if (auto BI =
                     (isAnyBranch(TI) ? cast<Instruction>(TI) : nullptr)) {
        if (isUnconditionalBranch(BI)) {
          if (notForAnalysis.count(BI->getSuccessor(0)))
            NB.CreateUnreachable();
          else
            NB.CreateBr(remap(BI->getSuccessor(0)));
        } else {
          if (notForAnalysis.count(BI->getSuccessor(0))) {
            if (notForAnalysis.count(BI->getSuccessor(1))) {
              NB.CreateUnreachable();
            } else {
              NB.CreateBr(remap(BI->getSuccessor(1)));
            }
          } else if (notForAnalysis.count(BI->getSuccessor(1))) {
            NB.CreateBr(remap(BI->getSuccessor(0)));
          } else {
            auto S0 = remap(BI->getSuccessor(0));
            auto S1 = remap(BI->getSuccessor(1));
            // The next iteration and every exit lead to the reverse of B, so
            // the choice between them is not needed (nor its cache).
            if (S0 == S1 && BI->getSuccessor(0) != BI->getSuccessor(1))
              NB.CreateBr(S0);
            else
              NB.CreateCondBr(
                  lookupM(getNewFromOriginal(getBranchCondition(BI)), NB,
                          available),
                  S0, S1);
          }
        }
      } else if (auto SI = dyn_cast<SwitchInst>(TI)) {
        BasicBlock *newDest = nullptr;
        SmallVector<std::pair<ConstantInt *, BasicBlock *>, 4> cases;
        if (!notForAnalysis.count(SI->getDefaultDest()))
          newDest = remap(SI->getDefaultDest());
        for (auto cas : SI->cases()) {
          if (notForAnalysis.count(cas.getCaseSuccessor()))
            continue;
          if (!newDest) {
            newDest = remap(cas.getCaseSuccessor());
            continue;
          }
          cases.emplace_back(cas.getCaseValue(), remap(cas.getCaseSuccessor()));
        }
        if (!newDest) {
          NB.CreateUnreachable();
        } else if (cases.empty()) {
          NB.CreateBr(newDest);
        } else {
          Value *cond =
              lookupM(getNewFromOriginal(SI->getCondition()), NB, available);
          auto NSI = NB.CreateSwitch(cond, newDest, cases.size());
          for (auto &cas : cases)
            NSI->addCase(cas.first, cas.second);
        }
      } else {
        assert(isa<UnreachableInst>(TI));
        NB.CreateUnreachable();
      }
      // Fixup phi nodes that may have their predecessors now changed by
      // the phi unwrapping
      if (!notForAnalysis.count(B) &&
          NB.GetInsertBlock() != origToNewForward[B]) {
        for (auto S0 : successors(B)) {
          if (!origToNewForward.count(S0))
            continue;
          auto S = origToNewForward[S0];
          assert(S);
          for (auto I = S->begin(), E = S->end(); I != E; ++I) {
            PHINode *orig = dyn_cast<PHINode>(&*I);
            if (orig == nullptr)
              break;
            for (unsigned Op = 0, NumOps = orig->getNumOperands(); Op != NumOps;
                 ++Op)
              if (orig->getIncomingBlock(Op) == origToNewForward[B])
                orig->setIncomingBlock(Op, NB.GetInsertBlock());
          }
        }
      }
    }
    return enterB;
  }
  return nullptr;
}

/// Given an edge from BB to branchingBlock get the corresponding block to
/// branch to in the reverse pass
BasicBlock *GradientUtils::getReverseOrLatchMerge(BasicBlock *BB,
                                                  BasicBlock *branchingBlock) {
  assert(BB);
  // BB should be a forward pass block, assert that
  if (reverseBlocks.find(BB) == reverseBlocks.end()) {
    llvm::errs() << *oldFunc << "\n";
    llvm::errs() << *newFunc << "\n";
    llvm::errs() << "BB: " << *BB << "\n";
    llvm::errs() << "branchingBlock: " << *branchingBlock << "\n";
  }
  assert(reverseBlocks.find(BB) != reverseBlocks.end());
  assert(reverseBlocks.find(branchingBlock) != reverseBlocks.end());
  LoopContext lc;
  bool inLoop = getContext(BB, lc);

  LoopContext branchingContext;
  bool inLoopContext = getContext(branchingBlock, branchingContext);

  if (!inLoop)
    return reverseBlocks[BB].front();

  auto tup = std::make_tuple(BB, branchingBlock);
  if (newBlocksForLoop_cache.find(tup) != newBlocksForLoop_cache.end())
    return newBlocksForLoop_cache[tup];

  // If we're reversing a latch edge.
  bool incEntering = inLoopContext && branchingBlock == lc.header &&
                     lc.header == branchingContext.header;

  auto L = LI.getLoopFor(BB);
  auto latches = getLatches(L, lc.exitBlocks);
  // If we're reverseing a loop exit.
  bool exitEntering =
      std::find(latches.begin(), latches.end(), BB) != latches.end() &&
      std::find(lc.exitBlocks.begin(), lc.exitBlocks.end(), branchingBlock) !=
          lc.exitBlocks.end();

  // It is illegal to be both an increment into a loop, and exiting the loop.
  assert(!(incEntering && exitEntering));

  // If we're re-entering a loop, prepare a loop-level forward pass to
  // rematerialize any loop-scope rematerialization.

  if (incEntering) {
    BasicBlock *resumeblock = reverseBlocks[BB].front();
    auto tmp_resumeblock = prepRematerializedLoopEntry(lc);
    if (tmp_resumeblock)
      resumeblock = tmp_resumeblock;
    resumeblock = restoreLoopCachedAllocations(lc, resumeblock);
    BasicBlock *incB = BasicBlock::Create(
        BB->getContext(), "inc" + reverseBlocks[lc.header].front()->getName(),
        BB->getParent());
    incB->moveAfter(reverseBlocks[lc.header].back());

    IRBuilder<> tbuild(incB);

    Value *av = tbuild.CreateLoad(lc.var->getType(), lc.antivaralloc);
    Value *sub = tbuild.CreateAdd(av, ConstantInt::get(av->getType(), -1), "",
                                  /*NUW*/ false, /*NSW*/ true);
    tbuild.CreateStore(sub, lc.antivaralloc);
    tbuild.CreateBr(resumeblock);
    return newBlocksForLoop_cache[tup] = incB;
  }

  if (exitEntering) {
    SmallVector<LoopContext, 1> exitingContexts = {lc};

    auto L2 = L;
    while ((L2 = L2->getParentLoop())) {
      LoopContext lc2;
      bool inLoop = getContext(L2->getHeader(), lc2);
      if (!inLoop)
        break;

      auto latches2 = getLatches(L2, lc2.exitBlocks);

      // If we're reverseing a loop exit.
      bool exitEntering2 =
          std::find(latches2.begin(), latches2.end(), BB) != latches2.end() &&
          std::find(lc2.exitBlocks.begin(), lc2.exitBlocks.end(),
                    branchingBlock) != lc2.exitBlocks.end();
      if (exitEntering2) {
        exitingContexts.push_back(lc2);
      } else
        break;
    }

    BasicBlock *resumeblock = reverseBlocks[BB].front();
    BasicBlock *prevBlock = reverseBlocks[branchingBlock].back();

    BasicBlock *outerMerge = nullptr;

    BasicBlock *incB = BasicBlock::Create(
        BB->getContext(),
        "merge" + reverseBlocks[lc.header].front()->getName() + "_" +
            branchingBlock->getName(),
        BB->getParent());
    if (!outerMerge)
      outerMerge = incB;
    incB->moveAfter(prevBlock);

    IRBuilder<> tbuild(prevBlock);

    SmallVector<std::pair<Value *, Value *>, 1> lims;
    ValueToValueMapTy available;
    for (auto I = exitingContexts.rbegin(), E = exitingContexts.rend(); I != E;
         I++) {
      auto &lc = *I;
      auto L = LI.getLoopFor(lc.header);
      Value *lim = nullptr;
      if (lc.dynamic && assumeDynamicLoopOfSizeOne(L)) {
        lim = ConstantInt::get(lc.var->getType(), 0);
      } else if (lc.dynamic) {
        // Must be in a reverse pass fashion for a lookup to index bound to be
        // legal
        assert(/*ReverseLimit*/ reverseBlocks.size() > 0);
        LimitContext lctx(/*ReverseLimit*/ reverseBlocks.size() > 0,
                          lc.preheader);
        lim = lookupValueFromCache(lc.var->getType(),
                                   /*forwardPass*/ false, tbuild, lctx,
                                   getDynamicLoopLimit(L),
                                   /*isi1*/ false, available);
      } else {
        lim = lookupM(lc.trueLimit, tbuild, available);
      }
      available[lc.var] = lim;
      lims.push_back(std::make_pair(lim, (Value *)lc.antivaralloc));
    }

    tbuild.SetInsertPoint(incB);
    for (auto &pair : lims) {
      tbuild.CreateStore(pair.first, pair.second);
    }

    auto tmp_resumeblock = prepRematerializedLoopEntry(exitingContexts.back());
    if (tmp_resumeblock)
      resumeblock = tmp_resumeblock;

    // We are entering the last iteration of all of the loops being exited,
    // restore any allocations cached per iteration of those loops.
    for (auto &exitingContext : exitingContexts)
      resumeblock = restoreLoopCachedAllocations(exitingContext, resumeblock);

    tbuild.CreateBr(resumeblock);

    // This is where the reverse of each loop left here is entered.
    for (auto &exitingContext : exitingContexts) {
      reverseLoopEntries[exitingContext.header].emplace_back(incB, BB);
      auto found = packedReverseStarts.find(exitingContext.header);
      if (found != packedReverseStarts.end())
        for (auto start : found->second)
          storePackedReverseStart(start, incB, BB);
    }

    return newBlocksForLoop_cache[tup] = incB;
  }

  return newBlocksForLoop_cache[tup] = reverseBlocks[BB].front();
}

std::pair<Value *, Value *> GradientUtils::packedReverseStart(
    IRBuilder<> &BuilderM, Type *T, LimitContext ctx, Value *cache,
    Value *extraSize, Value *key, const SubLimitType &sublimits,
    Type *slotType, const ValueToValueMapTy &available) {
  if (!EnzymePackedReverseEntry || omp || readingPackedReverseStart)
    return {nullptr, nullptr};
  if (mode != DerivativeMode::ReverseModeCombined &&
      mode != DerivativeMode::ReverseModeGradient)
    return {nullptr, nullptr};
  BasicBlock *block = BuilderM.GetInsertBlock();
  if (block == inversionAllocs || isOriginalBlock(*block))
    return {nullptr, nullptr};
  // Only in the reverse of a primal block: a replay of a loop's forward pass
  // (prepRematerializedLoopEntry) maps to the blocks it replays, but replays
  // an outer loop's iteration before the reverse of the loops inside it is
  // entered.
  auto primal = reverseBlockToPrimal.find(block);
  if (primal == reverseBlockToPrimal.end())
    return {nullptr, nullptr};
  auto reverse = reverseBlocks.find(primal->second);
  if (reverse == reverseBlocks.end() ||
      !llvm::is_contained(reverse->second, block))
    return {nullptr, nullptr};

  // The table names the entry of the innermost chunk by the counters of the
  // loops around it, which no iteration of the chunk's outermost loop
  // changes. Every block of that loop's reverse runs after one of the merges
  // that enter it, which set those counters. A cache of a block outside a loop
  // (ForceSingleIteration) instead has a chunk of one stand-in iteration,
  // whose header is that block and which has no counter; the block can be the
  // header of a loop around it.
  const auto &chunk = sublimits[0].second;
  const LoopContext &outermost = chunk.back().first;
  BasicBlock *header = outermost.header;
  Loop *L = LI.getLoopFor(header);
  LoopContext lc;
  if (!outermost.var || !L || L->getHeader() != header ||
      !getContext(header, lc) || lc.var != outermost.var ||
      !L->contains(primal->second))
    return {nullptr, nullptr};
  // A caller may name another iteration only of the chunk's own loops. lookupM
  // names the current one of every loop around the use, by loading its reverse
  // counter in this block.
  for (size_t i = 1; i < sublimits.size(); ++i)
    for (const auto &loop : sublimits[i].second) {
      auto found = available.find(loop.first.var);
      if (found == available.end())
        continue;
      auto counter = dyn_cast<LoadInst>(found->second);
      if (!counter || counter->getParent() != block ||
          counter->getPointerOperand() != loop.first.antivaralloc)
        return {nullptr, nullptr};
    }

  auto &starts = packedReverseStarts[header];
  PackedReverseStart *start = nullptr;
  for (auto &existing : starts)
    if (existing.key == key)
      start = &existing;
  if (!start) {
    IRBuilder<> entry(inversionAllocs);
    starts.push_back(PackedReverseStart{
        key, T, ctx, cache, extraSize,
        entry.CreateAlloca(entry.getInt64Ty(), nullptr,
                           cache->getName() + "_start"),
        entry.CreateAlloca(slotType, nullptr, cache->getName() + "_buffer")});
    start = &starts.back();
    for (auto entered : reverseLoopEntries[header])
      storePackedReverseStart(*start, entered.first, entered.second);
  }
  return {BuilderM.CreateLoad(BuilderM.getInt64Ty(), start->start),
          BuilderM.CreateLoad(slotType, start->buffer)};
}

void GradientUtils::storePackedReverseStart(PackedReverseStart start,
                                            BasicBlock *merge,
                                            BasicBlock *resumed) {
  BasicBlock *&tail = reverseLoopEntryTails[merge];
  if (!tail)
    tail = merge;
  Instruction *br = tail->getTerminator();
  assert(isUnconditionalBranch(br));
  BasicBlock *next = br->getSuccessor(0);
  BasicBlock *block = BasicBlock::Create(
      newFunc->getContext(), merge->getName() + "_packed", newFunc);
  block->moveAfter(tail);
  reverseBlockToPrimal[block] = resumed;

  IRBuilder<> B(block);
  B.setFastMathFlags(getFast());
  bool reading = readingPackedReverseStart;
  readingPackedReverseStart = true;
  auto values = readPackedStart(B, start.T, start.ctx, start.cache,
                                start.extraSize, /*inForwardPass*/ false,
                                ValueToValueMapTy());
  readingPackedReverseStart = reading;
  B.CreateStore(values.first, start.start);
  B.CreateStore(values.second, start.buffer);
  B.CreateBr(next);
  br->setSuccessor(0, block);
  next->replacePhiUsesWith(tail, B.GetInsertBlock());
  tail = B.GetInsertBlock();
}

void GradientUtils::forceContexts() {
  for (auto BB : originalBlocks) {
    LoopContext lc;
    getContext(BB, lc);
  }
}

// Pointer shadows from either kind of load refer to the contents at load
// time. A later store may replace them before a split reverse pass starts.
static const Instruction *asLoadOrMaskedLoad(const Value *V) {
  auto *I = dyn_cast_or_null<Instruction>(V);
  if (!I)
    return nullptr;
  if (isa<LoadInst>(I))
    return I;
  auto *II = dyn_cast<IntrinsicInst>(I);
  return II && II->getIntrinsicID() == Intrinsic::masked_load ? II : nullptr;
}

bool GradientUtils::legalRecompute(const Value *val,
                                   const ValueToValueMapTy &available,
                                   IRBuilder<> *BuilderM, bool reverse,
                                   bool legalRecomputeCache) const {
  {
    auto found = available.find(val);
    if (found != available.end()) {
      if (found->second)
        return true;
      else {
        return false;
      }
    }
  }

  if (isa<AtomicRMWInst>(val))
    return false;

  if (auto phi = dyn_cast<PHINode>(val)) {
    auto uiv = hasUninverted(val);
    if (uiv) {
      if (auto dli = dyn_cast_or_null<LoadInst>(uiv)) {
        return legalRecompute(
            dli, available, BuilderM,
            reverse); // TODO ADD && !TR.intType(getOriginal(dli),
                      // /*mustfind*/false).isPossibleFloat();
      }
      if (auto ci = dyn_cast<CallInst>(uiv)) {
        auto called = ci->getCalledFunction();
        if (ci->hasFnAttr("enzyme_shouldrecompute") ||
            (called && called->hasFnAttribute("enzyme_shouldrecompute")))
          return true;
      }
      if (phi->getNumIncomingValues() == 0) {
        return false;
      }
    }

    auto found = fictiousPHIs.find(const_cast<llvm::PHINode *>(phi));
    if (found != fictiousPHIs.end()) {
      auto orig = found->second;
      if (isa<AtomicRMWInst>(orig))
        return false;
    }

    if (phi->getNumIncomingValues() == 0) {
      std::string str;
      raw_string_ostream ss(str);
      ss << "oldFunc: " << *oldFunc << "\n";
      ss << "newFunc: " << *newFunc << "\n";
      ss << "phi: " << *phi << "\n";
      ss << "Invalid legalRecompute query on ficticious phi\n";
      if (CustomErrorHandler) {
        CustomErrorHandler(str.c_str(), wrap(phi), ErrorType::InternalError,
                           nullptr, nullptr, nullptr);
      } else {
        EmitFailure("InvalidLegalRecompute", phi->getDebugLoc(), phi, ss.str());
      }
    }
    auto parent = phi->getParent();
    struct {
      Function *func;
      const LoopInfo &FLI;
    } options[2] = {{newFunc, LI}, {oldFunc, *OrigLI}};
    for (const auto &tup : options) {
      if (parent->getParent() == tup.func) {
        for (auto &val : phi->incoming_values()) {
          if (isPotentialLastLoopValue(val, parent, tup.FLI)) {
            return false;
          }
        }
        if (tup.FLI.isLoopHeader(parent)) {
          // Currently can only recompute header
          // with two incoming values
          if (phi->getNumIncomingValues() != 2)
            return false;
          auto L = tup.FLI.getLoopFor(parent);

          // Only recomputable if non recursive.
          SmallPtrSet<Instruction *, 2> seen;
          SmallVector<Instruction *, 1> todo;
          for (auto PH : predecessors(parent)) {
            // Prior iterations must be recomputable without
            // this value.
            if (L->contains(PH)) {
              if (auto I =
                      dyn_cast<Instruction>(phi->getIncomingValueForBlock(PH)))
                if (L->contains(I->getParent()))
                  todo.push_back(I);
            }
          }

          while (todo.size()) {
            auto cur = todo.back();
            todo.pop_back();
            if (seen.count(cur))
              continue;
            seen.insert(cur);
            if (cur == phi)
              return false;
            for (auto &op : cur->operands()) {
              if (auto I = dyn_cast<Instruction>(op)) {
                if (L->contains(I->getParent()))
                  todo.push_back(I);
              }
            }
          }

          // Nor may it read memory of which the reverse pass only holds the
          // contents of the current iteration.
          const PHINode *orig = phi;
          if (tup.func == newFunc)
            orig = dyn_cast_or_null<PHINode>(isOriginal(phi));
          bool shadow = !orig;
          if (shadow)
            orig = dyn_cast_or_null<PHINode>(uiv);
          if (orig && previousIterationIsOverwritten(orig, shadow))
            return false;
        }
        return true;
      }
    }
    return false;
  }

  if (isa<Instruction>(val) &&
      cast<Instruction>(val)->getMetadata("enzyme_mustcache")) {
    return false;
  }

  // If this is a load from cache already, dont force a cache of this
  if (legalRecomputeCache && isa<LoadInst>(val) &&
      CacheLookups.count(cast<LoadInst>(val))) {
    return true;
  }

  // TODO consider callinst here

  if (auto li = dyn_cast<Instruction>(val)) {

    if (asLoadOrMaskedLoad(li) || isNVLoad(li)) {
      // If this is an already unwrapped value, legal to recompute again.
      if (unwrappedLoads.find(li) != unwrappedLoads.end())
        return legalRecompute(unwrappedLoads.find(li)->second, available,
                              BuilderM, reverse);

      const Instruction *orig = nullptr;
      if (li->getParent()->getParent() == oldFunc) {
        orig = li;
      } else if (li->getParent()->getParent() == newFunc) {
        orig = isOriginal(li);
        // todo consider when we pass non original queries
        if (orig && !isa<LoadInst>(orig)) {
          return legalRecompute(orig, available, BuilderM, reverse,
                                legalRecomputeCache);
        }
      } else {
        llvm::errs() << " newFunc: " << *newFunc << "\n";
        llvm::errs() << " parent: " << *li->getParent()->getParent() << "\n";
        llvm::errs() << " li: " << *li << "\n";
        assert(0 && "illegal load legalRecopmute query");
      }

      if (orig) {
        assert(can_modref_map);
        auto found = can_modref_map->find(const_cast<Instruction *>(orig));
        if (found == can_modref_map->end()) {
          llvm::errs() << *newFunc << "\n";
          llvm::errs() << *oldFunc << "\n";
          llvm::errs() << "can_modref_map:\n";
          for (auto &pair : *can_modref_map) {
            llvm::errs() << " + " << *pair.first << ": " << pair.second
                         << " of func "
                         << pair.first->getParent()->getParent()->getName()
                         << "\n";
          }
          llvm::errs() << "couldn't find in can_modref_map: " << *li << " - "
                       << *orig << " in fn: "
                       << orig->getParent()->getParent()->getName();
        }
        assert(found != can_modref_map->end());
        if (!found->second)
          return true;
        // if insertion block of this function:
        BasicBlock *fwdBlockIfReverse = nullptr;
        if (BuilderM) {
          fwdBlockIfReverse = BuilderM->GetInsertBlock();
          if (!reverse) {
            auto found = reverseBlockToPrimal.find(BuilderM->GetInsertBlock());
            if (found != reverseBlockToPrimal.end()) {
              fwdBlockIfReverse = found->second;
              reverse = true;
            }
          }
          if (fwdBlockIfReverse->getParent() != oldFunc)
            fwdBlockIfReverse =
                cast_or_null<BasicBlock>(isOriginal(fwdBlockIfReverse));
        }
        if (mode == DerivativeMode::ReverseModeCombined && fwdBlockIfReverse) {
          if (reverse) {
            bool failed = false;
            allFollowersOf(
                const_cast<Instruction *>(orig), [&](Instruction *I) -> bool {
                  if (I->mayWriteToMemory() &&
                      writesToMemoryReadBy(
                          &TR, *OrigAA, TLI,
                          /*maybeReader*/ const_cast<Instruction *>(orig),
                          /*maybeWriter*/ I)) {
                    failed = true;
                    EmitWarning(
                        "UncacheableLoad", *orig, "Load must be recomputed ",
                        *orig, " in reverse_",
                        BuilderM->GetInsertBlock()->getName(), " due to ", *I);
                    return /*earlyBreak*/ true;
                  }
                  return /*earlyBreak*/ false;
                });
            if (!failed)
              return true;
          } else {
            Instruction *origStart = &*BuilderM->GetInsertPoint();
            do {
              if (Instruction *og = isOriginal(origStart)) {
                origStart = og;
                break;
              }
              origStart = origStart->getNextNode();
            } while (true);
            if (OrigDT->dominates(origStart, const_cast<Instruction *>(orig))) {
              bool failed = false;

              allInstructionsBetween(
                  *OrigLI, origStart, const_cast<Instruction *>(orig),
                  [&](Instruction *I) -> bool {
                    if (I->mayWriteToMemory() &&
                        writesToMemoryReadBy(
                            &TR, *OrigAA, TLI,
                            /*maybeReader*/ const_cast<Instruction *>(orig),
                            /*maybeWriter*/ I)) {
                      failed = true;
                      EmitWarning("UncacheableLoad", *orig,
                                  "Load must be recomputed ", *orig, " in ",
                                  BuilderM->GetInsertBlock()->getName(),
                                  " due to ", *I);
                      return /*earlyBreak*/ true;
                    }
                    return /*earlyBreak*/ false;
                  });
              if (!failed)
                return true;
            }
          }
        }
        return false;
      } else {
        if (auto dli = asLoadOrMaskedLoad(hasUninverted(li))) {
          return legalRecompute(dli, available, BuilderM, reverse);
        }

        // TODO mark all the explicitly legal nodes (caches, etc)
        return true;
        llvm::errs() << *li << " orig: " << orig
                     << " parent: " << li->getParent()->getParent()->getName()
                     << "\n";
        llvm_unreachable("unknown load to redo!");
      }
    }
  }

  if (auto ci = dyn_cast<CallInst>(val)) {
    auto n = getFuncNameFromCall(const_cast<CallInst *>(ci));
    auto called = ci->getCalledFunction();
    Intrinsic::ID ID = Intrinsic::not_intrinsic;

    if (ci->hasFnAttr("enzyme_shouldrecompute") ||
        (called && called->hasFnAttribute("enzyme_shouldrecompute")) ||
        isMemFreeLibMFunction(n, &ID) || n == "lgamma_r" || n == "lgammaf_r" ||
        n == "lgammal_r" || n == "__lgamma_r_finite" ||
        n == "__lgammaf_r_finite" || n == "__lgammal_r_finite" || n == "tanh" ||
        n == "tanhf" || n == "__pow_finite" ||
        n == "julia.pointer_from_objref" || startsWith(n, "enzyme_wrapmpi$$") ||
        n == "omp_get_thread_num" || n == "omp_get_max_threads" ||
        n.contains("__enzyme_ignore_derivatives")) {
      return true;
    }
#if LLVM_VERSION_MAJOR >= 14
    if (ci->doesNotAccessMemory())
#else
    if (ci->hasFnAttr(Attribute::ReadNone) ||
        (called && called->hasFnAttribute(Attribute::ReadNone)))
#endif
      return true;
    if (isPointerArithmeticInst(ci))
      return true;
  }

  if (auto inst = dyn_cast<Instruction>(val)) {
    if (inst->mayReadOrWriteMemory()) {
      return false;
    }
  }

  return true;
}

bool GradientUtils::previousIterationIsOverwritten(const PHINode *phi,
                                                   bool phiShadow) const {
  if (rematerializedLoads.empty() && rematerializedShadowLoads.empty())
    return false;
  const Loop *L = OrigLI->getLoopFor(phi->getParent());
  if (!L || L->getHeader() != phi->getParent())
    return false;
  auto known = overwrittenIterations.find({phi, phiShadow});
  if (known != overwrittenIterations.end())
    return known->second;

  // The values of the previous iteration that the phi is computed from, each
  // with whether its shadow is what is needed.
  SetVector<PointerIntPair<const Instruction *, 1, bool>> todo;
  auto need = [&](Value *V, bool shadow) {
    auto I = dyn_cast<Instruction>(V);
    if (I && L->contains(I->getParent()))
      todo.insert({I, shadow && !isConstantValue(I)});
  };
  for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i)
    if (L->contains(phi->getIncomingBlock(i)))
      need(phi->getIncomingValue(i), phiShadow);

  const ValueToValueMapTy noneAvailable;
  bool overwritten = false;
  for (size_t idx = 0; idx < todo.size() && !overwritten; ++idx) {
    const Instruction *cur = todo[idx].getPointer();
    bool shadow = todo[idx].getInt();

    if (auto load = dyn_cast<LoadInst>(cur)) {
      auto &loads = shadow ? rematerializedShadowLoads : rematerializedLoads;
      auto found = loads.find(load);
      overwritten = found != loads.end() && L->contains(found->second);
      need(const_cast<Value *>(load->getPointerOperand()), shadow);
      continue;
    }

    if (auto PN = dyn_cast<PHINode>(cur)) {
      const BasicBlock *merge = PN->getParent();
      // What leaves an inner loop is looked up rather than computed again.
      if (llvm::any_of(PN->incoming_values(), [&](Value *V) {
            return isPotentialLastLoopValue(V, merge, *OrigLI);
          }))
        continue;
      for (Value *V : PN->incoming_values())
        need(V, shadow);
      if (OrigLI->isLoopHeader(merge))
        continue;
      // The branches that lead here choose the value.
      SmallVector<const BasicBlock *, 4> blocks(predecessors(merge));
      SmallPtrSet<const BasicBlock *, 4> seen;
      while (!blocks.empty()) {
        const BasicBlock *B = blocks.pop_back_val();
        if (!L->contains(B) || !seen.insert(B).second)
          continue;
        for (Value *V : B->getTerminator()->operands())
          need(V, /*shadow*/ false);
        if (!OrigDT->dominates(B, merge))
          blocks.append(pred_begin(B), pred_end(B));
      }
      continue;
    }

    // The forward pass keeps the result of a call that cannot run again.
    if (cur->mayReadOrWriteMemory() &&
        !legalRecompute(cur, noneAvailable, nullptr))
      continue;

    for (auto &use : cur->operands()) {
      // The shadow of an address or of a choice uses the numbers of the
      // original, and an address computed from integers may use either.
      bool number = (isa<GetElementPtrInst>(cur) && use.getOperandNo() != 0) ||
                    (isa<SelectInst>(cur) && use.getOperandNo() == 0);
      need(use, shadow && !number);
      if (shadow && isa<BinaryOperator>(cur))
        need(use, /*shadow*/ false);
    }
  }
  overwrittenIterations[{phi, phiShadow}] = overwritten;
  return overwritten;
}

//! Given the option to recompute a value or re-use an old one, return true if
//! it is faster to recompute this value from scratch
bool GradientUtils::shouldRecompute(const Value *val,
                                    const ValueToValueMapTy &available,
                                    IRBuilder<> *BuilderM) {
  if (available.count(val))
    return true;
  // TODO: remake such that this returns whether a load to a cache is more
  // expensive than redoing the computation.

  // If this is a load from cache already, just reload this
  if (isa<LoadInst>(val) &&
      cast<LoadInst>(val)->getMetadata("enzyme_fromcache"))
    return true;

  if (!isa<Instruction>(val))
    return true;

  const Instruction *inst = cast<Instruction>(val);

  if (TapesToPreventRecomputation.count(inst))
    return false;

  if (knownRecomputeHeuristic.find(inst) != knownRecomputeHeuristic.end()) {
    return knownRecomputeHeuristic[inst];
  }
  if (auto OrigInst = isOriginal(inst)) {
    if (knownRecomputeHeuristic.find(OrigInst) !=
        knownRecomputeHeuristic.end()) {
      return knownRecomputeHeuristic[OrigInst];
    }
  }

  if (isa<CastInst>(val) || isa<GetElementPtrInst>(val))
    return true;

  if (EnzymeNewCache && !EnzymeMinCutCache) {
    // if this has operands that need to be loaded and haven't already been
    // loaded
    // TODO, just cache this
    for (auto &op : inst->operands()) {
      if (!legalRecompute(op, available, BuilderM)) {

        // If this is a load from cache already, dont force a cache of this
        if (isa<LoadInst>(op) && CacheLookups.count(cast<LoadInst>(op)))
          continue;

        // If a previously cached this operand, don't let it trigger the
        // heuristic for caching this value instead.
        if (scopeMap.find(op) != scopeMap.end())
          continue;

        // If the actually overwritten operand is in a different loop scope
        // don't cache this value instead as it may require more memory
        LoopContext lc1;
        LoopContext lc2;
        bool inLoop1 =
            getContext(const_cast<Instruction *>(inst)->getParent(), lc1);
        bool inLoop2 = getContext(cast<Instruction>(op)->getParent(), lc2);
        if (inLoop1 != inLoop2 || (inLoop1 && (lc1.header != lc2.header))) {
          continue;
        }

        // If a placeholder phi for inversion (and we know from above not
        // recomputable)
        if (!isa<PHINode>(op) && asLoadOrMaskedLoad(hasUninverted(op))) {
          goto forceCache;
        }

        // Even if cannot recompute (say a phi node), don't force a reload if it
        // is possible to just use this instruction from forward pass without
        // issue
        if (auto i2 = dyn_cast<Instruction>(op)) {
          if (!i2->mayReadOrWriteMemory()) {
            LoopContext lc;
            bool inLoop = const_cast<GradientUtils *>(this)->getContext(
                i2->getParent(), lc);
            if (!inLoop) {
              // TODO upgrade this to be all returns that this could enter from
              BasicBlock *orig = isOriginal(i2->getParent());
              assert(orig);
              bool legal = BlocksDominatingAllReturns.count(orig);
              if (legal) {
                continue;
              }
            }
          }
        }
      forceCache:;
        EmitWarning("ChosenCache", *inst, "Choosing to cache use ", *inst,
                    " due to ", *op);
        return false;
      }
    }
  }

  if (auto op = dyn_cast<IntrinsicInst>(val)) {
    if (!op->mayReadOrWriteMemory() || isReadNone(op) || isNVLoad(op))
      return true;
    switch (op->getIntrinsicID()) {
    case Intrinsic::sin:
    case Intrinsic::cos:
    case Intrinsic::exp:
#if LLVM_VERSION_MAJOR >= 19
    case Intrinsic::tanh:
    case Intrinsic::cosh:
    case Intrinsic::sinh:
#endif
    case Intrinsic::log:
      return true;
    default:
      return false;
    }
  }

  if (auto ci = dyn_cast<CallInst>(val)) {
    auto called = ci->getCalledFunction();
    auto n = getFuncNameFromCall(const_cast<CallInst *>(ci));
    Intrinsic::ID ID = Intrinsic::not_intrinsic;
    if ((called && called->hasFnAttribute("enzyme_shouldrecompute")) ||
        isMemFreeLibMFunction(n, &ID) || n == "lgamma_r" || n == "lgammaf_r" ||
        n == "lgammal_r" || n == "__lgamma_r_finite" ||
        n == "__lgammaf_r_finite" || n == "__lgammal_r_finite" || n == "tanh" ||
        n == "tanhf" || n == "__pow_finite" ||
        n == "julia.pointer_from_objref" || startsWith(n, "enzyme_wrapmpi$$") ||
        n == "omp_get_thread_num" || n == "omp_get_max_threads" ||
        startsWith(n, "_ZN4libm4math3log") ||
        n.contains("__enzyme_ignore_derivatives")) {
      return true;
    }
    if (isPointerArithmeticInst(ci))
      return true;
  }

  // cache a call, assuming its longer to run that
  if (isa<CallInst>(val)) {
    llvm::errs() << " caching call: " << *val << "\n";
    // cast<CallInst>(val)->getCalledFunction()->dump();
    return false;
  }

  return true;
}

MDNode *GradientUtils::getDerivativeAliasScope(const Value *origptr,
                                               ssize_t newptr) {
  origptr = getBaseObject(origptr);

  auto found = differentialAliasScopeDomains.find(origptr);
  if (found == differentialAliasScopeDomains.end()) {
    MDBuilder MDB(oldFunc->getContext());
    MDNode *scope = MDB.createAnonymousAliasScopeDomain(
        (" diff: %" + origptr->getName()).str());
    // vec.first = scope;
    // found = differentialAliasScope.find(origptr);
    found = differentialAliasScopeDomains.insert(std::make_pair(origptr, scope))
                .first;
  }
  auto &mp = differentialAliasScope[origptr];
  auto found2 = mp.find(newptr);
  if (found2 == mp.end()) {
    MDBuilder MDB(oldFunc->getContext());
    std::string name;
    if (newptr == -1)
      name = "primal";
    else
      name = "shadow_" + std::to_string(newptr);
    found2 = mp.insert(std::make_pair(newptr, MDB.createAnonymousAliasScope(
                                                  found->second, name)))
                 .first;
  }
  return found2->second;
}

void GradientUtils::separateProgramFromCaches() {
  if (!cacheAliasScope)
    return;
  SmallPtrSet<const MDNode *, 8> domains;
  for (auto &&pair : differentialAliasScopeDomains)
    domains.insert(pair.second);
  auto &C = newFunc->getContext();
  auto tape = MDNode::get(C, {cacheAliasScope});
  for (auto &BB : *newFunc)
    for (auto &I : BB) {
      if (!isa<LoadInst>(&I) && !isa<StoreInst>(&I))
        continue;
      auto scopes = I.getMetadata(LLVMContext::MD_alias_scope);
      if (!scopes || isCacheAccess(&I))
        continue;
      // A load from the tape in place of a load of the program, which may since
      // have been given the scopes of that load.
      if (auto LI = dyn_cast<LoadInst>(&I))
        if (CacheLookups.count(LI))
          continue;
      // The accesses to primal and shadow memory are those in a scope that
      // getDerivativeAliasScope made.
      if (llvm::any_of(scopes->operands(), [&](const MDOperand &op) {
            auto scope = dyn_cast<MDNode>(op);
            return scope && domains.count(AliasScopeNode(scope).getDomain());
          }))
        I.setMetadata(
            LLVMContext::MD_noalias,
            MDNode::concatenate(I.getMetadata(LLVMContext::MD_noalias), tape));
    }
}

GradientUtils *GradientUtils::CreateFromClone(
    EnzymeLogic &Logic, bool runtimeActivity, bool strongZero, unsigned width,
    Function *todiff, TargetLibraryInfo &TLI, TypeAnalysis &TA,
    FnTypeInfo &oldTypeInfo, DIFFE_TYPE retType,
    ArrayRef<DIFFE_TYPE> constant_args, bool returnUsed, bool shadowReturnUsed,
    std::map<AugmentedStruct, int> &returnMapping, bool omp) {
  Function *oldFunc = todiff;

  // Since this is forward pass this should always return the tape (at index 0)
  returnMapping[AugmentedStruct::Tape] = 0;

  int returnCount = 0;

  if (returnUsed) {
    assert(!todiff->getReturnType()->isEmptyTy());
    assert(!todiff->getReturnType()->isVoidTy());
    returnMapping[AugmentedStruct::Return] = returnCount + 1;
    ++returnCount;
  }

  // We don't need to differentially return something that we know is not a
  // pointer (or somehow needed for shadow analysis)
  if (shadowReturnUsed) {
    assert(!todiff->getReturnType()->isEmptyTy());
    assert(!todiff->getReturnType()->isVoidTy());
    returnMapping[AugmentedStruct::DifferentialReturn] = returnCount + 1;
    ++returnCount;
  }

  ValueToValueMapTy invertedPointers;
  SmallPtrSet<Value *, 2> returnvals;
  llvm::ValueMap<const llvm::Value *, AssertingReplacingVH> originalToNew;

  SmallPtrSet<Value *, 4> constant_values;
  SmallPtrSet<Value *, 4> nonconstant_values;

  std::string prefix = "fakeaugmented";
  if (width > 1)
    prefix += std::to_string(width);
  prefix += "_";
  prefix += todiff->getName().str();

  auto newFunc = Logic.PPC.CloneFunctionWithReturns(
      DerivativeMode::ReverseModePrimal, width, oldFunc, invertedPointers,
      constant_args, constant_values, nonconstant_values, returnvals,
      /*returnTape*/ true, /*returnPrimal*/ returnUsed,
      /*returnShadow*/ shadowReturnUsed, prefix, &originalToNew,
      /*diffeReturnArg*/ false, /*additionalArg*/ nullptr);

  // Convert overwritten args from the input function to the preprocessed
  // function

  FnTypeInfo typeInfo(oldFunc);
  {
    auto toarg = todiff->arg_begin();
    auto olarg = oldFunc->arg_begin();
    for (; toarg != todiff->arg_end(); ++toarg, ++olarg) {

      {
        auto fd = oldTypeInfo.Arguments.find(toarg);
        assert(fd != oldTypeInfo.Arguments.end());
        typeInfo.Arguments.insert(
            std::pair<Argument *, TypeTree>(olarg, fd->second));
      }

      {
        auto cfd = oldTypeInfo.KnownValues.find(toarg);
        assert(cfd != oldTypeInfo.KnownValues.end());
        typeInfo.KnownValues.insert(
            std::pair<Argument *, std::set<int64_t>>(olarg, cfd->second));
      }
    }
    typeInfo.Return = oldTypeInfo.Return;
  }

  TypeResults TR = TA.analyzeFunction(typeInfo);
  if (!oldFunc->empty())
    assert(TR.getFunction() == oldFunc);

  auto res = new GradientUtils(
      Logic, newFunc, oldFunc, TLI, TA, TR, invertedPointers, constant_values,
      nonconstant_values, retType, shadowReturnUsed, constant_args,
      originalToNew, DerivativeMode::ReverseModePrimal, runtimeActivity,
      strongZero, width, omp);
  return res;
}

DIFFE_TYPE GradientUtils::getReturnDiffeType(llvm::Value *orig,
                                             bool *primalReturnUsedP,
                                             bool *shadowReturnUsedP) const {
  return getReturnDiffeType(orig, primalReturnUsedP, shadowReturnUsedP, mode);
}

DIFFE_TYPE GradientUtils::getReturnDiffeType(llvm::Value *orig,
                                             bool *primalReturnUsedP,
                                             bool *shadowReturnUsedP,
                                             DerivativeMode cmode) const {
  bool shadowReturnUsed = false;

  DIFFE_TYPE subretType;
  if (isConstantValue(orig)) {
    subretType = DIFFE_TYPE::CONSTANT;
  } else {
    if (cmode == DerivativeMode::ForwardMode ||
        cmode == DerivativeMode::ForwardModeError ||
        cmode == DerivativeMode::ForwardModeSplit) {
      if (DifferentialUseAnalysis::is_value_needed_in_reverse<
              QueryType::Shadow>(this, orig, cmode, notForAnalysis)) {
        subretType = DIFFE_TYPE::DUP_ARG;
        shadowReturnUsed = true;
      } else {
        subretType = DIFFE_TYPE::CONSTANT;
      }
    } else {
      if (!orig->getType()->isFPOrFPVectorTy() && TR.anyPointer(orig)) {
        if (DifferentialUseAnalysis::is_value_needed_in_reverse<
                QueryType::Shadow>(this, orig, cmode, notForAnalysis)) {
          subretType = DIFFE_TYPE::DUP_ARG;
          shadowReturnUsed = true;
        } else
          subretType = DIFFE_TYPE::CONSTANT;
      } else {
        subretType = DIFFE_TYPE::OUT_DIFF;
      }
    }
  }

  if (primalReturnUsedP) {
    bool subretused = !unnecessaryValuesP || unnecessaryValuesP->find(orig) ==
                                                 unnecessaryValuesP->end();
    auto found = knownRecomputeHeuristic.find(orig);
    if (found != knownRecomputeHeuristic.end()) {
      if (!found->second) {
        subretused = true;
      }
    }
    *primalReturnUsedP = subretused;
  }

  if (shadowReturnUsedP)
    *shadowReturnUsedP = shadowReturnUsed;
  return subretType;
}

bool GradientUtils::augmentedPrimalReturnUsed(llvm::Value *orig) const {
  // In the reverse pass of split mode, answer as the augmented pass did. Its
  // own analysis can differ, e.g. when only the augmented function returns the
  // primal, and callers use this to rebuild how a call was augmented.
  if (mode == DerivativeMode::ReverseModeGradient && primalUnnecessaryValuesP) {
    bool used = !primalUnnecessaryValuesP->count(orig);
    auto found = primalKnownRecomputeHeuristicP->find(orig);
    if (found != primalKnownRecomputeHeuristicP->end() && !found->second)
      used = true;
    return used;
  }
  bool used = false;
  getReturnDiffeType(orig, &used, nullptr,
                     mode == DerivativeMode::ReverseModeGradient
                         ? DerivativeMode::ReverseModePrimal
                         : mode);
  return used;
}

/// Whether a function that is called through a pointer passes a derivative with
/// an argument or a result of type \p T. The code that calls the pointer does
/// not know which function it holds, and that function does not know who calls
/// it, so both go by the type alone.
static bool holdsDerivative(const Type *T) {
  if (T->isVoidTy() || T->isEmptyTy())
    return false;
  // Type analysis takes every integer this small for plain data.
  return !T->isIntegerTy() || cast<IntegerType>(T)->getBitWidth() >= 16;
}

DIFFE_TYPE GradientUtils::getDiffeType(Value *v, bool foreignFunction) const {
  if (foreignFunction ? !holdsDerivative(v->getType()) : isConstantValue(v)) {
    return DIFFE_TYPE::CONSTANT;
  }

  auto argType = v->getType();

  if (!argType->isFPOrFPVectorTy() && (TR.anyPointer(v) || foreignFunction)) {
    if (argType->isPointerTy()) {
      auto at = getBaseObject(v);
      if (auto arg = dyn_cast<Argument>(at)) {
        if (ArgDiffeTypes[arg->getArgNo()] == DIFFE_TYPE::DUP_NONEED) {
          return DIFFE_TYPE::DUP_NONEED;
        }
      } else if ((isa<AllocaInst>(at) || isAllocationCall(at, TLI)) &&
                 unnecessaryValuesP) {
        if (unnecessaryValuesP->count(at)) {
          // Just because we chose to cahce the variable (and thus the value is
          // unnecessary) for saving, does not mean we are no need.
          auto found = knownRecomputeHeuristic.find(at);
          if (found == knownRecomputeHeuristic.end() || found->second)
            return DIFFE_TYPE::DUP_NONEED;
        }
      }
    }
    return DIFFE_TYPE::DUP_ARG;
  } else {
    if (foreignFunction)
      assert(!argType->isIntOrIntVectorTy());
    if (mode == DerivativeMode::ForwardMode ||
        mode == DerivativeMode::ForwardModeError ||
        mode == DerivativeMode::ForwardModeSplit)
      return DIFFE_TYPE::DUP_ARG;
    else
      return DIFFE_TYPE::OUT_DIFF;
  }
}

/// True if \p TT gives a type to every byte of an object of \p Size bytes.
static bool allBytesKnown(const TypeTree &TT, size_t Size,
                          const DataLayout &DL) {
  if (TT[{-1}].isKnown())
    return true;
  for (size_t I = 0; I < Size;) {
    ConcreteType CT = TT[{(int)I}];
    if (!CT.isKnown())
      return false;
    if (CT == BaseType::Pointer)
      I += DL.getPointerSize(0);
    else if (Type *FT = CT.isFloat())
      I += (DL.getTypeSizeInBits(FT) + 7) / 8;
    else
      ++I;
  }
  return true;
}

/// The derivative of an array of floating-point numbers is zero initially,
/// even if type analysis only visited part of the array.
static bool isFloatingGlobal(const GlobalVariable &GV) {
  Type *T = GV.getValueType();
  while (auto AT = dyn_cast<ArrayType>(T))
    T = AT->getElementType();
  return T->isFPOrFPVectorTy();
}

/// A declaration can lose its metadata when the linker replaces it with a
/// definition. Mark the common shadow itself too, so another run of Enzyme
/// can distinguish it from a strong definition provided by the program.
static constexpr const char *GeneratedShadow = "enzyme_generated_shadow";

static GlobalVariable *namedScalarShadow(GlobalVariable &GV) {
  if (GV.hasLocalLinkage() || GV.isConstant())
    return nullptr;
  auto S = GV.getParent()->getNamedGlobal((GV.getName() + "_shadow").str());
  if (!S || S->hasLocalLinkage() || S->isConstant() ||
      S->getValueType() != GV.getValueType() ||
      S->getAddressSpace() != GV.getAddressSpace() ||
      S->isThreadLocal() != GV.isThreadLocal())
    return nullptr;
  return S;
}

/// Create the shadow of a global \p GV visible to other object files as a
/// zero-initialized common symbol named `<name>_shadow`. Every object file that
/// differentiates through \p GV (or declares it) emits the same symbol and the
/// linker merges them, taking the largest size and alignment, so a separately
/// compiled (ThinLTO) program shares a single shadow without any registration.
/// A program may also define `<name>_shadow` itself, e.g. to read or seed the
/// derivative, and that strong definition wins over the common ones.
///
/// The shadow of a nonzero initializer, as computed by \p InvertInitializer,
/// need not be zero (integers keep their value). The object file that defines
/// \p GV then defines `<name>_shadow` with that initializer, which prevails
/// over the common copies of the other object files. A module that defines
/// \p GV but does not differentiate through it emits that definition at
/// ThinLTO pre-link (see getInitializedGlobalShadowInit).
///
/// Returns nullptr when such a shadow is not valid, and the caller then keeps
/// the per-module shadow: local globals, constant globals, thread-local or
/// non-default address spaces, a nonzero initializer that is not fully typed by
/// \p TT, and a nonzero shadow initializer of a global this module does not
/// define with external linkage.
static GlobalVariable *getOrCreateCommonGlobalShadow(
    GlobalVariable *GV, const TypeTree &TT,
    function_ref<Value *(Constant *)> InvertInitializer) {
  if (GV->isConstant() || GV->isThreadLocal() || GV->getAddressSpace() != 0 ||
      GV->hasSection())
    return nullptr;
  if (GV->hasLocalLinkage())
    return nullptr;
  Type *T = GV->getValueType();
  if (!T->isSized())
    return nullptr;
  Module &M = *GV->getParent();
  const DataLayout &DL = M.getDataLayout();
  Constant *ShadowInit = nullptr;
  if (GV->hasInitializer() && !GV->getInitializer()->isNullValue() &&
      !isFloatingGlobal(*GV)) {
    if (!allBytesKnown(TT, DL.getTypeAllocSize(T).getFixedValue(), DL))
      return nullptr;
    ShadowInit = dyn_cast<Constant>(InvertInitializer(GV->getInitializer()));
    if (!ShadowInit)
      return nullptr;
    if (ShadowInit->isNullValue())
      ShadowInit = nullptr;
    else if (!GV->hasExternalLinkage() ||
             ShadowInit->getType() != GV->getValueType())
      return nullptr;
  }
  if (DL.getTypeAllocSize(T).isZero())
    return nullptr;

  std::string name = (GV->getName() + "_shadow").str();
  Align align = std::max(GV->getAlign().valueOrOne(), DL.getPreferredAlign(GV));
  GlobalVariable *shadow = M.getNamedGlobal(name);
  if (shadow) {
    // A shadow the program declares or defines, or one created earlier for
    // another function. Reuse it if it is external and covers all of GV.
    if (shadow->hasLocalLinkage() || shadow->isConstant() ||
        shadow->isThreadLocal() ||
        shadow->getAddressSpace() != GV->getAddressSpace())
      return nullptr;
    if (!shadow->isDeclaration()) {
      Type *ST = shadow->getValueType();
      if (!ST->isSized() || DL.getTypeAllocSize(ST).getFixedValue() <
                                DL.getTypeAllocSize(T).getFixedValue())
        return nullptr;
      return shadow;
    }
    // Defining a declaration of the same type as common keeps a definition
    // elsewhere in the program prevailing.
    if (shadow->getValueType() != T)
      return nullptr;
  } else {
    shadow = new GlobalVariable(
        M, T, /*isConstant*/ false, GlobalValue::ExternalLinkage, nullptr, name,
        GV, GlobalValue::NotThreadLocal, GV->getAddressSpace());
    shadow->setMetadata(GeneratedShadow, MDTuple::get(GV->getContext(), {}));
  }
  shadow->setLinkage(ShadowInit ? GlobalValue::ExternalLinkage
                                : GlobalValue::CommonLinkage);
  shadow->setInitializer(ShadowInit ? ShadowInit : Constant::getNullValue(T));
  shadow->setAlignment(std::max(shadow->getAlign().valueOrOne(), align));
  shadow->setVisibility(GV->getVisibility());
  shadow->setDSOLocal(!GV->hasLocalLinkage() && GV->isDSOLocal());
  shadow->setUnnamedAddr(GlobalValue::UnnamedAddr::None);
  return shadow;
}

/// Whether the initializer of GV holds the address of a function, itself or in
/// another global whose address it holds.
static bool holdsFunctions(const GlobalVariable &GV) {
  SmallPtrSet<const Constant *, 8> seen;
  SmallVector<const Constant *, 8> todo = {&GV};
  while (!todo.empty()) {
    auto C = todo.pop_back_val();
    if (!seen.insert(C).second)
      continue;
    if (isa<Function>(C))
      return true;
    // The operand of a global variable is its initializer.
    for (auto &op : C->operands())
      if (auto CO = dyn_cast<Constant>(op.get()))
        todo.push_back(CO);
  }
  return false;
}

/// Whether another global holds the address of \p GV in its initializer. The
/// shadow of that global holds the address of the shadow of \p GV then, so the
/// latter has to be a global as well.
static bool isAddressInInitializer(const GlobalVariable *GV) {
  SmallVector<const Value *, 4> todo = {GV};
  SmallPtrSet<const Value *, 4> seen;
  while (!todo.empty()) {
    for (const User *U : todo.pop_back_val()->users()) {
      if (auto *Holder = dyn_cast<GlobalVariable>(U)) {
        if (Holder->getName() != "llvm.used" &&
            Holder->getName() != "llvm.compiler.used")
          return true;
      } else if (isa<Constant>(U) && !isa<GlobalValue>(U)) {
        if (seen.insert(U).second)
          todo.push_back(U);
      }
    }
  }
  return false;
}

/// Whether a derivative of the given mode takes shadows for directions. Split
/// forward mode shares them with its augmented pass, as reverse mode does.
static bool isForwardMode(DerivativeMode mode) {
  return mode == DerivativeMode::ForwardMode ||
         mode == DerivativeMode::ForwardModeError;
}

/// Whether a value of type T has room for a pointer, or if Numbers is set, for
/// a floating-point number. An array of bytes may hold a number.
static bool hasRoomFor(Type *T, bool Numbers) {
  if (auto AT = dyn_cast<ArrayType>(T))
    return (Numbers && AT->getElementType()->isIntegerTy(8)) ||
           hasRoomFor(AT->getElementType(), Numbers);
  if (auto ST = dyn_cast<StructType>(T))
    return any_of(ST->elements(),
                  [&](Type *E) { return hasRoomFor(E, Numbers); });
  return Numbers ? T->isFPOrFPVectorTy() : T->isPtrOrPtrVectorTy();
}

/// Whether GV has a shadow of its own for each mode and width. Reverse adds to
/// a shadow what Forward would read as the direction in which GV changes, so
/// they share one only if the program can tell: it can name the shadow of a
/// global that other files see, and it can reach the shadow of a global through
/// that of a pointer to it. Only width one has that public name. Give
/// wider derivatives separate lanes throughout the initializer graph so
/// that a pointer to a global still reaches the lane for the right mode.
static bool hasShadowPerMode(const GlobalVariable &GV, unsigned width) {
  if (width > 1 || holdsFunctions(GV))
    return true;
  if (isAddressInInitializer(&GV))
    return false;
  return GV.isConstant() || (GV.hasLocalLinkage() &&
                             !hasRoomFor(GV.getValueType(), /*Numbers*/ false));
}

/// Whether the shadow of GV for the given mode and width is a constant.
/// Reverse adds to the shadow of a number, also where nobody reads the sum.
static bool hasConstantShadow(const GlobalVariable &GV, DerivativeMode mode,
                              unsigned width) {
  return GV.isConstant() &&
         (!hasRoomFor(GV.getValueType(), /*Numbers*/ true) ||
          (isForwardMode(mode) && hasShadowPerMode(GV, width)));
}

/// Whether the derivatives in a shadow of GV compare addresses when they run. A
/// global variable that can change has one shadow for all derivatives of a
/// mode, because one can read what another wrote. Its functions have to be
/// right for each of them.
static bool comparesAddresses(const GlobalVariable &GV, bool runtimeActivity) {
  return holdsFunctions(GV) && (runtimeActivity || !GV.isConstant());
}

/// The metadata of GV that names its shadow for derivatives of the given mode
/// and width. The first shadow that is needed is "enzyme_shadow", which a
/// program can also give itself. That one serves every mode with the
/// supplied layout. A shadow made here has one lane for each derivative, and it
/// may serve one mode only. A constant table holds either the derivatives
/// that compare addresses when they run or those that do not.
static std::string getShadowKind(const GlobalVariable &GV, DerivativeMode mode,
                                 unsigned width, bool runtimeActivity) {
  auto md = GV.getMetadata("enzyme_shadow_purpose");
  if (!md)
    return "enzyme_shadow";
  auto lanes = std::to_string(width);
  auto purpose =
      getShadowPurpose(mode, width, comparesAddresses(GV, runtimeActivity));
  if (cast<MDString>(md->getOperand(0))->getString() == purpose)
    return "enzyme_shadow";
  if (hasShadowPerMode(GV, width))
    return "enzyme_shadow_" + purpose;
  return cast<MDString>(md->getOperand(1))->getString() == lanes
             ? "enzyme_shadow"
             : "enzyme_shadow_width" + lanes;
}

/// Record a shadow of GV that was made for derivatives of the given mode and
/// width as what getShadowKind returned.
static void setShadow(GlobalVariable &GV, StringRef kind, Constant *shadow,
                      DerivativeMode mode, unsigned width,
                      bool runtimeActivity) {
  auto &C = GV.getContext();
  GV.setMetadata(kind, MDTuple::get(C, {ConstantAsMetadata::get(shadow)}));
  if (kind == "enzyme_shadow")
    GV.setMetadata(
        "enzyme_shadow_purpose",
        MDTuple::get(
            C, {MDString::get(C, getShadowPurpose(
                                     mode, width,
                                     comparesAddresses(GV, runtimeActivity))),
                MDString::get(C, std::to_string(width))}));
}

/// A user-supplied !enzyme_shadow describes one layout. Never index a
/// scalar shadow as an array of lanes, or use one of those lanes as the
/// scalar shadow. A declaration gives the layout even in another module.
static bool checkShadowLayout(GlobalVariable &GV, unsigned width, Function &F) {
  if (!hasShadowFromProgram(GV))
    return true;
  auto md = GV.getMetadata("enzyme_shadow");
  if (md->getNumOperands() != 1)
    return true;
  auto val = dyn_cast<ConstantAsMetadata>(md->getOperand(0));
  if (!val)
    return true;
  auto shadow = dyn_cast<GlobalVariable>(val->getValue()->stripPointerCasts());
  if (!shadow)
    return true;
  Type *type = shadow->getValueType();
  uint64_t lanes = 1;
  if (type != GV.getValueType()) {
    auto AT = dyn_cast<ArrayType>(type);
    if (!AT || AT->getElementType() != GV.getValueType())
      return true;
    lanes = AT->getNumElements();
  }
  if (lanes == width)
    return true;
  std::string message =
      "The shadow of global variable \"" + GV.getName().str() +
      "\" has width " + std::to_string(lanes) +
      ", but this derivative needs width " + std::to_string(width);
  EmitFailure("GlobalShadowWidth", F.getSubprogram(), &F, message);
  return false;
}

/// Remember a batched use even when the linker replaces a declaration of
/// GV with a definition. LLVM remaps the reference in named metadata but
/// drops metadata attached to the declaration itself.
static StringRef batchWidth(GlobalVariable &GV, unsigned width) {
  auto &M = *GV.getParent();
  auto &C = GV.getContext();
  const char *key = "enzyme.shadow.widths";
  auto uses =
      width > 1 ? M.getOrInsertNamedMetadata(key) : M.getNamedMetadata(key);
  if (!uses)
    return {};
  auto ref = ConstantAsMetadata::get(&GV);
  for (auto entry : uses->operands())
    if (entry->getNumOperands() == 2 && entry->getOperand(0) == ref)
      return cast<MDString>(entry->getOperand(1))->getString();
  if (width == 1)
    return {};
  auto lanes = MDString::get(C, std::to_string(width));
  uses->addOperand(MDTuple::get(C, {ref, lanes}));
  return lanes->getString();
}

/// Record a derivative's use of the public scalar buffer. Warn when Forward
/// and Reverse share it without a program-supplied seed. In a program using
/// multiple widths, reject this ambiguity regardless of the order of calls.
static void noteShadowUse(GlobalVariable &GV, DerivativeMode mode,
                          unsigned width, Function &F) {
  if (hasShadowFromProgram(GV) ||
      !hasRoomFor(GV.getValueType(), /*Numbers*/ true))
    return;
  bool visible = !GV.hasLocalLinkage() && !GV.isConstant();
  if (width > 1 ? !visible : hasShadowPerMode(GV, width))
    return;
  auto &C = GV.getContext();
  const char *kind = "enzyme_shadow_users";
  auto md = GV.getMetadata(kind);
  auto scalar = namedScalarShadow(GV);
  if (!md && scalar)
    md = scalar->getMetadata(GeneratedShadow);
  StringRef before = md && md->getNumOperands()
                         ? cast<MDString>(md->getOperand(0))->getString()
                         : "";
  StringRef lanes;
  if (width > 1) {
    lanes = batchWidth(GV, width);
    if (before != "both")
      return;
  }
  StringRef user = isForwardMode(mode) ? "forward" : "reverse";
  if (before.empty()) {
    // A shadow made earlier for an initializer is not a user seed.
    if (scalar && !scalar->getMetadata(GeneratedShadow)) {
      auto generated = GV.getMetadata("enzyme_shadow");
      if (!generated ||
          generated->getOperand(0) != ConstantAsMetadata::get(scalar))
        user = "program";
    }
    GV.setMetadata(kind, MDTuple::get(C, {MDString::get(C, user)}));
    return;
  }
  if (before == "program" || before == user)
    return;
  if (visible && width == 1)
    lanes = batchWidth(GV, width);
  if (!lanes.empty()) {
    std::string message =
        "Forward and Reverse share the shadow of global variable \"" +
        GV.getName().str() + "\" at width 1 in a program also using width " +
        lanes.str() + ". Declare the variable const or static if possible.";
    EmitFailure("SharedGlobalShadowWidth", F.getSubprogram(), &F, message);
    return;
  }
  if (before == "both")
    return;
  auto both = MDTuple::get(C, {MDString::get(C, "both")});
  GV.setMetadata(kind, both);
  if (scalar && scalar->getMetadata(GeneratedShadow))
    scalar->setMetadata(GeneratedShadow, both);
  std::string name = (GV.getName() + "_shadow").str();
  std::string advice;
  if (!GV.hasLocalLinkage() && !GV.isConstant())
    advice = ", or declare \"" + name + "\" and set it to zero before Forward";
  EmitWarningAlways(
      "SharedGlobalShadow", F,
      "Forward and Reverse use one buffer for the derivative of the global "
      "variable \"",
      GV.getName(),
      "\". What Reverse adds there, Forward takes for the direction in which "
      "the variable changes, and its result is wrong. If the variable does not "
      "change, declare it const",
      GV.hasLocalLinkage() ? "" : " or static", advice);
}

/// The linkage of a shadow of GV. The linker keeps one copy of a constant that
/// several files define, such as a vtable, and wants one definition of any
/// other. Their shadows can serve different modes, so each file keeps its own.
static GlobalValue::LinkageTypes getShadowLinkage(const GlobalVariable &GV) {
  if (GV.isConstant() && (GV.isWeakForLinker() || GV.isDeclarationForLinker()))
    return GlobalValue::InternalLinkage;
  return GV.getLinkage();
}

Constant *GradientUtils::GetOrCreateShadowConstant(
    RequestContext context, EnzymeLogic &Logic, TargetLibraryInfo &TLI,
    TypeAnalysis &TA, Constant *oval, DerivativeMode mode, bool runtimeActivity,
    bool strongZero, unsigned width, bool AtomicAdd) {
  if (isa<ConstantPointerNull>(oval)) {
    return oval;
  } else if (isa<UndefValue>(oval)) {
    return oval;
  } else if (isa<ConstantInt>(oval)) {
    return oval;
  } else if (auto CD = dyn_cast<ConstantDataArray>(oval)) {
    SmallVector<Constant *, 1> Vals;
    for (size_t i = 0, len = CD->getNumElements(); i < len; i++) {
      Vals.push_back(GetOrCreateShadowConstant(
          context, Logic, TLI, TA, CD->getElementAsConstant(i), mode,
          runtimeActivity, strongZero, width, AtomicAdd));
    }
    return ConstantArray::get(CD->getType(), Vals);
  } else if (auto CD = dyn_cast<ConstantArray>(oval)) {
    SmallVector<Constant *, 1> Vals;
    for (size_t i = 0, len = CD->getNumOperands(); i < len; i++) {
      Vals.push_back(GetOrCreateShadowConstant(
          context, Logic, TLI, TA, CD->getOperand(i), mode, runtimeActivity,
          strongZero, width, AtomicAdd));
    }
    return ConstantArray::get(CD->getType(), Vals);
  } else if (auto CD = dyn_cast<ConstantStruct>(oval)) {
    SmallVector<Constant *, 1> Vals;
    for (size_t i = 0, len = CD->getNumOperands(); i < len; i++) {
      Vals.push_back(GetOrCreateShadowConstant(
          context, Logic, TLI, TA, CD->getOperand(i), mode, runtimeActivity,
          strongZero, width, AtomicAdd));
    }
    return ConstantStruct::get(CD->getType(), Vals);
  } else if (auto CD = dyn_cast<ConstantVector>(oval)) {
    SmallVector<Constant *, 1> Vals;
    for (size_t i = 0, len = CD->getNumOperands(); i < len; i++) {
      Vals.push_back(GetOrCreateShadowConstant(
          context, Logic, TLI, TA, CD->getOperand(i), mode, runtimeActivity,
          strongZero, width, AtomicAdd));
    }
    return ConstantVector::get(Vals);
  } else if (auto F = dyn_cast<Function>(oval)) {
    return GetOrCreateShadowFunction(context, Logic, TLI, TA, F, mode,
                                     runtimeActivity, strongZero, width,
                                     AtomicAdd);
  } else if (auto arg = dyn_cast<ConstantExpr>(oval)) {
    auto C = GetOrCreateShadowConstant(
        context, Logic, TLI, TA, arg->getOperand(0), mode, runtimeActivity,
        strongZero, width, AtomicAdd);
    if (arg->isCast() || arg->getOpcode() == Instruction::GetElementPtr ||
        arg->getOpcode() == Instruction::Add) {
      SmallVector<Constant *, 8> NewOps;
      for (unsigned i = 0, e = arg->getNumOperands(); i != e; ++i)
        NewOps.push_back(i == 0 ? C : arg->getOperand(i));
      return arg->getWithOperands(NewOps);
    }
  } else if (auto arg = dyn_cast<GlobalAlias>(oval)) {
    return GetOrCreateShadowConstant(context, Logic, TLI, TA, arg->getAliasee(),
                                     mode, runtimeActivity, strongZero, width,
                                     AtomicAdd);
  } else if (auto arg = dyn_cast<GlobalVariable>(oval)) {
    if (arg->getName() == "_ZTVN10__cxxabiv120__si_class_type_infoE" ||
        arg->getName() == "_ZTVN10__cxxabiv117__class_type_infoE" ||
        arg->getName() == "_ZTVN10__cxxabiv121__vmi_class_type_infoE" ||
        startsWith(arg->getName(), "??_R")) // any of the MS RTTI manglings
      return arg;

    const std::string kind = getShadowKind(*arg, mode, width, runtimeActivity);
    if (hasMetadata(arg, kind)) {
      auto md = arg->getMetadata(kind);
      if (!isa<MDTuple>(md)) {
        llvm::errs() << *arg << "\n";
        llvm::errs() << *md << "\n";
        assert(0 && "cannot compute with global variable that doesn't have "
                    "marked shadow global");
        report_fatal_error(
            "cannot compute with global variable that doesn't "
            "have marked shadow global (metadata incorrect type)");
      }
      auto md2 = cast<MDTuple>(md);
      assert(md2->getNumOperands() == 1);
      auto gvemd = cast<ConstantAsMetadata>(md2->getOperand(0));
      return gvemd->getValue();
    }

    auto TT = llvm::Triple(arg->getParent()->getTargetTriple());
    int SharedAddrSpace = getGPUSharedAddrSpace(TT);
    int AddrSpace = cast<PointerType>(arg->getType())->getAddressSpace();
    if (isGPUArch(TT) && AddrSpace == SharedAddrSpace) {
      assert(0 && "shared memory not handled in meta global");
    }

    if (auto shadow = getStdExceptionShadowVTable(
            *arg, {context, Logic, TLI, TA, mode, runtimeActivity, strongZero,
                   width, AtomicAdd}))
      return shadow;

    // Create global variable locally if not externally visible
    if (arg->isConstant() || arg->hasInternalLinkage() ||
        arg->hasPrivateLinkage() ||
        (arg->hasExternalLinkage() && arg->hasInitializer())) {
      if (width != 1)
        report_fatal_error("cannot create the shadow global of a constant "
                           "at vector width greater than 1");
      Type *type = arg->getValueType();
      auto shadow = new GlobalVariable(
          *arg->getParent(), type, hasConstantShadow(*arg, mode, width),
          getShadowLinkage(*arg), Constant::getNullValue(type),
          arg->getName() + "_shadow", arg, arg->getThreadLocalMode(),
          arg->getType()->getAddressSpace(), arg->isExternallyInitialized());
      setShadow(*arg, kind, shadow, mode, width, runtimeActivity);
      shadow->setAlignment(arg->getAlign());
      shadow->setUnnamedAddr(arg->getUnnamedAddr());
      if (arg->hasInitializer())
        shadow->setInitializer(GetOrCreateShadowConstant(
            context, Logic, TLI, TA, cast<Constant>(arg->getOperand(0)), mode,
            runtimeActivity || comparesAddresses(*arg, runtimeActivity),
            strongZero, width, AtomicAdd));
      Logic.replaceLocalGlobalShadows(arg, {shadow}, mode,
                                      hasShadowPerMode(*arg, width));
      return shadow;
    }
  }
  llvm::errs() << " unknown constant to create shadow of: " << *oval << "\n";
  llvm_unreachable("unknown constant to create shadow of");
}

DIFFE_TYPE GradientUtils::getForwardPointerReturnType(const Type *RT) {
  return holdsDerivative(RT) ? DIFFE_TYPE::DUP_ARG : DIFFE_TYPE::CONSTANT;
}

DIFFE_TYPE GradientUtils::getReversePointerReturnType(Type *RT) {
  if (!holdsDerivative(RT))
    return DIFFE_TYPE::CONSTANT;
  return isOnlyFloatingPoint(RT) ? DIFFE_TYPE::OUT_DIFF : DIFFE_TYPE::DUP_ARG;
}

std::string GradientUtils::getShadowFunctionName(const Function &fn,
                                                 DerivativeMode mode,
                                                 unsigned width,
                                                 bool runtimeActivity) {
  std::string name = "_enzyme_";
  switch (mode) {
  case DerivativeMode::ForwardMode:
    name += "forward";
    break;
  case DerivativeMode::ForwardModeError:
    name += "forwarderror";
    break;
  case DerivativeMode::ForwardModeSplit:
    name += "forwardsplit";
    break;
  default:
    name += "reverse";
  }
  // The derivatives for several shadows differ from those for one, and so do
  // those that expect constant memory behind a pointer.
  if (width > 1)
    name += std::to_string(width);
  if (runtimeActivity)
    name += "_checked";
  return (name + "_" + fn.getName() + "'").str();
}

/// Whether a value of type T can hold a pointer, which may have another type in
/// a union.
static bool canHoldPointer(Type *T, const DataLayout &DL) {
  if (auto ST = dyn_cast<StructType>(T))
    return any_of(ST->elements(),
                  [&](Type *E) { return canHoldPointer(E, DL); });
  if (auto AT = dyn_cast<ArrayType>(T))
    return canHoldPointer(AT->getElementType(), DL) ||
           (AT->getElementType()->isIntegerTy() &&
            DL.getTypeStoreSize(AT) >= DL.getPointerSize());
  return T->isPtrOrPtrVectorTy() ||
         (T->isIntOrIntVectorTy() &&
          DL.getTypeStoreSize(T) >= DL.getPointerSize());
}

Constant *GradientUtils::GetOrCreateShadowFunction(
    RequestContext context, EnzymeLogic &Logic, TargetLibraryInfo &TLI,
    TypeAnalysis &TA, Function *fn, DerivativeMode mode, bool runtimeActivity,
    bool strongZero, unsigned width, bool AtomicAdd) {
  //! Todo allow tape propagation
  //  Note that specifically this should _not_ be called with topLevel=true
  //  (since it may not be valid to always assume we can recompute the
  //  augmented primal) However, in the absence of a way to pass tape data
  //  from an indirect augmented (and also since we dont presently allow
  //  indirect augmented calls), topLevel MUST be true otherwise subcalls will
  //  not be able to lookup the augmenteddata/subdata (triggering an assertion
  //  failure, among much worse)
  bool isRealloc = false;
  if (fn->empty()) {
    if (hasMetadata(fn, "enzyme_callwrapper")) {
      auto md = fn->getMetadata("enzyme_callwrapper");
      if (!isa<MDTuple>(md)) {
        llvm::errs() << *fn << "\n";
        llvm::errs() << *md << "\n";
        assert(0 && "callwrapper of incorrect type");
        report_fatal_error("callwrapper of incorrect type");
      }
      auto md2 = cast<MDTuple>(md);
      assert(md2->getNumOperands() == 1);
      auto gvemd = cast<ConstantAsMetadata>(md2->getOperand(0));
      fn = cast<Function>(gvemd->getValue());
    } else {
      auto oldfn = fn;
      fn = Function::Create(oldfn->getFunctionType(), Function::InternalLinkage,
                            "callwrap_" + oldfn->getName(), oldfn->getParent());
      BasicBlock *entry = BasicBlock::Create(fn->getContext(), "entry", fn);
      IRBuilder<> B(entry);
      SmallVector<Value *, 4> args;
      for (auto &a : fn->args())
        args.push_back(&a);
      auto res = B.CreateCall(oldfn, args);
      if (fn->getReturnType()->isVoidTy())
        B.CreateRetVoid();
      else
        B.CreateRet(res);
      oldfn->setMetadata(
          "enzyme_callwrapper",
          MDTuple::get(oldfn->getContext(), {ConstantAsMetadata::get(fn)}));
      if (oldfn->getName() == "realloc")
        isRealloc = true;
    }
  }

  bool subsequent_calls_may_write = mode != DerivativeMode::ForwardMode &&
                                    mode != DerivativeMode::ForwardModeError;
  std::vector<bool> overwritten_args;
  FnTypeInfo type_args(fn);
  if (isRealloc) {
    llvm::errs() << "warning: assuming realloc only creates pointers\n";
    type_args.Return.insert({-1, -1}, BaseType::Pointer);
  }

  // conservatively assume that we can only cache existing floating types
  // (i.e. that all args are overwritten)
  std::vector<DIFFE_TYPE> types;
  for (auto &a : fn->args()) {
    overwritten_args.push_back(!a.getType()->isFPOrFPVectorTy());
    TypeTree TT;
    if (a.getType()->isFPOrFPVectorTy())
      TT.insert({-1}, ConcreteType(a.getType()->getScalarType()));
    else if (a.getType()->isIntegerTy() && !holdsDerivative(a.getType()))
      // A registered rule is only used if Enzyme can make up the shadow that
      // the rule takes and that nobody passes.
      TT.insert({-1}, BaseType::Integer);
    type_args.Arguments.insert(std::pair<Argument *, TypeTree>(&a, TT));
    type_args.KnownValues.insert(
        std::pair<Argument *, std::set<int64_t>>(&a, {}));
    // getDiffeType says the same where the function is called.
    DIFFE_TYPE typ;
    if (a.getType()->isFPOrFPVectorTy()) {
      typ = (mode == DerivativeMode::ForwardMode ||
             mode == DerivativeMode::ForwardModeError)
                ? DIFFE_TYPE::DUP_ARG
                : DIFFE_TYPE::OUT_DIFF;
    } else if (!holdsDerivative(a.getType())) {
      typ = DIFFE_TYPE::CONSTANT;
    } else {
      typ = DIFFE_TYPE::DUP_ARG;
    }
    types.push_back(typ);
  }

  // Where the pointer is called, the same functions decide this.
  DIFFE_TYPE retType = mode == DerivativeMode::ForwardMode ||
                               mode == DerivativeMode::ForwardModeError
                           ? getForwardPointerReturnType(fn->getReturnType())
                           : getReversePointerReturnType(fn->getReturnType());

  std::vector<bool> nowrite_shadows(fn->arg_size(), false);

  const std::string globalname =
      getShadowFunctionName(*fn, mode, width, runtimeActivity);
  if (auto GV = fn->getParent()->getNamedValue(globalname))
    return ConstantExpr::getPointerCast(GV, fn->getType());
  auto makeGlobal = [&](Constant *init) {
    auto GV = new GlobalVariable(*fn->getParent(), init->getType(), true,
                                 GlobalValue::LinkageTypes::InternalLinkage,
                                 init, globalname);
    Logic.Addresses.addTargets(init);
    return ConstantExpr::getPointerCast(GV, fn->getType());
  };

  // The caller passes a constant argument as its own shadow, and only it knows
  // which those are. A second version of the derivative, made with runtime
  // activity, is called if the two are the same. A custom rule compares them
  // itself.
  bool maybeConstant = false;
  // Of a constant struct passed by value, the caller gives a copy as the shadow
  // (getShadowOfByVal). Only the pointers in it tell that it is constant.
  bool constantInStruct = false;
  for (auto &a : fn->args()) {
    if (types[a.getArgNo()] != DIFFE_TYPE::DUP_ARG || a.use_empty() ||
        !a.getType()->isPointerTy())
      continue;
    if (a.hasByValAttr())
      constantInStruct |= canHoldPointer(fn->getParamByValType(a.getArgNo()),
                                         fn->getParent()->getDataLayout());
    else
      maybeConstant = true;
  }
  // Another method can store a constant address in an active object.
  // Comparing the object and its shadow at the call cannot detect that.
  if (!CustomErrorHandler && maybeConstant && !runtimeActivity)
    constantInStruct |= Logic.Addresses.loadsAddress(*fn);

  switch (mode) {
  case DerivativeMode::ForwardModeError:
  case DerivativeMode::ForwardMode: {
    assert(retType == getForwardPointerReturnType(fn->getReturnType()));
    auto derivative = [&](bool runtimeActivity) {
      return Logic.CreateForwardDiff(
          context, fn, retType, types, TA,
          /*returnUsed*/ !fn->getReturnType()->isEmptyTy() &&
              !fn->getReturnType()->isVoidTy(),
          mode,
          /*freeMemory*/ true, runtimeActivity, strongZero, width, nullptr,
          type_args, subsequent_calls_may_write, overwritten_args,
          /*augmented*/ nullptr);
    };
    const bool customRule = hasMetadata(fn, "enzyme_derivative") ||
                            !ruleWidths(*fn, "enzyme_derivative").empty();
    const bool checked =
        runtimeActivity || constantInStruct || (customRule && maybeConstant);
    Function *newf = derivative(checked);
    if (newf && maybeConstant && !checked)
      if (Function *other = derivative(true))
        newf = Logic.selectByActivity(fn, newf, other, types, width);

    assert(newf);
    return makeGlobal(newf);
  }
  case DerivativeMode::ForwardModeSplit: {
    auto &augdata = Logic.CreateAugmentedPrimal(
        context, fn, retType, /*constant_args*/ types, TA,
        /*returnUsed*/ !fn->getReturnType()->isEmptyTy() &&
            !fn->getReturnType()->isVoidTy(),
        /*shadowReturnUsed*/ false, type_args, subsequent_calls_may_write,
        overwritten_args, nowrite_shadows,
        /*forceAnonymousTape*/ true, runtimeActivity, strongZero, width,
        AtomicAdd);
    // The recursive derivative consumes the anonymous tape returned by
    // the augmented function, even while its table is being built.
    Constant *newf = Logic.CreateForwardDiff(
        context, fn, retType, types, TA, false, mode, /*freeMemory*/ true,
        runtimeActivity, strongZero, width, getInt8PtrTy(fn->getContext()),
        type_args, subsequent_calls_may_write, overwritten_args,
        /*augmented*/ &augdata);

    assert(newf);

    auto cdata = ConstantStruct::get(
        StructType::get(newf->getContext(),
                        {augdata.fn->getType(), newf->getType()}),
        {augdata.fn, newf});

    return makeGlobal(cdata);
  }
  case DerivativeMode::ReverseModeCombined:
  case DerivativeMode::ReverseModeGradient:
  case DerivativeMode::ReverseModePrimal: {
    // TODO re atomic add consider forcing it to be atomic always as fallback if
    // used in a parallel context
    bool returnUsed =
        !fn->getReturnType()->isEmptyTy() && !fn->getReturnType()->isVoidTy();
    bool shadowReturnUsed = returnUsed && (retType == DIFFE_TYPE::DUP_ARG ||
                                           retType == DIFFE_TYPE::DUP_NONEED);
    // A custom rule has a tape of its own, or none.
    const bool customRule =
        hasMetadata(fn, "enzyme_augment") &&
        hasMetadata(fn, "enzyme_gradient") &&
        ruleOnlyForWidths(*fn, "enzyme_augment", width).empty() &&
        ruleOnlyForWidths(*fn, "enzyme_gradient", width).empty();
    auto augment = [&](bool runtimeActivity) -> const AugmentedReturn & {
      return Logic.CreateAugmentedPrimal(
          context, fn, retType, /*constant_args*/ types, TA, returnUsed,
          shadowReturnUsed, type_args, subsequent_calls_may_write,
          overwritten_args, nowrite_shadows,
          /*forceAnonymousTape*/ !customRule, runtimeActivity, strongZero,
          width, AtomicAdd);
    };
    const bool checked =
        runtimeActivity || constantInStruct || (customRule && maybeConstant);
    auto &augdata = augment(checked);
    Type *tapeType = getInt8PtrTy(fn->getContext());
    if (customRule) {
      tapeType = nullptr;
      auto found = augdata.returns.find(AugmentedStruct::Tape);
      if (found != augdata.returns.end()) {
        tapeType = augdata.fn->getReturnType();
        if (found->second != -1)
          tapeType = cast<StructType>(tapeType)->getElementType(found->second);
      }
    }
    Function *augmented = augdata.fn;
    auto gradient = [&](const AugmentedReturn &augdata, bool runtimeActivity) {
      return Logic.CreatePrimalAndGradient(
          context,
          (ReverseCacheKey){.todiff = fn,
                            .retType = retType,
                            .constant_args = types,
                            .subsequent_calls_may_write =
                                subsequent_calls_may_write,
                            .overwritten_args = overwritten_args,
                            .returnUsed = false,
                            .shadowReturnUsed = false,
                            .mode = DerivativeMode::ReverseModeGradient,
                            .width = width,
                            .freeMemory = true,
                            .AtomicAdd = AtomicAdd,
                            .additionalType = tapeType,
                            .forceAnonymousTape = !customRule,
                            .typeInfo = type_args,
                            .runtimeActivity = runtimeActivity,
                            .strongZero = strongZero},
          TA,
          /*map*/ &augdata);
    };
    Function *newf = gradient(augdata, customRule ? runtimeActivity : checked);
    assert(newf);
    // The augmented pass of a function that calls itself through a pointer is
    // not finished here. Its completion makes this global again.
    if (maybeConstant && !checked && augdata.isComplete) {
      auto &other = augment(true);
      Function *otherf = gradient(other, true);
      assert(otherf);
      augmented = Logic.selectByActivity(fn, augmented, other.fn, types, width);
      newf = Logic.selectByActivity(fn, newf, otherf, types, width);
    }
    if (customRule && width > 1) {
      // The caller passes all shadows of an argument at once.
      auto params = getDefaultFunctionTypeForAugmentation(fn->getFunctionType(),
                                                          returnUsed, retType,
                                                          types, width)
                        .first;
      if (!equal(params, augmented->getFunctionType()->params())) {
        std::string s;
        llvm::raw_string_ostream ss(s);
        ss << "Custom augmented forward pass for function " << fn->getName()
           << ", which is called through a pointer, does not take the "
              "arguments and their shadows: it is "
           << augmented->getName() << " of type "
           << *augmented->getFunctionType() << "\n";
        if (!EmitNoDerivativeError(ss.str(), fn, context))
          EmitFailure("NoDerivative", fn->getSubprogram(), fn, ss.str());
        return UndefValue::get(fn->getType());
      }
    }
    if (customRule) {
      auto passes = Logic.CreateAnonymousRulePasses(fn, augdata, newf, tapeType,
                                                    types, retType, returnUsed,
                                                    shadowReturnUsed, width);
      if (!passes.first) {
        std::string s;
        llvm::raw_string_ostream ss(s);
        ss << "Custom augmented forward pass for function " << fn->getName()
           << ", which is called through a pointer, does not return the value"
           << (shadowReturnUsed ? " and its shadow" : "") << ": it is "
           << augdata.fn->getName() << " of type "
           << *augdata.fn->getFunctionType() << "\n";
        if (!EmitNoDerivativeError(ss.str(), fn, context))
          EmitFailure("NoDerivative", fn->getSubprogram(), fn, ss.str());
        return UndefValue::get(fn->getType());
      }
      augmented = passes.first;
      newf = passes.second;
    }
    auto cdata = ConstantStruct::get(
        StructType::get(newf->getContext(),
                        {augmented->getType(), newf->getType()}),
        {augmented, newf});
    return makeGlobal(cdata);
  }
  }
  llvm_unreachable("Illegal state: unknown mode for GetOrCreateShadowFunction");
}

/// Add the parts of a value of type T, which starts at byte At, that are
/// numbers.
static void addNumbers(Type *T, uint64_t At, const DataLayout &DL,
                       SmallVectorImpl<std::pair<uint64_t, uint64_t>> &Parts) {
  if (auto ST = dyn_cast<StructType>(T)) {
    auto SL = DL.getStructLayout(ST);
    for (unsigned i = 0; i < ST->getNumElements(); i++)
      addNumbers(ST->getElementType(i), At + SL->getElementOffset(i), DL,
                 Parts);
  } else if (auto AT = dyn_cast<ArrayType>(T)) {
    if (AT->getElementType()->isFPOrFPVectorTy())
      Parts.push_back({At, DL.getTypeAllocSize(AT)});
    else
      for (uint64_t i = 0; i < AT->getNumElements(); i++)
        addNumbers(AT->getElementType(),
                   At + i * DL.getTypeAllocSize(AT->getElementType()), DL,
                   Parts);
  } else if (T->isFPOrFPVectorTy())
    Parts.push_back({At, DL.getTypeStoreSize(T)});
}

Value *GradientUtils::getShadowOfByVal(CallBase &orig, unsigned idx,
                                       Value *primal, Value *shadow,
                                       IRBuilder<> &B) {
  Type *T = orig.isByValArgument(idx) ? orig.getParamByValType(idx) : nullptr;
  Value *arg = orig.getArgOperand(idx);
  const bool constant = isConstantValue(arg);
  if (!T || (!constant && !runtimeActivity) || isa<UndefValue>(shadow) ||
      (!constant && isa<UndefValue>(primal)))
    return shadow;

  auto &DL = oldFunc->getParent()->getDataLayout();
  const uint64_t size = DL.getTypeAllocSize(T);
  SmallVector<std::pair<uint64_t, uint64_t>, 4> numbers;
  addNumbers(T, 0, DL, numbers);
  // The declared type of a union is that of one member.
  auto TT = TR.query(arg);
  for (uint64_t at = 0; at < size; at++)
    if (auto FT = TT[{-1, (int)at}].isFloat())
      numbers.push_back({at, DL.getTypeStoreSize(FT)});

  IRBuilder<> A(inversionAllocs);
  auto align =
      std::max(DL.getPrefTypeAlign(T), orig.getParamAlign(idx).valueOrOne());
  return applyChainRule(
      shadow->getType()->isArrayTy() ? arg->getType() : shadow->getType(), B,
      [&](Value *shadow) -> Value * {
        auto copy = A.CreateAlloca(T, nullptr, "byval.const");
        copy->setAlignment(align);
        auto from = constant ? shadow : primal;
        B.CreateMemCpy(copy, align, from, orig.getParamAlign(idx), size);
        for (auto [at, length] : numbers) {
          Value *to = copy;
          if (at)
            to = B.CreateConstInBoundsGEP1_64(
                B.getInt8Ty(),
                B.CreatePointerCast(copy, getInt8PtrTy(B.getContext())), at);
          B.CreateMemSet(to, B.getInt8(0), length, commonAlignment(align, at));
        }
        Value *res = B.CreatePointerCast(copy, shadow->getType());
        return constant ? res
                        : B.CreateSelect(B.CreateICmpEQ(primal, shadow), res,
                                         shadow);
      },
      shadow);
}

void GradientUtils::getReverseBuilder(IRBuilder<> &Builder2, bool original) {
  assert(reverseBlocks.size());
  BasicBlock *BB = Builder2.GetInsertBlock();
  if (original)
    BB = getNewFromOriginal(BB);
  assert(reverseBlocks.find(BB) != reverseBlocks.end());
  BasicBlock *BB2 = reverseBlocks[BB].back();
  if (!BB2) {
    llvm::errs() << "oldFunc: " << oldFunc << "\n";
    llvm::errs() << "newFunc: " << newFunc << "\n";
    llvm::errs() << "could not invert " << *BB;
  }
  assert(BB2);

  if (hasTerminator(BB2))
    Builder2.SetInsertPoint(BB2->getTerminator());
  else
    Builder2.SetInsertPoint(BB2);
  Builder2.SetCurrentDebugLocation(
      getNewFromOriginal(Builder2.getCurrentDebugLocation()));
  Builder2.setFastMathFlags(getFast());
}

void GradientUtils::getForwardBuilder(IRBuilder<> &Builder2) {
  Instruction *insert = &*Builder2.GetInsertPoint();
  Instruction *nInsert = getNewFromOriginal(insert);

  assert(nInsert);

  Builder2.SetInsertPoint(getNextNonDebugInstruction(nInsert));
  Builder2.SetCurrentDebugLocation(
      getNewFromOriginal(Builder2.getCurrentDebugLocation()));
  Builder2.setFastMathFlags(getFast());
}

void GradientUtils::setPtrDiffe(
    Instruction *orig, Value *ptr, Value *newval, IRBuilder<> &BuilderM,
    MaybeAlign align, unsigned start, unsigned size, bool isVolatile,
    AtomicOrdering ordering, SyncScope::ID syncScope, Value *mask,
    ArrayRef<Metadata *> noAlias, ArrayRef<Metadata *> scopes,
    bool needs_post_cache, const ValueToValueMapTy &available) {
#ifndef NDEBUG
  if (auto inst = dyn_cast<Instruction>(ptr)) {
    assert(inst->getParent()->getParent() == oldFunc);
  }
  if (auto arg = dyn_cast<Argument>(ptr)) {
    assert(arg->getParent() == oldFunc);
  }
#endif

  Value *origptr = ptr;

  ptr = invertPointerM(ptr, BuilderM);
  if (!isOriginalBlock(*BuilderM.GetInsertBlock()) &&
      mode != DerivativeMode::ForwardMode &&
      mode != DerivativeMode::ForwardModeError)
    ptr = lookupM(ptr, BuilderM, available);

  if (mask && !isOriginalBlock(*BuilderM.GetInsertBlock()) &&
      mode != DerivativeMode::ForwardMode &&
      mode != DerivativeMode::ForwardModeError)
    mask = lookupM(mask, BuilderM, available);

  size_t idx = 0;

  auto &DL = oldFunc->getParent()->getDataLayout();

  Value *invertedBarrier = nullptr;
  if (needs_post_cache && EnzymeJuliaAddrLoad &&
      anyJuliaObjects(newval->getType())) {
    auto obj = origptr;
    while (true) {
      if (auto CI = dyn_cast<CastInst>(obj)) {
        obj = CI->getOperand(0);
        continue;
      }
      if (auto GO = dyn_cast<GetElementPtrInst>(obj)) {
        obj = GO->getOperand(0);
        continue;
      }
      if (auto CI = dyn_cast<CallInst>(obj)) {
        if (getFuncNameFromCall(CI) == "julia.gc_loaded") {
          obj = CI->getArgOperand(0);
          continue;
        }
      }
      if (auto PT = dyn_cast<PointerType>(obj->getType())) {
        if (PT->getAddressSpace() == 13) {
          if (auto LI = dyn_cast<LoadInst>(obj)) {
            obj = LI->getOperand(0);
            continue;
          }
        }
      }
      break;
    }
    auto PT = cast<PointerType>(obj->getType());
    assert(PT->getAddressSpace() != 11 && PT->getAddressSpace() != 13);
    if (PT->getAddressSpace() == 10) {
      obj = invertPointerM(obj, BuilderM);

      if (!isOriginalBlock(*BuilderM.GetInsertBlock()) &&
          mode != DerivativeMode::ForwardMode &&
          mode != DerivativeMode::ForwardModeError)
        obj = lookupM(obj, BuilderM, available);

      invertedBarrier = obj;
    }
  }

  auto rule = [&](Value *ptr, Value *newval, Value *invertedBarrier) {
    auto storeSize = (DL.getTypeSizeInBits(newval->getType()) + 7) / 8;
    if (!mask) {

      if (size != storeSize) {
        IRBuilder<> A(inversionAllocs);
        Value *valptr = A.CreateAlloca(newval->getType());
        BuilderM.CreateStore(newval, valptr);

        auto i8 = Type::getInt8Ty(ptr->getContext());

        if (start != 0) {
          ptr = BuilderM.CreatePointerCast(
              ptr,
              getPointerType(
                  i8, cast<PointerType>(ptr->getType())->getAddressSpace()));
          auto off =
              ConstantInt::get(Type::getInt64Ty(ptr->getContext()), start);
          ptr = BuilderM.CreateInBoundsGEP(i8, ptr, off);

          valptr = BuilderM.CreatePointerCast(
              valptr,
              getPointerType(
                  i8, cast<PointerType>(valptr->getType())->getAddressSpace()));
          valptr = BuilderM.CreateInBoundsGEP(i8, valptr, off);
        }

        Type *ty = nullptr;

        if (size == 8)
          ty = BuilderM.getInt64Ty();
        else if (size % 8 == 0)
          ty = ArrayType::get(BuilderM.getInt64Ty(), size / 8);
        else if (size == 4)
          ty = BuilderM.getInt32Ty();
        else if (size % 4 == 0)
          ty = ArrayType::get(BuilderM.getInt32Ty(), size / 4);
        else
          ty = ArrayType::get(i8, size);

        ptr = BuilderM.CreatePointerCast(
            ptr, getPointerType(
                     ty, cast<PointerType>(ptr->getType())->getAddressSpace()));
        valptr = BuilderM.CreatePointerCast(
            valptr,
            getPointerType(
                ty, cast<PointerType>(valptr->getType())->getAddressSpace()));
        newval = BuilderM.CreateLoad(ty, valptr);
      }

      auto ts = BuilderM.CreateStore(newval, ptr);
      if (align)
        ts->setAlignment(*align);

      if (invertedBarrier) {
        auto T_jlvalue = StructType::get(ptr->getContext(), {});
        auto T_prjlvalue = getPointerType(T_jlvalue, 10);

        if (invertedBarrier->getType() != T_prjlvalue) {
          invertedBarrier =
              BuilderM.CreateBitCast(invertedBarrier, T_prjlvalue);
        }

        auto FT = FunctionType::get(Type::getVoidTy(newval->getContext()),
                                    {T_prjlvalue}, true);
        auto wb = getJuliaObjectWriteBarrier(
            *BuilderM.GetInsertBlock()->getParent()->getParent(), FT);

        auto subvals = getJuliaObjects(newval, BuilderM);

        subvals.insert(subvals.begin(), invertedBarrier);
        BuilderM.CreateCall(wb, subvals);
      }

      ts->setVolatile(isVolatile);
      ts->setOrdering(ordering);
      ts->setSyncScopeID(syncScope);
      SmallVector<Metadata *, 1> scopeMD = {
          getDerivativeAliasScope(origptr, idx)};
      for (auto M : scopes)
        scopeMD.push_back(M);
      auto scope = MDNode::get(ts->getContext(), scopeMD);
      ts->setMetadata(LLVMContext::MD_alias_scope, scope);

      if (start == 0 && size == storeSize) {
        ts->setMetadata(LLVMContext::MD_tbaa,
                        orig->getMetadata(LLVMContext::MD_tbaa));
        ts->setMetadata(LLVMContext::MD_tbaa_struct,
                        orig->getMetadata(LLVMContext::MD_tbaa_struct));
      }
      ts->setDebugLoc(getNewFromOriginal(orig->getDebugLoc()));

      SmallVector<Metadata *, 1> MDs;
      for (ssize_t j = -1; j < getWidth(); j++) {
        if (j != (ssize_t)idx)
          MDs.push_back(getDerivativeAliasScope(origptr, j));
      }
      for (auto M : noAlias)
        MDs.push_back(M);
      if (MDs.size()) {
        auto noscope = MDNode::get(ptr->getContext(), MDs);
        ts->setMetadata(LLVMContext::MD_noalias, noscope);
      }
    } else {
      assert(start == 0 && size == storeSize);
      Type *tys[] = {newval->getType(), ptr->getType()};
      auto F = getIntrinsicDeclaration(oldFunc->getParent(),
                                       Intrinsic::masked_store, tys);
      assert(align);
      assert(!needs_post_cache);
      Value *alignv =
          ConstantInt::get(Type::getInt32Ty(ptr->getContext()), align->value());
      Value *args[] = {newval, ptr, alignv, mask};
      auto ts = BuilderM.CreateCall(F, args);
      ts->setCallingConv(F->getCallingConv());
      ts->setMetadata(LLVMContext::MD_tbaa,
                      orig->getMetadata(LLVMContext::MD_tbaa));
      ts->setMetadata(LLVMContext::MD_tbaa_struct,
                      orig->getMetadata(LLVMContext::MD_tbaa_struct));
      ts->setDebugLoc(getNewFromOriginal(orig->getDebugLoc()));
    }
    idx++;
  };

  applyChainRule(BuilderM, rule, ptr, newval, invertedBarrier);
}

Type *GradientUtils::getShadowType(Type *ty, unsigned width) {
  if (width > 1) {
    if (ty->isVoidTy())
      return ty;
    return ArrayType::get(ty, width);
  } else {
    return ty;
  }
}

Type *GradientUtils::getShadowType(Type *ty) {
  return getShadowType(ty, width);
}

Type *GradientUtils::extractMeta(Type *T, ArrayRef<unsigned> off) {
  for (auto idx : off) {
    if (auto AT = dyn_cast<ArrayType>(T)) {
      T = AT->getElementType();
      continue;
    }
    if (auto ST = dyn_cast<StructType>(T)) {
      T = ST->getElementType(idx);
      continue;
    }
    assert(false && "could not sub index into type");
  }
  return T;
}

Value *GradientUtils::extractMeta(IRBuilder<> &Builder, Value *Agg,
                                  unsigned off, const Twine &name) {
  return extractMeta(Builder, Agg, ArrayRef<unsigned>({off}), name);
}

Value *GradientUtils::extractMeta(IRBuilder<> &Builder, Value *Agg,
                                  ArrayRef<unsigned> off_init,
                                  const Twine &name, bool fallback) {
  std::vector<unsigned> off(off_init.begin(), off_init.end());
  while (off.size() != 0) {
    if (auto Ins = dyn_cast<InsertValueInst>(Agg)) {
      size_t until = Ins->getNumIndices();
      if (off.size() < until)
        until = off.size();
      bool subset = true;
      for (size_t i = 0; i < until; i++) {
        if (Ins->getIndices()[i] != off[i]) {
          subset = false;
          break;
        }
      }
      if (!subset) {
        Agg = Ins->getAggregateOperand();
        continue;
      } else if (until < Ins->getNumIndices()) {
        break;
      } else {
        off.erase(off.begin(), off.begin() + until);
        Agg = Ins->getInsertedValueOperand();
        continue;
      }
    }
    if (auto ext = dyn_cast<ExtractValueInst>(Agg)) {
      off.insert(off.begin(), ext->getIndices().begin(),
                 ext->getIndices().end());
      Agg = ext->getAggregateOperand();
      continue;
    }
    if (auto CA = dyn_cast<ConstantAggregateZero>(Agg)) {
      Agg = CA->getElementValue(off[0]);
      off.erase(off.begin(), off.begin() + 1);
    }
    break;
  }
  if (off.size() == 0)
    return Agg;

  if (!fallback)
    return nullptr;

  if (Agg->getType()->isVectorTy() && off.size() == 1)
    return Builder.CreateExtractElement(Agg, off[0], name);

  return Builder.CreateExtractValue(Agg, off, name);
}

llvm::Value *GradientUtils::recursiveFAdd(llvm::IRBuilder<> &B,
                                          llvm::Value *lhs, llvm::Value *rhs,
                                          llvm::ArrayRef<unsigned> lhs_off,
                                          llvm::ArrayRef<unsigned> rhs_off,
                                          llvm::Value *prev, bool vectorLayer) {
  llvm::Type *lhs_ty = lhs->getType();
  if (!vectorLayer) {
    for (auto idx : lhs_off)
      lhs_ty = getSubType(lhs_ty, idx);
    llvm::Type *rhs_ty = rhs->getType();
    for (auto idx : rhs_off)
      rhs_ty = getSubType(rhs_ty, idx);
    assert(lhs_ty == rhs_ty);
  }
  if (lhs_ty->isFPOrFPVectorTy()) {
    if (lhs_off.size())
      lhs = extractMeta(B, lhs, lhs_off);
    if (rhs_off.size())
      rhs = extractMeta(B, rhs, rhs_off);
    llvm::Value *res = nullptr;
    if (auto fp = llvm::dyn_cast<llvm::ConstantFP>(lhs)) {
      if (fp->isZero())
        res = rhs;
    }
    if (auto fp = llvm::dyn_cast<llvm::ConstantFP>(rhs)) {
      if (fp->isZero())
        res = lhs;
    }
    if (!res) {
      if (auto *FPMO = dyn_cast<FPMathOperator>(rhs))
        if (FPMO->getOpcode() == Instruction::FNeg) {
          res = B.CreateFSub(lhs, FPMO->getOperand(0));
        }
    }
    if (!res) {
      if (auto *S = dyn_cast<BinaryOperator>(rhs)) {
        if (S->getOpcode() == Instruction::FSub) {
          if (auto C = dyn_cast<ConstantFP>(S->getOperand(0)))
            if (C->isZero())
              res = B.CreateFSub(lhs, S->getOperand(1));
        }
      }
    }
    if (!res) {
      res = B.CreateFAdd(lhs, rhs);
    }
    if (lhs_off.size()) {
      assert(prev);
      res = B.CreateInsertValue(prev, res, lhs_off);
    }
    return res;
  } else if (isa<ArrayType>(lhs_ty) || isa<StructType>(lhs_ty)) {
    if (prev == nullptr)
      prev = llvm::UndefValue::get(lhs_ty);

    size_t size;
    if (auto AT = dyn_cast<ArrayType>(lhs_ty))
      size = AT->getNumElements();
    else
      size = cast<StructType>(lhs_ty)->getNumElements();

    for (size_t i = 0; i < size; ++i) {
      llvm::SmallVector<unsigned, 1> nlhs_off(lhs_off.begin(), lhs_off.end());
      if (vectorLayer)
        nlhs_off.insert(nlhs_off.begin(), i);
      else
        nlhs_off.push_back(i);
      llvm::SmallVector<unsigned, 1> nrhs_off(rhs_off.begin(), rhs_off.end());
      if (vectorLayer)
        nrhs_off.insert(nrhs_off.begin(), i);
      else
        nrhs_off.push_back(i);
      prev = recursiveFAdd(B, lhs, rhs, nlhs_off, nrhs_off, prev);
    }
    return prev;
  }
  llvm_unreachable("Unknown type to recursively accumulate");
}

static bool allNullOrUndef(Value *C, const DataLayout &dl, TypeTree TT) {
  if (!TT.anyPointer(C, dl)) {
    return true;
  }
  if (isa<UndefValue>(C) || isa<ConstantPointerNull>(C) ||
      isa<ConstantAggregateZero>(C)) {
    return true;
  }
  if (auto CF = dyn_cast<ConstantFP>(C)) {
    if (CF->isZero())
      return true;
  }
  if (auto CInt = dyn_cast<ConstantInt>(C)) {
    if (CInt->isZero())
      return true;
  }
  if (auto CS = dyn_cast<ConstantStruct>(C)) {
    const StructLayout *Layout = dl.getStructLayout(CS->getType());
    for (unsigned i = 0; i < CS->getNumOperands(); ++i) {
      auto el = CS->getOperand(i);
      auto Off = Layout->getElementOffset(i);
      auto ObjSize = (dl.getTypeSizeInBits(el->getType()) + 7) / 8;
      TypeTree subTT = TT.ShiftIndices(dl, Off, ObjSize, 0);
      subTT.CanonicalizeInPlace(ObjSize, dl);
      if (!allNullOrUndef(el, dl, subTT)) {
        return false;
      }
    }
    return true;
  }
  if (auto CA = dyn_cast<ConstantArray>(C)) {
    auto ElTy = CA->getType()->getElementType();
    auto ObjSize = (dl.getTypeSizeInBits(ElTy) + 7) / 8;
    for (unsigned i = 0; i < CA->getNumOperands(); ++i) {
      auto el = CA->getOperand(i);
      auto Off = i * ObjSize;
      TypeTree subTT = TT.ShiftIndices(dl, Off, ObjSize, 0);
      subTT.CanonicalizeInPlace(ObjSize, dl);
      if (!allNullOrUndef(el, dl, subTT)) {
        return false;
      }
    }
    return true;
  }
  if (auto CV = dyn_cast<ConstantVector>(C)) {
    auto ElTy = CV->getType()->getElementType();
    auto ObjSize = (dl.getTypeSizeInBits(ElTy) + 7) / 8;
    for (unsigned i = 0; i < CV->getNumOperands(); ++i) {
      auto el = CV->getOperand(i);
      auto Off = i * ObjSize;
      TypeTree subTT = TT.ShiftIndices(dl, Off, ObjSize, 0);
      subTT.CanonicalizeInPlace(ObjSize, dl);
      if (!allNullOrUndef(el, dl, subTT)) {
        return false;
      }
    }
    return true;
  }
  if (auto CDS = dyn_cast<ConstantDataSequential>(C)) {
    auto ElTy = CDS->getElementType();
    auto ObjSize = (dl.getTypeSizeInBits(ElTy) + 7) / 8;
    for (unsigned i = 0; i < CDS->getNumElements(); ++i) {
      auto el = CDS->getElementAsConstant(i);
      auto Off = i * ObjSize;
      TypeTree subTT = TT.ShiftIndices(dl, Off, ObjSize, 0);
      subTT.CanonicalizeInPlace(ObjSize, dl);
      if (!allNullOrUndef(el, dl, subTT)) {
        return false;
      }
    }
    return true;
  }
  return false;
}

// For an active value that is not a constant, the three-argument
// invertPointerM returns the shadow it already has before it reads the type
// tree it was given. Querying, copying and canonicalizing that tree costs time
// in proportion to the size of the value, which adds up to quadratic time when
// each field of a wide aggregate is read: every read asks for the shadow of the
// whole aggregate.
//
// Returns that shadow, or nullptr if invertPointerM may need the tree: oval is
// a constant or inactive, or has no shadow yet.
static Value *existingShadowOfActive(GradientUtils &gutils, Value *const oval) {
  if (isa<Constant>(oval) || gutils.isConstantValue(oval))
    return nullptr;
  auto ifound = gutils.invertedPointers.find(oval);
  if (ifound == gutils.invertedPointers.end())
    return nullptr;
  return &*ifound->second;
}

Value *GradientUtils::invertPointerM(Value *const oval, IRBuilder<> &BuilderM) {
  if (Value *shadow = existingShadowOfActive(*this, oval))
    return shadow;
  return invertPointerM(oval, BuilderM, TR.query(oval));
}

bool GradientUtils::isAtomic(Value *origptr) const {
  return ::isAtomic(origptr, AtomicAdd, newFunc);
}

/// Slice `typeTree` to `[offset, offset + elementSize)` while preserving
/// multi-byte `Pointer` or `Float` entries that start before `offset` and
/// extend across the slice boundary.
static TypeTree sliceSubTypeTree(const TypeTree &typeTree,
                                 const DataLayout &dataLayout, size_t offset,
                                 size_t elementSize) {
  TypeTree subTypeTree =
      typeTree.ShiftIndices(dataLayout, offset, elementSize, 0);
  for (const auto &entry : typeTree.getMapping()) {
    if (entry.first.empty() || entry.first[0] < 0 ||
        (size_t)entry.first[0] >= offset)
      continue;
    size_t entrySize = 0;
    bool isPointer =
        entry.second == BaseType::Pointer || entry.first.size() > 1;
    if (isPointer)
      entrySize = dataLayout.getPointerSize(0);
    else if (Type *floatType = entry.second.isFloat())
      entrySize = (dataLayout.getTypeSizeInBits(floatType) + 7) / 8;
    size_t entryStart = (size_t)entry.first[0];
    if (entryStart + entrySize <= offset)
      continue;
    if (isPointer) {
      subTypeTree.insert({0}, BaseType::Pointer);
      continue;
    }
    size_t coveredBytes =
        std::min(elementSize, entryStart + entrySize - offset);
    for (size_t byteIndex = 0; byteIndex < coveredBytes; ++byteIndex)
      subTypeTree.insert({(int)byteIndex}, BaseType::Anything);
  }
  subTypeTree.CanonicalizeInPlace(elementSize, dataLayout);
  return subTypeTree;
}

/// Clear bytes of `bits` whose `typeTree` classification could hold
/// floating-point data (`Float`, `Anything`, or `Unknown`), preserving
/// `Integer` and `Pointer` bytes.
static void zeroNonIntegerBytes(APInt &bits, size_t byteSize,
                                const TypeTree &typeTree,
                                const DataLayout &dataLayout) {
  unsigned bitWidth = bits.getBitWidth();
  for (size_t byteIndex = 0; byteIndex < byteSize;) {
    ConcreteType concreteType = typeTree[{(int)byteIndex}];
    if (concreteType == BaseType::Pointer) {
      byteIndex += dataLayout.getPointerSize(0);
      continue;
    }
    if (concreteType == BaseType::Integer) {
      ++byteIndex;
      continue;
    }
    size_t clearBytes = 1;
    if (Type *floatType = concreteType.isFloat())
      clearBytes = (dataLayout.getTypeSizeInBits(floatType) + 7) / 8;
    size_t endByte = std::min(byteSize, byteIndex + clearBytes);
    for (size_t currentByte = byteIndex; currentByte < endByte; ++currentByte) {
      unsigned lowBit = 0;
      unsigned highBit = 0;
      if (dataLayout.isLittleEndian()) {
        lowBit = currentByte * 8;
        highBit = std::min<unsigned>(bitWidth, (currentByte + 1) * 8);
      } else {
        int rawLow = (int)bitWidth - (int)((currentByte + 1) * 8);
        int rawHigh = (int)bitWidth - (int)(currentByte * 8);
        lowBit = std::max(0, rawLow);
        highBit = std::max(0, std::min((int)bitWidth, rawHigh));
      }
      for (unsigned bit = lowBit; bit < highBit; ++bit)
        bits.clearBit(bit);
    }
    byteIndex = endByte;
  }
}

/// The shadow of the constant \p C of type \p TT, as invertPointerM computes
/// it at width 1 for data: bytes that may hold floating-point data are zero,
/// integer bytes keep their value. Returns nullptr for pointers and any
/// constant other than plain data.
static Constant *invertDataConstant(Constant *C, const TypeTree &TT,
                                    const DataLayout &DL) {
  if (isa<ConstantPointerNull>(C) || isa<UndefValue>(C) ||
      isa<ConstantAggregateZero>(C))
    return Constant::getNullValue(C->getType());
  if (isa<ConstantInt>(C) || isa<ConstantFP>(C)) {
    if (TT.allFloat(C, DL, /*anythingIsFloat*/ true))
      return Constant::getNullValue(C->getType());
    if (!TT.anyFloat(C, DL))
      return C;
    APInt Bits = isa<ConstantInt>(C)
                     ? cast<ConstantInt>(C)->getValue()
                     : cast<ConstantFP>(C)->getValueAPF().bitcastToAPInt();
    zeroNonIntegerBytes(Bits, (DL.getTypeSizeInBits(C->getType()) + 7) / 8, TT,
                        DL);
    if (auto *CI = dyn_cast<ConstantInt>(C))
      return ConstantInt::get(CI->getType(), Bits);
    return ConstantFP::get(
        C->getContext(),
        APFloat(cast<ConstantFP>(C)->getValueAPF().getSemantics(), Bits));
  }
  Type *ElTy = nullptr;
  if (auto *AT = dyn_cast<ArrayType>(C->getType()))
    ElTy = AT->getElementType();
  else if (auto *VT = dyn_cast<FixedVectorType>(C->getType()))
    ElTy = VT->getElementType();
  auto *ST = dyn_cast<StructType>(C->getType());
  if (!ElTy && !ST)
    return nullptr;
  unsigned N = isa<ConstantDataSequential>(C)
                   ? cast<ConstantDataSequential>(C)->getNumElements()
                   : C->getNumOperands();
  SmallVector<Constant *, 8> Vals;
  for (unsigned I = 0; I < N; ++I) {
    Constant *El =
        isa<ConstantDataSequential>(C)
            ? cast<ConstantDataSequential>(C)->getElementAsConstant(I)
            : cast<Constant>(C->getOperand(I));
    size_t Off, Size;
    if (ST) {
      Off = DL.getStructLayout(ST)->getElementOffset(I);
      Size = (DL.getTypeSizeInBits(ST->getElementType(I)) + 7) / 8;
    } else {
      Size = (DL.getTypeSizeInBits(ElTy) + 7) / 8;
      Off = I * DL.getTypeAllocSize(ElTy).getFixedValue();
    }
    Constant *Inv =
        invertDataConstant(El, sliceSubTypeTree(TT, DL, Off, Size), DL);
    if (!Inv)
      return nullptr;
    Vals.push_back(Inv);
  }
  if (ST)
    return ConstantStruct::get(ST, Vals);
  if (isa<ArrayType>(C->getType()))
    return ConstantArray::get(cast<ArrayType>(C->getType()), Vals);
  return ConstantVector::get(Vals);
}

Constant *getInitializedGlobalShadowInit(GlobalVariable &GV) {
  if (GV.isDeclaration() || !GV.hasExternalLinkage() || GV.isConstant() ||
      GV.isThreadLocal() || GV.getAddressSpace() != 0 || GV.hasSection() ||
      GV.getInitializer()->isNullValue())
    return nullptr;
  MDNode *MD = GV.getMetadata("enzyme_type");
  if (!MD)
    return nullptr;
  const DataLayout &DL = GV.getParent()->getDataLayout();
  Type *T = GV.getValueType();
  if (!T->isSized())
    return nullptr;
  size_t Size = DL.getTypeAllocSize(T).getFixedValue();
  TypeTree TT = TypeTree::fromMD(MD).Lookup(Size, DL);
  // A shadow pointer needs the shadow of its target, which only a module that
  // differentiates can create.
  if (!allBytesKnown(TT, Size, DL))
    return nullptr;
  for (const auto &E : TT.getMapping())
    if (E.second == BaseType::Pointer || E.first.size() > 1)
      return nullptr;
  Constant *Init = invertDataConstant(GV.getInitializer(), TT, DL);
  if (!Init || Init->isNullValue())
    return nullptr;
  return Init;
}

Value *GradientUtils::invertPointerM(Value *const oval, IRBuilder<> &BuilderM,
                                     TypeTree TT) {
  assert(oval && "expected non-null value to invert");
#ifndef NDEBUG
  if (auto inst = dyn_cast<Instruction>(oval)) {
    assert(inst->getParent()->getParent() == oldFunc);
  }
  if (auto arg = dyn_cast<Argument>(oval)) {
    assert(arg->getParent() == oldFunc);
  }
#endif

  auto &DL = oldFunc->getParent()->getDataLayout();
  if (isa<ConstantPointerNull>(oval) || isa<UndefValue>(oval) ||
      isa<ConstantAggregateZero>(oval) || isa<PoisonValue>(oval)) {
    return Constant::getNullValue(getShadowType(oval->getType()));
  }
  if (auto *constantInt = dyn_cast<ConstantInt>(oval)) {
    if (constantInt->isZero() ||
        TT.allFloat(oval, DL, /*anythingIsFloat*/ true))
      return Constant::getNullValue(getShadowType(oval->getType()));
    if (!TT.anyFloat(oval, DL))
      return applyChainRule(oval->getType(), BuilderM, [&]() { return oval; });
    APInt maskedBits = constantInt->getValue();
    size_t byteSize = (DL.getTypeSizeInBits(constantInt->getType()) + 7) / 8;
    zeroNonIntegerBytes(maskedBits, byteSize, TT, DL);
    if (maskedBits.isZero())
      return Constant::getNullValue(getShadowType(oval->getType()));
    Constant *maskedConstant =
        ConstantInt::get(constantInt->getType(), maskedBits);
    return applyChainRule(oval->getType(), BuilderM,
                          [&]() { return maskedConstant; });
  }
  if (auto *constantFP = dyn_cast<ConstantFP>(oval)) {
    if (TT.allFloat(oval, DL, /*anythingIsFloat*/ true))
      return Constant::getNullValue(getShadowType(oval->getType()));
    if (!TT.anyFloat(oval, DL))
      return applyChainRule(oval->getType(), BuilderM, [&]() { return oval; });
    APInt maskedBits = constantFP->getValueAPF().bitcastToAPInt();
    size_t byteSize = (DL.getTypeSizeInBits(constantFP->getType()) + 7) / 8;
    zeroNonIntegerBytes(maskedBits, byteSize, TT, DL);
    if (maskedBits.isZero())
      return Constant::getNullValue(getShadowType(oval->getType()));
    Constant *maskedConstant = ConstantFP::get(
        constantFP->getType(),
        APFloat(constantFP->getValueAPF().getSemantics(), maskedBits));
    return applyChainRule(oval->getType(), BuilderM,
                          [&]() { return maskedConstant; });
  }
  if (auto *constantDataSequential = dyn_cast<ConstantDataSequential>(oval)) {
    SmallVector<Constant *, 1> values;
    Type *elementType = constantDataSequential->getElementType();
    size_t elementSize = (DL.getTypeSizeInBits(elementType) + 7) / 8;
    for (size_t index = 0, length = constantDataSequential->getNumElements();
         index < length; index++) {
      Constant *element = constantDataSequential->getElementAsConstant(index);
      size_t offset = index * elementSize;
      TypeTree subTypeTree = sliceSubTypeTree(TT, DL, offset, elementSize);
      Value *invertedElement = invertPointerM(element, BuilderM, subTypeTree);
      values.push_back(cast<Constant>(invertedElement));
    }
    if (auto *constantDataArray =
            dyn_cast<ConstantDataArray>(constantDataSequential)) {
      auto rule = [constantDataArray](ArrayRef<Constant *> values) {
        return ConstantArray::get(constantDataArray->getType(), values);
      };
      return applyChainRule(constantDataArray->getType(), values, BuilderM,
                            rule);
    }
    auto rule = [](ArrayRef<Constant *> values) {
      return ConstantVector::get(values);
    };
    return applyChainRule(constantDataSequential->getType(), values, BuilderM,
                          rule);
  } else if (auto CD = dyn_cast<ConstantArray>(oval)) {
    SmallVector<Constant *, 1> Vals;
    auto ElTy = CD->getType()->getElementType();
    auto ObjSize = (DL.getTypeSizeInBits(ElTy) + 7) / 8;
    for (size_t i = 0, len = CD->getNumOperands(); i < len; i++) {
      auto el = CD->getOperand(i);
      auto Off = i * ObjSize;
      TypeTree subTypeTree = sliceSubTypeTree(TT, DL, Off, ObjSize);
      Value *val = invertPointerM(el, BuilderM, subTypeTree);
      Vals.push_back(cast<Constant>(val));
    }

    auto rule = [&CD](ArrayRef<Constant *> Vals) {
      return ConstantArray::get(CD->getType(), Vals);
    };

    return applyChainRule(CD->getType(), Vals, BuilderM, rule);
  } else if (auto CD = dyn_cast<ConstantStruct>(oval)) {
    SmallVector<Constant *, 1> Vals;
    auto StructTy = CD->getType();
    const StructLayout *Layout = DL.getStructLayout(StructTy);
    for (size_t i = 0, len = CD->getNumOperands(); i < len; i++) {
      auto el = CD->getOperand(i);
      auto Off = Layout->getElementOffset(i);
      auto ObjSize = (DL.getTypeSizeInBits(el->getType()) + 7) / 8;
      TypeTree subTypeTree = sliceSubTypeTree(TT, DL, Off, ObjSize);
      Vals.push_back(cast<Constant>(invertPointerM(el, BuilderM, subTypeTree)));
    }

    auto rule = [&CD](ArrayRef<Constant *> Vals) {
      return ConstantStruct::get(CD->getType(), Vals);
    };
    return applyChainRule(CD->getType(), Vals, BuilderM, rule);
  } else if (auto CD = dyn_cast<ConstantVector>(oval)) {
    SmallVector<Constant *, 1> Vals;
    auto ElTy = CD->getType()->getElementType();
    auto ObjSize = (DL.getTypeSizeInBits(ElTy) + 7) / 8;
    for (size_t i = 0, len = CD->getNumOperands(); i < len; i++) {
      auto el = CD->getOperand(i);
      auto Off = i * ObjSize;
      TypeTree subTypeTree = sliceSubTypeTree(TT, DL, Off, ObjSize);
      Vals.push_back(cast<Constant>(invertPointerM(el, BuilderM, subTypeTree)));
    }

    auto rule = [](ArrayRef<Constant *> Vals) {
      return ConstantVector::get(Vals);
    };

    return applyChainRule(CD->getType(), Vals, BuilderM, rule);
  } else if (isa<ConstantData>(oval) &&
             TT.allFloat(oval, DL, /*anythingIsFloat*/ true)) {
    return Constant::getNullValue(getShadowType(oval->getType()));
  }

  bool shouldNullShadow = isConstantValue(oval);
  if (shouldNullShadow) {
    if (isa<InsertValueInst>(oval) || isa<ExtractValueInst>(oval) ||
        isa<InsertElementInst>(oval) || isa<ExtractElementInst>(oval)) {
      shouldNullShadow = false;
      auto orig = cast<Instruction>(oval);
      if (knownRecomputeHeuristic.count(orig)) {
        if (!knownRecomputeHeuristic[orig]) {
          shouldNullShadow = true;
        }
      }
    }
  }

  // NOTE, this is legal and the correct resolution, however, our activity
  // analysis honeypot no longer exists

  // Nulling the shadow for a constant is only necessary if any of the data
  // could contain a float (e.g. should not be applied to pointers).
  if (shouldNullShadow) {
    size_t size = (DL.getTypeSizeInBits(oval->getType()) + 7) / 8;
    TypeTree NullTT = TT;
    if (auto *OI = dyn_cast<Instruction>(oval))
      if (auto MD = hasMetadata(OI, "enzyme_truetype"))
        NullTT = TypeTree::fromTrueTypeMD(MD, size, DL);
    // The address of a global holds no float, even where nothing here says what
    // it is, as for a string in a struct whose other fields are used.
    bool isAddress =
        isa<Constant>(oval) && isa<GlobalValue>(getBaseObject(oval));
    if (!isAddress && NullTT.anyFloat(oval, DL)) {
      if (NullTT.allFloat(oval, DL, /*anythingIsFloat*/ true))
        return Constant::getNullValue(getShadowType(oval->getType()));
      else {
        if (auto ifound = invertedPointers.find(oval);
            ifound != invertedPointers.end()) {
          return &*ifound->second;
        }
        IRBuilder<> bb(inversionAllocs);
        // The scratch slot lives with the other allocas, so a value defined in
        // a loop does not grow the stack on every iteration.
        auto alloc = bb.CreateAlloca(oval->getType());
        if (auto *OriginalInstruction = dyn_cast<Instruction>(oval)) {
          Instruction *NewInstruction = getNewFromOriginal(OriginalInstruction);
          // The stores use the instruction, so follow it and any PHIs it
          // sits among.
          Instruction *InsertBefore =
              getFirstNonPHIOrPlaceholder(NewInstruction->getNextNode());
          if (InsertBefore)
            bb.SetInsertPoint(InsertBefore);
          else
            bb.SetInsertPoint(NewInstruction->getParent());
        }
        auto AT = ArrayType::get(bb.getInt8Ty(), size);
        bb.CreateStore(getNewFromOriginal(oval), alloc);
        Value *cur = bb.CreatePointerCast(alloc, getUnqual(AT));
        size_t i = 0;
        assert(size > 0);
        for (; i < size;) {
          auto CT2 = NullTT[{(int)i}];
          if (CT2 == BaseType::Pointer) {
            i += DL.getPointerSize(0);
            continue;
          } else if (auto flt = CT2.isFloat()) {
            auto ptr = bb.CreateConstInBoundsGEP2_32(AT, cur, 0, i);
            ptr = bb.CreatePointerCast(ptr, getUnqual(flt));
            bb.CreateStore(Constant::getNullValue(flt), ptr);
            size_t chunk = DL.getTypeSizeInBits(flt) / 8;
            i += chunk;
          } else if (CT2 != BaseType::Integer) {
            auto ptr = bb.CreateConstInBoundsGEP2_32(AT, cur, 0, i);
            bb.CreateStore(Constant::getNullValue(bb.getInt8Ty()), ptr);
            i++;
          } else {
            i++;
          }
        }
        auto res = bb.CreateLoad(oval->getType(), alloc);
        auto rule = [&res]() { return res; };
        auto res2 = applyChainRule(oval->getType(), bb, rule);
        invertedPointers.insert(
            std::make_pair((const Value *)oval, InvertedPointerVH(this, res2)));
        return res2;
      }
    }

    if (isa<ConstantExpr>(oval) || isa<GlobalValue>(oval)) {
      auto rule = [&oval]() { return oval; };
      return applyChainRule(oval->getType(), BuilderM, rule);
    }

    Value *newval = getNewFromOriginal(oval);
    // Several shadows are put together here. In the reverse pass the value has
    // to be made available first.
    if (getWidth() > 1 && reverseBlockToPrimal.count(BuilderM.GetInsertBlock()))
      newval = lookupM(newval, BuilderM);

    auto rule = [&]() { return newval; };

    return applyChainRule(oval->getType(), BuilderM, rule);
  }

  auto M = oldFunc->getParent();
  assert(oval);

  {
    auto ifound = invertedPointers.find(oval);
    if (ifound != invertedPointers.end()) {
      return &*ifound->second;
    }
  }

  if (mode != DerivativeMode::ForwardMode &&
      mode != DerivativeMode::ForwardModeError &&
      mode != DerivativeMode::ForwardModeSplit) {
    // Numbers are differentiated by their adjoint. Their part of a shadow, for
    // example if they are stored beside a pointer, is zero.
    if (TT.allFloat(oval, DL) ||
        ((isa<CallBase>(oval) || isa<Argument>(oval)) &&
         isOnlyFloatingPoint(oval->getType()) && !TR.anyPointer(oval))) {
      return Constant::getNullValue(getShadowType(oval->getType()));
    }
  }

  if (isa<Argument>(oval) && !TT.anyPointer(oval, DL)) {
    return Constant::getNullValue(getShadowType(oval->getType()));
  } else if (isa<Argument>(oval) && cast<Argument>(oval)->hasByValAttr()) {
    IRBuilder<> bb(inversionAllocs);

    Type *subType = nullptr;
    auto attr = cast<Argument>(oval)->getAttribute(Attribute::ByVal);
    subType = attr.getValueAsType();

    auto rule1 = [&]() {
      AllocaInst *antialloca = bb.CreateAlloca(
          subType, cast<PointerType>(oval->getType())->getPointerAddressSpace(),
          nullptr, oval->getName() + "'ipa");

      auto dst_arg =
          bb.CreateBitCast(antialloca, getInt8PtrTy(oval->getContext()));
      auto val_arg = ConstantInt::get(Type::getInt8Ty(oval->getContext()), 0);
      auto len_arg = ConstantInt::get(
          Type::getInt64Ty(oval->getContext()),
          M->getDataLayout().getTypeAllocSizeInBits(subType) / 8);
      auto volatile_arg = ConstantInt::getFalse(oval->getContext());

      Value *args[] = {dst_arg, val_arg, len_arg, volatile_arg};
      Type *tys[] = {dst_arg->getType(), len_arg->getType()};
      bb.CreateCall(getIntrinsicDeclaration(M, Intrinsic::memset, tys), args);

      return antialloca;
    };

    Value *antialloca = applyChainRule(oval->getType(), bb, rule1);

    invertedPointers.insert(std::make_pair(
        (const Value *)oval, InvertedPointerVH(this, antialloca)));

    return antialloca;
  } else if (auto arg = dyn_cast<GlobalAlias>(oval)) {
    Value *aliasTarget = arg->getAliasee();
    return invertPointerM(aliasTarget, BuilderM, TT);
  } else if (auto arg = dyn_cast<GlobalVariable>(oval)) {
    if (!checkShadowLayout(*arg, width, *oldFunc))
      return UndefValue::get(getShadowType(arg->getType()));
    const std::string kind = getShadowKind(*arg, mode, width, runtimeActivity);
    if (!hasMetadata(arg, kind)) {

      if ((kind == "enzyme_shadow" || !holdsFunctions(*arg)) &&
          (mode == DerivativeMode::ReverseModeCombined ||
           mode == DerivativeMode::ForwardMode ||
           mode == DerivativeMode::ForwardModeError) &&
          arg->getType()->getPointerAddressSpace() == 0) {
        auto CT = TR.query(arg)[{-1, -1}];
        // Can only localy replace a global variable if it is
        // known not to contain a pointer, which may be initialized
        // outside of this function to contain other memory which
        // will not have a shadow within the current function.
        if (CT.isKnown() && CT != BaseType::Pointer &&
            !isAddressInInitializer(arg) &&
            !(width == 1 && namedScalarShadow(*arg))) {
          bool seen = false;
          MemoryLocation
#if LLVM_VERSION_MAJOR >= 12
              Loc = MemoryLocation(oval, LocationSize::beforeOrAfterPointer());
#else
              Loc = MemoryLocation(oval, LocationSize::unknown());
#endif
          for (CallInst *CI : originalCalls) {
            if (isa<IntrinsicInst>(CI))
              continue;
            if (!isConstantInstruction(CI)) {
              auto F = getFunctionFromCall(CI);
              if (F && isMemFreeLibMFunction(F->getName())) {
                continue;
              }
              if (llvm::isModOrRefSet(getModRefInfo(*OrigAA, CI, Loc))) {
                seen = true;
                llvm::errs() << " cannot shadow-inline global " << *oval
                             << " due to " << *CI << "\n";
                goto endCheck;
              }
            }
          }
        endCheck:;
          if (!seen) {
            if (width > 1)
              noteShadowUse(*arg, mode, width, *oldFunc);
            IRBuilder<> bb(inversionAllocs);
            Type *allocaTy = arg->getValueType();

            // Other functions may have registered local shadows of arg.
            size_t FirstLocal = Logic.LocalGlobalShadows[arg].size();
            unsigned AllocaLane = 0;
            unsigned InitLane = 0;
            auto rule1 = [&]() {
              AllocaInst *antialloca = bb.CreateAlloca(
                  allocaTy, arg->getType()->getPointerAddressSpace(), nullptr,
                  arg->getName() + "'ipa");
              if (arg->getAlign()) {
                antialloca->setAlignment(*arg->getAlign());
              }
              Logic.LocalGlobalShadows[arg].push_back(
                  {AllocaLane++, getWidth(), mode, antialloca, nullptr});
              return antialloca;
            };

            Value *antialloca = applyChainRule(arg->getType(), bb, rule1);

            invertedPointers.insert(std::make_pair(
                (const Value *)oval, InvertedPointerVH(this, antialloca)));

            auto rule2 = [&](Value *antialloca) {
              auto dst_arg =
                  bb.CreateBitCast(antialloca, getInt8PtrTy(arg->getContext()));
              auto val_arg =
                  ConstantInt::get(Type::getInt8Ty(arg->getContext()), 0);
              auto len_arg =
                  ConstantInt::get(Type::getInt64Ty(arg->getContext()),
                                   M->getDataLayout().getTypeAllocSizeInBits(
                                       arg->getValueType()) /
                                       8);
              auto volatile_arg = ConstantInt::getFalse(oval->getContext());

              Value *args[] = {dst_arg, val_arg, len_arg, volatile_arg};
              Type *tys[] = {dst_arg->getType(), len_arg->getType()};
              auto memset = cast<CallInst>(bb.CreateCall(
                  getIntrinsicDeclaration(M, Intrinsic::memset, tys), args));
              if (arg->getAlign()) {
                memset->addParamAttr(
                    0, Attribute::getWithAlignment(arg->getContext(),
                                                   *arg->getAlign()));
              }
              memset->addParamAttr(0, Attribute::NonNull);
              assert((width > 1 && antialloca->getType() ==
                                       ArrayType::get(arg->getType(), width)) ||
                     antialloca->getType() == arg->getType());
              Logic.LocalGlobalShadows[arg][FirstLocal + InitLane++].Init =
                  memset;
              return antialloca;
            };

            return applyChainRule(arg->getType(), bb, rule2, antialloca);
          }
        }
      }

      SaveAndRestore<bool> ForFunctions(
          runtimeActivity,
          runtimeActivity || comparesAddresses(*arg, runtimeActivity));

      // The shadow made below also takes the place of local ones.
      const bool perMode = hasShadowPerMode(*arg, width);
      auto locals = Logic.LocalGlobalShadows.find(arg);
      if (!perMode && locals != Logic.LocalGlobalShadows.end())
        for (auto &local : locals->second)
          if (local.Width == width && local.Shadow)
            noteShadowUse(*arg, local.Mode, width, *oldFunc);
      noteShadowUse(*arg, mode, width, *oldFunc);

      auto TT = llvm::Triple(newFunc->getParent()->getTargetTriple());
      int SharedAddrSpace = getGPUSharedAddrSpace(TT);
      int AddrSpace = cast<PointerType>(arg->getType())->getAddressSpace();
      if (isGPUArch(TT) && AddrSpace == SharedAddrSpace) {
        llvm::errs() << "warning found shared memory\n";
        Type *type = arg->getValueType();
        // TODO this needs initialization by entry
        auto shadow = new GlobalVariable(
            *arg->getParent(), type, arg->isConstant(), arg->getLinkage(),
            UndefValue::get(type), arg->getName() + "_shadow", arg,
            arg->getThreadLocalMode(), arg->getType()->getAddressSpace(),
            arg->isExternallyInitialized());
        arg->setMetadata("enzyme_shadow",
                         MDTuple::get(shadow->getContext(),
                                      {ConstantAsMetadata::get(shadow)}));
        shadow->setMetadata("enzyme_internalshadowglobal",
                            MDTuple::get(shadow->getContext(), {}));
        shadow->setAlignment(arg->getAlign());
        shadow->setUnnamedAddr(arg->getUnnamedAddr());
        return shadow;
      }

      // A program can name this shadow itself, so there is only one.
      if (getWidth() == 1 &&
          (kind == "enzyme_shadow" || !holdsFunctions(*arg))) {
        auto TTG = TR.query(arg).Lookup(
            DL.getTypeAllocSize(arg->getValueType()).getFixedValue(), DL);
        if (auto shadow =
                getOrCreateCommonGlobalShadow(arg, TTG, [&](Constant *C) {
                  return invertPointerM(C, BuilderM, TTG);
                })) {
          setShadow(*arg, kind, shadow, mode, width, runtimeActivity);
          if (shadow->getMetadata(GeneratedShadow))
            if (auto users = arg->getMetadata("enzyme_shadow_users"))
              shadow->setMetadata(GeneratedShadow, users);
          Logic.replaceLocalGlobalShadows(arg, {shadow}, mode, perMode);
          invertedPointers.insert(std::make_pair(
              (const Value *)oval, InvertedPointerVH(this, shadow)));
          return shadow;
        }
      }

      if (auto shadow = getStdExceptionShadowVTable(
              *arg, {RequestContext(nullptr, &BuilderM), Logic, TLI, TA, mode,
                     runtimeActivity, strongZero, width, AtomicAdd})) {
        if (width == 1)
          return shadow;
        return ConstantArray::get(ArrayType::get(shadow->getType(), width),
                                  SmallVector<Constant *, 2>(width, shadow));
      }

      // Create global variable locally if not externally visible
      //  If a variable is constant, for forward mode it will also
      //  only be read, so invert initializing is fine.
      //  For reverse mode, any floats will be +='d into, but never
      //  read, and any pointers will be used as expected. The never
      //  read means even if two globals for floats, that's fine.
      //  As long as the pointers point to equivalent places (which
      //  they should from the same initialization), it is also ok.
      // Reserve <name>_shadow for width one. A lane must never acquire
      // that name, even if its derivative is generated first. For external
      // floating-point arrays the zero-initialized lanes can be common
      // symbols, including in files that only declare the array.
      bool wide = width > 1 && !arg->hasLocalLinkage() && !arg->isConstant();
      bool common = wide && arg->hasExternalLinkage() &&
                    isFloatingGlobal(*arg) && !arg->isThreadLocal() &&
                    arg->getAddressSpace() == 0 && !arg->hasSection();
      if (arg->hasInternalLinkage() || arg->hasPrivateLinkage() ||
          (arg->hasExternalLinkage() && arg->hasInitializer()) ||
          arg->isConstant() || common) {
        Type *elemTy = arg->getValueType();
        IRBuilder<> B(inversionAllocs);

        SmallVector<Constant *, 1> LaneShadows;
        auto rule = [&]() {
          auto name = (arg->getName() + "_shadow").str();
          if (wide)
            name += "." + getShadowPurpose(mode, width) + "." +
                    std::to_string(LaneShadows.size());
          auto shadow = new GlobalVariable(
              *arg->getParent(), elemTy, hasConstantShadow(*arg, mode, width),
              common ? GlobalValue::CommonLinkage : getShadowLinkage(*arg),
              Constant::getNullValue(elemTy), name, arg,
              arg->getThreadLocalMode(), arg->getType()->getAddressSpace(),
              arg->isExternallyInitialized());
          shadow->setAlignment(arg->getAlign());
          shadow->setUnnamedAddr(arg->getUnnamedAddr());
          LaneShadows.push_back(shadow);
          return shadow;
        };

        Value *shadow = applyChainRule(oval->getType(), BuilderM, rule);
        setShadow(*arg, kind, cast<Constant>(shadow), mode, width,
                  runtimeActivity);
        if (getWidth() != 1) {
          BuilderM.Insert(InsertValueInst::Create(shadow, arg, {0}), "tmp");
        }

        if (!common && arg->hasInitializer()) {
          size_t tsize =
              (DL.getTypeSizeInBits(arg->getInitializer()->getType()) + 7) / 8;
          applyChainRule(
              BuilderM,
              [&](Value *shadow, Value *ip) {
                cast<GlobalVariable>(shadow)->setInitializer(
                    cast<Constant>(ip));
              },
              shadow,
              invertPointerM(arg->getInitializer(), B,
                             TR.query(oval).Lookup(tsize, DL)));
        }

        Logic.replaceLocalGlobalShadows(arg, LaneShadows, mode, perMode);
        invertedPointers.insert(std::make_pair(
            (const Value *)oval, InvertedPointerVH(this, shadow)));
        return shadow;
      }

      std::string s;
      llvm::raw_string_ostream ss(s);
      ss << "cannot compute with global variable that doesn't have marked "
            "shadow global\n";
      ss << *arg << "\n";
      if (Value *res = EmitNoShadowError(ss.str(), *arg,
                                         BuilderM.getCurrentDebugLocation(),
                                         this, BuilderM, "InvertGlobal"))
        return res;
      return UndefValue::get(getShadowType(arg->getType()));
    }
    noteShadowUse(*arg, mode, width, *oldFunc);
    auto md = arg->getMetadata(kind);
    if (!isa<MDTuple>(md)) {
      std::string s;
      llvm::raw_string_ostream ss(s);
      ss << "cannot compute with global variable that doesn't have marked "
            "shadow global as mdtuple\n";
      ss << *arg << "\n";
      ss << " md: " << *md << "\n";
      if (Value *res = EmitNoShadowError(ss.str(), *arg,
                                         BuilderM.getCurrentDebugLocation(),
                                         this, BuilderM, "InvertGlobal"))
        return res;
      return UndefValue::get(getShadowType(arg->getType()));
    }
    auto md2 = cast<MDTuple>(md);
    assert(md2->getNumOperands() == 1);
    auto gvemd = cast<ConstantAsMetadata>(md2->getOperand(0));
    auto cs = cast<Constant>(gvemd->getValue());

    // The lanes of a shadow made here are separate globals.
    if (width > 1 && !isa<ArrayType>(cs->getType())) {
      SmallVector<Constant *, 2> Vals;
      for (unsigned i = 0; i < width; ++i) {

        Constant *idxs[] = {
            ConstantInt::get(Type::getInt32Ty(cs->getContext()), 0),
            ConstantInt::get(Type::getInt32Ty(cs->getContext()), i)};
        Constant *elem = ConstantExpr::getInBoundsGetElementPtr(
            getShadowType(arg->getValueType()), cs, idxs);
        Vals.push_back(elem);
      }

      auto agg = ConstantArray::get(
          cast<ArrayType>(getShadowType(arg->getType())), Vals);

      invertedPointers.insert(
          std::make_pair((const Value *)oval, InvertedPointerVH(this, agg)));
      return agg;
    } else {
      invertedPointers.insert(
          std::make_pair((const Value *)oval, InvertedPointerVH(this, cs)));
      return cs;
    }
  } else if (auto fn = dyn_cast<Function>(oval)) {
    Constant *shadow = GetOrCreateShadowFunction(
        RequestContext(nullptr, &BuilderM), Logic, TLI, TA, fn, mode,
        runtimeActivity, strongZero, width, AtomicAdd);
    if (width > 1) {
      SmallVector<Constant *, 3> arr;
      for (unsigned i = 0; i < width; ++i) {
        arr.push_back(shadow);
      }
      ArrayType *arrTy = ArrayType::get(shadow->getType(), width);
      shadow = ConstantArray::get(arrTy, arr);
    }
    return shadow;
  } else if (auto arg = dyn_cast<CastInst>(oval)) {
    IRBuilder<> bb(getNewFromOriginal(arg));
    Value *invertOp = invertPointerM(arg->getOperand(0), bb, TT);
    Type *shadowTy = arg->getDestTy();

    auto rule = [&](Value *invertOp) {
      return bb.CreateCast(arg->getOpcode(), invertOp, shadowTy,
                           arg->getName() + "'ipc");
    };

    Value *shadow = applyChainRule(shadowTy, bb, rule, invertOp);

    invertedPointers.insert(
        std::make_pair((const Value *)oval, InvertedPointerVH(this, shadow)));
    return shadow;
  } else if (auto arg = dyn_cast<FreezeInst>(oval)) {
    IRBuilder<> bb(getNewFromOriginal(arg));
    Value *invertOp = invertPointerM(arg->getOperand(0), bb, TT);
    Type *shadowTy = arg->getType();

    if (mode == DerivativeMode::ReverseModeCombined ||
        mode == DerivativeMode::ReverseModePrimal ||
        mode == DerivativeMode::ReverseModeGradient) {
      if (TT.allFloat(oval, DL)) {
        return Constant::getNullValue(getShadowType(oval->getType()));
      }
    }
    assert(!arg->getType()->isDoubleTy());

    auto rule = [&](Value *invertOp) {
      return bb.CreateFreeze(invertOp, arg->getName() + "'ipf");
    };

    Value *shadow = applyChainRule(shadowTy, bb, rule, invertOp);

    invertedPointers.insert(
        std::make_pair((const Value *)oval, InvertedPointerVH(this, shadow)));
    return shadow;
  } else if (auto arg = dyn_cast<ConstantExpr>(oval)) {
    IRBuilder<> bb(inversionAllocs);
    if (arg->getOpcode() == Instruction::Add) {
      if (isa<ConstantInt>(arg->getOperand(0))) {
        auto rule = [&arg](Value *ip) {
          Constant *invops[2] = {arg->getOperand(0), cast<Constant>(ip)};
          return arg->getWithOperands(invops);
        };
        auto ip = invertPointerM(arg->getOperand(1), bb, TT);
        return applyChainRule(arg->getType(), bb, rule, ip);
      }
      if (isa<ConstantInt>(arg->getOperand(1))) {
        auto rule = [&arg](Value *ip) {
          Constant *invops[2] = {cast<Constant>(ip), arg->getOperand(1)};
          return arg->getWithOperands(invops);
        };
        auto ip = invertPointerM(arg->getOperand(0), bb, TT);
        return applyChainRule(arg->getType(), bb, rule, ip);
      }
    }
    auto ip = invertPointerM(arg->getOperand(0), bb, TT);

    if (arg->isCast()) {
#if LLVM_VERSION_MAJOR < 17
      if (auto PT = dyn_cast<PointerType>(arg->getType())) {
        if (isConstantValue(arg->getOperand(0)) &&
            PT->getPointerElementType()->isFunctionTy()) {
          goto end;
        }
      }
#endif
      if (isa<Constant>(ip)) {
        auto rule = [&arg](Value *ip) {
          return ConstantExpr::getCast(arg->getOpcode(), cast<Constant>(ip),
                                       arg->getType());
        };

        return applyChainRule(arg->getType(), bb, rule, ip);

      } else {
        auto rule = [&](Value *ip) {
          return bb.CreateCast((Instruction::CastOps)arg->getOpcode(), ip,
                               arg->getType(), arg->getName() + "'ipc");
        };

        Value *shadow = applyChainRule(arg->getType(), bb, rule, ip);

        invertedPointers.insert(std::make_pair(
            (const Value *)oval, InvertedPointerVH(this, shadow)));

        return shadow;
      }
    } else if (arg->getOpcode() == Instruction::GetElementPtr) {
      if (isa<Constant>(ip)) {
        // ip holds one shadow per lane at width > 1 (an array constant)
        auto rule = [&arg](Value *ip) {
          SmallVector<Constant *, 8> NewOps;
          for (unsigned i = 0, e = arg->getNumOperands(); i != e; ++i)
            NewOps.push_back(i == 0 ? cast<Constant>(ip) : arg->getOperand(i));
          return cast<Value>(arg->getWithOperands(NewOps));
        };

        return applyChainRule(arg->getType(), bb, rule, ip);
      } else {
        SmallVector<Value *, 4> invertargs;
        for (unsigned i = 0; i < arg->getNumOperands() - 1; ++i) {
          Value *b = getNewFromOriginal(arg->getOperand(1 + i));
          invertargs.push_back(b);
        }

        auto rule = [&bb, &arg, &invertargs](Value *ip) {
          // TODO mark this the same inbounds as the original
          return bb.CreateGEP(cast<GEPOperator>(arg)->getSourceElementType(),
                              ip, invertargs, arg->getName() + "'ipg");
        };

        Value *shadow = applyChainRule(arg->getType(), bb, rule, ip);

        invertedPointers.insert(std::make_pair(
            (const Value *)oval, InvertedPointerVH(this, shadow)));
        return shadow;
      }
    } else {
      llvm::errs() << *arg << "\n";
      assert(0 && "unhandled");
    }
    goto end;
  } else if (auto arg = dyn_cast<ExtractValueInst>(oval)) {
    auto newi = getNewFromOriginal(arg);
    IRBuilder<> bb(newi->getNextNode());

    // The type tree of the aggregate has an entry per field, so only build it
    // if the shadow of the aggregate is not already known.
    Value *ip = existingShadowOfActive(*this, arg->getAggregateOperand());
    if (!ip) {
      auto AggTy = arg->getAggregateOperand()->getType();
      unsigned Off =
          (unsigned)getAggregateElementOffset(DL, AggTy, arg->getIndices());
      auto ObjSize = (DL.getTypeSizeInBits(arg->getType()) + 7) / 8;
      auto AggSize = (DL.getTypeSizeInBits(AggTy) + 7) / 8;

      if (auto MD = hasMetadata(arg, "enzyme_truetype"))
        TT = TypeTree::fromTrueTypeMD(MD, ObjSize, DL);

      TypeTree agg_look = TR.query(arg->getAggregateOperand());
      if (TT.isKnown()) {
        agg_look = agg_look.Clear(Off, Off + ObjSize, AggSize);
      }
      agg_look |= TT.ShiftIndices(DL, 0, ObjSize, Off);
      agg_look.CanonicalizeInPlace(AggSize, DL);

      ip = invertPointerM(arg->getOperand(0), bb, agg_look);
    }

    // If a call returns only a shadow, that shadow is registered as the call's
    // new value, too, and is still no value of `arg`.
    bool isConstant = isConstantValue(arg->getOperand(0));
    auto rule = [&bb, &arg, &newi, isConstant,
                 this](Value *ip) -> llvm::Value * {
      if (isConstant && ip == getNewFromOriginal(arg->getOperand(0)))
        return newi;
      return bb.CreateExtractValue(ip, arg->getIndices(),
                                   arg->getName() + "'ipev");
    };

    Value *shadow = applyChainRule(arg->getType(), bb, rule, ip);

    invertedPointers.insert(
        std::make_pair((const Value *)oval, InvertedPointerVH(this, shadow)));
    return shadow;
  } else if (auto arg = dyn_cast<InsertValueInst>(oval)) {
    IRBuilder<> bb(getNewFromOriginal(arg));
    Value *ivops[2] = {nullptr, nullptr};

    auto AggTy = arg->getAggregateOperand()->getType();
    auto InsertedTy = arg->getInsertedValueOperand()->getType();
    unsigned Off =
        (unsigned)getAggregateElementOffset(DL, AggTy, arg->getIndices());
    auto ObjSize = (DL.getTypeSizeInBits(InsertedTy) + 7) / 8;

    for (int i = 0; i < 2; i++) {
      auto op = arg->getOperand(i);
      TypeTree subTT;
      if (i == 0) {
        subTT = TT;
      } else {
        subTT = TT.ShiftIndices(DL, Off, ObjSize, 0);
        if (auto MD = hasMetadata(arg, "enzyme_truetype")) {
          auto TrueTT =
              TypeTree::fromTrueTypeMD(MD, ObjSize, DL, Off, /*Slice*/ true);
          for (auto &pair : TrueTT.getMapping())
            subTT.insert(pair.first, pair.second);
        }
        subTT.CanonicalizeInPlace(ObjSize, DL);
      }

      if (!runtimeActivity && !isa<InsertValueInst>(op)) {
        if (isConstantValue(op)) {
          if (subTT.anyPointer(op, DL) &&
              subTT[{-1, -1}] != BaseType::Integer) {
            if (!allNullOrUndef(op, DL, subTT)) {
              std::string str = mismatchedActivityMessage(*arg, *op);
              if (CustomErrorHandler) {
                LLVMBuilderRef BR = startCallbackBuilder(bb);
                ivops[i] = unwrap(CustomErrorHandler(
                    str.c_str(), wrap(arg), ErrorType::MixedActivityError, this,
                    wrap(op), BR));
                finishCallbackBuilder(BR, bb);
              } else
                mixedActivity(*arg, op, str);
            }
          }
        }
      }
      if (!ivops[i]) {
        ivops[i] = invertPointerM(op, bb, subTT);
      }
    }

    auto rule = [&bb, &arg](Value *ip0, Value *ip1) {
      return bb.CreateInsertValue(ip0, ip1, arg->getIndices(),
                                  arg->getName() + "'ipiv");
    };

    Value *shadow =
        applyChainRule(arg->getType(), bb, rule, ivops[0], ivops[1]);

    invertedPointers.insert(
        std::make_pair((const Value *)oval, InvertedPointerVH(this, shadow)));
    return shadow;
  } else if (auto arg = dyn_cast<ExtractElementInst>(oval)) {
    IRBuilder<> bb(getNewFromOriginal(arg));
    auto VecTy = arg->getVectorOperand()->getType();
    auto ElTy = cast<VectorType>(VecTy)->getElementType();
    auto ObjSize = (DL.getTypeSizeInBits(ElTy) + 7) / 8;
    auto VecSize = (DL.getTypeSizeInBits(VecTy) + 7) / 8;

    TypeTree vec_look = TR.query(arg->getVectorOperand());
    if (auto CI = dyn_cast<ConstantInt>(arg->getIndexOperand())) {
      unsigned Off = (CI->getZExtValue() * DL.getTypeSizeInBits(ElTy)) / 8;
      if (TT.isKnown()) {
        vec_look = vec_look.Clear(Off, Off + ObjSize, VecSize);
        vec_look |= TT.ShiftIndices(DL, 0, ObjSize, Off);
        vec_look.CanonicalizeInPlace(VecSize, DL);
      }
    }

    auto ip = invertPointerM(arg->getVectorOperand(), bb, vec_look);

    auto rule = [&](Value *ip) {
      return bb.CreateExtractElement(ip,
                                     getNewFromOriginal(arg->getIndexOperand()),
                                     arg->getName() + "'ipee");
      ;
    };

    Value *shadow = applyChainRule(arg->getType(), bb, rule, ip);

    invertedPointers.insert(
        std::make_pair((const Value *)oval, InvertedPointerVH(this, shadow)));
    return shadow;
  } else if (auto arg = dyn_cast<InsertElementInst>(oval)) {
    IRBuilder<> bb(getNewFromOriginal(arg));
    Value *op0 = arg->getOperand(0);
    Value *op1 = arg->getOperand(1);
    Value *op2 = arg->getOperand(2);
    auto VecTy = op0->getType();
    auto ElTy = cast<VectorType>(VecTy)->getElementType();
    auto ObjSize = (DL.getTypeSizeInBits(ElTy) + 7) / 8;
    TypeTree subTT1 = TT;
    if (auto CI = dyn_cast<ConstantInt>(op2)) {
      unsigned Off = (CI->getZExtValue() * DL.getTypeSizeInBits(ElTy)) / 8;
      subTT1 = TT.ShiftIndices(DL, Off, ObjSize, 0);
      subTT1.CanonicalizeInPlace(ObjSize, DL);
    }
    auto ip0 = invertPointerM(op0, bb, TT);
    auto ip1 = invertPointerM(op1, bb, subTT1);

    auto rule = [&](Value *ip0, Value *ip1) {
      return bb.CreateInsertElement(ip0, ip1, getNewFromOriginal(op2),
                                    arg->getName() + "'ipie");
    };

    Value *shadow = applyChainRule(arg->getType(), bb, rule, ip0, ip1);

    invertedPointers.insert(
        std::make_pair((const Value *)oval, InvertedPointerVH(this, shadow)));
    return shadow;
  } else if (auto arg = dyn_cast<ShuffleVectorInst>(oval)) {
    IRBuilder<> bb(getNewFromOriginal(arg));
    Value *op0 = arg->getOperand(0);
    Value *op1 = arg->getOperand(1);
    auto ip0 = invertPointerM(op0, bb, TT);
    auto ip1 = invertPointerM(op1, bb, TT);

    auto rule = [&bb, &arg](Value *ip0, Value *ip1) {
      return bb.CreateShuffleVector(ip0, ip1, arg->getShuffleMaskForBitcode(),
                                    arg->getName() + "'ipsv");
    };

    Value *shadow = applyChainRule(arg->getType(), bb, rule, ip0, ip1);

    invertedPointers.insert(
        std::make_pair((const Value *)oval, InvertedPointerVH(this, shadow)));
    return shadow;
  } else if (auto arg = dyn_cast<SelectInst>(oval)) {
    IRBuilder<> bb(getNewFromOriginal(arg));
    bb.setFastMathFlags(getFast());

    Value *itval = nullptr;
    {
      auto tval = arg->getTrueValue();
      if (!runtimeActivity && TT.anyPointer(tval, DL) &&
          !isa<UndefValue>(tval) && !isa<ConstantPointerNull>(tval) &&
          !isa<ConstantAggregateZero>(tval) && isConstantValue(tval)) {
        std::string str = mismatchedActivityMessage(*arg, *tval);
        if (CustomErrorHandler) {
          LLVMBuilderRef BR = startCallbackBuilder(bb);
          itval = unwrap(CustomErrorHandler(str.c_str(), wrap(arg),
                                            ErrorType::MixedActivityError, this,
                                            wrap(tval), BR));
          finishCallbackBuilder(BR, bb);
        } else
          mixedActivity(*arg, tval, str);
      }
      if (!itval) {
        itval = invertPointerM(tval, bb, TT);
      }
    }
    Value *ifval = nullptr;
    {
      auto fval = arg->getFalseValue();
      if (!runtimeActivity && TT.anyPointer(fval, DL) &&
          !isa<UndefValue>(fval) && !isa<ConstantPointerNull>(fval) &&
          !isa<ConstantAggregateZero>(fval) && isConstantValue(fval)) {
        std::string str = mismatchedActivityMessage(*arg, *fval);
        if (CustomErrorHandler) {
          LLVMBuilderRef BR = startCallbackBuilder(bb);
          ifval = unwrap(CustomErrorHandler(str.c_str(), wrap(arg),
                                            ErrorType::MixedActivityError, this,
                                            wrap(fval), BR));
          finishCallbackBuilder(BR, bb);
        } else
          mixedActivity(*arg, fval, str);
      }
      if (!ifval) {
        ifval = invertPointerM(fval, bb, TT);
      }
    }

    Value *shadow = applyChainRule(
        arg->getType(), bb,
        [&](Value *tv, Value *fv) {
          return bb.CreateSelect(getNewFromOriginal(arg->getCondition()), tv,
                                 fv, arg->getName() + "'ipse");
        },
        itval, ifval);
    invertedPointers.insert(
        std::make_pair((const Value *)oval, InvertedPointerVH(this, shadow)));
    return shadow;
  } else if (auto arg = dyn_cast<LoadInst>(oval)) {
    IRBuilder<> bb(getNewFromOriginal(arg));
    Value *op0 = arg->getOperand(0);
    Value *ip = invertPointerM(op0, bb);

    SmallVector<Metadata *, 1> prevScopes;
    if (auto prev = arg->getMetadata(LLVMContext::MD_alias_scope)) {
      for (auto &M : cast<MDNode>(prev)->operands()) {
        prevScopes.push_back(M);
      }
    }
    SmallVector<Metadata *, 1> prevNoAlias;
    if (auto prev = arg->getMetadata(LLVMContext::MD_noalias)) {
      for (auto &M : cast<MDNode>(prev)->operands()) {
        prevNoAlias.push_back(M);
      }
    }
    size_t idx = 0;
    auto rule = [&](Value *ip) {
      auto li = bb.CreateLoad(arg->getType(), ip, arg->getName() + "'ipl");
      llvm::SmallVector<unsigned int, 9> ToCopy2(MD_ToCopy);
      li->copyMetadata(*arg, ToCopy2);
      li->copyIRFlags(arg);

      SmallVector<Metadata *, 1> scopeMD = {getDerivativeAliasScope(op0, idx)};
      for (auto M : prevScopes)
        scopeMD.push_back(M);
      auto scope = MDNode::get(li->getContext(), scopeMD);
      li->setMetadata(LLVMContext::MD_alias_scope, scope);

      SmallVector<Metadata *, 1> MDs;
      for (ssize_t j = -1; j < getWidth(); j++) {
        if (j != (ssize_t)idx)
          MDs.push_back(getDerivativeAliasScope(op0, j));
      }
      for (auto M : prevNoAlias)
        MDs.push_back(M);
      if (MDs.size()) {
        auto noscope = MDNode::get(li->getContext(), MDs);
        li->setMetadata(LLVMContext::MD_noalias, noscope);
      }

      li->setAlignment(arg->getAlign());
      li->setDebugLoc(getNewFromOriginal(arg->getDebugLoc()));
      li->setVolatile(arg->isVolatile());
      li->setOrdering(arg->getOrdering());
      li->setSyncScopeID(arg->getSyncScopeID());
      if (getWidth() > 1)
        shadowElements[li] = arg;
      idx++;
      return li;
    };

    Value *li = applyChainRule(arg->getType(), bb, rule, ip);

    invertedPointers.insert(
        std::make_pair((const Value *)oval, InvertedPointerVH(this, li)));
    return li;

  } else if (auto arg = dyn_cast<BinaryOperator>(oval)) {
    if (mode == DerivativeMode::ReverseModePrimal ||
        mode == DerivativeMode::ReverseModeCombined ||
        mode == DerivativeMode::ReverseModeGradient) {
      if (TT.allFloat(arg, DL)) {
        return Constant::getNullValue(getShadowType(arg->getType()));
      }
    }

    // A number whose bits are part of an integer that may hold a pointer. There
    // is no shadow for it, and its derivative would be lost.
    if (!arg->getType()->isIntOrIntVectorTy())
      goto end;
    IRBuilder<> bb(getNewFromOriginal(arg));
    Value *val0 = nullptr;
    Value *val1 = nullptr;

    val0 = invertPointerM(arg->getOperand(0), bb, TT);
    val1 = invertPointerM(arg->getOperand(1), bb, TT);
    assert(val0->getType() == val1->getType());

    auto rule = [&bb, &arg](Value *val0, Value *val1) {
      auto li = bb.CreateBinOp(arg->getOpcode(), val0, val1, arg->getName());
      if (auto BI = dyn_cast<BinaryOperator>(li))
        BI->copyIRFlags(arg);
      return li;
    };

    Value *li = applyChainRule(arg->getType(), bb, rule, val0, val1);

    invertedPointers.insert(
        std::make_pair((const Value *)oval, InvertedPointerVH(this, li)));
    return li;
  } else if (auto arg = dyn_cast<GetElementPtrInst>(oval)) {
    IRBuilder<> bb(getNewFromOriginal(arg));
    SmallVector<Value *, 4> invertargs;
    for (unsigned i = 0; i < arg->getNumIndices(); ++i) {
      Value *b = getNewFromOriginal(arg->getOperand(1 + i));
      invertargs.push_back(b);
    }
    Value *ip = invertPointerM(arg->getPointerOperand(), bb);

    auto rule = [&](Value *ip) {
      auto shadow = bb.CreateGEP(arg->getSourceElementType(), ip, invertargs,
                                 arg->getName() + "'ipg");

      if (auto gep = dyn_cast<GetElementPtrInst>(shadow))
        gep->setIsInBounds(arg->isInBounds());

      return shadow;
    };

    Value *shadow = applyChainRule(arg->getType(), bb, rule, ip);

    invertedPointers.insert(
        std::make_pair((const Value *)oval, InvertedPointerVH(this, shadow)));
    return shadow;
  } else if (auto inst = dyn_cast<AllocaInst>(oval)) {
    IRBuilder<> bb(getNewFromOriginal(inst));
    Value *asize = getNewFromOriginal(inst->getArraySize());

    auto rule1 = [&]() {
      AllocaInst *antialloca = bb.CreateAlloca(
          inst->getAllocatedType(), inst->getType()->getPointerAddressSpace(),
          asize, inst->getName() + "'ipa");
      antialloca->setAlignment(inst->getAlign());
      return antialloca;
    };

    Value *antialloca = applyChainRule(oval->getType(), bb, rule1);

    invertedPointers.insert(std::make_pair(
        (const Value *)oval, InvertedPointerVH(this, antialloca)));

    if (auto ci = dyn_cast<ConstantInt>(asize)) {
      if (ci->isOne()) {

        auto rule = [&](Value *antialloca) {
          StoreInst *st = bb.CreateStore(
              Constant::getNullValue(inst->getAllocatedType()), antialloca);
          cast<StoreInst>(st)->setAlignment(inst->getAlign());
        };

        applyChainRule(bb, rule, antialloca);

        return antialloca;
      } else {
        // TODO handle alloca of size > 1
      }
    }

    auto rule2 = [&](Value *antialloca) {
      auto dst_arg =
          bb.CreateBitCast(antialloca, getInt8PtrTy(oval->getContext()));
      auto val_arg = ConstantInt::get(Type::getInt8Ty(oval->getContext()), 0);
      auto len_arg = bb.CreateMul(
          bb.CreateZExtOrTrunc(asize, Type::getInt64Ty(oval->getContext())),
          ConstantInt::get(Type::getInt64Ty(oval->getContext()),
                           M->getDataLayout().getTypeAllocSizeInBits(
                               inst->getAllocatedType()) /
                               8),
          "", true, true);
      auto volatile_arg = ConstantInt::getFalse(oval->getContext());

      Value *args[] = {dst_arg, val_arg, len_arg, volatile_arg};
      Type *tys[] = {dst_arg->getType(), len_arg->getType()};
      auto memset = cast<CallInst>(bb.CreateCall(
          getIntrinsicDeclaration(M, Intrinsic::memset, tys), args));
      memset->addParamAttr(
          0, Attribute::getWithAlignment(inst->getContext(), inst->getAlign()));
      memset->addParamAttr(0, Attribute::NonNull);
    };

    applyChainRule(bb, rule2, antialloca);

    return antialloca;
  } else if (auto II = dyn_cast<IntrinsicInst>(oval)) {
    if (isIntelSubscriptIntrinsic(*II)) {
      IRBuilder<> bb(getNewFromOriginal(II));

      const std::array<size_t, 4> idxArgsIndices{{0, 1, 2, 4}};
      const size_t ptrArgIndex = 3;

      SmallVector<Value *, 5> invertArgs(5);
      for (auto i : idxArgsIndices) {
        Value *idx = getNewFromOriginal(II->getOperand(i));
        invertArgs[i] = idx;
      }
      Value *invertPtrArg = invertPointerM(II->getOperand(ptrArgIndex), bb);
      invertArgs[ptrArgIndex] = invertPtrArg;

      auto rule = [&](Value *ip) {
        auto shadow = bb.CreateCall(II->getCalledFunction(), invertArgs);
        assert(isa<CallInst>(shadow));
#if LLVM_VERSION_MAJOR >= 13
        auto CI = cast<CallInst>(shadow);
        // Must copy the elementtype attribute as it is needed by the intrinsic
        CI->addParamAttr(
            ptrArgIndex,
            II->getParamAttr(ptrArgIndex, Attribute::AttrKind::ElementType));
#endif
        return shadow;
      };

      Value *shadow = applyChainRule(II->getType(), bb, rule, invertPtrArg);

      invertedPointers.insert(
          std::make_pair((const Value *)oval, InvertedPointerVH(this, shadow)));
      return shadow;
    }

    IRBuilder<> bb(getNewFromOriginal(II));
    bb.setFastMathFlags(getFast());
    switch (II->getIntrinsicID()) {
    default:
      goto end;
#if LLVM_VERSION_MAJOR >= 16
    // The address of a thread-local global is the address of the shadow
    // thread-local global, which keeps the same TLS mode.
    case Intrinsic::threadlocal_address: {
      Value *globalShadow = invertPointerM(II->getArgOperand(0), bb);
      Value *shadow = applyChainRule(
          II->getType(), bb,
          [&](Value *shadowGlobal) -> Value * {
            // A shadow materialized as a local allocation rather than a
            // thread-local global is already the per-thread storage.
            auto *shadowGlobalValue = dyn_cast<GlobalValue>(shadowGlobal);
            if (!shadowGlobalValue || !shadowGlobalValue->isThreadLocal())
              return shadowGlobal;
            return bb.CreateCall(II->getCalledFunction(), shadowGlobal);
          },
          globalShadow);
      invertedPointers.insert(
          std::make_pair((const Value *)oval, InvertedPointerVH(this, shadow)));
      return shadow;
    }
#endif
#if LLVM_VERSION_MAJOR < 20
    case Intrinsic::nvvm_ldg_global_i:
    case Intrinsic::nvvm_ldg_global_p:
    case Intrinsic::nvvm_ldg_global_f:
#endif
    case Intrinsic::nvvm_ldu_global_i:
    case Intrinsic::nvvm_ldu_global_p:
    case Intrinsic::nvvm_ldu_global_f: {
      return applyChainRule(
          II->getType(), bb,
          [&](Value *ptr) {
            Value *args[] = {ptr, getNewFromOriginal(II->getArgOperand(1))};
            auto li = bb.CreateCall(II->getCalledFunction(), args);
            llvm::SmallVector<unsigned int, 9> ToCopy2(MD_ToCopy);
            ToCopy2.push_back(LLVMContext::MD_noalias);
            li->copyMetadata(*II, ToCopy2);
            li->setDebugLoc(getNewFromOriginal(II->getDebugLoc()));
            return li;
          },
          invertPointerM(II->getArgOperand(0), bb));
    case Intrinsic::masked_load: {
      auto invDefault = invertPointerM(II->getArgOperand(3), bb, TT);
      auto invPtr = invertPointerM(II->getArgOperand(0), bb);
      return applyChainRule(
          II->getType(), bb,
          [&](Value *ptr, Value *defaultV) {
            Value *args[] = {ptr, getNewFromOriginal(II->getArgOperand(1)),
                             getNewFromOriginal(II->getArgOperand(2)),
                             defaultV};
            llvm::SmallVector<unsigned int, 9> ToCopy2(MD_ToCopy);
            ToCopy2.push_back(LLVMContext::MD_noalias);
            auto li = bb.CreateCall(II->getCalledFunction(), args);
            li->copyMetadata(*II, ToCopy2);
            li->setDebugLoc(getNewFromOriginal(II->getDebugLoc()));
            return li;
          },
          invPtr, invDefault);
    }
    }
    }
  } else if (auto phi = dyn_cast<PHINode>(oval)) {

    if (phi->getNumIncomingValues() == 0) {
      dumpMap(invertedPointers);
      assert(0 && "illegal iv of phi");
    }
    std::map<Value *, std::set<BasicBlock *>> mapped;
    for (unsigned int i = 0; i < phi->getNumIncomingValues(); ++i) {
      mapped[phi->getIncomingValue(i)].insert(phi->getIncomingBlock(i));
    }

    if (false && mapped.size() == 1) {
      return invertPointerM(phi->getIncomingValue(0), BuilderM, TT);
    }
#if 0
     else if (false && mapped.size() == 2) {
         IRBuilder <> bb(phi);
         auto which = bb.CreatePHI(Type::getInt1Ty(phi->getContext()), phi->getNumIncomingValues());
         //TODO this is not recursive

         int cnt = 0;
         Value* vals[2];
         for(auto v : mapped) {
            assert( cnt <= 1 );
            vals[cnt] = v.first;
            for (auto b : v.second) {
                which->addIncoming(ConstantInt::get(which->getType(), cnt), b);
            }
            ++cnt;
         }
         auto inv0 = invertPointerM(vals[0], BuilderM, TT);
         auto inv1 = invertPointerM(vals[1], BuilderM, TT);
         auto result = BuilderM.CreateSelect(which, inv1, inv0);
         return result;
     }
#endif

    else {
      auto NewV = getNewFromOriginal(phi);
      IRBuilder<> bb(NewV);
      bb.setFastMathFlags(getFast());
      // Note if the original phi node get's scev'd in NewF, it may
      // no longer be a phi and we need a new place to insert this phi
      // Note that if scev'd this can still be a phi with 0 incoming indicating
      // an unnecessary value to be replaced
      // TODO consider allowing the inverted pointer to become a scev
      if (!isa<PHINode>(NewV) ||
          cast<PHINode>(NewV)->getNumIncomingValues() == 0) {
        bb.SetInsertPoint(bb.GetInsertBlock(), bb.GetInsertBlock()->begin());
      }

      if (EnzymeVectorSplitPhi && width > 1) {
        IRBuilder<> postPhi(getFirstNonPHIOrPlaceholder(NewV->getParent()));
        Type *shadowTy = getShadowType(phi->getType());
        PHINode *tmp = bb.CreatePHI(shadowTy, phi->getNumIncomingValues());

        invertedPointers.insert(
            std::make_pair((const Value *)oval, InvertedPointerVH(this, tmp)));

        Type *wrappedType = ArrayType::get(phi->getType(), width);
        Value *res = UndefValue::get(wrappedType);

        SmallVector<Value *, 1> invertedVals;
        for (unsigned int j = 0; j < phi->getNumIncomingValues(); ++j) {
          IRBuilder<> pre(
              cast<BasicBlock>(getNewFromOriginal(phi->getIncomingBlock(j)))
                  ->getTerminator());
          Value *preval = phi->getIncomingValue(j);

          Value *val = nullptr;
          if (!runtimeActivity && TT.anyPointer(preval, DL) &&
              !isa<UndefValue>(preval) && !isa<ConstantPointerNull>(preval) &&
              isConstantValue(preval)) {
            std::string str = mismatchedActivityMessage(*phi, *preval);
            if (CustomErrorHandler) {
              LLVMBuilderRef BR = startCallbackBuilder(pre);
              val = unwrap(CustomErrorHandler(str.c_str(), wrap(phi),
                                              ErrorType::MixedActivityError,
                                              this, wrap(preval), BR));
              finishCallbackBuilder(BR, pre);
            } else
              mixedActivity(*phi, preval, str);
          }
          if (!val) {
            val = invertPointerM(preval, pre, TT);
          }
          invertedVals.push_back(val);
        }

        for (unsigned int i = 0; i < getWidth(); ++i) {
          PHINode *which =
              bb.CreatePHI(phi->getType(), phi->getNumIncomingValues());
          which->setDebugLoc(getNewFromOriginal(phi->getDebugLoc()));
          shadowElements[which] = phi;

          // Avoid re-extracting from the same value, since multiple
          // entries to the same phi from the same block must have the
          // same value;
          DenseMap<BasicBlock *, Value *> samePHI;
          for (unsigned int j = 0; j < phi->getNumIncomingValues(); ++j) {
            IRBuilder<> pre(
                cast<BasicBlock>(getNewFromOriginal(phi->getIncomingBlock(j)))
                    ->getTerminator());
            Value *val = invertedVals[j];
            Value *extracted_diff;
            auto found = samePHI.find(phi->getIncomingBlock(j));
            if (found == samePHI.end()) {
              extracted_diff = extractMeta(pre, val, i);
              samePHI[phi->getIncomingBlock(j)] = extracted_diff;
            } else {
              extracted_diff = found->second;
            }
            which->addIncoming(
                extracted_diff,
                cast<BasicBlock>(getNewFromOriginal(phi->getIncomingBlock(j))));
          }

          res = postPhi.CreateInsertValue(res, which, {i});
        }
        invertedPointers.erase((const Value *)oval);
        replaceAWithB(tmp, res);
        erase(tmp);

        invertedPointers.insert(
            std::make_pair((const Value *)oval, InvertedPointerVH(this, res)));

        return res;
      } else {
        Type *shadowTy = getShadowType(phi->getType());
        PHINode *which = bb.CreatePHI(shadowTy, phi->getNumIncomingValues());
        which->setDebugLoc(getNewFromOriginal(phi->getDebugLoc()));

        invertedPointers.insert(std::make_pair((const Value *)oval,
                                               InvertedPointerVH(this, which)));

        for (unsigned int i = 0; i < phi->getNumIncomingValues(); ++i) {
          IRBuilder<> pre(
              cast<BasicBlock>(getNewFromOriginal(phi->getIncomingBlock(i)))
                  ->getTerminator());

          Value *preval = phi->getIncomingValue(i);

          Value *val = nullptr;
          if (!runtimeActivity && TT.anyPointer(preval, DL) &&
              !isa<UndefValue>(preval) && !isa<ConstantPointerNull>(preval) &&
              isConstantValue(preval)) {
            std::string str = mismatchedActivityMessage(*phi, *preval);
            if (CustomErrorHandler) {
              LLVMBuilderRef BR = startCallbackBuilder(pre);
              val = unwrap(CustomErrorHandler(str.c_str(), wrap(phi),
                                              ErrorType::MixedActivityError,
                                              this, wrap(preval), BR));
              finishCallbackBuilder(BR, pre);
            } else
              mixedActivity(*phi, preval, str);
          }
          if (!val) {
            val = invertPointerM(preval, pre, TT);
          }

          which->addIncoming(val, cast<BasicBlock>(getNewFromOriginal(
                                      phi->getIncomingBlock(i))));
        }
        return which;
      }
    }
  } else if (auto CB = dyn_cast<CallBase>(oval)) {
    auto funcName = getFuncNameFromCall(CB);
    if (funcName == "julia.gc_loaded") {
      IRBuilder<> bb(getNewFromOriginal(CB));
      bb.setFastMathFlags(getFast());
      Value *ptr0shadow = invertPointerM(CB->getArgOperand(0), bb);
      Value *ptr1shadow = invertPointerM(CB->getArgOperand(1), bb);
      Value *res = applyChainRule(
          CB->getType(), bb,
          [&](Value *v1, Value *v2) -> Value * {
            Value *args[2] = {v1, v2};
            return bb.CreateCall(CB->getCalledFunction(), args);
          },
          ptr0shadow, ptr1shadow);

      assert(invertedPointers.find(oval) == invertedPointers.end());

      invertedPointers.insert(
          std::make_pair((const Value *)oval, InvertedPointerVH(this, res)));

      return res;
    }
  } else if (auto FPMO = dyn_cast<FPMathOperator>(oval)) {
    if (FPMO->getOpcode() == Instruction::FNeg) {
      if (mode == DerivativeMode::ReverseModePrimal ||
          mode == DerivativeMode::ReverseModeCombined ||
          mode == DerivativeMode::ReverseModeGradient) {
        if (TT.allFloat(FPMO, DL)) {
          return Constant::getNullValue(getShadowType(FPMO->getType()));
        }
      }
    }
  }

end:;
  assert(BuilderM.GetInsertBlock());
  assert(BuilderM.GetInsertBlock()->getParent());
  assert(oval);

  if (isa<CallBase>(oval) && TT.allFloat(oval, DL)) {
    return Constant::getNullValue(getShadowType(oval->getType()));
  }

  std::string str;
  raw_string_ostream ss(str);
  ss << "cannot find shadow for " << *oval;
  DebugLoc loc = BuilderM.getCurrentDebugLocation();
  if (auto *inst = dyn_cast<Instruction>(oval))
    if (inst->getDebugLoc())
      loc = inst->getDebugLoc();
  if (Value *iv = EmitNoShadowError(ss.str(), *oval, loc, this, BuilderM)) {
    invertedPointers.insert(
        std::make_pair((const Value *)oval, InvertedPointerVH(this, iv)));
    return iv;
  }

  Type *shadowTy = getShadowType(oval->getType());
  Value *fallback = shadowTy->isTokenTy()
                        ? static_cast<Value *>(UndefValue::get(shadowTy))
                        : Constant::getNullValue(shadowTy);
  if (!EnzymeRuntimeError)
    invertedPointers.insert(
        std::make_pair((const Value *)oval, InvertedPointerVH(this, fallback)));
  return fallback;
}

/// Whether an access through ar2 can stand in for an access through ar1 at the
/// same iteration, for add recurrences with the same start, step and trip
/// count. This holds within one loop. For two different loops it needs:
/// - neither loop to contain the other: in the inner loop the outer recurrence
///   stays fixed while the inner one moves (x[i] and x[j] in `for i, for j`);
/// - every loop around ar2's loop to contain ar1's loop, so that the outer
///   iterations at which ar2 was evaluated are the current ones at ar1.
/// Matching the iterations of the two loops themselves is up to the caller.
static bool addRecsCorrespond(const SCEVAddRecExpr *ar1,
                              const SCEVAddRecExpr *ar2) {
  const Loop *L1 = ar1->getLoop();
  const Loop *L2 = ar2->getLoop();
  if (L1 == L2)
    return true;
  if (L1->contains(L2) || L2->contains(L1))
    return false;
  const Loop *Parent2 = L2->getParentLoop();
  return !Parent2 || Parent2->contains(L1);
}

GradientUtils::LoopEntryRecompute GradientUtils::mergeRecomputesAtLoopEntry(
    PHINode *phi, const BasicBlock *origExit, IRBuilder<> &BuilderM,
    unsigned depth) {
  if (!EnzymeReverseLoopEntryMerges)
    return LoopEntryRecompute::No;
  // A loop-carried phi depends on the iteration it is read for. legalRecompute
  // below refuses one that reads the last value of a finished loop.
  BasicBlock *parent = phi->getParent();
  BasicBlock *origParent = isOriginal(parent);
  if (!origParent || OrigLI->isLoopHeader(origParent) ||
      phi->getNumIncomingValues() == 0)
    return LoopEntryRecompute::No;
  ValueToValueMapTy noneAvailable;
  if (!legalRecompute(phi, noneAvailable, &BuilderM) ||
      !shouldRecompute(phi, noneAvailable, &BuilderM))
    return LoopEntryRecompute::No;

  for (auto &op : phi->incoming_values())
    if (auto opinst = dyn_cast<Instruction>(op))
      if (recomputesAnywhereInReverse(opinst, origExit, BuilderM, depth + 1,
                                      /*inMerge*/ true) ==
          LoopEntryRecompute::No)
        return LoopEntryRecompute::No;

  // The recomputation branches again on the conditions that chose the path, in
  // the blocks between the merge and the block that dominates it. They have to
  // be readable there too, and no loop may lie between.
  const Loop *mergeLoop = LI.getLoopFor(parent);
  SmallVector<BasicBlock *, 8> todo(phi->block_begin(), phi->block_end());
  SmallPtrSet<BasicBlock *, 8> seen;
  while (!todo.empty()) {
    BasicBlock *block = todo.pop_back_val();
    if (!seen.insert(block).second)
      continue;
    if (seen.size() > 16 || LI.getLoopFor(block) != mergeLoop)
      return LoopEntryRecompute::No;
    Instruction *term = block->getTerminator();
    Value *cond = nullptr;
    if (auto SI = dyn_cast<SwitchInst>(term))
      cond = SI->getCondition();
    else if (!isAnyBranch(term))
      return LoopEntryRecompute::No;
    else if (!isUnconditionalBranch(term))
      cond = getBranchCondition(term);
    if (auto condinst = dyn_cast_or_null<Instruction>(cond))
      if (recomputesAnywhereInReverse(condinst, origExit, BuilderM, depth + 1,
                                      /*inMerge*/ true) ==
          LoopEntryRecompute::No)
        return LoopEntryRecompute::No;
    if (DT.dominates(block, parent))
      continue;
    for (BasicBlock *pred : predecessors(block))
      todo.push_back(pred);
  }
  return LoopEntryRecompute::Merge;
}

bool GradientUtils::primalValueAvailableInReverse(
    const BasicBlock *origDef, const BasicBlock *origUse) const {
  if (!BlocksDominatingAllReturns.count(origDef))
    return false;

  // The original SSA value is the last forward iteration's value. It is the
  // right value only if the definition and use share no enclosing loop.
  for (Loop *L = OrigLI->getLoopFor(origDef); L; L = L->getParentLoop())
    if (L->contains(origUse))
      return false;
  return true;
}

GradientUtils::LoopEntryRecompute GradientUtils::recomputesAnywhereInReverse(
    Instruction *inst, const BasicBlock *origExit, IRBuilder<> &BuilderM,
    unsigned depth, bool inMerge) {
  if (inversionAllocs && inst->getParent() == inversionAllocs)
    return LoopEntryRecompute::Plain;
  // Every lookup of a value along a chain asks this again for the values below
  // it, and legalRecompute can walk the function. Loop-carried phis end the
  // recursion, so it never meets the entry made here before it is settled.
  auto key = std::make_tuple((const Instruction *)inst, origExit, inMerge);
  auto found = recomputableAtLoopEntry.find(key);
  if (found != recomputableAtLoopEntry.end())
    return found->second;
  recomputableAtLoopEntry[key] = LoopEntryRecompute::No;
  if (depth > 32)
    return LoopEntryRecompute::No;

  // Only values of the original function: shadows and caches have their own
  // rules about where they may be read in the reverse pass.
  Instruction *orig = isOriginal(inst);
  if (!orig)
    return LoopEntryRecompute::No;

  // lookupM can use this value directly from the forward pass. Its operands
  // need not be recomputable: for example, an allocation that still dominates
  // the reverse pass, or a scalar loaded before its memory was overwritten.
  // Register reduction can ask lookupM to recompute even a dominating value.
  if (!EnzymeRegisterReduce)
    if (primalValueAvailableInReverse(orig->getParent(), origExit))
      return recomputableAtLoopEntry[key] = LoopEntryRecompute::Plain;

  if (auto phi = dyn_cast<PHINode>(inst)) {
    // The induction variable of a loop still running at the exit is read from
    // that loop's reverse counter, wherever it is read.
    LoopContext lc;
    if (getContext(phi->getParent(), lc) && lc.var == phi)
      return recomputableAtLoopEntry[key] =
                 OrigLI->getLoopFor(orig->getParent())->contains(origExit)
                     ? LoopEntryRecompute::Plain
                     : LoopEntryRecompute::No;
    // Any other phi is rebuilt as a branch on what chose its path.
    return recomputableAtLoopEntry[key] =
               mergeRecomputesAtLoopEntry(phi, origExit, BuilderM, depth);
  }

  if (isa<LoadInst>(inst)) {
    // A load may stand for another instruction of the original function, which
    // legalRecompute judges by that instruction.
    auto origLoad = dyn_cast<LoadInst>(orig);
    if (!origLoad)
      return LoopEntryRecompute::No;
    // Such memory is only valid again once the reverse pass has replayed its
    // allocation and stores, which it does at a position of its own.
    for (const auto &pair : rematerializableAllocations)
      if (llvm::is_contained(pair.second.loads, origLoad))
        return LoopEntryRecompute::No;
  } else if (isa<CallInst>(inst)) {
    // legalRecompute below decides which calls can run again. An allocation it
    // may allow is the reverse pass's to replay.
    if (rematerializableAllocations.count(orig))
      return LoopEntryRecompute::No;
  } else if (!isa<GetElementPtrInst>(inst) && !isa<CastInst>(inst) &&
             !isa<BinaryOperator>(inst) && !isa<UnaryOperator>(inst) &&
             !isa<CmpInst>(inst) && !isa<SelectInst>(inst) &&
             !isa<ExtractValueInst>(inst) && !isa<FreezeInst>(inst)) {
    return LoopEntryRecompute::No;
  }

  ValueToValueMapTy noneAvailable;
  if (!legalRecompute(inst, noneAvailable, &BuilderM) ||
      !shouldRecompute(inst, noneAvailable, &BuilderM)) {
    // What a merge computes on one of its paths may be read from a cache, such
    // as the result of a call that carries derivatives: the recomputation reads
    // it on that path only, for the same indices wherever it is placed. A value
    // of a sibling loop is read through the last value of that loop.
    if (!inMerge)
      return LoopEntryRecompute::No;
    const Loop *defLoop = OrigLI->getLoopFor(orig->getParent());
    return recomputableAtLoopEntry[key] =
               (!defLoop || defLoop->contains(origExit))
                   ? LoopEntryRecompute::Plain
                   : LoopEntryRecompute::No;
  }

  LoopEntryRecompute result = LoopEntryRecompute::Plain;
  for (auto &op : inst->operands())
    if (auto opinst = dyn_cast<Instruction>(op)) {
      auto opresult = recomputesAnywhereInReverse(opinst, origExit, BuilderM,
                                                  depth + 1, inMerge);
      if (opresult == LoopEntryRecompute::No)
        return LoopEntryRecompute::No;
      if (opresult == LoopEntryRecompute::Merge)
        result = LoopEntryRecompute::Merge;
    }
  return recomputableAtLoopEntry[key] = result;
}

BasicBlock *GradientUtils::reverseLoopEntryForRecompute(
    Instruction *inst, IRBuilder<> &BuilderM,
    const ValueToValueMapTy &available, bool &branches) {
  branches = false;
  // The reverse of an OpenMP outlined region keeps its own loop structure.
  if (!EnzymeReverseLoopEntryRecompute || omp)
    return nullptr;
  if (mode != DerivativeMode::ReverseModeCombined &&
      mode != DerivativeMode::ReverseModeGradient)
    return nullptr;

  Instruction *orig = isOriginal(inst);
  if (!orig)
    return nullptr;

  // Blocks that replay a loop's forward pass (prepRematerializedLoopEntry) also
  // map to a forward block, but are not its reverse.
  BasicBlock *reverse = BuilderM.GetInsertBlock();
  BasicBlock *forward = originalForReverseBlock(*reverse);
  auto foundReverse = reverseBlocks.find(forward);
  if (foundReverse == reverseBlocks.end() ||
      !llvm::is_contained(foundReverse->second, reverse))
    return nullptr;
  BasicBlock *origUse = isOriginal(forward);
  if (!origUse)
    return nullptr;

  // Only out of an innermost loop, and one level: the entry of a loop's reverse
  // is itself in the loop around it, which is not innermost. Going further
  // would compute less often, but a Memory the value is read from must then
  // stay rooted across every call in the loops in between, a store per root per
  // call.
  const Loop *L = OrigLI->getLoopFor(origUse);
  BasicBlock *origDef = orig->getParent();
  if (!L || !L->getSubLoops().empty() || L->contains(origDef))
    return nullptr;
  // A definition in a sibling loop is read through the last value of that loop.
  const Loop *defLoop = OrigLI->getLoopFor(origDef);
  if (defLoop && !defLoop->contains(L))
    return nullptr;

  // The reverse of the loop's one exit (not counting blocks that only lead to
  // unreachable) dominates all of the loop's reverse. Every forward path to
  // that exit has run the definition, for the indices of the loops around it,
  // which still have the same values here. So the recomputation only reads
  // memory the primal read, and evaluates nothing the primal did not.
  SmallPtrSet<BasicBlock *, 8> exits;
  getExitBlocks(L, exits, notForAnalysis);
  if (exits.size() != 1)
    return nullptr;
  BasicBlock *origExit = *exits.begin();
  if (defLoop && !defLoop->contains(origExit))
    return nullptr;
  if (!OrigDT->dominates(origDef, origExit))
    return nullptr;
  auto foundExit = reverseBlocks.find(getNewFromOriginal(origExit));
  if (foundExit == reverseBlocks.end() || foundExit->second.empty())
    return nullptr;
  BasicBlock *entry = foundExit->second.back();

  // What the caller made available in its own block must not be needed: lookupM
  // reads the loop counters again in the entry.
  for (const auto &pair : available) {
    auto phi = dyn_cast<PHINode>(const_cast<Value *>(pair.first));
    LoopContext lc;
    if (!phi || !getContext(phi->getParent(), lc) || lc.var != phi)
      return nullptr;
  }

  IRBuilder<> B(entry);
  if (hasTerminator(entry))
    B.SetInsertPoint(entry->getTerminator());
  auto recompute = recomputesAnywhereInReverse(inst, origExit, B);
  if (recompute == LoopEntryRecompute::No)
    return nullptr;
  branches = recompute == LoopEntryRecompute::Merge;
  return entry;
}

bool GradientUtils::lookupExitedLoopIndices(const LoopContext &lc,
                                            IRBuilder<> &BuilderM,
                                            BasicBlock *position,
                                            ValueToValueMapTy &available) {
  // The loops around this one that position lies outside of too, innermost
  // first. The reverse counter of each is not set at position: it still holds
  // what the reverse of an earlier iteration left there, or nothing at all.
  SmallVector<LoopContext, 2> exited;
  if (position && isOriginalBlock(*position))
    for (LoopContext outer = lc; outer.parent;) {
      getContext(outer.parent->getHeader(), outer);
      if (LI.getLoopFor(outer.header)->contains(position))
        break;
      if (!available.count(outer.var))
        exited.push_back(outer);
    }
  // Each of them ran its last iteration before position, within the last
  // iteration of the loop around it, so read their limits from the outermost.
  // That holds for a wholly inactive dynamic loop too: its reverse runs a
  // single iteration (assumeDynamicLoopOfSizeOne), but the caches read here
  // keep an entry for each of its iterations, and what it left at its exit is
  // what its last iteration computed.
  for (auto I = exited.rbegin(), E = exited.rend(); I != E; ++I) {
    Loop *L = LI.getLoopFor(I->header);
    Value *lim;
    if (!I->dynamic)
      lim = lookupM(I->trueLimit, BuilderM, available,
                    /*tryLegalRecomputeCheck*/ true, I->preheader);
    else
      lim = lookupValueFromCache(
          I->var->getType(), /*forwardPass*/ false, BuilderM,
          LimitContext(/*ReverseLimit*/ reverseBlocks.size() > 0, I->preheader),
          getDynamicLoopLimit(L), /*isi1*/ false, available);
    if (!lim)
      return false;
    available[I->var] = lim;
  }
  return true;
}

Value *GradientUtils::lookupExitedLoopLimit(
    const LoopContext &lc, IRBuilder<> &BuilderM, BasicBlock *position,
    const ValueToValueMapTy &available) {
  // Must be in a reverse pass fashion for a lookup to index bound to be legal
  assert(/*ReverseLimit*/ reverseBlocks.size() > 0);
  ValueToValueMapTy atExit;
  for (const auto &pair : available)
    atExit.insert(pair);
  lookupExitedLoopIndices(lc, BuilderM, position, atExit);
  return lookupValueFromCache(
      lc.var->getType(), /*forwardPass*/ false, BuilderM,
      LimitContext(/*ReverseLimit*/ reverseBlocks.size() > 0, lc.preheader),
      getDynamicLoopLimit(LI.getLoopFor(lc.header)), /*isi1*/ false, atExit);
}

Value *GradientUtils::lookupM(Value *val, IRBuilder<> &BuilderM,
                              const ValueToValueMapTy &incoming_available,
                              bool tryLegalRecomputeCheck, BasicBlock *scope) {

  assert(mode == DerivativeMode::ReverseModePrimal ||
         mode == DerivativeMode::ReverseModeGradient ||
         mode == DerivativeMode::ReverseModeCombined);

  assert(val->getName() != "<badref>");
  {
    auto found = incoming_available.find(val);
    if (found != incoming_available.end())
      return found->second;
  }
  if (isa<Constant>(val)) {
    return val;
  }
  if (isa<BasicBlock>(val)) {
    return val;
  }
  if (isa<Function>(val)) {
    return val;
  }
  if (isa<UndefValue>(val)) {
    return val;
  }
  if (isa<Argument>(val)) {
    return val;
  }
  if (isa<MetadataAsValue>(val)) {
    return val;
  }
  if (isa<InlineAsm>(val)) {
    return val;
  }

  if (!isa<Instruction>(val)) {
    llvm::errs() << *val << "\n";
  }

  auto inst = cast<Instruction>(val);
  if (inversionAllocs && inst->getParent() == inversionAllocs) {
    return val;
  }
  assert(inst->getParent()->getParent() == newFunc);
  assert(BuilderM.GetInsertBlock()->getParent() == newFunc);
  // The shadows of a constant are put together where they are asked for, which
  // can be in the reverse pass.
  if (inst->getParent() == BuilderM.GetInsertBlock() &&
      !isOriginalBlock(*inst->getParent()))
    return val;
  if (scope == nullptr)
    scope = BuilderM.GetInsertBlock();
  assert(scope->getParent() == newFunc);

  bool reduceRegister = false;

  if (EnzymeRegisterReduce) {
    if (isNVLoad(inst)) {
      reduceRegister = true;
    }
    if (auto LI = dyn_cast<LoadInst>(inst)) {
      auto TT = llvm::Triple(newFunc->getParent()->getTargetTriple());
      unsigned int SharedAddrSpace = getGPUSharedAddrSpace(TT);
      if (cast<PointerType>(LI->getPointerOperand()->getType())
              ->getAddressSpace() == SharedAddrSpace) {
        reduceRegister |= tryLegalRecomputeCheck &&
                          legalRecompute(LI, incoming_available, &BuilderM) &&
                          shouldRecompute(LI, incoming_available, &BuilderM);
      }
    }
    if (!inst->mayReadOrWriteMemory()) {
      reduceRegister |= tryLegalRecomputeCheck &&
                        legalRecompute(inst, incoming_available, &BuilderM) &&
                        shouldRecompute(inst, incoming_available, &BuilderM);
    }
    if (this->isOriginalBlock(*BuilderM.GetInsertBlock()))
      reduceRegister = false;
  }

  if (!reduceRegister) {
    if (isOriginalBlock(*BuilderM.GetInsertBlock())) {
      if (BuilderM.GetInsertBlock()->size() &&
          BuilderM.GetInsertPoint() != BuilderM.GetInsertBlock()->end()) {
        Instruction *use = &*BuilderM.GetInsertPoint();
        while (isa<PHINode>(use))
          use = use->getNextNode();
        if (DT.dominates(inst, use)) {
          return inst;
        } else {
          llvm::errs() << *BuilderM.GetInsertBlock()->getParent() << "\n";
          llvm::errs() << "didn't dominate inst: " << *inst
                       << "  point: " << *BuilderM.GetInsertPoint()
                       << "\nbb: " << *BuilderM.GetInsertBlock() << "\n";
        }
      } else {
        if (inst->getParent() == BuilderM.GetInsertBlock() ||
            DT.dominates(inst, BuilderM.GetInsertBlock())) {
          // allowed from block domination
          return inst;
        } else {
          llvm::errs() << *BuilderM.GetInsertBlock()->getParent() << "\n";
          llvm::errs() << "didn't dominate inst: " << *inst
                       << "\nbb: " << *BuilderM.GetInsertBlock() << "\n";
        }
      }
      // This is a reverse block
    } else if (BuilderM.GetInsertBlock() != inversionAllocs) {
      // Something in the entry (or anything that dominates all returns, doesn't
      // need caching)
      BasicBlock *orig = isOriginal(inst->getParent());
      if (!orig) {
        llvm::errs() << "oldFunc: " << *oldFunc << "\n";
        llvm::errs() << "newFunc: " << *newFunc << "\n";
        llvm::errs() << "insertBlock: " << *BuilderM.GetInsertBlock() << "\n";
        llvm::errs() << "instP: " << *inst->getParent() << "\n";
        llvm::errs() << "inst: " << *inst << "\n";
      }
      assert(orig);

      if (BlocksDominatingAllReturns.count(orig)) {
        BasicBlock *forwardBlock =
            isOriginal(originalForReverseBlock(*BuilderM.GetInsertBlock()));
        assert(forwardBlock);
        if (primalValueAvailableInReverse(orig, forwardBlock))
          return inst;
      }
    }
  }

  if (lookup_cache[BuilderM.GetInsertBlock()].find(val) !=
      lookup_cache[BuilderM.GetInsertBlock()].end()) {
    auto result = lookup_cache[BuilderM.GetInsertBlock()][val];
    if (result == nullptr) {
      lookup_cache[BuilderM.GetInsertBlock()].erase(val);
    } else {
      assert(result);
      assert(result->getType());
      result = BuilderM.CreateBitCast(result, val->getType());
      assert(result->getType() == inst->getType());
      return result;
    }
  }

  // A value that does not change in a loop around this reverse block is the
  // same for every iteration of that loop's reverse, so compute it once on
  // entry rather than again in each block of the reverse that uses it.
  if (!reduceRegister && tryLegalRecomputeCheck &&
      !isOriginalBlock(*BuilderM.GetInsertBlock()) &&
      BuilderM.GetInsertBlock() != inversionAllocs) {
    bool branches = false;
    if (BasicBlock *entry = reverseLoopEntryForRecompute(
            inst, BuilderM, incoming_available, branches)) {
      IRBuilder<> B(entry);
      // unwrapM rebuilds a merge of branches by ending the block it is in, so
      // the block's own terminator moves to a new block that follows them.
      BasicBlock *tail = nullptr;
      if (hasTerminator(entry)) {
        if (branches && !lookup_cache[entry].count(val)) {
          tail = BasicBlock::Create(entry->getContext(),
                                    entry->getName() + "_loopentry", newFunc);
          tail->moveAfter(entry);
          entry->getTerminator()->moveBefore(*tail, tail->end());
          tail->replaceSuccessorsPhiUsesWith(entry, tail);
          B.SetInsertPoint(entry);
        } else {
          B.SetInsertPoint(entry->getTerminator());
        }
      }
      B.SetCurrentDebugLocation(BuilderM.getCurrentDebugLocation());
      B.setFastMathFlags(BuilderM.getFastMathFlags());
      Value *result = lookupM(val, B);
      if (tail) {
        BasicBlock *last = B.GetInsertBlock();
        BasicBlock *fwd = reverseBlockToPrimal[entry];
        tail->moveAfter(last);
        B.CreateBr(tail);
        reverseBlocks[fwd].push_back(tail);
        reverseBlockToPrimal[tail] = fwd;
        for (auto pair : unwrap_cache[last])
          unwrap_cache[tail].insert(pair);
        for (auto pair : lookup_cache[last])
          lookup_cache[tail].insert(pair);
      }
      lookup_cache[BuilderM.GetInsertBlock()][val] = result;
      return result;
    }
  }

  ValueToValueMapTy available;
  for (auto pair : incoming_available) {
    if (pair.second)
      assert(pair.first->getType() == pair.second->getType());
    available[pair.first] = pair.second;
  }

  {
    BasicBlock *forwardPass = BuilderM.GetInsertBlock();
    if (forwardPass != inversionAllocs && !isOriginalBlock(*forwardPass)) {
      forwardPass = originalForReverseBlock(*forwardPass);
    }
    LoopContext lc;
    bool inLoop = getContext(forwardPass, lc);

    if (inLoop) {
      bool first = true;
      for (LoopContext idx = lc;; getContext(idx.parent->getHeader(), idx)) {
        if (available.count(idx.var) == 0) {
          if (!isOriginalBlock(*BuilderM.GetInsertBlock())) {
            available[idx.var] =
                BuilderM.CreateLoad(idx.var->getType(), idx.antivaralloc);
          } else {
            available[idx.var] = idx.var;
          }
        }
        if (!first && idx.var == inst)
          return available[idx.var];
        if (first) {
          first = false;
        }
        if (idx.parent == nullptr)
          break;
      }
    }
  }

  if (available.count(inst)) {
    assert(available[inst]->getType() == inst->getType());
    return available[inst];
  }

  // If requesting loop bound and not available from index per above
  // we must be requesting the total size. Rather than generating
  // a new lcssa variable, use the existing loop exact bound var
  {
    LoopContext lc;
    bool loopVar = false;
    if (getContext(inst->getParent(), lc) && lc.var == inst) {
      loopVar = true;
    } else if (auto phi = dyn_cast<PHINode>(inst)) {
      Value *V = nullptr;
      bool legal = true;
      for (auto &val : phi->incoming_values()) {
        if (isa<UndefValue>(val))
          continue;
        if (V == nullptr)
          V = val;
        else if (V != val) {
          legal = false;
          break;
        }
      }
      if (legal) {
        if (auto I = dyn_cast_or_null<PHINode>(V)) {
          if (getContext(I->getParent(), lc) && lc.var == I) {
            loopVar = true;
          }
        }
      }
    }
    if (loopVar) {
      Value *lim = nullptr;
      if (lc.dynamic) {
        BasicBlock *position = BuilderM.GetInsertBlock();
        if (position != inversionAllocs && !isOriginalBlock(*position))
          position = originalForReverseBlock(*position);
        lim = lookupExitedLoopLimit(lc, BuilderM, position, available);
      } else {
        // The limit can differ between the iterations of the loop around it,
        // so it belongs to the same one as the value that is asked for.
        lim = lookupM(lc.trueLimit, BuilderM, available,
                      /*tryLegalRecomputeCheck*/ true, scope);
      }
      lookup_cache[BuilderM.GetInsertBlock()][val] = lim;
      return lim;
    }
  }

  Instruction *prelcssaInst = inst;

  assert(inst->getName() != "<badref>");
  val = fixLCSSA(inst, scope);
  if (isa<UndefValue>(val)) {
    llvm::errs() << *oldFunc << "\n";
    llvm::errs() << *newFunc << "\n";
    llvm::errs() << *BuilderM.GetInsertBlock() << "\n";
    llvm::errs() << *scope << "\n";
    llvm::errs() << *val << " inst " << *inst << "\n";
    assert(0 && "undef value upon lcssa");
  }
  inst = cast<Instruction>(val);
  assert(prelcssaInst->getType() == inst->getType());
  assert(!this->isOriginalBlock(*BuilderM.GetInsertBlock()));

  // Update index and caching per lcssa
  if (lookup_cache[BuilderM.GetInsertBlock()].find(val) !=
      lookup_cache[BuilderM.GetInsertBlock()].end()) {
    auto result = lookup_cache[BuilderM.GetInsertBlock()][val];
    if (result == nullptr) {
      lookup_cache[BuilderM.GetInsertBlock()].erase(val);
    } else {
      assert(result);
      assert(result->getType());
      result = BuilderM.CreateBitCast(result, val->getType());
      assert(result->getType() == inst->getType());
      return result;
    }
  }

  // TODO consider call as part of
  bool lrc = false, src = false;
  if (tryLegalRecomputeCheck &&
      (lrc = legalRecompute(prelcssaInst, available, &BuilderM))) {
    if ((src = shouldRecompute(prelcssaInst, available, &BuilderM))) {
      auto ity = inst->getType();
      // unwrap of a placeholder shadow may replace the placeholder with a
      // real value, in which case the original value may have deleted.
      // Store the information to correctly store the cache.
      Value *uninverted = nullptr;
      if (auto phi = dyn_cast<PHINode>(val)) {
        if (phi->getNumIncomingValues() == 0) {
          uninverted = hasUninverted(phi);
        }
      }
      auto op = unwrapM(prelcssaInst, BuilderM, available,
                        UnwrapMode::AttemptSingleUnwrap, scope);
      if (op) {
        assert(op);
        assert(op->getType());
        if (op->getType() != ity) {
          llvm::errs() << " op: " << *op << " inst: " << *inst << "\n";
        }
        assert(op->getType() == ity);
        if (!reduceRegister) {
          auto cache_key = val;
          if (uninverted) {
            auto found = invertedPointers.find(uninverted);
            if (found != invertedPointers.end()) {
              cache_key = found->second;
            }
          }
          lookup_cache[BuilderM.GetInsertBlock()][cache_key] = op;
        }
        return op;
      }
    } else {
      if (isa<LoadInst>(prelcssaInst)) {
      }
    }
  }

  // The block a cached load has one value for each execution of, if that is
  // not the block of the load itself.
  BasicBlock *loadScope = nullptr;

  if (auto li = dyn_cast<LoadInst>(inst))
    if (auto origInst = dyn_cast_or_null<LoadInst>(isOriginal(inst))) {
      auto liobj = getBaseObject(li->getPointerOperand());

      auto orig_liobj = getBaseObject(origInst->getPointerOperand());

      if (scopeMap.find(inst) == scopeMap.end()) {
        for (auto pair : scopeMap) {
          if (auto li2 = dyn_cast<LoadInst>(const_cast<Value *>(pair.first))) {

            auto li2obj = getBaseObject(li2->getPointerOperand());

            if (liobj == li2obj && DT.dominates(li2, li)) {
              auto orig2 = dyn_cast_or_null<LoadInst>(isOriginal(li2));
              if (!orig2)
                continue;

              bool failed = false;

              // llvm::errs() << "found potential candidate loads: oli:"
              //             << *origInst << " oli2: " << *orig2 << "\n";

              auto scev1 = OrigSE->getSCEV(origInst->getPointerOperand());
              auto scev2 = OrigSE->getSCEV(orig2->getPointerOperand());
              // llvm::errs() << " scev1: " << *scev1 << " scev2: " << *scev2
              //             << "\n";

              allInstructionsBetween(
                  *OrigLI, orig2, origInst, [&](Instruction *I) -> bool {
                    if (I->mayWriteToMemory() &&
                        writesToMemoryReadBy(&TR, *OrigAA, TLI,
                                             /*maybeReader*/ origInst,
                                             /*maybeWriter*/ I)) {
                      failed = true;
                      // llvm::errs() << "FAILED: " << *I << "\n";
                      return /*earlyBreak*/ true;
                    }
                    return /*earlyBreak*/ false;
                  });
              if (failed)
                continue;

              if (auto ar1 = dyn_cast<SCEVAddRecExpr>(scev1)) {
                if (auto ar2 = dyn_cast<SCEVAddRecExpr>(scev2)) {
                  if (addRecsCorrespond(ar1, ar2) &&
                      ar1->getStart() != OrigSE->getCouldNotCompute() &&
                      ar1->getStart() == ar2->getStart() &&
                      ar1->getStepRecurrence(*OrigSE) !=
                          OrigSE->getCouldNotCompute() &&
                      ar1->getStepRecurrence(*OrigSE) ==
                          ar2->getStepRecurrence(*OrigSE)) {

                    LoopContext l1;
                    getContext(getNewFromOriginal(ar1->getLoop()->getHeader()),
                               l1);
                    LoopContext l2;
                    getContext(getNewFromOriginal(ar2->getLoop()->getHeader()),
                               l2);
                    if (l1.dynamic || l2.dynamic)
                      continue;

                    // TODO IF len(ar2) >= len(ar1) then we can replace li with
                    // li2
                    if (SE.getSCEV(l1.trueLimit) != SE.getCouldNotCompute() &&
                        SE.getSCEV(l1.trueLimit) == SE.getSCEV(l2.trueLimit)) {
                      // llvm::errs()
                      //    << " step1: " << *ar1->getStepRecurrence(SE)
                      //    << " step2: " << *ar2->getStepRecurrence(SE) <<
                      //    "\n";

                      // The cache of li2 is indexed by the induction variable
                      // of li2's loop. If li is in another loop, read li2 at
                      // the current iteration of li's loop.
                      if (l1.var != l2.var) {
                        Value *iteration = available.lookup(l1.var);
                        if (!iteration)
                          continue;
                        available[l2.var] = iteration;
                      }
                      inst = li2;
                      break;
                    }
                  }
                }
              }
            }
          }
        }

        auto scev1 = OrigSE->getSCEV(origInst->getPointerOperand());

        auto TT = llvm::Triple(newFunc->getParent()->getTargetTriple());
        unsigned int SharedAddrSpace = getGPUSharedAddrSpace(TT);
        if (EnzymeSharedForward && scev1 != OrigSE->getCouldNotCompute() &&
            cast<PointerType>(orig_liobj->getType())->getAddressSpace() ==
                SharedAddrSpace) {
          Value *resultValue = nullptr;
          ValueToValueMapTy newavail;
          for (const auto &pair : available) {
            assert(pair.first->getType() == pair.second->getType());
            newavail[pair.first] = pair.second;
          }
          allDomPredecessorsOf(origInst, *OrigDT, [&](Instruction *pred) {
            if (auto SI = dyn_cast<StoreInst>(pred)) {
              // auto NewSI = cast<StoreInst>(getNewFromOriginal(SI));
              auto si2obj = getBaseObject(SI->getPointerOperand());

              if (si2obj != orig_liobj)
                return false;

              bool lastStore = true;
              bool interveningSync = false;
              allInstructionsBetween(
                  *OrigLI, SI, origInst, [&](Instruction *potentialAlias) {
                    if (!potentialAlias->mayWriteToMemory())
                      return false;
                    if (!writesToMemoryReadBy(&TR, *OrigAA, TLI, origInst,
                                              potentialAlias))
                      return false;

                    if (auto II = dyn_cast<IntrinsicInst>(potentialAlias)) {
#if LLVM_VERSION_MAJOR > 20
                      if (II->getIntrinsicID() ==
                              Intrinsic::nvvm_barrier_cta_sync_aligned_all ||
                          II->getIntrinsicID() == Intrinsic::amdgcn_s_barrier) {
#else
                      if (II->getIntrinsicID() == Intrinsic::nvvm_barrier0 ||
                          II->getIntrinsicID() == Intrinsic::amdgcn_s_barrier) {
#endif
                        interveningSync = OrigDT->dominates(SI, II) &&
                                          OrigDT->dominates(II, origInst);
                        allUnsyncdPredecessorsOf(
                            II,
                            [&](Instruction *mid) {
                              if (!mid->mayWriteToMemory())
                                return false;

                              if (mid == SI)
                                return false;

                              if (!writesToMemoryReadBy(&TR, *OrigAA, TLI,
                                                        origInst, mid)) {
                                return false;
                              }
                              lastStore = false;
                              return true;
                            },
                            [&]() {
                              // if gone past entry
                              if (mode != DerivativeMode::ReverseModeCombined) {
                                lastStore = false;
                              }
                            });
                        if (!lastStore)
                          return true;
                        else
                          return false;
                      }
                    }

                    lastStore = false;
                    return true;
                  });

              if (!lastStore)
                return false;

              auto scev2 = OrigSE->getSCEV(SI->getPointerOperand());
              bool legal = scev1 == scev2;
              if (auto ar2 = dyn_cast<SCEVAddRecExpr>(scev2)) {
                if (auto ar1 = dyn_cast<SCEVAddRecExpr>(scev1)) {
                  if (ar2->getStart() != OrigSE->getCouldNotCompute() &&
                      ar1->getStart() == ar2->getStart() &&
                      ar2->getStepRecurrence(*OrigSE) !=
                          OrigSE->getCouldNotCompute() &&
                      ar1->getStepRecurrence(*OrigSE) ==
                          ar2->getStepRecurrence(*OrigSE)) {

                    LoopContext l1;
                    getContext(getNewFromOriginal(ar1->getLoop()->getHeader()),
                               l1);
                    LoopContext l2;
                    getContext(getNewFromOriginal(ar2->getLoop()->getHeader()),
                               l2);
                    if (!l1.dynamic && !l2.dynamic) {
                      // TODO IF len(ar2) >= len(ar1) then we can replace li
                      // with li2
                      if (l1.trueLimit == l2.trueLimit) {
                        const Loop *L1 = ar1->getLoop();
                        while (L1) {
                          if (L1 == ar2->getLoop())
                            return false;
                          L1 = L1->getParentLoop();
                        }
                        newavail[l2.var] = available[l1.var];
                        legal = true;
                      }
                    }
                  }
                }
              }
              if (!legal) {
                Value *sval = SI->getPointerOperand();
                Value *lval = origInst->getPointerOperand();
                while (auto CI = dyn_cast<CastInst>(sval))
                  sval = CI->getOperand(0);
                while (auto CI = dyn_cast<CastInst>(lval))
                  lval = CI->getOperand(0);
                if (auto sgep = dyn_cast<GetElementPtrInst>(sval)) {
                  if (auto lgep = dyn_cast<GetElementPtrInst>(lval)) {
                    if (sgep->getPointerOperand() ==
                        lgep->getPointerOperand()) {
                      SmallVector<Value *, 3> svals;
                      for (auto &v : sgep->indices()) {
                        Value *q = v;
                        while (auto CI = dyn_cast<CastInst>(q))
                          q = CI->getOperand(0);
                        svals.push_back(q);
                      }
                      SmallVector<Value *, 3> lvals;
                      for (auto &v : lgep->indices()) {
                        Value *q = v;
                        while (auto CI = dyn_cast<CastInst>(q))
                          q = CI->getOperand(0);
                        lvals.push_back(q);
                      }
                      ValueToValueMapTy ThreadLookup;
                      bool legal = true;
                      for (size_t i = 0; i < svals.size(); i++) {
                        auto ss = OrigSE->getSCEV(svals[i]);
                        auto ls = OrigSE->getSCEV(lvals[i]);
                        if (cast<IntegerType>(ss->getType())->getBitWidth() >
                            cast<IntegerType>(ls->getType())->getBitWidth()) {
                          ls = OrigSE->getZeroExtendExpr(ls, ss->getType());
                        }
                        if (cast<IntegerType>(ss->getType())->getBitWidth() <
                            cast<IntegerType>(ls->getType())->getBitWidth()) {
                          ls = OrigSE->getTruncateExpr(ls, ss->getType());
                        }
                        if (ls != ss) {
                          if (auto II = dyn_cast<IntrinsicInst>(svals[i])) {
                            switch (II->getIntrinsicID()) {
                            case Intrinsic::nvvm_read_ptx_sreg_tid_x:
                            case Intrinsic::nvvm_read_ptx_sreg_tid_y:
                            case Intrinsic::nvvm_read_ptx_sreg_tid_z:
                            case Intrinsic::amdgcn_workitem_id_x:
                            case Intrinsic::amdgcn_workitem_id_y:
                            case Intrinsic::amdgcn_workitem_id_z:
                              ThreadLookup[getNewFromOriginal(II)] =
                                  BuilderM.CreateZExtOrTrunc(
                                      lookupM(getNewFromOriginal(lvals[i]),
                                              BuilderM, available),
                                      II->getType());
                              break;
                            default:
                              legal = false;
                              break;
                            }
                          } else {
                            legal = false;
                            break;
                          }
                        }
                      }
                      if (legal) {
                        for (auto pair : newavail) {
                          assert(pair.first->getType() ==
                                 pair.second->getType());
                          ThreadLookup[pair.first] = pair.second;
                        }
                        Value *recomp = unwrapM(
                            getNewFromOriginal(SI->getValueOperand()), BuilderM,
                            ThreadLookup, UnwrapMode::AttemptFullUnwrap, scope,
                            /*permitCache*/ false);
                        if (recomp) {
                          resultValue = recomp;
                          return true;
                          ;
                        }
                      }
                    }
                  }
                }
              }
              if (!legal)
                return false;
              return true;
            }
            return false;
          });

          if (resultValue) {
            if (resultValue->getType() != val->getType())
              resultValue = BuilderM.CreateBitCast(resultValue, val->getType());
            return resultValue;
          }
        }
      }

      auto loadSize = (li->getParent()
                           ->getParent()
                           ->getParent()
                           ->getDataLayout()
                           .getTypeAllocSizeInBits(li->getType()) +
                       7) /
                      8;

      // this is guarded because havent told cacheForReverse how to move
      if (mode == DerivativeMode::ReverseModeCombined)
        if (!li->isVolatile() && EnzymeLoopInvariantCache) {
          auto AI = dyn_cast<AllocaInst>(liobj);
          if (AI && isa<AllocaInst>(orig_liobj)) {
            if (auto AT = dyn_cast<ArrayType>(AI->getAllocatedType()))
              if (auto GEP =
                      dyn_cast<GetElementPtrInst>(li->getPointerOperand())) {
                if (GEP->getPointerOperand() == AI) {
                  LoopContext l1;
                  if (!getContext(li->getParent(), l1))
                    goto noSpeedCache;

                  BasicBlock *ctx = l1.preheader;

                  auto origPH = cast_or_null<BasicBlock>(isOriginal(ctx));
                  assert(origPH);
                  if (OrigPDT->dominates(origPH, origInst->getParent())) {
                    goto noSpeedCache;
                  }

                  Instruction *origTerm = origPH->getTerminator();
                  if (!origTerm)
                    llvm::errs() << *origPH << "\n";
                  assert(origTerm);
                  IRBuilder<> OB(origTerm);
                  LoadInst *tmpload = OB.CreateLoad(AT, orig_liobj, "'tmpload");

                  bool failed = false;
                  allInstructionsBetween(
                      *OrigLI, &*origTerm, origInst,
                      [&](Instruction *I) -> bool {
                        if (I->mayWriteToMemory() &&
                            writesToMemoryReadBy(&TR, *OrigAA, TLI,
                                                 /*maybeReader*/ tmpload,
                                                 /*maybeWriter*/ I)) {
                          failed = true;
                          return /*earlyBreak*/ true;
                        }
                        return /*earlyBreak*/ false;
                      });
                  if (failed) {
                    tmpload->eraseFromParent();
                    goto noSpeedCache;
                  }
                  while (Loop *L = LI.getLoopFor(ctx)) {
                    BasicBlock *nctx = L->getLoopPreheader();
                    assert(nctx);
                    bool failed = false;
                    auto origPH = cast_or_null<BasicBlock>(isOriginal(nctx));
                    assert(origPH);
                    if (OrigPDT->dominates(origPH, origInst->getParent())) {
                      break;
                    }
                    Instruction *origTerm = origPH->getTerminator();
                    allInstructionsBetween(
                        *OrigLI, &*origTerm, origInst,
                        [&](Instruction *I) -> bool {
                          if (I->mayWriteToMemory() &&
                              writesToMemoryReadBy(&TR, *OrigAA, TLI,
                                                   /*maybeReader*/ tmpload,
                                                   /*maybeWriter*/ I)) {
                            failed = true;
                            return /*earlyBreak*/ true;
                          }
                          return /*earlyBreak*/ false;
                        });
                    if (failed)
                      break;
                    ctx = nctx;
                  }

                  tmpload->eraseFromParent();

                  IRBuilder<> v(ctx->getTerminator());

                  AllocaInst *cache = nullptr;

                  LoopContext tmp;
                  bool forceSingleIter = false;
                  if (!getContext(ctx, tmp)) {
                    forceSingleIter = true;
                  }
                  LimitContext lctx(/*ReverseLimit*/ reverseBlocks.size() > 0,
                                    ctx, forceSingleIter);

                  if (auto found = findInMap(scopeMap, (Value *)liobj)) {
                    cache = found->first;
                  } else {
                    // if freeing reverseblocks must exist
                    assert(reverseBlocks.size());
                    cache = createCacheForScope(lctx, AT, li->getName(),
                                                /*shouldFree*/ true,
                                                /*allocate*/ true);
                    assert(cache);
                    scopeMap.insert(
                        std::make_pair(AI, std::make_pair(cache, lctx)));

                    v.setFastMathFlags(getFast());
                    assert(isOriginalBlock(*v.GetInsertBlock()));
                    Value *outer =
                        getCachePointer(AT,
                                        /*inForwardPass*/ true, v, lctx, cache,
                                        /*storeinstorecache*/ true,
                                        /*available*/ ValueToValueMapTy(),
                                        /*extraSize*/ nullptr);

                    auto ld = v.CreateLoad(AT, AI);
                    ld->setAlignment(AI->getAlign());
                    scopeInstructions[cache].push_back(ld);
                    auto st = v.CreateStore(ld, outer);
                    auto bsize = newFunc->getParent()
                                     ->getDataLayout()
                                     .getTypeAllocSizeInBits(AT) /
                                 8;
                    st->setAlignment(Align(getCacheAlignment((unsigned)bsize)));
                    scopeInstructions[cache].push_back(st);
                    for (auto post : PostCacheStore(st, v)) {
                      scopeInstructions[cache].push_back(post);
                    }
                  }

                  assert(!isOriginalBlock(*BuilderM.GetInsertBlock()));
                  Value *outer = getCachePointer(
                      AT,
                      /*inForwardPass*/ false, BuilderM, lctx, cache,
                      /*storeinstorecache*/ true, available,
                      /*extraSize*/ nullptr);
                  SmallVector<Value *, 2> idxs;
                  for (auto &idx : GEP->indices()) {
                    idxs.push_back(lookupM(idx, BuilderM, available,
                                           tryLegalRecomputeCheck, scope));
                  }

                  auto cptr = BuilderM.CreateInBoundsGEP(
                      GEP->getSourceElementType(), outer, idxs);

                  // Retrieve the actual result
                  auto result = loadFromCachePointer(val->getType(), BuilderM,
                                                     cptr, cache);

                  assert(result->getType() == inst->getType());
                  lookup_cache[BuilderM.GetInsertBlock()][val] = result;
                  return result;
                }
              }
          }

          // A cache hoisted by an earlier lookup is looked up below.
          if (scopeMap.find(inst) != scopeMap.end())
            goto noSpeedCache;

          auto scev1 = OrigSE->getSCEV(origInst->getPointerOperand());

          // Whether no instruction that may execute between the end of BB and
          // the load writes to the memory the load reads.
          auto notWrittenSince = [&](BasicBlock *BB) {
            bool written = false;
            allInstructionsBetween(*OrigLI, BB->getTerminator(), origInst,
                                   [&](Instruction *I) -> bool {
                                     written = I->mayWriteToMemory() &&
                                               writesToMemoryReadBy(
                                                   &TR, *OrigAA, TLI,
                                                   /*maybeReader*/ origInst,
                                                   /*maybeWriter*/ I);
                                     return /*earlyBreak*/ written;
                                   });
            return !written;
          };

          // The value read by a load does not depend on the iteration of a
          // loop around it when neither its address nor the memory at that
          // address change in that loop, so its cache does not need a
          // dimension for that loop: one value per execution of the preheader
          // is enough.
          for (Loop *L = OrigLI->getLoopFor(origInst->getParent());
               L && OrigSE->isLoopInvariant(scev1, L) &&
               notWrittenSince(L->getLoopPreheader());
               L = L->getParentLoop())
            loadScope = getNewFromOriginal(L->getLoopPreheader());

          // If the loads of a loop read addresses a fixed stride apart, the
          // cache can be filled by one copy ahead of the loop: a memcpy if
          // they read consecutive memory, and a strided copy otherwise.
          Value *lim = nullptr;
          BasicBlock *ctx = nullptr;
          Value *start = nullptr;
          // The stride in bytes, unless the copy is a memcpy.
          Value *stride = nullptr;
          const SCEV *strideSCEV = nullptr;
          Value *loopVar = nullptr;
          if (auto ar1 = dyn_cast<SCEVAddRecExpr>(scev1)) {
            if (ar1->isAffine()) {
              strideSCEV = ar1->getStepRecurrence(*OrigSE);
              if (auto step = dyn_cast<SCEVConstant>(strideSCEV))
                if (step->getAPInt() == loadSize)
                  strideSCEV = nullptr;
              // A strided copy would not pack the bits of the cache.
              if (strideSCEV && li->getType()->isIntegerTy(1) &&
                  EfficientBoolCache)
                goto noSpeedCache;

              LoopContext l1;
              getContext(getNewFromOriginal(ar1->getLoop()->getHeader()), l1);

              if (l1.dynamic)
                goto noSpeedCache;

              loopVar = l1.var;
              ctx = l1.preheader;

              IRBuilder<> v(ctx->getTerminator());

              auto origPH = cast_or_null<BasicBlock>(isOriginal(ctx));
              assert(origPH);

              // The memcpy reads the memory of every iteration ahead of the
              // loop, so the loop has to read it on every iteration as well.
              if (!executesEveryIteration(origInst->getParent(), ar1->getLoop(),
                                          *OrigDT, notForAnalysis))
                goto noSpeedCache;

              lim = unwrapM(l1.trueLimit, v,
                            /*available*/ ValueToValueMapTy(),
                            UnwrapMode::AttemptFullUnwrapWithLookup);
              if (!lim) {
                goto noSpeedCache;
              }
              lim = v.CreateAdd(lim, ConstantInt::get(lim->getType(), 1), "",
                                true, true);

              {
#if LLVM_VERSION_MAJOR >= 12
                Value *start0;
                Value *stride0 = nullptr;
                SmallVector<Instruction *, 32> InsertedInstructions;
                {
#if LLVM_VERSION_MAJOR >= 22 && !defined(ENZYME_LLVM22_PRERELEASE)
                  SCEVExpander OrigExp(*OrigSE, "enzyme",
                                       /*PreserveLCSSA = */ false);
#else
                  SCEVExpander OrigExp(
                      *OrigSE, ctx->getParent()->getParent()->getDataLayout(),
                      "enzyme", /*PreserveLCSSA = */ false);
#endif

                  // Expand at the memcpy, which is in the preheader: the
                  // expander may reuse an existing value, which then has to
                  // dominate the memcpy.
                  OrigExp.setInsertPoint(origPH->getTerminator());

                  start0 = OrigExp.expandCodeFor(
                      ar1->getStart(), li->getPointerOperand()->getType());
                  if (strideSCEV)
                    stride0 = OrigExp.expandCodeFor(strideSCEV);
                  InsertedInstructions = OrigExp.getAllInsertedInstructions();
                }

                // Unwrapping one of the inserted instructions looks up its
                // operands, and the start and the stride are looked up below.
                // Enter only those: the function may have many more values.
                ValueToValueMapTy available;
                auto enterNewValue = [&](Value *V) {
                  auto found = originalToNewFn.find(V);
                  if (found != originalToNewFn.end() &&
                      found->second->getType() == V->getType())
                    available[V] = found->second;
                };
                for (auto a : InsertedInstructions)
                  for (Value *op : a->operands())
                    enterNewValue(op);
                enterNewValue(start0);
                if (stride0)
                  enterNewValue(stride0);

                // Sort so that later instructions do not dominate earlier
                // instructions.
                llvm::stable_sort(InsertedInstructions,
                                  [this](Instruction *A, Instruction *B) {
                                    return OrigDT->dominates(A, B);
                                  });
                bool needsPHI = false;
                for (auto a : InsertedInstructions) {
                  // If the expander inserted a phi, the start is only
                  // available at the memcpy through a new induction variable
                  // of a loop around it. Do without the memcpy then.
                  if (isa<PHINode>(a)) {
                    needsPHI = true;
                    break;
                  }
                  auto uwV =
                      unwrapM(a, v, available, UnwrapMode::AttemptSingleUnwrap,
                              /*scope*/ nullptr, /*cache*/ false);
                  auto uw = dyn_cast<Instruction>(uwV);
                  assert(uwV->getType() == a->getType());
#ifndef NDEBUG
                  if (uw) {
                    for (size_t i = 0; i < uw->getNumOperands(); i++) {
                      auto op = uw->getOperand(i);
                      if (auto arg = dyn_cast<Argument>(op))
                        assert(arg->getParent() == newFunc);
                      else if (auto inst = dyn_cast<Instruction>(op))
                        assert(inst->getParent()->getParent() == newFunc);
                    }
                    assert(uw->getParent()->getParent() == newFunc);
                  }
#endif
                  available[a] = uwV;
                  if (uw)
                    unwrappedLoads.erase(uw);
                }

                if (!needsPHI) {
                  start = isa<Constant>(start0) ? start0
                                                : (Value *)available[start0];
                  if (stride0)
                    stride = isa<Constant>(stride0)
                                 ? stride0
                                 : (Value *)available[stride0];
                  assert((!stride0 || stride) && "could not unwrap the stride");
                }
                if (!start && !needsPHI) {
                  llvm::errs() << "old: " << *oldFunc << "\n";
                  llvm::errs() << "new: " << *newFunc << "\n";
                  llvm::errs() << "start0: " << *start0 << "\n";
                }
                assert((start || needsPHI) && "could not unwrap the start");

                available.clear();
                // The phi of a new induction variable and its increment use
                // one another.
                for (auto I : InsertedInstructions) {
                  OrigSE->forgetValue(I);
                  I->dropAllReferences();
                }
                for (auto I : InsertedInstructions) {
                  assert(I->use_empty() && "expanded instruction is in use");
                  I->eraseFromParent();
                }
#endif
              }

              if (!start)
                goto noSpeedCache;

              // The strided copy computes its offsets in the type of the
              // number of iterations.
              if (stride && stride->getType()->getIntegerBitWidth() >
                                lim->getType()->getIntegerBitWidth())
                goto noSpeedCache;

              if (!notWrittenSince(origPH))
                goto noSpeedCache;
            }
          }

          if (ctx && lim && start) {
            Value *firstLim = lim;
            Value *firstStart = start;
            Value *firstStride = stride;
            while (Loop *L = LI.getLoopFor(ctx)) {
              BasicBlock *nctx = L->getLoopPreheader();
              assert(nctx);
              auto origPH = cast_or_null<BasicBlock>(isOriginal(nctx));
              assert(origPH);
              // Likewise, to hoist the memcpy out of a loop further out.
              if (!executesEveryIteration(origInst->getParent(),
                                          OrigLI->getLoopFor(isOriginal(ctx)),
                                          *OrigDT, notForAnalysis))
                break;
              if (!notWrittenSince(origPH))
                break;
              if (strideSCEV &&
                  !OrigSE->isLoopInvariant(strideSCEV,
                                           OrigLI->getLoopFor(isOriginal(ctx))))
                break;
              IRBuilder<> nv(nctx->getTerminator());
              Value *nlim = unwrapM(firstLim, nv,
                                    /*available*/ ValueToValueMapTy(),
                                    UnwrapMode::AttemptFullUnwrapWithLookup);
              if (!nlim)
                break;
              Value *nstart = unwrapM(firstStart, nv,
                                      /*available*/ ValueToValueMapTy(),
                                      UnwrapMode::AttemptFullUnwrapWithLookup);
              if (!nstart)
                break;
              Value *nstride = nullptr;
              if (firstStride) {
                nstride = unwrapM(firstStride, nv,
                                  /*available*/ ValueToValueMapTy(),
                                  UnwrapMode::AttemptFullUnwrapWithLookup);
                if (!nstride)
                  break;
              }
              lim = nlim;
              start = nstart;
              stride = nstride;
              ctx = nctx;
            }
            IRBuilder<> v(ctx->getTerminator());

            LoopContext tmp;
            bool forceSingleIter = false;
            if (!getContext(ctx, tmp)) {
              forceSingleIter = true;
            } else if (auto inst = dyn_cast<Instruction>(lim)) {
              if (inst->getParent() == ctx ||
                  !DT.dominates(inst->getParent(), ctx)) {
                forceSingleIter = true;
              }
            }
            LimitContext lctx(/*ReverseLimit*/ reverseBlocks.size() > 0, ctx,
                              forceSingleIter);

            // if freeing reverseblocks must exist
            assert(reverseBlocks.size() &&
                   "freeing the cache needs a reverse pass");
            AllocaInst *cache = createCacheForScope(
                lctx, li->getType(), li->getName(), /*shouldFree*/ true,
                /*allocate*/ true, /*extraSize*/ lim);
            assert(cache && "no cache was created");
            scopeMap.insert(std::make_pair(inst, std::make_pair(cache, lctx)));
            hoistedLoadCaches[cache] =
                std::make_pair(WeakTrackingVH(lim), WeakTrackingVH(loopVar));

            v.setFastMathFlags(getFast());
            assert(isOriginalBlock(*v.GetInsertBlock()) &&
                   "the cache is filled in the forward pass");
            Value *outer =
                getCachePointer(li->getType(),
                                /*inForwardPass*/ true, v, lctx, cache,
                                /*storeinstorecache*/ true,
                                /*available*/ ValueToValueMapTy(),
                                /*extraSize*/ lim);

            if (stride) {
              auto IT = cast<IntegerType>(lim->getType());
              auto bsize =
                  newFunc->getParent()->getDataLayout().getTypeAllocSizeInBits(
                      li->getType()) /
                  8;
              auto copy = getOrInsertMemcpyByteStrided(
                  *newFunc->getParent(), li->getType(),
                  cast<PointerType>(outer->getType()),
                  cast<PointerType>(start->getType()), IT,
                  getCacheAlignment((unsigned)bsize), li->getAlign().value());
              Value *stride_arg = v.CreateSExt(stride, IT);
              if (auto I = dyn_cast<Instruction>(stride_arg))
                if (I != stride)
                  scopeInstructions[cache].push_back(I);
              Value *nargs[] = {outer, start, lim, stride_arg};
              scopeInstructions[cache].push_back(v.CreateCall(copy, nargs));
            } else {
              auto dst_arg = v.CreateBitCast(
                  outer,
                  getInt8PtrTy(
                      inst->getContext(),
                      cast<PointerType>(outer->getType())->getAddressSpace()));
              scopeInstructions[cache].push_back(cast<Instruction>(dst_arg));
              auto src_arg = v.CreateBitCast(
                  start,
                  getInt8PtrTy(
                      inst->getContext(),
                      cast<PointerType>(start->getType())->getAddressSpace()));
              auto len_arg =
                  v.CreateMul(ConstantInt::get(lim->getType(), loadSize), lim,
                              "", true, true);
              if (Instruction *I = dyn_cast<Instruction>(len_arg))
                scopeInstructions[cache].push_back(I);
              auto volatile_arg = ConstantInt::getFalse(inst->getContext());

              Value *nargs[] = {dst_arg, src_arg, len_arg, volatile_arg};

              Type *tys[] = {dst_arg->getType(), src_arg->getType(),
                             len_arg->getType()};

              auto memcpyF = getIntrinsicDeclaration(newFunc->getParent(),
                                                     Intrinsic::memcpy, tys);
              auto mem = cast<CallInst>(v.CreateCall(memcpyF, nargs));

              mem->addParamAttr(0, Attribute::NonNull);
              mem->addParamAttr(1, Attribute::NonNull);

              auto bsize =
                  newFunc->getParent()->getDataLayout().getTypeAllocSizeInBits(
                      li->getType()) /
                  8;
              mem->addParamAttr(0,
                                Attribute::getWithAlignment(
                                    memcpyF->getContext(),
                                    Align(getCacheAlignment((unsigned)bsize))));

              mem->addParamAttr(1, Attribute::getWithAlignment(
                                       memcpyF->getContext(), li->getAlign()));
              scopeInstructions[cache].push_back(mem);
            }

            EmitWarning("Uncacheable", *inst, "Caching instruction ", *inst,
                        " legalRecompute: ", lrc, " shouldRecompute: ", src,
                        " tryLegalRecomputeCheck: ", tryLegalRecomputeCheck);
          }
        }
    noSpeedCache:;
    }

  if (scopeMap.find(inst) == scopeMap.end()) {
    EmitWarning("Uncacheable", *inst, "Caching instruction ", *inst,
                " legalRecompute: ", lrc, " shouldRecompute: ", src,
                " tryLegalRecomputeCheck: ", tryLegalRecomputeCheck);
  }

  BasicBlock *scopeI = loadScope ? loadScope : inst->getParent();
  if (auto origInst = isOriginal(inst)) {
    auto found = rematerializableAllocations.find(origInst);
    if (found != rematerializableAllocations.end())
      if (found->second.LI && found->second.LI->contains(origInst)) {
        // If not caching whole allocation and rematerializing the allocation
        // within the loop, force an entry-level scope so there is no need
        // to cache.
        if (!needsCacheWholeAllocation(origInst))
          scopeI = &newFunc->getEntryBlock();
      }
  } else {
    for (const auto &pair : backwardsOnlyShadows) {
      if (auto pinst = dyn_cast<Instruction>(pair.first))
        if (!pair.second.primalInitialize && pair.second.LI &&
            pair.second.LI->contains(pinst->getParent())) {
          auto found = invertedPointers.find(pair.first);
          if (found != invertedPointers.end() && found->second == inst) {
            scopeI = &newFunc->getEntryBlock();

            // Prevent the phi node from being stored into the cache by creating
            // it before the ensureLookupCached.
            if (scopeMap.find(inst) == scopeMap.end()) {
              LimitContext lctx(/*ReverseLimit*/ reverseBlocks.size() > 0,
                                scopeI);

              AllocaInst *cache = createCacheForScope(
                  lctx, inst->getType(), inst->getName(), /*shouldFree*/ true);
              assert(cache);
              Value *inst_tmp = inst;
              insert_or_assign(scopeMap, inst_tmp,
                               std::pair<AssertingVH<AllocaInst>, LimitContext>(
                                   cache, lctx));
            }
            break;
          }
        }
    }
  }

  // A value the same in every iteration of some loops around it is cached
  // once per entry of the outermost such loop, as cacheForReverse does, which
  // takes over a cache made here and must find it in that scope: the reverse
  // pass looks up the shadow of a load before it visits the load. So the
  // shadow of a load is scoped as the load is.
  if (scopeI == inst->getParent() && scopeMap.find(inst) == scopeMap.end()) {
    const Instruction *origForScope = isOriginal(inst);
    if (!origForScope)
      origForScope = asLoadOrMaskedLoad(hasUninverted(inst));
    if (origForScope)
      if (auto hoisted = iterationInvariantCacheScope(origForScope))
        scopeI = hoisted;
  }

  ensureLookupCached(inst, /*shouldFree*/ true, scopeI,
                     inst->getMetadata(LLVMContext::MD_tbaa));
  bool isi1 = inst->getType()->isIntegerTy() &&
              cast<IntegerType>(inst->getType())->getBitWidth() == 1;
  assert(!isOriginalBlock(*BuilderM.GetInsertBlock()));
  auto found = findInMap(scopeMap, (Value *)inst);
  // The cache of a hoisted load is indexed by the induction variable of the
  // loop its address is a recurrence of.
  Value *extraSize = nullptr;
  Value *extraOffset = nullptr;
  auto hoisted = hoistedLoadCaches.find(found->first);
  if (hoisted != hoistedLoadCaches.end()) {
    extraSize = hoisted->second.first;
    Value *loopVar = hoisted->second.second;
    extraOffset = available.count(loopVar)
                      ? (Value *)available[loopVar]
                      : lookupM(loopVar, BuilderM, available,
                                tryLegalRecomputeCheck, scope);
  }
  Value *result = lookupValueFromCache(inst->getType(), /*isForwardPass*/ false,
                                       BuilderM, found->second, found->first,
                                       isi1, available, extraSize, extraOffset);
  if (auto *resultInst = dyn_cast<Instruction>(result)) {
    auto *origInst = isOriginal(inst);
    if (!origInst)
      origInst = isOriginal(prelcssaInst);
    if (origInst) {
      TypeTree TT = TR.query(origInst);
      if (TT.isKnown())
        resultInst->setMetadata("enzyme_type",
                                TT.toMD(resultInst->getContext()));
    }
  }
  if (auto LI2 = dyn_cast<LoadInst>(result))
    if (auto LI1 = dyn_cast<LoadInst>(inst)) {
      llvm::SmallVector<unsigned int, 9> ToCopy2(MD_ToCopy);
      ToCopy2.push_back(LLVMContext::MD_noalias);
      ToCopy2.push_back(LLVMContext::MD_alias_scope);
      LI2->copyMetadata(*LI1, ToCopy2);
      markCacheAccess(LI2);
    }
  if (result->getType() != inst->getType()) {
    llvm::errs() << "newFunc: " << *newFunc << "\n";
    llvm::errs() << "result: " << *result << "\n";
    llvm::errs() << "inst: " << *inst << "\n";
    llvm::errs() << "val: " << *val << "\n";
  }
  assert(result->getType() == inst->getType());
  lookup_cache[BuilderM.GetInsertBlock()][val] = result;
  assert(result);
  if (result->getType() != val->getType()) {
    result = BuilderM.CreateBitCast(result, val->getType());
  }
  assert(result->getType() == val->getType());
  assert(result->getType());
  return result;
}

BasicBlock *GradientUtils::originalForReverseBlock(BasicBlock &BB2) const {
  auto found = reverseBlockToPrimal.find(&BB2);
  if (found == reverseBlockToPrimal.end()) {
    errs() << "newFunc: " << *newFunc << "\n";
    errs() << BB2 << "\n";
  }
  assert(found != reverseBlockToPrimal.end());
  return found->second;
}

//! Given a map of edges we could have taken to desired target, compute a value
//! that determines which target should be branched to
//  This function attempts to determine an equivalent condition from earlier in
//  the code and use that if possible, falling back to creating a phi node of
//  which edge was taken if necessary This function can be used in two ways:
//   * If replacePHIs is null (usual case), this function does the branch
//   * If replacePHIs isn't null, do not perform the branch and instead replace
//   the PHI's with the derived condition as to whether we should branch to a
//   particular target
/// Whether `cond` can be recomputed on every path into the reverse of `ctx`,
/// including paths on which the forward pass never computed it: every
/// instruction it is computed from that is not guaranteed to have run before
/// `ctx` must be safe to execute on values that block never saw.
static bool safeToRecomputeOnAllPaths(Value *cond, BasicBlock *ctx,
                                      DominatorTree &DT) {
  SmallVector<Instruction *, 8> todo;
  SmallPtrSet<Instruction *, 8> seen;
  if (auto I = dyn_cast<Instruction>(cond))
    todo.push_back(I);
  while (!todo.empty()) {
    auto I = todo.pop_back_val();
    if (!seen.insert(I).second)
      continue;
    if (DT.dominates(I->getParent(), ctx))
      continue;
    if (isa<PHINode>(I) || !isSafeToSpeculativelyExecute(I))
      return false;
    for (auto &op : I->operands())
      if (auto OI = dyn_cast<Instruction>(op))
        todo.push_back(OI);
  }
  return true;
}

bool GradientUtils::branchByRecomputedPredicates(
    BasicBlock *ctx, IRBuilder<> &BuilderM,
    const MapVector<BasicBlock *,
                    std::vector<std::pair</*pred*/ BasicBlock *,
                                          /*successor*/ BasicBlock *>>>
        &targetToPreds,
    const std::map<std::pair<BasicBlock *, BasicBlock *>,
                   std::set<BasicBlock *>> &done,
    const MapVector<BasicBlock *, PHINode *> *replacePHIs) {
  if (!EnzymeRecomputeBranchPredicates)
    return false;
  // Outside a loop the cache is a single slot, which later passes fold into
  // the branches that fill it. Inside one it holds an entry per iteration.
  if (!LI.getLoopFor(ctx))
    return false;
  // The conditions are looked up as reverse-pass values.
  if (isOriginalBlock(*BuilderM.GetInsertBlock()))
    return false;

  // The region: the source of every edge on a path into a target, up to the
  // first block on each path that dominates ctx. That block is the same on
  // every path, the root, and the forward pass ran it whenever it ran ctx.
  SmallSetVector<BasicBlock *, 8> region;
  for (const auto &pair : done)
    region.insert(pair.first.first);
  if (region.size() > 64)
    return false;
  BasicBlock *root = nullptr;
  for (auto B : region)
    if (DT.dominates(B, ctx)) {
      if (root)
        return false;
      root = B;
    }
  if (!root)
    return false;

  // Every path from root to a target edge must lie in one iteration of every
  // loop around it: no block but root may be a loop header (the walk that
  // built `done` does not follow backedges), and the order below must exist.
  for (auto B : region) {
    auto term = B->getTerminator();
    if (!term || (!isAnyBranch(term) && !isa<SwitchInst>(term)))
      return false;
    if (B != root)
      if (auto L = LI.getLoopFor(B))
        if (L->getHeader() == B)
          return false;
  }
  std::map<BasicBlock *, unsigned> inDegree;
  for (const auto &pair : done)
    if (region.count(pair.first.second) && pair.first.second != root)
      inDegree[pair.first.second]++;
    else if (pair.first.second == root)
      return false;
  SmallVector<BasicBlock *, 8> order;
  order.push_back(root);
  for (size_t i = 0; i < order.size(); ++i) {
    BasicBlock *B = order[i];
    SmallPtrSet<BasicBlock *, 4> succs;
    for (BasicBlock *S : successors(B))
      if (done.count(std::make_pair(B, S)) && region.count(S) &&
          succs.insert(S).second)
        if (--inDegree[S] == 0)
          order.push_back(S);
  }
  if (order.size() != region.size())
    return false;

  // Every condition is evaluated on every path into ctx, also on paths on
  // which the forward pass never computed it, so it must be safe to compute
  // there, and from recomputed values only: a cache of a value the forward
  // pass computed on some paths only would be read where it was never
  // written. Values of blocks that dominate ctx ran whenever ctx ran.
  const ValueToValueMapTy noAvailable;
  DenseMap<BasicBlock *, BasicBlock *> onlyReturningSuccessor;
  for (auto B : region) {
    auto term = B->getTerminator();
    Value *cond = nullptr;
    if (isConditionalBranch(term))
      cond = getBranchCondition(term);
    else if (auto SI = dyn_cast<SwitchInst>(term))
      cond = SI->getCondition();
    if (!cond)
      continue;

    // A bounds check can branch to a block that never returns. Reverse
    // use analysis discards its condition when only one successor can
    // return, and reaching this merge already tells us which edge ran.
    BasicBlock *only = nullptr;
    for (BasicBlock *succ : successors(B)) {
      if (notForAnalysis.count(isOriginal(succ)))
        continue;
      if (only && only != succ) {
        only = nullptr;
        break;
      }
      only = succ;
    }
    if (only) {
      onlyReturningSuccessor[B] = only;
      continue;
    }
    if (!safeToRecomputeOnAllPaths(cond, ctx, DT))
      return false;
    SmallVector<Instruction *, 8> todo;
    SmallPtrSet<Instruction *, 8> seen;
    if (auto I = dyn_cast<Instruction>(cond))
      todo.push_back(I);
    while (!todo.empty()) {
      auto I = todo.pop_back_val();
      if (!seen.insert(I).second)
        continue;
      if (DT.dominates(I->getParent(), ctx))
        continue;
      if (!legalRecompute(I, noAvailable, &BuilderM) ||
          !shouldRecompute(I, noAvailable, &BuilderM))
        return false;
      for (auto &op : I->operands())
        if (auto OI = dyn_cast<Instruction>(op))
          todo.push_back(OI);
    }
  }
  if (replacePHIs)
    for (const auto &pair : *replacePHIs)
      if (targetToPreds.find(pair.first) == targetToPreds.end())
        return false;

  // Replay the forward decisions: reach[B] holds iff the forward pass ran B in
  // this execution of the region. Conjunctions and disjunctions are selects,
  // so a condition of a block that did not run never decides anything.
  LLVMContext &C = BuilderM.getContext();
  Value *True = ConstantInt::getTrue(C);
  Value *False = ConstantInt::getFalse(C);
  std::map<BasicBlock *, Value *> conds;
  auto edgeTaken = [&](BasicBlock *B, BasicBlock *S) -> Value * {
    auto term = B->getTerminator();
    if (isUnconditionalBranch(term))
      return True;
    if (auto only = onlyReturningSuccessor.lookup(B))
      return only == S ? True : False;
    auto found = conds.find(B);
    Value *cond;
    if (found != conds.end())
      cond = found->second;
    else {
      Value *orig = isConditionalBranch(term)
                        ? getBranchCondition(term)
                        : cast<SwitchInst>(term)->getCondition();
      cond = conds[B] = lookupM(orig, BuilderM);
    }
    if (isConditionalBranch(term)) {
      bool to0 = term->getSuccessor(0) == S, to1 = term->getSuccessor(1) == S;
      if (to0 && to1)
        return True;
      return to0 ? cond : BuilderM.CreateNot(cond);
    }
    auto SI = cast<SwitchInst>(term);
    Value *taken = False;
    Value *isDefault = True;
    for (auto c : SI->cases()) {
      Value *eq = BuilderM.CreateICmpEQ(cond, c.getCaseValue());
      isDefault = BuilderM.CreateSelect(eq, False, isDefault);
      if (c.getCaseSuccessor() == S)
        taken = BuilderM.CreateSelect(eq, True, taken);
    }
    if (SI->getDefaultDest() == S)
      taken = BuilderM.CreateSelect(isDefault, True, taken);
    return taken;
  };
  std::map<BasicBlock *, Value *> reach;
  reach[root] = True;
  for (auto B : order) {
    if (B != root) {
      Value *r = False;
      // Each distinct edge once: a switch can list a successor many times.
      SmallPtrSet<BasicBlock *, 4> seenPreds;
      for (BasicBlock *P : predecessors(B)) {
        if (!seenPreds.insert(P).second)
          continue;
        if (!done.count(std::make_pair(P, B)) || !reach.count(P))
          continue;
        r = BuilderM.CreateSelect(
            BuilderM.CreateSelect(reach[P], edgeTaken(P, B), False), True, r);
      }
      reach[B] = r;
    }
  }
  // Number the targets in the order the region reaches their edges, so the
  // emitted code does not depend on where blocks happen to be allocated.
  std::map<BasicBlock *, size_t> position;
  for (size_t i = 0; i < order.size(); ++i)
    position[order[i]] = i;
  auto edgeRank = [&](const std::pair<BasicBlock *, BasicBlock *> &edge) {
    size_t succ = 0;
    auto term = edge.first->getTerminator();
    while (succ < term->getNumSuccessors() &&
           term->getSuccessor(succ) != edge.second)
      ++succ;
    return std::make_pair(position[edge.first], succ);
  };
  SmallVector<std::pair<std::pair<size_t, size_t>, BasicBlock *>, 4> ranked;
  for (const auto &pair : targetToPreds) {
    auto best = edgeRank(pair.second.front());
    for (const auto &edge : pair.second)
      best = std::min(best, edgeRank(edge));
    ranked.push_back(std::make_pair(best, pair.first));
  }
  std::sort(ranked.begin(), ranked.end());
  SmallVector<BasicBlock *, 4> targets;
  std::map<BasicBlock *, Value *> targetTaken;
  for (const auto &rankedTarget : ranked) {
    BasicBlock *target = rankedTarget.second;
    const auto &preds = targetToPreds.find(target)->second;
    SmallVector<std::pair<BasicBlock *, BasicBlock *>, 4> edges;
    for (const auto &edge : preds)
      if (std::find(edges.begin(), edges.end(), edge) == edges.end())
        edges.push_back(edge);
    std::sort(edges.begin(), edges.end(),
              [&](const std::pair<BasicBlock *, BasicBlock *> &a,
                  const std::pair<BasicBlock *, BasicBlock *> &b) {
                return edgeRank(a) < edgeRank(b);
              });
    Value *t = False;
    for (const auto &edge : edges)
      t = BuilderM.CreateSelect(
          BuilderM.CreateSelect(reach[edge.first],
                                edgeTaken(edge.first, edge.second), False),
          True, t);
    targets.push_back(target);
    targetTaken[target] = t;
  }

  if (replacePHIs == nullptr) {
    assert(BuilderM.GetInsertBlock()->size() == 0 ||
           !isAnyBranch(&BuilderM.GetInsertBlock()->back()));
    if (targets.size() == 1) {
      BuilderM.CreateBr(targets[0]);
    } else if (targets.size() == 2) {
      BuilderM.CreateCondBr(targetTaken[targets[1]], targets[1], targets[0]);
    } else {
      IntegerType *T =
          targets.size() < 256 ? Type::getInt8Ty(C) : Type::getInt32Ty(C);
      Value *which = ConstantInt::get(T, targets.size() - 1);
      for (size_t i = targets.size() - 1; i-- > 0;)
        which = BuilderM.CreateSelect(targetTaken[targets[i]],
                                      ConstantInt::get(T, i), which);
      auto swit =
          BuilderM.CreateSwitch(which, targets.back(), targets.size() - 1);
      for (unsigned i = 0; i < targets.size() - 1; ++i)
        swit->addCase(ConstantInt::get(T, i), targets[i]);
    }
  } else {
    for (const auto &pair : *replacePHIs) {
      Value *val = targetTaken[pair.first];
      if (&*BuilderM.GetInsertPoint() == pair.second) {
        if (pair.second->getNextNode())
          BuilderM.SetInsertPoint(pair.second->getNextNode());
        else
          BuilderM.SetInsertPoint(pair.second->getParent());
      }
      pair.second->replaceAllUsesWith(val);
      pair.second->eraseFromParent();
    }
  }
  return true;
}

void GradientUtils::branchToCorrespondingTarget(
    BasicBlock *ctx, IRBuilder<> &BuilderM,
    const MapVector<BasicBlock *,
                    std::vector<std::pair</*pred*/ BasicBlock *,
                                          /*successor*/ BasicBlock *>>>
        &targetToPreds,
    const MapVector<BasicBlock *, PHINode *> *replacePHIs) {
  assert(targetToPreds.size() > 0);
  if (replacePHIs) {
    if (replacePHIs->size() == 0)
      return;

#ifndef NDEBUG
    for (auto x : *replacePHIs) {
      assert(targetToPreds.find(x.first) != targetToPreds.end());
    }
#endif
  }

  if (targetToPreds.size() == 1) {
    if (replacePHIs == nullptr) {
      if (!(BuilderM.GetInsertBlock()->size() == 0 ||
            !isAnyBranch(&BuilderM.GetInsertBlock()->back()))) {
        llvm::errs() << *oldFunc << "\n";
        llvm::errs() << *newFunc << "\n";
        llvm::errs() << *BuilderM.GetInsertBlock() << "\n";
      }
      assert(BuilderM.GetInsertBlock()->size() == 0 ||
             !isAnyBranch(&BuilderM.GetInsertBlock()->back()));
      BuilderM.CreateBr(targetToPreds.begin()->first);
    } else {
      for (auto pair : *replacePHIs) {
        pair.second->replaceAllUsesWith(
            ConstantInt::getTrue(pair.second->getContext()));
        pair.second->eraseFromParent();
      }
    }
    return;
  }

  // Map of function edges to list of targets this can branch to we have
  std::map<std::pair</*pred*/ BasicBlock *, /*successor*/ BasicBlock *>,
           std::set<BasicBlock *>>
      done;
  SmallSetVector<BasicBlock *, 8> blocks;
  {
    std::deque<
        std::tuple<std::pair</*pred*/ BasicBlock *, /*successor*/ BasicBlock *>,
                   BasicBlock *>>
        Q; // newblock, target

    for (auto pair : targetToPreds) {
      for (auto pred_edge : pair.second) {
        Q.push_back(std::make_pair(pred_edge, pair.first));
      }
    }

    for (std::tuple<
             std::pair</*pred*/ BasicBlock *, /*successor*/ BasicBlock *>,
             BasicBlock *>
             trace;
         Q.size() > 0;) {
      trace = Q.front();
      Q.pop_front();
      auto edge = std::get<0>(trace);
      auto block = edge.first;
      auto target = std::get<1>(trace);

      if (done[edge].count(target))
        continue;
      done[edge].insert(target);
      blocks.insert(block);

      // If this block dominates the context, don't go back up as any
      // predecessors won't contain the conditions.
      if (DT.dominates(block, ctx))
        continue;

      Loop *blockLoop = LI.getLoopFor(block);

      for (BasicBlock *Pred : predecessors(block)) {
        // Don't go up the backedge as we can use the last value if desired via
        // lcssa
        if (blockLoop && blockLoop->getHeader() == block &&
            blockLoop == LI.getLoopFor(Pred))
          continue;

        Q.push_back(
            std::tuple<std::pair<BasicBlock *, BasicBlock *>, BasicBlock *>(
                std::make_pair(Pred, block), target));
      }
    }
  }

  IntegerType *T;
  if (targetToPreds.size() == 2)
    T = Type::getInt1Ty(BuilderM.getContext());
  else if (targetToPreds.size() < 256)
    T = Type::getInt8Ty(BuilderM.getContext());
  else
    T = Type::getInt32Ty(BuilderM.getContext());

  Instruction *equivalentTerminator = nullptr;

  if (targetToPreds.size() == 3) {
    // Try `block` as a potential first split point.
    for (auto block : blocks) {
      {
        // The original split block must not have a parent with an edge
        // to a block other than to itself, which can reach any targets.
        if (!DT.dominates(block, ctx))
          continue;

        // For all successors and thus edges (block, succ):
        // 1) Ensure that no successors have overlapping potential
        // destinations (a list of destinations previously seen is in
        // foundtargets).
        // 2) The block branches to all 3 destinations (foundTargets==3)
        std::set<BasicBlock *> foundtargets;
        // 3) The unique target split off from the others is stored in
        //   uniqueTarget.
        std::set<BasicBlock *> uniqueTargets;
        for (BasicBlock *succ : successors(block)) {
          auto edge = std::make_pair(block, succ);
          for (BasicBlock *target : done[edge]) {
            if (foundtargets.find(target) != foundtargets.end()) {
              goto rnextpair;
            }
            foundtargets.insert(target);
            if (done[edge].size() == 1)
              uniqueTargets.insert(target);
          }
        }
        if (foundtargets.size() != 3)
          goto rnextpair;
        if (uniqueTargets.size() != 1)
          goto rnextpair;

        // Only handle cases where the split was due to a conditional
        // branch. This branch, `bi`, splits off uniqueTargets[0] from
        // the remainder of foundTargets.
        auto bi1 = (isAnyBranch(block->getTerminator())
                        ? cast<Instruction>(block->getTerminator())
                        : nullptr);
        if (!bi1)
          goto rnextpair;

        {
          // Find a second block `subblock` which splits the two merged
          // targets from each other.
          BasicBlock *subblock = nullptr;
          for (auto block2 : blocks) {
            {
              // Every path to either of the two merged targets must pass
              // through the second split block, i.e. it must dominate both.
              // The predecessor check below only inspects the immediate
              // parents of block2 and misses a bypass edge further up (e.g.
              // the short-circuit in `a || b` when bounds checks add blocks
              // between the `a` test and the `b` load), which would reach one
              // of the targets without ever evaluating block2's condition.
              // The targets may be reverse blocks (absent from DT), so test
              // the forward predecessor edges that lead into each target.
              for (auto target : foundtargets) {
                if (uniqueTargets.find(target) != uniqueTargets.end())
                  continue;
                for (const auto &predEdge : targetToPreds.find(target)->second)
                  if (!DT.dominates(block2, predEdge.first))
                    goto nextblock;
              }

              // The second split block must not have a parent with an edge
              // to a block other than to itself, which can reach any of its two
              // targets.
              for (auto P : predecessors(block2)) {
                for (auto S : successors(P)) {
                  if (S == block2)
                    continue;
                  auto edge = std::make_pair(P, S);
                  if (done.find(edge) != done.end()) {
                    for (auto target : done[edge]) {
                      if (foundtargets.find(target) != foundtargets.end() &&
                          uniqueTargets.find(target) == uniqueTargets.end()) {
                        goto nextblock;
                      }
                    }
                  }
                }
              }

              // Again, a successful split must have unique targets.
              std::set<BasicBlock *> seen2;
              for (BasicBlock *succ : successors(block2)) {
                auto edge = std::make_pair(block2, succ);
                // Since there are only two targets, a successful split
                // condition has only 1 target per successor of block2.
                if (done[edge].size() != 1) {
                  goto nextblock;
                }
                for (BasicBlock *target : done[edge]) {
                  // block2 has non-unique targets.
                  if (seen2.find(target) != seen2.end()) {
                    goto nextblock;
                  }
                  seen2.insert(target);
                  // block2 has a target which is not part of the two needing
                  // to be split. The two needing to be split is equal to
                  //    foundtargets-uniqueTargets.
                  if (foundtargets.find(target) == foundtargets.end()) {
                    goto nextblock;
                  }
                  if (uniqueTargets.find(target) != uniqueTargets.end()) {
                    goto nextblock;
                  }
                }
              }
              // If we didn't find two valid successors, continue.
              if (seen2.size() != 2) {
                // llvm::errs() << " -- failed from not 2 seen\n";
                goto nextblock;
              }
              subblock = block2;
              break;
            }
          nextblock:;
          }

          // If no split block was found, try again.
          if (subblock == nullptr)
            goto rnextpair;

          // This branch, `bi2`, splits off the two blocks in
          // (foundTargets-uniqueTargets) from each other.
          auto bi2 = (isAnyBranch(subblock->getTerminator())
                          ? cast<Instruction>(subblock->getTerminator())
                          : nullptr);
          if (!bi2)
            goto rnextpair;

          // Replacing phis needs cond2 here, before any branch, so it is also
          // computed on the path to uniqueTargets[0], where the forward pass
          // never ran `subblock`. Split on it only if that is safe; otherwise
          // fall back to caching which edge was taken.
          if (replacePHIs != nullptr &&
              !safeToRecomputeOnAllPaths(getBranchCondition(bi2), ctx, DT))
            goto rnextpair;

          // Condition cond1 splits off uniqueTargets[0] from
          // the remainder of foundTargets.
          auto cond1 = lookupM(getBranchCondition(bi1), BuilderM);

          if (replacePHIs == nullptr) {
            BasicBlock *staging =
                BasicBlock::Create(oldFunc->getContext(), "staging", newFunc);
            auto stagingIfNeeded = [&](BasicBlock *B) {
              auto edge = std::make_pair(block, B);
              if (done[edge].size() == 1) {
                return *done[edge].begin();
              } else {
                assert(done[edge].size() == 2);
                return staging;
              }
            };
            // Only the forward paths into the two merged targets ran
            // `subblock`, so cond2 is only computed on those paths. Look it up
            // in `staging`, which only they reach: before the branch on cond1
            // it would also be recomputed on the path to uniqueTargets[0],
            // from values the forward pass never computed there, and a
            // recomputed call can throw on them (Julia's `sqrt` does for a
            // negative argument).
            BasicBlock *current = BuilderM.GetInsertBlock();
            auto found = reverseBlockToPrimal.find(current);
            if (found != reverseBlockToPrimal.end())
              reverseBlockToPrimal[staging] = found->second;
            for (auto pair : unwrap_cache[current])
              unwrap_cache[staging].insert(pair);
            for (auto pair : lookup_cache[current])
              lookup_cache[staging].insert(pair);
            BuilderM.CreateCondBr(cond1, stagingIfNeeded(bi1->getSuccessor(0)),
                                  stagingIfNeeded(bi1->getSuccessor(1)));
            BuilderM.SetInsertPoint(staging);
            // Condition cond2 splits off the two blocks in
            // (foundTargets-uniqueTargets) from each other.
            auto cond2 = lookupM(getBranchCondition(bi2), BuilderM);
            BuilderM.CreateCondBr(
                cond2,
                *done[std::make_pair(subblock, bi2->getSuccessor(0))].begin(),
                *done[std::make_pair(subblock, bi2->getSuccessor(1))].begin());
          } else {
            // Condition cond2 splits off the two blocks in
            // (foundTargets-uniqueTargets) from each other.
            auto cond2 = lookupM(getBranchCondition(bi2), BuilderM);
            Value *otherBranch = nullptr;
            for (unsigned i = 0; i < 2; ++i) {
              Value *val = cond1;
              if (i == 1)
                val = BuilderM.CreateNot(val, "anot1_");
              auto edge = std::make_pair(block, bi1->getSuccessor(i));
              if (done[edge].size() == 1) {
                auto found = replacePHIs->find(*done[edge].begin());
                if (found == replacePHIs->end())
                  continue;
                if (&*BuilderM.GetInsertPoint() == found->second) {
                  if (found->second->getNextNode())
                    BuilderM.SetInsertPoint(found->second->getNextNode());
                  else
                    BuilderM.SetInsertPoint(found->second->getParent());
                }
                found->second->replaceAllUsesWith(val);
                found->second->eraseFromParent();
              } else {
                otherBranch = val;
              }
            }

            for (unsigned i = 0; i < 2; ++i) {
              auto edge = std::make_pair(subblock, bi2->getSuccessor(i));
              auto found = replacePHIs->find(*done[edge].begin());
              if (found == replacePHIs->end())
                continue;

              Value *val = cond2;
              if (i == 1)
                val = BuilderM.CreateNot(val, "bnot1_");
              val = BuilderM.CreateAnd(val, otherBranch, "andVal" + Twine(i));
              if (&*BuilderM.GetInsertPoint() == found->second) {
                if (found->second->getNextNode())
                  BuilderM.SetInsertPoint(found->second->getNextNode());
                else
                  BuilderM.SetInsertPoint(found->second->getParent());
              }
              found->second->replaceAllUsesWith(val);
              found->second->eraseFromParent();
            }
          }

          return;
        }
      }
    rnextpair:;
    }
  }

  BasicBlock *forwardBlock = BuilderM.GetInsertBlock();

  if (!isOriginalBlock(*forwardBlock)) {
    forwardBlock = originalForReverseBlock(*forwardBlock);
  }

  for (auto block : blocks) {
    {
      // The original split block must not have a parent with an edge
      // to a block other than to itself, which can reach any targets.
      if (!DT.dominates(block, ctx))
        for (auto P : predecessors(block)) {
          for (auto S : successors(P)) {
            if (S == block)
              continue;
            auto edge = std::make_pair(P, S);
            if (done.find(edge) != done.end() && done[edge].size())
              goto nextpair;
          }
        }

      std::set<BasicBlock *> foundtargets;
      for (BasicBlock *succ : successors(block)) {
        auto edge = std::make_pair(block, succ);
        if (done[edge].size() != 1) {
          goto nextpair;
        }
        BasicBlock *target = *done[edge].begin();
        if (foundtargets.find(target) != foundtargets.end()) {
          goto nextpair;
        }
        foundtargets.insert(target);
      }
      if (foundtargets.size() != targetToPreds.size()) {
        goto nextpair;
      }

      if (forwardBlock == block || DT.dominates(block, forwardBlock)) {
        equivalentTerminator = block->getTerminator();
        goto fast;
      }
    }
  nextpair:;
  }
  goto nofast;

fast:;
  assert(equivalentTerminator);

  if (auto branch = (isAnyBranch(equivalentTerminator)
                         ? cast<Instruction>(equivalentTerminator)
                         : nullptr)) {
    BasicBlock *block = equivalentTerminator->getParent();
    assert(getBranchCondition(branch));

    assert(getBranchCondition(branch)->getType() == T);

    if (replacePHIs == nullptr) {
      if (!(BuilderM.GetInsertBlock()->size() == 0 ||
            !isAnyBranch(&BuilderM.GetInsertBlock()->back()))) {
        llvm::errs() << "newFunc : " << *newFunc << "\n";
        llvm::errs() << "blk : " << *BuilderM.GetInsertBlock() << "\n";
      }
      assert(BuilderM.GetInsertBlock()->size() == 0 ||
             !isAnyBranch(&BuilderM.GetInsertBlock()->back()));
      BuilderM.CreateCondBr(
          lookupM(getBranchCondition(branch), BuilderM),
          *done[std::make_pair(block, branch->getSuccessor(0))].begin(),
          *done[std::make_pair(block, branch->getSuccessor(1))].begin());
    } else {
      for (auto pair : *replacePHIs) {
        Value *phi = lookupM(getBranchCondition(branch), BuilderM);
        Value *val = nullptr;
        if (pair.first ==
            *done[std::make_pair(block, branch->getSuccessor(0))].begin()) {
          val = phi;
        } else if (pair.first ==
                   *done[std::make_pair(block, branch->getSuccessor(1))]
                        .begin()) {
          val = BuilderM.CreateNot(phi);
        } else {
          llvm::errs() << *pair.first->getParent() << "\n";
          llvm::errs() << *pair.first << "\n";
          llvm::errs() << *branch << "\n";
          llvm_unreachable("unknown successor for replacephi");
        }
        if (&*BuilderM.GetInsertPoint() == pair.second) {
          if (pair.second->getNextNode())
            BuilderM.SetInsertPoint(pair.second->getNextNode());
          else
            BuilderM.SetInsertPoint(pair.second->getParent());
        }
        pair.second->replaceAllUsesWith(val);
        pair.second->eraseFromParent();
      }
    }
  } else if (auto si = dyn_cast<SwitchInst>(equivalentTerminator)) {
    BasicBlock *block = equivalentTerminator->getParent();

    IRBuilder<> pbuilder(equivalentTerminator);
    pbuilder.setFastMathFlags(getFast());

    if (replacePHIs == nullptr) {
      SwitchInst *swtch = BuilderM.CreateSwitch(
          lookupM(si->getCondition(), BuilderM),
          *done[std::make_pair(block, si->getDefaultDest())].begin());
      for (auto switchcase : si->cases()) {
        swtch->addCase(
            switchcase.getCaseValue(),
            *done[std::make_pair(block, switchcase.getCaseSuccessor())]
                 .begin());
      }
    } else {
      for (auto pair : *replacePHIs) {
        Value *cas = nullptr;
        for (auto c : si->cases()) {
          if (pair.first ==
              *done[std::make_pair(block, c.getCaseSuccessor())].begin()) {
            cas = c.getCaseValue();
            break;
          }
        }
        if (cas == nullptr) {
          assert(pair.first ==
                 *done[std::make_pair(block, si->getDefaultDest())].begin());
        }
        Value *val = nullptr;
        Value *phi = lookupM(si->getCondition(), BuilderM);

        if (cas) {
          val = BuilderM.CreateICmpEQ(cas, phi);
        } else {
          // default case
          val = ConstantInt::getFalse(pair.second->getContext());
          for (auto switchcase : si->cases()) {
            val = BuilderM.CreateOr(
                val, BuilderM.CreateICmpEQ(switchcase.getCaseValue(), phi));
          }
          val = BuilderM.CreateNot(val);
        }
        if (&*BuilderM.GetInsertPoint() == pair.second) {
          if (pair.second->getNextNode())
            BuilderM.SetInsertPoint(pair.second->getNextNode());
          else
            BuilderM.SetInsertPoint(pair.second->getParent());
        }
        pair.second->replaceAllUsesWith(val);
        pair.second->eraseFromParent();
      }
    }
  } else {
    llvm::errs() << "unknown equivalent terminator\n";
    llvm::errs() << *equivalentTerminator << "\n";
    llvm_unreachable("unknown equivalent terminator");
  }
  return;

nofast:;

  // Two or three targets split by one or two branches are handled above; any
  // other merge is decided from its branch conditions when they can be
  // recomputed, and only otherwise from a cache of the edge taken, which in a
  // loop costs one entry per iteration.
  if (branchByRecomputedPredicates(ctx, BuilderM, targetToPreds, done,
                                   replacePHIs))
    return;

  // if freeing reverseblocks must exist
  assert(reverseBlocks.size());
  LimitContext lctx(/*ReverseLimit*/ reverseBlocks.size() > 0, ctx);
  AllocaInst *cache = createCacheForScope(lctx, T, "", /*shouldFree*/ true);
  SmallVector<BasicBlock *, 4> targets;
  {
    size_t idx = 0;
    // Preserve insertion order so cache stores are emitted deterministically.
    MapVector<BasicBlock * /*storingblock*/,
              std::map<ConstantInt * /*target*/,
                       std::vector<BasicBlock *> /*predecessors*/>>
        storing;
    for (const auto &pair : targetToPreds) {
      for (auto pred : pair.second) {
        storing[pred.first][ConstantInt::get(T, idx)].push_back(pred.second);
      }
      targets.push_back(pair.first);
      ++idx;
    }
    assert(targets.size() > 0);

    // Each predecessor stores the index of its target before its terminator,
    // whether or not it then branches to this block. A predecessor that can
    // also branch elsewhere may be followed, in the same iteration, by another
    // predecessor, which stores a different index into the same slot: a block
    // that either jumps to the merge or goes on to a later arm of it. The slot
    // then holds several values in turn, and the reverse pass must read the
    // last one. With an invariant group on these stores LLVM may take the
    // first one for the value of the slot, and replace the load in the reverse
    // pass by it once the two addresses are the same value, as in a first
    // reverse iteration that loop unrolling peels off.
    for (const auto &pair : storing) {
      bool onlyBranchesHere = hasTerminator(pair.first);
      if (onlyBranchesHere)
        for (BasicBlock *succ : successors(pair.first)) {
          bool recorded = false;
          for (const auto &targpair : pair.second)
            recorded |= is_contained(targpair.second, succ);
          onlyBranchesHere &= recorded;
        }
      if (!onlyBranchesHere) {
        OverwrittenCaches.insert(cache);
        break;
      }
    }

    for (const auto &pair : storing) {
      IRBuilder<> pbuilder(pair.first);

      if (hasTerminator(pair.first))
        pbuilder.SetInsertPoint(pair.first->getTerminator());

      pbuilder.setFastMathFlags(getFast());

      Value *tostore = ConstantInt::get(T, 0);

      if (pair.second.size() == 1) {
        tostore = pair.second.begin()->first;
      } else {
        assert(0 && "multi exit edges not supported");
        exit(1);
        // for(auto targpair : pair.second) {
        //     tostore = pbuilder.CreateOr(tostore, pred);
        //}
      }
      storeInstructionInCache(lctx, pbuilder, tostore, cache);
    }
  }

  bool isi1 = T->isIntegerTy() && cast<IntegerType>(T)->getBitWidth() == 1;
  Value *which = lookupValueFromCache(
      T,
      /*forwardPass*/ isOriginalBlock(*BuilderM.GetInsertBlock()), BuilderM,
      LimitContext(/*reversePass*/ reverseBlocks.size() > 0, ctx), cache, isi1,
      /*available*/ ValueToValueMapTy());
  assert(which);
  assert(which->getType() == T);

  if (replacePHIs == nullptr) {
    if (targetToPreds.size() == 2) {
      assert(BuilderM.GetInsertBlock()->size() == 0 ||
             !isAnyBranch(&BuilderM.GetInsertBlock()->back()));
      BuilderM.CreateCondBr(which, /*true*/ targets[1], /*false*/ targets[0]);
    } else {
      assert(targets.size() > 0);
      auto swit =
          BuilderM.CreateSwitch(which, targets.back(), targets.size() - 1);
      for (unsigned i = 0; i < targets.size() - 1; ++i) {
        swit->addCase(ConstantInt::get(T, i), targets[i]);
      }
    }
  } else {
    for (unsigned i = 0; i < targets.size(); ++i) {
      auto found = replacePHIs->find(targets[i]);
      if (found == replacePHIs->end())
        continue;

      Value *val = nullptr;
      if (targets.size() == 2 && i == 0) {
        val = BuilderM.CreateNot(which);
      } else if (targets.size() == 2 && i == 1) {
        val = which;
      } else {
        val = BuilderM.CreateICmpEQ(ConstantInt::get(T, i), which);
      }
      if (&*BuilderM.GetInsertPoint() == found->second) {
        if (found->second->getNextNode())
          BuilderM.SetInsertPoint(found->second->getNextNode());
        else
          BuilderM.SetInsertPoint(found->second->getParent());
      }
      found->second->replaceAllUsesWith(val);
      found->second->eraseFromParent();
    }
  }
  return;
}

void GradientUtils::computeMinCache() {
  if (EnzymeMinCutCache) {
    // The reverse pass needs each loop's limit, so compute the contexts of
    // loops with a statically known limit now for the limits to be marked as
    // required below. Loops with a dynamic limit are skipped, as creating their
    // limit cache requires the recompute heuristic computed here.
    for (auto BB : originalBlocks) {
      auto L = LI.getLoopFor(BB);
      if (!L || L->getHeader() != BB || loopContexts.count(L))
        continue;
      if (computeLoopLimit(L).first == SE.getCouldNotCompute())
        continue;
      LoopContext lc;
      getContext(BB, lc);
    }

    SetVector<Value *> Recomputes;

    std::map<UsageKey, bool> FullSeen;
    std::map<UsageKey, bool> OneLevelSeen;

    ValueToValueMapTy Available;

    std::map<Loop *, std::set<Instruction *>> LoopAvail;

    for (BasicBlock &BB : *oldFunc) {
      if (notForAnalysis.count(&BB))
        continue;
      auto L = OrigLI->getLoopFor(&BB);

      auto invariant = [&](Value *V) {
        if (isa<Constant>(V))
          return true;
        if (isa<Argument>(V))
          return true;
        if (auto I = dyn_cast<Instruction>(V)) {
          if (!L->contains(OrigLI->getLoopFor(I->getParent())))
            return true;
        }
        return false;
      };
      for (Instruction &I : BB) {
        if (auto PN = dyn_cast<PHINode>(&I)) {
          if (!OrigLI->isLoopHeader(&BB))
            continue;
          if (PN->getType()->isIntegerTy()) {
            bool legal = true;
            SmallPtrSet<Instruction *, 4> Increment;
            for (auto B : PN->blocks()) {
              if (OrigLI->getLoopFor(B) == L) {
                if (auto BO = dyn_cast<BinaryOperator>(
                        PN->getIncomingValueForBlock(B))) {
                  if (BO->getOpcode() == BinaryOperator::Add) {
                    if ((BO->getOperand(0) == PN &&
                         invariant(BO->getOperand(1))) ||
                        (BO->getOperand(1) == PN &&
                         invariant(BO->getOperand(0)))) {
                      Increment.insert(BO);
                    } else {
                      legal = false;
                    }
                  } else if (BO->getOpcode() == BinaryOperator::Sub) {
                    if (BO->getOperand(0) == PN &&
                        invariant(BO->getOperand(1))) {
                      Increment.insert(BO);
                    } else {
                      legal = false;
                    }
                  } else {
                    legal = false;
                  }
                } else {
                  legal = false;
                }
              }
            }
            if (legal) {
              LoopAvail[L].insert(PN);
              for (auto I : Increment)
                LoopAvail[L].insert(I);
            }
          }
        } else if (auto CI = dyn_cast<CallInst>(&I)) {
          StringRef funcName = getFuncNameFromCall(CI);
          if (isAllocationFunction(funcName, TLI)) {
            bool legal = true;
            auto found = rematerializableAllocations.find(CI);
            if (found != rematerializableAllocations.end()) {
              if (found->second.nonRepeatableWritingCall)
                legal = false;
            }
            if (legal)
              Available[CI] = CI;
          }
        }
      }
    }

    SmallPtrSet<Instruction *, 3> NewLoopBoundReq;
    {
      std::deque<Instruction *> LoopBoundRequirements;

      for (auto &context : loopContexts) {
        for (auto val : {context.second.maxLimit, context.second.trueLimit,
                         context.second.entryBound}) {
          if (val)
            if (auto inst = dyn_cast<Instruction>(&*val)) {
              LoopBoundRequirements.push_back(inst);
            }
        }
      }
      SmallPtrSet<Instruction *, 3> Seen;
      while (LoopBoundRequirements.size()) {
        Instruction *val = LoopBoundRequirements.front();
        LoopBoundRequirements.pop_front();
        if (NewLoopBoundReq.count(val))
          continue;
        if (Seen.count(val))
          continue;
        Seen.insert(val);
        if (auto orig = isOriginal(val)) {
          NewLoopBoundReq.insert(orig);
        } else {
          for (auto &op : val->operands()) {
            if (auto inst = dyn_cast<Instruction>(op)) {
              LoopBoundRequirements.push_back(inst);
            }
          }
        }
      }
      for (auto inst : NewLoopBoundReq) {
        OneLevelSeen[UsageKey(inst, QueryType::Primal)] = true;
        FullSeen[UsageKey(inst, QueryType::Primal)] = true;
      }
    }

    auto minCutMode = (mode == DerivativeMode::ReverseModePrimal ||
                       mode == DerivativeMode::ReverseModeCombined)
                          ? DerivativeMode::ReverseModeGradient
                          : mode;

    // Even if the primal of a value is not needed directly by its users, a
    // constant value that is put into an active aggregate is part of the shadow
    // of that aggregate, which the reverse pass may build from it. So the
    // primal is needed itself wherever that shadow is, whether it is cached or
    // recomputed.
    // TODO(wsmoses): extend this to separate caching decisions for
    // primal and shadow
    auto usedInNeededShadow = [&](Instruction *I) {
      if (!isConstantValue(I) || TR.allFloat(I))
        return false;
      SmallVector<Instruction *, 1> todo;
      todo.push_back(I);
      while (todo.size()) {
        auto cur = todo.pop_back_val();
        for (auto u : cur->users()) {
          if (!isa<InsertValueInst>(u) && !isa<InsertElementInst>(u) &&
              !isa<ExtractValueInst>(u) && !isa<ExtractElementInst>(u))
            continue;
          auto I2 = cast<Instruction>(u);
          if (isConstantValue(I2))
            todo.push_back(I2);
          else if (DifferentialUseAnalysis::is_value_needed_in_reverse<
                       QueryType::Shadow>(this, I2, minCutMode, FullSeen,
                                          notForAnalysis))
            return true;
        }
      }
      return false;
    };

    for (BasicBlock &BB : *oldFunc) {
      if (notForAnalysis.count(&BB))
        continue;
      ValueToValueMapTy Available2;
      for (auto a : Available)
        Available2[a.first] = a.second;
      for (Loop *L = OrigLI->getLoopFor(&BB); L != nullptr;
           L = L->getParentLoop()) {
        for (auto v : LoopAvail[L]) {
          Available2[v] = v;
        }
      }
      for (Instruction &I : BB) {
        if (!legalRecompute(&I, Available2, nullptr)) {
          if (DifferentialUseAnalysis::is_value_needed_in_reverse<
                  QueryType::Primal, /*OneLevel*/ false,
                  /*CachedPHIs*/ true>(this, &I, minCutMode, FullSeen,
                                       notForAnalysis)) {
            bool oneneed = DifferentialUseAnalysis::is_value_needed_in_reverse<
                QueryType::Primal,
                /*OneLevel*/ true>(this, &I, minCutMode, OneLevelSeen,
                                   notForAnalysis);

            bool shadowOneNeed = !oneneed && usedInNeededShadow(&I);

            if (oneneed || shadowOneNeed) {
              knownRecomputeHeuristic[&I] = false;
              verifiedNoCacheWholeAllocation.clear();

              CountTrackedPointers T(I.getType());
              assert(!T.derived);
            } else {
              Recomputes.insert(&I);
            }
          }
        }
      }
    }

    SetVector<Value *> Intermediates;
    SetVector<Value *> Required;
    std::deque<Value *> todo(Recomputes.begin(), Recomputes.end());

    // Whether V is a rematerializable allocation, a pointer into one, or a
    // value loaded through such a pointer.
    auto fromRematerializable = [&](Value *V) {
      while (!rematerializableAllocations.count(V)) {
        Value *ptr = V;
        if (auto LI = dyn_cast<LoadInst>(V))
          ptr = LI->getPointerOperand();
        else if (!V->getType()->isPointerTy())
          return false;
        Value *base = getBaseObject(ptr);
        if (base == V)
          return false;
        V = base;
      }
      return true;
    };

    // A cycle through a rematerializable allocation and its stores can leave
    // provisional false entries in FullSeen: a value reached while a load that
    // needs it was still being decided stays unneeded when that load turns out
    // to be needed. The allocation, the pointers into it and the loads of it
    // must stay connected to the stored values in the cache graph, so ask for
    // them again without those entries. The value a query starts from is always
    // decided correctly, and if it is not needed, neither is any value the
    // query visited. So the false entries of such a query are kept for the next
    // one, and those of a query that found a need are dropped.
    std::map<UsageKey, bool> ExactSeen;
    auto neededFromScratch = [&](Value *V) {
      if (ExactSeen.empty())
        for (auto &entry : FullSeen)
          if (entry.second)
            ExactSeen.insert(entry);
      if (!DifferentialUseAnalysis::is_value_needed_in_reverse<
              QueryType::Primal, /*OneLevel*/ false,
              /*CachedPHIs*/ true>(this, V, minCutMode, ExactSeen,
                                   notForAnalysis))
        return false;
      for (auto it = ExactSeen.begin(); it != ExactSeen.end();) {
        if (it->second) {
          FullSeen[it->first] = true;
          ++it;
        } else {
          it = ExactSeen.erase(it);
        }
      }
      return true;
    };

    while (todo.size()) {
      Value *V = todo.front();
      todo.pop_front();
      if (Intermediates.count(V))
        continue;
      bool multiLevel = DifferentialUseAnalysis::is_value_needed_in_reverse<
          QueryType::Primal, /*OneLevel*/ false,
          /*CachedPHIs*/ true>(this, V, minCutMode, FullSeen, notForAnalysis);
      if (!multiLevel && fromRematerializable(V))
        multiLevel = neededFromScratch(V);
      if (!multiLevel) {
        continue;
      }
      if (!Recomputes.count(V)) {
        ValueToValueMapTy Available2;
        for (auto a : Available)
          Available2[a.first] = a.second;
        for (Loop *L = OrigLI->getLoopFor(cast<Instruction>(V)->getParent());
             L != nullptr; L = L->getParentLoop()) {
          for (auto v : LoopAvail[L]) {
            Available2[v] = v;
          }
        }
        if (!legalRecompute(V, Available2, nullptr)) {
          // if not legal to recompute, we would've already explicitly marked
          // this for caching if it was needed in reverse pass
          continue;
        }
      }
      Intermediates.insert(V);
      bool singleLevel = DifferentialUseAnalysis::is_value_needed_in_reverse<
          QueryType::Primal, /*OneLevel*/ true>(this, V, minCutMode,
                                                OneLevelSeen, notForAnalysis);
      if (singleLevel || usedInNeededShadow(cast<Instruction>(V))) {
        Required.insert(V);
      } else {
        DifferentialUseAnalysis::forEachDifferentialUser(
            [&](Value *V2) { todo.push_back(V2); }, this, V);
      }
    }

    SetVector<Value *> MinReq;
    DifferentialUseAnalysis::minCut(oldFunc->getParent()->getDataLayout(),
                                    *OrigLI, Recomputes, Intermediates,
                                    Required, MinReq, this, TLI);
    SmallPtrSet<Value *, 5> NeedGraph;

    for (Value *V : MinReq) {
      NeedGraph.insert(V);
      DifferentialUseAnalysis::pushLoopyPHIPreheader(this, V, Intermediates,
                                                     todo);
    }
    for (Value *V : Required) {
      todo.push_back(V);
    }
    while (todo.size()) {
      Value *V = todo.front();
      todo.pop_front();
      if (NeedGraph.count(V))
        continue;
      NeedGraph.insert(V);
      DifferentialUseAnalysis::pushLoopyPHIPreheader(this, V, Intermediates,
                                                     todo);
      auto I = dyn_cast<Instruction>(V);
      if (!I)
        continue;
      for (auto &V2 : I->operands()) {
        if (Intermediates.count(V2)) {
          todo.push_back(V2);
        }
      }
      auto found = rematerializableAllocations.find(I);
      if (found != rematerializableAllocations.end()) {
        for (auto store : found->second.stores) {
          for (auto &operand : store->operands()) {
            if (Intermediates.count(operand)) {
              todo.push_back(operand);
            }
          }
        }
      }
    }

    for (auto V : Intermediates) {
      knownRecomputeHeuristic[V] = !MinReq.count(V);
      verifiedNoCacheWholeAllocation.clear();
      if (!MinReq.count(V) && NeedGraph.count(V)) {
        if (auto CI = dyn_cast<CallInst>(V))
          if (getFuncNameFromCall(CI) == "julia.call")
            assert(0);

        ValueToValueMapTy Available2;
        for (auto a : Available)
          Available2[a.first] = a.second;
        for (Loop *L = OrigLI->getLoopFor(cast<Instruction>(V)->getParent());
             L != nullptr; L = L->getParentLoop()) {
          for (auto v : LoopAvail[L]) {
            Available2[v] = v;
          }
        }
        assert(legalRecompute(V, Available2, nullptr));
      }
      if (!NeedGraph.count(V)) {
        assert(!MinReq.count(V));
        unnecessaryIntermediates.insert(cast<Instruction>(V));
      }

      if (NeedGraph.count(V) && MinReq.count(V)) {
        CountTrackedPointers T(V->getType());
        if (T.derived) {
          std::string str;
          raw_string_ostream ss(str);
          ss << "Illegal cached pointer: " << *V << "\n";
          if (CustomErrorHandler) {
            CustomErrorHandler(str.c_str(), wrap((Value *)V),
                               ErrorType::InternalError, nullptr, nullptr,
                               nullptr);
          } else {
            EmitFailure(
                "CachedPointerError", cast<Instruction>(V)->getDebugLoc(),
                cast<Instruction>(V)->getParent()->getParent(), ss.str());
          }
        }
      }
    }
  }
  if (rematerializableAllocations.size()) {

    // We iterate through the instructions here to ensure a consistent order for
    // the analysis results.
    for (auto &BB : *oldFunc) {
      for (auto &I : BB) {
        auto found = rematerializableAllocations.find(&I);
        if (found == rematerializableAllocations.end())
          continue;
        DifferentialUseAnalysis::SettledUses Seen(*this);
        bool primalNeededInReverse =
            DifferentialUseAnalysis::is_value_needed_in_reverse<
                QueryType::Primal>(this, &I, mode, Seen, notForAnalysis);

        {
          auto found = knownRecomputeHeuristic.find(&I);
          if (found != knownRecomputeHeuristic.end() && !found->second) {
            primalNeededInReverse = true;
          }
        }

        if (primalNeededInReverse && !needsCacheWholeAllocation(&I)) {
          allocationsToBeRematerialized.insert(&I);
        }
      }
    }
  }
}

bool GradientUtils::isOriginalBlock(const BasicBlock &BB) const {
  for (auto A : originalBlocks) {
    if (A == &BB)
      return true;
  }
  return false;
}

void GradientUtils::eraseFictiousPHIs() {
  {
    for (auto P : rematerializedPrimalOrShadowAllocations) {
      Value *replacement =
          getUndefinedValueForType(*oldFunc->getParent(), P->getType());
      P->replaceAllUsesWith(replacement);
      erase(P);
    }
  }
  SmallVector<std::pair<PHINode *, Value *>, 4> phis;
  for (auto pair : fictiousPHIs)
    phis.emplace_back(pair.first, pair.second);
  fictiousPHIs.clear();

  for (auto pair : phis) {
    auto pp = pair.first;
    if (pp->getNumUses() != 0) {
      bool skip = false;
      assert(isa<Instruction>(pair.second));
      auto *I = dyn_cast<Instruction>(pair.second);
      if (!OrigDT->isReachableFromEntry(I->getParent())) {
        skip = true;
      }

      if (!skip) {
        std::string str;
        raw_string_ostream ss(str);
        ss << "Illegal replace ficticious phi for: " << *pp << " of "
           << *pair.second << "\n";
        for (auto U : pp->users()) {
          ss << "  user: " << *U << "\n";
        }
        if (CustomErrorHandler) {
          CustomErrorHandler(str.c_str(), wrap(pp), ErrorType::InternalError,
                             nullptr, nullptr, nullptr);
        } else {
          ss << " newFunc:\n" << *newFunc << "\n";
          EmitFailure("IllegalReplacePHI", I->getDebugLoc(), I, str);
        }
      }
      Value *replacement =
          getUndefinedValueForType(*oldFunc->getParent(), pp->getType());
      pp->replaceAllUsesWith(replacement);
    }
    erase(pp);
  }
}

void GradientUtils::forceActiveDetection() {

  TimeTraceScope timeScope("Activity Analysis", oldFunc->getName());

  for (auto &Arg : oldFunc->args()) {
    ATA->isConstantValue(TR, &Arg);
  }

  for (BasicBlock &BB : *oldFunc) {
    for (Instruction &I : BB) {
      bool const_inst = ATA->isConstantInstruction(TR, &I);
      bool const_value = ATA->isConstantValue(TR, &I);
      if (EnzymePrintActivity)
        llvm::errs() << I << " cv=" << const_value << " ci=" << const_inst
                     << "\n";
    }
  }

  // The caller of a function that is called through a pointer cannot tell which
  // address it gives back before the program runs. Compare the two then. Julia
  // has its own calls through pointers and its own error for this.
  if (!runtimeActivity && !CustomErrorHandler &&
      Logic.Addresses.canBeConstant(*this))
    runtimeActivity = true;
}

bool GradientUtils::isConstantValue(Value *val) const {
  if (auto inst = dyn_cast<Instruction>(val)) {
    (void)inst;
    assert(inst->getParent()->getParent() == oldFunc);
    return ATA->isConstantValue(TR, val);
  }

  if (auto arg = dyn_cast<Argument>(val)) {
    (void)arg;
    assert(arg->getParent() == oldFunc);
    return ATA->isConstantValue(TR, val);
  }

  //! Functions must be false so we can replace function with augmentation,
  //! fallback to analysis
  if (isa<Function>(val) || isa<InlineAsm>(val) || isa<Constant>(val) ||
      isa<UndefValue>(val) || isa<MetadataAsValue>(val)) {
    // llvm::errs() << "calling icv on: " << *val << "\n";
    return ATA->isConstantValue(TR, val);
  }

  if (auto gv = dyn_cast<GlobalVariable>(val)) {
    if (hasMetadata(gv, "enzyme_shadow"))
      return false;
    if (auto md = gv->getMetadata("enzyme_activity_value")) {
      auto res = cast<MDString>(md->getOperand(0))->getString();
      if (res == "const")
        return true;
      if (res == "active")
        return false;
    }
    if (EnzymeNonmarkedGlobalsInactive)
      return true;
    goto err;
  }
  if (isa<GlobalValue>(val)) {
    if (EnzymeNonmarkedGlobalsInactive)
      return true;
    goto err;
  }

err:;
  llvm::errs() << *oldFunc << "\n";
  llvm::errs() << *newFunc << "\n";
  llvm::errs() << *val << "\n";
  llvm::errs() << "  unknown did status attribute\n";
  assert(0 && "bad");
  exit(1);
}

bool GradientUtils::isConstantInstruction(const Instruction *inst) const {
  assert(inst->getParent()->getParent() == oldFunc);
  return ATA->isConstantInstruction(TR, const_cast<Instruction *>(inst));
}

bool GradientUtils::getContext(llvm::BasicBlock *BB, LoopContext &lc) {
  return CacheUtility::getContext(BB, lc,
                                  /*ReverseLimit*/ reverseBlocks.size() > 0);
}

void GradientUtils::forceAugmentedReturns() {
  assert(TR.getFunction() == oldFunc);

  // Pass 1: create BB-level contexts for the whole loop/function
  for (BasicBlock &oBB : *oldFunc) {
    if (notForAnalysis.find(&oBB) != notForAnalysis.end())
      continue;
    LoopContext LC;
    getContext(cast<BasicBlock>(getNewFromOriginal(&oBB)), LC);
  }

  // Pass 2: instruction processing
  for (BasicBlock &oBB : *oldFunc) {
    if (notForAnalysis.find(&oBB) != notForAnalysis.end())
      continue;

    for (Instruction &I : oBB) {
      Instruction *inst = &I;

      if (inst->getType()->isEmptyTy() || inst->getType()->isVoidTy())
        continue;

      if (mode == DerivativeMode::ForwardMode ||
          mode == DerivativeMode::ForwardModeSplit ||
          mode == DerivativeMode::ForwardModeError) {
        if (!isConstantValue(inst)) {
          IRBuilder<> BuilderZ(inst);
          getForwardBuilder(BuilderZ);
#if LLVM_VERSION_MAJOR >= 18
          auto It = BuilderZ.GetInsertPoint();
          It.setHeadBit(true);
          BuilderZ.SetInsertPoint(It);
#endif
          Type *antiTy = getShadowType(inst->getType());
          PHINode *anti =
              BuilderZ.CreatePHI(antiTy, 1, inst->getName() + "'dual_phi");
          invertedPointers.insert(std::make_pair(
              (const Value *)inst, InvertedPointerVH(this, anti)));
        }
        continue;
      }

      // Handle llvm.julia.gc_preserve_begin before the pointer check: it
      // returns an unsized token (for which TR.anyPointer is false), but
      // reverse-mode lowering still needs a placeholder in invertedPointers.
      if (mode == DerivativeMode::ReverseModeGradient ||
          mode == DerivativeMode::ReverseModeCombined) {
        if (auto *op = dyn_cast<CallInst>(inst)) {
          Function *called = op->getCalledFunction();
          if (called && called->getName() == "llvm.julia.gc_preserve_begin") {
            IRBuilder<> BuilderZ(inst);
            getForwardBuilder(BuilderZ);
            auto anti = BuilderZ.CreateCall(called, ArrayRef<Value *>(),
                                            op->getName() + "'ip");
            anti->setDebugLoc(getNewFromOriginal(op->getDebugLoc()));
            invertedPointers.insert(std::make_pair(
                (const Value *)inst, InvertedPointerVH(this, anti)));
            continue;
          }
        }
      }

      if (inst->getType()->isFPOrFPVectorTy())
        continue; //! op->getType()->isPointerTy() &&
                  //! !op->getType()->isIntegerTy()) {

      if (!TR.anyPointer(inst))
        continue;

      if (asLoadOrMaskedLoad(inst)) {
        if (isConstantValue(inst))
          continue;
        IRBuilder<> BuilderZ(inst);
        getForwardBuilder(BuilderZ);
#if LLVM_VERSION_MAJOR >= 18
        auto It = BuilderZ.GetInsertPoint();
        It.setHeadBit(true);
        BuilderZ.SetInsertPoint(It);
#endif
        Type *antiTy = getShadowType(inst->getType());
        PHINode *anti =
            BuilderZ.CreatePHI(antiTy, 1, inst->getName() + "'il_phi");
        invertedPointers.insert(
            std::make_pair((const Value *)inst, InvertedPointerVH(this, anti)));
        continue;
      }

      if (isa<IntrinsicInst>(inst) ||
          !isa<CallInst, AtomicCmpXchgInst, AtomicRMWInst, VAArgInst,
               LandingPadInst>(inst)) {
        continue;
      }

      if (isConstantValue(inst)) {
        continue;
      }

      IRBuilder<> BuilderZ(inst);
      getForwardBuilder(BuilderZ);
#if LLVM_VERSION_MAJOR >= 18
      auto It = BuilderZ.GetInsertPoint();
      It.setHeadBit(true);
      BuilderZ.SetInsertPoint(It);
#endif

      // Shadow allocations must strictly preceede the primal, lest Julia have
      // GC issues. Consider the following: %r = gc_alloc() init %r
      // ...
      // if the shadow did not preceed
      // %r = gc_alloc()
      // %dr = gc_alloc()
      // zero %dr
      // init %r, %dr
      // ...
      // After %r, before %dr the %r memory would be uninit, so the allocator
      // inside %dr would hit garbage and segfault. However, by having the %dr
      // first, then it will be zero'd before the %r allocation, preventing the
      // issue.
      if (isAllocationCall(inst, TLI)) {
        BuilderZ.SetInsertPoint(getNewFromOriginal(inst));
#if LLVM_VERSION_MAJOR >= 18
        auto It = BuilderZ.GetInsertPoint();
        It.setHeadBit(true);
        BuilderZ.SetInsertPoint(It);
#endif
      }
      Type *antiTy = getShadowType(inst->getType());

      PHINode *anti =
          BuilderZ.CreatePHI(antiTy, 1, inst->getName() + "'ip_phi");
      if (hasNoCache(inst)) {
        anti->setMetadata("enzyme_nocache",
                          MDNode::get(inst->getContext(), {}));
      }
      anti->setDebugLoc(getNewFromOriginal(inst->getDebugLoc()));
      invertedPointers.insert(
          std::make_pair((const Value *)inst, InvertedPointerVH(this, anti)));

      if (isAllocationCall(inst, TLI)) {
        anti->setName(inst->getName() + "'mi");
      }
    }
  }
}

void InvertedPointerVH::deleted() {
  llvm::errs() << *gutils->oldFunc << "\n";
  llvm::errs() << *gutils->newFunc << "\n";
  gutils->dumpPointers();
  llvm::errs() << **this << "\n";
  assert(0 && "erasing something in invertedPointers map");
}

void SubTransferHelper(GradientUtils *gutils, DerivativeMode mode,
                       Type *secretty, Intrinsic::ID intrinsic,
                       unsigned dstalign, unsigned srcalign, unsigned offset,
                       bool dstConstant, Value *shadow_dst, Value *primal_dst,
                       bool srcConstant, Value *shadow_src, Value *primal_src,
                       Value *length, Value *isVolatile, llvm::CallInst *MTI,
                       bool allowForward, bool shadowsLookedUp,
                       bool backwardsShadow) {
  // TODO offset
  if (secretty) {
    // no change to forward pass if represents floats
    if (mode == DerivativeMode::ReverseModeGradient ||
        mode == DerivativeMode::ReverseModeCombined ||
        mode == DerivativeMode::ForwardModeSplit) {
      IRBuilder<> Builder2(MTI);
      if (mode == DerivativeMode::ForwardModeSplit)
        gutils->getForwardBuilder(Builder2);
      else
        gutils->getReverseBuilder(Builder2);

      // If the src is constant simply zero d_dst and don't propagate to d_src
      // (which thus == src and may be illegal)
      if (srcConstant) {
        // Don't zero in forward mode.
        if (mode != DerivativeMode::ForwardModeSplit) {

          Value *args[] = {
              shadowsLookedUp ? shadow_dst
                              : gutils->lookupM(shadow_dst, Builder2),
              ConstantInt::get(Type::getInt8Ty(MTI->getContext()), 0),
              gutils->lookupM(length, Builder2),
              ConstantInt::getFalse(MTI->getContext())};

          // The shadow of memory that turns out to be inactive when the program
          // runs is that memory itself, which must keep its data.
          if (gutils->runtimeActivity && primal_dst)
            args[2] = Builder2.CreateSelect(
                Builder2.CreateICmpEQ(
                    args[0], shadowsLookedUp
                                 ? primal_dst
                                 : gutils->lookupM(primal_dst, Builder2)),
                Constant::getNullValue(args[2]->getType()), args[2]);

          if (args[0]->getType()->isIntegerTy())
            args[0] = Builder2.CreateIntToPtr(args[0],
                                              getInt8PtrTy(MTI->getContext()));
          if (offset != 0)
            args[0] = Builder2.CreateConstInBoundsGEP1_64(
                Type::getInt8Ty(args[0]->getContext()), args[0], offset);

          Type *tys[] = {args[0]->getType(), args[2]->getType()};
          auto memsetIntr = getIntrinsicDeclaration(
              MTI->getParent()->getParent()->getParent(), Intrinsic::memset,
              tys);
          auto cal = Builder2.CreateCall(memsetIntr, args);
          cal->setCallingConv(memsetIntr->getCallingConv());
          if (dstalign != 0) {
            cal->addParamAttr(0, Attribute::getWithAlignment(MTI->getContext(),
                                                             Align(dstalign)));
          }
        }

      } else {
        auto dsto =
            (shadowsLookedUp || mode == DerivativeMode::ForwardModeSplit)
                ? shadow_dst
                : gutils->lookupM(shadow_dst, Builder2);
        Value *dst_inactive = nullptr;
        if (gutils->runtimeActivity) {
          if (primal_dst) {
            Value *primal_dsto =
                (shadowsLookedUp || mode == DerivativeMode::ForwardModeSplit)
                    ? primal_dst
                    : gutils->lookupM(primal_dst, Builder2);
            dst_inactive = Builder2.CreateICmpEQ(dsto, primal_dsto);
          } else {
            dst_inactive = ConstantInt::getFalse(Builder2.getContext());
          }
        }
        if (dsto->getType()->isIntegerTy())
          dsto =
              Builder2.CreateIntToPtr(dsto, getInt8PtrTy(dsto->getContext()));
        unsigned dstaddr =
            cast<PointerType>(dsto->getType())->getAddressSpace();
        if (offset != 0) {
          dsto = Builder2.CreateConstInBoundsGEP1_64(
              Type::getInt8Ty(dsto->getContext()), dsto, offset);
        }
        auto srco =
            (shadowsLookedUp || mode == DerivativeMode::ForwardModeSplit)
                ? shadow_src
                : gutils->lookupM(shadow_src, Builder2);
        Value *src_inactive = nullptr;
        if (gutils->runtimeActivity) {
          if (srcConstant) {
            src_inactive = ConstantInt::getTrue(Builder2.getContext());
          } else {
            Value *primal_srco =
                (shadowsLookedUp || mode == DerivativeMode::ForwardModeSplit)
                    ? primal_src
                    : gutils->lookupM(primal_src, Builder2);
            src_inactive = Builder2.CreateICmpEQ(srco, primal_srco);
          }
        }
        if (mode != DerivativeMode::ForwardModeSplit)
          dsto = Builder2.CreatePointerCast(dsto,
                                            getPointerType(secretty, dstaddr));
        if (srco->getType()->isIntegerTy())
          srco =
              Builder2.CreateIntToPtr(srco, getInt8PtrTy(srco->getContext()));
        unsigned srcaddr =
            cast<PointerType>(srco->getType())->getAddressSpace();
        if (offset != 0) {
          srco = Builder2.CreateConstInBoundsGEP1_64(
              Type::getInt8Ty(srco->getContext()), srco, offset);
        }
        if (mode != DerivativeMode::ForwardModeSplit)
          srco = Builder2.CreatePointerCast(srco,
                                            getPointerType(secretty, srcaddr));

        if (mode == DerivativeMode::ForwardModeSplit) {
          MaybeAlign dalign;
          if (dstalign)
            dalign = MaybeAlign(dstalign);
          MaybeAlign salign;
          if (srcalign)
            salign = MaybeAlign(srcalign);

          if (intrinsic == Intrinsic::memmove) {
            Builder2.CreateMemMove(dsto, dalign, srco, salign, length);
          } else {
            Builder2.CreateMemCpy(dsto, dalign, srco, salign, length);
          }
        } else {
          SmallVector<Value *, 5> args = {
              Builder2.CreatePointerCast(dsto,
                                         getPointerType(secretty, dstaddr)),
              Builder2.CreatePointerCast(srco,
                                         getPointerType(secretty, srcaddr)),
              Builder2.CreateUDiv(
                  gutils->lookupM(length, Builder2),
                  ConstantInt::get(length->getType(),
                                   Builder2.GetInsertBlock()
                                           ->getParent()
                                           ->getParent()
                                           ->getDataLayout()
                                           .getTypeAllocSizeInBits(secretty) /
                                       8))};

          if (gutils->runtimeActivity) {
            args.push_back(dst_inactive);
            args.push_back(src_inactive);
          }

          auto dmemcpy = ((intrinsic == Intrinsic::memcpy)
                              ? getOrInsertDifferentialFloatMemcpy
                              : getOrInsertDifferentialFloatMemmove)(
              *MTI->getParent()->getParent()->getParent(), secretty, dstalign,
              srcalign, dstaddr, srcaddr,
              cast<IntegerType>(length->getType())->getBitWidth(),
              gutils->runtimeActivity, gutils->isAtomic(primal_src));
          Builder2.CreateCall(dmemcpy, args);
        }
      }
    }
  } else {

    // if represents pointer or integer type then only need to modify forward
    // pass with the copy
    if ((allowForward && (mode == DerivativeMode::ReverseModePrimal ||
                          mode == DerivativeMode::ReverseModeCombined)) ||
        (backwardsShadow && (mode == DerivativeMode::ReverseModeGradient ||
                             mode == DerivativeMode::ForwardModeSplit))) {
      assert(!shadowsLookedUp);

      // It is questionable how the following case would even occur, but if
      // the dst is constant, we shouldn't do anything extra
      if (dstConstant) {
        return;
      }

      IRBuilder<> BuilderZ(gutils->getNewFromOriginal(MTI));

      // If src is inactive, then we should copy from the regular pointer
      // (i.e. suppose we are copying constant memory representing dimensions
      // into a tensor)
      //  to ensure that the differential tensor is well formed for use
      //  OUTSIDE the derivative generation (as enzyme doesn't need this), we
      //  should also perform the copy onto the differential. Future
      //  Optimization (not implemented): If dst can never escape Enzyme code,
      //  we may omit this copy.
      // no need to update pointers, even if dst is active
      auto dsto = shadow_dst;
      if (dsto->getType()->isIntegerTy())
        dsto = BuilderZ.CreateIntToPtr(dsto, getInt8PtrTy(MTI->getContext()));
      if (offset != 0) {
        dsto = BuilderZ.CreateConstInBoundsGEP1_64(
            Type::getInt8Ty(dsto->getContext()), dsto, offset);
      }
      auto srco = shadow_src;
      if (srco->getType()->isIntegerTy())
        srco = BuilderZ.CreateIntToPtr(srco, getInt8PtrTy(MTI->getContext()));
      if (offset != 0) {
        srco = BuilderZ.CreateConstInBoundsGEP1_64(
            Type::getInt8Ty(srco->getContext()), srco, offset);
      }
      // With runtime activity, memory that is inactive when the program runs is
      // its own shadow. If its ranges overlap, a second move changes its data.
      // (A shadow that is copied in the reverse pass is always an own one.)
      if (gutils->runtimeActivity && primal_dst &&
          intrinsic == Intrinsic::memmove &&
          (mode == DerivativeMode::ReverseModePrimal ||
           mode == DerivativeMode::ReverseModeCombined))
        length = BuilderZ.CreateSelect(
            BuilderZ.CreateICmpEQ(shadow_dst, primal_dst),
            Constant::getNullValue(length->getType()), length);
      Value *args[] = {dsto, srco, length, isVolatile};

      Type *tys[] = {args[0]->getType(), args[1]->getType(),
                     args[2]->getType()};

      auto memtransIntr =
          getIntrinsicDeclaration(gutils->newFunc->getParent(), intrinsic, tys);
      auto cal = BuilderZ.CreateCall(memtransIntr, args);
      // The caller says how the part that is copied here is aligned.
      cal->setAttributes(
          attributesOfPart(*MTI, MaybeAlign(dstalign), MaybeAlign(srcalign)));
      cal->setCallingConv(memtransIntr->getCallingConv());
      cal->setTailCallKind(MTI->getTailCallKind());
    }
  }
}

// Whether call, which only reads through its pointer operand idx, may still
// write storage that operand owns. A readonly operand only promises that the
// callee writes nothing through pointers based on it. A Julia array header is
// such an operand: a callee that fills the array (before Julia 1.11) loads the
// data pointer from the header and writes the elements through it, so the
// header is readonly while the storage the allocation owns is written. The
// callee writes no such storage when it writes no memory that existed before
// the call (read-only-or-throw), or when its body shows that the only owned
// storage it writes belongs to other arguments (getArgumentOwnedStorageWrites).
static bool mayWriteOwnedStorageOfReadOnlyOperand(
    CallInst *call, unsigned idx, TargetLibraryInfo &TLI,
    ArgumentOwnedWritesCache &ownedWrites) {
  if (isLocalReadOnlyOrThrow(call))
    return false;
  auto Callee = call->getCalledFunction();
  if (!Callee || Callee->empty() ||
      Callee->getCallingConv() != call->getCallingConv())
    return true;
  ArgumentOwnedWrites writes;
  if (!getArgumentOwnedStorageWrites(*Callee, TLI, writes, ownedWrites))
    return true;
  for (auto &write : writes)
    if (write.arg == idx)
      return true;
  return false;
}

// Whether allocation V, of type TT, comes with storage of its own that may hold
// pointers, as the elements of a Julia array of arrays before Julia 1.11 or of
// a Julia Memory. A pointer in a plain object leads to memory that the program
// stored there, which has a shadow of its own.
static bool ownsStorageWithPointers(const Instruction *V, const TypeTree &TT) {
  if (isa<AllocaInst>(V))
    return false;
  if (auto CI = dyn_cast<CallInst>(V)) {
    auto name = getFuncNameFromCall(CI);
    if (name == "julia.gc_alloc_obj" || name == "jl_gc_alloc_typed" ||
        name == "ijl_gc_alloc_typed")
      return false;
  }
  // The type of what V's own storage holds is at the third level: V is a
  // pointer, to a pointer, to that storage.
  bool known = false;
  for (const auto &pair : TT.getMapping()) {
    if (pair.first.size() < 3)
      continue;
    if (!pair.second.isFloat() && pair.second != BaseType::Integer)
      return true;
    known = true;
  }
  return !known;
}

/// Note that loads read memory which the reverse pass rebuilds in each
/// iteration of L, if L is not null.
static void
recordRematerializedLoads(DenseMap<const LoadInst *, Loop *> &rematerialized,
                          ArrayRef<LoadInst *> loads, Loop *L) {
  if (!L)
    return;
  for (auto load : loads) {
    Loop *&known = rematerialized[load];
    if (!known || known->contains(L))
      known = L;
  }
}

void GradientUtils::computeForwardingProperties(
    Instruction *V, ArgumentOwnedWritesCache &ownedWrites) {
  if (!EnzymeRematerialize)
    return;

  // For the piece of memory V allocated within this scope, it will be
  // initialized in some way by the (augmented) forward pass. Loads and other
  // load-like operations will either require the allocation V itself to be
  // preserved for the reverse pass, or alternatively the tape for those
  // operations.
  //
  // Instead, we ask here whether or not we can restore the memory state of V in
  // the reverse pass by recreating all of the stores and store-like operations
  // into the V prior to their load-like uses.
  //
  // Notably, we only need to preserve the ability to reload any values actually
  // used in the reverse pass.

  std::map<UsageKey, bool> Seen;
  bool primalNeededInReverse =
      DifferentialUseAnalysis::is_value_needed_in_reverse<QueryType::Primal>(
          this, V, DerivativeMode::ReverseModeGradient, Seen, notForAnalysis);

  SmallVector<LoadInst *, 1> loads;
  SmallVector<LoadLikeCall, 1> loadLikeCalls;
  SmallPtrSet<Instruction *, 1> stores;
  SetVector<Instruction *> storingOps;
  SmallPtrSet<Instruction *, 1> frees;
  SmallPtrSet<IntrinsicInst *, 1> LifetimeStarts;
  bool promotable = true;
  bool shadowpromotable = true;

  CallInst *nonRepeatableWritingCall = nullptr;
  SmallVector<Instruction *, 1> shadowPointerLoads;
  // Calls that read pointers of V and may also replace them.
  SmallPtrSet<Instruction *, 1> replacesPointersItReads;
  // A call that runs a custom rule which only looks at the shadow of V.
  CallInst *ruleLooksAtShadow = nullptr;
  // A call that runs a custom rule which may keep the address of V.
  CallInst *ruleKeepsAddress = nullptr;

  std::set<std::pair<Instruction *, Value *>> seen;
  SmallVector<std::pair<Instruction *, Value *>, 1> todo;
  for (auto U : V->users())
    if (auto I = dyn_cast<Instruction>(U))
      todo.push_back(std::make_pair(I, V));
  while (todo.size()) {
    auto tup = todo.back();
    Instruction *cur = tup.first;
    Value *prev = tup.second;
    todo.pop_back();
    if (seen.count(tup))
      continue;
    seen.insert(tup);
    if (notForAnalysis.count(cur->getParent()))
      continue;
    if (isPointerArithmeticInst(cur)) {
      if (auto phi = dyn_cast<PHINode>(cur)) {
        auto loop = OrigLI->getLoopFor(phi->getParent());
        if (loop && loop->getHeader() == phi->getParent() &&
            loop->contains(V)) {
          for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
            if (phi->getIncomingValue(i) != prev ||
                !loop->contains(phi->getIncomingBlock(i)))
              continue;
            // Loop replay keeps one current instance of each allocation.
            // A backedge carries the previous instance: rebuilding the current
            // one would make its initialization and reverse users read that
            // instance instead, potentially before its stores have run.
            EmitWarning("NotPromotable", *cur, " Could not promote allocation ",
                        *V, " carried across a loop backedge by ", *cur);
            promotable = false;
            shadowpromotable = false;
            break;
          }
          if (!promotable)
            break;
        }
      }
      for (auto u : cur->users()) {
        if (auto I = dyn_cast<Instruction>(u))
          todo.push_back(std::make_pair(I, (Value *)cur));
      }
    } else if (auto load = dyn_cast<LoadInst>(cur)) {

      // If loaded value is an int or pointer, may need
      // to preserve initialization within the primal.
      auto TT = TR.queryOrTrueType(load)[{-1}];
      if (!TT.isFloat()) {
        shadowPointerLoads.push_back(cur);
      }
      loads.push_back(load);

      if (EnzymeJuliaAddrLoad && load->getType()->isPointerTy() &&
          load->getType()->getPointerAddressSpace() == 13)
        for (auto u : load->users())
          if (auto I = dyn_cast<Instruction>(u))
            todo.push_back(std::make_pair(I, (Value *)load));
    } else if (auto store = dyn_cast<StoreInst>(cur)) {
      // TODO only add store to shadow iff non float type
      if (store->getValueOperand() == prev) {
        EmitWarning("NotPromotable", *cur, " Could not promote allocation ", *V,
                    " due to capturing store ", *cur);
        promotable = false;
        shadowpromotable = false;
        break;
      } else {
        stores.insert(store);
        storingOps.insert(store);
      }
    } else if (auto II = dyn_cast<IntrinsicInst>(cur)) {
      if (II->getCalledFunction()->getName() == "llvm.enzyme.lifetime_start") {
        LifetimeStarts.insert(II);
      } else if (II->getCalledFunction()->getName() ==
                 "llvm.enzyme.lifetime_end") {
      } else {
        switch (II->getIntrinsicID()) {
        case Intrinsic::lifetime_start:
          LifetimeStarts.insert(II);
          break;
        case Intrinsic::dbg_declare:
        case Intrinsic::dbg_value:
        case Intrinsic::dbg_label:
#if LLVM_VERSION_MAJOR >= 20
        case Intrinsic::fake_use:
#endif
#if LLVM_VERSION_MAJOR <= 16
        case llvm::Intrinsic::dbg_addr:
#endif
        case Intrinsic::lifetime_end:
          break;
        case Intrinsic::memset: {
          stores.insert(II);
          storingOps.insert(II);
          break;
        }
        // TODO memtransfer(cpy/move)
        case Intrinsic::memcpy:
        case Intrinsic::memmove:
        default:
          promotable = false;
          shadowpromotable = false;
          EmitWarning("NotPromotable", *cur, " Could not promote allocation ",
                      *V, " due to unknown intrinsic ", *cur);
          break;
        }
      }
    } else if (auto CI = dyn_cast<CallInst>(cur)) {
      StringRef funcName = getFuncNameFromCall(CI);
      if (isDeallocationFunction(funcName, TLI)) {
        // A second local allocation can be kept for reverse and freed
        // there. An argument has no such local owner. When it is the
        // alternative to V, keep the primal free on the path that takes it.
        // Shadow ownership is checked separately at the free in split mode.
        SmallVector<const Value *, 2> objects;
        getUnderlyingObjects(CI->getArgOperand(0), objects);
        for (auto obj : objects) {
          if (obj == V || isa<ConstantPointerNull>(obj) || isa<Argument>(obj))
            continue;
          promotable = false;
          EmitWarning("NotPromotable", *cur, " Could not promote allocation ",
                      *V, " due to free of a merged pointer ", *cur);
          break;
        }
        frees.insert(CI);
        continue;
      }
      // The allocation arg is the first arg of the write barrier, and the
      // slots of a field write barrier point into it. The capturing store in
      // the children should be handled by forbidding capturing stores
      if (isJuliaWriteBarrier(funcName)) {
        bool isStore = CI->getArgOperand(0) == prev;
        if (isJuliaFieldWriteBarrier(funcName))
          for (unsigned i = 1; i < CI->arg_size(); i += 2)
            isStore |= CI->getArgOperand(i) == prev;
        if (isStore) {
          stores.insert(CI);
        }
        continue;
      }
      if (funcName == "enzyme_zerotype") {
        stores.insert(CI);
        continue;
      }

      size_t idx = 0;
      bool seenLoadLikeCall = false;
#if LLVM_VERSION_MAJOR >= 14
      for (auto &arg : CI->args())
#else
      for (auto &arg : CI->arg_operands())
#endif
      {
        if (arg != prev) {
          idx++;
          continue;
        }
        auto TT = TR.query(prev)[{-1, -1}];

        bool NoCapture = isNoCapture(CI, idx);

        bool ReadOnly = isReadOnly(CI, idx);
        // Whether the call may replace pointers in V, or in storage V owns.
        bool writesPointers = !ReadOnly;

        // Memory that may hold pointers can lead to storage the allocation
        // owns but the operand is not based on, such as the elements of a
        // Julia array, which are reached through the data pointer stored in
        // its header (see EnzymeJuliaAddrLoad above). Rematerializing the
        // allocation recreates that storage without the callee's writes.
        if (ReadOnly && EnzymeJuliaAddrLoad && !CI->onlyReadsMemory() &&
            !(TT == BaseType::Integer || TT.isFloat()) &&
            mayWriteOwnedStorageOfReadOnlyOperand(CI, idx, TLI,
                                                  ownedWrites)) {
          EmitWarning("NotPromotable", *cur, " Allocation ", *V,
                      " may have storage it owns written by readonly operand ",
                      idx, " of ", *cur);
          ReadOnly = false;
          writesPointers = ownsStorageWithPointers(V, TR.query(V));
        }

        bool WriteOnly = isWriteOnly(CI, idx);

        // If the pointer is captured, conservatively assume it is used in
        // nontrivial ways that make both the primal and shadow not promotable.
        if (!NoCapture) {
          shadowpromotable = false;
          promotable = false;
          EmitWarning("NotPromotable", *cur, " Could not promote allocation ",
                      *V, " due to unknown capturing call ", *cur,
                      " at idx=", idx, " prev=", *prev);
          idx++;
          continue;
        }

        // From here on out we can assume the pointer is not captured, and only
        // written to or read from.

        // If we may read from the memory, consider this a load-like call
        // that must have all writes done in preparation for any reverse-pass
        // users.
        if (!WriteOnly) {
          if (!seenLoadLikeCall) {
            loadLikeCalls.push_back(LoadLikeCall(CI, prev));
            seenLoadLikeCall = true;
          }
        }

        // If we may write to memory, we cannot promote if any values
        // need the allocation or any descendants for the reverse pass.
        if (!ReadOnly) {
          // There is an exception for Julia returnRoots which will be
          // separately handled in a GC postprocessing pass. Moreover these
          // values are never `needed` in the reverse pass (just we need to mark
          // those values as being GC'd by the function).
          bool returnRoots = false;
          //    CI->getAttributes().hasParamAttr(idx, "enzymejl_returnRoots") ||
          //    CI->getAttributes().hasParamAttr(idx, "enzymejl_returnRoots_v");
          if (primalNeededInReverse && !returnRoots) {
            promotable = false;
            EmitWarning("NotPromotable", *cur, " Could not promote allocation ",
                        *V, " due to unknown writing call ", *cur);
          }
          if (!nonRepeatableWritingCall)
            nonRepeatableWritingCall = CI;
          storingOps.insert(cur);
        }

        if (!ruleKeepsAddress && Logic.PPC.RuleArgs.keepsPrimal(*CI, idx))
          ruleKeepsAddress = CI;

        // Consider shadow memory now.
        //
        // A custom rule receives the shadow in the forward pass too. Unless it
        // only looks at it there, it must find the same one in the reverse
        // pass.
        if (shadowpromotable && !isConstantValue(V)) {
          auto use = Logic.PPC.RuleArgs.shadowUse(*CI, idx);
          if (use == RuleArguments::Use::Looks) {
            ruleLooksAtShadow = CI;
          } else if (use == RuleArguments::Use::Keeps) {
            shadowpromotable = false;
            EmitWarning("NotPromotable", *cur,
                        " Could not promote shadow allocation ", *V,
                        " which a custom rule may receive from ", *cur);
          }
        }

        // If the memory is all floats, there's no issue, since besides zero
        // initialization nothing should occur for them in the forward pass
        if (TT.isFloat()) {
        } else if (WriteOnly) {
          // Don't need in the case of int/pointer stores, (should be done by
          // fwd pass), and as isFloat above described does not prevent the
          // shadow
        } else {
          shadowPointerLoads.push_back(cur);
          if (writesPointers)
            replacesPointersItReads.insert(CI);
        }

        idx++;
      }

    } else if (auto cmp = dyn_cast<ICmpInst>(cur);
               cmp && isa<ConstantPointerNull>(cmp->getOperand(
                          cmp->getOperand(0) == prev ? 1 : 0))) {
      // A null check on the allocation (e.g. libstdc++'s deallocation path)
      // neither reads, writes, nor captures the memory, so it says nothing
      // about whether the contents can be recreated. Any reallocation is also
      // non-null, so replaying it in the reverse pass yields the same result.
    } else {
      promotable = false;
      shadowpromotable = false;
      EmitWarning("NotPromotable", *cur, " Could not promote allocation ", *V,
                  " due to unknown instruction ", *cur);
    }
  }

  // Find the outermost loop of the allocation/lifetime and of all accesses.
  Loop *AllocationLoop = OrigLI->getLoopFor(V->getParent());
  Loop *outer = AllocationLoop;
  if (LifetimeStarts.size() == 1) {
    outer = OrigLI->getLoopFor((*LifetimeStarts.begin())->getParent());
  }

  for (auto S : stores)
    outer = getAncestor(outer, OrigLI->getLoopFor(S->getParent()));
  for (auto S : storingOps)
    outer = getAncestor(outer, OrigLI->getLoopFor(S->getParent()));
  for (auto LI : loads)
    outer = getAncestor(outer, OrigLI->getLoopFor(LI->getParent()));
  for (auto &LI : loadLikeCalls)
    outer = getAncestor(outer, OrigLI->getLoopFor(LI.loadCall->getParent()));

  // An allocation in a loop is recreated in every iteration of the reverse
  // loop, along with its shadow, so it can only be rematerialized at the scope
  // of that loop.
  if (AllocationLoop && outer != AllocationLoop) {
    EmitWarning("NotPromotable", *V, " Could not promote allocation ", *V,
                " due to use outside of its allocation loop");
    return;
  }

  // Likewise, a pointer that reaches a phi in the header of a loop around that
  // scope from within the loop is carried into a later iteration, where it may
  // be used after the allocation and shadow of its own iteration are gone.
  if (outer) {
    for (auto &[cur, prev] : seen) {
      auto PN = dyn_cast<PHINode>(cur);
      if (!PN || notForAnalysis.count(PN->getParent()))
        continue;
      Loop *PL = OrigLI->getLoopFor(PN->getParent());
      if (!PL || PL->getHeader() != PN->getParent() || !PL->contains(outer))
        continue;
      for (unsigned i = 0; i < PN->getNumIncomingValues(); i++) {
        if (PN->getIncomingValue(i) != prev ||
            !PL->contains(PN->getIncomingBlock(i)))
          continue;
        EmitWarning("NotPromotable", *V, " Could not promote allocation ", *V,
                    " due to use in a later iteration via ", *PN);
        return;
      }
    }
  }

  // Rebuilding V in the reverse pass makes new memory for it, except in
  // combined mode outside of loops. A custom rule that kept the address of V
  // would then read memory that has been given back, so keep V itself instead.
  // An allocation that several iterations of a loop write (outer without
  // AllocationLoop) is left alone: the program overwrites it, and no address
  // can bring back what it held (see separateSlotsOfRuleArguments for the
  // variables that only share a slot). Objects of Julia live for as long as the
  // tape refers to them.
  bool isJuliaObject = EnzymeJuliaAddrLoad && V->getType()->isPointerTy() &&
                       V->getType()->getPointerAddressSpace() == 10;
  bool remadeElsewhere =
      AllocationLoop || (!outer && mode != DerivativeMode::ReverseModeCombined);
  if (ruleKeepsAddress && promotable && isa<CallInst>(V) && !isJuliaObject &&
      remadeElsewhere) {
    promotable = false;
    EmitWarning(
        "NotPromotable", *ruleKeepsAddress, " Could not promote allocation ",
        *V, " whose address a custom rule may keep from ", *ruleKeepsAddress);
  }

  // The reverse of a loop takes a shadow that the primal initializes from the
  // tape, so only outside of loops can each pass have its own. The forward pass
  // frees its own along with the primal, which it cannot where a free may
  // release one of several allocations.
  bool mergedFree = false;
  if (ruleLooksAtShadow)
    for (auto I : frees) {
      SmallVector<const Value *, 2> objects;
      getUnderlyingObjects(cast<CallInst>(I)->getArgOperand(0), objects);
      mergedFree |= objects.size() != 1;
    }
  if (ruleLooksAtShadow && (outer || mergedFree) && shadowpromotable) {
    shadowpromotable = false;
    EmitWarning("NotPromotable", *ruleLooksAtShadow,
                " Could not promote shadow allocation ", *V,
                " which a custom rule receives from ", *ruleLooksAtShadow);
  }

  // May now read pointers for storing into other pointers, or hand the shadow
  // to a custom rule. Therefore we need to pre initialize the shadow.
  bool primalInitializationOfShadow =
      shadowPointerLoads.size() > 0 || ruleLooksAtShadow;

  if (shadowpromotable && !isConstantValue(V)) {
    for (auto LI : shadowPointerLoads) {
      // Is there a store which could occur after the load.
      // This subsequent store would invalidate any loads being re-performed.
      SmallVector<Instruction *, 2> results;
      mayExecuteAfter(results, LI, storingOps, outer);
      for (auto res : results) {
        if (overwritesToMemoryReadBy(&TR, *OrigAA, TLI, *OrigSE, *OrigLI,
                                     *OrigDT, LI, res, outer)) {
          EmitWarning("NotPromotable", *LI,
                      " Could not promote shadow allocation ", *V,
                      " due to pointer load ", *LI,
                      " which does not postdominates store ", *res);
          shadowpromotable = false;
          goto exitL;
        }
      }
    }
    // If there is a store not reproduced in the reverse pass (e.g. as part
    // of a write in a call), and this store is necessary to a pointer load of
    // the shadow, this is not materializable since the load will not return
    // the same value.
    {
      SmallVector<Instruction *, 2> nonReproducedStores;
      for (auto S : storingOps)
        if (!stores.count(S)) {
          SmallVector<Instruction *, 2> results;
          SetVector<Instruction *> shadowPtrLoadSet;
          shadowPtrLoadSet.insert(shadowPointerLoads.begin(),
                                  shadowPointerLoads.end());
          mayExecuteAfter(results, S, shadowPtrLoadSet, outer);
          // A call never executes after itself, but its reverse reads the
          // shadow after its augmented primal stored to it. A callee that
          // appends to a Julia array moves the shadow to larger storage, and
          // its reverse would find a rebuilt shadow on the storage from
          // before, and write past the end of that.
          if (results.empty() && replacesPointersItReads.count(S))
            results.push_back(S);
          if (results.size()) {
            EmitWarning("NotPromotable", *results[0],
                        " Could not promote shadow allocation ", *V,
                        " due to non-reproduced store ", *S,
                        " which may impact pointer load ", *results[0]);
            shadowpromotable = false;
            goto exitL;
          }
        }
    }
  exitL:;
    if (shadowpromotable) {
      // The reverse of a loop makes the shadow of an allocation in it again.
      // The second pass of split Forward has no such loop: it makes the shadow
      // where the program makes the allocation, and stores into it there.
      backwardsOnlyShadows[V] = ShadowRematerializer(
          stores, frees, primalInitializationOfShadow,
          mode == DerivativeMode::ForwardModeSplit ? nullptr : outer);
      // The tape has the shadow of every iteration if the primal initializes
      // it and each iteration allocates one.
      if (!primalInitializationOfShadow || !AllocationLoop)
        recordRematerializedLoads(rematerializedShadowLoads, loads, outer);
    }
  }

  if (!promotable)
    return;

  SmallPtrSet<LoadInst *, 1> rematerializable;

  // We currently require a rematerializable allocation to have
  // all of its loads be able to be performed again. Thus if
  // there is an overwriting store after a load in context,
  // it may no longer be rematerializable.
  for (auto LI : loads) {
    // Is there a store which could occur after the load.
    // In other words
    SmallVector<Instruction *, 2> results;
    mayExecuteAfter(results, LI, storingOps, outer);
    for (auto res : results) {
      if (overwritesToMemoryReadBy(&TR, *OrigAA, TLI, *OrigSE, *OrigLI, *OrigDT,
                                   LI, res, outer)) {
        EmitWarning("NotPromotable", *LI, " Could not promote allocation ", *V,
                    " due to load ", *LI,
                    " which does not postdominates store ", *res);
        return;
      }
    }
    rematerializable.insert(LI);
  }
  for (auto LI : loadLikeCalls) {
    // Is there a store which could occur after the load.
    // In other words
    SmallVector<Instruction *, 2> results;
    mayExecuteAfter(results, LI.loadCall, storingOps, outer);
    for (auto res : results) {
      if (overwritesToMemoryReadBy(&TR, *OrigAA, TLI, *OrigSE, *OrigLI, *OrigDT,
                                   LI.loadCall, res, outer)) {
        EmitWarning("NotPromotable", *LI.loadCall,
                    " Could not promote allocation ", *V,
                    " due to load-like call ", *LI.loadCall,
                    " which does not postdominates store ", *res);
        return;
      }
    }
  }
  rematerializableAllocations[V] = Rematerializer(
      loads, loadLikeCalls, stores, frees, outer, nonRepeatableWritingCall);
  recordRematerializedLoads(rematerializedLoads, loads, outer);
}

BasicBlock *GradientUtils::addReverseBlock(BasicBlock *currentBlock,
                                           Twine const &name, bool forkCache,
                                           bool push) {
  assert(reverseBlocks.size());
  auto found = reverseBlockToPrimal.find(currentBlock);
  assert(found != reverseBlockToPrimal.end());

  SmallVector<BasicBlock *, 4> &vec = reverseBlocks[found->second];
  assert(vec.size());
  if (vec.back() != currentBlock) {
    std::string str;
    raw_string_ostream ss(str);
    ss << "Error adding reverse block:\n";
    ss << "fwdBlock: " << *found->second << "\n";
    ss << "currentBlock: " << *currentBlock << "\n";
    ss << "vec.back(): " << *vec.back() << "\n";
    if (CustomErrorHandler) {
      CustomErrorHandler(str.c_str(), wrap((Value *)currentBlock),
                         ErrorType::InternalError, nullptr, nullptr, nullptr);
    } else {
      DebugLoc loc;
      if (hasTerminator(found->second)) {
        loc = found->second->getTerminator()->getDebugLoc();
      }
      EmitFailure("AddReverseBlockError", loc, found->second->getParent(),
                  ss.str());
    }
  }
  assert(vec.back() == currentBlock);

  BasicBlock *rev =
      BasicBlock::Create(currentBlock->getContext(), name, newFunc);
  rev->moveAfter(currentBlock);
  if (push)
    vec.push_back(rev);
  reverseBlockToPrimal[rev] = found->second;
  if (forkCache) {
    for (auto pair : unwrap_cache[currentBlock])
      unwrap_cache[rev].insert(pair);
    for (auto pair : lookup_cache[currentBlock])
      lookup_cache[rev].insert(pair);
  }
  return rev;
}

void GradientUtils::replaceAWithB(Value *A, Value *B, bool storeInCache) {
  if (A == B)
    return;
  assert(A->getType() == B->getType());

  if (auto iA = dyn_cast<Instruction>(A)) {
    if (unwrappedLoads.find(iA) != unwrappedLoads.end()) {
      auto iB = cast<Instruction>(B);
      unwrappedLoads[iB] = unwrappedLoads[iA];
      unwrappedLoads.erase(iA);
    }
  }

  // Check that the replacement doesn't already exist in the mapping
  // thereby resulting in a conflict.
#ifndef NDEBUG
  if (!isa<UndefValue>(B)) {
    auto found = newToOriginalFn.find(A);
    if (found != newToOriginalFn.end()) {
      auto foundB = newToOriginalFn.find(B);
      assert(foundB == newToOriginalFn.end());
    }
  }
#endif

  CacheUtility::replaceAWithB(A, B, storeInCache);
}

void GradientUtils::erase(Instruction *I) {
  assert(I);
  if (I->getParent()->getParent() != newFunc) {
    llvm::errs() << "newFunc: " << *newFunc << "\n";
    llvm::errs() << "paren: " << *I->getParent()->getParent() << "\n";
    llvm::errs() << "I: " << *I << "\n";
  }
  assert(I->getParent()->getParent() == newFunc);

  // not original, should not contain
  assert(!invertedPointers.count(I));
  // not original, should not contain
  assert(!originalToNewFn.count(I));

  originalToNewFn.erase(I);
  {
    auto found = newToOriginalFn.find(I);
    if (found != newToOriginalFn.end()) {
      Value *orig = found->second;
      newToOriginalFn.erase(found);
      originalToNewFn.erase(orig);
    }
  }
  {
    auto found = UnwrappedWarnings.find(I);
    if (found != UnwrappedWarnings.end()) {
      UnwrappedWarnings.erase(found);
    }
  }
  unwrappedLoads.erase(I);

  // The maps in unwrap_cache and lookup_cache, one per block, drop the entry of
  // a value when the value is deleted, which CacheUtility::erase does below. If
  // I still has uses, which is an error, it first replaces them, and the maps
  // would move the entry to the replacement.
  if (!I->use_empty()) {
    for (auto &pair : unwrap_cache)
      pair.second.erase(I);
    for (auto &pair : lookup_cache)
      pair.second.erase(I);
  }
  CacheUtility::erase(I);
}

void GradientUtils::eraseWithPlaceholder(Instruction *I, Instruction *orig,
                                         const Twine &suffix, bool erase) {
  if (I->getType()->isTokenTy()) {
    replaceAWithB(I, UndefValue::get(I->getType()));
  } else if (!I->getType()->isVoidTy() && !I->getType()->isTokenTy()) {
    auto inspos = I->getIterator();
#if LLVM_VERSION_MAJOR >= 18
#if LLVM_VERSION_MAJOR >= 21
#else
    if (I->getParent()->IsNewDbgInfoFormat)
#endif
    {
      if (!inspos.getHeadBit()) {
        auto srcmarker = I->getParent()->getMarker(inspos);
        if (srcmarker && !srcmarker->empty()) {
          inspos.setHeadBit(true);
        }
      }
    }
#endif
    IRBuilder<> BuilderZ(I->getParent(), inspos);
    auto pn = BuilderZ.CreatePHI(I->getType(), 1, I->getName() + suffix);
    fictiousPHIs[pn] = orig;
    replaceAWithB(I, pn);
  }

  if (erase) {
    this->erase(I);
  }
}

void GradientUtils::setTape(Value *newtape) {
  assert(tape == nullptr);
  assert(newtape != nullptr);
  assert(tapeidx == 0);
  assert(addedTapeVals.size() == 0);
  tape = newtape;
}

void GradientUtils::dumpPointers() {
  errs() << "invertedPointers:\n";
  for (auto a : invertedPointers) {
    errs() << "   invertedPointers[" << *a.first << "] = " << *a.second << "\n";
  }
  errs() << "end invertedPointers\n";
}

int GradientUtils::getIndex(
    std::pair<Instruction *, CacheType> idx,
    const std::map<std::pair<Instruction *, CacheType>, int> &mapping,
    IRBuilder<> &B) {
  assert((tape || mode == DerivativeMode::ReverseModeGradient ||
          mode == DerivativeMode::ForwardModeSplit) &&
         "expected split consumer mode when looking up tape index");
  auto found = mapping.find(idx);
  if (found == mapping.end()) {
    std::string s;
    llvm::raw_string_ostream ss(s);
    ss << *oldFunc << "\n";
    ss << *newFunc << "\n";
    ss << " <mapping>\n";
    for (auto &p : mapping) {
      ss << "   idx: " << *p.first.first << ", " << p.first.second
         << " pos=" << p.second << "\n";
    }
    ss << " </mapping>\n";
    ss << "idx: " << *idx.first << ", " << idx.second << "\n";
    ss << " could not find index in mapping\n";
    if (CustomErrorHandler) {
      LLVMBuilderRef BR = startCallbackBuilder(B);
      CustomErrorHandler(ss.str().c_str(), wrap(idx.first),
                         ErrorType::GetIndexError, this, nullptr, BR);
      finishCallbackBuilder(BR, B);
    } else {
      EmitFailure("GetIndexError", idx.first->getDebugLoc(), idx.first,
                  ss.str());
    }
    return IndexMappingError;
  }
  return found->second;
}

int GradientUtils::getIndex(
    std::pair<Instruction *, CacheType> idx,
    std::map<std::pair<Instruction *, CacheType>, int> &mapping,
    IRBuilder<> &B) {
  if (tape || mode == DerivativeMode::ReverseModeGradient ||
      mode == DerivativeMode::ForwardModeSplit)
    return getIndex(idx, std::as_const(mapping), B);
  auto [it, inserted] = mapping.emplace(idx, static_cast<int>(tapeidx));
  if (inserted) {
    ++tapeidx;
    lastTapeIndex = &it->second;
  }
  return it->second;
}

void GradientUtils::computeGuaranteedFrees() {
  SmallPtrSet<CallInst *, 2> allocsToPromote;
  // getArgumentOwnedStorageWrites answers for computeForwardingProperties,
  // which reads but does not change the module.
  ArgumentOwnedWritesCache ownedWrites;

  DenseMap<Metadata *, SmallVector<CallInst *>> cache_frees;
  for (auto &BB : *oldFunc) {
    for (auto &I : BB) {
      auto CI = dyn_cast<CallInst>(&I);
      if (!CI)
        continue;
      if (auto MD = CI->getMetadata("enzyme_cache_free")) {
        if (MD->getNumOperands() > 0) {
          Metadata *id = MD->getOperand(0);
          cache_frees[id].push_back(CI);
        }
      }
    }
  }

  for (auto &BB : *oldFunc) {
    if (notForAnalysis.count(&BB))
      continue;
    for (auto &I : BB) {
      if (auto AI = dyn_cast<AllocaInst>(&I))
        computeForwardingProperties(AI, ownedWrites);

      auto CI = dyn_cast<CallInst>(&I);
      if (!CI)
        continue;

      StringRef funcName = getFuncNameFromCall(CI);

      if (isDeallocationFunction(funcName, TLI)) {
        llvm::Value *val = getBaseObject(CI->getArgOperand(0));

        if (auto dc = dyn_cast<CallInst>(val)) {
          StringRef sfuncName = getFuncNameFromCall(dc);
          if (isAllocationFunction(sfuncName, TLI)) {

            bool hasPDFree = false;
            // A free outside of the loop of the allocation only frees the
            // allocation of its last iteration.
            Loop *allocLoop = OrigLI->getLoopFor(dc->getParent());
            if ((!allocLoop || allocLoop->contains(CI->getParent())) &&
                (dc->getParent() == CI->getParent() ||
                 OrigPDT->dominates(CI->getParent(), dc->getParent()))) {
              hasPDFree = true;
            }

            if (hasPDFree) {
              allocationsWithGuaranteedFree[dc].insert(CI);
            }
          }
        }
      }
      if (auto MD = CI->getMetadata("enzyme_cache_alloc")) {
        if (MD->getNumOperands() > 0) {
          Metadata *id = MD->getOperand(0);
          if (cast<ConstantInt>(
                  cast<ConstantAsMetadata>(cast<MDNode>(id)->getOperand(0))
                      ->getValue())
                  ->isOne()) {
            for (auto otherCI : cache_frees[id]) {
              allocationsWithGuaranteedFree[CI].insert(otherCI);
            }
          }
        }
      }
      if (isAllocationFunction(funcName, TLI)) {
        allocsToPromote.insert(CI);
        if (hasMetadata(CI, "enzyme_fromstack")) {
          allocationsWithGuaranteedFree[CI].insert(CI);
        }
        // TODO: special case object managed by the GC as it is automatically
        // freed.
        if (EnzymeJuliaAddrLoad && isa<PointerType>(CI->getType()) &&
            cast<PointerType>(CI->getType())->getAddressSpace() == 10) {
        }
      }
    }
  }
  for (CallInst *V : allocsToPromote) {
    // TODO compute if an only load/store (non capture)
    // allocaion by traversing its users. If so, mark
    // all of its load/stores, as now the loads can
    // potentially be rematerialized without a cache
    // of the allocation, but the operands of all stores.
    // This info needs to be provided to minCutCache
    // the derivative of store needs to redo the store,
    // isValueNeededInReverse needs to know to preserve the
    // store operands in this case, etc
    computeForwardingProperties(V, ownedWrites);
  }
  keepShadowsOfMergedDerivedLoads();
}

// The objects ptr may point into, past any merge and without a depth limit.
// Null and undefined pointers name no object.
static SmallVector<const Value *, 2> getMergedObjects(const Value *ptr) {
  SmallVector<const Value *, 2> objects;
  getUnderlyingObjects(ptr, objects, /*LI*/ nullptr, /*MaxLookup*/ 0);
  llvm::erase_if(objects, [](const Value *obj) {
    return isa<ConstantPointerNull>(obj) || isa<UndefValue>(obj);
  });
  return objects;
}

bool GradientUtils::isShadowRecreatedInReverse(const Value *ptr) const {
  auto objects = getMergedObjects(ptr);
  return !objects.empty() && llvm::all_of(objects, [&](const Value *obj) {
    return backwardsOnlyShadows.count(const_cast<Value *>(obj)) != 0;
  });
}

// The reverse function reloads the data pointer of a Julia array whose shadow
// it allocates itself, but may need the address the tape kept for an array
// whose shadow the tape holds (AdjointGenerator's visitLoadLike). One load
// that may read either array can do only one of the two, so the tape then
// holds the shadows of both.
void GradientUtils::keepShadowsOfMergedDerivedLoads() {
  if (!EnzymeJuliaAddrLoad || backwardsOnlyShadows.empty() ||
      (mode != DerivativeMode::ReverseModePrimal &&
       mode != DerivativeMode::ReverseModeGradient))
    return;

  SmallVector<SmallVector<const Value *, 2>, 1> merges;
  for (auto &BB : *oldFunc) {
    if (notForAnalysis.count(&BB))
      continue;
    for (auto &I : BB) {
      auto load = dyn_cast<LoadInst>(&I);
      if (!load || !CountTrackedPointers(load->getType()).derived)
        continue;
      auto objects = getMergedObjects(load->getPointerOperand());
      if (objects.size() > 1)
        merges.push_back(std::move(objects));
    }
  }

  // An allocation taken out here may share another load with one left in.
  bool changed = true;
  while (changed) {
    changed = false;
    for (auto &objects : merges) {
      if (llvm::all_of(objects, [&](const Value *obj) {
            return backwardsOnlyShadows.count(const_cast<Value *>(obj)) != 0;
          }))
        continue;
      for (auto obj : objects)
        changed |= backwardsOnlyShadows.erase(const_cast<Value *>(obj));
    }
  }
}

/// Perform the corresponding deallocation of tofree, given it was allocated by
/// allocationfn
// For updating below one should read MemoryBuiltins.cpp, TargetLibraryInfo.cpp
llvm::CallInst *freeKnownAllocation(llvm::IRBuilder<> &builder,
                                    llvm::Value *tofree,
                                    llvm::StringRef allocationfn,
                                    const llvm::DebugLoc &debuglocation,
                                    const llvm::TargetLibraryInfo &TLI,
                                    llvm::CallInst *orig,
                                    GradientUtils *gutils) {
  assert(isAllocationFunction(allocationfn, TLI));

  // An argument of the allocation, where it is freed. Split Forward frees it
  // after the allocation, where the argument is still at hand.
  auto argument = [&](unsigned i) -> Value * {
    auto arg = gutils->getNewFromOriginal(orig->getArgOperand(i));
    return gutils->mode == DerivativeMode::ForwardModeSplit
               ? arg
               : gutils->lookupM(arg, builder);
  };

  if (isRustAllocationFunction(allocationfn)) {
    Type *VoidTy = Type::getVoidTy(tofree->getContext());
    Type *IntPtrTy = orig->getType();
    Type *RustSz = orig->getArgOperand(0)->getType();
    Type *inTys[3] = {IntPtrTy, RustSz, RustSz};

    auto FT = FunctionType::get(VoidTy, inTys, false);
    Module *ParentModule = builder.GetInsertBlock()->getParent()->getParent();
    std::string DeallocName =
        getRustDeallocationFunctionName(allocationfn, *ParentModule);
    Value *freevalue =
        ParentModule->getOrInsertFunction(DeallocName, FT).getCallee();
    Value *vals[3];
    vals[0] = builder.CreatePointerCast(tofree, IntPtrTy);
    // size
    vals[1] = argument(0);
    // alignment
    vals[2] = argument(1);
    CallInst *freecall = builder.CreateCall(FT, freevalue, vals);
    freecall->setDebugLoc(debuglocation);
    if (isa<CallInst>(tofree) &&
        cast<CallInst>(tofree)->getAttributes().hasAttribute(
            AttributeList::ReturnIndex, Attribute::NonNull)) {
      freecall->addAttribute(AttributeList::FirstArgIndex, Attribute::NonNull);
    }
    if (Function *F = dyn_cast<Function>(freevalue))
      freecall->setCallingConv(F->getCallingConv());
    return freecall;
  }
  if (isGCAllocationFunction(allocationfn))
    return nullptr;

  if (allocationfn == "enzyme_allocator") {
    auto inds = getDeallocationIndicesFromCall(orig);
    SmallVector<Value *, 2> vals;
    for (auto ind : inds) {
      if (ind == -1)
        vals.push_back(tofree);
      else
        vals.push_back(argument(ind));
    }
    auto tocall = getDeallocatorFnFromCall(orig);
    auto freecall = builder.CreateCall(tocall, vals);
    freecall->setDebugLoc(debuglocation);
    return freecall;
  }

  if (allocationfn == "swift_allocObject") {
    Type *VoidTy = Type::getVoidTy(tofree->getContext());
    Type *IntPtrTy = getInt8PtrTy(tofree->getContext());

    auto FT = FunctionType::get(VoidTy, ArrayRef<Type *>(IntPtrTy), false);
    Value *freevalue = builder.GetInsertBlock()
                           ->getParent()
                           ->getParent()
                           ->getOrInsertFunction("swift_release", FT)
                           .getCallee();
    CallInst *freecall = builder.CreateCall(
        FT, freevalue, {builder.CreatePointerCast(tofree, IntPtrTy)});
    freecall->setDebugLoc(debuglocation);
    if (isa<CallInst>(tofree) &&
        cast<CallInst>(tofree)->getAttributes().hasAttribute(
            AttributeList::ReturnIndex, Attribute::NonNull)) {
      freecall->addAttribute(AttributeList::FirstArgIndex, Attribute::NonNull);
    }
    if (Function *F = dyn_cast<Function>(freevalue))
      freecall->setCallingConv(F->getCallingConv());
    return freecall;
  }

  if (shadowErasers.find(allocationfn) != shadowErasers.end()) {
    return shadowErasers[allocationfn](builder, tofree);
  }

  if (allocationfn == "__size_returning_new_experiment") {
    allocationfn = "malloc";
    tofree = builder.CreateExtractValue(tofree, 0);
  }

  if (tofree->getType()->isIntegerTy())
    tofree = builder.CreateIntToPtr(tofree, getInt8PtrTy(tofree->getContext()));

  llvm::LibFunc libfunc;
  if (allocationfn == "calloc" || allocationfn == "malloc" ||
      allocationfn == "_mlir_memref_to_llvm_alloc") {
    libfunc = LibFunc_malloc;
  } else {
#if LLVM_VERSION_MAJOR >= 24
    libfunc = TLI.getLibFunc(allocationfn);
    assert(libfunc != NotLibFunc && "ought find known allocation fn");
#else
    bool res = TLI.getLibFunc(allocationfn, libfunc);
    (void)res;
    assert(res && "ought find known allocation fn");
#endif
  }

  llvm::LibFunc freefunc;

  switch (libfunc) {
  case LibFunc_malloc:        // malloc(unsigned int);
  case LibFunc_valloc:        // valloc(unsigned int);
  case LibFunc_aligned_alloc: // aligned_alloc(size_t align, size_t size);
    freefunc = LibFunc_free;
    break;

  case LibFunc_Znwj:                // new(unsigned int);
  case LibFunc_ZnwjRKSt9nothrow_t:  // new(unsigned int, nothrow);
  case LibFunc_ZnwjSt11align_val_t: // new(unsigned int, align_val_t)
  case LibFunc_ZnwjSt11align_val_tRKSt9nothrow_t: // new(unsigned int,
                                                  // align_val_t, nothrow)

  case LibFunc_Znwm:                // new(unsigned long);
  case LibFunc_ZnwmRKSt9nothrow_t:  // new(unsigned long, nothrow);
  case LibFunc_ZnwmSt11align_val_t: // new(unsigned long, align_val_t)
  case LibFunc_ZnwmSt11align_val_tRKSt9nothrow_t: // new(unsigned long,
                                                  // align_val_t, nothrow)
    freefunc = LibFunc_ZdlPv;
    break;

  case LibFunc_Znaj:                // new[](unsigned int);
  case LibFunc_ZnajRKSt9nothrow_t:  // new[](unsigned int, nothrow);
  case LibFunc_ZnajSt11align_val_t: // new[](unsigned int, align_val_t)
  case LibFunc_ZnajSt11align_val_tRKSt9nothrow_t: // new[](unsigned int,
                                                  // align_val_t, nothrow

  case LibFunc_Znam:                // new[](unsigned long);
  case LibFunc_ZnamRKSt9nothrow_t:  // new[](unsigned long, nothrow);
  case LibFunc_ZnamSt11align_val_t: // new[](unsigned long, align_val_t)
  case LibFunc_ZnamSt11align_val_tRKSt9nothrow_t: // new[](unsigned long,
                                                  // align_val_t, nothrow)
    freefunc = LibFunc_ZdaPv;
    break;

  case LibFunc_msvc_new_longlong:         // new(unsigned long long);
  case LibFunc_msvc_new_longlong_nothrow: // new(unsigned long long, nothrow);
    freefunc = LibFunc_msvc_delete_ptr64_longlong;
    break;

  case LibFunc_msvc_new_array_longlong:         // new[](unsigned long long);
  case LibFunc_msvc_new_array_longlong_nothrow: // new[](unsigned long long,
                                                // nothrow);
    freefunc = LibFunc_msvc_delete_array_ptr64_longlong;
    break;

  case LibFunc_msvc_new_int:               // new(unsigned int);
  case LibFunc_msvc_new_int_nothrow:       // new(unsigned int, nothrow);
  case LibFunc_msvc_new_array_int:         // new[](unsigned int);
  case LibFunc_msvc_new_array_int_nothrow: // new[](unsigned int, nothrow);
    llvm_unreachable("msvc deletion not handled");

  default:
    llvm_unreachable("unknown allocation function");
  }
  llvm::StringRef freename = TLI.getName(freefunc);
  if (freefunc == LibFunc_free) {
    freename = "free";
    assert(freename == "free");
    if (freename != "free")
      llvm_unreachable("illegal free");
  }
  if (allocationfn == "_mlir_memref_to_llvm_alloc")
    freename = "_mlir_memref_to_llvm_free";

  Type *VoidTy = Type::getVoidTy(tofree->getContext());
  Type *IntPtrTy = getInt8PtrTy(tofree->getContext());

  auto FT = FunctionType::get(VoidTy, {IntPtrTy}, false);
  Value *freevalue = builder.GetInsertBlock()
                         ->getParent()
                         ->getParent()
                         ->getOrInsertFunction(freename, FT)
                         .getCallee();
  CallInst *freecall = builder.CreateCall(
      FT, freevalue, {builder.CreatePointerCast(tofree, IntPtrTy)});
  freecall->setDebugLoc(debuglocation);
  if (isa<CallInst>(tofree) &&
      cast<CallInst>(tofree)->getAttributes().hasAttribute(
          AttributeList::ReturnIndex, Attribute::NonNull)) {
    freecall->addAttribute(AttributeList::FirstArgIndex, Attribute::NonNull);
  }
  if (Function *F = dyn_cast<Function>(freevalue))
    freecall->setCallingConv(F->getCallingConv());
  return freecall;
}

bool GradientUtils::needsCacheWholeAllocation(
    const llvm::Value *origInst) const {
  auto found = knownRecomputeHeuristic.find(origInst);
  if (found == knownRecomputeHeuristic.end())
    return false;
  if (!found->second)
    return true;
  // The rest only checks that the heuristic is consistent for this allocation,
  // which need not be repeated until the heuristic changes.
  if (!verifiedNoCacheWholeAllocation.insert(origInst).second)
    return false;
  // User, operand of input, whehter the input is the original allocation
  SmallVector<std::tuple<const Instruction *, size_t, bool>, 1> todo;
  for (auto &use : origInst->uses())
    todo.push_back(std::make_tuple(cast<Instruction>(use.getUser()),
                                   use.getOperandNo(), true));
  SmallSet<std::tuple<const Instruction *, size_t, bool>, 1> seen;
  while (todo.size()) {
    auto pair = todo.back();
    auto [cur, idx, orig] = pair;
    todo.pop_back();
    if (seen.count(pair))
      continue;
    seen.insert(pair);
    // Loads are always fine
    if (isa<LoadInst>(cur) || isNVLoad(cur))
      continue;

    if (auto II = dyn_cast<IntrinsicInst>(cur))
      if (II->getIntrinsicID() == Intrinsic::masked_load)
        continue;

    bool returnedSameValue = false;

    if (auto CI = dyn_cast<CallInst>(cur)) {
#if LLVM_VERSION_MAJOR >= 14
      if (idx < CI->arg_size())
#else
      if (idx < CI->getNumArgOperands())
#endif
      {

        // Calling a non-empty function with a julia base object, this is fine.
        // as GC will deal with any issues with.
        if (auto PT = dyn_cast<PointerType>(CI->getArgOperand(idx)->getType()))
          if (PT->getAddressSpace() == 10)
            if (EnzymeJuliaAddrLoad)
              if (auto F = getFunctionFromCall(CI))
                if (!F->empty())
                  continue;

        if (isNoCapture(CI, idx))
          continue;

        if (auto F = CI->getCalledFunction())
          if (F->getCallingConv() == CI->getCallingConv() && !F->empty()) {
            bool onlyReturnUses = true;
            bool hasReturnUse = true;

            if (CI->getFunctionType() != F->getFunctionType() ||
                idx >= F->getFunctionType()->getNumParams()) {
              onlyReturnUses = false;
            } else {
              for (auto u : F->getArg(idx)->users()) {
                if (isa<ReturnInst>(u)) {
                  hasReturnUse = true;
                  continue;
                }
                onlyReturnUses = false;
                continue;
              }
            }
            // The arg itself has no use in the function
            if (onlyReturnUses && !hasReturnUse)
              continue;

            // If this is the original allocation, we return it guaranteed, and
            // cache the return, that's still fine
            if (onlyReturnUses && orig) {
              found = knownRecomputeHeuristic.find(cur);
              if (found == knownRecomputeHeuristic.end())
                continue;

              if (!found->second)
                continue;
              returnedSameValue = true;
            }
          }
      } else {
        // Either this is the called function, or this is a jlrooted, either way
        // continue.
        continue;
      }
    }

    found = knownRecomputeHeuristic.find(cur);
    if (found == knownRecomputeHeuristic.end())
      continue;

    // If caching a julia base object, this is fine as
    // GC will deal with any issues with.
    if (auto PT = dyn_cast<PointerType>(cur->getType()))
      if (PT->getAddressSpace() == 10)
        if (EnzymeJuliaAddrLoad)
          continue;

    // If caching this user, it cannot be a gep/cast of original
    if (!found->second) {
      llvm::errs() << " mod: " << *oldFunc->getParent() << "\n";
      llvm::errs() << " oldFunc: " << *oldFunc << "\n";
      for (auto &pair : knownRecomputeHeuristic)
        llvm::errs() << " krc[" << *pair.first << "] = " << pair.second << "\n";
      llvm::errs() << " cur: " << *cur << "\n";
      llvm::errs() << " origInst: " << *origInst << "\n";
      assert(false && "caching potentially capturing/offset of allocation");
    } else {
      // if not caching this user, it is legal to recompute, consider its users
      for (auto &use : cur->uses()) {
        todo.push_back(std::make_tuple(cast<Instruction>(use.getUser()),
                                       use.getOperandNo(),
                                       returnedSameValue && orig));
      }
    }
  }
  return false;
}

llvm::Loop *
GradientUtils::getWholeAllocationCacheLoop(const llvm::Value *V) const {
  auto found = rematerializableAllocations.find(const_cast<Value *>(V));
  if (found == rematerializableAllocations.end())
    return nullptr;
  Loop *L = found->second.LI;
  if (!L || L->contains(cast<Instruction>(V)->getParent()))
    return nullptr;
  if (!needsCacheWholeAllocation(V))
    return nullptr;
  return L;
}

bool GradientUtils::isRematerializedLoadOutsideLoop(const LoadInst *load,
                                                    BasicBlock *BB) const {
  const LoadInst *orig = load;
  if (load->getParent()->getParent() == newFunc)
    orig = dyn_cast_or_null<LoadInst>(isOriginal(load));
  else if (load->getParent()->getParent() != oldFunc)
    return false;
  if (!orig)
    return false;
  auto found = rematerializableAllocations.find(
      const_cast<Value *>(getBaseObject(orig->getPointerOperand())));
  if (found == rematerializableAllocations.end() || !found->second.LI)
    return false;
  auto rfound = reverseBlockToPrimal.find(BB);
  if (rfound != reverseBlockToPrimal.end())
    BB = rfound->second;
  if (BB->getParent() != oldFunc)
    BB = isOriginal(BB);
  if (!BB)
    return false;
  return !found->second.LI->contains(BB);
}

bool GradientUtils::getOrigAllocationSize(Instruction *orig,
                                          SmallVectorImpl<Value *> &Counts,
                                          uint64_t &EltSize,
                                          MaybeAlign &Alignment) const {
  auto &DL = orig->getParent()->getParent()->getParent()->getDataLayout();
  if (auto AI = dyn_cast<AllocaInst>(orig)) {
    Counts.push_back(AI->getArraySize());
    EltSize = DL.getTypeAllocSize(AI->getAllocatedType());
    Alignment = AI->getAlign();
    return true;
  }
  auto CI = dyn_cast<CallInst>(orig);
  // The allocation must return the pointer to the memory itself.
  if (!CI || !CI->getType()->isPointerTy())
    return false;
  StringRef funcName = getFuncNameFromCall(CI);
  if (!isAllocationFunction(funcName, TLI))
    return false;
  if (auto MD = hasMetadata(CI, "enzyme_fromstack")) {
    auto A = cast<ConstantInt>(
                 cast<ConstantAsMetadata>(MD->getOperand(0))->getValue())
                 ->getLimitedValue();
    if (A)
      Alignment = Align(A);
  }
  for (auto idx : getAllocationSizeArgIndices(funcName, TLI, CI))
    Counts.push_back(CI->getArgOperand(idx));
  EltSize = 1;
  return true;
}

/// Compute the number of bytes of an allocation, given the result of
/// getOrigAllocationSize, where the original values are each converted to
/// values usable by B through getValue.
static Value *
computeAllocationSize(IRBuilder<> &B, ArrayRef<Value *> Counts,
                      uint64_t EltSize,
                      llvm::function_ref<Value *(Value *)> getValue) {
  auto i64 = Type::getInt64Ty(B.getContext());
  Value *size = ConstantInt::get(i64, EltSize);
  for (auto Count : Counts)
    size = B.CreateMul(size, B.CreateZExtOrTrunc(getValue(Count), i64), "",
                       /*NUW*/ true, /*NSW*/ true);
  return size;
}

void GradientUtils::cacheWholeAllocationInLoop(llvm::Instruction *orig,
                                               llvm::Loop *L, int idx) {
  assert(mode == DerivativeMode::ReverseModeCombined ||
         mode == DerivativeMode::ReverseModePrimal ||
         mode == DerivativeMode::ReverseModeGradient);
  assert(getWholeAllocationCacheLoop(orig) == L &&
         "allocation need not be cached per iteration of this loop");
#ifndef NDEBUG
  for (auto &pair : loopCachedAllocations)
    assert(pair.first != orig && "allocation already cached per iteration");
#endif

  uint64_t EltSize = 0;
  MaybeAlign Alignment;
  SmallVector<Value *, 2> origCounts;
  bool knownSize = getOrigAllocationSize(orig, origCounts, EltSize, Alignment);
  // In split mode, the size of the allocation must be available in the reverse
  // pass without having been explicitly cached.
  if (knownSize && mode != DerivativeMode::ReverseModeCombined)
    for (auto Count : origCounts)
      if (!isa<ConstantInt>(Count))
        knownSize = false;
  if (!knownSize) {
    std::string str;
    raw_string_ostream ss(str);
    ss << "Cannot cache contents of allocation " << *orig
       << " for each iteration of loop at " << L->getHeader()->getName()
       << ", unknown allocation size";
    if (CustomErrorHandler) {
      CustomErrorHandler(ss.str().c_str(), wrap(orig), ErrorType::NoDerivative,
                         nullptr, nullptr, nullptr);
    } else {
      EmitFailure("CannotCacheAllocation", orig->getDebugLoc(), orig, ss.str());
    }
    return;
  }

  auto header = cast<BasicBlock>(getNewFromOriginal(L->getHeader()));
  // The snapshot is allocated in the header of the loop, such that there is
  // exactly one per iteration, which is available throughout the iteration.
  IRBuilder<> B(header->getTerminator());
  auto i8 = Type::getInt8Ty(header->getContext());

  if (mode == DerivativeMode::ReverseModeGradient) {
    // The snapshot was made by the augmented forward pass, simply retrieve it
    // from the tape.
    PHINode *placeholder = B.CreatePHI(getInt8PtrTy(header->getContext()), 0,
                                       orig->getName() + "_snapshot");
    Value *snapshot = cacheForReverse(B, placeholder, idx);
    loopCachedAllocations.emplace_back(orig, snapshot);
    return;
  }

  Value *size =
      computeAllocationSize(B, origCounts, EltSize, [&](Value *Count) {
        return getNewFromOriginal(Count);
      });

  auto snapshot = cast<Instruction>(
      CreateAllocation(B, i8, size, orig->getName() + "_snapshot"));

  // Any iteration of the loop completes by either branching back to the
  // header, or by exiting the loop. Save the contents of the allocation
  // at these points.
  Value *alloc = getNewFromOriginal((Value *)orig);
  for (auto BB : L->blocks()) {
    if (notForAnalysis.count(BB))
      continue;
    bool completesIteration = false;
    for (auto Succ : successors(BB)) {
      if (notForAnalysis.count(Succ))
        continue;
      if (Succ == L->getHeader() || !L->contains(Succ)) {
        completesIteration = true;
        break;
      }
    }
    if (!completesIteration)
      continue;
    IRBuilder<> EB(getNewFromOriginal(BB->getTerminator()));
    EB.CreateMemCpy(snapshot, MaybeAlign(), alloc, Alignment, size);
  }

  if (mode == DerivativeMode::ReverseModePrimal) {
    cacheForReverse(B, snapshot, idx);
  } else {
    ensureLookupCached(snapshot, /*shouldFree*/ true, header);
  }
  loopCachedAllocations.emplace_back(orig, snapshot);
}

BasicBlock *GradientUtils::restoreLoopCachedAllocations(LoopContext &lc,
                                                        BasicBlock *resume) {
  BasicBlock *restoreB = nullptr;
  IRBuilder<> NB(newFunc->getContext());
  for (auto &pair : loopCachedAllocations) {
    Instruction *orig = pair.first;
    Value *snapshot = pair.second;
    Loop *L = getWholeAllocationCacheLoop(orig);
    assert(L && "allocation cached per iteration must have a loop");
    if (getNewFromOriginal(L->getHeader()) != lc.header)
      continue;

    if (!restoreB) {
      restoreB = BasicBlock::Create(
          newFunc->getContext(),
          "restore" + reverseBlocks[lc.header].front()->getName(), newFunc);
      restoreB->moveAfter(reverseBlocks[lc.header].back());
      // Mark this block as being within the loop for the purposes of looking
      // up any values.
      reverseBlockToPrimal[restoreB] = lc.header;
      NB.SetInsertPoint(restoreB);
    }

    auto found = findInMap(scopeMap, snapshot);
    assert(found && "snapshot of allocation must have been cached");
    Value *saved = lookupValueFromCache(
        snapshot->getType(), /*inForwardPass*/ false, NB, found->second,
        found->first, /*isi1*/ false, /*available*/ ValueToValueMapTy());

    uint64_t EltSize = 0;
    MaybeAlign Alignment;
    SmallVector<Value *, 2> origCounts;
    bool knownSize =
        getOrigAllocationSize(orig, origCounts, EltSize, Alignment);
    (void)knownSize;
    assert(knownSize && "allocation cached per iteration has unknown size");
    Value *size =
        computeAllocationSize(NB, origCounts, EltSize, [&](Value *Count) {
          return lookupM(getNewFromOriginal(Count), NB);
        });

    Value *alloc = lookupM(getNewFromOriginal((Value *)orig), NB);
    NB.CreateMemCpy(alloc, Alignment, saved, MaybeAlign(), size);
    if (((DiffeGradientUtils *)this)->FreeMemory)
      CreateDealloc(NB, saved);
  }
  if (!restoreB)
    return resume;
  NB.CreateBr(resume);
  return restoreB;
}

void GradientUtils::replaceAndRemoveUnwrapCacheFor(llvm::Value *A,
                                                   llvm::Value *B) {
  SmallVector<Instruction *, 1> toErase;
  for (auto &pair : unwrap_cache) {
    auto found = pair.second.find(A);
    if (found != pair.second.end()) {
      for (auto &p : found->second) {
        Value *pre = p.second;
        replaceAWithB(pre, B);
        if (auto I = dyn_cast<Instruction>(pre)) {
          toErase.push_back(I);
        }
      }
      pair.second.erase(A);
    }
  }
  for (auto I : toErase) {
    erase(I);
  }
}

ZeroMode GradientUtils::strongZeroFor(const llvm::Value *orig) {
  if (strongZero)
    return ZeroMode::Strong;
  if (!EnzymeSelectStrongZero)
    return ZeroMode::Off;
  if (mode != DerivativeMode::ReverseModeGradient &&
      mode != DerivativeMode::ReverseModeCombined)
    return ZeroMode::Off;
  if (!selectMaskedComputed) {
    computeSelectMasked();
    selectMaskedComputed = true;
  }
  return selectMasked.count(orig) ? ZeroMode::Masked : ZeroMode::Off;
}

namespace {
// A throwing bounds check is an exit for LLVM's postdominator tree, but
// cannot start the reverse pass. Run LLVM's usual postdominator construction
// from just the normal returns. The reverse traversal then visits exactly
// the blocks that can reach a return, without changing the primal CFG.
struct ReturningPostDominatorTree : PostDominatorTree {
  explicit ReturningPostDominatorTree(Function &F) {
    Parent = &F;
#if LLVM_VERSION_MAJOR >= 20
    BlockNumberEpoch = F.getBlockNumberEpoch();
#endif
    for (auto &BB : F)
      if (isa<ReturnInst>(BB.getTerminator()))
        addRoot(&BB);
    if (Roots.empty())
      return;

    using Builder = DomTreeBuilder::SemiNCAInfo<PostDomTreeBase<BasicBlock>>;
#if LLVM_VERSION_MAJOR >= 24
    Builder tree(*this, nullptr);
#else
    Builder tree(nullptr);
#endif
    tree.doFullDFSWalk(*this, Builder::AlwaysDescend);
#if LLVM_VERSION_MAJOR >= 18
    tree.runSemiNCA();
#else
    tree.runSemiNCA(*this);
#endif
    RootNode = createNode(nullptr);
#if LLVM_VERSION_MAJOR >= 24
    tree.attachNewSubtree(*this);
#else
    tree.attachNewSubtree(*this, RootNode);
#endif
  }
};

// LLVM's findNearestCommonDominator walks parent links individually. A
// sequence of hoisted values can each have uses at opposite ends of a long
// chain. Index the tree once, lazily, by heavy paths. Crossing from a path
// head to its parent at least doubles the subtree size (the DFS interval
// has two numbers per node), giving O(log blocks) per query in linear space.
class DominatorPaths {
  SmallVector<DomTreeNode *, 0> heads;

public:
  template <typename Tree>
  BasicBlock *common(Tree &tree, BasicBlock *a, BasicBlock *b) {
    auto *x = tree.getNode(a);
    auto *y = tree.getNode(b);
    if (tree.dominates(x, y))
      return a;
    if (tree.dominates(y, x))
      return b;
    if (heads.empty()) {
      tree.updateDFSNumbers();
      auto *root = tree.getRootNode();
      heads.resize(root->getDFSNumOut() + 1);
      for (auto *n : depth_first(root)) {
        auto *p = n->getIDom();
        bool heavy = p && n->getDFSNumOut() - n->getDFSNumIn() + 1 >
                              (p->getDFSNumOut() - p->getDFSNumIn() + 1) / 2;
        heads[n->getDFSNumIn()] = heavy ? heads[p->getDFSNumIn()] : n;
      }
    }
    while (true) {
      auto *hx = heads[x->getDFSNumIn()];
      auto *hy = heads[y->getDFSNumIn()];
      if (hx == hy)
        return (x->getLevel() < y->getLevel() ? x : y)->getBlock();
      if (hx->getLevel() > hy->getLevel())
        x = hx->getIDom();
      else
        y = hy->getIDom();
    }
  }
};

// An articulation has one port in its enclosing region and a separate
// entry port in each child region. Never rescan its other incident edges.
struct BypassPort {
  std::vector<BypassPort *> in, out;
  unsigned returns = 0;
  // Retained undirected layers before this port, and its slot if retained.
  unsigned level = ~0u, lane = 0;
  // Directed distance from the region entry for cuts at one or more depths.
  unsigned depth = ~0u;
  bool live = false, crosses = false;
  bool wide = false, blocked = false, disabled = false, extra = false;
  uint64_t targets = 0;
};

// Within a region, try small separators even when adjacent branches share
// successors and cannot be reduced in series or parallel. Undirected
// BFS puts the endpoints of every CFG edge in equal or adjacent layers.
// Preserve the direction of every edge in the index.
//
// Retain the layers that fit in a word. An interval [lo, hi) summarizes
// paths through those layers and their intervening gaps, with boundaries
// lo-1 and hi. Even an empty interval can contain a wide gap.
// A query adds a source, adjusts which ports can reach a target and
// deletes its use blocks. Only ancestors of changed layers need new
// summaries, including for starts inside loops.
class BypassLayers {
  size_t &wideWork;
  using Row = uint64_t;
  static Row bit(unsigned i) { return Row(1) << i; }

  struct Layer {
    Row blocked = 0, exits = 0, disabled = 0, extra = 0;
    bool dirty = false;
  };
  std::vector<Layer> layers;
  unsigned width = 0;
  std::vector<Row> gaps, base, scratch;

  // Distances too wide for a word are internal to the gap between the
  // nearest retained layers. Store only paths between those two layers
  // and to the target, never a relation on the interior vertices.
  struct Gap {
    std::vector<BypassPort *> ports;
    std::vector<Row> direct, scratch;
    bool dirty = false;
  };
  std::vector<std::unique_ptr<Gap>> wide;

  // Propagate destination bits backwards inside the gap. A boundary is
  // an endpoint only, including for paths back to the same side. Each
  // internal vertex acquires at most 2 * width + 1 bits, even on cycles.
  void transfer(unsigned g, Row *out, const BypassPort *source) {
    auto &gap = *wide[g];
    unsigned end = 2 * width;
    SmallVector<BypassPort *, 32> work;
    for (auto *v : gap.ports) {
      if (gap.dirty)
        wideWork += 1 + v->out.size() + v->in.size();
      v->targets = 0;
      if (v->blocked)
        continue;
      if ((v->returns && !v->disabled) || v->extra)
        v->targets = bit(end);
      for (auto *succ : v->out)
        if (!succ->wide)
          v->targets |= bit(boundary(succ, g));
      if (v->targets)
        work.push_back(v);
    }
    while (!work.empty()) {
      auto *v = work.pop_back_val();
      if (v == source)
        out[end] |= v->targets;
      for (auto *pred : v->in) {
        if (!pred->wide)
          out[boundary(pred, g)] |= v->targets;
        else if (!pred->blocked && (v->targets & ~pred->targets)) {
          pred->targets |= v->targets;
          work.push_back(pred);
        }
      }
    }
    for (auto *v : gap.ports)
      v->blocked = v->disabled = v->extra = false;
    gap.dirty = false;
  }

  unsigned boundary(const BypassPort *v, unsigned g) const {
    return v->lane + (v->level == g ? width : 0);
  }

  // Even when every layer is wide we can answer a cut at a single
  // directed distance from entry without traversing the region again.
  // A shortest path reaches each surviving vertex at that distance.
  // From the last such vertex on a successful path, the suffix is
  // strictly deeper (unless a return was reachable before the cut).
  struct Cut {
    size_t begin;
    unsigned crossings = 0;
  };
  std::vector<BypassPort *> byDepth;
  std::vector<Cut> cuts;
  unsigned firstExit = ~0u;

  void countCrossings(BypassPort *entry) {
    SmallVector<BypassPort *, 32> work;
    byDepth.push_back(entry);
    entry->depth = 0;
    for (size_t i = 0; i < byDepth.size(); ++i) {
      auto *v = byDepth[i];
      if (v->returns)
        firstExit = std::min(firstExit, v->depth);
      for (auto *succ : v->out)
        if (succ->depth == ~0u) {
          succ->depth = v->depth + 1;
          byDepth.push_back(succ);
        }
    }

    // Before activating depth d, live means that a return is reachable
    // using only vertices strictly deeper than d. Count the last possible
    // crossings before flooding, so peers at depth d cannot help each
    // other. Each vertex becomes live at most once.
    cuts.resize(byDepth.back()->depth + 1);
    size_t i = byDepth.size();
    while (i) {
      unsigned d = byDepth[i - 1]->depth;
      do {
        auto *v = byDepth[--i];
        v->crosses = v->returns != 0;
        for (auto *succ : v->out)
          if (succ->depth > d && succ->live)
            v->crosses = true;
        if (v->crosses) {
          ++cuts[d].crossings;
          v->live = true;
          work.push_back(v);
        }
      } while (i && byDepth[i - 1]->depth == d);
      cuts[d].begin = i;
      while (!work.empty()) {
        auto *v = work.pop_back_val();
        for (auto *pred : v->in)
          if (pred->depth >= d && !pred->live) {
            pred->live = true;
            work.push_back(pred);
          }
      }
    }
  }

  // For cuts at several depths, start at all surviving vertices at
  // the first depth. Every such vertex has a clear shortest prefix.
  // Once past the last cut a known crossing supplies a clear suffix.
  // A vertex without one may still succeed via a backedge, so continue
  // searching. Charge this attempt to a gap we would otherwise rebuild.
  std::optional<bool> fromEntry(BypassPort *entry,
                                ArrayRef<BypassPort *> blocked) {
    if (cuts.empty())
      countCrossings(entry);
    unsigned first = ~0u, last = 0, removed = 0;
    size_t budget = 0;
    for (auto *v : blocked) {
      first = std::min(first, v->depth);
      last = std::max(last, v->depth);
      removed += v->crosses;
      if (v->wide)
        budget = std::max(budget, wide[v->level]->ports.size());
    }
    if (firstExit < first)
      return true;
    if (first == last)
      return cuts[first].crossings > removed;
    if (!budget)
      return std::nullopt;

    SmallPtrSet<BypassPort *, 16> seen(blocked.begin(), blocked.end());
    SmallVector<BypassPort *, 16> work;
    for (size_t i = cuts[first].begin; i < cuts[first + 1].begin; ++i) {
      if (!budget)
        return std::nullopt;
      --budget;
      ++wideWork;
      if (seen.insert(byDepth[i]).second)
        work.push_back(byDepth[i]);
    }
    while (!work.empty()) {
      auto *v = work.pop_back_val();
      if (v->returns || (v->depth >= last && v->crosses))
        return true;
      if (v->out.size() > budget)
        return std::nullopt;
      budget -= v->out.size();
      wideWork += v->out.size();
      for (auto *succ : v->out)
        if (succ->depth >= first && seen.insert(succ).second)
          work.push_back(succ);
    }
    return false;
  }

  void enqueue(BypassPort *v, SmallVectorImpl<BypassPort *> &next) {
    if (v->level == ~0u) {
      v->level = layers.size();
      v->lane = next.size();
      next.push_back(v);
    }
  }

  // Each summary has two boundary layers and one extra slot. Its row is
  // the source and its column is success. These endpoints are never used
  // as intermediate vertices.
  Row *matrix(std::vector<Row> &storage, unsigned index) {
    return storage.data() + size_t(index) * (2 * width + 1);
  }

  const Row *summarize(unsigned lo, unsigned hi, const BypassPort *source,
                       bool build) {
    if (lo == hi) {
      if (lo >= wide.size() || !wide[lo] || !wide[lo]->dirty)
        return matrix(gaps, lo);
      auto &gap = *wide[lo];
      gap.scratch = gap.direct;
      transfer(lo, gap.scratch.data(), source);
      return gap.scratch.data();
    }
    unsigned mid = lo + (hi - lo) / 2;
    auto &layer = layers[mid];
    if (!build && !layer.dirty)
      return matrix(base, mid);
    auto *left = summarize(lo, mid, source, build);
    auto *right = summarize(mid + 1, hi, source, build);

    // Combine the two relations on [left, middle, right, endpoints].
    // The right child's middle layer coincides with the left child's.
    Row rows[64] = {};
    unsigned end = 2 * width;
    for (unsigned i = 0; i <= end; ++i) {
      Row targets = left[i] & bit(end);
      rows[i == end ? 3 * width : i] |= (left[i] ^ targets) | (targets << width);
      rows[i + width] |= right[i] << width;
    }
    for (unsigned i = 0; i < width; ++i)
      if (((layer.exits & ~layer.disabled) | layer.extra) & bit(i))
        rows[width + i] |= bit(3 * width);
    if (source && !source->wide && source->level == mid)
      rows[3 * width] |= bit(width + source->lane);

    // Eliminate the middle layer by transitive closure. Every vertex
    // becomes an intermediate exactly here. Skipping a blocked pivot and
    // discarding its row and column deletes it from all possible paths.
    for (unsigned i = 0; i < width; ++i) {
      unsigned pivot = width + i;
      if ((layer.blocked & bit(i)) || !rows[pivot])
        continue;
      for (unsigned j = 0; j <= 3 * width; ++j)
        if (rows[j] & bit(pivot))
          rows[j] |= rows[pivot];
    }
    auto *out = matrix(build ? base : scratch, mid);
    Row low = bit(width) - 1;
    for (unsigned i = 0; i <= end; ++i) {
      Row row = rows[i < width ? i : i + width];
      out[i] = (row & low) | ((row >> width) & ~low);
    }
    layer.dirty = false;
    layer.blocked = layer.disabled = layer.extra = 0;
    return out;
  }

  void mark(BypassPort *v) {
    unsigned lo = 0, hi = layers.size();
    while (lo < hi) {
      unsigned mid = lo + (hi - lo) / 2;
      layers[mid].dirty = true;
      if (!v->wide && mid == v->level)
        return;
      if (v->level <= mid)
        hi = mid;
      else
        lo = mid + 1;
    }
    wide[lo]->dirty = true;
  }

public:
  BypassLayers(BypassPort &entry, size_t &wideWork) : wideWork(wideWork) {
    SmallVector<BypassPort *, 32> work, next, order;
    enqueue(&entry, next);
    while (!next.empty()) {
      // Three layers plus the endpoints must fit in one word.
      if (next.size() > 63 / 3) {
        // Consecutive wide layers share one gap. Each port already
        // records the number of retained layers preceding it.
        unsigned g = layers.size();
        if (wide.size() <= g) {
          wide.resize(g + 1);
          wide[g] = std::make_unique<Gap>();
        }
        for (auto *v : next) {
          v->wide = true;
          wide[g]->ports.push_back(v);
        }
      } else {
        width = std::max(width, unsigned(next.size()));
        layers.emplace_back();
      }
      work.swap(next);
      for (auto *v : work) {
        if (!v->wide)
          order.push_back(v);
        for (auto *succ : v->out)
          enqueue(succ, next);
        for (auto *pred : v->in)
          enqueue(pred, next);
      }
      work.clear();
    }

    // Direct edges between retained vertices belong to the gap at
    // the larger of the two layer numbers. Add paths through interiors
    // separately so changes can rebuild them from just the direct edges.
    size_t stride = 2 * width + 1;
    gaps.resize((layers.size() + 1) * stride);
    base.resize(layers.size() * stride);
    scratch.resize(base.size());
    for (auto *v : order) {
      if (v->returns)
        layers[v->level].exits |= bit(v->lane);
      for (auto *succ : v->out) {
        if (succ->wide)
          continue;
        unsigned gap = std::max(v->level, succ->level);
        matrix(gaps, gap)[boundary(v, gap)] |= bit(boundary(succ, gap));
      }
    }
    for (unsigned g = 0; g < wide.size(); ++g)
      if (wide[g]) {
        auto *out = matrix(gaps, g);
        wide[g]->direct.assign(out, out + stride);
        transfer(g, out, nullptr);
      }
    summarize(0, layers.size(), nullptr, true);
  }

  // With fixed word width, setup and space are linear. Charge one
  // logarithmic update per changed port, plus the sizes of the wide
  // gaps containing changes. Unchanged gaps cost nothing per query.
  bool bypass(BypassPort *start, BypassPort *stop, BypassPort *escape,
              ArrayRef<BypassPort *> blocked,
              const DenseMap<BypassPort *, unsigned> &lost) {
    // The entry is alone at level zero. Its directed paths cover the
    // region. A stop already counted as a return adds no new paths.
    if (!wide.empty() && start->level == 0 && !start->wide && !escape &&
        (!stop || stop->returns) && lost.empty() && !blocked.empty()) {
      if (auto result = fromEntry(start, blocked))
        return *result;
    }

    for (auto *v : blocked) {
      mark(v);
      if (v->wide)
        v->blocked = true;
      else
        layers[v->level].blocked |= bit(v->lane);
    }
    for (auto &item : lost)
      if (item.first->returns == item.second) {
        auto *v = item.first;
        mark(v);
        if (v->wide)
          v->disabled = true;
        else
          layers[v->level].disabled |= bit(v->lane);
      }
    for (auto *v : {stop, escape})
      if (v) {
        mark(v);
        if (v->wide)
          v->extra = true;
        else
          layers[v->level].extra |= bit(v->lane);
      }
    mark(start);
    auto *root = summarize(0, layers.size(), start, false);
    return root[2 * width] & bit(2 * width);
  }
};

// Split the reachable CFG at articulation points of its undirected graph.
// Every path from entry into a child region visits its attachment. Hence
// that attachment can reach *every* member along directed edges within the
// region: take a simple entry path and discard the prefix. In particular
// we can skip arbitrarily many unmodified regions, even wide ones.
class BypassRegions {
  struct Region;
  struct Vertex {
    BypassPort port;
    Region *owner = nullptr;
    std::vector<Region *> children;
    std::vector<Vertex *> adjacent;
    unsigned first = 0, last = 0;
    bool outside = false;

    bool contains(unsigned i) const { return first <= i && i < last; }
  };

  struct Region {
    Vertex *parent;
    BypassPort entry;
    std::vector<Vertex *> members;
    std::unique_ptr<BypassLayers> index;
    unsigned returns = 0;
    bool outside = false;

    unsigned first() const { return members.front()->first; }
    bool contains(unsigned i) const {
      return first() <= i && i < members.back()->last;
    }

    // Which local vertex leads to this descendant?
    BypassPort *via(unsigned i) const {
      auto it = std::lower_bound(members.begin(), members.end(), i,
                                 [](Vertex *v, unsigned n) {
                                   return v->last <= n;
                                 });
      return &(*it)->port;
    }

    // A start inside this region may also leave through the parent.
    // Label each port by up to two distinct ports through which it can
    // reach a normal return. This suffices to exclude its own subtree,
    // even on cycles. Each edge transmits at most two labels.
    void findExits() {
      outside = parent->outside || parent->port.returns > returns;
      using Label = std::pair<BypassPort *, BypassPort *>;
      DenseMap<BypassPort *, Label> labels;
      SmallVector<Label, 16> work;
      if (outside)
        work.emplace_back(&entry, &entry);
      for (auto *v : members)
        if (v->port.returns)
          work.emplace_back(&v->port, &v->port);
      while (!work.empty()) {
        auto item = work.pop_back_val();
        auto &pair = labels[item.first];
        if (pair.second || pair.first == item.second)
          continue;
        if (pair.first)
          pair.second = item.second;
        else
          pair.first = item.second;
        for (auto *pred : item.first->in)
          work.emplace_back(pred, item.second);
      }
      for (auto *v : members) {
        auto pair = labels.lookup(&v->port);
        v->outside = pair.second || (pair.first && pair.first != &v->port);
      }
    }

    bool search(BypassPort *start, BypassPort *stop, bool escape,
                ArrayRef<BypassPort *> blocked,
                const DenseMap<BypassPort *, unsigned> &lost, size_t &wideWork) {
      if (!index)
        index = std::make_unique<BypassLayers>(entry, wideWork);
      return index->bypass(start, stop, escape ? &entry : nullptr, blocked, lost);
    }
  };

  DenseMap<BasicBlock *, Vertex> vertices;
  std::deque<Region> regions;
  size_t wideWork = 0, budget = 0;

  // Iterative low-link DFS. Until the second traversal, first is the
  // discovery number and last is the lowest number reachable by a back
  // edge from this subtree. Including the edge to the parent is harmless
  // because equality also separates a region (including a bridge).
  void split(Vertex *root) {
    unsigned next = 1;
    root->first = root->last = next++;
    SmallVector<Vertex *, 32> work = {root}, pending;
    while (!work.empty()) {
      auto *v = work.back();
      if (!v->adjacent.empty()) {
        auto *w = v->adjacent.back();
        v->adjacent.pop_back();
        if (w->first) {
          v->last = std::min(v->last, w->first);
        } else {
          w->first = w->last = next++;
          pending.push_back(w);
          work.push_back(w);
        }
        continue;
      }
      work.pop_back();
      if (work.empty())
        break;
      auto *parent = work.back();
      parent->last = std::min(parent->last, v->last);
      if (v->last < parent->first)
        continue;
      regions.emplace_back();
      auto &r = regions.back();
      r.parent = parent;
      parent->children.push_back(&r);
      do {
        auto *member = pending.pop_back_val();
        member->owner = &r;
        r.members.push_back(member);
        r.returns += member->port.returns;
      } while (r.members.back() != v);
      parent->port.returns += r.returns;
    }

    // Number the block-cut tree in preorder. Each region and each
    // member's downstream regions now occupy contiguous intervals.
    next = 0;
    work.push_back(root);
    while (!work.empty()) {
      auto *v = work.back();
      if (!v->last) {
        v->last = next;
        work.pop_back();
        continue;
      }
      v->first = next++;
      v->last = 0;
      for (auto *child : v->children)
        for (auto *member : reverse(child->members))
          work.push_back(member);
    }
  }

public:
  explicit BypassRegions(Function &f) {
    auto *entry = &f.getEntryBlock();
    for (auto *bb : depth_first(entry))
      vertices[bb].port.returns = isa<ReturnInst>(bb->getTerminator());
    budget = vertices.size();
    for (auto &item : vertices)
      for (auto *succ : successors(item.first)) {
        ++budget;
        auto &dest = vertices.find(succ)->second;
        item.second.adjacent.push_back(&dest);
        dest.adjacent.push_back(&item.second);
      }
    split(&vertices.find(entry)->second);

    // Every non-loop edge belongs to exactly one region. One endpoint
    // may be the region's attachment, owned by a different region.
    for (auto &item : vertices) {
      auto &v = item.second;
      for (auto *succ : successors(item.first)) {
        auto &w = vertices.find(succ)->second;
        if (&v == &w)
          continue;
        auto *a = &v.port;
        auto *b = &w.port;
        if (v.owner != w.owner) {
          if (w.owner && w.owner->parent == &v)
            a = &w.owner->entry;
          else
            b = &v.owner->entry;
        }
        a->out.push_back(b);
        b->in.push_back(a);
      }
    }
    for (auto &r : reverse(regions))
      r.findExits();
  }

  // Count frontier probes and the size of recomputed wide gaps. Each
  // query can overrun the budget by at most one pass over the regions.
  bool expensive() const { return wideWork >= budget; }

  // For k use blocks, sort once and charge each failed interval to
  // its single removal. Total query work is O((k+1) log(V+1)) plus
  // the sizes of wide gaps rebuilt for this query. Setup and space are
  // linear in V+E for the fixed word size.
  std::optional<bool> bypass(BasicBlock *start, BasicBlock *stop,
                             const SmallPtrSetImpl<BasicBlock *> &blocked) {
    auto it = vertices.find(start);
    if (it == vertices.end() || (stop && !vertices.count(stop)))
      return std::nullopt;
    auto &source = it->second;
    unsigned sink = stop ? vertices.find(stop)->second.first : ~0u;

    // The start dominates all uses. A use outside its own subtree must
    // therefore be below another member of the start's region. If all
    // uses are downstream of the start itself, skip even that region.
    Region *top = nullptr;
    SmallVector<Vertex *, 8> uses;
    for (auto *bb : blocked) {
      auto pos = vertices.find(bb);
      if (pos == vertices.end())
        continue;
      auto &v = pos->second;
      if (!source.contains(v.first)) {
        top = source.owner;
        if (!top || !top->contains(v.first))
          return std::nullopt;
      }
      uses.push_back(&v);
    }
    if (top)
      uses.push_back(&source);
    llvm::sort(uses, [](Vertex *a, Vertex *b) {
      return a->owner->first() < b->owner->first();
    });

    // Process only regions containing uses, children before parents.
    // A failed region removes all its targets. A successful one needs
    // no adjustment: its attachment can still reach at least one.
    SmallVector<Region *, 8> failed;
    while (!uses.empty()) {
      auto *r = uses.back()->owner;
      SmallVector<BypassPort *, 8> closed;
      do {
        auto *v = uses.pop_back_val();
        if (v != &source)
          closed.push_back(&v->port);
      } while (!uses.empty() && uses.back()->owner == r);

      DenseMap<BypassPort *, unsigned> lost;
      auto *target = r->contains(sink) ? r->via(sink) : nullptr;
      while (!failed.empty() && r->contains(failed.back()->first())) {
        auto *child = failed.pop_back_val();
        if (child->returns)
          lost[r->via(child->first())] += child->returns;
        if (child->contains(sink))
          target = nullptr;
      }
      // A real stop postdominates start and is reachable from it. If
      // outside the top region it is reachable through its attachment,
      // with no further use blocks. Only the top may leave this way.
      if (r == top)
        return r->search(&source.port, target,
                         r->outside || (stop && !r->contains(sink)), closed,
                         lost, wideWork);
      if (!r->search(&r->entry, target, false, closed, lost, wideWork))
        failed.push_back(r);
    }

    unsigned remaining = source.port.returns;
    for (auto *r : failed) {
      remaining -= r->returns;
      if (r->contains(sink))
        stop = nullptr;
    }
    return remaining || source.outside || stop;
  }
};

// Once repeated searches inside wide gaps pay for another pass, share
// them across the whole returning DAG. Use a persistent version per
// longest-path rank: which users are masked can change between queries.
class BypassCuts {
  struct Interval {
    unsigned begin = 0, end = 0;
    bool contains(unsigned i) const { return begin <= i && i < end; }
    void include(unsigned i) {
      begin = std::min(begin, i);
      end = std::max(end, i + 1);
    }
    void merge(Interval b) {
      begin = std::min(begin, b.begin);
      end = std::max(end, b.end);
    }
    bool outside(Interval b) const { return begin < b.begin || end > b.end; }
  };
  struct Vertex {
    Interval dom, post;
    unsigned rank = 0;
  };
  DenseMap<BasicBlock *, unsigned> ids;
  std::vector<Vertex> vertices;

  // A leaf represents a tail at or before rank d. Bound all its heads
  // in dominator order, and just those strictly past d in postdominator
  // order. Empty extrema never witness a path, even against [0,0).
  struct Heads {
    Interval all{~0u, 0}, across{~0u, 0};
    void merge(const Heads &b) {
      all.merge(b.all);
      across.merge(b.across);
    }
  };
  struct Node {
    Heads heads;
    size_t left = 0, right = 0;
  };
  std::deque<Node> nodes;
  std::vector<size_t> roots;
  unsigned limit = 0;

  // Copy only nodes shared with a previous version. Deque references
  // stay valid while descending. Node zero denotes an empty subtree.
  void update(size_t &n, unsigned lo, unsigned hi, unsigned at,
              const Heads &value, size_t first) {
    if (n < first) {
      nodes.push_back(nodes[n]);
      n = nodes.size() - 1;
    }
    auto &node = nodes[n];
    if (hi - lo == 1) {
      node.heads = value;
      return;
    }
    unsigned mid = lo + (hi - lo) / 2;
    if (at < mid)
      update(node.left, lo, mid, at, value, first);
    else
      update(node.right, mid, hi, at, value, first);
    node.heads = nodes[node.left].heads;
    node.heads.merge(nodes[node.right].heads);
  }

  bool witness(size_t n, unsigned lo, unsigned hi, Interval range,
               Interval start, Interval late) const {
    if (!n || hi <= range.begin || range.end <= lo)
      return false;
    auto &node = nodes[n];
    if (range.begin <= lo && hi <= range.end)
      return node.heads.all.outside(start) || node.heads.across.outside(late);
    unsigned mid = lo + (hi - lo) / 2;
    return witness(node.left, lo, mid, range, start, late) ||
           witness(node.right, mid, hi, range, start, late);
  }

  // The supplied postdominator tree can include non-returning exits.
  // On the DAG, insert vertices in postorder under the LCA of their
  // successors, starting with the artificial normal exit (id zero).
  void numberPostDom(const std::vector<SmallVector<unsigned, 2>> &edges) {
    unsigned count = vertices.size();
    std::vector<unsigned> depth(count), size(count, 1), next(count);
    std::vector<std::vector<unsigned>> up;
    for (unsigned n = count; n; n >>= 1)
      up.emplace_back(count);
    for (unsigned i = 1; i < count; ++i) {
      unsigned p = edges[i].front();
      for (unsigned v : drop_begin(edges[i])) {
        if (depth[p] < depth[v])
          std::swap(p, v);
        unsigned delta = depth[p] - depth[v];
        for (unsigned j = 0; delta; ++j, delta >>= 1)
          if (delta & 1)
            p = up[j][p];
        if (p == v)
          continue;
        for (auto &row : reverse(up))
          if (row[p] != row[v]) {
            p = row[p];
            v = row[v];
          }
        p = up[0][p];
      }
      depth[i] = depth[p] + 1;
      up[0][i] = p;
      for (unsigned j = 1; j < up.size(); ++j)
        up[j][i] = up[j - 1][up[j - 1][i]];
    }
    // A parent always has a smaller id. Reserve its children's
    // disjoint preorder intervals without recursing down long chains.
    for (unsigned i = count - 1; i; --i)
      size[up[0][i]] += size[i];
    next[0] = 1;
    for (unsigned i = 1; i < count; ++i) {
      auto &pos = next[up[0][i]];
      vertices[i].post = {pos, pos + size[i]};
      next[i] = pos + 1;
      pos += size[i];
    }
  }

public:
  BypassCuts(Function &f, DominatorTree &dt) {
    SmallVector<BasicBlock *, 32> work;
    for (auto &bb : f)
      if (isa<ReturnInst>(bb.getTerminator()) && dt.getNode(&bb)) {
        ids[&bb] = 0;
        work.push_back(&bb);
      }
    while (!work.empty())
      for (auto *pred : predecessors(work.pop_back_val()))
        if (dt.getNode(pred) && ids.try_emplace(pred, 0).second)
          work.push_back(pred);
    if (ids.empty())
      return;

    SmallVector<BasicBlock *, 32> order = {nullptr};
    for (auto *bb : post_order(&f.getEntryBlock())) {
      auto it = ids.find(bb);
      if (it != ids.end()) {
        it->second = order.size();
        order.push_back(bb);
      }
    }
    // Every entry path to a retained vertex extends to a return, so
    // removing non-returning vertices preserves forward dominance.
    dt.updateDFSNumbers();
    limit = dt.getRootNode()->getDFSNumOut() + 1;
    vertices.resize(order.size());
    vertices[0].dom.begin = limit;
    vertices[0].rank = ~0u;
    std::vector<SmallVector<unsigned, 2>> edges(order.size());
    std::vector<unsigned> seen(order.size());
    unsigned last = 0;
    for (unsigned i = order.size() - 1; i; --i) {
      auto *bb = order[i];
      auto *node = dt.getNode(bb);
      auto &u = vertices[i];
      u.dom = {node->getDFSNumIn(), node->getDFSNumOut()};
      last = std::max(last, u.rank);
      if (isa<ReturnInst>(bb->getTerminator()))
        edges[i].push_back(0);
      for (auto *succ : successors(bb)) {
        unsigned v = ids.lookup(succ);
        if (!v || seen[v] == i)
          continue;
        if (v >= i)
          return; // A cycle on a returning path. Keep the region search.
        seen[v] = i;
        vertices[v].rank = std::max(vertices[v].rank, u.rank + 1);
        edges[i].push_back(v);
      }
    }
    numberPostDom(edges);

    // One insertion per tail, one change per distinct real head rank.
    // Scan backwards so a change at d already excludes all heads at d.
    struct Change {
      unsigned at;
      Heads value;
    };
    std::vector<std::vector<Change>> changes(last + 1);
    for (unsigned i = 1; i < order.size(); ++i) {
      auto &out = edges[i];
      llvm::sort(out, [&](unsigned a, unsigned b) {
        return vertices[a].rank > vertices[b].rank;
      });
      Heads value;
      for (unsigned v : out)
        value.all.include(vertices[v].dom.begin);
      unsigned at = vertices[i].dom.begin;
      unsigned prev = ~0u;
      for (unsigned v : out) {
        unsigned rank = vertices[v].rank;
        if (rank != prev)
          changes[rank].push_back({at, value});
        value.across.include(vertices[v].post.begin);
        prev = rank;
      }
      changes[vertices[i].rank].push_back({at, value});
    }
    nodes.emplace_back();
    size_t root = 0;
    for (auto &batch : changes) {
      size_t first = nodes.size();
      for (auto &change : batch)
        update(root, 0, limit, change.at, change.value, first);
      roots.push_back(root);
    }
  }

  // O((V+E) log(V+1)) setup and space, O((k+1) log(V+1)) per query.
  std::optional<bool> bypass(BasicBlock *start, BasicBlock *stop,
                             const SmallPtrSetImpl<BasicBlock *> &blocked) const {
    if (roots.empty() || !ids.count(start) || (stop && !ids.count(stop)))
      return std::nullopt;
    // A real stop postdominates the start and every returning use.
    // A normal suffix from it cannot visit a use: it would have to
    // revisit the stop, impossible on a DAG.
    Interval source = vertices[ids.lookup(start)].dom;
    SmallVector<const Vertex *, 8> uses;
    for (auto *bb : blocked) {
      if (bb == start || bb == stop)
        return false;
      if (unsigned id = ids.lookup(bb)) {
        auto &v = vertices[id];
        if (!source.contains(v.dom.begin))
          return std::nullopt;
        uses.push_back(&v);
      }
    }
    if (uses.empty())
      return true;

    // First discard redundant blockers in dominator order. Any path
    // visiting a discarded use already visits a retained ancestor.
    llvm::sort(uses, [](const Vertex *a, const Vertex *b) {
      return a->dom.begin < b->dom.begin;
    });
    unsigned end = 0, count = 0;
    for (auto *v : uses)
      if (v->dom.begin >= end) {
        end = v->dom.end;
        uses[count++] = v;
      }
    uses.resize(count);
    // Any three ranks admit a median d with at most one exception
    // on either side. Also admit arbitrarily many blockers at d.
    unsigned d = 0, second = 0;
    for (auto *v : uses) {
      if (v->rank >= d) {
        second = d;
        d = v->rank;
      } else {
        second = std::max(second, v->rank);
      }
    }
    if (count > 1)
      d = second;
    Interval late;
    bool early = false;
    for (auto *v : uses) {
      if (v->rank > d)
        late = v->post;
      if (v->rank < d) {
        if (early)
          return std::nullopt;
        early = true;
      }
    }

    // At or before d, the reachable tails inside D(start) are exactly
    // those outside the forbidden subtrees. An earlier blocker can be
    // avoided iff it does not dominate the tail. A blocker at d can
    // only remove itself at these ranks. An edge leaving D(start) even
    // before d escapes all blockers: reaching one would contradict
    // dominance, since it cannot revisit start. Otherwise the first
    // edge across d must have a suffix avoiding the lone late blocker.
    unsigned pos = source.begin;
    for (auto *v : uses) {
      if (v->rank > d)
        continue;
      if (pos < v->dom.begin &&
          witness(roots[d], 0, limit, {pos, v->dom.begin}, source, late))
        return true;
      pos = v->dom.end;
    }
    return pos < source.end &&
           witness(roots[d], 0, limit, {pos, source.end}, source, late);
  }
};

// Reduce the CFG once to a graph of paths in series and in parallel. Each
// block is a leaf of exactly one expression. A use closes its leaf, closing
// a series if any part closes and a parallel choice only if both arms close.
// A query touches just the uses and the remaining graph, independent of the
// size and nesting depth of the reduced regions.
class BypassGraph {
  struct Path {
    enum Kind { Block, Series, Parallel } kind;
    Path *left, *right;
    unsigned width, first = 0;
    BasicBlock *dest = nullptr;
    Path *parent = nullptr, *series = nullptr;
  };
  // A null path is always open. A null destination is a normal return.
  std::deque<Path> paths;
  struct Vertex {
    Path *leaf = nullptr, *body = nullptr;
    std::set<BasicBlock *> in;
    std::map<BasicBlock *, Path *> out;
    bool exit = false;
  };
  DenseMap<BasicBlock *, Vertex> graph;
  size_t residual = 0;
  std::optional<BypassRegions> regions;
  std::optional<BypassCuts> cuts;

  Path *join(Path::Kind kind, Path *l, Path *r) {
    if (kind == Path::Series && (!l || !r))
      return l ? l : r;
    unsigned width = (l ? l->width : 0) + (r ? r->width : 0);
    paths.push_back({kind, l, r, width});
    return &paths.back();
  }

  // A self-loop or a path with no predecessor can only help a query
  // starting inside it. Such a query must next visit b. Keep the path
  // as an optional prefix so that failures elsewhere inside it are local.
  void prefix(BasicBlock *b, Path *path) {
    auto &v = graph[b];
    v.body = join(Path::Series, join(Path::Parallel, nullptr, path), v.body);
  }

  void link(BasicBlock *a, BasicBlock *b, Path *path) {
    auto &v = graph[a];
    if (a == b) {
      prefix(a, path);
      return;
    }
    auto edge = v.out.emplace(b, path);
    if (!edge.second)
      edge.first->second = join(Path::Parallel, edge.first->second, path);
    else if (b)
      graph[b].in.insert(a);
  }

public:
  BypassGraph(Function &f, PostDominatorTree &pdt) {
    // O((blocks + edges) log blocks) construction and linear space. Remove
    // paths that cannot reach a root of the chosen postdominator tree.
    SmallVector<BasicBlock *, 32> work;
    for (auto &bb : f) {
      if (!pdt.getNode(&bb))
        continue;
      auto &v = graph[&bb];
      paths.push_back({Path::Block, nullptr, nullptr, 1});
      v.body = v.leaf = &paths.back();
      work.push_back(&bb);
    }
    for (auto *root : pdt.roots()) {
      if (isa<ReturnInst>(root->getTerminator()))
        link(root, nullptr, nullptr);
      else
        graph[root].exit = true;
    }
    // If a successor must revisit bb before any exit, a simple path
    // to an exit cannot take this edge, even when starting in the loop.
    for (auto *bb : work)
      for (auto *succ : successors(bb))
        if (graph.count(succ) && !pdt.dominates(bb, succ))
          link(bb, succ, nullptr);

    while (!work.empty()) {
      auto *bb = work.pop_back_val();
      auto &v = graph[bb];
      if (v.exit || v.in.size() > 1 || v.out.size() != 1)
        continue;
      auto *a = v.in.empty() ? nullptr : *v.in.begin();
      auto *b = v.out.begin()->first;
      auto *path = join(Path::Series, v.body, v.out.begin()->second);
      if (a) {
        auto &pred = graph[a];
        path = join(Path::Series, pred.out[bb], path);
        pred.out.erase(bb);
      }
      v.in.clear();
      v.out.clear();
      v.body = nullptr;
      if (b) {
        graph[b].in.erase(bb);
        work.push_back(b);
      }
      if (a) {
        link(a, b, path);
        work.push_back(a);
      } else if (b) {
        prefix(b, path);
      }
    }

    // Give each subtree a contiguous interval of leaves. Record the end
    // of the enclosing edge and skip consecutive series gates in one step.
    for (auto &item : graph) {
      if (item.second.body)
        item.second.body->dest = item.first;
      for (auto &edge : item.second.out)
        if (edge.second)
          edge.second->dest = edge.first;
    }
    unsigned next = 0;
    for (auto &p : reverse(paths)) {
      if (!p.parent) {
        p.first = next;
        next += p.width;
      }
      p.series =
          p.parent && p.parent->kind == Path::Series ? p.parent->series : &p;
      unsigned first = p.first;
      for (auto *child : {p.left, p.right}) {
        if (!child)
          continue;
        child->first = first;
        child->dest = p.dest;
        child->parent = &p;
        first += child->width;
      }
    }
  }

  bool bypass(BasicBlock *start, BasicBlock *sink, PostDominatorTree &pdt,
              const SmallPtrSetImpl<BasicBlock *> &blocked, DominatorTree &dt) {
    // When the reduced graph is still expensive, index the original CFG.
    // Charge at most one final search past the threshold. Fully reduced
    // paths have no residual edges and never need this second index.
    if (!regions && residual >= graph.size())
      regions.emplace(*start->getParent());
    if (regions) {
      if (!cuts && regions->expensive())
        cuts.emplace(*start->getParent(), dt);
      if (cuts)
        if (auto result = cuts->bypass(start, sink, blocked))
          return *result;
      if (auto result = regions->bypass(start, sink, blocked))
        return *result;
    }

    auto *source = graph.find(start)->second.leaf;
    SmallPtrSet<Path *, 16> closed, oneArm;
    for (auto *bb : blocked) {
      auto it = graph.find(bb);
      if (it == graph.end())
        continue;
      auto *p = it->second.leaf;
      while (true) {
        auto *top = p->series;
        // A start inside this edge needs only its suffix. A failed
        // factor cuts that suffix exactly for starts in earlier factors.
        // Test even when another failure already closed the entire edge.
        if (top->first <= source->first && source->first < p->first)
          return false;
        if (!closed.insert(top).second || !top->parent)
          break;
        p = top->parent;
        if (oneArm.insert(p).second)
          break;
        // Both children failed. Each such step combines two disjoint
        // failures, so propagation is linear in the number of use blocks.
      }
    }

    // The suffix reaches its destination. Search only the remaining
    // graph, once per vertex and edge in the worst case per query.
    SmallVector<BasicBlock *, 8> work = {source->dest};
    SmallPtrSet<BasicBlock *, 8> seen;
    while (!work.empty()) {
      auto *bb = work.pop_back_val();
      if (!bb)
        return true;
      if (!seen.insert(bb).second)
        continue;
      const auto &v = graph.find(bb)->second;
      if (closed.count(v.body))
        continue;
      // A real sink postdominates start and all returning uses. Every
      // path to any PDT root must pass it, and from its last occurrence
      // to a root no use is possible. With a virtual sink only an actual
      // return counts (the cached PDT can also have infinite-loop roots).
      if (sink && (v.exit || pdt.dominates(bb, sink)))
        return true;
      residual += v.out.size();
      for (const auto &edge : v.out)
        if (!edge.second || !closed.count(edge.second))
          work.push_back(edge.first);
    }
    return false;
  }
};

struct BypassAnalysis {
  DominatorPaths dom, postDom;
  std::optional<BypassGraph> graph;
  size_t blocks = 0, edgesVisited = 0;
};
} // namespace

// LLVM can speculate an instruction ahead of a conditional without forming a
// select. For example, LICM hoists a square out of a loop while its only user
// stays in one arm inside the loop. If execution skips that arm, the adjoint
// of the hoisted square is zero even when the speculated operand is infinite.
// A use by a protected instruction, in any block, passes on that protection:
// its adjoint is zero whenever the protected user's is. A use by an
// instruction that carries no derivative (`noDerivative`) is ignored, like a
// comparison.
static bool
hasConditionalUses(const Instruction &I, DominatorTree &DT,
                   PostDominatorTree &PDT, BypassAnalysis &analysis,
                   const SmallPtrSetImpl<const Value *> &masked,
                   const SmallPtrSetImpl<const Value *> &noDerivative) {
  BasicBlock *common = nullptr;
  SmallPtrSet<BasicBlock *, 8> blocked;
  bool feedsMasked = false;
  for (const Use &U : I.uses()) {
    auto *user = dyn_cast<Instruction>(U.getUser());
    if (!user)
      return false;
    if (isa<FCmpInst>(user) || noDerivative.count(user))
      continue;
    auto *block = user->getParent();
    if (auto *phi = dyn_cast<PHINode>(user)) {
      // A phi reads its operand on the edge. A backedge carries the value
      // into another iteration; it is not a skipped use in this one.
      block = phi->getIncomingBlock(U.getOperandNo());
      if (DT.dominates(phi->getParent(), block))
        return false;
    } else if (masked.count(user)) {
      feedsMasked = true;
      continue;
    }
    if (block == I.getParent() || !DT.isReachableFromEntry(block))
      return false;
    if (!blocked.insert(block).second)
      continue;
    common = common ? analysis.dom.common(DT, common, block) : block;
    if (!common)
      return false;
  }
  if (!common)
    return feedsMasked;
  if (!DT.dominates(I.getParent(), common))
    return false;
  if (!PDT.dominates(common, I.getParent()))
    return true;

  // Every returning path visits the common dominator. When the uses sit in
  // several blocks, as when each of several branches guards its own use,
  // a path can still bypass all of them; skipping each one on some path is
  // not enough. Search from the common dominator for a path to a normal
  // return that avoids every use block.
  if (blocked.count(common) || !PDT.getNode(common))
    return false;

  // A block that postdominates the common dominator and every use ends the
  // search as well as a return does. Every returning path from a use visits
  // it again, so a returning path meets no use after its last visit there.
  // The search thus stays between the common dominator and that block. Uses
  // on paths that cannot return never start the reverse pass; they do not
  // move that block.
  BasicBlock *sink = common;
  for (auto *B : blocked) {
    if (!sink)
      break;
    if (PDT.getNode(B))
      sink = analysis.postDom.common(PDT, sink, B);
  }
  if (sink == common)
    return true;
  if (sink && blocked.count(sink))
    return false;

  // Most functions need only a few short searches. Finish each one
  // exactly, indexing the graph for subsequent queries once their combined
  // work pays for a pass over the blocks. The last direct search examines
  // at most all CFG edges, so the total direct work is O(blocks + edges).
  if (analysis.edgesVisited >= analysis.blocks) {
    if (!analysis.graph)
      analysis.graph.emplace(*common->getParent(), PDT);
    return analysis.graph->bypass(common, sink, PDT, blocked, DT);
  }

  // Each block is visited once; the use blocks are never entered.
  blocked.insert(common);
  SmallVector<BasicBlock *, 8> work = {common};
  while (!work.empty()) {
    for (auto *succ : successors(work.pop_back_val())) {
      ++analysis.edgesVisited;
      if (!blocked.insert(succ).second)
        continue;
      if (succ == sink || isa<ReturnInst>(succ->getTerminator()))
        return true;
      work.push_back(succ);
    }
  }
  return false;
}

// Fills selectMasked. A value is masked when it is a floating-point
// instruction of oldFunc whose every use is a value operand of a select, a
// comparison (which carries no derivative), or another masked value, and which
// reaches at least one select that way. A select passes no adjoint to the
// operand it did not pick, so in the reverse pass a masked value has a zero
// adjoint wherever the primal discarded it. The converse need not hold.
// LLVM's speculation of a guarded branch into a select (SimplifyCFG's
// two-entry phi folding, InstCombine folding an operation into a select with a
// constant arm, GVN folding a repeated guard) evaluates operands the source
// never computed, such as 1 / 0 or x * x for a rejected nonfinite x.
// Even without a pole, an operand can be nonfinite or have overflowed in an
// earlier multiplication. Keep every masked instruction: checkedMul/checkedDiv
// already omit checks when their partial is a safe floating-point constant.
void GradientUtils::computeSelectMasked() {
  SmallPtrSet<const Instruction *, 16> cand;
  for (auto &BB : *oldFunc)
    for (auto &I : BB)
      if (I.getType()->isFPOrFPVectorTy() && !I.use_empty())
        cand.insert(&I);
  auto compatibleUse = [&](const Use &U) {
    auto *user = dyn_cast<Instruction>(U.getUser());
    if (!user)
      return false;
    if (isa<SelectInst>(user))
      return U.getOperandNo() != 0;
    if (isa<FCmpInst>(user))
      return true;
    return cand.count(user) != 0;
  };
  SmallVector<const Instruction *, 16> work(cand.begin(), cand.end());
  while (!work.empty()) {
    auto *I = work.pop_back_val();
    if (!cand.count(I))
      continue;
    bool ok = true;
    for (const Use &U : I->uses())
      if (!compatibleUse(U)) {
        ok = false;
        break;
      }
    if (ok)
      continue;
    cand.erase(I);
    for (const Value *op : I->operands())
      if (auto *OI = dyn_cast<Instruction>(op))
        if (cand.count(OI))
          work.push_back(OI);
  }
  SmallVector<const Instruction *, 16> reach;
  for (auto *I : cand)
    for (const Use &U : I->uses())
      if (isa<SelectInst>(U.getUser()) && U.getOperandNo() != 0) {
        reach.push_back(I);
        break;
      }
  while (!reach.empty()) {
    auto *I = reach.pop_back_val();
    if (!selectMasked.insert(I).second)
      continue;
    for (const Value *op : I->operands())
      if (auto *OI = dyn_cast<Instruction>(op))
        if (cand.count(OI) && !selectMasked.count(OI))
          reach.push_back(OI);
  }

  // A floating-point value that reaches nothing but comparisons, directly or
  // through other such values, carries no derivative: its adjoint is zero on
  // every execution, so a zero adjoint can only ever give a zero product.
  // LLVM hoists such values with the rest of a guarded expression, as in a
  // width `b - a` that only a comparison reads, and they must not keep their
  // operands from being protected. An instruction that may write memory can
  // pass a derivative on through memory, so it never qualifies.
  SmallPtrSet<const Value *, 16> noDerivative;
  for (auto &BB : *oldFunc)
    for (auto &I : BB)
      if (I.getType()->isFPOrFPVectorTy() && !I.mayWriteToMemory())
        noDerivative.insert(&I);
  SmallVector<const Instruction *, 16> dead;
  for (const Value *V : noDerivative)
    dead.push_back(cast<Instruction>(V));
  while (!dead.empty()) {
    auto *I = dead.pop_back_val();
    if (!noDerivative.count(I))
      continue;
    bool none = true;
    for (const User *U : I->users())
      if (!isa<FCmpInst>(U) && !noDerivative.count(U)) {
        none = false;
        break;
      }
    if (none)
      continue;
    noDerivative.erase(I);
    for (const Value *op : I->operands())
      if (noDerivative.count(op))
        dead.push_back(cast<Instruction>(op));
  }
  for (const Value *V : noDerivative)
    selectMasked.insert(V);

  // Share one tree across the worklist. Reuse the cached analysis when
  // there are no exceptional exits.
  std::optional<ReturningPostDominatorTree> returning;
  PostDominatorTree *PDT = OrigPDT;
  if (!notForAnalysis.empty())
    PDT = &returning.emplace(*oldFunc);

  BypassAnalysis analysis;

  // Decide users before their operands, so that protection propagates along
  // a hoisted expression. Whether a value needs protection depends on which
  // of its users have it, and can only change towards protection as more of
  // them do. A user other than a phi sits later in its operand's block or in
  // a block that block dominates, so visiting the dominator tree in
  // post-order, each block from its end, decides each value once, after all
  // of its users. Values in unreachable blocks have users only there, and
  // reachable values may have users there, so those blocks go first. An
  // operand is examined again only when a user it saw undecided is protected
  // later, which this order leaves to the order among unreachable blocks.
  // A phi merges paths and cannot itself be hoisted.
  SmallVector<const Instruction *, 32> order;
  auto visit = [&](BasicBlock &BB) {
    ++analysis.blocks;
    for (auto &I : reverse(BB))
      if (I.getType()->isFPOrFPVectorTy() && !isa<PHINode>(I))
        order.push_back(&I);
  };
  for (auto &BB : *oldFunc)
    if (!OrigDT->isReachableFromEntry(&BB))
      visit(BB);
  for (auto *node : post_order(OrigDT->getRootNode()))
    visit(*node->getBlock());
  SmallPtrSet<const Instruction *, 32> decided;
  SmallVector<const Instruction *, 32> pending(order.rbegin(), order.rend());
  while (!pending.empty()) {
    auto *I = pending.pop_back_val();
    if (selectMasked.count(I))
      continue;
    decided.insert(I);
    if (!hasConditionalUses(*I, *OrigDT, *PDT, analysis, selectMasked,
                            noDerivative))
      continue;
    selectMasked.insert(I);
    for (const Value *op : I->operands())
      if (auto *OI = dyn_cast<Instruction>(op))
        if (decided.count(OI) && !selectMasked.count(OI))
          pending.push_back(OI);
  }
}
