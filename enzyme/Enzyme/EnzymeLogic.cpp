//===- EnzymeLogic.cpp - Implementation of forward and reverse pass generation//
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
// This file defines two functions CreatePrimalAndGradient and
// CreateAugmentedPrimal. CreatePrimalAndGradient takes a function, known
// TypeResults of the calling context, known activity analysis of the
// arguments. It creates a corresponding gradient
// function, computing the primal as well if requested.
// CreateAugmentedPrimal takes similar arguments and creates an augmented
// primal pass.
//
//===----------------------------------------------------------------------===//
#include "EnzymeLogic.h"
#include "ActivityAnalysis.h"
#include "AdjointGenerator.h"
#include "CApi.h"
#include "EnzymeLogic.h"
#include "PoolAllocations.h"
#include "TypeAnalysis/TypeAnalysis.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/PointerUnion.h"
#include "llvm/ADT/SCCIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/IR/Constant.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/GlobalValue.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/Support/ErrorHandling.h"
#include <cmath>

#if LLVM_VERSION_MAJOR >= 16
#define private public
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Transforms/Utils/ScalarEvolutionExpander.h"
#undef private
#else
#include "SCEV/ScalarEvolution.h"
#include "SCEV/ScalarEvolutionExpander.h"
#endif

#include "llvm/Analysis/DependenceAnalysis.h"
#include <deque>

#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Verifier.h"

#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/ValueTracking.h"

#include "llvm/Demangle/Demangle.h"

#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"

#include "llvm/Analysis/BasicAliasAnalysis.h"
#include "llvm/Analysis/GlobalsModRef.h"
#include "llvm/Analysis/TypeBasedAliasAnalysis.h"

#include "llvm/Support/AMDGPUMetadata.h"
#include "llvm/Support/TimeProfiler.h"

#include "llvm/ADT/SCCIterator.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringSet.h"

#include "DiffeGradientUtils.h"
#include "FunctionUtils.h"
#include "GradientUtils.h"
#include "InstructionBatcher.h"
#include "LibraryFuncs.h"
#include "NumberParts.h"
#include "TraceGenerator.h"
#include "Utils.h"
#include "VTableShadows.h"

#define addAttribute addAttributeAtIndex
#define getAttribute getAttributeAtIndex
#define removeAttribute removeAttributeAtIndex

using namespace llvm;

// Enzyme.cpp: whether read-only-or-throw inference runs.
extern llvm::cl::opt<bool> EnzymeDetectReadThrow;

extern "C" {
llvm::cl::opt<bool>
    EnzymePrint("enzyme-print", cl::init(false), cl::Hidden,
                cl::desc("Print before and after fns for autodiff"));

llvm::cl::opt<bool>
    EnzymePrintUnnecessary("enzyme-print-unnecessary", cl::init(false),
                           cl::Hidden,
                           cl::desc("Print unnecessary values in function"));

cl::opt<bool> looseTypeAnalysis("enzyme-loose-types", cl::init(false),
                                cl::Hidden,
                                cl::desc("Allow looser use of types"));

cl::opt<bool> nonmarkedglobals_inactiveloads(
    "enzyme_nonmarkedglobals_inactiveloads", cl::init(true), cl::Hidden,
    cl::desc("Consider loads of nonmarked globals to be inactive"));

cl::opt<bool> EnzymeJuliaAddrLoad(
    "enzyme-julia-addr-load", cl::init(false), cl::Hidden,
    cl::desc("Mark all loads resulting in an addr(13)* to be legal to redo"));

cl::opt<bool> EnzymeConstOriginWrites(
    "enzyme-const-origin-writes", cl::init(true), cl::Hidden,
    cl::desc("Under static activity, in a module flagged "
             "enzyme_const_args_disjoint, do not count a later write of "
             "differentiable data alone as overwriting memory reached from a "
             "constant argument"));

cl::opt<bool> EnzymeAssumeUnknownNoFree(
    "enzyme-assume-unknown-nofree", cl::init(false), cl::Hidden,
    cl::desc("Assume unknown instructions are nofree as needed"));

cl::opt<bool>
    EnzymeCoalesceTape("enzyme-coalesce-tape", cl::init(true), cl::Hidden,
                       cl::desc("Coalesce mutually exclusive tape slots"));

LLVMValueRef (*EnzymeFixupReturn)(LLVMBuilderRef, LLVMValueRef) = nullptr;
}

/// Memoized argumentNotCaptured answers for one unchanged module.
struct ArgumentCaptureCache {
  DenseMap<Argument *, bool> results;
  /// Queries in progress. Meeting one again means recursion, which the query
  /// answers conservatively.
  SmallPtrSet<Argument *, 4> active;
};

static bool notCapturedThroughCalls(Value *V, TargetLibraryInfo &TLI,
                                    ArgumentCaptureCache *cache);

/// Whether the body of the function owning pointer argument A never captures
/// it (notCapturedThroughCalls), or A is marked nocapture.
static bool argumentNotCaptured(Argument *A, TargetLibraryInfo &TLI,
                                ArgumentCaptureCache &cache) {
  if (A->hasNoCaptureAttr())
    return true;
  auto found = cache.results.find(A);
  if (found != cache.results.end())
    return found->second;
  if (!cache.active.insert(A).second)
    return false;
  bool res = notCapturedThroughCalls(A, TLI, &cache);
  cache.active.erase(A);
  cache.results[A] = res;
  return res;
}

/// Whether V is never captured, as notCaptured decides, except that V passed
/// to a call without a nocapture attribute is followed into the body of the
/// called function (with the call's calling convention). LLVM infers no
/// attributes for a linkonce_odr body, such as the C++ runtime helpers a
/// static derivative calls; the one-definition rule makes every body that may
/// replace it at link time behave the same. Without cache, this is notCaptured.
static bool notCapturedThroughCalls(Value *V, TargetLibraryInfo &TLI,
                                    ArgumentCaptureCache *cache) {
  if (!cache)
    return notCaptured(V, &TLI);
  if (isa<ConstantPointerNull, UndefValue, PoisonValue>(V))
    return true;
  SmallVector<std::pair<Instruction *, Value *>, 4> todo;
  for (auto U : V->users())
    if (auto I = dyn_cast<Instruction>(U))
      todo.emplace_back(I, V);
  SmallPtrSet<Instruction *, 8> seen;
  while (!todo.empty()) {
    auto [UI, prev] = todo.pop_back_val();
    if (!seen.insert(UI).second)
      continue;
    if (isPointerArithmeticInst(UI, /*includephi*/ true,
                                /*includebin*/ true) ||
        isa<SelectInst>(UI)) {
      for (auto U2 : UI->users())
        if (auto I2 = dyn_cast<Instruction>(U2))
          todo.emplace_back(I2, UI);
        else
          return false;
      continue;
    }
    // Writing or copying the memory V points to does not capture V.
    if (isa<MemSetInst>(UI) || isa<MemTransferInst>(UI))
      continue;
    if (auto CI = dyn_cast<CallBase>(UI)) {
      // Freeing the memory does not capture it.
      if (isDeallocationCall(CI, TLI))
        continue;
      for (auto &op : CI->operands()) {
        if (op.get() != prev)
          continue;
        // As the callee, or in an operand bundle such as a garbage collector's
        // roots, V may be kept.
        if (!CI->isArgOperand(&op))
          return false;
        unsigned i = CI->getArgOperandNo(&op);
        if (isNoCapture(CI, i))
          continue;
        auto F = CI->getCalledFunction();
        if (F && !F->empty() && !F->isInterposable() &&
            F->getCallingConv() == CI->getCallingConv() && i < F->arg_size() &&
            argumentNotCaptured(F->getArg(i), TLI, *cache))
          continue;
        return false;
      }
      continue;
    }
    if (isa<CmpInst>(UI) || isa<LoadInst>(UI))
      continue;
    // Storing into it.
    if (auto SI = dyn_cast<StoreInst>(UI))
      if (SI->getValueOperand() != prev)
        continue;
    return false;
  }
  return true;
}

/// Whether obj is an alloca, an allocation made in this function, or a noalias
/// argument, whose address is never captured. No pointer loaded from memory
/// can reach such memory while this function runs: a local object's address
/// was never stored, and accessing a noalias argument's memory through a
/// pointer not derived from it while it is modified would be undefined. Given
/// cache, calls without a nocapture attribute are followed into their bodies
/// (notCapturedThroughCalls).
static bool isUncapturedLocalOrNoaliasArgMemory(
    Value *obj, TargetLibraryInfo &TLI, ArgumentCaptureCache *cache = nullptr) {
  if (isa<AllocaInst>(obj) || isAllocationCall(obj, TLI))
    return notCapturedThroughCalls(obj, TLI, cache);
  if (auto arg = dyn_cast<Argument>(obj))
    return arg->hasNoAliasAttr() && notCapturedThroughCalls(arg, TLI, cache);
  return false;
}

/// Whether I writes only to uncaptured local or noalias argument memory (see
/// isUncapturedLocalOrNoaliasArgMemory), or does not write at all (a lifetime
/// marker).
///
/// A call that, unless it throws, writes only memory it allocated and its
/// sret-like arguments (LocalReadOnlyOrThrow) qualifies, provided each such
/// argument is uncaptured local or noalias argument memory.
static bool
writesOnlyUncapturedLocalOrNoaliasArgMemory(Instruction *I,
                                            TargetLibraryInfo &TLI,
                                            ArgumentCaptureCache *cache =
                                                nullptr) {
  Value *ptr = nullptr;
  if (auto SI = dyn_cast<StoreInst>(I)) {
    ptr = SI->getPointerOperand();
  } else if (auto II = dyn_cast<IntrinsicInst>(I)) {
    switch (II->getIntrinsicID()) {
    case Intrinsic::lifetime_start:
    case Intrinsic::lifetime_end:
    case Intrinsic::assume:
#if LLVM_VERSION_MAJOR >= 20
    case Intrinsic::fake_use:
#endif
#if LLVM_VERSION_MAJOR >= 13
    case Intrinsic::experimental_noalias_scope_decl:
#endif
      // Marks the memory's lifetime or assumptions without writing anything
      // into it.
      return true;
    case Intrinsic::memset:
    case Intrinsic::memcpy:
    case Intrinsic::memmove:
      ptr = II->getArgOperand(0);
      break;
    default:
      break;
    }
  } else if (auto CB = dyn_cast<CallBase>(I)) {
    if (isDebugFunction(CB->getCalledFunction()))
      return true;
    if (!isLocalReadOnlyOrThrow(CB))
      return false;
    for (unsigned i = 0; i < CB->arg_size(); ++i) {
      auto arg = CB->getArgOperand(i);
      if (!arg->getType()->isPointerTy())
        continue;
      if (isReadOnly(CB, i))
        continue;
      if (!isUncapturedLocalOrNoaliasArgMemory(getBaseObject(arg), TLI, cache))
        return false;
    }
    return true;
  }
  if (!ptr)
    return false;
  return isUncapturedLocalOrNoaliasArgMemory(getBaseObject(ptr), TLI, cache);
}

// What the writes that follow a call in its caller may store
// (subsequent_calls_may_write): the called function cannot see them, so they
// may overwrite memory it read. 0 means no such writes, and every other value
// means some, so code that reads the value as a bool stays conservative.
// SubsequentWriteAny (what `true` meant) covers any write.
// SubsequentWritePointers covers stores of pointer values only, such as a
// pointer stored back into the object it was loaded from. Such a store cannot
// overwrite memory that holds integers or floats: in C that is strict
// aliasing, and Julia keeps object references only where its garbage
// collector looks for them, never inside numeric data. Stores of numbers stay
// Any: Julia may reinterpret floating-point data as integers in place.
// SubsequentWriteDifferentiable covers writes only through differentiable
// pointers, as activity analysis classifies them under static activity
// (writesOnlyDifferentiableData), whatever they store: zeros, constants or
// differentiable data. Such a write cannot overwrite memory reached from a
// constant argument
// (isConstantOrigin) when the module carries the flag
// enzyme_const_args_disjoint: its caller then checks, before each call, that
// no memory reachable from a constant argument is reachable from the other
// arguments. A differentiable pointer derives from those other arguments or
// from memory the function creates, so it cannot reach memory of constant
// origin. Without that check the write may reach it: a constant argument can
// hold a reference to a buffer that another argument passes as differentiable.
// It may overwrite any other memory, as Any does.
// SubsequentWriteTBAA covers stores of non-pointer values that carry a TBAA
// access tag (subsequentWriteTag), such as a status code a C++ caller stores
// through an output pointer. Their tags travel beside the kinds as one tuple
// (subsequent_write_tags). Such a store overwrites only a read whose own
// access tag TBAA says may alias one of them: LLVM's optimizer already relies
// on accesses with such tags not overlapping, and a front end that
// reinterprets memory in place, as Julia does, gives both accesses one tag. A
// read without a tag is overwritten as by Any, and so is every read when the
// kind arrives without its tags (normalizedWrites).
// SubsequentWritesDifferentiablePointers is not a kind but a property of all
// the writes the kinds beside it describe: each of them writes only through
// differentiable pointers (writesOnlyDifferentiableData), whatever its kind.
// A call site sets it for its callee where the callee may call a custom rule
// (mayCallCustomRule): the rule may read memory of constant origin through a
// pointer it loads from an operand that activity analysis holds active, which
// its front end can prove constant, and such writes cannot reach that memory
// (SubsequentWriteDifferentiable). The caching decisions here ignore it
// (normalizedWrites); the custom rule's front end receives the writes it
// covers as SubsequentWriteDifferentiable
// (CallOverwriteInfo::customUnclassifiedWrites).
enum : uint8_t {
  SubsequentWriteAny = 1,
  SubsequentWritePointers = 2,
  SubsequentWriteDifferentiable = 4,
  SubsequentWriteTBAA = 8,
  SubsequentWritesDifferentiablePointers = 16,
};

// The kind of subsequent write that I is, before asking whether it writes
// only differentiable data.
static uint8_t subsequentWriteKind(Instruction *I) {
  if (auto SI = dyn_cast<StoreInst>(I))
    if (SI->getValueOperand()->getType()->isPointerTy())
      return SubsequentWritePointers;
  return SubsequentWriteAny;
}

// writes with the writes of kind added. Any absorbs the other kinds, so equal
// meanings make equal cache keys.
static uint8_t addSubsequentWrite(uint8_t writes, uint8_t kind) {
  writes |= kind;
  return (writes & SubsequentWriteAny) ? SubsequentWriteAny : writes;
}

// The TBAA access tag of I when I is a store of a non-pointer value that
// carries one (see SubsequentWriteTBAA), and null otherwise.
static MDNode *subsequentWriteTag(Instruction *I) {
  auto SI = dyn_cast<StoreInst>(I);
  if (!SI || SI->getValueOperand()->getType()->isPtrOrPtrVectorTy())
    return nullptr;
  return SI->getMetadata(LLVMContext::MD_tbaa);
}

// The most distinct tags SubsequentWriteTBAA carries. More make the writes
// Any, which keeps cache keys and the comparison per read small.
static constexpr unsigned MaxSubsequentWriteTags = 8;

// tags, a tuple of access tags or null, with tag added, as one uniqued tuple
// per set so that equal sets make equal cache keys. Null when the set would
// hold more than MaxSubsequentWriteTags.
static const MDNode *addSubsequentWriteTag(const MDNode *tags, MDNode *tag) {
  SmallVector<Metadata *, 4> elts;
  if (tags)
    for (auto &op : tags->operands()) {
      if (op.get() == tag)
        return tags;
      elts.push_back(op.get());
    }
  if (elts.size() >= MaxSubsequentWriteTags)
    return nullptr;
  elts.push_back(tag);
  llvm::sort(elts, std::less<Metadata *>());
  return MDTuple::get(tag->getContext(), elts);
}

// writes as an analysis uses them: SubsequentWriteTBAA without its tags means
// any write.
static uint8_t normalizedWrites(uint8_t writes, const MDNode *tags) {
  writes &= ~SubsequentWritesDifferentiablePointers;
  if ((writes & SubsequentWriteAny) || ((writes & SubsequentWriteTBAA) && !tags))
    return writes ? SubsequentWriteAny : 0;
  return writes;
}

// The tags that belong with writes (see normalizedWrites).
static const MDNode *normalizedWriteTags(uint8_t writes, const MDNode *tags) {
  return (normalizedWrites(writes, tags) & SubsequentWriteTBAA) ? tags
                                                                : nullptr;
}

// Whether memory known to hold values of type CT cannot hold a pointer.
static bool holdsNoPointers(ConcreteType CT) {
  return CT == BaseType::Integer || CT.isFloat();
}

// Whether writes may overwrite memory read as values of type read. constOrigin
// says that the memory is reached from a constant argument (isConstantOrigin).
// SubsequentWriteTBAA needs the read's tag (CacheAnalysis::tbaaMayAliasAny).
static bool subsequentWritesMayOverwrite(uint8_t writes, ConcreteType read,
                                         bool constOrigin) {
  if (writes == 0)
    return false;
  if (writes & SubsequentWriteAny)
    return true;
  if ((writes & SubsequentWritePointers) && !holdsNoPointers(read))
    return true;
  if ((writes & SubsequentWriteDifferentiable) && !constOrigin)
    return true;
  return false;
}

struct CacheAnalysis {

  const ValueMap<const CallInst *, SmallPtrSet<const CallInst *, 1>>
      &allocationsWithGuaranteedFree;
  const ValueMap<Value *, GradientUtils::Rematerializer>
      &rematerializableAllocations;
  TypeResults &TR;
  AAResults &AA;
  Function *oldFunc;
  ScalarEvolution &SE;
  LoopInfo &OrigLI;
  DominatorTree &OrigDT;
  TargetLibraryInfo &TLI;
  const SmallPtrSetImpl<BasicBlock *> &unnecessaryBlocks;
  const uint8_t subsequent_calls_may_write;
  // With SubsequentWriteTBAA, the access tags of those writes.
  const MDNode *const subsequent_write_tags;
  // Whether those writes are all only through differentiable pointers
  // (SubsequentWritesDifferentiablePointers).
  const bool subsequent_writes_differentiable_pointers;
  const std::vector<bool> &overwritten_args;
  DerivativeMode mode;
  std::map<Value *, bool> seen;
  AllocWrittenBeforeLoadCache allocWrittenBeforeLoad;
  DisjointViews disjointViews;
  // At entry the frontend checks disjointness of the constant inputs. In a
  // nested call, an inactive argument can instead be a local header linking
  // to storage the caller writes through a differentiable pointer. Only
  // arguments of proven constant origin inherit the disjointness guarantee.
  std::vector<bool> constantOriginArgs;
  // The fields of the slots the caller passes as arguments that hold only
  // null and pointers of constant origin for the whole call
  // (CallOverwriteInfo::constantOriginFields), empty when there are none.
  std::vector<uint64_t> constantOriginFields;
  bool omp;
  // The function's own activity analysis, already run
  // (forceActiveDetection), or null where none is available.
  GradientUtils *gutils;
  CacheAnalysis(
      const ValueMap<const CallInst *, SmallPtrSet<const CallInst *, 1>>
          &allocationsWithGuaranteedFree,
      const ValueMap<Value *, GradientUtils::Rematerializer>
          &rematerializableAllocations,
      TypeResults &TR, AAResults &AA, Function *oldFunc, ScalarEvolution &SE,
      LoopInfo &OrigLI, DominatorTree &OrigDT, TargetLibraryInfo &TLI,
      const SmallPtrSetImpl<BasicBlock *> &unnecessaryBlocks,
      uint8_t subsequent_calls_may_write, const MDNode *subsequent_write_tags,
      const std::vector<bool> &overwritten_args, DerivativeMode mode, bool omp,
      GradientUtils *gutils = nullptr)
      : allocationsWithGuaranteedFree(allocationsWithGuaranteedFree),
        rematerializableAllocations(rematerializableAllocations), TR(TR),
        AA(AA), oldFunc(oldFunc), SE(SE), OrigLI(OrigLI), OrigDT(OrigDT),
        TLI(TLI), unnecessaryBlocks(unnecessaryBlocks),
        subsequent_calls_may_write(normalizedWrites(subsequent_calls_may_write,
                                                    subsequent_write_tags)),
        subsequent_write_tags(normalizedWriteTags(subsequent_calls_may_write,
                                                  subsequent_write_tags)),
        subsequent_writes_differentiable_pointers(
            (subsequent_calls_may_write &
             SubsequentWritesDifferentiablePointers) &&
            normalizedWrites(subsequent_calls_may_write,
                             subsequent_write_tags)),
        overwritten_args(overwritten_args), mode(mode), omp(omp),
        gutils(gutils) {}

  // Whether writes of differentiable data alone may be taken not to overwrite
  // memory of constant origin (SubsequentWriteDifferentiable). It needs the
  // module flag enzyme_const_args_disjoint, set by a caller that checks before
  // each call that memory reachable from the constant arguments shares no
  // bytes with memory reachable from the other arguments. A constant argument
  // can otherwise hold a reference to a buffer that another argument passes as
  // differentiable and the function writes.
  //
  // It also needs activity decided when the function is compiled: with
  // runtime activity a pointer may be active statically and constant when it
  // runs.
  //
  // A derivative that another derivative differentiates again (a module with
  // the flag enzyme_no_tape_arena, which Enzyme.jl sets on the inner derivative
  // of a nested one) keeps its copies as well. Reading a constant argument's
  // memory again instead of a copy keeps a pointer into that memory in the
  // tape, and an outer derivative cannot yet differentiate a tape that holds
  // a pointer to constant memory beside active ones: Forward over Reverse of a
  // BLAS product with nothing written after it fails that way already.
  bool staticActivity() const {
    const Module *M = oldFunc->getParent();
    return EnzymeConstOriginWrites && gutils && !gutils->runtimeActivity &&
           M->getModuleFlag("enzyme_const_args_disjoint") &&
           !M->getModuleFlag("enzyme_no_tape_arena");
  }

  // Records in the module that a caching decision took a write of
  // differentiable data not to overwrite memory of constant origin. The
  // derivative is then right only for calls whose constant arguments share no
  // memory with the other arguments, which the caller that set
  // enzyme_const_args_disjoint has to check before each call; without this
  // flag the derivative is the one it would be without
  // enzyme_const_args_disjoint, and no check is needed.
  void reliesOnDisjointConstantArguments() const {
    Module *M = oldFunc->getParent();
    if (!M->getModuleFlag("enzyme_const_origin_relied"))
      M->addModuleFlag(Module::Warning, "enzyme_const_origin_relied", 1);
  }

  // Whether V, a pointer, is reached from a constant argument of this function
  // only: the argument itself, a pointer derived from it or loaded through such
  // a pointer, one read back from a stack slot field that holds only such
  // pointers (slotFieldHoldsConstantOrigin), or a merge of those. Activity
  // analysis holds every such pointer inactive by definition, without searching
  // for stores into the memory it points to (ActivityAnalyzer::isConstantValue,
  // "arg const from orig" and "inactive from inactive origin"). A constant
  // byval argument counts when its copy keeps only what the caller passed and
  // values computed from that: activity analysis then holds it constant from
  // the start, and the pointers in the copy derive from the ones the caller
  // passed, as with a constant pointer to the caller's memory.
  bool isConstantOrigin(Value *V) {
    if (!staticActivity())
      return false;
    SmallPtrSet<Value *, 4> visiting;
    return isConstantOrigin(V, visiting);
  }
  bool isConstantOrigin(Value *V, SmallPtrSetImpl<Value *> &visiting) {
    V = getBaseObject(V);
    // A merge that reaches itself again holds what its other incoming values
    // hold.
    if (!visiting.insert(V).second)
      return true;
    if (auto arg = dyn_cast<Argument>(V))
      return arg->getParent() == oldFunc &&
             arg->getArgNo() < gutils->ArgDiffeTypes.size() &&
             gutils->ArgDiffeTypes[arg->getArgNo()] == DIFFE_TYPE::CONSTANT &&
             (constantOriginArgs.empty() ||
              (arg->getArgNo() < constantOriginArgs.size() &&
               constantOriginArgs[arg->getArgNo()])) &&
             (!arg->hasByValAttr() || byValCopyHoldsOnlyPassedData(arg));
    if (auto LI = dyn_cast<LoadInst>(V)) {
      if (auto AI =
              dyn_cast<AllocaInst>(getBaseObject(LI->getPointerOperand())))
        return slotFieldHoldsConstantOrigin(AI, LI, visiting);
      if (readsArgFieldOfConstantOrigin(LI))
        return true;
      return isConstantOrigin(LI->getPointerOperand(), visiting);
    }
    if (auto EVI = dyn_cast<ExtractValueInst>(V))
      return isConstantOrigin(EVI->getAggregateOperand(), visiting);
    if (auto PN = dyn_cast<PHINode>(V)) {
      for (auto &op : PN->incoming_values())
        if (!isConstantOrigin(op, visiting))
          return false;
      return true;
    }
    if (auto SI = dyn_cast<SelectInst>(V))
      return isConstantOrigin(SI->getTrueValue(), visiting) &&
             isConstantOrigin(SI->getFalseValue(), visiting);
    return false;
  }

  // Whether the pointer LI loads from the stack slot AI of this function is of
  // constant origin, as when Julia keeps the fields of a constant argument in a
  // local tuple beside active values and reads one back. Every use of the slot,
  // through casts and address arithmetic of constant offset, must be one of
  // these, so that the slot's address goes nowhere else:
  // - a load: one that overlaps the bytes LI reads must read exactly them, as a
  //   pointer that activity analysis holds constant, so no differentiable
  //   pointer derives from the field;
  // - a store into the slot: one that overlaps those bytes must write exactly
  //   them, with null or a pointer of constant origin;
  // - a memset: one that overlaps them must write zeros, which read as null;
  // - a comparison or a lifetime marker;
  // - an argument of a call that does not return and that neither writes
  //   through nor captures it, such as Julia's throw of a bounds error with
  //   the indices kept in the slot.
  // Anything else fails: a memcpy or memmove, the slot's address stored or
  // merged with another, an access at an offset that is not constant, or a
  // call that may return, whose callee could read the field and hand back
  // what it reads as an active value.
  bool slotFieldHoldsConstantOrigin(AllocaInst *AI, LoadInst *LI,
                                    SmallPtrSetImpl<Value *> &visiting) {
    if (AI->getParent()->getParent() != oldFunc || !LI->isUnordered() ||
        !LI->getType()->isPointerTy())
      return false;
    const DataLayout &DL = oldFunc->getParent()->getDataLayout();
    APInt fieldOffset(DL.getIndexTypeSizeInBits(LI->getPointerOperandType()),
                      0);
    if (LI->getPointerOperand()->stripAndAccumulateConstantOffsets(
            DL, fieldOffset, /*AllowNonInbounds*/ true) != AI)
      return false;
    return slotFieldHoldsConstantOrigin(AI, fieldOffset.getSExtValue(),
                                        DL.getTypeStoreSize(LI->getType()),
                                        /*readingCall*/ nullptr, visiting);
  }

  // The same for the fieldSize bytes at offset field of AI, where readingCall,
  // if given, is also a use: a call that receives the slot as an operand it
  // neither writes through nor captures, so that the field holds what the
  // proof finds for the whole call.
  bool slotFieldHoldsConstantOrigin(AllocaInst *AI, const int64_t field,
                                    const int64_t fieldSize,
                                    const CallBase *readingCall,
                                    SmallPtrSetImpl<Value *> &visiting) {
    if (AI->getParent()->getParent() != oldFunc)
      return false;
    const DataLayout &DL = oldFunc->getParent()->getDataLayout();
    auto overlaps = [&](int64_t off, int64_t size) {
      return off < field + fieldSize && field < off + size;
    };
    SmallVector<std::pair<Value *, int64_t>, 8> todo = {{AI, 0}};
    SmallPtrSet<Value *, 16> addresses;
    SmallVector<StoreInst *, 2> stores;
    while (!todo.empty()) {
      auto [V, off] = todo.pop_back_val();
      if (!addresses.insert(V).second)
        continue;
      for (Use &U : V->uses()) {
        auto I = dyn_cast<Instruction>(U.getUser());
        if (!I)
          return false;
        if (isa<BitCastInst>(I) || isa<AddrSpaceCastInst>(I)) {
          todo.emplace_back(I, off);
          continue;
        }
        if (auto GEP = dyn_cast<GetElementPtrInst>(I)) {
          APInt gepOffset(DL.getIndexTypeSizeInBits(GEP->getType()), 0);
          if (GEP->getPointerOperand() != V ||
              !GEP->accumulateConstantOffset(DL, gepOffset))
            return false;
          todo.emplace_back(I, off + gepOffset.getSExtValue());
          continue;
        }
        if (auto L = dyn_cast<LoadInst>(I)) {
          const int64_t size = DL.getTypeStoreSize(L->getType());
          if (!overlaps(off, size))
            continue;
          if (off != field || size != fieldSize || !L->isUnordered() ||
              !L->getType()->isPointerTy() || !gutils->isConstantValue(L))
            return false;
          continue;
        }
        if (auto SI = dyn_cast<StoreInst>(I)) {
          if (U.getOperandNo() != SI->getPointerOperandIndex())
            return false;
          const int64_t size =
              DL.getTypeStoreSize(SI->getValueOperand()->getType());
          if (!overlaps(off, size))
            continue;
          if (off != field || size != fieldSize || !SI->isUnordered())
            return false;
          stores.push_back(SI);
          continue;
        }
        if (auto MS = dyn_cast<MemSetInst>(I)) {
          if (U.getOperandNo() != 0)
            return false;
          auto len = dyn_cast<ConstantInt>(MS->getLength());
          if (len && !overlaps(off, len->getSExtValue()))
            continue;
          auto byte = dyn_cast<ConstantInt>(MS->getValue());
          if (MS->isVolatile() || !byte || !byte->isZero())
            return false;
          continue;
        }
        if (auto CB = dyn_cast<CallBase>(I)) {
          if (CB->isLifetimeStartOrEnd() ||
              isDebugFunction(CB->getCalledFunction()))
            continue;
          if (CB == readingCall && CB->isArgOperand(&U) &&
              CB->doesNotCapture(CB->getArgOperandNo(&U)) &&
              CB->onlyReadsMemory(CB->getArgOperandNo(&U)))
            continue;
          if (!CB->doesNotReturn() || !CB->isArgOperand(&U))
            return false;
          unsigned i = CB->getArgOperandNo(&U);
          if (!CB->doesNotCapture(i) || !CB->onlyReadsMemory(i))
            return false;
          continue;
        }
        if (isa<ICmpInst>(I))
          continue;
        return false;
      }
    }
    for (auto SI : stores) {
      Value *val = SI->getValueOperand();
      if (!isa<ConstantPointerNull>(val) && !isConstantOrigin(val, visiting))
        return false;
    }
    return true;
  }

  // The pointer-sized fields, as bits from its start, of the stack slot of
  // this function that operand i of CB points to, that hold only null and
  // pointers of constant origin for the whole call
  // (CallOverwriteInfo::constantOriginFields): CB neither writes through nor
  // captures the operand, and every other use of the slot is one that
  // slotFieldHoldsConstantOrigin accepts. Julia 1.12 passes a tuple that holds
  // a constant struct beside an active array with the struct's references and
  // the array's together in one such slot of inline roots, so the slot is
  // active as a whole while the struct's fields are of constant origin.
  uint64_t slotFieldsOfConstantOrigin(CallBase *CB, unsigned i) {
    if (!staticActivity() || !CB->doesNotCapture(i) || !CB->onlyReadsMemory(i))
      return 0;
    const DataLayout &DL = oldFunc->getParent()->getDataLayout();
    Value *op = CB->getArgOperand(i);
    APInt offset(DL.getIndexTypeSizeInBits(op->getType()), 0);
    auto AI = dyn_cast<AllocaInst>(op->stripAndAccumulateConstantOffsets(
        DL, offset, /*AllowNonInbounds*/ true));
    if (!AI || AI->getParent()->getParent() != oldFunc || !offset.isZero())
      return 0;
    auto bits = AI->getAllocationSizeInBits(DL);
    if (!bits || bits->isScalable())
      return 0;
    const int64_t ptrSize = DL.getPointerSize();
    uint64_t fields = 0;
    for (int64_t k = 0;
         k < 64 && (k + 1) * ptrSize * 8 <= (int64_t)bits->getFixedValue();
         ++k) {
      SmallPtrSet<Value *, 4> visiting;
      if (slotFieldHoldsConstantOrigin(AI, k * ptrSize, ptrSize, CB, visiting))
        fields |= uint64_t(1) << k;
    }
    return fields;
  }

  // Whether LI reads, as a pointer that activity analysis holds constant, one
  // of the fields that the caller found to hold only null and pointers of
  // constant origin in the slot it passes as an argument of this function
  // (constantOriginFields). The caller's call neither writes through nor
  // captures that slot, so nothing writes the field before LI reads it.
  bool readsArgFieldOfConstantOrigin(LoadInst *LI) {
    if (constantOriginFields.empty() || !gutils || !LI->isUnordered() ||
        !LI->getType()->isPointerTy() || !gutils->isConstantValue(LI))
      return false;
    const DataLayout &DL = oldFunc->getParent()->getDataLayout();
    APInt offset(DL.getIndexTypeSizeInBits(LI->getPointerOperandType()), 0);
    auto arg = dyn_cast<Argument>(
        LI->getPointerOperand()->stripAndAccumulateConstantOffsets(
            DL, offset, /*AllowNonInbounds*/ true));
    if (!arg || arg->getParent() != oldFunc ||
        arg->getArgNo() >= constantOriginFields.size())
      return false;
    const int64_t ptrSize = DL.getPointerSize();
    const int64_t off = offset.getSExtValue();
    if ((int64_t)DL.getTypeStoreSize(LI->getType()) != ptrSize || off < 0 ||
        off % ptrSize != 0 || off / ptrSize >= 64)
      return false;
    return (constantOriginFields[arg->getArgNo()] >> (off / ptrSize)) & 1;
  }

  // Whether obj, a stack slot of this function or one Enzyme.jl moved to the
  // heap (enzyme_fromstack), holds only zeros and values of constant origin
  // (isConstantOrigin), with its address going nowhere a write or another
  // pointer could come from. Julia 1.12 passes an immutable argument this way:
  // its inline roots as an array of the pointers it holds, filled from the
  // roots of a constant argument before the call, and its bytes as a pointer
  // into a local copy, as of a tuple of constant fields passed by value. What
  // a callee reaches through such a slot's pointers is then memory of constant
  // origin; the slot's own bytes are not, and a write into them after a call
  // is the call's overwritten flag for that argument. A stored value of any
  // type counts, an integer field beside the pointers too: one taken from a
  // constant argument holds what that argument held, and if it were a pointer
  // passed as an integer, it would point where the argument's pointers do.
  // Every use of the slot, through casts and address arithmetic, must be one
  // of these:
  // - a load;
  // - a store into the slot of a zero or a value of constant origin;
  // - a memset, or a call that zeroes the slot (enzyme_zerostack), writing
  //   zeros, which read as null;
  // - julia.write_barrier, with the slot as the object stored into;
  // - a comparison or a lifetime marker;
  // - an argument of a call that neither writes through nor captures it, such
  //   as the call that reads the slot.
  // Anything else fails: a store of a value computed in this function (a
  // nonzero constant included), a memcpy or memmove into the slot, the slot's
  // address stored or merged with another.
  bool slotHoldsOnlyConstantOrigin(Value *obj) {
    if (!staticActivity())
      return false;
    auto slot = dyn_cast<Instruction>(obj);
    if (!slot || slot->getParent()->getParent() != oldFunc)
      return false;
    if (!isa<AllocaInst>(slot) && !(isa<CallBase>(slot) &&
                                    hasMetadata(slot, "enzyme_fromstack")))
      return false;
    SmallVector<Value *, 8> todo = {slot};
    SmallPtrSet<Value *, 16> addresses;
    SmallVector<Value *, 4> stored;
    while (!todo.empty()) {
      Value *V = todo.pop_back_val();
      if (!addresses.insert(V).second)
        continue;
      for (Use &U : V->uses()) {
        auto I = dyn_cast<Instruction>(U.getUser());
        if (!I)
          return false;
        if (isa<BitCastInst>(I) || isa<AddrSpaceCastInst>(I)) {
          todo.push_back(I);
          continue;
        }
        if (auto GEP = dyn_cast<GetElementPtrInst>(I)) {
          if (GEP->getPointerOperand() != V)
            return false;
          todo.push_back(I);
          continue;
        }
        if (isa<LoadInst>(I) || isa<ICmpInst>(I))
          continue;
        if (auto SI = dyn_cast<StoreInst>(I)) {
          if (U.getOperandNo() != SI->getPointerOperandIndex())
            return false;
          stored.push_back(SI->getValueOperand());
          continue;
        }
        if (auto MS = dyn_cast<MemSetInst>(I)) {
          auto byte = dyn_cast<ConstantInt>(MS->getValue());
          if (U.getOperandNo() != 0 || MS->isVolatile() || !byte ||
              !byte->isZero())
            return false;
          continue;
        }
        auto CB = dyn_cast<CallBase>(I);
        if (!CB)
          return false;
        if (CB->isLifetimeStartOrEnd() ||
            isDebugFunction(CB->getCalledFunction()))
          continue;
        if (!CB->isArgOperand(&U))
          return false;
        const unsigned i = CB->getArgOperandNo(&U);
        const StringRef name = getFuncNameFromCall(CB);
        if (name == "llvm.enzyme.lifetime_start" ||
            name == "llvm.enzyme.lifetime_end")
          continue;
        if (name == "julia.write_barrier") {
          if (i != 0)
            return false;
          continue;
        }
        if (hasMetadata(CB, "enzyme_zerostack")) {
          auto byte = CB->arg_size() > 1
                          ? dyn_cast<ConstantInt>(CB->getArgOperand(1))
                          : nullptr;
          if (i != 0 || !byte || !byte->isZero())
            return false;
          continue;
        }
        if (!CB->doesNotCapture(i) || !CB->onlyReadsMemory(i))
          return false;
      }
    }
    for (auto val : stored) {
      if (auto C = dyn_cast<Constant>(val))
        if (C->isNullValue())
          continue;
      if (!isConstantOrigin(val))
        return false;
    }
    return true;
  }

  // Whether I, a write that follows a load or a call in this function, writes
  // only through differentiable pointers (SubsequentWriteDifferentiable): a
  // store, memset, memcpy or memmove whose destination activity analysis
  // holds active, whatever it writes, or a call that writes that way alone
  // (calleeStoresOnlyDifferentiableData). A differentiable pointer cannot
  // reach memory of constant origin, so what the write stores does not
  // matter: a fill with zeros after a product cannot overwrite the matrix the
  // product read from a constant argument any more than a store of the
  // product can.
  std::map<Instruction *, bool> differentiableWrites;
  bool writesOnlyDifferentiableData(Instruction *I) {
    if (!staticActivity())
      return false;
    auto found = differentiableWrites.find(I);
    if (found != differentiableWrites.end())
      return found->second;
    bool result = false;
    // An atomic load stronger than unordered counts as a write for LLVM
    // (Instruction::mayWriteToMemory), as Julia's safepoint poll does, but it
    // writes nothing.
    if (isa<LoadInst>(I)) {
      result = true;
    } else if (auto SI = dyn_cast<StoreInst>(I)) {
      result = !SI->isVolatile() &&
               !gutils->isConstantValue(SI->getPointerOperand());
    } else if (auto MS = dyn_cast<MemSetInst>(I)) {
      result = !MS->isVolatile() && !gutils->isConstantValue(MS->getDest());
    } else if (auto MT = dyn_cast<MemTransferInst>(I)) {
      result = !MT->isVolatile() && !gutils->isConstantValue(MT->getDest());
    } else if (auto CB = dyn_cast<CallBase>(I)) {
      SmallVector<unsigned, 2> declared;
      if (isa<IntrinsicInst>(CB)) {
      } else if (declaredWrites(CB, declared)) {
        // The callee declares the arguments it writes through
        // (enzymejl_rule_writes): it writes only differentiable data when
        // activity analysis holds each of them active.
        result = true;
        for (auto i : declared)
          if (gutils->isConstantValue(CB->getArgOperand(i))) {
            result = false;
            break;
          }
      } else
        result = calleeStoresOnlyDifferentiableData(CB);
    }
    return differentiableWrites[I] = result;
  }

  // Whether the callee of call declares the arguments it writes through, with
  // the function attribute enzymejl_rule_writes: their indices, in decimal and
  // separated by commas (empty when it writes nothing outside memory it
  // creates). A front end sets it for a function whose derivative a custom
  // rule replaces, so that this analysis does not need the function's code:
  // Enzyme.jl does so for Enzyme's sparse mul!(C, A, B, alpha, beta), which
  // writes only the elements of C. A call writes, outside memory it creates,
  // only through those arguments, pointers derived from them and pointers
  // loaded from memory they lead to. Each such argument must be an array of
  // plain numbers or a view of one, whose element storage activity analysis
  // holds active exactly when it holds the argument active. A call with an
  // sret-like argument, or whose attribute does not parse, declares nothing.
  static bool declaredWrites(CallBase *call, SmallVectorImpl<unsigned> &args) {
    Attribute attr = call->getFnAttr("enzymejl_rule_writes");
    if (!attr.isValid())
      if (auto F = call->getCalledFunction())
        attr = F->getFnAttribute("enzymejl_rule_writes");
    if (!attr.isValid() || !attr.isStringAttribute() ||
        hasSretLikeArgument(call))
      return false;
    StringRef list = attr.getValueAsString();
    SmallVector<StringRef, 4> parts;
    if (!list.empty())
      list.split(parts, ',');
    for (auto part : parts) {
      unsigned i;
      if (part.getAsInteger(10, i) || i >= call->arg_size() ||
          !call->getArgOperand(i)->getType()->isPointerTy())
        return false;
      args.push_back(i);
    }
    return true;
  }

  // Whether every store, memset, memcpy or memmove the callee of call makes
  // outside memory it creates writes through a pointer that the callee's own
  // activity analysis holds active for the activity of the call's operands,
  // as does every argument a call in it that declares what it writes
  // (declaredWrites) writes through, and the callee calls nothing else that
  // writes memory. Such a call writes
  // only through differentiable pointers, like finish!(z, y) storing exp.(y)
  // into z or fill!(z, 0): a pointer the callee's activity analysis holds
  // active derives from an operand this function's activity analysis holds
  // active.
  //
  // The callee's type and activity analyses run only for the stores left
  // after its code has been checked for every other way to fail, and only
  // for a callee whose derivative is made from its code. Nothing else
  // analyzes the code of another callee, and its type analysis can fail:
  // Julia 1.10's x^y, which has a custom derivative, reinterprets its
  // operands, an illegal type analysis.
  bool calleeStoresOnlyDifferentiableData(CallBase *call) {
    auto F = call->getCalledFunction();
    if (!F || F->empty() || F->isVarArg() ||
        F->getCallingConv() != call->getCallingConv() ||
        F->arg_size() != call->arg_size() || hasSretLikeArgument(call))
      return false;
    // An allocation or a free, the program's own allocator and deallocator
    // registered with __enzyme_allocation_like or as "free" included, writes
    // the allocator's state, which may be the very enzyme_const memory read
    // before it (the caller's workspace). Enzyme does not differentiate its
    // body, and type analysis of that body may fail: a free list keeps the
    // size class and the list link of a block in one word.
    if (isAllocationCall(call, TLI) || isDeallocationCall(call, TLI))
      return false;
    for (auto &arg : F->args())
      if (arg.hasByValAttr())
        return false;

    const auto unreachable = getGuaranteedUnreachable(F);
    // The pointers the callee writes through into memory it did not create,
    // whose activity is checked below.
    SmallVector<Value *, 4> written;
    // A write into memory the callee creates cannot overwrite memory that
    // existed when it was called.
    auto writesExistingMemory = [](Value *ptr) {
      Value *obj = getBaseObject(ptr);
      if (isa<AllocaInst>(obj))
        return false;
      if (auto CB = dyn_cast<CallBase>(obj))
        if (isNoAlias(CB))
          return false;
      return true;
    };
    for (auto &BB : *F) {
      if (unreachable.count(&BB))
        continue;
      for (auto &I : BB) {
        // An atomic load writes nothing (writesOnlyDifferentiableData).
        if (!I.mayWriteToMemory() || isa<FenceInst>(&I) || isa<LoadInst>(&I))
          continue;
        if (auto SI = dyn_cast<StoreInst>(&I)) {
          if (!writesExistingMemory(SI->getPointerOperand()))
            continue;
          if (SI->isVolatile())
            return false;
          written.push_back(SI->getPointerOperand());
          continue;
        }
        if (isa<MemSetInst>(&I) || isa<MemTransferInst>(&I)) {
          auto MI = cast<MemIntrinsic>(&I);
          if (!writesExistingMemory(MI->getDest()))
            continue;
          if (MI->isVolatile())
            return false;
          written.push_back(MI->getDest());
          continue;
        }
        if (auto CB = dyn_cast<CallBase>(&I)) {
          if (CB->onlyAccessesInaccessibleMemory() || isReadOnlyOrThrow(CB))
            continue;
          if (auto II = dyn_cast<IntrinsicInst>(CB)) {
            switch (II->getIntrinsicID()) {
            case Intrinsic::lifetime_start:
            case Intrinsic::lifetime_end:
            case Intrinsic::assume:
#if LLVM_VERSION_MAJOR >= 13
            case Intrinsic::experimental_noalias_scope_decl:
#endif
              continue;
            default:
              return false;
            }
          }
          StringRef name = getFuncNameFromCall(CB);
          if (isAllocationFunction(name, TLI) ||
              isDeallocationFunction(name, TLI) || isJuliaWriteBarrier(name) ||
              name == "julia.safepoint" ||
              isDebugFunction(CB->getCalledFunction()))
            continue;
          // A call that declares the arguments it writes through
          // (declaredWrites), such as a custom rule's mul! in a step the
          // caller does not inline, writes through them alone.
          SmallVector<unsigned, 2> declared;
          if (declaredWrites(CB, declared)) {
            for (auto i : declared)
              written.push_back(CB->getArgOperand(i));
            continue;
          }
          return false;
        }
        return false;
      }
    }
    if (written.empty())
      return true;
    // A callee whose derivative is not made from its code (an inactive call
    // or function, a custom derivative or math handler, or custom types) is
    // not analyzed here either: its writes may overwrite memory of constant
    // origin, as they may without enzyme_const_args_disjoint.
    if (call->hasFnAttr("enzyme_inactive") ||
        F->hasFnAttribute("enzyme_inactive") ||
        call->hasFnAttr("enzyme_math") || F->hasFnAttribute("enzyme_math") ||
        gutils->TA.CustomRules.count(getFuncNameFromCall(call)))
      return false;

    SmallPtrSet<Value *, 4> constants;
    SmallPtrSet<Value *, 4> actives;
    for (auto &arg : F->args()) {
      if (gutils->isConstantValue(call->getArgOperand(arg.getArgNo())))
        constants.insert(&arg);
      else
        actives.insert(&arg);
    }
    DIFFE_TYPE returnActivity = DIFFE_TYPE::CONSTANT;
    if (!F->getReturnType()->isVoidTy() && !gutils->isConstantValue(call))
      returnActivity = gutils->TR.anyPointer(call) ? DIFFE_TYPE::DUP_ARG
                                                   : DIFFE_TYPE::OUT_DIFF;
    TypeResults calleeTR =
        gutils->TA.analyzeFunction(gutils->TR.getCallInfo(*call, *F));
    ActivityAnalyzer calleeActivity(
        gutils->Logic.PPC, gutils->Logic.PPC.getAAResultsFromFunction(F),
        unreachable, TLI, constants, actives, returnActivity);
    for (auto ptr : written)
      if (calleeActivity.isConstantValue(calleeTR, ptr))
        return false;
    return true;
  }

  // Whether call may write through an sret-like pointer argument: the only
  // existing memory a local read-only-or-throw function may write
  // (DetectReadonlyOrThrowFn). Without a known callee, assume it may.
  static bool hasSretLikeArgument(CallBase *call) {
    auto Callee = call->getCalledFunction();
    for (size_t i = 0; i < call->arg_size(); i++) {
      if (!call->getArgOperand(i)->getType()->isPointerTy())
        continue;
      if (!Callee || call->paramHasAttr(i, Attribute::StructRet) ||
          i >= Callee->arg_size() ||
          Callee->getAttribute(i + AttributeList::FirstArgIndex,
                               "enzymejl_returnRoots")
              .isValid() ||
          Callee->getAttribute(i + AttributeList::FirstArgIndex,
                               "enzymejl_sret_union_bytes")
              .isValid())
        return true;
    }
    return false;
  }

  // For a block, the blocks a path of one or more edges leads from to it.
  std::map<BasicBlock *, SmallPtrSet<BasicBlock *, 32>> blocksReaching;

  // Whether I can run before J in one call of the function: I comes before
  // J in their block, I is J, or a path of one or more edges leads from I's
  // block to J's (around a loop, too). This is what
  // llvm::isPotentiallyReachable answers, except that it answers true
  // whenever it has explored 32 blocks without an answer: in a large
  // function, a use far after a call would count as one that can run
  // before it. The proofs below would then fail for every write in such a
  // function. The blocks that reach J's block are found once per block.
  bool mayRunBefore(Instruction *I, Instruction *J) {
    auto IB = I->getParent(), JB = J->getParent();
    if (IB == JB && (I == J || I->comesBefore(J)))
      return true;
    auto found = blocksReaching.find(JB);
    if (found == blocksReaching.end()) {
      auto &reaching = blocksReaching[JB];
      SmallVector<BasicBlock *, 16> todo(pred_begin(JB), pred_end(JB));
      while (!todo.empty()) {
        auto B = todo.pop_back_val();
        if (reaching.insert(B).second)
          todo.append(pred_begin(B), pred_end(B));
      }
      return reaching.count(IB);
    }
    return found->second.count(IB);
  }

  std::map<std::pair<Instruction *, CallInst *>, bool> unexposedAllocations;

  // Whether V is an object this function creates: a stack slot, or the
  // result of a noalias call such as an allocation.
  static bool isNewObject(Value *V) {
    if (isa<AllocaInst>(V))
      return true;
    auto CB = dyn_cast<CallBase>(V);
    return CB && isNoAlias(CB);
  }

  // Whether no use of alloc, an object this function creates (isNewObject),
  // including pointers loaded transitively from it, can expose its storage to
  // callsite. Reject passing even a nocapture argument: the call could read
  // through it or return one of its fields. Uses that cannot reach callsite
  // are irrelevant, but a use after the call in a loop can reach the next
  // iteration and must count. Following loads also catches publication of
  // the owned buffer without its header. A loaded value that type analysis
  // knows holds no pointer, such as an element of a Float64 array read back,
  // cannot name the storage, so its uses need not be followed. A Julia write
  // barrier, which follows every store of an object reference into the
  // storage, only tells the garbage collector that its first operand may now
  // hold the others. It accesses no memory the program can read, so it
  // exposes nothing; a store that puts the storage itself somewhere is
  // checked on its own. Such a store into alloc itself (a Julia Memory stores
  // the address of its inline data into its data field), or into another
  // object this function creates that is itself unexposed (a Julia 1.11+
  // array header holds its Memory and that Memory's data), leaves the storage
  // reachable only through that object, whose own walk follows loads of the
  // pointer back out of it. A query that reaches an object it is still
  // answering for answers conservatively.
  bool allocationUnexposedToCall(Instruction *alloc, CallInst *callsite) {
    auto key = std::make_pair(alloc, callsite);
    auto found = unexposedAllocations.find(key);
    if (found != unexposedAllocations.end())
      return found->second;
    unexposedAllocations[key] = false;
    SmallVector<Value *, 16> todo{alloc};
    SmallPtrSet<Value *, 32> seen;
    while (!todo.empty()) {
      auto V = todo.pop_back_val();
      if (!seen.insert(V).second)
        continue;
      for (auto U : V->users()) {
        auto I = dyn_cast<Instruction>(U);
        if (!I)
          return unexposedAllocations[key] = false;
        if (!mayRunBefore(I, callsite))
          continue;
        if (isa<CmpInst>(I) || isAnyBranch(I) || isa<SwitchInst>(I))
          continue;
        if (auto CI = dyn_cast<CallInst>(I))
          if (isJuliaWriteBarrier(getFuncNameFromCall(CI)) ||
              CI->isLifetimeStartOrEnd())
            continue;
        if (auto SI = dyn_cast<StoreInst>(I)) {
          if (SI->getValueOperand() != V)
            continue;
          Value *holder = getBaseObject(SI->getPointerOperand());
          if (holder == alloc ||
              (isNewObject(holder) &&
               allocationUnexposedToCall(cast<Instruction>(holder), callsite)))
            continue;
          return unexposedAllocations[key] = false;
        } else if (auto MI = dyn_cast<MemIntrinsic>(I)) {
          if (auto MT = dyn_cast<MemTransferInst>(MI)) {
            if (MT->getRawSource() == V)
              return unexposedAllocations[key] = false;
          }
          if (MI->getRawDest() == V)
            continue;
        } else if (isa<LoadInst>(I) && holdsNoPointers(TR.query(I)[{-1}])) {
          continue;
        } else if (isPointerArithmeticInst(I) || isa<LoadInst>(I) ||
                   isa<SelectInst>(I) || isa<ExtractValueInst>(I) ||
                   isa<InsertValueInst>(I)) {
          todo.push_back(I);
          continue;
        }
        return unexposedAllocations[key] = false;
      }
    }
    return unexposedAllocations[key] = true;
  }

  // Whether the storage a fresh field of alloc points to (an allocation
  // getFreshPointerAllocations or getFreshPointerHeaderAllocations accepts)
  // did not exist at callsite or was not exposed to it:
  //  * callsite, outside loops, dominates alloc, so the storage did not exist
  //    when the callsite ran;
  //  * or alloc calls an allocator without a body, and no use of alloc can
  //    run before callsite (allocationUnexposedToCall), such as an array
  //    allocated where two branches that each hold a callsite join.
  // A function with a body that returns a fresh allocation
  // (returnsFreshPointerAllocation) promises that the field still holds the
  // allocator's pointer, not that nothing else took that pointer before it
  // returned: it may have made the storage reachable from memory callsite
  // reads. Only the first applies to it.
  bool ownedStorageNewToCall(CallInst *alloc, CallInst *callsite) {
    if (!OrigLI.getLoopFor(callsite->getParent()) &&
        OrigDT.dominates(callsite, alloc))
      return true;
    auto allocator = alloc->getCalledFunction();
    return allocator && allocator->empty() &&
           allocationUnexposedToCall(alloc, callsite);
  }

  std::map<std::pair<StoreInst *, CallInst *>, bool> unchangedSlotStores;

  // Whether I, a write that follows callsite, is a store of the value the
  // stack slot it writes already holds whenever it runs after callsite, so
  // that it cannot change what callsite read. Julia passes an immutable
  // struct that holds references to a call by reference, through a stack
  // slot it stores the struct into right before the call; in a loop that
  // store runs again before each call, with the same value into the same
  // slot. Julia 1.12 passes the inline roots of such a struct the same way,
  // through a slot of pointers that Enzyme.jl moves to the heap
  // (enzyme_fromstack); once LLVM unrolls the loop, the store before the
  // first call and the one before the next are different stores of the same
  // value. A store S qualifies when
  //  * S stores at a constant offset into the slot, the field, and every
  //    write into the slot that may write the field's bytes is a store of
  //    S's value into exactly that field (S among them), apart from writes
  //    that cannot run after the one below (an initialization before it);
  //  * one of those stores dominates callsite, so callsite reads the field
  //    only after it;
  //  * the stored value is not computed by an instruction that can run again
  //    after any of them, so each stores the same value;
  //  * the slot's address never escapes: pointers derived from it are only
  //    loaded from, compared, stored into, passed to lifetime markers, to
  //    julia.write_barrier as the object stored into, to a call that zeroes
  //    the slot (enzyme_zerostack), or to calls that neither capture nor
  //    write through them.
  // From the first execution of the dominating store on, S then leaves the
  // field unchanged.
  bool rewritesUnchangedSlotValue(Instruction *I, CallInst *callsite) {
    auto S = dyn_cast<StoreInst>(I);
    if (!S || !S->isSimple())
      return false;
    auto key = std::make_pair(S, callsite);
    auto found = unchangedSlotStores.find(key);
    if (found != unchangedSlotStores.end())
      return found->second;
    auto &result = unchangedSlotStores[key];
    result = false;
    const auto &DL = oldFunc->getParent()->getDataLayout();
    int64_t offset = 0;
    auto slot = dyn_cast<Instruction>(
        getPointerFieldOwner(S->getPointerOperand(), offset, DL));
    if (!slot || slot->getParent()->getParent() != oldFunc)
      return false;
    if (!isa<AllocaInst>(slot) &&
        !(isa<CallBase>(slot) && hasMetadata(slot, "enzyme_fromstack")))
      return false;
    Value *val = S->getValueOperand();
    const int64_t size = DL.getTypeStoreSize(val->getType());
    // The stores of val into the field, and the other writes into the slot
    // that may write the field's bytes.
    SmallVector<StoreInst *, 4> same;
    SmallVector<Instruction *, 4> others;
    SmallVector<Value *, 8> todo{slot};
    SmallPtrSet<Value *, 16> seen;
    while (!todo.empty()) {
      auto V = todo.pop_back_val();
      if (!seen.insert(V).second)
        continue;
      for (auto U : V->users()) {
        auto J = dyn_cast<Instruction>(U);
        if (!J)
          return false;
        if (isa<LoadInst>(J) || isa<CmpInst>(J))
          continue;
        if (isa<CastInst>(J) || isa<GetElementPtrInst>(J)) {
          todo.push_back(J);
          continue;
        }
        if (isa<StoreInst>(J) || isa<MemIntrinsic>(J)) {
          auto SI = dyn_cast<StoreInst>(J);
          if (SI && SI->getValueOperand() == V)
            return false;
          auto MI = dyn_cast<MemIntrinsic>(J);
          if (MI && MI->getRawDest() != V)
            continue;
          int64_t off = 0, sz = 0;
          const bool known = writesOwnerBytes(J, slot, off, sz);
          if (known && sz >= 0 && (off + sz <= offset || off >= offset + size))
            continue;
          if (SI && known && off == offset && sz == size && SI->isSimple() &&
              SI->getValueOperand() == val) {
            same.push_back(SI);
            continue;
          }
          others.push_back(J);
          continue;
        }
        if (auto CB = dyn_cast<CallBase>(J)) {
          if (CB->isLifetimeStartOrEnd() ||
              isDebugFunction(CB->getCalledFunction()))
            continue;
          if (CB->getCalledOperand() == V)
            return false;
          const StringRef name = getFuncNameFromCall(CB);
          const bool barrier = name == "julia.write_barrier";
          const bool zeroes = hasMetadata(CB, "enzyme_zerostack");
          for (unsigned i = 0; i < CB->arg_size(); ++i) {
            if (CB->getArgOperand(i) != V)
              continue;
            if ((barrier || zeroes) && i == 0)
              continue;
            if (!(CB->doesNotCapture(i) && CB->onlyReadsMemory(i)))
              return false;
          }
          if (zeroes)
            others.push_back(CB);
          continue;
        }
        return false;
      }
    }
    StoreInst *first = nullptr;
    for (auto SI : same)
      if (OrigDT.dominates(SI, callsite))
        first = SI;
    if (!first)
      return false;
    if (auto VI = dyn_cast<Instruction>(val))
      for (auto SI : same)
        if (mayRunBefore(SI, VI))
          return false;
    for (auto J : others)
      if (mayRunBefore(first, J))
        return false;
    return result = true;
  }

  // Whether V is the data pointer of the Julia empty Memory singleton (a
  // global Enzyme.jl marks enzymejl_empty_memory), loaded from the field that
  // follows its length. That Memory has length zero, so no in-bounds access
  // writes the storage its data pointer names.
  static bool isEmptyMemoryData(Value *V) {
    auto LI = dyn_cast<LoadInst>(V);
    if (!LI || !LI->isSimple() || !LI->getType()->isPointerTy())
      return false;
    const auto &DL = LI->getModule()->getDataLayout();
    Value *ptr = LI->getPointerOperand();
    APInt offset(DL.getIndexTypeSizeInBits(ptr->getType()), 0);
    ptr = ptr->stripAndAccumulateConstantOffsets(DL, offset,
                                                 /*AllowNonInbounds*/ true);
    auto GV = dyn_cast<GlobalVariable>(getBaseObject(ptr, false));
    return GV && GV->getMetadata("enzymejl_empty_memory") &&
           offset == DL.getPointerSize();
  }

  // The byte offset from owner and the size of what J, a store or a memory
  // intrinsic of constant length, writes, when its destination is a constant
  // offset from owner (through julia.pointer_from_objref too).
  static bool writesOwnerBytes(Instruction *J, Value *owner, int64_t &off,
                               int64_t &size) {
    const auto &DL = J->getModule()->getDataLayout();
    Value *dst = nullptr;
    if (auto SI = dyn_cast<StoreInst>(J)) {
      dst = SI->getPointerOperand();
      size = DL.getTypeStoreSize(SI->getValueOperand()->getType());
    } else if (auto MI = dyn_cast<MemIntrinsic>(J)) {
      auto len = dyn_cast<ConstantInt>(MI->getLength());
      if (!len)
        return false;
      dst = MI->getRawDest();
      size = len->getSExtValue();
    } else {
      return false;
    }
    off = 0;
    return getPointerFieldOwner(dst, off, DL) == owner;
  }

  // Whether J writes only bytes of owner outside the field of fieldSize bytes
  // at offset, such as an object's length beside its data field. Alias
  // analysis cannot always tell such a write from one into the field when
  // the field is read through pointer_from_objref or through a merge of
  // owner with other objects.
  static bool writesOtherOwnerBytes(Instruction *J, Value *owner,
                                    int64_t offset, int64_t fieldSize) {
    int64_t off, size;
    return writesOwnerBytes(J, owner, off, size) && size >= 0 &&
           (off + size <= offset || off >= offset + fieldSize);
  }

  // A block outside all cycles executes at most once. LoopInfo alone would
  // miss irreducible cycles. Compute this set once, on the first cross-block
  // field query. The entry block is always in the set.
  SmallPtrSet<BasicBlock *, 32> acyclicBlocks;
  bool isAcyclic(BasicBlock *BB) {
    if (acyclicBlocks.empty())
      for (auto I = scc_begin(oldFunc); !I.isAtEnd(); ++I)
        if (!I.hasCycle())
          acyclicBlocks.insert(I->front());
    return acyclicBlocks.count(BB);
  }

  // Match allInstructionsBetween, including writes after ld on a cycle
  // back to it. If the owner dominates ld and cannot execute again, every
  // reachable predecessor up to the owner's block must be reached from it,
  // and none beyond it can be. No forward search or earlier blocks needed.
  void forFieldInstructions(Instruction *owner, LoadInst *ld,
                            function_ref<bool(Instruction *)> visit) {
    BasicBlock *start = owner->getParent();
    BasicBlock *end = ld->getParent();
    if (start == end || !OrigDT.isReachableFromEntry(end) ||
        !OrigDT.dominates(owner, ld) || !isAcyclic(start))
      return allInstructionsBetween(OrigLI, owner, ld, visit);

    for (auto I = owner->getNextNode(); I; I = I->getNextNode())
      if (visit(I))
        return;
    allPredecessorsOf(ld, visit, [&](BasicBlock *BB) {
      return BB == start || !OrigDT.isReachableFromEntry(BB);
    });
  }

  // The object whose own storage the pointer ld loads names, when ld reads a
  // field of an object this function creates (isNewObject) that holds the
  // address of storage inside that object. Julia 1.11+ allocates a Memory of
  // a short constant length inline, as an object or, once its allocation is
  // moved to the stack, as a stack slot, and stores the address of its inline
  // data into its data field. Such a store must dominate ld, and every
  // instruction between the object's creation and ld that may write what ld
  // reads must be such a store, so ld reads one of them. A write at a
  // constant offset from the object to bytes outside the field, such as the
  // length or the inline data, does not count (writesOtherOwnerBytes): Julia
  // writes the inline data through pointer_from_objref.
  Instruction *selfPointerFieldOwner(LoadInst *ld) {
    if (!ld->isSimple() || !ld->getType()->isPointerTy())
      return nullptr;
    const auto &DL = oldFunc->getParent()->getDataLayout();
    int64_t offset = 0;
    Value *owner = getPointerFieldOwner(ld->getPointerOperand(), offset, DL);
    if (!isNewObject(owner))
      return nullptr;
    const int64_t fieldSize = DL.getTypeStoreSize(ld->getType());
    auto isSelfPointerStore = [&](Instruction *J) -> bool {
      auto SI = dyn_cast<StoreInst>(J);
      int64_t off, size;
      return SI && SI->isSimple() && writesOwnerBytes(J, owner, off, size) &&
             off == offset && size == fieldSize &&
             getBaseObject(SI->getValueOperand()) == owner;
    };
    bool stored = false, other = false;
    forFieldInstructions(
        cast<Instruction>(owner), ld, [&](Instruction *J) -> bool {
          if (!J->mayWriteToMemory())
            return /*earlyBreak*/ false;
          if (writesOtherOwnerBytes(J, owner, offset, fieldSize))
            return /*earlyBreak*/ false;
          if (!writesToMemoryReadBy(nullptr, AA, TLI, /*maybeReader*/ ld,
                                    /*maybeWriter*/ J))
            return /*earlyBreak*/ false;
          if (isSelfPointerStore(J)) {
            stored |= OrigDT.dominates(J, ld);
            return /*earlyBreak*/ false;
          }
          other = true;
          return /*earlyBreak*/ true;
        });
    return stored && !other ? cast<Instruction>(owner) : nullptr;
  }

  // Whether a use of obj, an object this function creates (isNewObject), that
  // can run before J may let a pointer obj did not derive reach its address:
  // a store of the address, a pointer-to-integer cast, a return, or passing
  // it to a call other than as a nocapture argument, to a write barrier or a
  // lifetime marker, or in a jl_roots bundle (which only keeps it alive).
  // Uses that cannot reach J, such as the argument of a call that throws a
  // bounds error, do not count.
  bool capturedBefore(Instruction *obj, Instruction *J) {
    SmallVector<Value *, 8> todo{obj};
    SmallPtrSet<Value *, 16> seen;
    while (!todo.empty()) {
      auto V = todo.pop_back_val();
      if (!seen.insert(V).second)
        continue;
      for (auto &U : V->uses()) {
        auto I = dyn_cast<Instruction>(U.getUser());
        if (!I)
          return true;
        if (!mayRunBefore(I, J))
          continue;
        if (isa<LoadInst>(I) || isa<CmpInst>(I) || isa<MemIntrinsic>(I))
          continue;
        if (auto SI = dyn_cast<StoreInst>(I)) {
          if (SI->getValueOperand() == V)
            return true;
          continue;
        }
        if (isa<PtrToIntInst>(I))
          return true;
        if (isPointerArithmeticInst(I, /*includephi*/ true,
                                    /*includebin*/ false) ||
            isa<SelectInst>(I)) {
          todo.push_back(I);
          continue;
        }
        if (auto CB = dyn_cast<CallBase>(I)) {
          if (isJuliaWriteBarrier(getFuncNameFromCall(CB)) ||
              CB->isLifetimeStartOrEnd())
            continue;
          if (CB->isArgOperand(&U)) {
            if (isNoCapture(CB, CB->getArgOperandNo(&U)))
              continue;
          } else if (CB->isBundleOperand(&U)) {
            if (CB->getOperandBundleForOperand(U.getOperandNo()).getTagName() ==
                "jl_roots")
              continue;
          }
        }
        return true;
      }
    }
    return false;
  }

  // Whether J, which accesses memory through the pointers ptrs, cannot write
  // obj, a stack slot or a Julia object this function creates: the pointers
  // derive from other objects only, and nothing that runs before J lets
  // those reach obj's address (capturedBefore). Such an object holds no
  // pointer to itself when it is created, unlike an allocation whose
  // allocator fills a field with the address of its inline storage, so a
  // pointer loaded from memory, or one a callee finds, can name it only after
  // a store of its address.
  bool accessesOnlyOtherObjects(ArrayRef<Value *> ptrs, Instruction *obj,
                                Instruction *J) {
    if (!isa<AllocaInst>(obj) &&
        !(isa<CallInst>(obj) &&
          getFuncNameFromCall(cast<CallInst>(obj)) == "julia.gc_alloc_obj"))
      return false;
    for (auto ptr : ptrs)
      for (auto base : getBaseObjects(ptr))
        if (base == obj)
          return false;
    return !capturedBefore(obj, J);
  }

  // Whether J, a store or memory intrinsic writing through ptr or a call,
  // cannot write obj (accessesOnlyOtherObjects): for a call, through none of
  // its pointer operands.
  bool writesOnlyOtherObjects(Instruction *J, Value *ptr, Instruction *obj) {
    SmallVector<Value *, 4> ptrs;
    if (ptr)
      ptrs.push_back(ptr);
    else if (auto CB = dyn_cast<CallBase>(J)) {
      for (auto &op : CB->data_ops())
        if (op->getType()->isPointerTy())
          ptrs.push_back(op);
      for (unsigned i = 0; i < CB->getNumOperandBundles(); i++)
        for (auto &op : CB->getOperandBundleAt(i).Inputs)
          if (op->getType()->isPointerTy())
            ptrs.push_back(op);
    } else
      return false;
    return accessesOnlyOtherObjects(ptrs, obj, J);
  }

  // The value ld reads when ld reads a pointer field of an object this
  // function creates (isNewObject) that a single store fills with a value
  // that cannot name the object: Julia 1.13 stores a Memory's data pointer
  // into the header of a new array and loads it back from there for each
  // later access. The store must dominate ld, and every other instruction
  // between the object's creation and ld that may write what ld reads must
  // write bytes of the object outside the field (writesOtherOwnerBytes),
  // write through a pointer loaded back from the field after the store, or
  // write other objects only (writesOnlyOtherObjects: a broadcast fills a
  // second new array, and a call that is not passed the object may run in
  // between). Such a load reads the stored value until another write changes
  // the field, and a write through it cannot reach the object.
  Value *forwardedFieldValue(LoadInst *ld) {
    if (!ld->isSimple() || !ld->getType()->isPointerTy())
      return nullptr;
    const auto &DL = oldFunc->getParent()->getDataLayout();
    int64_t offset = 0;
    Value *owner = getPointerFieldOwner(ld->getPointerOperand(), offset, DL);
    if (!isNewObject(owner))
      return nullptr;
    auto ownerI = cast<Instruction>(owner);
    const int64_t fieldSize = DL.getTypeStoreSize(ld->getType());
    // The load of the field that a write through ptr goes through, if any.
    auto fieldReload = [&](Value *ptr) -> LoadInst * {
      auto L = dyn_cast<LoadInst>(getBaseObject(ptr));
      int64_t off = 0;
      if (!L || !L->isSimple() ||
          DL.getTypeStoreSize(L->getType()) != (uint64_t)fieldSize ||
          getPointerFieldOwner(L->getPointerOperand(), off, DL) != owner ||
          off != offset)
        return nullptr;
      return L;
    };
    StoreInst *fill = nullptr;
    SmallVector<LoadInst *, 4> reloads;
    bool other = false;
    forFieldInstructions(ownerI, ld, [&](Instruction *J) -> bool {
      if (!J->mayWriteToMemory() ||
          writesOtherOwnerBytes(J, owner, offset, fieldSize))
        return /*earlyBreak*/ false;
      int64_t off, size;
      auto SI = dyn_cast<StoreInst>(J);
      if (SI && SI->isSimple() && writesOwnerBytes(J, owner, off, size) &&
          off == offset && size == fieldSize) {
        if (fill && fill != SI) {
          other = true;
          return /*earlyBreak*/ true;
        }
        fill = SI;
        return /*earlyBreak*/ false;
      }
      Value *dst = nullptr;
      if (SI)
        dst = SI->getPointerOperand();
      else if (auto MI = dyn_cast<MemIntrinsic>(J))
        dst = MI->getRawDest();
      if (dst)
        if (auto L = fieldReload(dst)) {
          reloads.push_back(L);
          return /*earlyBreak*/ false;
        }
      if (writesOnlyOtherObjects(J, dst, ownerI))
        return /*earlyBreak*/ false;
      if (!writesToMemoryReadBy(nullptr, AA, TLI, /*maybeReader*/ ld,
                                /*maybeWriter*/ J))
        return /*earlyBreak*/ false;
      other = true;
      return /*earlyBreak*/ true;
    });
    if (other || !fill || !OrigDT.dominates(fill, ld))
      return nullptr;
    for (auto L : reloads)
      if (!OrigDT.dominates(fill, L))
        return nullptr;
    Value *V = fill->getValueOperand();
    if (getBaseObject(V) == owner)
      return nullptr;
    // V cannot name the object: it was computed before the object existed,
    // or the object is one whose address only a capture can hand out and
    // none happened before the store (accessesOnlyOtherObjects).
    if (auto VI = dyn_cast<Instruction>(V))
      if (!OrigDT.dominates(VI, ownerI) &&
          !accessesOnlyOtherObjects({V}, ownerI, fill))
        return nullptr;
    return V;
  }

  // The allocations of the Memory header whose data field ld reads, when that
  // header merges new Memory allocations (getFreshPointerHeaderAllocations)
  // with the Julia empty Memory singleton (see isEmptyMemoryData). Julia
  // 1.11+ merges a Memory of run-time length with that singleton when the
  // length may be zero; with bounds checks forced on, it then loads the data
  // pointer from the merged header rather than merging the two data pointers.
  // No in-bounds access writes the storage the singleton's data pointer names.
  bool getEmptyMergedMemoryAllocations(LoadInst *ld,
                                       SmallVectorImpl<CallInst *> &allocs) {
    if (!ld->isSimple() || !ld->getType()->isPointerTy())
      return false;
    const auto &DL = oldFunc->getParent()->getDataLayout();
    int64_t offset = 0;
    Value *header = getPointerFieldOwner(ld->getPointerOperand(), offset, DL)
                        ->stripPointerCasts();
    if (offset != (int64_t)DL.getPointerSize())
      return false;
    SmallVector<Value *, 2> headers;
    if (auto PN = dyn_cast<PHINode>(header))
      headers.append(PN->value_op_begin(), PN->value_op_end());
    else if (auto SI = dyn_cast<SelectInst>(header))
      headers.append({SI->getTrueValue(), SI->getFalseValue()});
    else
      return false;
    size_t start = allocs.size();
    bool empty = false;
    for (auto V : headers) {
      auto GV = dyn_cast<GlobalVariable>(V->stripPointerCasts());
      if (GV && GV->getMetadata("enzymejl_empty_memory")) {
        empty = true;
        continue;
      }
      if (!getFreshPointerHeaderAllocations(V, offset, allocs)) {
        allocs.resize(start);
        return false;
      }
    }
    if (empty)
      return true;
    allocs.resize(start);
    return false;
  }

  // Whether an instruction between alloc and ld, which reads the field at
  // offset of a header merging alloc with the empty Memory singleton
  // (getEmptyMergedMemoryAllocations), may write that field of alloc. Alias
  // analysis cannot tell a write into another field of alloc, such as the
  // length Julia stores after allocating a Memory, from one into the field
  // through the merge, so a write at a constant offset from alloc to other
  // bytes does not count (writesOtherOwnerBytes).
  bool isMergedFieldWrittenBefore(CallInst *alloc, int64_t offset,
                                  LoadInst *ld) {
    const int64_t fieldSize =
        oldFunc->getParent()->getDataLayout().getTypeStoreSize(ld->getType());
    bool written = false;
    allInstructionsBetween(OrigLI, alloc, ld, [&](Instruction *J) -> bool {
      if (!J->mayWriteToMemory() ||
          writesOtherOwnerBytes(J, alloc, offset, fieldSize) ||
          !writesToMemoryReadBy(nullptr, AA, TLI, /*maybeReader*/ ld,
                                /*maybeWriter*/ J))
        return /*earlyBreak*/ false;
      written = true;
      return /*earlyBreak*/ true;
    });
    return written;
  }

  // Whether I only writes storage the call could not reach: created after
  // callsite, or still unexposed to it. That storage is either an object this
  // function creates, written directly (a box or tuple a later statement
  // fills, a stack slot), or storage such an object's header points to: an
  // allocator may initialize a field with a pointer to fresh owned storage,
  // and its enzyme_fresh_pointer attribute gives that field's byte offset,
  // or the function may store into the field the address of the object's own
  // inline storage (selfPointerFieldOwner). A header merged from several
  // allocations of the first kind qualifies, a merge with any other object
  // does not. For a Memory of run-time length, Julia 1.11+ merges either the
  // data pointer with that of the empty Memory singleton (isEmptyMemoryData)
  // or, with bounds checks forced on, the header with the singleton itself
  // (getEmptyMergedMemoryAllocations). A data pointer the function loads
  // back from a new array header it stored it into is followed to the stored
  // value (forwardedFieldValue). The allocation-order proof requires a
  // callsite outside loops: a later dynamic execution could otherwise have seen
  // the allocation. The use proof includes such later executions.
  bool writesToNewOwnedStorage(Instruction *I, CallInst *callsite) {
    Value *ptr = nullptr;
    if (auto SI = dyn_cast<StoreInst>(I))
      ptr = SI->getPointerOperand();
    else if (auto MI = dyn_cast<MemIntrinsic>(I))
      ptr = MI->getRawDest();
    if (!ptr)
      return false;
    return namesNewOwnedStorage(ptr, callsite);
  }

  // Whether the pointer ptr names only storage the call could not reach (see
  // writesToNewOwnedStorage).
  bool namesNewOwnedStorage(Value *ptr, CallInst *callsite) {
    Value *obj = getBaseObject(ptr);
    if (isa<PHINode>(obj) || isa<SelectInst>(obj)) {
      for (auto base : getBaseObjects(obj))
        if (!isEmptyMemoryData(base) &&
            !writesToNewObjectStorage(base, callsite))
          return false;
      return true;
    }
    return writesToNewObjectStorage(obj, callsite);
  }

  // Many callsites can see the same later write. Only the source of the
  // loaded pointer (including failure to find one) is independent of the
  // callsite. Recheck exposure and allocation order for each call below.
  struct FieldSource {
    Instruction *owner;
    Value *forwarded;
  };
  DenseMap<LoadInst *, FieldSource> fieldSources;
  FieldSource fieldSource(LoadInst *ld) {
    auto found = fieldSources.find(ld);
    if (found != fieldSources.end())
      return found->second;
    auto owner = selfPointerFieldOwner(ld);
    FieldSource source{owner, owner ? nullptr : forwardedFieldValue(ld)};
    fieldSources.insert({ld, source});
    return source;
  }

  // Whether a write whose base object is obj writes only storage the call
  // could not reach (see writesToNewOwnedStorage).
  bool writesToNewObjectStorage(Value *obj, CallInst *callsite) {
    bool callOutsideLoop = !OrigLI.getLoopFor(callsite->getParent());
    // Whether the storage of object fresh, which this function creates, did
    // not exist at callsite or was not exposed to it.
    auto newToCall = [&](Instruction *fresh) {
      return (isa<CallInst>(fresh) && callOutsideLoop &&
              OrigDT.dominates(callsite, fresh)) ||
             allocationUnexposedToCall(fresh, callsite);
    };
    if (isNewObject(obj))
      return newToCall(cast<Instruction>(obj));
    // Memory a later call allocated and returned (freshResultCall): like a
    // malloc result, its storage did not exist at callsite.
    if (auto fresh = freshResultCall(obj))
      return isa<CallInst>(fresh) && callOutsideLoop &&
             OrigDT.dominates(callsite, fresh);
    // The same memory returned through a stack slot as a later call's sret
    // result, as C++ returns a { ptr, i64 } array on a 32-bit target such as
    // wasm32 (loadsFreshSretResult): every allocation or call of this function
    // that puts memory into the slot's field follows callsite.
    if (EnzymeDetectReadThrow && callOutsideLoop &&
        loadsFreshSretResult(obj, TLI, [&](Instruction *created) {
          return isa<CallInst>(created) && OrigDT.dominates(callsite, created);
        }))
      return true;
    auto ld = dyn_cast<LoadInst>(obj);
    if (!ld)
      return false;
    auto source = fieldSource(ld);
    if (source.owner)
      return newToCall(source.owner);
    if (source.forwarded)
      return namesNewOwnedStorage(source.forwarded, callsite);
    SmallVector<CallInst *, 2> allocs;
    bool mergedWithEmpty = false;
    if (!getFreshPointerAllocations(ld, allocs)) {
      if (!getEmptyMergedMemoryAllocations(ld, allocs))
        return false;
      mergedWithEmpty = true;
    }
    for (auto alloc : allocs)
      if (!ownedStorageNewToCall(alloc, callsite))
        return false;
    return !freshFieldWrittenBefore(ld, allocs, mergedWithEmpty);
  }

  // freshFieldWrittenBefore answers per load.
  DenseMap<LoadInst *, bool> freshFieldWrites;

  // Whether the pointer field that ld reads, of one of the new allocations
  // allocs, may be written between the allocation and ld. allocs are the
  // allocations getFreshPointerAllocations finds for ld or, if
  // mergedWithEmpty, those getEmptyMergedMemoryAllocations does, so the answer
  // depends on ld alone. Each answer scans the function, and every call before
  // a write through ld asks for it.
  bool freshFieldWrittenBefore(LoadInst *ld, ArrayRef<CallInst *> allocs,
                               bool mergedWithEmpty) {
    auto found = freshFieldWrites.find(ld);
    if (found != freshFieldWrites.end())
      return found->second;
    int64_t offset = 0;
    getPointerFieldOwner(ld->getPointerOperand(), offset,
                         oldFunc->getParent()->getDataLayout());
    bool written = false;
    for (auto alloc : allocs) {
      if (mergedWithEmpty)
        written = isMergedFieldWrittenBefore(alloc, offset, ld);
      else
        // The cache is keyed by the load alone, which holds only while the
        // load has a single base allocation.
        written = isAllocWrittenBeforeLoad(
                      OrigLI, AA, TLI, alloc, ld,
                      allocs.size() == 1 ? &allocWrittenBeforeLoad : nullptr) &&
                  isFreshPointerFieldWrittenBefore(OrigLI, AA, alloc, offset,
                                                   ld, writesOnlyItsOwnMemory);
      if (written)
        break;
    }
    freshFieldWrites[ld] = written;
    return written;
  }

  // Whether call writes only memory created during it and stack slots, so no
  // allocation that existed before it (see isFreshPointerFieldWrittenBefore):
  // a local read-only-or-throw call whose sret-like arguments, through which
  // it may write, are stack slots.
  static bool writesOnlyItsOwnMemory(CallBase *call) {
    if (!isLocalReadOnlyOrThrow(call))
      return false;
    auto Callee = call->getCalledFunction();
    for (size_t i = 0; i < call->arg_size(); i++) {
      Value *arg = call->getArgOperand(i);
      if (!arg->getType()->isPointerTy() || isa<AllocaInst>(getBaseObject(arg)))
        continue;
      if (!Callee || call->paramHasAttr(i, Attribute::StructRet) ||
          i >= Callee->arg_size() ||
          Callee
              ->getAttribute(i + AttributeList::FirstArgIndex,
                             "enzymejl_returnRoots")
              .isValid() ||
          Callee
              ->getAttribute(i + AttributeList::FirstArgIndex,
                             "enzymejl_sret_union_bytes")
              .isValid())
        return false;
    }
    return true;
  }

  // getArgumentOwnedStorageWrites answers per callee.
  ArgumentOwnedWritesCache argumentOwnedWrites;

  // getArgumentMemoryWrites answers per callee.
  ArgumentMemoryWritesCache argumentMemoryWrites;

  // argumentNotCaptured answers per callee argument.
  ArgumentCaptureCache argumentCaptures;

  // The capture cache, where callee bodies may be read: calls without a
  // nocapture attribute are then followed into them (notCapturedThroughCalls).
  // Reading callee bodies is read-only-or-throw inference's
  // (DetectReadonlyOrThrowFn), so -enzyme-detect-readthrow=0 disables it.
  ArgumentCaptureCache *captureCache() {
    return EnzymeDetectReadThrow ? &argumentCaptures : nullptr;
  }

  // getFreshResultCall answers per object.
  std::map<Value *, CallBase *> freshResults;

  // The call whose result obj is, or whose aggregate result obj is extracted
  // from, if that result is memory the callee allocated in that call
  // (getFreshResultCall), such as a runtime helper's new array that it linked
  // into a context through a new owner node; null otherwise. This reads the
  // callee's body, like writesOnlyStorageOfNewArguments.
  CallBase *freshResultCall(Value *obj) {
    if (!EnzymeDetectReadThrow)
      return nullptr;
    auto found = freshResults.find(obj);
    if (found == freshResults.end())
      found = freshResults.emplace(obj, getFreshResultCall(obj, TLI)).first;
    return found->second;
  }

  // Whether call, outside paths that throw, writes of memory that existed
  // before it only memory based on the pointer operands it puts in written,
  // at any offset: per its memory attributes (argument and inaccessible
  // memory only), or per its body (getArgumentMemoryWrites), such as a runtime
  // helper that allocates an array and links it into the context object it
  // receives. The body is read only as read-only-or-throw inference reads it.
  bool writesOnlyArgumentMemory(CallBase *call,
                                SmallVectorImpl<Value *> &written) {
    written.clear();
    if (call->hasOperandBundles() || isa<InlineAsm>(call->getCalledOperand()))
      return false;
    auto Callee = call->getCalledFunction();
    if (!Callee || Callee->getCallingConv() != call->getCallingConv())
      return false;
    if (call->onlyAccessesArgMemory() ||
        call->onlyAccessesInaccessibleMemOrArgMem()) {
      for (unsigned i = 0; i < call->arg_size(); i++) {
        auto arg = call->getArgOperand(i);
        if (arg->getType()->isPointerTy() && !isReadOnly(call, i))
          written.push_back(arg);
      }
      return true;
    }
    if (!EnzymeDetectReadThrow)
      return false;
    SmallVector<unsigned, 2> args;
    if (!getArgumentMemoryWrites(*Callee, TLI, args, argumentMemoryWrites))
      return false;
    for (auto i : args) {
      if (i >= call->arg_size()) {
        written.clear();
        return false;
      }
      written.push_back(call->getArgOperand(i));
    }
    return true;
  }

  // Whether the object ptr points into may be the object one of ptrs points
  // into, at any offsets. An address passed as an integer, such as a Ptr before
  // Julia 1.12, may point into any object. Alias analysis would say that it
  // points into none.
  bool mayAliasAnyObject(Value *ptr, ArrayRef<Value *> ptrs) {
    for (auto other : ptrs)
      if (!other->getType()->isPointerTy() ||
          !AA.isNoAlias(MemoryLocation::getBeforeOrAfter(ptr),
                        MemoryLocation::getBeforeOrAfter(other)))
        return true;
    return false;
  }

  // Whether call writes only memory created during it and storage owned by
  // arguments that are allocations new to callsite, such as Julia's
  // _mapreducedim! filling the result array that reducedim_initarray just
  // returned. Each such argument must be a fresh allocation
  // (getFreshPointerHeaderAllocations) whose storage the callsite could not
  // read (ownedStorageNewToCall) and whose fresh field, the one the callee
  // writes through, is unchanged up to the call. This reads the callee's body
  // like read-only-or-throw inference (DetectReadonlyOrThrowFn), so
  // -enzyme-detect-readthrow=0 disables it too.
  bool writesOnlyStorageOfNewArguments(CallBase *call, CallInst *callsite) {
    if (!EnzymeDetectReadThrow)
      return false;
    auto Callee = call->getCalledFunction();
    if (!Callee || Callee->empty() ||
        Callee->getCallingConv() != call->getCallingConv() ||
        hasSretLikeArgument(call))
      return false;
    // With the analyses of the callee, the query can also show that it writes
    // an allocation it makes itself, as Base's copyto! does when it fills a new
    // array through a recursive call to unalias its source.
    ArgumentOwnedWrites writes;
    if (!getArgumentOwnedStorageWrites(
            *Callee, TLI, writes, argumentOwnedWrites,
            gutils ? &gutils->Logic.PPC.FAM : nullptr))
      return false;
    for (auto &write : writes) {
      // Storage named through more than one pointer field, such as the parent
      // array of a view passed by reference, is not resolved here.
      if (write.arg >= call->arg_size() || write.offsets.size() != 1)
        return false;
      SmallVector<CallInst *, 2> allocs;
      if (!getFreshPointerHeaderAllocations(call->getArgOperand(write.arg),
                                            write.offsets[0], allocs))
        return false;
      for (auto alloc : allocs)
        if (!ownedStorageNewToCall(alloc, callsite) ||
            isFreshPointerFieldWrittenBefore(OrigLI, AA, alloc,
                                             write.offsets[0], call,
                                             writesOnlyItsOwnMemory))
          return false;
    }
    return true;
  }

  // Names the first write after callsite that may write memory the callee
  // read through pointers it loaded (subsequent_calls_may_write), with the
  // object it writes and, for storage named by a loaded pointer, the object
  // that pointer was loaded from.
  static void emitUnknownWrite(CallInst *callsite, Instruction *write) {
    Value *ptr = nullptr;
    if (auto SI = dyn_cast<StoreInst>(write))
      ptr = SI->getPointerOperand();
    else if (auto MI = dyn_cast<MemIntrinsic>(write))
      ptr = MI->getRawDest();
    if (!ptr) {
      EmitWarning("UncacheableArg", *callsite, "Callsite ", *callsite,
                  " followed by unknown write ", *write);
      return;
    }
    Value *obj = getBaseObject(ptr);
    Value *owner = obj;
    if (auto ld = dyn_cast<LoadInst>(obj))
      owner = getBaseObject(ld->getPointerOperand());
    EmitWarning("UncacheableArg", *callsite, "Callsite ", *callsite,
                " followed by unknown write ", *write, " to ", *obj,
                " owned by ", *owner);
  }

  // Whether obj, the base object of a callsite operand, is a pointer this
  // function received: an argument, or a field of an aggregate argument (as
  // Julia passes a kernel's arrays, all in one struct). Such a pointer cannot
  // point to an object this function creates. BasicAA concludes that for an
  // argument, but does not look through extractvalue.
  static bool isReceivedPointer(Value *obj) {
    while (auto EVI = dyn_cast<ExtractValueInst>(obj))
      obj = EVI->getAggregateOperand();
    return isa<Argument>(obj);
  }

  // Whether nothing writes the memory obj points to while this function
  // runs, so that a pointer loaded from it held its value when the function
  // began, like a pointer the function received: obj is a pointer argument
  // the function only reads through, and either noalias says no other pointer
  // writes that memory during the call, or it is a byval copy made for this
  // call whose address the function does not capture. clang passes a C++
  // struct such as an array view by value this way once the arguments no
  // longer fit in registers.
  static bool isUnchangedArgumentMemory(Value *obj) {
    auto arg = dyn_cast<Argument>(obj);
    return arg && arg->getType()->isPointerTy() && arg->onlyReadsMemory() &&
           (arg->hasNoAliasAttr() ||
            (arg->hasByValAttr() && arg->hasNoCaptureAttr()));
  }

  // Whether I writes only an object this function creates: a stack slot, or
  // the result of a noalias call such as an allocation. A pointer the
  // function received (isReceivedPointer) cannot point to it.
  static bool writesOnlyCreatedObject(Instruction *I) {
    Value *ptr = nullptr;
    if (auto SI = dyn_cast<StoreInst>(I))
      ptr = SI->getPointerOperand();
    else if (auto MI = dyn_cast<MemIntrinsic>(I))
      ptr = MI->getRawDest();
    if (!ptr)
      return false;
    Value *obj = getBaseObject(ptr);
    if (isa<AllocaInst>(obj))
      return true;
    auto call = dyn_cast<CallBase>(obj);
    return call && isNoAlias(call);
  }

  // The pointer passed in the leading field of a local view. Follow every
  // use of its stack slot, including stores through other offsets. Require a
  // single dominating definition and no escape or other possible writer.
  Value *viewData(Value *view, CallInst *call) {
    const auto &DL = oldFunc->getParent()->getDataLayout();
    int64_t offset = 0;
    auto owner = getPointerFieldOwner(view, offset, DL);
    if (!isStackSlot(owner) || owner->getType()->getPointerAddressSpace() ||
        mayRunBefore(call->getParent()->getTerminator(), call))
      return nullptr;
    StoreInst *fill = nullptr;
    SmallVector<Value *, 8> todo{owner};
    SmallPtrSet<Value *, 8> seen;
    while (!todo.empty()) {
      auto ptr = todo.pop_back_val();
      if (!seen.insert(ptr).second)
        continue;
      for (auto &U : ptr->uses()) {
        auto I = dyn_cast<Instruction>(U.getUser());
        if (!I)
          return nullptr;
        if (isa<GetElementPtrInst, BitCastInst>(I)) {
          todo.push_back(I);
          continue;
        }
        if (isa<LoadInst, ICmpInst>(I) || !mayRunBefore(I, call))
          continue;
        if (auto CB = dyn_cast<CallBase>(I)) {
          if (CB->isLifetimeStartOrEnd() || CB == call)
            continue;
          return nullptr;
        }
        auto SI = dyn_cast<StoreInst>(I);
        if (!SI || SI->getValueOperand() == ptr || !SI->isSimple() ||
            DL.getTypeStoreSize(SI->getValueOperand()->getType()).isScalable())
          return nullptr;
        if (writesOtherOwnerBytes(SI, owner, offset, DL.getPointerSize()))
          continue;
        int64_t off, size;
        if (fill || !SI->getValueOperand()->getType()->isPointerTy() ||
            SI->getValueOperand()->getType()->getPointerAddressSpace() ||
            !writesOwnerBytes(SI, owner, off, size) || off != offset ||
            !OrigDT.dominates(SI, call))
          return nullptr;
        fill = SI;
      }
    }
    return fill ? fill->getValueOperand() : nullptr;
  }

  // The output also cannot be the local slot containing the input
  // pointer. Writes through a direct output argument therefore leave
  // that field alone, including on earlier iterations of a loop.
  bool separated(Argument *read, Argument *write, bool indirect) {
    return write &&
           llvm::is_contained(
               disjointViews,
               std::make_tuple(read->getArgNo(), write->getArgNo(), indirect));
  }

  // A field fact describes the value on entry, not a later replacement.
  // Cache this check since many element loads can share one data pointer.
  DenseMap<LoadInst *, bool> entryLoads;
  Argument *entryView(Value *obj) {
    auto L = dyn_cast<LoadInst>(obj);
    if (!L || !L->isSimple() || !L->getType()->isPointerTy() ||
        L->getType()->getPointerAddressSpace())
      return nullptr;
    auto arg = dyn_cast<Argument>(L->getPointerOperand()->stripPointerCasts());
    if (!arg)
      return nullptr;
    auto found = entryLoads.find(L);
    if (found == entryLoads.end()) {
      bool unchanged = true;
      auto loc = MemoryLocation::get(L);
      for (auto &I : instructions(oldFunc)) {
        // Enzyme may already have turned the wrapper's alloca into
        // a malloc without memory attributes. Creating the slot cannot
        // modify the caller's view.
        if (!I.mayWriteToMemory() || isStackSlot(&I) || !mayRunBefore(&I, L) ||
            !isModSet(AA.getModRefInfo(&I, loc)))
          continue;
        if (auto SI = dyn_cast<StoreInst>(&I)) {
          auto dest = getUnderlyingObject(SI->getPointerOperand());
          if (separated(arg, dyn_cast<Argument>(dest), false))
            continue;
        }
        unchanged = false;
        break;
      }
      found = entryLoads.insert({L, unchanged}).first;
    }
    return found->second ? arg : nullptr;
  }

  // The caller's proof only excludes this particular pair of objects.
  // In particular neither a constant argument nor a readonly view implies
  // that the storage pointed to by the view is disjoint from other pointers.
  bool disjointViewData(Value *readObj, Value *writeObj) {
    if (disjointViews.empty())
      return false;
    auto read = dyn_cast<Argument>(readObj);
    if (!read)
      read = entryView(readObj);
    if (!read)
      return false;
    auto write = dyn_cast<Argument>(writeObj);
    bool indirect = !write;
    if (indirect)
      write = entryView(writeObj);
    return separated(read, write, indirect);
  }

  // Check only ordinary allocation results and their subobjects. A
  // zero-length output may be represented by a null arm of a phi. Require
  // all other arms to be actual allocations and reject unknown origins.
  bool freshOutput(Value *out, Value *read) {
    if (auto L = dyn_cast<LoadInst>(read)) {
      if (!L->isSimple() ||
          !isa<Argument>(getUnderlyingObject(L->getPointerOperand())))
        return false;
    }
    if (auto PN = dyn_cast<PHINode>(out)) {
      bool any = false;
      for (Value *V : PN->incoming_values()) {
        if (isa<ConstantPointerNull>(V))
          continue;
        auto obj = getUnderlyingObject(V);
        if (isStackSlot(obj) || !isAllocationCall(obj, TLI) ||
            !writesOnlyNewStorage(obj, read))
          return false;
        any = true;
      }
      return any;
    }
    auto obj = getUnderlyingObject(out);
    return !isStackSlot(obj) && isAllocationCall(obj, TLI) &&
           writesOnlyNewStorage(obj, read);
  }

  // A local view can pass a borrowed pointer to an out-of-line loop.
  // Carry the separation from a new output into that call, including when
  // a wrapper receives the output in another view and forwards its pointer.
  DisjointViews callDisjointViews(CallInst *call) {
    DisjointViews result;
    auto F = call->getCalledFunction();
    // Bound the number of ordered pairs considered per call.
    if (!F || F->isDeclaration() || F->isVarArg() || call->arg_size() > 16 ||
        call->hasOperandBundles() ||
        F->getCallingConv() != call->getCallingConv() || !gutils ||
        gutils->runtimeActivity || EnzymeJuliaAddrLoad || CustomErrorHandler ||
        omp || !EnzymeDetectReadThrow || NullPointerIsDefined(oldFunc) ||
        NullPointerIsDefined(F))
      return result;
    SmallVector<Value *, 8> fields(call->arg_size(), nullptr);
    for (unsigned i = 0; i < call->arg_size(); ++i) {
      auto arg = call->getArgOperand(i);
      if (arg->getType()->isPointerTy() &&
          !arg->getType()->getPointerAddressSpace())
        fields[i] = viewData(arg, call);
    }
    for (unsigned i = 0; i < fields.size(); ++i) {
      if (!fields[i])
        continue;
      auto read = getUnderlyingObject(fields[i]);
      if (!isa<Argument, LoadInst>(read))
        continue;
      for (unsigned j = 0; j < fields.size(); ++j) {
        if (j == i)
          continue;
        Value *out = fields[j] ? fields[j] : call->getArgOperand(j);
        if (!out->getType()->isPointerTy() ||
            out->getType()->getPointerAddressSpace())
          continue;
        if ((isa<LoadInst>(read) &&
             disjointViewData(read, getUnderlyingObject(out))) ||
            freshOutput(out, read))
          result.emplace_back(i, j, fields[j] != nullptr);
      }
    }
    return result;
  }

  // keepsAllocationUnpublished (with freshResultStaysUnpublished for a
  // callee's fresh result) answers per allocation and pointer load.
  std::map<std::pair<Value *, Instruction *>, bool> unpublishedAllocations;

  // Whether write stores only into objects this function creates that load
  // li cannot read, so it cannot overwrite what li read. li reads memory an
  // argument points to, which existed before any object this function
  // creates, or memory a pointer it loaded from such memory points to (a C++
  // view's data pointer). That pointer cannot point into a created object
  // either when it was loaded before the object existed, or when nothing that
  // may run between the object's creation and the load can put a pointer
  // into the object where the load can read it (keepsAllocationUnpublished):
  // the object is then reachable only through other created objects, such as
  // a new owner node linked into a context, or through memory the load's
  // type-based access tag says it cannot read, such as the context's own
  // list head. A callee's fresh result must also stay unpublished during its
  // call (freshResultStaysUnpublished). Created objects include the results
  // of functions registered with __enzyme_allocation_like, such as a
  // workspace's allocator. A pointer loaded from argument memory that nothing
  // writes during the call (isUnchangedArgumentMemory), such as the data
  // pointer of an array view passed by value, held its value when the
  // function began, so it is treated as a pointer the function received.
  // This assumes nothing about which memory the arguments share beyond what
  // the type-based access tags state.
  bool writesOnlyStorageUnreadBy(Instruction *write, Instruction &li) {
    auto load = dyn_cast<LoadInst>(&li);
    if (!load)
      return false;
    Value *ptr = nullptr;
    if (auto SI = dyn_cast<StoreInst>(write))
      ptr = SI->getPointerOperand();
    else if (auto MI = dyn_cast<MemIntrinsic>(write))
      ptr = MI->getRawDest();
    if (!ptr)
      return false;
    if (!disjointViews.empty() && load->isSimple() &&
        disjointViewData(getUnderlyingObject(load->getPointerOperand()),
                         getUnderlyingObject(ptr)))
      return true;
    return writesOnlyNewStorage(ptr, getBaseObject(load->getPointerOperand()));
  }

  bool writesOnlyNewStorage(Value *ptr, Value *readObj) {
    LoadInst *readPtr = nullptr;
    if (!isReceivedPointer(readObj)) {
      readPtr = dyn_cast<LoadInst>(readObj);
      if (!readPtr ||
          !isReceivedPointer(getBaseObject(readPtr->getPointerOperand())))
        return false;
      if (isUnchangedArgumentMemory(
              getBaseObject(readPtr->getPointerOperand())))
        readPtr = nullptr;
    }
    for (auto obj : getBaseObjects(ptr)) {
      if (isa<ConstantPointerNull, UndefValue>(obj))
        continue;
      Instruction *alloc = nullptr;
      CallBase *fresh = nullptr;
      if (isNewObject(obj) || isAllocationCall(obj, TLI))
        alloc = cast<Instruction>(obj);
      else if ((fresh = freshResultCall(obj)))
        alloc = fresh;
      else
        return false;
      if (!readPtr)
        continue;
      auto key = std::make_pair(obj, (Instruction *)readPtr);
      auto found = unpublishedAllocations.find(key);
      if (found == unpublishedAllocations.end()) {
        bool reached = false;
        bool unpublished =
            keepsAllocationUnpublished(alloc, obj, readPtr, TLI, reached);
        if (unpublished && reached && fresh)
          unpublished = freshResultStaysUnpublished(obj, TLI);
        found = unpublishedAllocations.emplace(key, unpublished).first;
      }
      if (!found->second)
        return false;
    }
    return true;
  }

  /// Whether the memory at obj, read as values of type read, may be
  /// overwritten after this function returns. Unknown writes
  /// (subsequent_calls_may_write) may overwrite any memory not local to this
  /// function, except that stores of pointers only cannot overwrite memory
  /// read as integers or floats, and stores of differentiable data only cannot
  /// overwrite memory reached from a constant argument. Otherwise the caller
  /// only wrote to its own uncaptured memory, which this function can only
  /// reach through an argument, so only an argument marked overwritten can be.
  bool is_origin_overwritten(Value *obj, ConcreteType read = BaseType::Unknown,
                             const MDNode *readTag = nullptr) {
    bool constOrigin = false;
    if (subsequent_calls_may_write & SubsequentWriteDifferentiable)
      constOrigin = isConstantOrigin(obj);
    if (subsequentWritesMayOverwrite(subsequent_calls_may_write, read,
                                     constOrigin) ||
        ((subsequent_calls_may_write & SubsequentWriteTBAA) &&
         tbaaMayAliasAny(readTag, obj)))
      return is_value_mustcache_from_origin(obj);
    if (constOrigin &&
        subsequentWritesMayOverwrite(subsequent_calls_may_write, read, false))
      reliesOnDisjointConstantArguments();
    return is_overwritten_argument(obj);
  }

  /// Whether TBAA allows a store with access tag write to write memory that
  /// an access with tag read, through ptr, reads. TBAA compares only the
  /// tags, not ptr.
  bool tbaaTagsMayAlias(const MDNode *read, const MDNode *write, Value *ptr) {
#if LLVM_VERSION_MAJOR >= 24
    TypeBasedAAResult TBAA(ptr->getContext(), /*UsingTypeSanitizer*/ false);
#elif LLVM_VERSION_MAJOR >= 20
    TypeBasedAAResult TBAA(/*UsingTypeSanitizer*/ false);
#else
    TypeBasedAAResult TBAA;
#endif
#if LLVM_VERSION_MAJOR >= 16
    SimpleAAQueryInfo AAQI(AA);
#else
    SimpleAAQueryInfo AAQI;
#endif
    AAMDNodes readInfo, writeInfo;
    readInfo.TBAA = const_cast<MDNode *>(read);
    writeInfo.TBAA = const_cast<MDNode *>(write);
    const MemoryLocation readLoc(ptr, LocationSize::beforeOrAfterPointer(),
                                 readInfo);
    const MemoryLocation writeLoc(ptr, LocationSize::beforeOrAfterPointer(),
                                  writeInfo);
#if LLVM_VERSION_MAJOR >= 16
    return TBAA.alias(readLoc, writeLoc, AAQI, nullptr) != AliasResult::NoAlias;
#else
    return TBAA.alias(readLoc, writeLoc, AAQI) != AliasResult::NoAlias;
#endif
  }

  /// Whether TBAA allows a store with one of subsequent_write_tags to write
  /// memory that an access with tag read, through ptr, reads. Without a tag
  /// for the read it does. TBAA compares only the tags, not ptr.
  bool tbaaMayAliasAny(const MDNode *read, Value *ptr) {
    if (!read || !subsequent_write_tags)
      return true;
    for (auto &op : subsequent_write_tags->operands())
      if (tbaaTagsMayAlias(read, cast<MDNode>(op.get()), ptr))
        return true;
    return false;
  }

  // getArgumentReadTags answers per callee argument: the tags, or none when
  // the callee may read through the argument otherwise.
  std::map<std::pair<Function *, unsigned>,
           std::optional<SmallVector<MDNode *, 2>>>
      argumentReadTags;

  // The type-based access tags with which call's callee reads through its
  // argument i (getArgumentReadTags), or null when that is not known or it
  // reads nothing through it. A callee with a custom call handler is
  // differentiated by the handler, not its body, so its body says nothing.
  const SmallVectorImpl<MDNode *> *calleeReadTags(CallBase *call, unsigned i) {
    auto Callee = call->getCalledFunction();
    if (!Callee || Callee->getCallingConv() != call->getCallingConv() ||
        call->hasOperandBundles() || i >= Callee->arg_size() ||
        customCallHandlers.count(getFuncNameFromCall(call)))
      return nullptr;
    auto key = std::make_pair(Callee, i);
    auto found = argumentReadTags.find(key);
    if (found == argumentReadTags.end()) {
      SmallVector<MDNode *, 2> tags;
      std::optional<SmallVector<MDNode *, 2>> result;
      if (getArgumentReadTags(*Callee, i, tags) && !tags.empty())
        result = tags;
      found = argumentReadTags.emplace(key, std::move(result)).first;
    }
    return found->second ? &*found->second : nullptr;
  }

  /// The one type of all memory that pointer p points to, or Unknown when
  /// that memory may hold values of different types.
  ConcreteType pointeeType(Value *p) {
    if (!p->getType()->isPointerTy())
      return BaseType::Unknown;
    return TR.query(p)[{0, -1}];
  }

  std::map<Value *, bool> seen_argument;
  bool is_overwritten_argument(Value *obj) {
    if (auto arg = dyn_cast<Argument>(obj))
      return arg->getArgNo() < overwritten_args.size() &&
             overwritten_args[arg->getArgNo()];
    auto found = seen_argument.find(obj);
    if (found != seen_argument.end())
      return found->second;
    seen_argument[obj] = false;
    bool overwritten = false;
    if (auto pn = dyn_cast<PHINode>(obj)) {
      for (auto &val : pn->incoming_values())
        if (is_overwritten_argument(getBaseObject(val))) {
          overwritten = true;
          break;
        }
    } else if (auto si = dyn_cast<SelectInst>(obj)) {
      overwritten =
          is_overwritten_argument(getBaseObject(si->getTrueValue())) ||
          is_overwritten_argument(getBaseObject(si->getFalseValue()));
    }
    return seen_argument[obj] = overwritten;
  }

  bool is_value_mustcache_from_origin(Value *obj) {
    if (seen.find(obj) != seen.end())
      return seen[obj];

    bool mustcache = false;

    // If the pointer operand is from an argument to the function, we need to
    // check if the argument
    //   received from the caller is uncacheable.
    if (rematerializableAllocations.count(obj)) {
      return false;
    } else if (isa<UndefValue>(obj) || isa<ConstantPointerNull>(obj)) {
      return false;
    } else if (auto arg = dyn_cast<Argument>(obj)) {
      if (arg->getArgNo() >= overwritten_args.size()) {
        llvm::errs() << "overwritten_args:\n";
        for (auto pair : overwritten_args) {
          llvm::errs() << " + " << pair << "\n";
        }
        llvm::errs() << "could not find " << *arg << " of func "
                     << arg->getParent()->getName() << " in args_map\n";
        llvm_unreachable("could not find arg in args_map");
      }
      if (overwritten_args[arg->getArgNo()]) {
        mustcache = true;
        // EmitWarning("UncacheableOrigin", *arg,
        //            "origin arg may need caching ", *arg);
      }
    } else if (auto pn = dyn_cast<PHINode>(obj)) {
      seen[pn] = false;
      for (auto &val : pn->incoming_values()) {
        if (is_value_mustcache_from_origin(val)) {
          mustcache = true;
          EmitWarning("UncacheableOrigin", *pn, "origin pn may need caching ",
                      *pn);
          break;
        }
      }
    } else if (auto ci = dyn_cast<CastInst>(obj)) {
      mustcache = is_value_mustcache_from_origin(ci->getOperand(0));
      if (mustcache) {
        EmitWarning("UncacheableOrigin", *ci, "origin ci may need caching ",
                    *ci);
      }
    } else if (auto gep = dyn_cast<GetElementPtrInst>(obj)) {
      mustcache = is_value_mustcache_from_origin(gep->getPointerOperand());
      if (mustcache) {
        EmitWarning("UncacheableOrigin", *gep, "origin gep may need caching ",
                    *gep);
      }
    } else if (auto II = dyn_cast<IntrinsicInst>(obj);
               II && isIntelSubscriptIntrinsic(*II)) {
      mustcache = is_value_mustcache_from_origin(II->getOperand(3));
      if (mustcache) {
        EmitWarning("UncacheableOrigin", *II,
                    "origin llvm.intel.subscript may need caching ", *II);
      }
    } else {

      // Pointer operands originating from call instructions that are not
      // malloc/free are conservatively considered uncacheable.
      if (auto obj_op = dyn_cast<CallInst>(obj)) {
        auto n = getFuncNameFromCall(obj_op);
        // If this is a known allocation which is not captured or returned,
        // a caller function cannot overwrite this (since it cannot access).
        // Since we don't currently perform this check, we can instead check
        // if the pointer has a guaranteed free (which is a weaker form of
        // the required property).
        if (allocationsWithGuaranteedFree.find(obj_op) !=
            allocationsWithGuaranteedFree.end()) {

        } else if (n == "julia.get_pgcstack" || n == "julia.ptls_states" ||
                   n == "jl_get_ptls_states") {

        } else {
          // OP is a non malloc/free call so we need to cache
          mustcache = true;
          EmitWarning("UncacheableOrigin", *obj_op,
                      "origin call may need caching ", *obj_op);
        }
      } else if (isa<AllocaInst>(obj)) {
        // No change to modref if alloca since the memory only exists in
        // this function.
      } else if (auto GV = dyn_cast<GlobalVariable>(obj)) {
        // In the absense of more fine-grained global info, assume object is
        // written to in a subseqent call unless this is known to be constant
        if (!GV->isConstant()) {
          mustcache = true;
        }
      } else {
        // In absence of more information, assume that the underlying object for
        // pointer operand is uncacheable in caller.
        mustcache = true;
        if (auto I = dyn_cast<Instruction>(obj))
          EmitWarning("UncacheableOrigin", *I,
                      "unknown origin may need caching ", *obj);
      }
    }

    return seen[obj] = mustcache;
  }

  bool is_load_uncacheable(Instruction &li) {
    assert(li.getParent()->getParent() == oldFunc);

    auto Arch = llvm::Triple(oldFunc->getParent()->getTargetTriple()).getArch();
    if (Arch == Triple::amd_target &&
        cast<PointerType>(li.getOperand(0)->getType())->getAddressSpace() ==
            4) {
      return false;
    }

    if (hasNoCache(&li))
      return false;

    // Only use invariant load data if either, we are not using Julia
    // or we can guarantee that no following instruction will write to memory.
    // The reason for this is that Julia
    // incorrectly has invariant load info for a function, which specifies
    // the load value won't change over the course of a function, but
    // may change from a caller.
    bool checkFunction = true;
    if (li.hasMetadata(LLVMContext::MD_invariant_load)) {
      if (!EnzymeJuliaAddrLoad)
        return false;
      if (!subsequent_calls_may_write &&
          !is_overwritten_argument(getBaseObject(li.getOperand(0))))
        return false;
      checkFunction = false;
    }

    // Find the underlying object for the pointer operand of the load
    // instruction.
    auto obj = getBaseObject(li.getOperand(0));

    if (auto obj_op = dyn_cast<CallInst>(obj)) {
      auto n = getFuncNameFromCall(obj_op);
      if (n == "julia.get_pgcstack" || n == "julia.ptls_states" ||
          n == "jl_get_ptls_states")
        return false;
    }
    if (auto objli = dyn_cast<LoadInst>(obj)) {
      auto obj2 = getBaseObject(objli->getOperand(0));
      if (auto obj_op = dyn_cast<CallInst>(obj2)) {
        auto n = getFuncNameFromCall(obj_op);
        if (n == "julia.get_pgcstack" || n == "julia.ptls_states" ||
            n == "jl_get_ptls_states")
          return false;
      }
    }

    // Openmp bound and local thread id are unchanging
    // definitionally cacheable.
    if (omp)
      if (auto arg = dyn_cast<Argument>(obj)) {
        if (arg->getArgNo() < 2) {
          return false;
        }
      }

    // Any load from a rematerializable allocation is definitionally
    // reloadable. Notably we don't need to perform the allFollowers
    // of check as the loop scope caching should allow us to ignore
    // such stores.
    if (rematerializableAllocations.count(obj))
      return false;

    // Check if pointer operand is overwritten after this function returns.
    bool can_modref = is_origin_overwritten(
        obj, TR.query(&li)[{-1}],
        isa<LoadInst>(li) ? li.getMetadata(LLVMContext::MD_tbaa) : nullptr);

    // Writes of differentiable data alone cannot overwrite memory reached from
    // a constant argument (SubsequentWriteDifferentiable).
    const bool constOrigin = isConstantOrigin(obj);

    if (!can_modref && checkFunction) {
      allFollowersOf(&li, [&](Instruction *inst2) {
        if (!inst2->mayWriteToMemory())
          return false;

        if (isa<FenceInst>(inst2))
          return false;

        if (unnecessaryBlocks.count(inst2->getParent())) {
          return false;
        }

        // Checked before the constant-origin rule, which then need not be
        // relied on for such writes.
        if (writesOnlyStorageUnreadBy(inst2, li))
          return false;

        if (constOrigin && writesOnlyDifferentiableData(inst2)) {
          reliesOnDisjointConstantArguments();
          return false;
        }
        if (auto CI = dyn_cast<CallInst>(inst2)) {
          if (auto F = CI->getCalledFunction()) {
            if (F->getName() == "__kmpc_for_static_fini") {
              return false;
            }
          }
        }

        // A call that writes no memory which existed before it, except on
        // paths that throw, cannot overwrite what li read: inst2 follows li,
        // so that memory existed when the call began. This is the exception
        // compute_overwritten_args_for_one_callsite makes for what a callee
        // read. writesToMemoryReadBy makes it only for the non-local variant,
        // because it does not know which of the two runs first, and the local
        // variant writes memory it returns. Writes through sret-like
        // arguments name existing memory, so such a call is checked below.
        if (auto CB = dyn_cast<CallBase>(inst2))
          if (isLocalReadOnlyOrThrow(CB) && !hasSretLikeArgument(CB))
            return false;

        if (!overwritesToMemoryReadBy(&TR, AA, TLI, SE, OrigLI, OrigDT, &li,
                                      inst2, /*scope*/ nullptr,
                                      &allocWrittenBeforeLoad)) {
          return false;
        }

        if (auto II = dyn_cast<IntrinsicInst>(inst2)) {
#if LLVM_VERSION_MAJOR > 20
          if (II->getIntrinsicID() ==
                  Intrinsic::nvvm_barrier_cta_sync_aligned_all ||
              II->getIntrinsicID() == Intrinsic::amdgcn_s_barrier) {
#else

          if (II->getIntrinsicID() == Intrinsic::nvvm_barrier0 ||
              II->getIntrinsicID() == Intrinsic::amdgcn_s_barrier) {
#endif
            allUnsyncdPredecessorsOf(
                II,
                [&](Instruction *mid) {
                  if (!mid->mayWriteToMemory())
                    return false;

                  if (isa<FenceInst>(mid))
                    return false;

                  if (unnecessaryBlocks.count(mid->getParent())) {
                    return false;
                  }

                  if (!writesToMemoryReadBy(&TR, AA, TLI, &li, mid)) {
                    return false;
                  }

                  can_modref = true;
                  EmitWarning("Uncacheable", li, "Load may need caching ", li,
                              " due to ", *mid, " via ", *II);
                  return true;
                },
                [&]() {
                  // if gone past entry
                  if (mode != DerivativeMode::ReverseModeCombined) {
                    EmitWarning("Uncacheable", li, "Load may need caching ", li,
                                " due to entry via ", *II);
                    can_modref = true;
                  }
                });
            if (can_modref)
              return true;
            else
              return false;
          }
        }
        can_modref = true;
        EmitWarning("Uncacheable", li, "Load may need caching ", li, " due to ",
                    *inst2);
        // Early exit
        return true;
      });
    } else {

      EmitWarning("Uncacheable", li, "Load may need caching ", li,
                  " due to origin ", *obj);
    }

    return can_modref;
  }

  // Computes a map of LoadInst -> boolean for a function indicating whether
  // that load is "uncacheable".
  //   A load is considered "uncacheable" if the data at the loaded memory
  //   location can be modified after the load instruction.
  std::map<Instruction *, bool> compute_uncacheable_load_map() {
    std::map<Instruction *, bool> can_modref_map;
    for (auto &B : *oldFunc) {
      if (unnecessaryBlocks.count(&B))
        continue;
      for (auto &inst : B) {
        // For each load instruction, determine if it is uncacheable.
        if (isa<LoadInst>(&inst)) {
          can_modref_map[&inst] = is_load_uncacheable(inst);
        } else if (isNVLoad(&inst)) {
          can_modref_map[&inst] = false;
        } else if (auto II = dyn_cast<IntrinsicInst>(&inst)) {
          switch (II->getIntrinsicID()) {
          case Intrinsic::masked_load:
            can_modref_map[&inst] = is_load_uncacheable(inst);
            break;
          default:
            break;
          }
        }
      }
    }
    return can_modref_map;
  }

  // The calls of each block and its other instructions that may write memory,
  // in program order.
  DenseMap<BasicBlock *, SmallVector<Instruction *, 0>> callsAndWrites;
  // The blocks allFollowersOf visits after the end of followedBlock, in order.
  BasicBlock *followedBlock = nullptr;
  SmallVector<BasicBlock *, 0> followingBlocks;

  // Calls f on what allFollowersOf(callsite, f) does and in the same order,
  // except on instructions that are not calls and cannot write memory. Every
  // call of a function asks for what follows it, so the blocks are only
  // searched for calls and writes once.
  void allCallsAndWritesAfter(CallInst *callsite,
                              function_ref<bool(Instruction *)> f) {
    if (callsAndWrites.empty())
      for (auto &BB : *oldFunc) {
        auto &found = callsAndWrites[&BB];
        for (auto &I : BB)
          if (isa<CallBase>(I) || I.mayWriteToMemory())
            found.push_back(&I);
      }

    auto start = callsite->getParent();
    if (followedBlock != start) {
      followedBlock = start;
      followingBlocks.clear();
      SmallPtrSet<BasicBlock *, 16> seen;
      auto follow = [&](BasicBlock *BB) {
        for (auto suc : successors(BB))
          if (seen.insert(suc).second)
            followingBlocks.push_back(suc);
      };
      follow(start);
      for (size_t i = 0; i < followingBlocks.size(); i++)
        follow(followingBlocks[i]);
    }

    ArrayRef<Instruction *> own = callsAndWrites.find(start)->second;
    size_t next = llvm::find(own, callsite) - own.begin() + 1;
    for (auto I : own.drop_front(next))
      if (f(I))
        return;
    for (auto BB : followingBlocks) {
      // A cycle back to the call ends at the call.
      ArrayRef<Instruction *> found =
          BB == start
              ? own.take_front(next)
              : ArrayRef<Instruction *>(callsAndWrites.find(BB)->second);
      for (auto I : found)
        if (f(I))
          return;
    }
  }

  CallOverwriteInfo
  compute_overwritten_args_for_one_callsite(CallInst *callsite_op) {
    auto Fn = getFunctionFromCall(callsite_op);
    if (!Fn)
      return {};

    StringRef funcName = getFuncNameFromCall(callsite_op);

    if (funcName == "llvm.julia.gc_preserve_begin")
      return {};

    if (funcName == "llvm.julia.gc_preserve_end")
      return {};

    if (funcName == "julia.pointer_from_objref")
      return {};

    if (funcName == "julia.gc_loaded")
      return {};

    if (isJuliaWriteBarrier(funcName))
      return {};

    if (funcName == "julia.safepoint" || isRustNoAllocShimFunction(funcName))
      return {};

    if (funcName == "enzyme_zerotype")
      return {};

    if (isMemFreeLibMFunction(funcName)) {
      return {};
    }

    if (isDebugFunction(callsite_op->getCalledFunction()))
      return {};

    if (isCertainPrint(funcName) || isAllocationFunction(funcName, TLI) ||
        isDeallocationFunction(funcName, TLI)) {
      return {};
    }

    if (startsWith(funcName, "MPI_") ||
        startsWith(funcName, "enzyme_wrapmpi$$"))
      return {};

    if (funcName == "__kmpc_for_static_init_4" ||
        funcName == "__kmpc_for_static_init_4u" ||
        funcName == "__kmpc_for_static_init_8" ||
        funcName == "__kmpc_for_static_init_8u") {
      return {};
    }

    SmallVector<Value *, 4> args;
    SmallVector<Value *, 4> objs;
    SmallVector<bool, 4> args_safe;
    // Whether each argument points to memory known to hold no pointers.
    SmallVector<bool, 4> args_no_pointers;
    // Whether each argument points to memory reached from a constant argument
    // of this function (isConstantOrigin).
    SmallVector<bool, 4> args_const_origin;
    // Whether the callee may read through an inactive pointer. Its activity
    // alone does not establish the origin of the memory it reaches.
    bool reads_constant_memory = false;

    // First, we need to propagate the uncacheable status from the parent
    // function to the callee.
    //   because memory location x modified after parent returns => x modified
    //   after callee returns.
    for (unsigned i = 0; i < callsite_op->arg_size(); ++i) {
      args.push_back(callsite_op->getArgOperand(i));

      // If the UnderlyingObject is from one of this function's arguments, then
      // we need to propagate the volatility.
      Value *obj = getBaseObject(callsite_op->getArgOperand(i));

      objs.push_back(obj);

      ConcreteType read = pointeeType(callsite_op->getArgOperand(i));
      args_no_pointers.push_back(holdsNoPointers(read));

      bool constOrigin =
          callsite_op->getArgOperand(i)->getType()->isPointerTy() &&
          isConstantOrigin(obj);
      // A checked input copied into a stack slot can be read by a
      // non-capturing, read-only call before we load one of its pointers.
      // The field proof rejects that use, but the whole-slot proof covers it.
      if (!constOrigin && args.back()->getType()->isPointerTy())
        if (auto LI = dyn_cast<LoadInst>(obj))
          if (LI->isUnordered() && LI->getType()->isPointerTy() &&
              slotHoldsOnlyConstantOrigin(
                  getBaseObject(LI->getPointerOperand())))
            constOrigin = true;
      args_const_origin.push_back(constOrigin);
      if (staticActivity() &&
          callsite_op->getArgOperand(i)->getType()->isPointerTy() &&
          gutils->isConstantValue(callsite_op->getArgOperand(i)))
        reads_constant_memory = true;

      bool init_safe = !is_origin_overwritten(obj, read);
      // The callee reads through this argument only with tagged loads
      // (calleeReadTags): writes after this function returns whose tags
      // cannot alias any of them, such as a status code its caller stores,
      // cannot change what it read.
      if (!init_safe && callsite_op->getArgOperand(i)->getType()->isPointerTy())
        if (auto readTags = calleeReadTags(callsite_op, i)) {
          init_safe = true;
          for (auto tag : *readTags)
            if (is_origin_overwritten(obj, read, tag)) {
              init_safe = false;
              break;
            }
        }
      if (!init_safe) {
        if (!TR.anyPointer(obj))
          init_safe = true;
      }
      if (!init_safe && !isa<UndefValue>(obj) && !isa<ConstantInt>(obj) &&
          !isa<Function>(obj)) {
        EmitWarning("UncacheableOrigin", *callsite_op, "Callsite ",
                    *callsite_op, " arg ", i, " ",
                    *callsite_op->getArgOperand(i), " uncacheable from origin ",
                    *obj);
      }
      args_safe.push_back(init_safe);
    }

    CallOverwriteInfo info;
    info.disjointViews = callDisjointViews(callsite_op);
    info.subsequentWrites = info.unclassifiedWrites =
        subsequent_calls_may_write;
    info.customUnclassifiedWrites = subsequent_writes_differentiable_pointers
                                        ? SubsequentWriteDifferentiable
                                        : subsequent_calls_may_write;
    info.subsequentWriteTags = subsequent_write_tags;
    info.constantOriginArgs.assign(args_const_origin.begin(),
                                   args_const_origin.end());
    const bool custom = customCallHandlers.count(funcName) != 0;
    // Whether every write after the call goes only through differentiable
    // pointers (SubsequentWritesDifferentiablePointers), followed only for a
    // callee that may call a custom rule.
    const bool followDifferentiablePointers =
        !custom && staticActivity() && mayCallCustomRule(Fn);
    bool differentiablePointersOnly =
        followDifferentiablePointers &&
        (!subsequent_calls_may_write ||
         subsequent_writes_differentiable_pointers);

    // Second, we check for memory modifications that can occur in the
    // continuation of the
    //   callee inside the parent function.
    allCallsAndWritesAfter(callsite_op, [&](Instruction *inst2) {
      if (auto II = dyn_cast<IntrinsicInst>(inst2)) {
        if (II->getIntrinsicID() == Intrinsic::assume)
          return false;
#if LLVM_VERSION_MAJOR >= 13
        if (II->getIntrinsicID() == Intrinsic::experimental_noalias_scope_decl)
          return false;
#endif
      }
      // Don't consider modref from malloc/free as a need to cache
      if (auto obj_op = dyn_cast<CallInst>(inst2)) {
        StringRef sfuncName = getFuncNameFromCall(obj_op);

        if (isMemFreeLibMFunction(sfuncName)) {
          return false;
        }

        if (isDebugFunction(obj_op->getCalledFunction()))
          return false;

        if (isCertainPrint(sfuncName) || isAllocationFunction(sfuncName, TLI) ||
            isDeallocationFunction(sfuncName, TLI) ||
            isRustNoAllocShimFunction(sfuncName)) {
          return false;
        }

        if (sfuncName == "__kmpc_for_static_fini") {
          return false;
        }

        if (auto iasm = dyn_cast<InlineAsm>(obj_op->getCalledOperand())) {
          if (StringRef(iasm->getAsmString()).contains("exit"))
            return false;
        }
      }

      if (unnecessaryBlocks.count(inst2->getParent()))
        return false;

      if (!inst2->mayWriteToMemory())
        return false;

      // Memory only the callee's own runtime can access, such as what
      // julia.write_barrier records, is not memory the call read.
      if (auto CB = dyn_cast<CallBase>(inst2))
        if (CB->onlyAccessesInaccessibleMemory())
          return false;

      // A call that writes no memory which existed before it, except on paths
      // that throw, cannot overwrite what the callee read. writesToMemoryReadBy
      // makes the same exception for a load in this function. The local
      // variant also allows writes through sret-like arguments, which name
      // existing memory; such a call is handled below like any other write.
      if (auto CB = dyn_cast<CallBase>(inst2))
        if (isReadOnlyOrThrow(CB) ||
            (isLocalReadOnlyOrThrow(CB) && !hasSretLikeArgument(CB)) ||
            writesOnlyStorageOfNewArguments(CB, callsite_op))
          return false;

      if (writesToNewOwnedStorage(inst2, callsite_op) ||
          rewritesUnchangedSlotValue(inst2, callsite_op))
        return false;

      uint8_t kind = subsequentWriteKind(inst2);
      // A write of differentiable data alone cannot overwrite what the callee
      // reads from memory reached from a constant argument, directly or
      // through pointers it loads. Classifying it runs activity analysis on a
      // later call's callee, so only do so where the callee reads such memory.
      if (kind == SubsequentWriteAny && reads_constant_memory &&
          writesOnlyDifferentiableData(inst2))
        kind = SubsequentWriteDifferentiable;
      // A store of a number with a TBAA tag overwrites only what the callee
      // reads with a tag that may alias it (SubsequentWriteTBAA).
      MDNode *tag = nullptr;
      if (kind == SubsequentWriteAny && (tag = subsequentWriteTag(inst2)))
        kind = SubsequentWriteTBAA;

      // A call that writes, of memory that existed before it, only memory of
      // its pointer operands argWrites (writesOnlyArgumentMemory).
      SmallVector<Value *, 2> argWrites;
      const bool argMemoryOnly =
          isa<CallBase>(inst2) &&
          writesOnlyArgumentMemory(cast<CallBase>(inst2), argWrites);

      // A write to uncaptured local memory is not an unknown write: the callee
      // can only reach that memory through an argument, which is marked
      // overwritten below. An unknown write adds its kind: after stores of
      // pointers only, the callee may keep numbers it reads.
      bool localWrite = writesOnlyUncapturedLocalOrNoaliasArgMemory(
          inst2, TLI, captureCache());
      if (!localWrite && argMemoryOnly) {
        localWrite = true;
        for (auto arg : argWrites)
          for (auto obj : getBaseObjects(arg))
            if (!isUncapturedLocalOrNoaliasArgMemory(obj, TLI,
                                                     captureCache())) {
              localWrite = false;
              break;
            }
      }
      if (!localWrite) {
        if (differentiablePointersOnly &&
            kind != SubsequentWriteDifferentiable &&
            !writesOnlyDifferentiableData(inst2))
          differentiablePointersOnly = false;
        uint8_t next = addSubsequentWrite(info.subsequentWrites, kind);
        const MDNode *nextTags = info.subsequentWriteTags;
        if (kind == SubsequentWriteTBAA && !(next & SubsequentWriteAny)) {
          nextTags = addSubsequentWriteTag(nextTags, tag);
          if (!nextTags)
            next = SubsequentWriteAny;
        }
        if (next & SubsequentWriteAny)
          nextTags = nullptr;
        if (next != info.subsequentWrites &&
            !(info.subsequentWrites & SubsequentWriteAny))
          emitUnknownWrite(callsite_op, inst2);
        info.subsequentWrites = next;
        info.subsequentWriteTags = nextTags;
        if (custom) {
          // A custom rule may read memory of constant origin through a
          // pointer it loads from an operand that activity analysis holds
          // active, such as a constant matrix inline in a tuple beside active
          // arrays, which its front end can prove constant. So a write only
          // through differentiable pointers is reported to the front end as
          // SubsequentWriteDifferentiable even where the callee reads no
          // operand activity analysis holds constant (reads_constant_memory),
          // which the caching decisions here do not see.
          uint8_t customKind = kind;
          if (customKind != SubsequentWriteDifferentiable &&
              writesOnlyDifferentiableData(inst2))
            customKind = SubsequentWriteDifferentiable;
          if (isa<StoreInst>(inst2)) {
            info.stores.emplace_back(inst2);
            info.storeKinds.push_back(customKind);
          } else
            info.customUnclassifiedWrites =
                addSubsequentWrite(info.customUnclassifiedWrites, customKind);
        }
        if (!custom || !isa<StoreInst>(inst2))
          info.unclassifiedWrites =
              addSubsequentWrite(info.unclassifiedWrites, kind);
      }
      const bool writesCreatedObject = writesOnlyCreatedObject(inst2);
      for (unsigned i = 0; i < args.size(); ++i) {
        if (!args_safe[i])
          continue;

        // Any use of an arg from a rematerializable allocation
        // is definitionally reloadable in sub.
        if (rematerializableAllocations.count(objs[i]))
          continue;

        if (!TR.anyPointer(args[i]))
          continue;

        // A store of a pointer does not overwrite memory that holds no
        // pointers (see SubsequentWritePointers).
        if (kind == SubsequentWritePointers && args_no_pointers[i])
          continue;

        // A write of differentiable data alone does not overwrite memory
        // reached from a constant argument (see SubsequentWriteDifferentiable).
        if (kind == SubsequentWriteDifferentiable && args_const_origin[i]) {
          reliesOnDisjointConstantArguments();
          continue;
        }

        // A store whose access tag cannot alias any tag the callee reads
        // through this argument with (calleeReadTags) cannot change what the
        // callee read through it (see SubsequentWriteTBAA).
        if (kind == SubsequentWriteTBAA &&
            callsite_op->getArgOperand(i)->getType()->isPointerTy())
          if (auto readTags = calleeReadTags(callsite_op, i)) {
            bool mayAlias = false;
            for (auto readTag : *readTags)
              if (tbaaTagsMayAlias(readTag, tag,
                                   callsite_op->getArgOperand(i))) {
                mayAlias = true;
                break;
              }
            if (!mayAlias)
              continue;
          }

        if (!callsite_op->getArgOperand(i)->getType()->isPointerTy() ||
            ((!writesCreatedObject || !isReceivedPointer(objs[i])) &&
             writesToMemoryReadBy(
                 AA, TLI, MemoryLocation::getForArgument(callsite_op, i, TLI),
                 inst2) &&
             (!argMemoryOnly ||
              mayAliasAnyObject(callsite_op->getArgOperand(i), argWrites)))) {
          if (!isa<ConstantInt>(callsite_op->getArgOperand(i)) &&
              !isa<UndefValue>(callsite_op->getArgOperand(i)))
            EmitWarning("UncacheableArg", *callsite_op, "Callsite ",
                        *callsite_op, " arg ", i, " ",
                        *callsite_op->getArgOperand(i), " uncacheable due to ",
                        *inst2);
          args_safe[i] = false;
        }
      }
      return false;
    });

    if (funcName == "__kmpc_fork_call") {
      Value *op = callsite_op->getArgOperand(2);
      Function *task = nullptr;
      while (!(task = dyn_cast<Function>(op))) {
        if (auto castinst = dyn_cast<ConstantExpr>(op))
          if (castinst->isCast()) {
            op = castinst->getOperand(0);
            continue;
          }
        if (auto CI = dyn_cast<CastInst>(op)) {
          op = CI->getOperand(0);
          continue;
        }
        llvm::errs() << "op: " << *op << "\n";
        assert(0 && "unknown fork call arg");
      }

      // Global.tid is cacheable
      info.overwrittenArgs.push_back(false);

      // Bound.tid is cacheable
      info.overwrittenArgs.push_back(false);

      // Ignore first three arguments of fork call
      for (unsigned i = 3; i < args.size(); ++i) {
        info.overwrittenArgs.push_back(!args_safe[i]);
      }
    } else {
      for (unsigned i = 0; i < args.size(); ++i) {
        info.overwrittenArgs.push_back(!args_safe[i]);
      }
    }

    // A slot of this function that holds only pointers of constant origin, such
    // as the inline roots Julia 1.12 passes beside an immutable argument,
    // reaches only memory of constant origin when nothing writes its own bytes
    // after the call either (slotHoldsOnlyConstantOrigin). This does not
    // change which writes mark an argument overwritten above.
    for (unsigned i = 0; i < args.size(); ++i)
      if (!info.constantOriginArgs[i] && args_safe[i] &&
          args[i]->getType()->isPointerTy() &&
          slotHoldsOnlyConstantOrigin(objs[i]))
        info.constantOriginArgs[i] = true;
    // Where it does not, single fields of such a slot may still be.
    info.constantOriginFields.assign(args.size(), 0);
    bool anyConstantOriginField = false;
    for (unsigned i = 0; i < args.size(); ++i)
      if (!info.constantOriginArgs[i] && args[i]->getType()->isPointerTy() &&
          (info.constantOriginFields[i] =
               slotFieldsOfConstantOrigin(callsite_op, i)))
        anyConstantOriginField = true;
    if (!anyConstantOriginField)
      info.constantOriginFields.clear();

    if (differentiablePointersOnly && info.subsequentWrites)
      info.subsequentWrites |= SubsequentWritesDifferentiablePointers;
    return info;
  }

  // Whether F, or a function it calls directly, calls a custom rule
  // (customCallHandlers). Only decides where
  // SubsequentWritesDifferentiablePointers is followed: a function on a call
  // cycle may be found not to, which only leaves the property unset.
  std::map<Function *, bool> callsCustomRule;
  bool mayCallCustomRule(Function *F) {
    auto found = callsCustomRule.find(F);
    if (found != callsCustomRule.end())
      return found->second;
    callsCustomRule[F] = false;
    bool result = false;
    for (auto &BB : *F) {
      for (auto &I : BB) {
        auto CB = dyn_cast<CallBase>(&I);
        if (!CB || isa<IntrinsicInst>(CB))
          continue;
        if (customCallHandlers.count(getFuncNameFromCall(CB))) {
          result = true;
          break;
        }
        auto G = CB->getCalledFunction();
        if (G && !G->empty() && mayCallCustomRule(G)) {
          result = true;
          break;
        }
      }
      if (result)
        break;
    }
    return callsCustomRule[F] = result;
  }

  // Given a function and the arguments passed to it by its caller that are
  // uncacheable (_overwritten_args) compute
  //   the set of uncacheable arguments for each callsite inside the function. A
  //   pointer argument is uncacheable at a callsite if the memory pointed to
  //   might be modified after that callsite.
  CallOverwriteMap compute_overwritten_args_for_callsites() {
    CallOverwriteMap overwritten_args_map;

    for (auto &B : *oldFunc) {
      if (unnecessaryBlocks.count(&B))
        continue;
      for (auto &inst : B) {
        if (auto op = dyn_cast<CallInst>(&inst)) {

          // We do not need uncacheable args for intrinsic functions. So skip
          // such callsites.
          if (auto II = dyn_cast<IntrinsicInst>(&inst)) {
            if (!startsWith(II->getCalledFunction()->getName(), "llvm.julia"))
              continue;
          }

          // For all other calls, we compute the uncacheable args for this
          // callsite.
          overwritten_args_map.emplace(
              op, compute_overwritten_args_for_one_callsite(op));
        }
      }
    }
    return overwritten_args_map;
  }
};

void calculateUnusedValuesInFunction(
    Function &func, llvm::SmallPtrSetImpl<const Value *> &unnecessaryValues,
    llvm::SmallPtrSetImpl<const Instruction *> &unnecessaryInstructions,
    bool returnValue, DerivativeMode mode, GradientUtils *gutils,
    TargetLibraryInfo &TLI, ArrayRef<DIFFE_TYPE> constant_args,
    const llvm::SmallPtrSetImpl<BasicBlock *> &oldUnreachable) {
  std::map<UsageKey, bool> CacheResults =
      gutils->populateSeenFromKnownRecompute();
  std::map<UsageKey, bool> PrimalSeen;
  // The passes consuming the tape read cached values from it, so the values
  // those were computed from are not needed for them.
  if (mode == DerivativeMode::ReverseModeGradient ||
      mode == DerivativeMode::ForwardModeSplit) {
    PrimalSeen = CacheResults;
  }

  auto minCutMode = (mode == DerivativeMode::ReverseModePrimal)
                        ? DerivativeMode::ReverseModeGradient
                        : mode;

  for (const auto &pair : gutils->allocationsWithGuaranteedFree) {
    if (pair.second.size() == 0)
      continue;

    bool primalNeededInReverse =
        DifferentialUseAnalysis::is_value_needed_in_reverse<QueryType::Primal>(
            gutils, pair.first, minCutMode, CacheResults, oldUnreachable);

    // If rematerializing a split or loop-level allocation, the primal
    // allocation is not needed in the reverse.
    if (gutils->needsCacheWholeAllocation(pair.first)) {
      primalNeededInReverse = true;
    } else if (primalNeededInReverse) {
      auto found = gutils->rematerializableAllocations.find(
          const_cast<CallInst *>(pair.first));
      if (found != gutils->rematerializableAllocations.end()) {
        if (mode != DerivativeMode::ReverseModeCombined)
          primalNeededInReverse = false;
        else if (auto inst = dyn_cast<Instruction>(pair.first))
          if (found->second.LI &&
              found->second.LI->contains(inst->getParent())) {
            primalNeededInReverse = false;
          }
      }
    }

    for (auto freeCall : pair.second) {
      if (!primalNeededInReverse)
        gutils->forwardDeallocations.insert(freeCall);
      else
        gutils->postDominatingFrees.insert(freeCall);
    }
  }
  // Consider allocations which are being rematerialized, but do not
  // have a guaranteed free.
  for (const auto &rmat : gutils->rematerializableAllocations) {
    if (isa<CallInst>(rmat.first) &&
        gutils->allocationsWithGuaranteedFree.count(cast<CallInst>(rmat.first)))
      continue;
    if (rmat.second.frees.size() == 0)
      continue;

    bool primalNeededInReverse =
        DifferentialUseAnalysis::is_value_needed_in_reverse<QueryType::Primal>(
            gutils, rmat.first, minCutMode, CacheResults, oldUnreachable);
    // If rematerializing a split or loop-level allocation, the primal
    // allocation is not needed in the reverse.
    if (gutils->needsCacheWholeAllocation(rmat.first)) {
      primalNeededInReverse = true;
    } else if (primalNeededInReverse) {
      if (mode != DerivativeMode::ReverseModeCombined)
        primalNeededInReverse = false;
      else if (auto inst = dyn_cast<Instruction>(rmat.first))
        if (rmat.second.LI && rmat.second.LI->contains(inst->getParent())) {
          primalNeededInReverse = false;
        }
    }

    for (auto freeCall : rmat.second.frees) {
      if (!primalNeededInReverse)
        gutils->forwardDeallocations.insert(cast<CallInst>(freeCall));
    }
  }

  std::function<bool(const llvm::Value *)> isNoNeed = [&](const llvm::Value
                                                              *v) {
    auto Obj = getBaseObject(v);
    if (Obj != v)
      return isNoNeed(Obj);
    if (auto C = dyn_cast<LoadInst>(v))
      return isNoNeed(C->getOperand(0));
    else if (auto arg = dyn_cast<Argument>(v)) {
      auto act = constant_args[arg->getArgNo()];
      if (act == DIFFE_TYPE::DUP_NONEED) {
        return true;
      }
    } else if (isa<AllocaInst>(v) || isAllocationCall(v, TLI)) {
      if (!gutils->isConstantValue(const_cast<Value *>(v))) {
        std::set<const Value *> done;
        std::deque<const Value *> todo = {v};
        bool legal = true;
        while (todo.size()) {
          const Value *cur = todo.back();
          todo.pop_back();
          if (done.count(cur))
            continue;
          done.insert(cur);

          if (unnecessaryValues.count(cur))
            continue;

          for (auto u : cur->users()) {
            if (auto SI = dyn_cast<StoreInst>(u)) {
              if (SI->getValueOperand() != cur) {
                continue;
              }
            }
            if (auto I = dyn_cast<Instruction>(u)) {
              if (unnecessaryInstructions.count(I)) {
                if (!DifferentialUseAnalysis::is_use_directly_needed_in_reverse(
                        gutils, cur, mode, I, oldUnreachable,
                        QueryType::Primal)) {
                  continue;
                }
              }
              if (isDeallocationCall(I, TLI)) {
                continue;
              }
            }
            if (auto II = dyn_cast<IntrinsicInst>(u);
                II && isIntelSubscriptIntrinsic(*II)) {
              todo.push_back(&*u);
              continue;
            } else if (auto CI = dyn_cast<CallInst>(u)) {
              if (isJuliaWriteBarrier(getFuncNameFromCall(CI))) {
                continue;
              }
              bool writeOnlyNoCapture = true;
              if (shouldDisableNoWrite(CI)) {
                writeOnlyNoCapture = false;
              }
              for (size_t i = 0; i < CI->arg_size(); i++) {
                if (cur == CI->getArgOperand(i)) {
                  if (!isNoCapture(CI, i)) {
                    writeOnlyNoCapture = false;
                    break;
                  }
                  if (!isWriteOnly(CI, i) ||
                      gutils->Logic.PPC.RuleArgs.usesPrimal(*CI, i)) {
                    writeOnlyNoCapture = false;
                    break;
                  }
                  if (mayWriteToUntracedAddress(CI, i)) {
                    writeOnlyNoCapture = false;
                    break;
                  }
                }
              }
              // Don't need the primal argument if it is write only and
              // not captured
              if (writeOnlyNoCapture) {
                continue;
              }
            }
            if (isa<CastInst>(u) || isa<GetElementPtrInst>(u) ||
                isa<PHINode>(u)) {
              todo.push_back(&*u);
              continue;
            } else {
              legal = false;
              break;
            }
          }
        }
        if (legal) {
          return true;
        }
      }
    } else if (auto II = dyn_cast<IntrinsicInst>(v);
               II && isIntelSubscriptIntrinsic(*II)) {
      unsigned int ptrArgIdx = 3;
      return isNoNeed(II->getOperand(ptrArgIdx));
    }
    return false;
  };

  // The augmented forward pass hands an augmented call the primal of every
  // argument, also of one that the callee's reverse pass never reads
  // (callIgnoresPrimalInReverse). That argument is then not needed in the
  // reverse pass, so it is not taped, but the forward pass must still compute
  // it, even where the call itself has no side effect and its result is unused:
  // the call is augmented all the same (shouldAugmentCall).
  auto passedToAugmentedCall = [&](const Value *val) {
    if (mode != DerivativeMode::ReverseModePrimal)
      return false;
    for (const Use &U : val->uses()) {
      auto CI = dyn_cast<CallInst>(U.getUser());
      if (!CI || !CI->isArgOperand(&U))
        continue;
      if (oldUnreachable.count(CI->getParent()))
        continue;
      if (DifferentialUseAnalysis::callIgnoresPrimalInReverse(
              gutils, *CI, CI->getArgOperandNo(&U)))
        return true;
    }
    return false;
  };

  calculateUnusedValues(
      func, unnecessaryValues, unnecessaryInstructions, returnValue,
      [&](const Value *val) {
        bool ivn = DifferentialUseAnalysis::is_value_needed_in_reverse<
            QueryType::Primal>(gutils, val, mode, PrimalSeen, oldUnreachable);
        return ivn || passedToAugmentedCall(val);
      },
      [&](const Instruction *inst) {
        if (auto II = dyn_cast<IntrinsicInst>(inst)) {
          if (II->getCalledFunction()->getName() ==
                  "llvm.enzyme.lifetime_start" ||
              II->getCalledFunction()->getName() ==
                  "llvm.enzyme.lifetime_end") {
            return UseReq::Cached;
          }
          if (II->getIntrinsicID() == Intrinsic::lifetime_start ||
              II->getIntrinsicID() == Intrinsic::lifetime_end ||
              II->getIntrinsicID() == Intrinsic::stacksave ||
              II->getIntrinsicID() == Intrinsic::stackrestore) {
            return UseReq::Cached;
          }
        }

        if (mode == DerivativeMode::ReverseModeGradient &&
            gutils->knownRecomputeHeuristic.find(inst) !=
                gutils->knownRecomputeHeuristic.end()) {
          if (!gutils->knownRecomputeHeuristic[inst]) {
            return UseReq::Cached;
          }
        }

        if (llvm::isa<llvm::ReturnInst>(inst) && returnValue) {
          return UseReq::Need;
        }
        if (isAnyBranch(inst) || llvm::isa<llvm::SwitchInst>(inst)) {
          size_t num = 0;
          for (auto suc : successors(inst->getParent())) {
            if (!oldUnreachable.count(suc)) {
              num++;
            }
          }
          if (mode != DerivativeMode::ReverseModeGradient ||
              (num > 1 && !gutils->isReplayedOnceLatch(inst, mode))) {
            return UseReq::Need;
          }
        }

        // We still need this value if used as increment/induction variable for
        // a loop
        // TODO this really should be more simply replaced by doing the loop
        // normalization on the original code as preprocessing

        // Below we specifically check if the instructions or any of its
        // newly-generated (e.g. not in original function) uses are used in the
        // loop calculation
        auto NewI = gutils->getNewFromOriginal(inst);
        std::set<Instruction *> todo = {NewI};
        {
          std::deque<Instruction *> toAnalyze;
          // Here we get the uses of inst from the original function
          std::set<Instruction *> UsesFromOrig;
          for (auto u : inst->users()) {
            if (auto I = dyn_cast<Instruction>(u)) {
              UsesFromOrig.insert(gutils->getNewFromOriginal(I));
            }
          }
          // We only analyze uses that were not available in the original
          // function
          for (auto u : NewI->users()) {
            if (auto I = dyn_cast<Instruction>(u)) {
              if (UsesFromOrig.count(I) == 0)
                toAnalyze.push_back(I);
            }
          }

          while (toAnalyze.size()) {
            auto Next = toAnalyze.front();
            toAnalyze.pop_front();
            if (todo.count(Next))
              continue;
            todo.insert(Next);
            for (auto u : Next->users()) {
              if (auto I = dyn_cast<Instruction>(u)) {
                toAnalyze.push_back(I);
              }
            }
          }
        }

        for (auto I : todo) {
          if (gutils->isInstructionUsedInLoopInduction(*I)) {
            return UseReq::Need;
          }
        }

        bool mayWriteToMemory = inst->mayWriteToMemory();
        bool mayThrow = inst->mayThrow();
        if (unnecessaryValues.count(inst) && isAllocationCall(inst, TLI))
          return UseReq::Recur;

        if (auto obj_op = dyn_cast<CallInst>(inst)) {
          StringRef funcName = getFuncNameFromCall(obj_op);
          if (isDeallocationFunction(funcName, TLI)) {
            if (unnecessaryValues.count(obj_op->getArgOperand(0))) {
              return UseReq::Recur;
            }

            if (mode == DerivativeMode::ForwardMode ||
                mode == DerivativeMode::ForwardModeError ||
                mode == DerivativeMode::ForwardModeSplit ||
                ((mode == DerivativeMode::ReverseModePrimal ||
                  mode == DerivativeMode::ReverseModeCombined) &&
                 gutils->forwardDeallocations.count(obj_op)))
              return UseReq::Need;
            return UseReq::Recur;
          }
          if (hasMetadata(obj_op, "enzyme_zerostack")) {
            if (unnecessaryValues.count(
                    getBaseObject(obj_op->getArgOperand(0)))) {
              return UseReq::Recur;
            }
          }
          Intrinsic::ID ID = Intrinsic::not_intrinsic;
          if (isMemFreeLibMFunction(funcName, &ID)) {
            mayWriteToMemory = false;
            // Assume MemFreeLibMFunction is no throw if empty
            if (auto Fn = getFunctionFromCall(obj_op)) {
              if (Fn->empty()) {
                mayThrow = false;
              }
            }
          } else if (isReadOnly(obj_op)) {
            mayWriteToMemory = false;
          }
          if (funcName == "memset" || funcName == "memset_pattern16" ||
              funcName == "memcpy" || funcName == "memmove") {
            if (isNoNeed(obj_op->getArgOperand(0)))
              return UseReq::Recur;
          }
#if LLVM_VERSION_MAJOR >= 20
          if (ID == Intrinsic::experimental_memset_pattern) {
            if (isNoNeed(obj_op->getArgOperand(0)))
              return UseReq::Recur;
          }
#endif
        }

        if (auto si = dyn_cast<StoreInst>(inst)) {
          bool nnop = isNoNeed(si->getPointerOperand());
          if (isa<UndefValue>(si->getValueOperand()))
            return UseReq::Recur;
          if (nnop)
            return UseReq::Recur;
        }

        if (auto msi = dyn_cast<MemSetInst>(inst)) {
          if (isNoNeed(msi->getArgOperand(0)))
            return UseReq::Recur;
        }

        if (auto mti = dyn_cast<MemTransferInst>(inst)) {
          if (isNoNeed(mti->getArgOperand(0)))
            return UseReq::Recur;

          auto at = getBaseObject(mti->getArgOperand(1));

          bool newMemory = false;
          if (isa<AllocaInst>(at))
            newMemory = true;
          else if (isAllocationCall(at, TLI))
            newMemory = true;
          if (newMemory) {
            bool foundStore = false;
            allInstructionsBetween(
                *gutils->OrigLI, cast<Instruction>(at),
                const_cast<MemTransferInst *>(mti),
                [&](Instruction *I) -> bool {
                  if (!I->mayWriteToMemory())
                    return /*earlyBreak*/ false;
                  if (unnecessaryInstructions.count(I))
                    return /*earlyBreak*/ false;
                  if (auto CI = dyn_cast<CallInst>(I)) {
                    if (isReadOnly(CI))
                      return /*earlyBreak*/ false;
                  }

                  if (writesToMemoryReadBy(
                          &gutils->TR, *gutils->OrigAA, TLI,
                          /*maybeReader*/ const_cast<MemTransferInst *>(mti),
                          /*maybeWriter*/ I)) {
                    foundStore = true;
                    return /*earlyBreak*/ true;
                  }
                  return /*earlyBreak*/ false;
                });
            if (!foundStore) {
              return UseReq::Recur;
            }
          }
        }
        if ((mode == DerivativeMode::ReverseModePrimal ||
             mode == DerivativeMode::ReverseModeCombined ||
             mode == DerivativeMode::ForwardMode ||
             mode == DerivativeMode::ForwardModeError) &&
            (mayWriteToMemory || mayThrow)) {
          return UseReq::Need;
        }
        // Don't erase any store that needs to be preserved for a
        // rematerialization. However, if not used in a rematerialization, the
        // store should be eliminated in the reverse pass
        if (mode == DerivativeMode::ReverseModeGradient ||
            mode == DerivativeMode::ForwardModeSplit) {
          auto CI = dyn_cast<CallInst>(const_cast<Instruction *>(inst));
          const Function *CF = CI ? getFunctionFromCall(CI) : nullptr;
          StringRef funcName = CF ? CF->getName() : "";
          if (isa<MemTransferInst>(inst) || isa<StoreInst>(inst) ||
              isa<MemSetInst>(inst) || isJuliaWriteBarrier(funcName)) {
            for (const auto &pair : gutils->rematerializableAllocations) {
              if (pair.second.stores.count(inst)) {
                if (DifferentialUseAnalysis::is_value_needed_in_reverse<
                        QueryType::Primal>(gutils, pair.first, mode, PrimalSeen,
                                           oldUnreachable)) {
                  return UseReq::Need;
                }
              }
            }
            return UseReq::Recur;
          }
        }

        bool ivn = DifferentialUseAnalysis::is_value_needed_in_reverse<
            QueryType::Primal>(gutils, inst, mode, PrimalSeen, oldUnreachable);
        if (ivn || passedToAugmentedCall(inst)) {
          return UseReq::Need;
        }
        return UseReq::Recur;
      },
      [&](const Instruction *inst, const Value *val) {
        if (isNoNeed(val)) {
          if (auto SI = dyn_cast<StoreInst>(inst))
            if (SI->getPointerOperand() == val)
              return false;

          if (auto CI = dyn_cast<CallInst>(inst)) {
            if (isDeallocationCall(CI, TLI)) {
              if (CI->getArgOperand(0) == val)
                return false;
            }

            // An intrinsic that is kept, such as a masked store, is the
            // original one and still writes to its argument.
            bool writeOnlyNoCapture = !isa<IntrinsicInst>(CI);
            if (shouldDisableNoWrite(CI)) {
              writeOnlyNoCapture = false;
            }
            for (size_t i = 0; i < CI->arg_size(); i++) {
              if (val == CI->getArgOperand(i)) {
                if (!isNoCapture(CI, i)) {
                  writeOnlyNoCapture = false;
                  break;
                }
                if (!isWriteOnly(CI, i) ||
                    gutils->Logic.PPC.RuleArgs.usesPrimal(*CI, i)) {
                  writeOnlyNoCapture = false;
                  break;
                }
                if (mayWriteToUntracedAddress(CI, i)) {
                  writeOnlyNoCapture = false;
                  break;
                }
              }
            }
            // Don't need the primal argument if it is write only and not
            // captured: the differentiated call takes undef for it. An
            // inactive call stays with its own arguments, except for the one
            // that zeroes a stack slot moved to the heap: it is erased with
            // the slot (see above), so it must not keep the slot itself.
            if (writeOnlyNoCapture &&
                (hasMetadata(CI, "enzyme_zerostack") ||
                 !DifferentialUseAnalysis::callShouldNotUseDerivative(
                     gutils, *const_cast<CallInst *>(CI), QueryType::Primal,
                     nullptr))) {
              return false;
            }
          }
        }
        return true;
      });
  if (EnzymePrintUnnecessary) {
    llvm::errs() << " val use analysis of " << func.getName()
                 << ": mode=" << to_string(mode) << "\n";
    for (auto &BB : func)
      for (auto &I : BB) {
        bool ivn = DifferentialUseAnalysis::is_value_needed_in_reverse<
            QueryType::Primal>(gutils, &I, mode, PrimalSeen, oldUnreachable);
        bool isn = DifferentialUseAnalysis::is_value_needed_in_reverse<
            QueryType::Shadow>(gutils, &I, mode, PrimalSeen, oldUnreachable);
        llvm::errs() << I << " ivn=" << (int)ivn << " isn: " << (int)isn;
        auto found = gutils->knownRecomputeHeuristic.find(&I);
        if (found != gutils->knownRecomputeHeuristic.end()) {
          llvm::errs() << " krc=" << (int)found->second;
        }
        if (gutils->allocationsToBeRematerialized.count(&I)) {
          llvm::errs() << " allocR";
        }
        llvm::errs() << "\n";
      }
    llvm::errs() << "unnecessaryValues of " << func.getName()
                 << ": mode=" << to_string(mode) << "\n";
    for (auto a : unnecessaryValues) {
      bool ivn = DifferentialUseAnalysis::is_value_needed_in_reverse<
          QueryType::Primal>(gutils, a, mode, PrimalSeen, oldUnreachable);
      bool isn = DifferentialUseAnalysis::is_value_needed_in_reverse<
          QueryType::Shadow>(gutils, a, mode, PrimalSeen, oldUnreachable);
      llvm::errs() << *a << " ivn=" << (int)ivn << " isn: " << (int)isn;
      auto found = gutils->knownRecomputeHeuristic.find(a);
      if (found != gutils->knownRecomputeHeuristic.end()) {
        llvm::errs() << " krc=" << (int)found->second;
      }
      if (gutils->allocationsToBeRematerialized.count(a)) {
        llvm::errs() << " allocR";
      }
      llvm::errs() << "\n";
    }
    llvm::errs() << "unnecessaryInstructions " << func.getName() << ":\n";
    for (auto a : unnecessaryInstructions) {
      llvm::errs() << *a << "\n";
    }
  }
}

void calculateUnusedStoresInFunction(
    Function &func,
    llvm::SmallPtrSetImpl<const Instruction *> &unnecessaryStores,
    const llvm::SmallPtrSetImpl<const Instruction *> &unnecessaryInstructions,
    GradientUtils *gutils, TargetLibraryInfo &TLI) {
  calculateUnusedStores(func, unnecessaryStores, [&](const Instruction *inst) {
    if (auto si = dyn_cast<StoreInst>(inst)) {
      if (isa<UndefValue>(si->getValueOperand()))
        return false;
    }

    if (auto mti = dyn_cast<MemTransferInst>(inst)) {
      auto at = getBaseObject(mti->getArgOperand(1));
      bool newMemory = false;
      if (isa<AllocaInst>(at))
        newMemory = true;
      else if (isAllocationCall(at, TLI))
        newMemory = true;
      if (newMemory) {
        bool foundStore = false;
        allInstructionsBetween(
            *gutils->OrigLI, cast<Instruction>(at),
            const_cast<MemTransferInst *>(mti), [&](Instruction *I) -> bool {
              if (!I->mayWriteToMemory())
                return /*earlyBreak*/ false;
              if (unnecessaryStores.count(I))
                return /*earlyBreak*/ false;

              // if (I == &MTI) return;
              if (writesToMemoryReadBy(
                      &gutils->TR, *gutils->OrigAA, TLI,
                      /*maybeReader*/ const_cast<MemTransferInst *>(mti),
                      /*maybeWriter*/ I)) {
                foundStore = true;
                return /*earlyBreak*/ true;
              }
              return /*earlyBreak*/ false;
            });
        if (!foundStore) {
          // performing a memcpy out of unitialized memory
          return false;
        }
      }
    }

    return true;
  });
}

std::string to_string(Function &F, const std::vector<bool> &us) {
  std::string s = "{";
  auto arg = F.arg_begin();
  for (auto y : us) {
    s += arg->getName().str() + "@" + F.getName().str() + ":" +
         std::to_string(y) + ",";
    arg++;
  }
  return s + "}";
}

//! assuming not top level
std::pair<SmallVector<Type *, 4>, SmallVector<Type *, 4>>
getDefaultFunctionTypeForAugmentation(FunctionType *called, bool returnUsed,
                                      DIFFE_TYPE retType,
                                      ArrayRef<DIFFE_TYPE> tys,
                                      unsigned width) {
  SmallVector<Type *, 4> args;
  SmallVector<Type *, 4> outs;
  for (auto &&[argType, ty] : llvm::zip(called->params(), tys)) {
    args.push_back(argType);

    if (ty == DIFFE_TYPE::DUP_ARG || ty == DIFFE_TYPE::DUP_NONEED) {
      args.push_back(GradientUtils::getShadowType(argType, width));
    }
  }

  auto ret = called->getReturnType();
  outs.push_back(getInt8PtrTy(called->getContext()));
  if (!ret->isVoidTy() && !ret->isEmptyTy()) {
    if (returnUsed) {
      outs.push_back(ret);
    }
    if (retType == DIFFE_TYPE::DUP_ARG || retType == DIFFE_TYPE::DUP_NONEED) {
      outs.push_back(GradientUtils::getShadowType(ret, width));
    }
  }

  return std::pair<SmallVector<Type *, 4>, SmallVector<Type *, 4>>(args, outs);
}

//! assuming not top level
std::pair<SmallVector<Type *, 4>, SmallVector<Type *, 4>>
getDefaultFunctionTypeForGradient(FunctionType *called, DIFFE_TYPE retType,
                                  ArrayRef<DIFFE_TYPE> tys, unsigned width) {
  SmallVector<Type *, 4> args;
  SmallVector<Type *, 4> outs;

  size_t i = 0;
  for (auto &argType : called->params()) {
    args.push_back(argType);

    switch (tys[i]) {
    case DIFFE_TYPE::CONSTANT:
      break;
    case DIFFE_TYPE::OUT_DIFF:
      outs.push_back(GradientUtils::getShadowType(argType, width));
      break;
    case DIFFE_TYPE::DUP_ARG:
    case DIFFE_TYPE::DUP_NONEED:
      args.push_back(GradientUtils::getShadowType(argType, width));
      break;
    }
    i++;
  }

  auto ret = called->getReturnType();

  if (retType == DIFFE_TYPE::OUT_DIFF) {
    args.push_back(GradientUtils::getShadowType(ret, width));
  }

  return std::pair<SmallVector<Type *, 4>, SmallVector<Type *, 4>>(args, outs);
}

//! assuming not top level
std::pair<SmallVector<Type *, 4>, SmallVector<Type *, 4>>
getDefaultFunctionTypeForGradient(FunctionType *called, DIFFE_TYPE retType,
                                  unsigned width) {
  SmallVector<DIFFE_TYPE, 4> act;
  for (auto &argType : called->params()) {

    if (argType->isFPOrFPVectorTy()) {
      act.push_back(DIFFE_TYPE::OUT_DIFF);
    } else {
      act.push_back(DIFFE_TYPE::DUP_ARG);
    }
  }
  return getDefaultFunctionTypeForGradient(called, retType, act, width);
}

/// Appends the scalar leaves of \p T (floating-point, integer and pointer
/// values, struct fields, array elements and vector lanes), with their byte
/// offsets from \p Base, to \p Leaves. Returns false for a type whose leaves
/// have no byte offset, such as a scalable vector or a vector of i1.
static bool
appendScalarLeaves(const DataLayout &DL, Type *T, uint64_t Base,
                   SmallVectorImpl<std::pair<uint64_t, Type *>> &Leaves) {
  if (auto ST = dyn_cast<StructType>(T)) {
    if (!ST->isSized())
      return false;
    auto SL = DL.getStructLayout(ST);
    for (unsigned i = 0; i < ST->getNumElements(); i++)
      if (!appendScalarLeaves(DL, ST->getElementType(i),
                              Base + (uint64_t)SL->getElementOffset(i),
                              Leaves))
        return false;
    return true;
  }
  if (auto AT = dyn_cast<ArrayType>(T)) {
    uint64_t Stride = (uint64_t)DL.getTypeAllocSize(AT->getElementType());
    for (uint64_t i = 0; i < AT->getNumElements(); i++)
      if (!appendScalarLeaves(DL, AT->getElementType(), Base + i * Stride,
                              Leaves))
        return false;
    return true;
  }
  if (auto VT = dyn_cast<FixedVectorType>(T)) {
    uint64_t Bits = (uint64_t)DL.getTypeSizeInBits(VT->getElementType());
    if (Bits % 8 != 0)
      return false;
    for (unsigned i = 0; i < VT->getNumElements(); i++)
      Leaves.push_back({Base + i * (Bits / 8), VT->getElementType()});
    return true;
  }
  if (T->isFloatingPointTy() || T->isIntegerTy() || T->isPointerTy()) {
    Leaves.push_back({Base, T});
    return true;
  }
  return false;
}

/// Whether a custom reverse pass returning \p Found holds, in memory, the
/// gradients \p Expected laid out as the struct {Expected...}. That is how the
/// C ABIs return such a struct by value: as the struct itself or a struct of
/// other name (AArch64), an array of its fields (PowerPC), vectors of its float
/// fields (x86-64, <2 x float> for two floats), or integers holding its bytes
/// (x86-64 Windows, i64 for two floats; AArch64, [2 x i64] for a double and a
/// float). Each expected value must be a floating-point value of the same type
/// at the same offset in \p Found, or lie inside one integer of \p Found, so
/// that a struct of other floating-point fields (a double where a float is
/// expected) is refused rather than reinterpreted.
static bool customReverseReturnFits(const DataLayout &DL, Type *Found,
                                    ArrayRef<Type *> Expected) {
  if (Found->isVoidTy() || !Found->isSized())
    return false;
  SmallVector<std::pair<uint64_t, Type *>, 4> want, have;
  if (!appendScalarLeaves(DL, StructType::get(Found->getContext(), Expected),
                          0, want))
    return false;
  if (!appendScalarLeaves(DL, Found, 0, have))
    return false;
  // Both lists follow increasing byte offsets. Keep the matching leaf for
  // successive gradients, since one integer can hold several float fields.
  size_t hidx = 0;
  for (auto &W : want) {
    uint64_t WEnd = W.first + (uint64_t)DL.getTypeStoreSize(W.second);
    while (hidx < have.size() &&
           have[hidx].first +
                   (uint64_t)DL.getTypeStoreSize(have[hidx].second) <=
               W.first)
      hidx++;
    if (hidx == have.size())
      return false;
    auto &H = have[hidx];
    uint64_t HEnd = H.first + (uint64_t)DL.getTypeStoreSize(H.second);
    if (H.first > W.first)
      return false;
    if (H.second->isIntegerTy() ? WEnd > HEnd
                              : H.first != W.first || H.second != W.second)
      return false;
  }
  return true;
}

bool customReturnIs(const DataLayout &DL, Type *Found,
                    ArrayRef<Type *> Expected) {
  if (!customReverseReturnFits(DL, Found, Expected))
    return false;
  uint64_t Size =
      DL.getTypeAllocSize(StructType::get(Found->getContext(), Expected));
  SmallVector<std::pair<uint64_t, Type *>, 4> Leaves;
  appendScalarLeaves(DL, Found, 0, Leaves);
  // An integer that holds the last fields can be longer than they are.
  return all_of(Leaves, [&](const auto &Leaf) {
    return Leaf.first + (Leaf.second->isIntegerTy()
                             ? 1
                             : (uint64_t)DL.getTypeStoreSize(Leaf.second)) <=
           Size;
  });
}

Value *reinterpretReturn(IRBuilder<> &B, const DataLayout &DL, Value *V,
                         Type *To) {
  Type *From = V->getType();
  auto AI = B.CreateAlloca((uint64_t)DL.getTypeAllocSize(From) >=
                                   (uint64_t)DL.getTypeAllocSize(To)
                               ? From
                               : To);
  AI->setAlignment(
      std::max(DL.getPrefTypeAlign(From), DL.getPrefTypeAlign(To)));
  unsigned AS = AI->getType()->getPointerAddressSpace();
  B.CreateStore(V, B.CreatePointerCast(AI, getPointerType(From, AS)));
  return B.CreateLoad(To, B.CreatePointerCast(AI, getPointerType(To, AS)));
}

/// How a custom reverse pass takes the tape its custom augmented forward pass
/// returned. Written in C or C++, both passes use one struct type for the tape,
/// and the C ABI returns it in one form and passes it in another, holding the
/// same bytes in memory. x86-64 returns struct { double r[2]; } as
/// { double, double } and passes it as two double parameters (Split), returns
/// struct { double r[3]; } through an sret pointer, which the enzyme_augment
/// path turns into a by-value %struct, and passes it as a byval pointer
/// (Indirect); AArch64 and x86-64 Windows pass a struct too large for registers
/// through a plain pointer to a copy (Indirect). Same: the parameter has the
/// tape's type. Reinterpret: one parameter of another type, read from the
/// tape's bytes. Invalid: the parameters would read bytes the tape does not
/// have.
enum class CustomTapeABI { Same, Reinterpret, Split, Indirect, Invalid };

static CustomTapeABI customTapeABI(const DataLayout &DL, Function *Rev,
                                   unsigned First, Type *Tape) {
  auto FT = Rev->getFunctionType();
  unsigned N = FT->getNumParams() - First;
  if (N == 0 || !Tape->isSized())
    return CustomTapeABI::Invalid;
  uint64_t TapeBytes = (uint64_t)DL.getTypeStoreSize(Tape);
  if (N == 1) {
    Type *P = FT->getParamType(First);
    if (P == Tape)
      return CustomTapeABI::Same;
    if (auto ByVal = Rev->getParamByValType(First))
      return ByVal->isSized() &&
                     (uint64_t)DL.getTypeStoreSize(ByVal) <= TapeBytes
                 ? CustomTapeABI::Indirect
                 : CustomTapeABI::Invalid;
    // A pointer parameter cannot hold an aggregate of another size by value,
    // so the ABI passes it through a pointer to a copy. One of pointer size
    // ({ ptr }, an i64 on x86-64 Windows) keeps being reinterpreted.
    if (P->isPointerTy() && !Tape->isPtrOrPtrVectorTy() &&
        (Tape->isAggregateType() || Tape->isVectorTy()) &&
        TapeBytes != (uint64_t)DL.getTypeStoreSize(P))
      return CustomTapeABI::Indirect;
    return CustomTapeABI::Reinterpret;
  }
  SmallVector<Type *, 4> Ps(FT->param_begin() + First, FT->param_end());
  for (auto P : Ps)
    if (!P->isSized() || !P->isFirstClassType())
      return CustomTapeABI::Invalid;
  auto ST = StructType::get(Tape->getContext(), Ps);
  auto SL = DL.getStructLayout(ST);
  uint64_t End = (uint64_t)SL->getElementOffset(N - 1) +
                 (uint64_t)DL.getTypeStoreSize(Ps.back());
  return End <= TapeBytes ? CustomTapeABI::Split : CustomTapeABI::Invalid;
}

/// Append to \p Args the parameters from \p First on of the custom reverse pass
/// \p Rev that pass \p Tape as \p ABI says, building them with \p B.
static void passCustomTape(IRBuilder<> &B, const DataLayout &DL,
                           CustomTapeABI ABI, Value *Tape, Function *Rev,
                           unsigned First, SmallVectorImpl<Value *> &Args) {
  auto FT = Rev->getFunctionType();
  Type *TapeTy = Tape->getType();
  Type *P = FT->getParamType(First);
  if (ABI == CustomTapeABI::Same) {
    Args.push_back(Tape);
    return;
  }
  if (ABI == CustomTapeABI::Reinterpret && TapeTy->isIntegerTy() &&
      P->isIntegerTy()) {
    Args.push_back(B.CreateZExtOrTrunc(Tape, P));
    return;
  }
  // Every other form reads the tape's bytes from memory. The buffer holds the
  // tape and is aligned for every type read from it.
  Type *Buf = TapeTy;
  Align A = DL.getPrefTypeAlign(TapeTy);
  StructType *ST = nullptr;
  if (ABI == CustomTapeABI::Split) {
    SmallVector<Type *, 4> Ps(FT->param_begin() + First, FT->param_end());
    ST = StructType::get(Tape->getContext(), Ps);
    A = std::max(A, DL.getABITypeAlign(ST));
  } else if (ABI == CustomTapeABI::Indirect) {
    A = std::max(A, Rev->getParamAlign(First).valueOrOne());
    if (auto ByVal = Rev->getParamByValType(First))
      A = std::max(A, DL.getABITypeAlign(ByVal));
  } else {
    A = std::max(A, DL.getABITypeAlign(P));
    if (DL.getTypeAllocSize(P) > DL.getTypeAllocSize(TapeTy))
      Buf = P;
  }
  auto AI = B.CreateAlloca(Buf);
  AI->setAlignment(A);
  B.CreateStore(Tape,
                B.CreatePointerBitCastOrAddrSpaceCast(AI, getUnqual(TapeTy)));
  switch (ABI) {
  case CustomTapeABI::Split: {
    auto SP = B.CreatePointerBitCastOrAddrSpaceCast(AI, getUnqual(ST));
    for (unsigned i = 0; i < ST->getNumElements(); i++)
      Args.push_back(
          B.CreateLoad(ST->getElementType(i), B.CreateStructGEP(ST, SP, i)));
    return;
  }
  case CustomTapeABI::Indirect:
    Args.push_back(B.CreatePointerBitCastOrAddrSpaceCast(AI, P));
    return;
  default:
    Args.push_back(B.CreateLoad(
        P, B.CreatePointerBitCastOrAddrSpaceCast(AI, getUnqual(P))));
    return;
  }
}

bool shouldAugmentCall(CallInst *op, const GradientUtils *gutils) {
  assert(op->getParent()->getParent() == gutils->oldFunc);

  Function *called = op->getCalledFunction();

  bool modifyPrimal = !called || !isReadNone(op);

  if (modifyPrimal) {
#ifdef PRINT_AUGCALL
    if (called)
      llvm::errs() << "primal modified " << called->getName()
                   << " modified via reading from memory"
                   << "\n";
    else
      llvm::errs() << "primal modified " << *op->getCalledValue()
                   << " modified via reading from memory"
                   << "\n";
#endif
  }

  if (!op->getType()->isFPOrFPVectorTy() && !gutils->isConstantValue(op) &&
      gutils->TR.anyPointer(op)) {
    modifyPrimal = true;

#ifdef PRINT_AUGCALL
    if (called)
      llvm::errs() << "primal modified " << called->getName()
                   << " modified via return"
                   << "\n";
    else
      llvm::errs() << "primal modified " << *op->getCalledValue()
                   << " modified via return"
                   << "\n";
#endif
  }

  if (!called || called->empty())
    modifyPrimal = true;

  for (unsigned i = 0; i < op->arg_size(); ++i) {
    if (gutils->isConstantValue(op->getArgOperand(i)) && called &&
        !called->empty()) {
      continue;
    }

    auto argType = op->getArgOperand(i)->getType();

    if (!argType->isFPOrFPVectorTy() &&
        !gutils->isConstantValue(op->getArgOperand(i)) &&
        gutils->TR.anyPointer(op->getArgOperand(i))) {
      if (!isReadOnly(op, i)) {
        modifyPrimal = true;
#ifdef PRINT_AUGCALL
        if (called)
          llvm::errs() << "primal modified " << called->getName()
                       << " modified via arg " << i << "\n";
        else
          llvm::errs() << "primal modified " << *op->getCalledValue()
                       << " modified via arg " << i << "\n";
#endif
      }
    }
  }

  // Don't need to augment calls that are certain to not hit return
  if (isa<UnreachableInst>(op->getParent()->getTerminator())) {
    modifyPrimal = false;
  }

#ifdef PRINT_AUGCALL
  llvm::errs() << "PM: " << *op << " modifyPrimal: " << modifyPrimal
               << " cv: " << gutils->isConstantValue(op) << "\n";
#endif
  return modifyPrimal;
}

/// Whether a write to Loc in the loop L writes memory in every iteration which
/// it writes in no other: L is not within another loop and the address advances
/// in each iteration by a constant of at least the size written.
static bool writesOtherMemoryEachIteration(ScalarEvolution &SE, const Loop *L,
                                           const MemoryLocation &Loc) {
  if (L->getParentLoop() || !Loc.Size.hasValue())
    return false;
  auto AR = dyn_cast<SCEVAddRecExpr>(SE.getSCEV(const_cast<Value *>(Loc.Ptr)));
  if (!AR || AR->getLoop() != L)
    return false;
  auto Step = dyn_cast<SCEVConstant>(AR->getStepRecurrence(SE));
  uint64_t Size = Loc.Size.getValue();
  return Step && Step->getAPInt().abs().uge(Size);
}

bool legalCombinedForwardReverse(
    CallInst *origop,
    const std::map<ReturnInst *, StoreInst *> &replacedReturns,
    SmallVectorImpl<Instruction *> &postCreate,
    SmallVectorImpl<Instruction *> &userReplace, const GradientUtils *gutils,
    const SmallPtrSetImpl<const Instruction *> &unnecessaryInstructions,
    const SmallPtrSetImpl<BasicBlock *> &oldUnreachable,
    const bool subretused) {
  Function *called = origop->getCalledFunction();
  Value *calledValue = origop->getCalledOperand();

  // The frontend can ask to run the forward part where the call is, for
  // example if a custom rule in the function must see the shadow memory as it
  // is before the reverse pass of what follows the call. This is about this one
  // call: each caller up to where that memory is used needs the attribute too,
  // and so does the call itself if the function is not known here.
  if (origop->hasFnAttr("enzyme_split_reverse"))
    return false;

  if (isa<PointerType>(origop->getType())) {
    bool sret = subretused;
    if (!sret && !gutils->isConstantValue(origop)) {
      sret = DifferentialUseAnalysis::is_value_needed_in_reverse<
          QueryType::Shadow>(gutils, origop, gutils->mode, oldUnreachable);
    }

    if (sret) {
      if (EnzymePrintPerf) {
        if (called)
          llvm::errs() << " [not implemented] pointer return for combined "
                          "forward/reverse "
                       << called->getName() << "\n";
        else
          llvm::errs() << " [not implemented] pointer return for combined "
                          "forward/reverse "
                       << *calledValue << "\n";
      }
      return false;
    }
  }

  // Check any users of the returned value and determine all values that would
  // be needed to be moved to reverse pass
  //  to ensure the forward pass would remain correct and everything computable
  SmallPtrSet<Instruction *, 4> usetree;
  std::deque<Instruction *> todo{origop};

  bool legal = true;

  // Given a function I we know must be moved to the reverse for legality
  // reasons
  auto propagate = [&](Instruction *I) {
    // if only used in unneeded return, don't need to move this to reverse
    // (unless this is the original function)
    if (usetree.count(I))
      return;
    if (gutils->notForAnalysis.count(I->getParent()))
      return;
    if (auto ri = dyn_cast<ReturnInst>(I)) {
      auto find = replacedReturns.find(ri);
      if (find != replacedReturns.end()) {
        usetree.insert(ri);
      }
      return;
    }

    if (isAnyBranch(I) || isa<SwitchInst>(I)) {
      legal = false;
      if (EnzymePrintPerf) {
        if (called)
          llvm::errs() << " [bi] failed to replace function "
                       << (called->getName()) << " due to " << *I << "\n";
        else
          llvm::errs() << " [bi] failed to replace function " << (*calledValue)
                       << " due to " << *I << "\n";
      }
      return;
    }

    // Even though the value `I` depends on (perhaps indirectly) the call being
    // checked for, if neither `I` nor its pointer-valued shadow are used in the
    // reverse pass, we can ignore the dependency as long as `I` is not going to
    // have a combined forward and reverse pass.
    if (I != origop && unnecessaryInstructions.count(I)) {
      bool needShadow = false;
      if (!gutils->isConstantValue(I)) {
        needShadow = DifferentialUseAnalysis::is_value_needed_in_reverse<
            QueryType::Shadow>(gutils, I, DerivativeMode::ReverseModeCombined,
                               oldUnreachable);
      }
      if (!needShadow) {
        if (gutils->isConstantInstruction(I) || !isa<CallInst>(I)) {
          userReplace.push_back(I);
          return;
        }
      }
    }

    if (isAllocationCall(I, gutils->TLI) ||
        isDeallocationCall(I, gutils->TLI)) {
      return;
    }

    if (isAnyBranch(I)) {
      legal = false;

      return;
    }
    if (isa<PHINode>(I)) {
      legal = false;
      if (EnzymePrintPerf) {
        if (called)
          llvm::errs() << " [phi] failed to replace function "
                       << (called->getName()) << " due to " << *I << "\n";
        else
          llvm::errs() << " [phi] failed to replace function " << (*calledValue)
                       << " due to " << *I << "\n";
      }
      return;
    }
    if (!I->getType()->isVoidTy() &&
        DifferentialUseAnalysis::is_value_needed_in_reverse<QueryType::Primal>(
            gutils, I, DerivativeMode::ReverseModeCombined, oldUnreachable)) {
      legal = false;
      if (EnzymePrintPerf) {
        if (called)
          llvm::errs() << " [nv] failed to replace function "
                       << (called->getName()) << " due to " << *I << "\n";
        else
          llvm::errs() << " [nv] failed to replace function " << (*calledValue)
                       << " due to " << *I << "\n";
      }
      return;
    }
    if (!I->getType()->isVoidTy() && gutils->TR.anyPointer(I) &&
        DifferentialUseAnalysis::is_value_needed_in_reverse<QueryType::Shadow>(
            gutils, I, DerivativeMode::ReverseModeCombined, oldUnreachable)) {
      legal = false;
      if (EnzymePrintPerf) {
        if (called)
          llvm::errs() << " [ns] failed to replace function "
                       << (called->getName()) << " due to " << *I << "\n";
        else
          llvm::errs() << " [ns] failed to replace function " << (*calledValue)
                       << " due to " << *I << "\n";
      }
      return;
    }
    if (I != origop && !isa<IntrinsicInst>(I) && isa<CallInst>(I)) {
      legal = false;
      if (EnzymePrintPerf) {
        if (called)
          llvm::errs() << " [ci] failed to replace function "
                       << (called->getName()) << " due to " << *I << "\n";
        else
          llvm::errs() << " [ci] failed to replace function " << (*calledValue)
                       << " due to " << *I << "\n";
      }
      return;
    }
    // Do not try moving an instruction that modifies memory, if we already
    // moved it. We need the originalToNew check because we may have deleted
    // the instruction, which wont require the failed to move.
    if (!isa<StoreInst>(I) || unnecessaryInstructions.count(I) == 0)
      if (I->mayReadOrWriteMemory() &&
          gutils->originalToNewFn.find(I) != gutils->originalToNewFn.end() &&
          gutils->getNewFromOriginal(I)->getParent() !=
              gutils->getNewFromOriginal(I->getParent())) {
        legal = false;
        if (EnzymePrintPerf) {
          if (called)
            llvm::errs() << " [am] failed to replace function "
                         << (called->getName()) << " due to " << *I << "\n";
          else
            llvm::errs() << " [am] failed to replace function "
                         << (*calledValue) << " due to " << *I << "\n";
        }
        return;
      }

    usetree.insert(I);
    for (auto use : I->users()) {
      todo.push_back(cast<Instruction>(use));
    }
  };

  while (!todo.empty()) {
    auto inst = todo.front();
    todo.pop_front();

    if (inst->mayWriteToMemory()) {
      auto consider = [&](Instruction *user) {
        if (!user->mayReadFromMemory())
          return false;
        if (writesToMemoryReadBy(&gutils->TR, *gutils->OrigAA, gutils->TLI,
                                 /*maybeReader*/ user,
                                 /*maybeWriter*/ inst)) {

          propagate(user);
          // Fast return if not legal
          if (!legal)
            return true;
        }
        return false;
      };
      allFollowersOf(inst, consider);
      if (!legal)
        return false;
    }

    propagate(inst);
    if (!legal)
      return false;
  }

  // Check if any of the unmoved operations will make it illegal to move the
  // instruction

  const Loop *origLoop = gutils->OrigLI->getLoopFor(origop->getParent());

  for (auto inst : usetree) {
    if (!inst->mayReadOrWriteMemory())
      continue;
    auto instLoc = getWriteLocation(inst);
    allFollowersOf(inst, [&](Instruction *post) {
      if (unnecessaryInstructions.count(post)) {
        return false;
      }
      if (!post->mayWriteToMemory())
        return false;
      // A store or memory intrinsic which is moved after the call as well
      // stays after inst, as long as the call is not in a loop: only writes in
      // the block of the call are moved (see [nonspec] below).
      if (usetree.count(post) && getWriteLocation(post) &&
          !gutils->OrigLI->getLoopFor(origop->getParent()))
        return false;
      // post may not write memory which inst, moved after it, reads.
      bool conflict =
          inst->mayReadFromMemory() &&
          writesToMemoryReadBy(&gutils->TR, *gutils->OrigAA, gutils->TLI,
                               /*maybeReader*/ inst,
                               /*maybeWriter*/ post);
      // Nor memory which inst writes, unless post is moved along with it and
      // the two stay in order. The reverse pass runs the iterations of a loop
      // backwards, so there that only holds for inst and itself, when it
      // writes other memory in every iteration.
      bool inOrder = origLoop ? post == inst && instLoc &&
                                    writesOtherMemoryEachIteration(
                                        *gutils->OrigSE, origLoop, *instLoc)
                              : usetree.count(post) != 0;
      if (!conflict && inst->mayWriteToMemory() && !inOrder) {
        if (instLoc)
          conflict = writesToMemoryReadBy(*gutils->OrigAA, gutils->TLI,
                                          *instLoc, post);
        else if (auto postLoc = getWriteLocation(post))
          conflict = writesToMemoryReadBy(*gutils->OrigAA, gutils->TLI,
                                          *postLoc, inst);
      }
      if (conflict) {
        if (EnzymePrintPerf) {
          if (called)
            llvm::errs() << " [mem] failed to replace function "
                         << (called->getName()) << " due to " << *post
                         << " usetree: " << *inst << "\n";
          else
            llvm::errs() << " [mem] failed to replace function "
                         << (*calledValue) << " due to " << *post
                         << " usetree: " << *inst << "\n";
        }
        legal = false;
        return true;
      }
      return false;
    });
    if (!legal)
      break;
  }

  if (!legal)
    return false;

  if (llvm::any_of(usetree, [&](Instruction *I) {
        return !unnecessaryInstructions.count(I) && I->mayReadOrWriteMemory();
      }))
    allFollowersOf(origop, [&](Instruction *post) {
      if (unnecessaryInstructions.count(post))
        return false;
      if (auto CI = dyn_cast<CallInst>(post)) {
        bool noFree = false;
        noFree |= CI->hasFnAttr(Attribute::NoFree);
        auto called = getFunctionFromCall(CI);
        StringRef funcName = getFuncNameFromCall(CI);
        if (funcName == "llvm.trap")
          noFree = true;
        if (!noFree && called) {
          noFree |= called->hasFnAttribute(Attribute::NoFree);
        }
        if (!noFree) {
          if (EnzymePrintPerf) {
            if (called)
              llvm::errs() << " [freeing] failed to replace function "
                           << (called->getName()) << " due to freeing " << *post
                           << " usetree: " << *origop << "\n";
            else
              llvm::errs() << " [freeing] failed to replace function "
                           << (*calledValue) << " due to freeing " << *post
                           << " usetree: " << *origop << "\n";
          }
          legal = false;
          return true;
        }
      }
      return false;
    });

  if (!legal)
    return false;

  // What moves is placed after the combined call in the reverse block of the
  // call, so it runs only when the call runs. An instruction moves only if
  // every path to it passes through the call.
  auto dominatedByCall = [&](Instruction *inst) {
    if (gutils->OrigDT->dominates(origop->getParent(), inst->getParent()))
      return true;
    if (EnzymePrintPerf) {
      if (called)
        llvm::errs() << " [dom] failed to replace function "
                     << (called->getName()) << " due to " << *inst << "\n";
      else
        llvm::errs() << " [dom] failed to replace function " << (*calledValue)
                     << " due to " << *inst << "\n";
    }
    return false;
  };

  // An earlier combined call may already have moved an instruction this call
  // would move into the reverse block of its own call. The reverse pass visits
  // blocks in their order in the function, and within a block from its last
  // instruction to its first. When both calls are in one block, this call's
  // reverse code follows the earlier one's in the same reverse block, so moving
  // the instruction again after it keeps every operand available. In another
  // block, the operands the earlier call moved stay in that block's reverse
  // code, which need not run before this call's: for a call in an earlier block
  // it runs after it. This call is then not combined, and its forward pass runs
  // augmented, leaving the moved instructions where they are.
  BasicBlock *callBlock = gutils->getNewFromOriginal(origop->getParent());
  auto movedForOtherBlock = [&](Instruction *moved) {
    auto found = gutils->reverseBlockToPrimal.find(moved->getParent());
    if (found == gutils->reverseBlockToPrimal.end() ||
        found->second == callBlock)
      return false;
    if (EnzymePrintPerf) {
      if (called)
        llvm::errs() << " [moved] failed to replace function "
                     << (called->getName()) << " due to " << *moved
                     << ", already moved by another combined call\n";
      else
        llvm::errs() << " [moved] failed to replace function "
                     << (*calledValue) << " due to " << *moved
                     << ", already moved by another combined call\n";
    }
    return true;
  };

  unsigned reachableReturns = 0;
  bool movesReturn = false;
  allFollowersOf(origop, [&](Instruction *inst) {
    if (auto ri = dyn_cast<ReturnInst>(inst)) {
      auto find = replacedReturns.find(ri);
      if (find != replacedReturns.end()) {
        ++reachableReturns;
        // The store of the primal return value moves only when the returned
        // value moves. Otherwise it stays in the forward pass, which runs
        // whether or not the call does.
        if (usetree.count(ri)) {
          if (!dominatedByCall(ri) || movedForOtherBlock(find->second)) {
            legal = false;
            return true;
          }
          movesReturn = true;
          postCreate.push_back(find->second);
        }
        return false;
      }
    }

    if (usetree.count(inst) == 0 || unnecessaryInstructions.count(inst))
      return false;
    if (!dominatedByCall(inst)) {
      legal = false;
      // Early exit
      return true;
    }
    if (inst->getParent() != origop->getParent()) {
      // Don't move a writing instruction (may change speculatable/etc things)
      if (inst->mayWriteToMemory()) {
        if (EnzymePrintPerf) {
          if (called)
            llvm::errs() << " [nonspec] failed to replace function "
                         << (called->getName()) << " due to " << *inst << "\n";
          else
            llvm::errs() << " [nonspec] failed to replace function "
                         << (*calledValue) << " due to " << *inst << "\n";
        }
        legal = false;
        // Early exit
        return true;
      }
    }
    if (isa<CallInst>(inst) &&
        gutils->originalToNewFn.find(inst) == gutils->originalToNewFn.end()) {
      legal = false;
      if (EnzymePrintPerf) {
        if (called)
          llvm::errs() << " [premove] failed to replace function "
                       << (called->getName()) << " due to " << *inst << "\n";
        else
          llvm::errs() << " [premove] failed to replace function "
                       << (*calledValue) << " due to " << *inst << "\n";
      }
      // Early exit
      return true;
    }
    if (movedForOtherBlock(gutils->getNewFromOriginal(inst))) {
      legal = false;
      // Early exit
      return true;
    }
    postCreate.push_back(gutils->getNewFromOriginal(inst));
    return false;
  });

  if (!legal)
    return false;

  // A moved store of the return value runs after the call whichever return
  // the forward pass took, so it must be the only return the call reaches.
  if (movesReturn && reachableReturns > 1) {
    if (EnzymePrintPerf) {
      if (called)
        llvm::errs() << " [ret] failed to replace function "
                     << (called->getName()) << " due to " << reachableReturns
                     << " reachable returns\n";
      else
        llvm::errs() << " [ret] failed to replace function " << (*calledValue)
                     << " due to " << reachableReturns
                     << " reachable returns\n";
    }
    return false;
  }

  if (EnzymePrintPerf) {
    if (called)
      llvm::errs() << " choosing to replace function " << (called->getName())
                   << " and do both forward/reverse\n";
    else
      llvm::errs() << " choosing to replace function " << (*calledValue)
                   << " and do both forward/reverse\n";
  }

  return true;
}

/// What the finished body of a derivative does with the address in one of its
/// arguments.
struct DerivativeArgumentUse {
  bool captured = false;
  bool accessed = false;
};

/// Follow argument A of the derivative that gutils has finished. For a primal
/// argument, the instructions that come from the original function are taken to
/// keep the promise which that function makes about the argument. recursive is
/// a placeholder for the derivative in calls to itself, if there is one.
static DerivativeArgumentUse
useOfDerivativeArgument(Argument *A, bool primal, GradientUtils *gutils,
                        const SmallPtrSetImpl<const Value *> &taped,
                        const Function *recursive) {
  DerivativeArgumentUse res;
  SmallPtrSet<const Value *, 8> seen = {A};
  SmallVector<Value *, 8> todo = {A};
  while (!todo.empty() && !(res.captured && res.accessed)) {
    Value *V = todo.pop_back_val();
    // The tape outlives the forward pass.
    if (taped.count(V))
      res.captured = true;
    for (Use &U : V->uses()) {
      auto I = cast<Instruction>(U.getUser());
      if (isPointerArithmeticInst(I) || isa<SelectInst>(I) ||
          isa<FreezeInst>(I)) {
        if (seen.insert(I).second)
          todo.push_back(I);
        continue;
      }
      if (isa<CmpInst>(I))
        continue;
      if (isa<LoadInst>(I) || isa<AnyMemIntrinsic>(I)) {
        res.accessed = true;
        continue;
      }

      auto CB = dyn_cast<CallBase>(I);
      if (primal) {
        // The derivative of a call may have taken the place of the call, but it
        // calls another function, or one of another type if that is computed.
        auto orig = gutils->isOriginal(I);
        bool sameCall = !CB;
        if (auto origCall = CB ? dyn_cast_or_null<CallBase>(orig) : nullptr)
          sameCall =
              isa<Constant>(origCall->getCalledOperand())
                  ? origCall->getCalledOperand() == CB->getCalledOperand()
                  : !isa<Constant>(CB->getCalledOperand()) &&
                        origCall->getFunctionType() == CB->getFunctionType();
        if (orig && sameCall) {
          res.accessed = true;
          continue;
        }
      }

      if (CB) {
        if (CB->isBundleOperand(&U)) {
          // Garbage collector roots are only kept alive during the call.
          if (CB->getOperandBundleForOperand(U.getOperandNo()).getTagName() ==
              "jl_roots")
            continue;
          return {true, true};
        }
        if (!CB->isArgOperand(&U))
          return {true, true};
        unsigned op = CB->getArgOperandNo(&U);
        auto F = getFunctionFromCall(CB);
        if (F && (F == gutils->newFunc || F == recursive) &&
            op == A->getArgNo())
          continue;
        auto name = getFuncNameFromCall(CB);
        if (isJuliaWriteBarrier(name) || name == "llvm.julia.gc_preserve_begin")
          continue;
        if (!isReadNone(CB, op))
          res.accessed = true;
        if (!isNoCapture(CB, op) && !isDeallocationCall(CB, gutils->TLI))
          res.captured = true;
        else if (getArgumentAliasingToReturnedPointer(
                     CB, /*MustPreserveNullness*/ false) == V &&
                 seen.insert(CB).second)
          todo.push_back(CB);
        continue;
      }

      // Accessing memory at the address does not capture it.
      res.accessed = true;
      if (isa<StoreInst>(I) &&
          U.getOperandNo() == StoreInst::getPointerOperandIndex())
        continue;
      if (isa<AtomicRMWInst>(I) &&
          U.getOperandNo() == AtomicRMWInst::getPointerOperandIndex())
        continue;
      if (isa<AtomicCmpXchgInst>(I) &&
          U.getOperandNo() == AtomicCmpXchgInst::getPointerOperandIndex())
        continue;
      res.captured = true;
    }
  }
  return res;
}

/// The original function may promise not to capture the address in an argument,
/// or not to access memory through it. Give the arguments of its derivative the
/// attribute if the finished derivative keeps the promise too. It need not: it
/// may keep an address in its tape, and a custom rule may do so or use a shadow
/// whose primal the function ignores. LLVM would then delete stores that the
/// reverse pass makes through such an address, or those it reads from it.
///
/// A derivative that is still being generated has no such attribute, so
/// mutually recursive derivatives do not rely on a promise not yet checked.
static void restoreArgumentPromises(GradientUtils *gutils,
                                    ArrayRef<DIFFE_TYPE> constant_args,
                                    const Function *recursive = nullptr) {
#if LLVM_VERSION_MAJOR >= 20
  const auto noCapture = Attribute::Captures;
#else
  const auto noCapture = Attribute::NoCapture;
#endif
  SmallPtrSet<const Value *, 8> taped;
  for (const auto &V : gutils->getTapeValues())
    if (V)
      taped.insert(V);

  assert(constant_args.size() == gutils->oldFunc->arg_size());
  auto newArg = gutils->newFunc->arg_begin();
  for (Argument &arg : gutils->oldFunc->args()) {
    auto ty = constant_args[arg.getArgNo()];
    Argument *primal = &*newArg++;
    Argument *shadow = ty == DIFFE_TYPE::DUP_ARG || ty == DIFFE_TYPE::DUP_NONEED
                           ? &*newArg++
                           : nullptr;
    // The shadows of a batch are passed as an array, not as a pointer.
    if (gutils->getWidth() != 1)
      shadow = nullptr;

    const Attribute noCaptureAttr =
        gutils->oldFunc->getParamAttribute(arg.getArgNo(), noCapture);
    const bool capturesNone = noCaptureAttr.isValid();
    const bool accessesNone = arg.hasAttribute(Attribute::ReadNone);
    if (capturesNone && !useOfDerivativeArgument(primal, /*primal*/ true,
                                                 gutils, taped, recursive)
                             .captured)
      primal->addAttr(noCaptureAttr);
    if (shadow && (capturesNone || accessesNone)) {
      auto use = useOfDerivativeArgument(shadow, /*primal*/ false, gutils,
                                         taped, recursive);
      if (capturesNone && !use.captured)
        shadow->addAttr(noCaptureAttr);
      // Whoever has the address of a captured shadow may access the memory.
      if (accessesNone && !use.captured && !use.accessed)
        shadow->addAttr(Attribute::ReadNone);
    }
  }
}

void clearFunctionAttributes(Function *f) {
  for (Argument &Arg : f->args()) {
    if (Arg.hasAttribute(Attribute::Returned))
      Arg.removeAttr(Attribute::Returned);
    if (Arg.hasAttribute(Attribute::StructRet))
      Arg.removeAttr(Attribute::StructRet);
  }

  Attribute::AttrKind fnattrs[] = {
#if LLVM_VERSION_MAJOR >= 16
    Attribute::Memory,
#endif
    Attribute::ReadOnly,
    Attribute::ReadNone,
    Attribute::WriteOnly,
    Attribute::WillReturn,
    Attribute::OptimizeNone
  };

  for (auto attr : fnattrs) {
    if (f->hasFnAttribute(attr)) {
      f->removeFnAttr(attr);
    }
  }

  std::string strfnattrs[] = {
      "enzymejl_mi",
      "enzymejl_rt",
      "enzyme_ta_norecur",
      "enzyme_ReadOnlyOrThrow",
      "enzyme_LocalReadOnlyOrThrow",
      // DetectReadonlyOrThrow may infer it for a function returning a fresh
      // allocation; a derivative returns other values.
      "enzyme_fresh_pointer",
  };

  for (auto attr : strfnattrs) {
    if (f->hasFnAttribute(attr)) {
      f->removeFnAttr(attr);
    }
  }

  if (f->getAttributes().getRetDereferenceableBytes()) {
    f->removeRetAttr(Attribute::Dereferenceable);
  }

  if (f->getAttributes().getRetDereferenceableOrNullBytes()) {
    f->removeRetAttr(Attribute::DereferenceableOrNull);
  }

  if (f->getAttributes().getRetAlignment()) {
    f->removeRetAttr(Attribute::Alignment);
  }
  Attribute::AttrKind attrs[] = {
#if LLVM_VERSION_MAJOR >= 19
    Attribute::Range,
#endif
#if LLVM_VERSION_MAJOR >= 17
    Attribute::NoFPClass,
#endif
    Attribute::NoUndef,
    Attribute::NonNull,
    Attribute::ZExt,
    Attribute::SExt,
    Attribute::NoAlias
  };
  for (auto attr : attrs) {
    if (f->hasRetAttribute(attr)) {
      f->removeRetAttr(attr);
    }
  }
  for (auto attr : {"enzyme_inactive", "enzyme_type"}) {
    if (f->getAttributes().hasRetAttr(attr)) {
      f->removeRetAttr(attr);
    }
  }
}

void cleanupInversionAllocs(DiffeGradientUtils *gutils, BasicBlock *entry) {
  while (gutils->inversionAllocs->size() > 0) {
    Instruction *inst = &gutils->inversionAllocs->back();
    if (isa<AllocaInst>(inst))
      moveBeforeInst(inst, &gutils->newFunc->getEntryBlock().front());
    else
      moveBeforeInst(inst, getFirstNonPHIOrDbgOrLifetime(entry));
  }

  (IRBuilder<>(gutils->inversionAllocs)).CreateUnreachable();
  DeleteDeadBlock(gutils->inversionAllocs);
  for (auto BBs : gutils->reverseBlocks) {
    if (pred_begin(BBs.second.front()) == pred_end(BBs.second.front())) {
      (IRBuilder<>(BBs.second.front())).CreateUnreachable();
      DeleteDeadBlock(BBs.second.front());
    }
  }
}

/// Numbers the instructions of `F` in program order. Code that walks a
/// container keyed by pointers visits its entries in the order of these
/// numbers instead, so what it emits does not depend on where the allocator
/// put the keys.
static DenseMap<const Instruction *, unsigned> programOrder(const Function &F) {
  DenseMap<const Instruction *, unsigned> order;
  unsigned n = 0;
  for (const BasicBlock &BB : F)
    for (const Instruction &I : BB)
      order[&I] = n++;
  return order;
}

void restoreCache(
    DiffeGradientUtils *gutils,
    const std::map<std::pair<Instruction *, CacheType>, int> &mapping,
    const SmallPtrSetImpl<BasicBlock *> &guaranteedUnreachable) {
  // One must use this temporary map to first create all the replacements
  // prior to actually replacing to ensure that getSubLimits has the same
  // behavior and unwrap behavior for all replacements.
  SmallVector<std::pair<Value *, Value *>, 4> newIToNextI;

  // Restore cached values in program order; mapping is ordered by Instruction*
  // address.
  for (auto &BB : *gutils->oldFunc)
    for (auto &I : BB) {
      auto found = mapping.find(std::make_pair(&I, CacheType::Self));
      if (found == mapping.end() || !gutils->knownRecomputeHeuristic.count(&I))
        continue;
      if (!isa<CallInst>(&I)) {
        auto newi = gutils->getNewFromOriginal(&I);
        if (auto PN = dyn_cast<PHINode>(newi))
          if (gutils->fictiousPHIs.count(PN)) {
            assert(gutils->fictiousPHIs[PN] == &I &&
                   "fictitious PHI must map back to its original instruction");
            gutils->fictiousPHIs.erase(PN);
          }
        IRBuilder<> BuilderZ(
            gutils->getFirstNonPHIOrPlaceholder(newi->getNextNode()));
        Value *nexti = gutils->cacheForReverse(BuilderZ, newi, found->second,
                                               /*replace*/ false);
        newIToNextI.emplace_back(newi, nexti);
      } else {
        auto newi = gutils->getNewFromOriginal(static_cast<Value *>(&I));
        newIToNextI.emplace_back(newi, newi);
      }
    }

  // unwrappedLoads is a hash map of pointers: list each value's loads in the
  // order they appear in the new function, so they are unwrapped again in an
  // order that does not depend on their addresses.
  std::map<Value *, SmallVector<Instruction *, 4>> unwrapToOrig;
  {
    auto newOrder = programOrder(*gutils->newFunc);
    SmallVector<std::pair<Instruction *, Value *>, 4> loads;
    for (auto pair : gutils->unwrappedLoads)
      loads.emplace_back(const_cast<Instruction *>(pair.first), pair.second);
    llvm::sort(loads, [&](const auto &a, const auto &b) {
      auto fa = newOrder.find(a.first), fb = newOrder.find(b.first);
      unsigned ia = fa == newOrder.end() ? ~0U : fa->second;
      unsigned ib = fb == newOrder.end() ? ~0U : fb->second;
      return ia < ib;
    });
    for (auto &pair : loads)
      unwrapToOrig[pair.second].push_back(pair.first);
  }
  gutils->unwrappedLoads.clear();

  for (auto pair : newIToNextI) {
    auto newi = pair.first;
    auto nexti = pair.second;
    if (newi != nexti) {
      gutils->replaceAWithB(newi, nexti);
    }
  }

  // This most occur after all the replacements have been made
  // in the previous loop, lest a loop bound being unwrapped use
  // a value being replaced.
  DenseMap<Instruction *, Value *> unwrappedToNext;
  for (auto pair : newIToNextI)
    for (auto V : unwrapToOrig[pair.first])
      unwrappedToNext[V] = pair.second;

  // Visit the unwrapped loads in program order. Values looked up while
  // unwrapping are cached per block, so an earlier load must be replaced
  // before a later one in the same block can reuse them.
  for (auto &BB : *gutils->newFunc) {
    for (auto &I : make_early_inc_range(BB)) {
      auto found = unwrappedToNext.find(&I);
      if (found == unwrappedToNext.end())
        continue;
      auto V = found->first;
      auto nexti = found->second;
      ValueToValueMapTy available;
      if (auto MD = hasMetadata(V, "enzyme_available")) {
        for (auto &pair : MD->operands()) {
          auto tup = cast<MDNode>(pair);
          auto val = cast<ValueAsMetadata>(tup->getOperand(1))->getValue();
          assert(val);
          available[cast<ValueAsMetadata>(tup->getOperand(0))->getValue()] =
              val;
        }
      }
      IRBuilder<> lb(V);
      // This must disallow caching here as otherwise performing the loop in
      // the wrong order may result in first replacing the later unwrapped
      // value, caching it, then attempting to reuse it for an earlier
      // replacement.
      Value *nval = gutils->unwrapM(nexti, lb, available,
                                    UnwrapMode::LegalFullUnwrapNoTapeReplace,
                                    /*scope*/ nullptr, /*permitCache*/ false);
      assert(nval);
      V->replaceAllUsesWith(nval);
      V->eraseFromParent();
    }
  }

  // Erasure happens after to not erase the key of unwrapToOrig
  for (auto pair : newIToNextI) {
    auto newi = pair.first;
    auto nexti = pair.second;
    if (newi != nexti) {
      if (auto inst = dyn_cast<Instruction>(newi))
        gutils->erase(inst);
    }
  }

  // TODO also can consider switch instance as well
  // TODO can also insert to topLevel as well [note this requires putting the
  // intrinsic at the correct location]
  for (auto &BB : *gutils->oldFunc) {
    SmallVector<BasicBlock *, 4> unreachables;
    SmallVector<BasicBlock *, 4> reachables;
    for (auto Succ : successors(&BB)) {
      if (guaranteedUnreachable.find(Succ) != guaranteedUnreachable.end()) {
        unreachables.push_back(Succ);
      } else {
        reachables.push_back(Succ);
      }
    }

    if (unreachables.size() == 0 || reachables.size() == 0)
      continue;

    if (auto bi = (isAnyBranch(BB.getTerminator())
                       ? cast<Instruction>(BB.getTerminator())
                       : nullptr)) {

      Value *condition = gutils->getNewFromOriginal(getBranchCondition(bi));

      Constant *repVal = (bi->getSuccessor(0) == unreachables[0])
                             ? ConstantInt::getFalse(condition->getContext())
                             : ConstantInt::getTrue(condition->getContext());

      for (auto UI = condition->use_begin(), E = condition->use_end();
           UI != E;) {
        Use &U = *UI;
        ++UI;
        auto newB = cast<Instruction>(U.getUser())->getParent();

        if (U.getUser() != newB->getTerminator())
          continue;

        if (newB == gutils->getNewFromOriginal(&BB)) {
          U.set(repVal);
        }
      }
    }
    if (reachables.size() == 1)
      if (auto si = dyn_cast<SwitchInst>(BB.getTerminator())) {
        Value *condition = gutils->getNewFromOriginal(si->getCondition());

        Constant *repVal = nullptr;
        if (si->getDefaultDest() == reachables[0]) {
          std::set<int64_t> cases;
          for (auto c : si->cases()) {
            // TODO this doesnt work with unsigned 64 bit ints or higher
            // integer widths
            cases.insert(cast<ConstantInt>(c.getCaseValue())->getSExtValue());
          }
          int64_t legalNot = 0;
          while (cases.count(legalNot))
            legalNot++;
          repVal = ConstantInt::getSigned(condition->getType(), legalNot);
          cast<SwitchInst>(gutils->getNewFromOriginal(si))
              ->setCondition(repVal);
          // knowing which input was provided for the default dest is not
          // possible at compile time, give up on other use replacement
          continue;
        } else {
          for (auto c : si->cases()) {
            if (c.getCaseSuccessor() == reachables[0]) {
              repVal = c.getCaseValue();
            }
          }
        }
        assert(repVal);
        for (auto UI = condition->use_begin(), E = condition->use_end();
             UI != E;) {
          Use &U = *UI;
          ++UI;

          auto newB = cast<Instruction>(U.getUser())->getParent();

          if (U.getUser() != newB->getTerminator())
            continue;

          if (newB == gutils->getNewFromOriginal(&BB))
            U.set(repVal);
        }
      }
  }
}

extern "C" {
EnzymeExternalAugmentedFn EnzymeExternalAugmented = nullptr;
EnzymeExternalGradientFn EnzymeExternalGradient = nullptr;
uint8_t EnzymeExternalKeysIgnoredPrimals = 0;
}

/// Whether derivatives of `F` may be asked from the providers of separately
/// compiled derivatives (see CApi.h).
static bool hasExternalDerivative(const Function *F) {
  return F->hasFnAttribute("enzyme_external_derivative");
}

static bool mayHoldPointer(Type *T) {
  if (T->isPtrOrPtrVectorTy())
    return true;
  if (auto ST = dyn_cast<StructType>(T))
    return llvm::any_of(ST->elements(), mayHoldPointer);
  if (auto AT = dyn_cast<ArrayType>(T))
    return mayHoldPointer(AT->getElementType());
  return false;
}

/// The constant arguments of a call that its callee may take as roots of
/// constant origin (CacheAnalysis::isConstantOrigin), in the form the caches
/// key on: empty when the callee may take every constant argument that can
/// hold a pointer as one, as at a call the frontend checked, or when the
/// callee takes no argument as one (CacheAnalysis::staticActivity).
static std::vector<bool> constantOriginArgsKey(
    const Function *todiff, ArrayRef<DIFFE_TYPE> constant_args,
    const std::vector<bool> &constantOriginArgs, bool runtimeActivity) {
  const Module *M = todiff->getParent();
  if (constantOriginArgs.empty() || !EnzymeConstOriginWrites ||
      runtimeActivity || !M->getModuleFlag("enzyme_const_args_disjoint") ||
      M->getModuleFlag("enzyme_no_tape_arena"))
    return {};
  for (unsigned i = 0; i < constant_args.size() && i < todiff->arg_size(); ++i)
    if (constant_args[i] == DIFFE_TYPE::CONSTANT &&
        mayHoldPointer(todiff->getArg(i)->getType()) &&
        (i >= constantOriginArgs.size() || !constantOriginArgs[i]))
      return constantOriginArgs;
  return {};
}

/// The fields of the slots a call passes that its callee may take as holding
/// only pointers of constant origin (CallOverwriteInfo::constantOriginFields),
/// in the form the caches key on: empty when there are none or when the
/// callee takes no argument as one (CacheAnalysis::staticActivity).
static std::vector<uint64_t>
constantOriginFieldsKey(const Function *todiff,
                        const std::vector<uint64_t> &constantOriginFields,
                        bool runtimeActivity) {
  const Module *M = todiff->getParent();
  if (constantOriginFields.empty() || !EnzymeConstOriginWrites ||
      runtimeActivity || !M->getModuleFlag("enzyme_const_args_disjoint") ||
      M->getModuleFlag("enzyme_no_tape_arena"))
    return {};
  std::vector<uint64_t> key(
      constantOriginFields.begin(),
      constantOriginFields.begin() +
          std::min<size_t>(constantOriginFields.size(), todiff->arg_size()));
  for (auto fields : key)
    if (fields)
      return key;
  return {};
}

// For tests of how a caller calls separately compiled derivatives: without a
// registered provider, take the derivatives of a function with the attribute
// enzyme_external_derivative from the functions of its module that these
// attributes of it name.
//   enzyme_external_augmented: the augmented forward pass, which returns what
//     enzyme_external_returns lists, in that order, of "tape", "return" and
//     "shadow_return" (a single one is the returned value itself).
//   enzyme_external_reverse: the reverse pass of that forward pass.
//   enzyme_external_combined: the combined forward and reverse pass.
static cl::opt<bool> EnzymeExternalDerivativeAttributes(
    "enzyme-external-derivative-attributes", cl::init(false), cl::Hidden,
    cl::desc("Take separately compiled derivatives from the functions that "
             "the enzyme_external_* attributes of a function name"));

static Function *externalDerivativeNamed(const Function *F, StringRef attr) {
  if (!EnzymeExternalDerivativeAttributes || !F->hasFnAttribute(attr))
    return nullptr;
  return F->getParent()->getFunction(
      F->getFnAttribute(attr).getValueAsString());
}

static bool externalAugmentedFromAttributes(const Function *F,
                                            CExternalAugmentedReturn &out) {
  Function *augmented = externalDerivativeNamed(F, "enzyme_external_augmented");
  if (!augmented)
    return false;
  out.fn = wrap(augmented);
  SmallVector<StringRef, 3> parts;
  if (F->hasFnAttribute("enzyme_external_returns"))
    F->getFnAttribute("enzyme_external_returns")
        .getValueAsString()
        .split(parts, ',', -1, /*KeepEmpty*/ false);
  for (size_t i = 0; i < parts.size(); i++) {
    int64_t idx = parts.size() == 1 ? -1 : (int64_t)i;
    if (parts[i] == "tape") {
      out.hasTape = 1;
      out.tapeIdx = idx;
    } else if (parts[i] == "return") {
      out.hasReturn = 1;
      out.returnIdx = idx;
    } else if (parts[i] == "shadow_return") {
      out.hasDifferet = 1;
      out.differetIdx = idx;
    }
  }
  return true;
}

/// The `enzyme_truetype` of the tape value \p V, which caches the value or
/// shadow of \p origInst. Null if not known: a tape value is only given a type
/// if the instruction has an `enzyme_truetype`, or is a float or an integer
/// throughout.
static MDNode *getTapeTrueType(const Value *V, Instruction *origInst,
                               const TypeResults &TR) {
  // A cache within a loop or per OpenMP thread is a pointer to what is cached,
  // and the shadow of a vector mode derivative an array of it.
  Type *T = V->getType();
  if (isa<UndefValue>(V) || T->isPointerTy() || T != origInst->getType())
    return nullptr;
  if (MDNode *MD = hasMetadata(origInst, "enzyme_truetype"))
    return MD;
  ConcreteType CT = TR.query(origInst)[{-1}];
  if (!CT.isFloat() && CT != BaseType::Integer)
    return nullptr;
  LLVMContext &Ctx = T->getContext();
  return MDNode::get(Ctx, {MDString::get(Ctx, CT.str()),
                           ConstantAsMetadata::get(
                               ConstantInt::get(Type::getInt64Ty(Ctx), 0))});
}

/// The `enzyme_truetype` of a tape of type \p tapeType (unwrapped if
/// \p removeTapeStruct) whose slots have `enzyme_truetype`s \p slotTrueTypes.
/// Null if any slot has no type or the struct has padding, so that no byte of
/// the tape is left unknown.
static MDNode *combineTapeTrueTypes(ArrayRef<MDNode *> slotTrueTypes,
                                    Type *tapeType, bool removeTapeStruct,
                                    const DataLayout &DL) {
  if (slotTrueTypes.empty())
    return nullptr;
  if (removeTapeStruct)
    return slotTrueTypes[0];

  auto *ST = cast<StructType>(tapeType);
  const StructLayout *SL = DL.getStructLayout(ST);
  LLVMContext &Ctx = tapeType->getContext();
  Type *I64 = Type::getInt64Ty(Ctx);
  SmallVector<Metadata *, 8> entries;
  uint64_t expectedOff = 0;
  for (unsigned i = 0; i < ST->getNumElements(); ++i) {
    MDNode *slotMD = slotTrueTypes[i];
    uint64_t off = SL->getElementOffset(i);
    uint64_t sz = (DL.getTypeSizeInBits(ST->getElementType(i)) + 7) / 8;
    if (!slotMD || slotMD->getNumOperands() < 2 || sz == 0 ||
        off != expectedOff)
      return nullptr;
    for (unsigned j = 0; j + 1 < slotMD->getNumOperands(); j += 2) {
      auto *offMD = cast<ConstantAsMetadata>(slotMD->getOperand(j + 1));
      uint64_t subOff = cast<ConstantInt>(offMD->getValue())->getZExtValue();
      entries.push_back(slotMD->getOperand(j));
      entries.push_back(
          ConstantAsMetadata::get(ConstantInt::get(I64, off + subOff)));
    }
    expectedOff = off + sz;
  }
  if (entries.empty() || expectedOff != SL->getSizeInBytes())
    return nullptr;
  return MDNode::get(Ctx, entries);
}

/// The augmentation in \p augRet of the call \p origInst, if the tape value
/// \p V is the tape which a call of its augmented function returns.
static const AugmentedReturn *getSubAugmentation(const AugmentedReturn &augRet,
                                                 Instruction *origInst,
                                                 const Value *V) {
  // A call differentiated by a custom handler has an opaque tape, and
  // subaugmentations holds the type of that tape in place of an augmentation.
  auto *call = dyn_cast<CallInst>(origInst);
  if (!call || customCallHandlers.count(getFuncNameFromCall(call)))
    return nullptr;
  auto found = augRet.subaugmentations.find(call);
  if (found == augRet.subaugmentations.end())
    return nullptr;
  // The call of the augmented function returns the tape, by itself or in a
  // struct. A tape cached within a loop is a pointer to the cache instead.
  if (auto *EV = dyn_cast<ExtractValueInst>(V))
    V = EV->getAggregateOperand();
  auto *CB = dyn_cast<CallBase>(V);
  if (!CB || CB->getCalledFunction() != found->second->fn)
    return nullptr;
  return found->second;
}

/// Set \p reach to, for each block of \p index by its index there, which of
/// those blocks it reaches along at least one edge of \p F.
static void getReachability(const Function &F,
                            const DenseMap<const BasicBlock *, unsigned> &index,
                            SmallVectorImpl<BitVector> &reach) {
  reach.assign(index.size(), BitVector(index.size()));
  // The strongly connected components are visited after those they lead to,
  // so what the successors of a block outside of its component reach is known.
  DenseMap<const BasicBlock *, BitVector> reached;
  for (scc_iterator<const Function *> SCC = scc_begin(&F); !SCC.isAtEnd();
       ++SCC) {
    BitVector out(index.size());
    for (const BasicBlock *BB : *SCC)
      for (const BasicBlock *succ : successors(BB)) {
        auto found = index.find(succ);
        if (found != index.end())
          out.set(found->second);
        auto prior = reached.find(succ);
        if (prior != reached.end())
          out |= prior->second;
      }
    for (const BasicBlock *BB : *SCC) {
      auto found = index.find(BB);
      if (found != index.end())
        reach[found->second] = out;
      reached[BB] = out;
    }
  }
}

/// Whether no call of the function runs both the block \p BB and one of the
/// blocks \p Others, given which blocks each reaches in \p reach.
static bool isExclusiveWith(unsigned BB, ArrayRef<unsigned> Others,
                            ArrayRef<BitVector> reach) {
  for (unsigned Other : Others)
    if (BB == Other || reach[BB].test(Other) || reach[Other].test(BB))
      return false;
  return true;
}

/// Let tape values of the augmented function of \p gutils share a slot of its
/// tape when no call of the function stores more than one of them and they hold
/// the same types: either both have the same `enzyme_truetype` in
/// \p trueTypes, or both are the tape of a call of the same augmented function.
/// The augmented function may itself be differentiated, and type analysis then
/// rejects a tape field which is stored values of conflicting types. Updates
/// \p slotOf, the slot of each tape value, \p MallocTypes and \p trueTypes,
/// the LLVM type and the `enzyme_truetype` of each slot, and the tape indices
/// of \p augRet.
static void coalesceTapeSlots(const GradientUtils *gutils,
                              AugmentedReturn &augRet,
                              SmallVectorImpl<Type *> &MallocTypes,
                              SmallVectorImpl<MDNode *> &trueTypes,
                              SmallVectorImpl<unsigned> &slotOf) {
  ArrayRef<WeakTrackingVH> tapeVals = gutils->getTapeValues();
  assert(MallocTypes.size() == tapeVals.size() &&
         "expected a tape slot per tape value");

  // What tells that tape values hold the same types: their `enzyme_truetype`,
  // or the augmentation of the call whose tape they are. Null if neither.
  using SlotType = PointerUnion<const MDNode *, const AugmentedReturn *>;
  SmallVector<SlotType, 4> slotKey(trueTypes.begin(), trueTypes.end());
  for (const auto &pair : augRet.tapeIndices)
    if (pair.second >= 0 && pair.first.second == CacheType::Tape)
      if (auto *sub = getSubAugmentation(augRet, pair.first.first,
                                         tapeVals[pair.second]))
        slotKey[pair.second] = sub;

  // The block defining each tape value which may share a slot (-1 if it may
  // not), by an index, and which of those blocks each of them reaches.
  DenseMap<const BasicBlock *, unsigned> blockIndex;
  SmallVector<int, 4> blockOf(tapeVals.size(), -1);
  for (unsigned i = 0; i < tapeVals.size(); ++i)
    if (slotKey[i])
      if (auto *I = dyn_cast<Instruction>(tapeVals[i]))
        blockOf[i] = blockIndex.try_emplace(I->getParent(), blockIndex.size())
                         .first->second;
  if (blockIndex.size() < 2)
    return;
  SmallVector<BitVector, 0> reach;
  getReachability(*gutils->newFunc, blockIndex, reach);

  // The blocks defining the tape values in each slot.
  SmallVector<SmallVector<unsigned, 1>, 4> blocksIn;
  // The slots which can be shared, by LLVM type and by what they hold.
  DenseMap<std::pair<Type *, SlotType>, SmallVector<unsigned, 4>> sharable;

  for (unsigned i = 0; i < tapeVals.size(); ++i) {
    unsigned slot = blocksIn.size();
    if (blockOf[i] >= 0) {
      auto &candidates = sharable[{MallocTypes[i], slotKey[i]}];
      for (unsigned other : candidates)
        if (isExclusiveWith(blockOf[i], blocksIn[other], reach)) {
          slot = other;
          break;
        }
      if (slot == blocksIn.size())
        candidates.push_back(slot);
    }

    if (slot == blocksIn.size()) {
      blocksIn.emplace_back();
      MallocTypes[slot] = MallocTypes[i];
      trueTypes[slot] = trueTypes[i];
    }
    if (blockOf[i] >= 0)
      blocksIn[slot].push_back(blockOf[i]);
    slotOf[i] = slot;
  }
  MallocTypes.resize(blocksIn.size());
  trueTypes.resize(blocksIn.size());

  for (auto &pair : augRet.tapeIndices)
    if (pair.second >= 0)
      pair.second = slotOf[pair.second];
}

// Call a pass of a custom rule, or a wrapper of one, from a wrapper.
/// The shadows of a constant argument \p V for a rule that takes those of all
/// \p Width shadows at once.
static Value *shadowsOfConstant(IRBuilder<> &B, Value *V, unsigned Width) {
  if (Width == 1)
    return V;
  Value *Res = UndefValue::get(ArrayType::get(V->getType(), Width));
  for (unsigned W = 0; W < Width; W++)
    Res = B.CreateInsertValue(Res, V, {W});
  return Res;
}

/// What a custom rule for forward mode gets as the shadow of a constant
/// argument.
enum class ConstantShadow {
  /// Zero, as the argument is a floating-point number.
  Zero,
  /// The argument itself, as it is an integer or null.
  Itself,
  /// There is none for memory. The rule cannot be used.
  None
};

/// The same for an argument of type \p T, given what type analysis found.
static ConstantShadow forwardShadowOfConstant(Type *T, ConcreteType TT) {
  if (T->isFPOrFPVectorTy() || TT.isFloat())
    return ConstantShadow::Zero;
  // A literal 0 or null can be anything. An integer that the function does not
  // use has no known type.
  if (TT == BaseType::Integer || TT == BaseType::Anything ||
      (T->isIntOrIntVectorTy() && TT != BaseType::Pointer))
    return ConstantShadow::Itself;
  return ConstantShadow::None;
}

/// Report an error if \p F has custom rules of \p Kind, but none for \p Width
/// shadows, or one that does not belong to its augmented forward pass.
static bool reportRuleForOtherWidths(RequestContext context, Function *F,
                                     StringRef Kind, unsigned Width) {
  std::string S = "No custom rule of " + demangle(F->getName().str()) +
                  " for " + std::to_string(Width) +
                  (Width == 1 ? " shadow" : " shadows");
  std::string Others = ruleOnlyForWidths(*F, Kind, Width);
  if (!Others.empty())
    S += ": it is registered only for " + Others +
         " shadows at once (\"width_<n>\")";
  else if (Kind != "enzyme_derivative" && ruleKind(*F, Kind, Width) == Kind &&
           ruleKind(*F, "enzyme_augment", Width) != "enzyme_augment")
    S += " at once (\"width_" + std::to_string(Width) +
         "\"): only its augmented forward pass is registered";
  else
    return false;
  if (!EmitNoDerivativeError(S, F, context))
    EmitFailure("NoDerivative", F->getSubprogram(), F, S);
  return true;
}

static CallInst *createCustomRuleCall(IRBuilder<> &B, Function *F,
                                      ArrayRef<Value *> args) {
  auto cal = B.CreateCall(F, args);
  cal->setCallingConv(F->getCallingConv());
  auto AL = F->getAttributes();
  for (unsigned i = 0; i < F->arg_size(); i++) {
    for (auto attr : getPassingAttributes(AL, i))
      cal->addParamAttr(i, attr);
    if (AL.hasParamAttr(i, Attribute::StructRet))
      cal->addParamAttr(i, AL.getParamAttr(i, Attribute::StructRet));
  }
  return cal;
}

// Let the wrapper `NewF` take its arguments as `F` does, which has the same
// parameters and possibly one more, through which it returns a struct.
static void takeArgumentsLike(Function *NewF, Function *F) {
  auto AL = F->getAttributes();
  unsigned at = 0;
  for (unsigned i = 0; i < F->arg_size() && at < NewF->arg_size(); i++) {
    if (F->arg_size() != NewF->arg_size() &&
        AL.hasParamAttr(i, Attribute::StructRet))
      continue;
    for (auto attr : getPassingAttributes(AL, i))
      NewF->addParamAttr(at, attr);
    at++;
  }
}

// The same for the wrapper `NewF` of a derivative of `todiff`, which takes the
// shadow of a duplicated argument after the argument. A caller passes the
// arguments of `todiff` as it did before.
static void takeArgumentsLike(Function *NewF, Function *todiff,
                              ArrayRef<DIFFE_TYPE> constant_args) {
  auto AL = todiff->getAttributes();
  unsigned at = 0;
  for (unsigned i = 0; i < constant_args.size(); i++) {
    for (auto attr : getPassingAttributes(AL, i))
      NewF->addParamAttr(at, attr);
    at += constant_args[i] == DIFFE_TYPE::DUP_ARG ||
                  constant_args[i] == DIFFE_TYPE::DUP_NONEED
              ? 2
              : 1;
  }
}

/// The metadata with which \p F names the function for \p pass of its custom
/// rule for \p width shadows.
static std::string ruleKind(const Function &F, RulePass pass, unsigned width) {
  return ruleKind(F,
                  pass == RulePass::Augmented ? "enzyme_augment"
                  : pass == RulePass::Reverse ? "enzyme_gradient"
                                              : "enzyme_derivative",
                  width);
}

const SmallVector<ConstantShadowUse, 4> &
EnzymeLogic::getConstantShadowUses(Function *todiff, RulePass pass,
                                   ArrayRef<bool> constant, unsigned width) {
  auto rule = registeredRule(*todiff, ruleKind(*todiff, pass, width));
  auto &uses = ConstantShadowUses[{
      rule, pass, std::vector<bool>(constant.begin(), constant.end())}];
  if (rule && uses.empty())
    uses = findConstantShadowUses(
        *todiff, *rule,
        pass == RulePass::Reverse
            ? registeredRule(*todiff,
                             ruleKind(*todiff, RulePass::Augmented, width))
            : nullptr,
        constant,
        ruleTakesShadowArrays(*todiff, pass == RulePass::Forward, width) ? width
                                                                         : 1,
        pass, PPC.FAM);
  return uses;
}

/// Say what the function for \p pass of the custom rule of \p todiff does with
/// the shadow of argument \p idx, which is constant, and how to change that.
static std::string describeConstantShadow(const Function &todiff,
                                          const Function &rule, RulePass pass,
                                          unsigned idx,
                                          const ConstantShadowUse &use) {
  // Its place among the parameters of the rule. That of the argument is the one
  // before.
  unsigned place = 0;
  for (unsigned i = 0; i <= idx; i++)
    place += todiff.getArg(i)->getType()->isFPOrFPVectorTy() &&
                     pass != RulePass::Forward
                 ? 1
                 : 2;
  place--;
  std::string arg = declaredName(todiff, idx), shadow, primal;
  // The names in a wrapper that Enzyme made are not those of the program.
  if (!startsWith(rule.getName(), "fix")) {
    primal = declaredName(rule, place - 1);
    shadow = declaredName(rule, place);
  }
  std::string text;
  raw_string_ostream ss(text);
  ss << "Constant memory has no derivative, so the "
     << (pass == RulePass::Augmented ? "augmented forward pass "
         : pass == RulePass::Reverse ? "reverse pass "
                                     : "forward mode derivative ")
     << ruleName(rule) << " gets the address of "
     << (arg.empty() ? "the argument" : arg) << " itself as "
     << (shadow.empty() ? "parameter " + std::to_string(place + 1) : shadow)
     << ". ";
  bool compares = false;
  switch (use.Kind) {
  case ConstantShadowUse::Writes:
    ss << "It writes there without a check, which would change the constant "
          "memory";
    break;
  case ConstantShadowUse::Reads:
    ss << "It reads from there without a check, which would take the constant "
          "values for derivatives";
    break;
  default:
    compares = true;
    ss << "Enzyme cannot see whether it uses that as a derivative";
    if (use.Callee == ruleName(rule))
      ss << ", because it is defined elsewhere";
    else if (!use.Callee.empty())
      ss << ", because it passes the address to " << use.Callee;
    break;
  }
  if (!use.Where.empty())
    ss << " (" << use.Where << ")";
  ss << ". " << (compares ? "It has to" : "Let it") << " compare the two "
     << "addresses first";
  if (!shadow.empty() && !primal.empty())
    ss << ": if (" << shadow << " != " << primal << ")";
  return ss.str();
}

void EnzymeLogic::checkConstantShadows(RequestContext context, Function *todiff,
                                       RulePass pass,
                                       ArrayRef<DIFFE_TYPE> constant_args,
                                       unsigned width) {
  auto rule = registeredRule(*todiff, ruleKind(*todiff, pass, width));
  if (!rule)
    return;
  // The derivative can also be used without a call of the function, for example
  // that of the function given to __enzyme_autodiff.
  auto call = dyn_cast_or_null<CallBase>(context.req);
  if (call && (getFunctionFromCall(call) != todiff ||
               call->arg_size() != todiff->arg_size()))
    call = nullptr;
  SmallVector<bool, 4> constant(todiff->arg_size(), false);
  for (auto &arg : todiff->args()) {
    unsigned i = arg.getArgNo();
    if (constant_args[i] != DIFFE_TYPE::CONSTANT ||
        !arg.getType()->isPointerTy())
      continue;
    // There is nothing at a null pointer.
    constant[i] = !call || !(isa<ConstantPointerNull, UndefValue>(
                               call->getArgOperand(i)->stripPointerCasts()));
  }
  if (none_of(constant, [](bool is) { return is; }))
    return;
  auto &uses = getConstantShadowUses(todiff, pass, constant, width);
  for (unsigned i = 0; i < uses.size(); i++) {
    auto &use = uses[i];
    if (use.Kind == ConstantShadowUse::None ||
        !ReportedConstantShadows.insert({context.req, rule, i}).second)
      continue;
    const bool error = use.Kind != ConstantShadowUse::Unknown;
    std::string text =
        (error ? "Cannot use the custom rule of " : "The custom rule of ") +
        demangle(todiff->getName().str()) +
        (error ? " where " : " is used where ") + parameterName(*todiff, i) +
        " points to constant memory. " +
        describeConstantShadow(*todiff, *rule, pass, i, use);
    if (!error) {
      if (call)
        EmitWarningAlways("ConstantShadow", *call, text);
      else
        EmitWarningAlways("ConstantShadow", *todiff, text);
    } else if (!EmitNoDerivativeError(text, todiff, context))
      EmitFailure("NoDerivative", todiff->getSubprogram(), todiff, text);
  }
}

/// Whether \p arg, a pointer that \p shadow belongs to, is constant in this
/// call of a derivative: then the shadow is the argument itself. There is
/// nothing at a null pointer.
static Value *isConstantHere(IRBuilder<> &B, Value *arg, Value *shadow,
                             unsigned width) {
  if (width > 1)
    shadow = B.CreateExtractValue(shadow, {0});
  return B.CreateAnd(B.CreateICmpEQ(arg, shadow), B.CreateIsNotNull(arg));
}

/// The places, among the parameters of a derivative of \p todiff, of the
/// pointers that can turn out to be constant when it runs. The shadow of each
/// follows it. A function gets a copy of a struct passed by value, so that its
/// address says nothing.
static SmallVector<std::pair<unsigned, unsigned>, 4>
maybeConstantPointers(Function &todiff, ArrayRef<DIFFE_TYPE> constant_args) {
  SmallVector<std::pair<unsigned, unsigned>, 4> places;
  unsigned at = 0;
  for (auto &arg : todiff.args()) {
    auto type = constant_args[arg.getArgNo()];
    bool shadowed =
        type == DIFFE_TYPE::DUP_ARG || type == DIFFE_TYPE::DUP_NONEED;
    if (shadowed && arg.getType()->isPointerTy() && !arg.hasByValAttr())
      places.push_back({arg.getArgNo(), at});
    at += shadowed ? 2 : 1;
  }
  return places;
}

Function *EnzymeLogic::selectByActivity(Function *todiff, Function *active,
                                        Function *checked,
                                        ArrayRef<DIFFE_TYPE> constant_args,
                                        unsigned width) {
  if (active == checked)
    return active;
  assert(active->getFunctionType() == checked->getFunctionType());
  auto places = maybeConstantPointers(*todiff, constant_args);
  if (places.empty())
    return active;
  auto &C = todiff->getContext();
  Function *F = Function::Create(
      active->getFunctionType(), Function::LinkageTypes::InternalLinkage,
      "select_" + active->getName(), todiff->getParent());
  takeArgumentsLike(F, active);
  IRBuilder<> B(BasicBlock::Create(C, "entry", F));
  Value *constant = nullptr;
  for (auto &place : places) {
    Value *is = isConstantHere(B, F->getArg(place.second),
                               F->getArg(place.second + 1), width);
    constant = constant ? B.CreateOr(constant, is) : is;
  }
  BasicBlock *blocks[] = {BasicBlock::Create(C, "constant", F),
                          BasicBlock::Create(C, "active", F)};
  B.CreateCondBr(constant, blocks[0], blocks[1]);
  SmallVector<Value *, 4> args;
  for (auto &a : F->args())
    args.push_back(&a);
  for (auto [block, to] : {std::make_pair(blocks[0], checked),
                           std::make_pair(blocks[1], active)}) {
    B.SetInsertPoint(block);
    auto cal = createCustomRuleCall(B, to, args);
    if (F->getReturnType()->isVoidTy())
      B.CreateRetVoid();
    else
      B.CreateRet(cal);
  }
  return F;
}

Function *EnzymeLogic::checkRuleAtRunTime(Function *todiff, Function *first,
                                          bool forward,
                                          ArrayRef<DIFFE_TYPE> constant_args,
                                          unsigned width) {
  Function *F = nullptr;
  IRBuilder<> B(todiff->getContext());
  for (auto &place : maybeConstantPointers(*todiff, constant_args)) {
    unsigned i = place.first;
    SmallVector<bool, 4> constant(constant_args.size(), false);
    constant[i] = true;
    ConstantShadowUse use;
    RulePass worst = RulePass::Forward;
    for (auto pass :
         {RulePass::Augmented, RulePass::Reverse, RulePass::Forward}) {
      if ((pass == RulePass::Forward) != forward)
        continue;
      auto &uses = getConstantShadowUses(todiff, pass, constant, width);
      if (i < uses.size() && uses[i].Kind > use.Kind) {
        use = uses[i];
        worst = pass;
      }
    }
    if (use.Kind == ConstantShadowUse::None)
      continue;
    auto rule = registeredRule(*todiff, ruleKind(*todiff, worst, width));
    std::string text = demangle(todiff->getName().str()) +
                       ", which has a custom rule, is called where " +
                       parameterName(*todiff, i) +
                       " points to constant memory. " +
                       describeConstantShadow(*todiff, *rule, worst, i, use);
    if (use.Kind == ConstantShadowUse::Unknown) {
      // The passes for several shadows and for one check the same.
      if (ReportedConstantShadows.insert({nullptr, rule, i}).second)
        EmitWarningAlways("ConstantShadow", *todiff,
                          "This can happen when the program runs: ", text);
      continue;
    }
    if (!F) {
      F = Function::Create(first->getFunctionType(),
                           Function::LinkageTypes::InternalLinkage,
                           "check_" + first->getName(), todiff->getParent());
      takeArgumentsLike(F, first);
      B.SetInsertPoint(BasicBlock::Create(F->getContext(), "entry", F));
    }
    Value *arg = F->getArg(place.second), *shadow = F->getArg(place.second + 1);
    auto check = BasicBlock::Create(F->getContext(), "constant", F);
    auto next = BasicBlock::Create(F->getContext(), "next", F);
    B.CreateCondBr(isConstantHere(B, arg, shadow, width), check, next);
    B.SetInsertPoint(check);
    if (width > 1)
      shadow = B.CreateExtractValue(shadow, {0});
    ErrorIfRuntimeInactive(B, arg, shadow, ("Enzyme: " + text).c_str(),
                           DebugLoc(), &*rule->getEntryBlock().begin());
    B.CreateBr(next);
    B.SetInsertPoint(next);
  }
  if (!F)
    return first;
  SmallVector<Value *, 4> args;
  for (auto &a : F->args())
    args.push_back(&a);
  auto cal = createCustomRuleCall(B, first, args);
  if (F->getReturnType()->isVoidTy())
    B.CreateRetVoid();
  else
    B.CreateRet(cal);
  return F;
}

std::pair<Function *, Function *> EnzymeLogic::CreateAnonymousRulePasses(
    Function *todiff, const AugmentedReturn &aug, Function *rev, Type *tapeType,
    ArrayRef<DIFFE_TYPE> constant_args, DIFFE_TYPE retType, bool returnUsed,
    bool shadowReturnUsed, unsigned width) {
  auto &C = todiff->getContext();
  auto M = todiff->getParent();
  auto anonymous = getInt8PtrTy(C);
  auto pass = [&](Type *RT, ArrayRef<Type *> params, const char *name) {
    auto F = Function::Create(
        FunctionType::get(RT, params, todiff->getFunctionType()->isVarArg()),
        Function::LinkageTypes::InternalLinkage, name + todiff->getName(), M);
    takeArgumentsLike(F, todiff, constant_args);
    BasicBlock::Create(C, "entry", F);
    return F;
  };
  // An argument passed by value is gone when the reverse pass runs, unless the
  // augmented pass keeps a copy: its place among the parameters and its type.
  SmallVector<std::pair<unsigned, Type *>, 1> copies;
  {
    unsigned at = 0;
    for (unsigned i = 0; i < constant_args.size(); i++) {
      if (auto T = todiff->getParamByValType(i))
        copies.push_back({at, T});
      at += constant_args[i] == DIFFE_TYPE::DUP_ARG ||
                    constant_args[i] == DIFFE_TYPE::DUP_NONEED
                ? 2
                : 1;
    }
  }
  // The memory that holds the tape and then the copies. Null if nothing is
  // copied and the tape is a pointer or there is none.
  StructType *kept = nullptr;
  const bool hasTape = tapeType && !tapeType->isEmptyTy();
  if (!copies.empty() || (hasTape && !tapeType->isPointerTy())) {
    SmallVector<Type *, 2> fields = {hasTape ? tapeType : StructType::get(C)};
    for (auto &copy : copies)
      fields.push_back(copy.second);
    kept = StructType::get(C, fields);
  }
  auto &DL = M->getDataLayout();
  // What the augmented pass of the rule returns in place `which`.
  auto part = [&](IRBuilder<> &B, Value *all,
                  AugmentedStruct which) -> Value * {
    auto found = aug.returns.find(which);
    if (found == aug.returns.end())
      return nullptr;
    return found->second == -1
               ? all
               : B.CreateExtractValue(all, {(unsigned)found->second});
  };

  SmallVector<Type *, 3> results = {anonymous};
  SmallVector<AugmentedStruct, 2> used;
  if (returnUsed) {
    results.push_back(todiff->getReturnType());
    used.push_back(AugmentedStruct::Return);
  }
  if (shadowReturnUsed) {
    results.push_back(
        GradientUtils::getShadowType(todiff->getReturnType(), width));
    used.push_back(AugmentedStruct::DifferentialReturn);
  }
  for (auto which : used)
    if (!aug.returns.count(which))
      return {nullptr, nullptr};

  Function *fwd = pass(StructType::get(C, results),
                       aug.fn->getFunctionType()->params(), "anonaugment_");
  {
    IRBuilder<> B(&fwd->getEntryBlock());
    SmallVector<Value *, 4> args;
    for (auto &a : fwd->args())
      args.push_back(&a);
    Value *all = createCustomRuleCall(B, aug.fn, args);
    Value *tape = part(B, all, AugmentedStruct::Tape);
    if (kept) {
      auto memory = CreateAllocation(B, kept, B.getInt64(1));
      if (hasTape)
        B.CreateStore(tape, B.CreateStructGEP(kept, memory, 0));
      for (unsigned i = 0; i < copies.size(); i++)
        B.CreateMemCpy(B.CreateStructGEP(kept, memory, i + 1), Align(1),
                       fwd->getArg(copies[i].first), Align(1),
                       DL.getTypeStoreSize(copies[i].second));
      tape = B.CreatePointerCast(memory, anonymous);
    } else if (hasTape)
      tape = B.CreatePointerCast(tape, anonymous);
    else
      tape = ConstantPointerNull::get(anonymous);
    Value *res =
        B.CreateInsertValue(UndefValue::get(fwd->getReturnType()), tape, {0});
    for (unsigned i = 0; i < used.size(); i++)
      res = B.CreateInsertValue(res, part(B, all, used[i]), {i + 1});
    B.CreateRet(res);
  }

  SmallVector<Type *, 4> params(rev->getFunctionType()->param_begin(),
                                rev->getFunctionType()->param_end());
  if (tapeType)
    params.pop_back();
  params.push_back(anonymous);
  auto gradients = getDefaultFunctionTypeForGradient(todiff->getFunctionType(),
                                                     retType, constant_args,
                                                     width)
                       .second;
  Function *bwd = pass(StructType::get(C, gradients), params, "anongradient_");
  {
    IRBuilder<> B(&bwd->getEntryBlock());
    SmallVector<Value *, 4> args;
    for (auto &a : bwd->args())
      args.push_back(&a);
    Value *tape = args.pop_back_val();
    if (kept) {
      auto memory = B.CreatePointerCast(tape, getUnqual(kept));
      if (hasTape)
        tape = B.CreateLoad(tapeType, B.CreateStructGEP(kept, memory, 0));
      for (unsigned i = 0; i < copies.size(); i++) {
        auto copy = B.CreateAlloca(copies[i].second);
        copy->setAlignment(
            std::max(DL.getPrefTypeAlign(copies[i].second),
                     bwd->getParamAlign(copies[i].first).valueOrOne()));
        B.CreateMemCpy(copy, copy->getAlign(),
                       B.CreateStructGEP(kept, memory, i + 1), Align(1),
                       DL.getTypeStoreSize(copies[i].second));
        args[copies[i].first] = copy;
      }
      CreateDealloc(B, memory);
    } else if (hasTape)
      tape = B.CreatePointerCast(tape, tapeType);
    if (tapeType)
      args.push_back(hasTape ? tape : UndefValue::get(tapeType));
    auto cal = createCustomRuleCall(B, rev, args);
    Value *res = UndefValue::get(bwd->getReturnType());
    for (unsigned i = 0; i < gradients.size(); i++)
      res = B.CreateInsertValue(res, B.CreateExtractValue(cal, {i}), {i});
    B.CreateRet(res);
  }
  return {fwd, bwd};
}

//! return structtype if recursive function
const AugmentedReturn &EnzymeLogic::CreateAugmentedPrimal(
    RequestContext context, Function *todiff, DIFFE_TYPE retType,
    ArrayRef<DIFFE_TYPE> constant_args, TypeAnalysis &TA, bool returnUsed,
    bool shadowReturnUsed, const FnTypeInfo &oldTypeInfo_,
    uint8_t subsequent_calls_may_write,
    const std::vector<bool> _overwritten_args,
    const std::vector<bool> &nowrite_shadows, bool forceAnonymousTape,
    bool runtimeActivity, bool strongZero, unsigned width, bool AtomicAdd,
    bool omp, bool callerProvidesStorage, const MDNode *subsequent_write_tags,
    const DisjointViews &disjointViews,
    const std::vector<bool> &constantOriginArgs,
    const std::vector<uint64_t> &constantOriginFields) {

  TimeTraceScope timeScope("CreateAugmentedPrimal", todiff->getName());

  assert(nowrite_shadows.size() == todiff->arg_size());

  if (returnUsed)
    assert(!todiff->getReturnType()->isEmptyTy() &&
           !todiff->getReturnType()->isVoidTy());
  if (retType != DIFFE_TYPE::CONSTANT)
    assert(!todiff->getReturnType()->isEmptyTy() &&
           !todiff->getReturnType()->isVoidTy());

  FnTypeInfo oldTypeInfo = preventTypeAnalysisLoops(oldTypeInfo_, todiff);
  AugmentedCacheKey tup = {
      todiff,
      retType,
      constant_args,
      subsequent_calls_may_write,
      _overwritten_args,
      nowrite_shadows,
      returnUsed,
      shadowReturnUsed,
      oldTypeInfo,
      forceAnonymousTape,
      AtomicAdd,
      omp,
      width,
      runtimeActivity,
      strongZero,
      callerProvidesStorage,
      subsequent_write_tags,
      disjointViews,
      constantOriginArgsKey(todiff, constant_args, constantOriginArgs,
                            runtimeActivity),
      constantOriginFieldsKey(todiff, constantOriginFields, runtimeActivity)};

  if (_overwritten_args.size() != todiff->arg_size()) {
    std::string s;
    llvm::raw_string_ostream ss(s);
    ss << " overwritten_args.size() [" << _overwritten_args.size()
       << "] != todiff->arg_size()\n";
    ss << "todiff: " << *todiff << "\n";
    if (context.req) {
      ss << " at context: " << *context.req;
    } else {
      ss << *todiff << "\n";
    }
    if (EmitNoDerivativeError(ss.str(), todiff, context)) {
      auto newFunc = todiff;
      std::map<AugmentedStruct, int> returnMapping;
      returnMapping[AugmentedStruct::Return] = -1;
      return insert_or_assign<AugmentedCacheKey, AugmentedReturn>(
                 AugmentedCachedFunctions, tup,
                 AugmentedReturn(newFunc, nullptr, {}, returnMapping, {}, {},
                                 constant_args, shadowReturnUsed))
          ->second;
    }
    llvm::errs() << "mod: " << *todiff->getParent() << "\n";
    llvm::errs() << *todiff << "\n";
    llvm_unreachable(
        "attempting to differentiate function with wrong overwritten count");
  }

  assert(_overwritten_args.size() == todiff->arg_size());
  assert(constant_args.size() == todiff->getFunctionType()->getNumParams());

  auto found = AugmentedCachedFunctions.find(tup);
  if (callerProvidesStorage && found != AugmentedCachedFunctions.end() &&
      !found->second.isComplete) {
    // On a recursive edge the callee's final arena argument and ownership
    // layout are not known yet. Use its ordinary, self-owned tape variant.
    tup.callerProvidesStorage = callerProvidesStorage = false;
    found = AugmentedCachedFunctions.find(tup);
  }
  if (found != AugmentedCachedFunctions.end()) {
    checkBatchedRule(context, todiff, found->second.fn);
    checkConstantShadows(context, todiff, RulePass::Augmented, constant_args,
                         width);
    return found->second;
  }

  // A separately compiled derivative takes every constant argument as a root
  // of constant origin, and no field of another as one, so it serves only a
  // call that passes only such roots and no such fields.
  if ((EnzymeExternalAugmented || EnzymeExternalDerivativeAttributes) && !omp &&
      !forceAnonymousTape && hasExternalDerivative(todiff) &&
      tup.constantOriginArgs.empty() && tup.constantOriginFields.empty()) {
    SmallVector<CDIFFE_TYPE, 4> cargs;
    for (auto v : constant_args)
      cargs.push_back((CDIFFE_TYPE)v);
    SmallVector<uint8_t, 4> coverwritten(_overwritten_args.begin(),
                                         _overwritten_args.end());
    SmallVector<uint8_t, 4> cnowrite(nowrite_shadows.begin(),
                                     nowrite_shadows.end());
    CExternalAugmentedReturn out = {};
    bool provided =
        EnzymeExternalAugmented
            ? EnzymeExternalAugmented(
                  wrap(todiff), (CDIFFE_TYPE)retType, cargs.data(),
                  cargs.size(), returnUsed, shadowReturnUsed,
                  subsequent_calls_may_write, coverwritten.data(),
                  cnowrite.data(), cnowrite.size(), runtimeActivity,
                  strongZero, width, AtomicAdd, callerProvidesStorage, &out)
            : externalAugmentedFromAttributes(todiff, out);
    if (provided && out.fn) {
      std::map<AugmentedStruct, int> returnMapping;
      if (out.hasTape)
        returnMapping[AugmentedStruct::Tape] = out.tapeIdx;
      if (out.hasReturn)
        returnMapping[AugmentedStruct::Return] = out.returnIdx;
      if (out.hasDifferet)
        returnMapping[AugmentedStruct::DifferentialReturn] = out.differetIdx;
      // The tape of a separately compiled function is the value it returns:
      // there is no anonymous tape to load and free here.
      auto &external =
          insert_or_assign<AugmentedCacheKey, AugmentedReturn>(
              AugmentedCachedFunctions, tup,
              AugmentedReturn(cast<Function>(unwrap(out.fn)), nullptr, {},
                              returnMapping, {}, {}, constant_args,
                              shadowReturnUsed))
              ->second;
      external.usesCallerTapeArena = out.usesCallerTapeArena;
      external.external = true;
      external.isComplete = true;
      return external;
    }
  }

  TargetLibraryInfo &TLI = PPC.FAM.getResult<TargetLibraryAnalysis>(*todiff);

  // TODO make default typing (not just constant)

  const std::string augmentKind = ruleKind(*todiff, "enzyme_augment", width);
  auto md = hasMetadata(todiff, augmentKind);
  if (md &&
      !reportRuleForOtherWidths(context, todiff, "enzyme_augment", width)) {
    if (!isa<MDTuple>(md)) {
      llvm::errs() << *todiff << "\n";
      llvm::errs() << *md << "\n";
      report_fatal_error(
          "unknown augment for noninvertible function -- metadata incorrect");
    }
    auto md2 = cast<MDTuple>(md);
    assert(md2->getNumOperands() == 1);
    auto gvemd = cast<ConstantAsMetadata>(md2->getOperand(0));
    auto foundcalled = cast<Function>(gvemd->getValue());

    // The program can say that an argument may turn out to be constant when it
    // runs. Only the rule itself can handle that.
    if (runtimeActivity) {
      auto &rule = CreateAugmentedPrimal(
          context, todiff, retType, constant_args, TA, returnUsed,
          shadowReturnUsed, oldTypeInfo_, subsequent_calls_may_write,
          _overwritten_args, nowrite_shadows, forceAnonymousTape,
          /*runtimeActivity*/ false, strongZero, width, AtomicAdd, omp,
          /*callerProvidesStorage*/ false, subsequent_write_tags, disjointViews,
          constantOriginArgs, constantOriginFields);
      auto checked = rule;
      checked.fn = checkRuleAtRunTime(todiff, rule.fn, /*forward*/ false,
                                      constant_args, width);
      return insert_or_assign<AugmentedCacheKey, AugmentedReturn>(
                 AugmentedCachedFunctions, tup, std::move(checked))
          ->second;
    }

    // A rule written for one shadow is called once per shadow, each time with
    // its own tape.
    if (width > 1 &&
        !ruleTakesShadowArrays(*todiff, /*Forward*/ false, width)) {
      auto &one = CreateAugmentedPrimal(
          context, todiff, retType, constant_args, TA, returnUsed,
          shadowReturnUsed, oldTypeInfo_, subsequent_calls_may_write,
          _overwritten_args, nowrite_shadows, forceAnonymousTape,
          runtimeActivity, strongZero, /*width*/ 1, AtomicAdd, omp,
          /*callerProvidesStorage*/ false, subsequent_write_tags, disjointViews,
          constantOriginArgs, constantOriginFields);
      auto parameters = batchedRuleParameters(constant_args, /*DiffeRet*/ false,
                                              /*Tape*/ false);
      // The caller reports a rule with a wrong number of parameters, as it does
      // for one shadow.
      if (one.fn->arg_size() != parameters.size())
        return one;

      SmallVector<BatchedRuleResult, 3> results;
      std::map<AugmentedStruct, int> returnMapping;
      int tapeIndex = -2, resultIndex = -2, shadowIndex = -2;
      for (auto kind : {AugmentedStruct::Tape, AugmentedStruct::Return,
                        AugmentedStruct::DifferentialReturn}) {
        auto idx = one.returns.find(kind);
        if (idx == one.returns.end())
          continue;
        // This is how the result of a function that returns nothing is given.
        if (one.fn->getReturnType()->isVoidTy()) {
          returnMapping[kind] = -1;
          continue;
        }
        if (kind == AugmentedStruct::Tape)
          tapeIndex = idx->second;
        if (kind == AugmentedStruct::Return)
          resultIndex = idx->second;
        if (kind == AugmentedStruct::DifferentialReturn)
          shadowIndex = idx->second;
        returnMapping[kind] = one.returns.size() == 1 ? -1 : results.size();
        results.push_back({idx->second, kind != AugmentedStruct::Return});
      }
      Function *batched = createBatchedRule(
          *todiff, *one.fn, parameters, results, /*ReturnStruct*/ false, width,
          "batchaugment_" + todiff->getName());
      BatchedRules[batched] = analyzeBatchedRule(
          *this, *todiff, *one.fn, parameters, /*TakesTape*/ false, tapeIndex,
          resultIndex, shadowIndex, /*Augmented*/ nullptr,
          "augmented forward pass");
      checkBatchedRule(context, todiff, batched);
      return insert_or_assign<AugmentedCacheKey, AugmentedReturn>(
                 AugmentedCachedFunctions, tup,
                 AugmentedReturn(batched, nullptr, {}, returnMapping, {}, {},
                                 constant_args, shadowReturnUsed))
          ->second;
    }

    bool hasconstant = false;
    for (auto v : constant_args) {
      if (v == DIFFE_TYPE::CONSTANT) {
        hasconstant = true;
        break;
      }
    }

    if (hasconstant) {
      checkConstantShadows(context, todiff, RulePass::Augmented, constant_args,
                           width);
      EmitWarningAlways(
          "NoCustom", *todiff,
          "Massaging provided custom augmented forward pass to handle "
          "constant argumented");
      SmallVector<Type *, 3> dupargs;
      std::vector<DIFFE_TYPE> next_constant_args(constant_args.begin(),
                                                 constant_args.end());
      {
        auto OFT = todiff->getFunctionType();
        for (size_t act_idx = 0; act_idx < constant_args.size(); act_idx++) {
          dupargs.push_back(OFT->getParamType(act_idx));
          switch (constant_args[act_idx]) {
          case DIFFE_TYPE::OUT_DIFF:
            break;
          case DIFFE_TYPE::DUP_ARG:
          case DIFFE_TYPE::DUP_NONEED:
            dupargs.push_back(GradientUtils::getShadowType(
                OFT->getParamType(act_idx), width));
            break;
          case DIFFE_TYPE::CONSTANT:
            if (!OFT->getParamType(act_idx)->isFPOrFPVectorTy()) {
              next_constant_args[act_idx] = DIFFE_TYPE::DUP_ARG;
            } else {
              next_constant_args[act_idx] = DIFFE_TYPE::OUT_DIFF;
            }
            break;
          }
        }
      }

      auto &aug = CreateAugmentedPrimal(
          context, todiff, retType, next_constant_args, TA, returnUsed,
          shadowReturnUsed, oldTypeInfo_, subsequent_calls_may_write,
          _overwritten_args, nowrite_shadows, forceAnonymousTape,
          runtimeActivity, strongZero, width, AtomicAdd, omp,
          /*callerProvidesStorage*/ false, subsequent_write_tags, disjointViews,
          constantOriginArgs, constantOriginFields);

      FunctionType *FTy =
          FunctionType::get(aug.fn->getReturnType(), dupargs,
                            todiff->getFunctionType()->isVarArg());
      Function *NewF = Function::Create(
          FTy, Function::LinkageTypes::InternalLinkage,
          "fixaugment_" + todiff->getName(), todiff->getParent());
      takeArgumentsLike(NewF, todiff, constant_args);

      BasicBlock *BB = BasicBlock::Create(NewF->getContext(), "entry", NewF);
      IRBuilder<> bb(BB);
      auto arg = NewF->arg_begin();
      SmallVector<Value *, 3> fwdargs;
      int act_idx = 0;
      while (arg != NewF->arg_end()) {
        arg->setName("arg" + Twine(act_idx));
        fwdargs.push_back(arg);
        switch (constant_args[act_idx]) {
        case DIFFE_TYPE::OUT_DIFF:
          break;
        case DIFFE_TYPE::DUP_ARG:
        case DIFFE_TYPE::DUP_NONEED:
          arg++;
          arg->setName("arg" + Twine(act_idx) + "'");
          fwdargs.push_back(arg);
          break;
        case DIFFE_TYPE::CONSTANT:
          if (next_constant_args[act_idx] != DIFFE_TYPE::OUT_DIFF) {
            fwdargs.push_back(shadowsOfConstant(bb, arg, width));
          }
          break;
        }
        arg++;
        act_idx++;
      }
      auto cal = createCustomRuleCall(bb, aug.fn, fwdargs);

      if (NewF->getReturnType()->isEmptyTy())
        bb.CreateRet(UndefValue::get(NewF->getReturnType()));
      else if (NewF->getReturnType()->isVoidTy())
        bb.CreateRetVoid();
      else
        bb.CreateRet(cal);

      // The wrapper has the signature of the call, so record the activity of
      // the call, not the massaged activity given to the custom rule. The
      // reverse pass of a split-mode caller compares the activity of the call
      // with the one recorded here.
      return insert_or_assign<AugmentedCacheKey, AugmentedReturn>(
                 AugmentedCachedFunctions, tup,
                 AugmentedReturn(NewF, aug.tapeType, aug.tapeIndices,
                                 aug.returns, aug.overwritten_args_map,
                                 aug.can_modref_map,
                                 std::vector<DIFFE_TYPE>(constant_args.begin(),
                                                         constant_args.end()),
                                 shadowReturnUsed))
          ->second;
    }

    // A shadow may already contain the seed for the reverse pass. Overwriting
    // it here can silently zero the gradient, including in a combined call.
    auto floatAt = [&](unsigned i, int offset) {
      auto info = oldTypeInfo.Arguments.find(todiff->getArg(i));
      return info != oldTypeInfo.Arguments.end() &&
             info->second[{0, offset}].isFloat() != nullptr;
    };
    for (unsigned i : augmentedShadowWrites(*todiff, *foundcalled, width,
                                            floatAt, PPC.FAM)) {
      if (!ReportedShadowWrites.insert({foundcalled, i}).second)
        continue;
      std::string text = "The augmented forward pass " + ruleName(*foundcalled) +
                         " of the custom rule for " +
                         demangle(todiff->getName().str()) +
                         " writes to the floating-point shadow of " +
                         parameterName(*todiff, i) +
                         ". This can overwrite the incoming derivative. Read "
                         "the derivative in the reverse pass before clearing it.";
      if (auto *call = dyn_cast_or_null<CallBase>(context.req))
        EmitWarningAlways("AugmentedShadowWrite", *call, text);
      else
        EmitWarningAlways("AugmentedShadowWrite", *todiff, text);
    }

    if (foundcalled->hasStructRetAttr() && !todiff->hasStructRetAttr()) {
      SmallVector<Type *, 3> args;
      Type *sretTy = nullptr;
      {
        size_t i = 0;
        for (auto &arg : foundcalled->args()) {
          if (!foundcalled->hasParamAttribute(i, Attribute::StructRet))
            args.push_back(arg.getType());
          else {
            sretTy = foundcalled->getParamAttribute(0, Attribute::StructRet)
                         .getValueAsType();
          }
          i++;
        }
      }
      assert(foundcalled->getReturnType()->isVoidTy());
      FunctionType *FTy = FunctionType::get(
          sretTy, args, foundcalled->getFunctionType()->isVarArg());
      Function *NewF = Function::Create(
          FTy, Function::LinkageTypes::InternalLinkage,
          "fixaugment_" + foundcalled->getName(), foundcalled->getParent());
      takeArgumentsLike(NewF, foundcalled);

      BasicBlock *BB = BasicBlock::Create(NewF->getContext(), "entry", NewF);
      IRBuilder<> bb(BB);
      auto AI = bb.CreateAlloca(sretTy);
      SmallVector<Value *, 3> argVs;
      auto arg = NewF->arg_begin();
      size_t realidx = 0;
      for (size_t i = 0; i < foundcalled->arg_size(); i++) {
        if (!foundcalled->hasParamAttribute(i, Attribute::StructRet)) {
          arg->setName("arg" + Twine(realidx));
          realidx++;
          argVs.push_back(arg);
          ++arg;
        } else
          argVs.push_back(AI);
      }
      createCustomRuleCall(bb, foundcalled, argVs);

      Value *res = bb.CreateLoad(sretTy, AI);
      bb.CreateRet(res);

      todiff->setMetadata(
          augmentKind, llvm::MDTuple::get(todiff->getContext(),
                                          {llvm::ValueAsMetadata::get(NewF)}));
      foundcalled = NewF;
    }

    if (foundcalled->getReturnType() == todiff->getReturnType()) {
      std::map<AugmentedStruct, int> returnMapping;
      returnMapping[AugmentedStruct::Return] = -1;
      return insert_or_assign<AugmentedCacheKey, AugmentedReturn>(
                 AugmentedCachedFunctions, tup,
                 AugmentedReturn(foundcalled, nullptr, {}, returnMapping, {},
                                 {}, constant_args, shadowReturnUsed))
          ->second;
    }

    // A function returning void has no primal or shadow return slot, so
    // whatever its custom augmented forward pass returns is the tape (below),
    // a struct included: a C or C++ pass returns struct { double r[2]; } as
    // { double, double } on x86-64.
    StructType *ST = nullptr;
    if (!todiff->getReturnType()->isVoidTy())
      ST = dyn_cast<StructType>(foundcalled->getReturnType());
    if (ST) {
      if (ST->getNumElements() == 3) {
        std::map<AugmentedStruct, int> returnMapping;
        returnMapping[AugmentedStruct::Tape] = 0;
        returnMapping[AugmentedStruct::Return] = 1;
        returnMapping[AugmentedStruct::DifferentialReturn] = 2;
        if (ST->getTypeAtIndex(1) != todiff->getReturnType() ||
            ST->getTypeAtIndex(2) !=
                GradientUtils::getShadowType(todiff->getReturnType(), width)) {
          std::string str;
          raw_string_ostream ss(str);
          if (ST->getTypeAtIndex(1) != todiff->getReturnType())
            ss << " Custom augmented primal for function " << todiff->getName()
               << " (" << foundcalled->getName()
               << ") had struct return with type at index 1 (primal return "
                  "slot) of "
               << *ST->getTypeAtIndex(1)
               << " which did not match primal return type "
               << *todiff->getReturnType()
               << ", automatically casting one to the other\n";
          if (ST->getTypeAtIndex(2) !=
              GradientUtils::getShadowType(todiff->getReturnType(), width))
            ss << " Custom augmented primal for function " << todiff->getName()
               << " (" << foundcalled->getName()
               << ") had struct return with type at index 2 (shadow return "
                  "slot) of "
               << *ST->getTypeAtIndex(2)
               << " which did not match shadow return type "
               << *GradientUtils::getShadowType(todiff->getReturnType(), width)
               << ", automatically casting one to the other\n";
          EmitWarningAlways("RuleCast", *foundcalled, ss.str());
          Type *retTys[] = {ST->getTypeAtIndex((unsigned)0),
                            todiff->getReturnType(), todiff->getReturnType()};
          auto RT =
              StructType::get(ST->getContext(), retTys, /*isPacked*/ false);
          FunctionType *FTy =
              FunctionType::get(RT, foundcalled->getFunctionType()->params(),
                                foundcalled->getFunctionType()->isVarArg());
          Function *NewF = Function::Create(
              FTy, Function::LinkageTypes::InternalLinkage,
              "fixaugment_" + foundcalled->getName(), foundcalled->getParent());
          takeArgumentsLike(NewF, foundcalled);

          BasicBlock *BB =
              BasicBlock::Create(NewF->getContext(), "entry", NewF);
          IRBuilder<> bb(BB);
          SmallVector<Value *, 3> argVs;
          size_t realidx = 0;
          for (auto &a : NewF->args()) {
            a.setName("arg" + Twine(realidx));
            realidx++;
            argVs.push_back(&a);
          }
          auto cal = createCustomRuleCall(bb, foundcalled, argVs);

          Value *res = UndefValue::get(RT);
          res = bb.CreateInsertValue(res, bb.CreateExtractValue(cal, {0}), {0});
          for (unsigned i = 1; i <= 2; i++) {
            auto AI = bb.CreateAlloca(todiff->getReturnType());
            auto AIcast =
                bb.CreatePointerCast(AI, getUnqual(ST->getTypeAtIndex(i)));
            bb.CreateStore(bb.CreateExtractValue(cal, {i}), AIcast);
            auto ty = todiff->getReturnType();
            if (i == 2)
              ty = GradientUtils::getShadowType(ty, width);
            Value *vres = bb.CreateLoad(ty, AI);
            res = bb.CreateInsertValue(res, vres, {i});
          }
          bb.CreateRet(res);

          todiff->setMetadata(
              augmentKind,
              llvm::MDTuple::get(todiff->getContext(),
                                 {llvm::ValueAsMetadata::get(NewF)}));
          foundcalled = NewF;
        }
        return insert_or_assign<AugmentedCacheKey, AugmentedReturn>(
                   AugmentedCachedFunctions, tup,
                   AugmentedReturn(foundcalled, nullptr, {}, returnMapping, {},
                                   {}, constant_args, shadowReturnUsed))
            ->second;
      }
      if (ST->getNumElements() == 2 &&
          ST->getTypeAtIndex((unsigned)0) == todiff->getReturnType() &&
          ST->getTypeAtIndex(1) ==
              GradientUtils::getShadowType(todiff->getReturnType(), width)) {
        std::map<AugmentedStruct, int> returnMapping;
        returnMapping[AugmentedStruct::Return] = 0;
        returnMapping[AugmentedStruct::DifferentialReturn] = 1;
        return insert_or_assign<AugmentedCacheKey, AugmentedReturn>(
                   AugmentedCachedFunctions, tup,
                   AugmentedReturn(foundcalled, nullptr, {}, returnMapping, {},
                                   {}, constant_args, shadowReturnUsed))
            ->second;
      }
      if (ST->getNumElements() == 2) {
        std::map<AugmentedStruct, int> returnMapping;
        returnMapping[AugmentedStruct::Tape] = 0;
        returnMapping[AugmentedStruct::Return] = 1;
        if (ST->getTypeAtIndex(1) != todiff->getReturnType()) {
          std::string str;
          raw_string_ostream ss(str);
          ss << " Custom augmented primal for function " << todiff->getName()
             << " (" << foundcalled->getName()
             << ") had struct return with type at index 1 (primal return slot) "
                "of "
             << *ST->getTypeAtIndex(1)
             << " which did not match primal return type "
             << *todiff->getReturnType()
             << ", automatically casting one to the other\n";
          EmitWarningAlways("RuleCast", *foundcalled, ss.str());
          Type *retTys[] = {ST->getTypeAtIndex((unsigned)0),
                            todiff->getReturnType()};
          auto RT =
              StructType::get(ST->getContext(), retTys, /*isPacked*/ false);
          FunctionType *FTy =
              FunctionType::get(RT, foundcalled->getFunctionType()->params(),
                                foundcalled->getFunctionType()->isVarArg());
          Function *NewF = Function::Create(
              FTy, Function::LinkageTypes::InternalLinkage,
              "fixaugment_" + foundcalled->getName(), foundcalled->getParent());
          takeArgumentsLike(NewF, foundcalled);

          BasicBlock *BB =
              BasicBlock::Create(NewF->getContext(), "entry", NewF);
          IRBuilder<> bb(BB);
          SmallVector<Value *, 3> argVs;
          size_t realidx = 0;
          for (auto &a : NewF->args()) {
            a.setName("arg" + Twine(realidx));
            realidx++;
            argVs.push_back(&a);
          }
          auto cal = createCustomRuleCall(bb, foundcalled, argVs);

          Value *res = UndefValue::get(RT);
          res = bb.CreateInsertValue(res, bb.CreateExtractValue(cal, {0}), {0});
          for (unsigned i = 1; i <= 1; i++) {
            auto AI = bb.CreateAlloca(todiff->getReturnType());
            auto AIcast =
                bb.CreatePointerCast(AI, getUnqual(ST->getTypeAtIndex(i)));
            bb.CreateStore(bb.CreateExtractValue(cal, {i}), AIcast);
            Value *vres = bb.CreateLoad(todiff->getReturnType(), AI);
            res = bb.CreateInsertValue(res, vres, {i});
          }
          bb.CreateRet(res);

          todiff->setMetadata(
              augmentKind,
              llvm::MDTuple::get(todiff->getContext(),
                                 {llvm::ValueAsMetadata::get(NewF)}));
          foundcalled = NewF;
        }
        return insert_or_assign<AugmentedCacheKey, AugmentedReturn>(
                   AugmentedCachedFunctions, tup,
                   AugmentedReturn(foundcalled, nullptr, {}, returnMapping, {},
                                   {}, constant_args, shadowReturnUsed))
            ->second;
      }
    }

    std::map<AugmentedStruct, int> returnMapping;
    if (!foundcalled->getReturnType()->isVoidTy()) {
      llvm::errs() << " aug: todiff: " << *todiff << "\n\n"
                   << "aug foundcalled: " << *foundcalled << "\n";
      if (foundcalled->getReturnType() == todiff->getReturnType())
        returnMapping[AugmentedStruct::Return] = -1;
      else
        returnMapping[AugmentedStruct::Tape] = -1;
    }

    return insert_or_assign<AugmentedCacheKey, AugmentedReturn>(
               AugmentedCachedFunctions, tup,
               AugmentedReturn(foundcalled, nullptr, {}, returnMapping, {}, {},
                               constant_args, shadowReturnUsed))
        ->second; // dyn_cast<StructType>(st->getElementType(0)));
  }

  std::map<AugmentedStruct, int> returnMapping;

  GradientUtils *gutils = GradientUtils::CreateFromClone(
      *this, runtimeActivity, strongZero, width, todiff, TLI, TA, oldTypeInfo,
      retType, constant_args,
      /*returnUsed*/ returnUsed, /*shadowReturnUsed*/ shadowReturnUsed,
      returnMapping, omp);
  gutils->nowrite_shadows = nowrite_shadows;
  gutils->collectCallerBuffers =
      callerProvidesStorage && !omp && !hasMetadata(todiff, "enzyme_gradient");

  if (todiff->empty()) {
    std::string s;
    llvm::raw_string_ostream ss(s);
    ss << "No augmented forward pass found for " + todiff->getName();
    {
      std::string demangledName = llvm::demangle(todiff->getName().str());
      // replace all '> >' with '>>'
      size_t start = 0;
      while ((start = demangledName.find("> >", start)) != std::string::npos) {
        demangledName.replace(start, 3, ">>");
      }
      if (demangledName != todiff->getName())
        ss << "(" << demangledName << ")";
    }
    ss << "\n";
    if (context.req) {
      ss << " at context: " << *context.req;
    } else {
      ss << *todiff << "\n";
    }
    (IRBuilder<>(gutils->inversionAllocs)).CreateUnreachable();
    DeleteDeadBlock(gutils->inversionAllocs);
    clearFunctionAttributes(gutils->newFunc);
    if (EmitNoDerivativeError(ss.str(), todiff, context)) {
      auto newFunc = gutils->newFunc;
      delete gutils;
      IRBuilder<> b(&*newFunc->getEntryBlock().begin());
      RequestContext context2{nullptr, &b};
      EmitNoDerivativeError(ss.str(), todiff, context2);
      return insert_or_assign<AugmentedCacheKey, AugmentedReturn>(
                 AugmentedCachedFunctions, tup,
                 AugmentedReturn(newFunc, nullptr, {}, returnMapping, {}, {},
                                 constant_args, shadowReturnUsed))
          ->second;
    }
    llvm::errs() << "mod: " << *todiff->getParent() << "\n";
    llvm::errs() << *todiff << "\n";
    llvm_unreachable("attempting to differentiate function without definition");
  }
  gutils->AtomicAdd = AtomicAdd;
  const SmallPtrSet<BasicBlock *, 4> guaranteedUnreachable =
      getGuaranteedUnreachable(gutils->oldFunc);

  // Convert uncacheable args from the input function to the preprocessed
  // function
  std::vector<bool> _overwritten_argsPP = _overwritten_args;

  gutils->forceActiveDetection();
  checkNumberParts(gutils);
  gutils->computeGuaranteedFrees();

  CacheAnalysis CA(gutils->allocationsWithGuaranteedFree,
                   gutils->rematerializableAllocations, gutils->TR,
                   *gutils->OrigAA, gutils->oldFunc,
                   PPC.FAM.getResult<ScalarEvolutionAnalysis>(*gutils->oldFunc),
                   *gutils->OrigLI, *gutils->OrigDT, TLI, guaranteedUnreachable,
                   subsequent_calls_may_write, subsequent_write_tags,
                   _overwritten_argsPP, DerivativeMode::ReverseModePrimal, omp,
                   gutils);
  CA.disjointViews = disjointViews;
  CA.constantOriginArgs = tup.constantOriginArgs;
  CA.constantOriginFields = tup.constantOriginFields;
  const CallOverwriteMap overwritten_args_map =
      CA.compute_overwritten_args_for_callsites();
  gutils->overwritten_args_map_ptr = &overwritten_args_map;

  const std::map<Instruction *, bool> can_modref_map =
      CA.compute_uncacheable_load_map();
  gutils->can_modref_map = &can_modref_map;

  // requires is_value_needed_in_reverse, that needs unnecessaryValues
  // sets knownRecomputeHeuristic
  gutils->computeMinCache();

  // Requires knownRecomputeCache to be set as call to getContext
  // itself calls createCacheForScope
  gutils->forceAugmentedReturns();

  SmallPtrSet<const Value *, 4> unnecessaryValues;
  SmallPtrSet<const Instruction *, 4> unnecessaryInstructions;
  calculateUnusedValuesInFunction(*gutils->oldFunc, unnecessaryValues,
                                  unnecessaryInstructions, returnUsed,
                                  DerivativeMode::ReverseModePrimal, gutils,
                                  TLI, constant_args, guaranteedUnreachable);
  gutils->unnecessaryValuesP = &unnecessaryValues;

  SmallPtrSet<const Instruction *, 4> unnecessaryStores;
  calculateUnusedStoresInFunction(*gutils->oldFunc, unnecessaryStores,
                                  unnecessaryInstructions, gutils, TLI);

  insert_or_assign(AugmentedCachedFunctions, tup,
                   AugmentedReturn(gutils->newFunc, nullptr, {}, returnMapping,
                                   overwritten_args_map, can_modref_map,
                                   constant_args, shadowReturnUsed));

  auto getIndex = [&](Instruction *I, CacheType u, IRBuilder<> &B) -> unsigned {
    return gutils->getIndex(
        std::make_pair(I, u),
        AugmentedCachedFunctions.find(tup)->second.tapeIndices, B);
  };

  //! Explicitly handle all returns first to ensure that all instructions know
  //! whether or not they are used
  SmallPtrSet<Instruction *, 4> returnuses;

  for (BasicBlock &BB : *gutils->oldFunc) {
    if (auto orig_ri = dyn_cast<ReturnInst>(BB.getTerminator())) {
      auto ri = gutils->getNewFromOriginal(orig_ri);
      Value *orig_oldval = orig_ri->getReturnValue();
      Value *oldval =
          orig_oldval ? gutils->getNewFromOriginal(orig_oldval) : nullptr;
      IRBuilder<> ib(ri);
      Value *rt = UndefValue::get(gutils->newFunc->getReturnType());
      if (oldval && returnUsed) {
        assert(returnMapping.find(AugmentedStruct::Return) !=
               returnMapping.end());
        auto idx = returnMapping.find(AugmentedStruct::Return)->second;
        if (idx < 0)
          rt = oldval;
        else
          rt = ib.CreateInsertValue(rt, oldval, {(unsigned)idx});
        if (Instruction *inst = dyn_cast<Instruction>(rt)) {
          returnuses.insert(inst);
        }
      }

      auto newri = ib.CreateRet(rt);
      gutils->originalToNewFn[orig_ri] = newri;
      gutils->newToOriginalFn.erase(ri);
      gutils->newToOriginalFn[newri] = orig_ri;
      gutils->erase(ri);
    }
  }

  AdjointGenerator maker(DerivativeMode::ReverseModePrimal, gutils,
                         constant_args, retType, getIndex, overwritten_args_map,
                         &AugmentedCachedFunctions.find(tup)->second, nullptr,
                         unnecessaryValues, unnecessaryInstructions,
                         unnecessaryStores, guaranteedUnreachable);

  for (BasicBlock &oBB : *gutils->oldFunc) {
    auto term = oBB.getTerminator();
    assert(term);

    // Don't create derivatives for code that results in termination
    if (guaranteedUnreachable.find(&oBB) != guaranteedUnreachable.end()) {
      SmallVector<Instruction *, 4> toerase;

      // For having the prints still exist on bugs, check if indeed unused
      for (auto &I : oBB) {
        toerase.push_back(&I);
      }
      for (auto I : toerase) {
        maker.eraseIfUnused(*I, /*erase*/ true, /*check*/ true);
      }
      auto newBB = cast<BasicBlock>(gutils->getNewFromOriginal(&oBB));
      if (!hasTerminator(newBB)) {
        for (auto next : successors(&oBB)) {
          auto sucBB = cast<BasicBlock>(gutils->getNewFromOriginal(next));
          sucBB->removePredecessor(newBB, /*KeepOneInputPHIs*/ true);
        }
        IRBuilder<> builder(newBB);
        builder.CreateUnreachable();
      }
      continue;
    }

    if (!isa<ReturnInst>(term) && !isAnyBranch(term) &&
        !isa<SwitchInst>(term)) {
      llvm::errs() << *oBB.getParent() << "\n";
      llvm::errs() << "unknown terminator instance " << *term << "\n";
      assert(0 && "unknown terminator inst");
      llvm_unreachable("unknown terminator inst");
    }

    BasicBlock::reverse_iterator I = oBB.rbegin(), E = oBB.rend();
    ++I;
    for (; I != E; ++I) {
      maker.visit(&*I);
      assert(oBB.rend() == E);
    }
  }

  if (gutils->knownRecomputeHeuristic.size()) {
    // Even though we could simply iterate through the heuristic map,
    // we explicity iterate in order of the instructions to maintain
    // a deterministic cache ordering.
    for (auto &BB : *gutils->oldFunc)
      for (auto &I : BB) {
        auto found = gutils->knownRecomputeHeuristic.find(&I);
        if (found != gutils->knownRecomputeHeuristic.end()) {
          if (!found->second && !isa<CallInst>(&I)) {
            auto newi = gutils->getNewFromOriginal(&I);
            IRBuilder<> BuilderZ(gutils->getFirstNonPHIOrPlaceholder(
                cast<Instruction>(newi)->getNextNode()));
            gutils->cacheForReverse(BuilderZ, newi,
                                    getIndex(&I, CacheType::Self, BuilderZ));
          }
        }
      }
  }

  auto nf = gutils->newFunc;

  //! Keep track of inverted pointers we may need to return
  ValueToValueMapTy invertedRetPs;
  if (shadowReturnUsed) {
    for (BasicBlock &BB : *gutils->oldFunc) {
      if (auto ri = dyn_cast<ReturnInst>(BB.getTerminator())) {
        if (Value *orig_oldval = ri->getReturnValue()) {
          auto newri = gutils->getNewFromOriginal(ri);
          IRBuilder<> BuilderZ(newri);
          Value *invertri = nullptr;
          if (gutils->isConstantValue(orig_oldval)) {
            if (!gutils->runtimeActivity &&
                gutils->TR.anyPointer(orig_oldval)) {
              if (!isa<UndefValue>(orig_oldval) &&
                  !isa<ConstantPointerNull>(orig_oldval)) {
                std::string str =
                    gutils->mismatchedActivityMessage(*ri, *orig_oldval);
                if (CustomErrorHandler) {
                  LLVMBuilderRef BR = startCallbackBuilder(BuilderZ);
                  invertri = unwrap(CustomErrorHandler(
                      str.c_str(), wrap(ri), ErrorType::MixedActivityError,
                      gutils, wrap(orig_oldval), BR));
                  finishCallbackBuilder(BR, BuilderZ);
                } else
                  gutils->mixedActivity(*ri, orig_oldval, str);
              }
            }
          }
          if (!invertri)
            invertri = gutils->invertPointerM(orig_oldval, BuilderZ,
                                              gutils->TR.getReturnAnalysis());
          invertedRetPs[newri] = invertri;
        }
      }
    }
  }

  while (gutils->inversionAllocs->size() > 0) {
    moveBeforeInst(
        &gutils->inversionAllocs->back(),
        getFirstNonPHIOrDbgOrLifetime(&gutils->newFunc->getEntryBlock()));
  }

  (IRBuilder<>(gutils->inversionAllocs)).CreateUnreachable();
  DeleteDeadBlock(gutils->inversionAllocs);

  for (Argument &Arg : gutils->newFunc->args()) {
    if (Arg.hasAttribute(Attribute::Returned))
      Arg.removeAttr(Attribute::Returned);
    if (Arg.hasAttribute(Attribute::StructRet))
      Arg.removeAttr(Attribute::StructRet);
  }

  if (gutils->newFunc->hasFnAttribute(Attribute::OptimizeNone))
    gutils->newFunc->removeFnAttr(Attribute::OptimizeNone);

  if (gutils->newFunc->getAttributes().getRetDereferenceableBytes()) {
    gutils->newFunc->removeRetAttr(Attribute::Dereferenceable);
  }

  if (gutils->newFunc->getAttributes().getRetDereferenceableOrNullBytes()) {
    gutils->newFunc->removeRetAttr(Attribute::DereferenceableOrNull);
  }

  // TODO could keep nonnull if returning value -1
  if (gutils->newFunc->getAttributes().getRetAlignment()) {
    gutils->newFunc->removeRetAttr(Attribute::Alignment);
  }

  llvm::Attribute::AttrKind attrs[] = {
#if LLVM_VERSION_MAJOR >= 19
    llvm::Attribute::Range,
#endif
#if LLVM_VERSION_MAJOR >= 17
    llvm::Attribute::NoFPClass,
#endif
    llvm::Attribute::NoAlias,
    llvm::Attribute::NoUndef,
    llvm::Attribute::NonNull,
    llvm::Attribute::ZExt,
    llvm::Attribute::SExt,
  };
  for (auto attr : attrs) {
    if (gutils->newFunc->hasRetAttribute(attr)) {
      gutils->newFunc->removeRetAttr(attr);
    }
  }
  for (auto attr : {"enzyme_inactive", "enzyme_type"}) {
    if (gutils->newFunc->getAttributes().hasRetAttr(attr)) {
      gutils->newFunc->removeRetAttr(attr);
    }
  }

  gutils->eraseFictiousPHIs();
  gutils->separateProgramFromCaches();

  restoreArgumentPromises(gutils, constant_args);

  if (llvm::verifyFunction(*gutils->newFunc, &llvm::errs())) {
    llvm::errs() << *gutils->oldFunc << "\n";
    llvm::errs() << *gutils->newFunc << "\n";
    report_fatal_error("function failed verification (2)");
  }

  SmallVector<Type *, 4> MallocTypes;

  bool nonRecursiveUse = false;

  for (auto a : gutils->getTapeValues()) {
    MallocTypes.push_back(a->getType());
    if (auto ei = dyn_cast<ExtractValueInst>(a)) {
      auto tidx = returnMapping.find(AugmentedStruct::Tape)->second;
      if (ei->getIndices().size() == 1 && ei->getIndices()[0] == (unsigned)tidx)
        if (auto cb = dyn_cast<CallBase>(ei->getOperand(0)))
          if (gutils->newFunc == cb->getCalledFunction())
            continue;
    }
    nonRecursiveUse = true;
  }
  if (MallocTypes.size() == 0)
    nonRecursiveUse = true;
  if (!nonRecursiveUse)
    MallocTypes.clear();

  // The `enzyme_truetype` of each tape value, null if not known.
  SmallVector<MDNode *, 4> tapeTrueTypes(gutils->getTapeValues().size());
  for (const auto &pair :
       AugmentedCachedFunctions.find(tup)->second.tapeIndices)
    if (pair.second >= 0 && pair.first.second != CacheType::Tape)
      tapeTrueTypes[pair.second] = getTapeTrueType(
          gutils->getTapeValues()[pair.second], pair.first.first, gutils->TR);

  // The slot of the tape each tape value is kept in. Where tape values share a
  // slot, MallocTypes and tapeTrueTypes become those of the slots.
  SmallVector<unsigned, 4> tapeSlots(gutils->getTapeValues().size());
  for (unsigned i = 0; i < tapeSlots.size(); ++i)
    tapeSlots[i] = i;
  if (EnzymeCoalesceTape && !MallocTypes.empty())
    coalesceTapeSlots(gutils, AugmentedCachedFunctions.find(tup)->second,
                      MallocTypes, tapeTrueTypes, tapeSlots);

  Type *tapeType = StructType::get(nf->getContext(), MallocTypes);

  // A tape of one slot which tape values share stays a struct: each of the
  // values needs its own extractvalue in the reverse pass, so that
  // newToOriginalFn remains one-to-one.
  bool removeTapeStruct = MallocTypes.size() == 1 && tapeSlots.size() == 1;
  if (removeTapeStruct) {
    tapeType = MallocTypes[0];

    for (auto &entry : AugmentedCachedFunctions.find(tup)->second.tapeIndices) {
      // Negative entries <= -2 encode uncached arguments rather than physical
      // tape slots, so only rewrite physical slot index 0 to -1.
      if (entry.second >= 0)
        entry.second = -1;
    }
  }

  if (!MallocTypes.empty())
    AugmentedCachedFunctions.find(tup)->second.tapeTrueType =
        combineTapeTrueTypes(tapeTrueTypes, tapeType, removeTapeStruct,
                             nf->getParent()->getDataLayout());

  // A large tape is kept in heap memory like the tape of a recursive function,
  // so that the augmented function returns only a pointer to it. On
  // WebAssembly so is a tape that, taken by value beside the arguments and the
  // differential return, would give the reverse pass more parameters than the
  // target accepts.
  bool largeTape = false;
  if (!omp) {
    largeTape = isLargeTapeType(tapeType);
    if (!largeTape) {
      SmallVector<Type *, 8> others;
      for (auto &arg : nf->args())
        others.push_back(arg.getType());
      others.push_back(todiff->getReturnType());
      largeTape = exceedsTargetParamLimit(*nf->getParent(), others, tapeType);
    }
  }
  AugmentedCachedFunctions.find(tup)->second.largeTape = largeTape;
  bool recursive =
      AugmentedCachedFunctions.find(tup)->second.fn->getNumUses() > 0 ||
      forceAnonymousTape || largeTape;
  bool noTape = MallocTypes.size() == 0 && !forceAnonymousTape;

  StructType *sty = cast<StructType>(gutils->newFunc->getReturnType());
  SmallVector<Type *, 4> RetTypes(sty->elements().begin(),
                                  sty->elements().end());
  if (!noTape) {
    if (recursive && !omp) {
      auto size =
          gutils->newFunc->getParent()->getDataLayout().getTypeAllocSizeInBits(
              tapeType);
      if (size != 0) {
        RetTypes[returnMapping.find(AugmentedStruct::Tape)->second] =
            getDefaultAnonymousTapeType(gutils->newFunc->getContext());
      }
    }
  }

  int oldretIdx = -1;
  if (returnMapping.find(AugmentedStruct::Return) != returnMapping.end()) {
    oldretIdx = returnMapping[AugmentedStruct::Return];
  }

  if (noTape || omp) {
    auto tidx = returnMapping.find(AugmentedStruct::Tape)->second;
    if (noTape)
      returnMapping.erase(AugmentedStruct::Tape);
    if (noTape)
      AugmentedCachedFunctions.find(tup)->second.returns.erase(
          AugmentedStruct::Tape);
    if (returnMapping.find(AugmentedStruct::Return) != returnMapping.end()) {
      AugmentedCachedFunctions.find(tup)
          ->second.returns[AugmentedStruct::Return] -=
          (returnMapping[AugmentedStruct::Return] > tidx) ? 1 : 0;
      returnMapping[AugmentedStruct::Return] -=
          (returnMapping[AugmentedStruct::Return] > tidx) ? 1 : 0;
    }
    if (returnMapping.find(AugmentedStruct::DifferentialReturn) !=
        returnMapping.end()) {
      AugmentedCachedFunctions.find(tup)
          ->second.returns[AugmentedStruct::DifferentialReturn] -=
          (returnMapping[AugmentedStruct::DifferentialReturn] > tidx) ? 1 : 0;
      returnMapping[AugmentedStruct::DifferentialReturn] -=
          (returnMapping[AugmentedStruct::DifferentialReturn] > tidx) ? 1 : 0;
    }
    RetTypes.erase(RetTypes.begin() + tidx);
  } else if (recursive) {
  } else {
    RetTypes[returnMapping.find(AugmentedStruct::Tape)->second] = tapeType;
  }

  bool noReturn = RetTypes.size() == 0;
  Type *RetType = StructType::get(nf->getContext(), RetTypes);
  if (noReturn)
    RetType = Type::getVoidTy(RetType->getContext());
  if (noReturn)
    assert(noTape || omp);

  bool removeStruct = RetTypes.size() == 1;

  if (removeStruct) {
    RetType = RetTypes[0];
    for (auto &a : returnMapping) {
      a.second = -1;
    }
    for (auto &a : AugmentedCachedFunctions.find(tup)->second.returns) {
      a.second = -1;
    }
  }

  ValueToValueMapTy VMap;
  SmallVector<Type *, 4> ArgTypes;
  for (const Argument &I : nf->args()) {
    ArgTypes.push_back(I.getType());
  }

  if (omp && !noTape) {
    // see lack of struct type for openmp
    ArgTypes.push_back(getUnqual(tapeType));
    // ArgTypes.push_back(tapeType);
  }

  // gutils numbers tape values, the passes reading the tape its slots, which
  // coalesceTapeSlots may have renumbered. The caches noted here are pointers,
  // so none of them shares its slot.
  auto &augmentation = AugmentedCachedFunctions.find(tup)->second;
  auto &ownedSlots = augmentation.callerOwnedSlots;
  SmallPtrSet<CallInst *, 4> borrowedAllocations;
  if (!recursive && !noTape) {
    for (auto &candidate : gutils->callerBufferAllocations) {
      auto *alloc = dyn_cast_or_null<CallInst>((Value *)candidate.second);
      Value *field = gutils->getTapeValues()[candidate.first];
      if (alloc && field->stripPointerCasts() == alloc) {
        ownedSlots.insert(tapeSlots[candidate.first]);
        borrowedAllocations.insert(alloc);
      }
    }
  }
  augmentation.usesCallerTapeArena =
      !ownedSlots.empty() || gutils->callerTapeArena;
  augmentation.programTape = forceAnonymousTape;
  if (!noTape)
    for (const auto &field : gutils->packedTapeLayout())
      augmentation.packedTapeFields[tapeSlots[field.first]] = field.second;
  if (augmentation.usesCallerTapeArena)
    ArgTypes.push_back(getUnqual(getCallerTapeArenaType(nf->getContext())));

  // Create a new function type...
  FunctionType *FTy =
      FunctionType::get(RetType, ArgTypes, nf->getFunctionType()->isVarArg());

  // Create the new function...
  Function *NewF = Function::Create(
      FTy, nf->getLinkage(), "augmented_" + todiff->getName(), nf->getParent());

  unsigned attrIndex = 0;
  auto i = nf->arg_begin(), j = NewF->arg_begin();
  while (i != nf->arg_end()) {
    VMap[i] = j;
#if LLVM_VERSION_MAJOR > 20
    if (nf->hasParamAttribute(attrIndex, Attribute::Captures)) {
      NewF->addParamAttr(attrIndex,
                         nf->getParamAttribute(attrIndex, Attribute::Captures));
    }
#else
    if (nf->hasParamAttribute(attrIndex, Attribute::NoCapture)) {
      NewF->addParamAttr(
          attrIndex, nf->getParamAttribute(attrIndex, Attribute::NoCapture));
    }
#endif
    if (nf->hasParamAttribute(attrIndex, Attribute::NoAlias)) {
      NewF->addParamAttr(attrIndex, Attribute::NoAlias);
    }
    for (auto name : {
             "enzyme_sret",
             "enzyme_sret_v",
             "enzymejl_returnRoots",
             "enzymejl_returnRoots_v",
             "enzymejl_parmtype",
             "enzymejl_parmtype_ref",
             "enzyme_type",
             "enzymejl_sret_union_bytes",
             "enzymejl_sret_union_bytes_v",
             "enzymejl_rooted_typ",
             "enzymejl_rooted_typ_v",
         })
      if (nf->getAttributes().hasParamAttr(attrIndex, name)) {
        NewF->addParamAttr(attrIndex,
                           nf->getAttributes().getParamAttr(attrIndex, name));
      }

    j->setName(i->getName());
    ++j;
    ++i;
    ++attrIndex;
  }

  for (auto attr : {"enzyme_ta_norecur"})
    if (nf->getAttributes().hasAttributeAtIndex(AttributeList::FunctionIndex,
                                                attr)) {
      NewF->addFnAttr(
          nf->getAttributes().getAttribute(AttributeList::FunctionIndex, attr));
    }

  for (auto attr :
       {"enzyme_type", "enzymejl_parmtype", "enzymejl_parmtype_ref"})
    if (nf->getAttributes().hasAttributeAtIndex(AttributeList::ReturnIndex,
                                                attr)) {
      NewF->addAttribute(
          AttributeList::ReturnIndex,
          nf->getAttributes().getAttribute(AttributeList::ReturnIndex, attr));
    }

  SmallVector<ReturnInst *, 4> Returns;
  CloneFunctionInto(NewF, nf, VMap, CloneFunctionChangeType::LocalChangesOnly,
                    Returns, "", nullptr);
  resetClonedGUID(NewF);
  dropPreservedLinkage(NewF);

  if (gutils->callerTapeArena) {
    auto *placeholder = cast<AllocaInst>(VMap[gutils->callerTapeArena]);
    placeholder->replaceAllUsesWith(NewF->getArg(NewF->arg_size() - 1));
    placeholder->eraseFromParent();
  }

  IRBuilder<> ib(getFirstNonPHI(&NewF->getEntryBlock()));

  AllocaInst *ret = noReturn ? nullptr : ib.CreateAlloca(RetType);

  if (!noTape) {
    Value *tapeMemory;
    if (recursive && !omp) {
      auto i64 = Type::getInt64Ty(NewF->getContext());
      auto size =
          NewF->getParent()->getDataLayout().getTypeAllocSizeInBits(tapeType);
      Value *memory;
      if (size != 0) {
        CallInst *malloccall = nullptr;
        Instruction *zero = nullptr;
        tapeMemory = CreateAllocation(
            ib, tapeType, ConstantInt::get(i64, 1), "tapemem", &malloccall,
            EnzymeZeroCache ? &zero : nullptr, /*isDefault*/ true);
        // The program's tape is not the caller's pool's: the program frees it
        // where the reverse pass keeps its memory.
        if (forceAnonymousTape &&
            poolAllocationsNeedPairing(*NewF->getParent()))
          clearPoolMark(malloccall);
        memory = malloccall;
      } else {
        memory = ConstantPointerNull::get(
            getDefaultAnonymousTapeType(NewF->getContext()));
      }
      Value *Idxs[] = {
          ib.getInt32(0),
          ib.getInt32(returnMapping.find(AugmentedStruct::Tape)->second),
      };
      assert(memory);
      assert(ret);
      Value *gep = ret;
      if (!removeStruct) {
        gep = ib.CreateInBoundsGEP(RetType, ret, Idxs, "");
      }
      auto storeinst = ib.CreateStore(memory, gep);
      PostCacheStore(storeinst, ib);
    } else if (omp) {
      j->setName("tape");
      tapeMemory = j;
      // if structs were supported by openmp we could do this, but alas, no
      // IRBuilder<> B(getFirstNonPHI(&NewF->getEntryBlock()));
      // tapeMemory = B.CreateAlloca(j->getType());
      // B.CreateStore(j, tapeMemory);
    } else {
      Value *Idxs[] = {
          ib.getInt32(0),
          ib.getInt32(returnMapping.find(AugmentedStruct::Tape)->second),
      };
      tapeMemory = ret;
      if (!removeStruct) {
        tapeMemory = ib.CreateInBoundsGEP(RetType, ret, Idxs, "");
      }
      if (EnzymeZeroCache) {
        ZeroMemory(ib, tapeType, tapeMemory,
                   /*isTape*/ true);
      }
    }

    unsigned i = 0;
    for (auto v : gutils->getTapeValues()) {
      if (!isa<UndefValue>(v)) {
        if (!isa<Instruction>(VMap[v])) {
          llvm::errs() << " non constant for vmap[v=" << *v
                       << " ]= " << *VMap[v] << "\n";
        }
        auto inst = cast<Instruction>(VMap[v]);
        IRBuilder<> ib(inst->getNextNode());
        if (isa<PHINode>(inst))
          ib.SetInsertPoint(getFirstNonPHI(inst->getParent()));
        Value *Idxs[] = {ib.getInt32(0), ib.getInt32(tapeSlots[i])};
        Value *gep = tapeMemory;
        if (!removeTapeStruct) {
          gep = ib.CreateInBoundsGEP(tapeType, tapeMemory, Idxs, "");
        }
        auto storeinst = ib.CreateStore(VMap[v], gep);
        if (MDNode *MD = tapeTrueTypes[tapeSlots[i]])
          storeinst->setMetadata("enzyme_truetype", MD);
        PostCacheStore(storeinst, ib);
      }
      ++i;
    }
  } else if (!nonRecursiveUse) {
    for (auto v : gutils->getTapeValues()) {
      if (isa<UndefValue>(v))
        continue;
      auto EV = cast<ExtractValueInst>(v);
      auto EV2 = cast<ExtractValueInst>(VMap[v]);
      assert(EV->use_empty());
      EV->eraseFromParent();
      assert(EV2->use_empty());
      EV2->eraseFromParent();
    }
  }

  for (BasicBlock &BB : *nf) {
    auto ri = dyn_cast<ReturnInst>(BB.getTerminator());
    if (ri == nullptr)
      continue;
    ReturnInst *rim = cast<ReturnInst>(VMap[ri]);
    IRBuilder<> ib(rim);
    if (returnUsed) {
      Value *rv = rim->getReturnValue();
      assert(rv);
      Value *actualrv = nullptr;
      if (auto iv = dyn_cast<InsertValueInst>(rv)) {
        if (iv->getNumIndices() == 1 && (int)iv->getIndices()[0] == oldretIdx) {
          actualrv = iv->getInsertedValueOperand();
        }
      }
      if (actualrv == nullptr) {
        if (oldretIdx < 0)
          actualrv = rv;
        else
          actualrv = ib.CreateExtractValue(rv, {(unsigned)oldretIdx});
      }
      Value *gep =
          removeStruct
              ? ret
              : ib.CreateConstGEP2_32(
                    RetType, ret, 0,
                    returnMapping.find(AugmentedStruct::Return)->second, "");
      if (auto ggep = dyn_cast<GetElementPtrInst>(gep)) {
        ggep->setIsInBounds(true);
      }
      if (EnzymeFixupReturn) {
        LLVMBuilderRef BR = startCallbackBuilder(ib);
        actualrv = unwrap(EnzymeFixupReturn(BR, wrap(actualrv)));
        finishCallbackBuilder(BR, ib);
      }
      auto storeinst = ib.CreateStore(actualrv, gep);
      PostCacheStore(storeinst, ib);
    }

    if (shadowReturnUsed) {
      assert(invertedRetPs[ri]);
      Value *shadowRV = invertedRetPs[ri];

      if (!isa<UndefValue>(shadowRV)) {
        Value *gep =
            removeStruct
                ? ret
                : ib.CreateConstGEP2_32(
                      RetType, ret, 0,
                      returnMapping.find(AugmentedStruct::DifferentialReturn)
                          ->second,
                      "");
        if (auto ggep = dyn_cast<GetElementPtrInst>(gep)) {
          ggep->setIsInBounds(true);
        }
        if (!(isa<ConstantExpr>(shadowRV) || isa<ConstantData>(shadowRV) ||
              isa<ConstantAggregate>(shadowRV) ||
              isa<GlobalVariable>(shadowRV))) {
          auto found = VMap.find(shadowRV);
          assert(found != VMap.end());
          shadowRV = found->second;
        }
        if (EnzymeFixupReturn) {
          LLVMBuilderRef BR = startCallbackBuilder(ib);
          shadowRV = unwrap(EnzymeFixupReturn(BR, wrap(shadowRV)));
          finishCallbackBuilder(BR, ib);
        }
        auto storeinst = ib.CreateStore(shadowRV, gep);
        PostCacheStore(storeinst, ib);
      }
    }
    if (noReturn)
      ib.CreateRetVoid();
    else {
      ib.CreateRet(ib.CreateLoad(RetType, ret));
    }
    cast<Instruction>(VMap[ri])->eraseFromParent();
  }

  for (auto *original : borrowedAllocations) {
    auto *alloc = cast<CallInst>(VMap[original]);
    IRBuilder<> B(alloc);
    Value *slice = B.CreateCall(
        getCallerTapeReserve(*NewF->getParent()),
        {NewF->getArg(NewF->arg_size() - 1), alloc->getArgOperand(0)});
    alloc->replaceAllUsesWith(slice);
    alloc->eraseFromParent();
  }
  clearFunctionAttributes(NewF);
  PPC.LowerAllocAddr(NewF);

  if (llvm::verifyFunction(*NewF, &llvm::errs())) {
    llvm::errs() << *gutils->oldFunc << "\n";
    llvm::errs() << *NewF << "\n";
    report_fatal_error("augmented function failed verification (3)");
  }
  {
    PreservedAnalyses PA;
    PPC.FAM.invalidate(*NewF, PA);
  }

  SmallVector<CallInst *, 4> fnusers;
  // The names of the globals come from the setting that was asked for.
  SmallVector<std::pair<GlobalVariable *, DerivativeMode>, 1> gfnusers;
  for (auto user : AugmentedCachedFunctions.find(tup)->second.fn->users()) {
    if (auto CI = dyn_cast<CallInst>(user)) {
      fnusers.push_back(CI);
    } else {
      if (auto CS = dyn_cast<ConstantStruct>(user)) {
        for (auto cuser : CS->users()) {
          if (auto G = dyn_cast<GlobalVariable>(cuser)) {
            if (GradientUtils::getShadowFunctionName(
                    *todiff, DerivativeMode::ReverseModeGradient, width,
                    runtimeActivity) == G->getName()) {
              gfnusers.emplace_back(G, DerivativeMode::ReverseModeGradient);
              continue;
            }
            if (GradientUtils::getShadowFunctionName(
                    *todiff, DerivativeMode::ForwardModeSplit, width,
                    runtimeActivity) == G->getName()) {
              gfnusers.emplace_back(G, DerivativeMode::ForwardModeSplit);
              continue;
            }
          }
          llvm::errs() << *gutils->newFunc->getParent() << "\n";
          llvm::errs() << *cuser << "\n";
          llvm::errs() << *user << "\n";
          llvm_unreachable("Bad cuser of staging augmented forward fn");
        }
        continue;
      }
      llvm::errs() << *gutils->newFunc->getParent() << "\n";
      llvm::errs() << *user << "\n";
      llvm_unreachable("Bad user of staging augmented forward fn");
    }
  }
  for (auto user : fnusers) {
    if (removeStruct || !nonRecursiveUse) {
      IRBuilder<> B(user);
      SmallVector<Value *, 4> args(user->arg_begin(), user->arg_end());
      auto rep = B.CreateCall(NewF, args);
      if (!rep->getType()->isVoidTy())
        rep->takeName(user);
      rep->copyIRFlags(user);
      rep->setAttributes(user->getAttributes());
      rep->setCallingConv(user->getCallingConv());
      rep->setTailCallKind(user->getTailCallKind());
      rep->setDebugLoc(gutils->getNewFromOriginal(user->getDebugLoc()));
      assert(user);
      SmallVector<ExtractValueInst *, 4> torep;
      for (auto u : user->users()) {
        assert(u);
        if (auto ei = dyn_cast<ExtractValueInst>(u)) {
          torep.push_back(ei);
        }
      }
      for (auto ei : torep) {
        ei->replaceAllUsesWith(rep);
        ei->eraseFromParent();
      }
      if (user->getParent()->getParent() == gutils->newFunc)
        gutils->erase(user);
      else
        user->eraseFromParent();
    } else {
      user->setCalledFunction(NewF);
    }
  }
  PPC.AlwaysInline(NewF);
  auto Arch = llvm::Triple(NewF->getParent()->getTargetTriple()).getArch();
  if (Arch == Triple::nvptx || Arch == Triple::nvptx64)
    PPC.ReplaceReallocs(NewF, /*mem2reg*/ true);

  AugmentedCachedFunctions.find(tup)->second.fn = NewF;
  if ((recursive && nonRecursiveUse) || (omp && !noTape))
    AugmentedCachedFunctions.find(tup)->second.tapeType = tapeType;
  AugmentedCachedFunctions.find(tup)->second.primalUnnecessaryValues.insert(
      unnecessaryValues.begin(), unnecessaryValues.end());
  AugmentedCachedFunctions.find(tup)->second.primalKnownRecomputeHeuristic =
      gutils->knownRecomputeHeuristic;
  AugmentedCachedFunctions.find(tup)->second.isComplete = true;

  for (auto pair : gfnusers) {
    auto GV = pair.first;
    GV->setName("_tmp");
    auto R = gutils->GetOrCreateShadowFunction(
        context, *this, TLI, TA, todiff, pair.second, runtimeActivity,
        gutils->strongZero, width, gutils->AtomicAdd);
    SmallVector<std::pair<ConstantExpr *, bool>, 1> users;
    GV->replaceAllUsesWith(ConstantExpr::getPointerCast(R, GV->getType()));
    GV->eraseFromParent();
  }

  {
    PreservedAnalyses PA;
    PPC.FAM.invalidate(*gutils->newFunc, PA);
  }

  Function *tempFunc = gutils->newFunc;
  delete gutils;
  tempFunc->eraseFromParent();

  // Do not run post processing optimizations if the body of an openmp
  // parallel so the adjointgenerator can successfully extract the allocation
  // and frees and hoist them into the parent. Optimizing before then may
  // make the IR different to traverse, and thus impossible to find the allocs.
  if (PostOpt && !omp)
    PPC.optimizeIntermediate(NewF);
  if (EnzymePrint)
    llvm::errs() << *NewF << "\n";
  return AugmentedCachedFunctions.find(tup)->second;
}

void createTerminator(DiffeGradientUtils *gutils, BasicBlock *oBB,
                      DIFFE_TYPE retType, bool returnPrimal,
                      bool returnShadow) {
  TypeResults &TR = gutils->TR;
  ReturnInst *inst = dyn_cast<ReturnInst>(oBB->getTerminator());
  // In forward mode we only need to update the return value
  if (inst == nullptr)
    return;

  ReturnInst *newInst = cast<ReturnInst>(gutils->getNewFromOriginal(inst));
  BasicBlock *nBB = newInst->getParent();
  assert(nBB);
  IRBuilder<> nBuilder(nBB);
  nBuilder.setFastMathFlags(getFast());

  SmallVector<Value *, 2> retargs;

  Value *toret = UndefValue::get(gutils->newFunc->getReturnType());

  Value *invertedPtr = nullptr;

  if (retType != DIFFE_TYPE::CONSTANT) {
    auto ret = inst->getOperand(0);
    Type *rt = ret->getType();
    while (auto AT = dyn_cast<ArrayType>(rt))
      rt = AT->getElementType();
    bool floatLike = rt->isFPOrFPVectorTy();
    if (!floatLike && TR.getReturnAnalysis().Inner0().isPossiblePointer()) {
      if (gutils->isConstantValue(ret)) {
        if (!gutils->runtimeActivity && TR.anyPointer(ret)) {
          if (!isa<UndefValue>(ret) && !isa<ConstantPointerNull>(ret)) {
            std::string str = gutils->mismatchedActivityMessage(*inst, *ret);
            if (CustomErrorHandler) {
              LLVMBuilderRef BR = startCallbackBuilder(nBuilder);
              invertedPtr = unwrap(CustomErrorHandler(
                  str.c_str(), wrap(inst), ErrorType::MixedActivityError,
                  gutils, wrap(ret), BR));
              finishCallbackBuilder(BR, nBuilder);
            } else
              gutils->mixedActivity(*inst, ret, str);
          }
        }
      }
    }
  }

  Value *primal = nullptr;
  Value *shadow = nullptr;

  if (returnPrimal) {
    auto ret = inst->getOperand(0);
    primal = gutils->getNewFromOriginal(ret);
  }
  if (returnShadow) {
    auto ret = inst->getOperand(0);
    Type *rt = ret->getType();
    while (auto AT = dyn_cast<ArrayType>(rt))
      rt = AT->getElementType();
    bool floatLike = rt->isFPOrFPVectorTy();

    if (!floatLike && TR.getReturnAnalysis().Inner0().isPossiblePointer()) {
      shadow = invertedPtr ? invertedPtr
                           : gutils->invertPointerM(ret, nBuilder,
                                                    TR.getReturnAnalysis());
    } else if (!gutils->isConstantValue(ret)) {
      assert(!invertedPtr);
      shadow = gutils->diffe(ret, nBuilder);
    } else {
      shadow = invertedPtr ? invertedPtr
                           : gutils->invertPointerM(ret, nBuilder,
                                                    TR.getReturnAnalysis());
    }
  }

  if (primal && shadow) {
    toret = nBuilder.CreateInsertValue(toret, primal, 0);
    toret = nBuilder.CreateInsertValue(toret, shadow, 1);
  } else if (primal) {
    toret = primal;
  } else if (shadow) {
    toret = shadow;
  } else {
    gutils->erase(gutils->getNewFromOriginal(inst));
    nBuilder.CreateRetVoid();
    return;
  }

  gutils->erase(newInst);
  nBuilder.CreateRet(toret);
  return;
}

Value *selectByWidth(IRBuilder<> &B, DiffeGradientUtils *gutils, Value *cond,
                     Value *tval, Value *fval) {
  auto width = gutils->getWidth();
  if (width == 1) {
    return B.CreateSelect(cond, tval, fval);
  }
  Value *res = UndefValue::get(tval->getType());

  for (unsigned int i = 0; i < width; ++i) {
    auto ntval = GradientUtils::extractMeta(B, tval, i);
    auto nfval = GradientUtils::extractMeta(B, fval, i);
    res = B.CreateInsertValue(res, B.CreateSelect(cond, ntval, nfval), {i});
  }
  return res;
}

// An integer argument is passed with a shadow, because it may hold an address.
// If this function uses it as a number, the caller receives no derivative. It
// stops with an error if it knows that the integer holds a number. If it does
// not, because the integer comes from memory and the function is called through
// a pointer, for example, only this function can tell. Nothing is lost for a
// constant argument: it is its own shadow, or a number in it has the shadow
// -0.0 (`markConstantNumbers`).
static void errorIfAdjointIsLost(DiffeGradientUtils *gutils, Argument &arg,
                                 IRBuilder<> &B) {
  Type *T = arg.getType();
  unsigned bits = T->getPrimitiveSizeInBits();
  if (!T->isIntOrIntVectorTy() || bits % 8 != 0 ||
      !gutils->differentials.count(&arg))
    return;
  IRBuilder<>::FastMathFlagGuard guard(B);
  B.clearFastMathFlags();
  auto &DL = gutils->newFunc->getParent()->getDataLayout();
  Type *I = B.getIntNTy(bits);
  Constant *zero = Constant::getNullValue(I);
  TypeTree TT = gutils->TR.query(&arg);
  auto parts = numberParts(TT, bits / 8, DL);
  if (parts.empty())
    parts.emplace_back(0, bits / 8);
  Value *adjoint = gutils->diffe(&arg, B);
  Value *primal = B.CreateBitCast(gutils->getNewFromOriginal(&arg), I);
  Value *shadow = gutils->invertPointerM(&arg, B);
  Value *lost = B.getFalse();
  for (unsigned i = 0; i < gutils->getWidth(); i++) {
    Value *a = adjoint, *s = shadow;
    if (gutils->getWidth() > 1) {
      a = B.CreateExtractValue(a, {i});
      s = B.CreateExtractValue(s, {i});
    }
    a = B.CreateBitCast(a, I);
    s = B.CreateBitCast(s, I);
    Value *constant =
        B.CreateAnd(B.CreateICmpEQ(s, primal), B.CreateICmpNE(primal, zero));
    Value *present = B.getFalse();
    for (auto part : parts) {
      APInt sign = signOfPart(part.second, bits, DL);
      unsigned size = (part.second - part.first) * 8;
      unsigned last = sign.logBase2();
      APInt mask = APInt::getBitsSet(bits, last + 1 - size, last + 1);
      constant = B.CreateOr(
          constant, B.CreateICmpEQ(B.CreateAnd(s, ConstantInt::get(I, mask)),
                                   ConstantInt::get(I, sign)));
      // The adjoint can be -0.0, too.
      present = B.CreateOr(
          present,
          B.CreateICmpNE(B.CreateAnd(a, ConstantInt::get(I, mask & ~sign)),
                         zero));
    }
    // The shadow may be undefined where no derivative arrives.
    lost = B.CreateLogicalOr(
        lost, B.CreateLogicalAnd(present, B.CreateNot(constant)));
  }
  std::string s;
  raw_string_ostream ss(s);
  ss << "The derivative of the number in an integer argument would be lost: "
     << arg << " of " << arg.getParent()->getName()
     << ". The function was called through a pointer, for example, and its "
        "caller cannot receive that derivative. Pass the number itself, or its "
        "address.";
  ErrorIf(B, lost, ss.str(), *arg.getParent()->getEntryBlock().begin(), gutils);
}

void createInvertedTerminator(DiffeGradientUtils *gutils,
                              ArrayRef<DIFFE_TYPE> argTypes, BasicBlock *oBB,
                              AllocaInst *retAlloca, AllocaInst *dretAlloca,
                              unsigned extraArgs, DIFFE_TYPE retType) {
  LoopContext loopContext;
  BasicBlock *BB = cast<BasicBlock>(gutils->getNewFromOriginal(oBB));
  bool inLoop = gutils->getContext(BB, loopContext);
  BasicBlock *BB2 = gutils->reverseBlocks[BB].back();
  assert(BB2);
  IRBuilder<> Builder(BB2);
  Builder.setFastMathFlags(getFast());

  std::map<BasicBlock *, SmallVector<BasicBlock *, 4>> targetToPreds;
  for (auto pred : predecessors(BB)) {
    targetToPreds[gutils->getReverseOrLatchMerge(pred, BB)].push_back(pred);
  }
  // Finding the last iteration of a loop that exits to this block can branch,
  // to read the incoming value of a phi. What follows goes where those branches
  // join.
  BB2 = gutils->reverseBlocks[BB].back();
  Builder.SetInsertPoint(BB2);

  if (targetToPreds.size() == 0) {
    SmallVector<Value *, 4> retargs;

    if (retAlloca) {
      auto result = Builder.CreateLoad(retAlloca->getAllocatedType(), retAlloca,
                                       "retreload");
      // TODO reintroduce invariant load/group
      // result->setMetadata(LLVMContext::MD_invariant_load,
      // MDNode::get(retAlloca->getContext(), {}));
      retargs.push_back(result);
    }

    if (dretAlloca) {
      auto result = Builder.CreateLoad(dretAlloca->getAllocatedType(),
                                       dretAlloca, "dretreload");
      // TODO reintroduce invariant load/group
      // result->setMetadata(LLVMContext::MD_invariant_load,
      // MDNode::get(dretAlloca->getContext(), {}));
      retargs.push_back(result);
    }

    for (auto &I : gutils->oldFunc->args()) {
      if (gutils->isConstantValue(&I))
        continue;
      if (argTypes[I.getArgNo()] == DIFFE_TYPE::OUT_DIFF)
        retargs.push_back(gutils->diffe(&I, Builder));
      else if (argTypes[I.getArgNo()] == DIFFE_TYPE::DUP_ARG)
        errorIfAdjointIsLost(gutils, I, Builder);
    }

    if (gutils->newFunc->getReturnType()->isVoidTy()) {
      assert(retargs.size() == 0);
      Builder.CreateRetVoid();
      return;
    }

    Value *toret = UndefValue::get(gutils->newFunc->getReturnType());
    for (unsigned i = 0; i < retargs.size(); ++i) {
      unsigned idx[] = {i};
      toret = Builder.CreateInsertValue(toret, retargs[i], idx);
    }
    Builder.CreateRet(toret);
    return;
  }

  // PHINodes to replace that will contain true iff the predecessor was given
  // basicblock
  MapVector<BasicBlock *, PHINode *> replacePHIs;
  SmallVector<SelectInst *, 4> selects;

  IRBuilder<> phibuilder(BB2);
  bool setphi = false;

  // We force loads of all phi nodes at once, to ensure correct results in the
  // case that one phi node depends on others.
  SmallVector<std::tuple<PHINode *, Value *, Type *>, 1> phis;

  // Ensure phi values have their derivatives propagated
  for (auto I = oBB->begin(), E = oBB->end(); I != E; ++I) {
    PHINode *orig = dyn_cast<PHINode>(&*I);
    if (orig == nullptr)
      break;
    if (gutils->isConstantInstruction(orig) ||
        isReturnedWithoutAdjoint(*orig, retType))
      continue;

    size_t size = 1;
    if (orig->getType()->isSized())
      size = (gutils->newFunc->getParent()->getDataLayout().getTypeSizeInBits(
                  orig->getType()) +
              7) /
             8;

    auto PNtypeT = gutils->TR.query(orig);
    if (orig->getType()->isAggregateType())
      setUnknownFloats(PNtypeT, orig->getType(),
                       gutils->newFunc->getParent()->getDataLayout());
    auto PNtype = PNtypeT[{-1}];

    // TODO remove explicit type check and only use PNtype
    if (!gutils->TR.anyFloat(orig, /*anythingIsFloat*/ false) ||
        orig->getType()->isPointerTy())
      continue;

    Type *PNfloatType = PNtype.isFloat();
    if (!PNfloatType) {
      // Try to use the 0-th elem for all elems
      PNtype = PNtypeT[{0}];
      bool legal = true;
      for (size_t i = 1; i < size; i++) {
        if (!PNtypeT[{(int)i}].isFloat())
          continue;
        PNtype.checkedOrIn(PNtypeT[{(int)i}], /*pointerIntSame*/ true, legal);
        if (!legal) {
          break;
        }
      }
      if (legal) {
        PNfloatType = PNtype.isFloat();
        if (!PNfloatType) {
          if (looseTypeAnalysis) {
            if (orig->getType()->isFPOrFPVectorTy())
              PNfloatType = orig->getType()->getScalarType();
            if (orig->getType()->isIntOrIntVectorTy())
              continue;
          }
        }
      }
    }
    if (!PNfloatType) {
      std::string str;
      raw_string_ostream ss(str);
      ss << "Cannot deduce type of phi " << *orig << PNtypeT.str()
         << " sz: " << size << "\n";
      EmitNoTypeError(ss.str(), *orig, gutils, Builder);
      continue;
    }

    auto prediff = gutils->diffe(orig, Builder);
    bool handled = false;

    SmallVector<Instruction *, 4> activeUses;
    for (auto u : orig->users()) {
      if (!gutils->isConstantInstruction(cast<Instruction>(u)))
        activeUses.push_back(cast<Instruction>(u));
      else if (retType == DIFFE_TYPE::OUT_DIFF && isa<ReturnInst>(u))
        activeUses.push_back(cast<Instruction>(u));
    }
    if (activeUses.size() == 1 && inLoop &&
        gutils->getNewFromOriginal(orig->getParent()) == loopContext.header &&
        loopContext.exitBlocks.size() == 1) {
      auto L = gutils->OrigLI->getLoopFor(orig->getParent());
      SmallVector<BasicBlock *, 1> Latches;
      L->getLoopLatches(Latches);
      bool allIncoming = true;
      for (auto Latch : Latches) {
        if (activeUses[0] != orig->getIncomingValueForBlock(Latch)) {
          allIncoming = false;
          break;
        }
      }
      if (allIncoming) {
        for (auto u : activeUses[0]->users()) {
          auto UI = cast<Instruction>(u);
          if (UI != orig && L->contains(UI) &&
              (!gutils->isConstantInstruction(UI) ||
               (retType == DIFFE_TYPE::OUT_DIFF && isa<ReturnInst>(UI)))) {
            allIncoming = false;
            break;
          }
        }
      }
      if (allIncoming) {
        if (auto SI = dyn_cast<SelectInst>(activeUses[0])) {
          for (int i = 0; i < 2; i++) {
            if (SI->getOperand(i + 1) == orig) {
              auto oval = orig->getIncomingValueForBlock(
                  gutils->getOriginalFromNew(loopContext.preheader));
              BasicBlock *pred = loopContext.preheader;
              if (replacePHIs.find(pred) == replacePHIs.end()) {
                replacePHIs[pred] = Builder.CreatePHI(
                    Type::getInt1Ty(pred->getContext()), 1, "replacePHI");
                if (!setphi) {
                  phibuilder.SetInsertPoint(replacePHIs[pred]);
                  setphi = true;
                }
              }

              auto ddiff = gutils->diffe(SI, Builder);
              gutils->setDiffe(
                  SI,
                  selectByWidth(Builder, gutils, replacePHIs[pred],
                                Constant::getNullValue(prediff->getType()),
                                ddiff),
                  Builder);
              handled = true;
              if (!gutils->isConstantValue(oval)) {
                BasicBlock *REB =
                    gutils->reverseBlocks[*loopContext.exitBlocks.begin()]
                        .back();
                IRBuilder<> EB(REB);
                if (hasTerminator(REB))
                  EB.SetInsertPoint(REB->getTerminator());

                auto index = gutils->getOrInsertConditionalIndex(
                    gutils->getNewFromOriginal(SI->getOperand(0)), loopContext,
                    i == 1);
                Value *sdif = selectByWidth(
                    Builder, gutils,
                    Builder.CreateICmpEQ(
                        gutils->lookupM(index, EB),
                        Constant::getNullValue(index->getType())),
                    ddiff, Constant::getNullValue(ddiff->getType()));

                auto dif =
                    selectByWidth(Builder, gutils, replacePHIs[pred], sdif,
                                  Constant::getNullValue(prediff->getType()));
                auto addedSelects =
                    gutils->addToDiffe(oval, dif, Builder, PNfloatType);

                for (auto select : addedSelects)
                  selects.push_back(select);
              }
              break;
            }
          }
        }
        if (auto BO = dyn_cast<BinaryOperator>(activeUses[0])) {

          if (BO->getOpcode() == Instruction::FDiv &&
              gutils->adjointType(BO) == BO->getType() &&
              BO->getOperand(0) == orig) {

            auto oval = orig->getIncomingValueForBlock(
                gutils->getOriginalFromNew(loopContext.preheader));
            BasicBlock *pred = loopContext.preheader;
            if (replacePHIs.find(pred) == replacePHIs.end()) {
              replacePHIs[pred] = Builder.CreatePHI(
                  Type::getInt1Ty(pred->getContext()), 1, "replacePHI");
              if (!setphi) {
                phibuilder.SetInsertPoint(replacePHIs[pred]);
                setphi = true;
              }
            }

            auto ddiff = gutils->diffe(BO, Builder);
            gutils->setDiffe(
                BO,
                selectByWidth(Builder, gutils, replacePHIs[pred],
                              Constant::getNullValue(prediff->getType()),
                              ddiff),
                Builder);
            handled = true;

            if (!gutils->isConstantValue(oval)) {

              BasicBlock *REB =
                  gutils->reverseBlocks[*loopContext.exitBlocks.begin()].back();
              IRBuilder<> EB(REB);
              if (hasTerminator(REB))
                EB.SetInsertPoint(REB->getTerminator());

              auto product = gutils->getOrInsertTotalMultiplicativeProduct(
                  gutils->getNewFromOriginal(BO->getOperand(1)), loopContext);
              Value *lproduct = gutils->lookupM(product, EB);

              // The product is one scalar for every direction of a batched
              // derivative, so divide each direction's adjoint by it.
              auto rule = [&](Value *ddiff) {
                return createDivision(Builder, ddiff, lproduct);
              };
              auto dif = selectByWidth(
                  Builder, gutils, replacePHIs[pred],
                  gutils->applyChainRule(BO->getType(), Builder, rule, ddiff),
                  Constant::getNullValue(prediff->getType()));
              auto addedSelects =
                  gutils->addToDiffe(oval, dif, Builder, PNfloatType);

              for (auto select : addedSelects)
                selects.push_back(select);
            }
          }
        }
      }
    }
    if (!handled) {
      gutils->setDiffe(
          orig, Constant::getNullValue(gutils->getShadowType(orig->getType())),
          Builder);
      phis.emplace_back(orig, prediff, PNfloatType);
    }
  }

  // A switch can have several edges from the same predecessor. LLVM requires
  // the same incoming value on those edges, and replacePHIs has one condition
  // per block. Add the adjoint once for that condition.
  SmallSetVector<BasicBlock *, 4> phiPreds;
  if (!phis.empty())
    phiPreds.insert(pred_begin(oBB), pred_end(oBB));
  for (auto &&[orig, prediff, PNfloatType] : phis) {
    for (BasicBlock *opred : phiPreds) {
      auto oval = orig->getIncomingValueForBlock(opred);
      if (gutils->isConstantValue(oval)) {
        continue;
      }

      if (orig->getNumIncomingValues() == 1) {
        gutils->addToDiffe(oval, prediff, Builder, PNfloatType);
      } else {
        BasicBlock *pred = cast<BasicBlock>(gutils->getNewFromOriginal(opred));
        if (replacePHIs.find(pred) == replacePHIs.end()) {
          replacePHIs[pred] = Builder.CreatePHI(
              Type::getInt1Ty(pred->getContext()), 1, "replacePHI");
          if (!setphi) {
            phibuilder.SetInsertPoint(replacePHIs[pred]);
            setphi = true;
          }
        }
        auto dif = selectByWidth(Builder, gutils, replacePHIs[pred], prediff,
                                 Constant::getNullValue(prediff->getType()));
        auto addedSelects = gutils->addToDiffe(oval, dif, Builder, PNfloatType);

        for (auto select : addedSelects)
          selects.push_back(select);
      }
    }
  }
  if (!setphi) {
    phibuilder.SetInsertPoint(Builder.GetInsertBlock(),
                              Builder.GetInsertPoint());
  }

  if (inLoop && BB == loopContext.header) {
    std::map<BasicBlock *, SmallVector<BasicBlock *, 4>> targetToPreds;
    for (auto pred : predecessors(BB)) {
      if (pred == loopContext.preheader)
        continue;
      targetToPreds[gutils->getReverseOrLatchMerge(pred, BB)].push_back(pred);
    }

    assert(targetToPreds.size() &&
           "only loops with one backedge are presently supported");

    Value *av = phibuilder.CreateLoad(loopContext.var->getType(),
                                      loopContext.antivaralloc);
    Value *phi =
        phibuilder.CreateICmpEQ(av, Constant::getNullValue(av->getType()));
    Value *nphi = phibuilder.CreateNot(phi);

    for (auto pair : replacePHIs) {
      Value *replaceWith = nullptr;

      if (pair.first == loopContext.preheader) {
        replaceWith = phi;
      } else {
        replaceWith = nphi;
      }

      pair.second->replaceAllUsesWith(replaceWith);
      pair.second->eraseFromParent();
    }
    BB2 = gutils->reverseBlocks[BB].back();
    Builder.SetInsertPoint(BB2);

    Builder.CreateCondBr(
        phi, gutils->getReverseOrLatchMerge(loopContext.preheader, BB),
        targetToPreds.begin()->first);

  } else {
    MapVector<BasicBlock *, std::vector<std::pair<BasicBlock *, BasicBlock *>>>
        phiTargetToPreds;
    for (auto pair : replacePHIs) {
      phiTargetToPreds[pair.first].emplace_back(pair.first, BB);
    }
    BasicBlock *fakeTarget = nullptr;
    for (auto pred : predecessors(BB)) {
      if (phiTargetToPreds.find(pred) != phiTargetToPreds.end())
        continue;
      if (fakeTarget == nullptr)
        fakeTarget = pred;
      phiTargetToPreds[fakeTarget].emplace_back(pred, BB);
    }
    gutils->branchToCorrespondingTarget(BB, phibuilder, phiTargetToPreds,
                                        &replacePHIs);

    MapVector<BasicBlock *, std::vector<std::pair<BasicBlock *, BasicBlock *>>>
        targetToPreds;
    for (auto pred : predecessors(BB)) {
      targetToPreds[gutils->getReverseOrLatchMerge(pred, BB)].emplace_back(pred,
                                                                           BB);
    }
    BB2 = gutils->reverseBlocks[BB].back();
    Builder.SetInsertPoint(BB2);
    gutils->branchToCorrespondingTarget(BB, Builder, targetToPreds);
  }

  // Optimize select of not to just be a select with operands switched
  for (SelectInst *select : selects) {
    if (BinaryOperator *bo = dyn_cast<BinaryOperator>(select->getCondition())) {
      if (bo->getOpcode() == BinaryOperator::Xor) {
        if (isa<ConstantInt>(bo->getOperand(0)) &&
            cast<ConstantInt>(bo->getOperand(0))->isOne()) {
          select->setCondition(bo->getOperand(1));
          auto tmp = select->getTrueValue();
          select->setTrueValue(select->getFalseValue());
          select->setFalseValue(tmp);
          if (bo->getNumUses() == 0)
            bo->eraseFromParent();
        } else if (isa<ConstantInt>(bo->getOperand(1)) &&
                   cast<ConstantInt>(bo->getOperand(1))->isOne()) {
          select->setCondition(bo->getOperand(0));
          auto tmp = select->getTrueValue();
          select->setTrueValue(select->getFalseValue());
          select->setFalseValue(tmp);
          if (bo->getNumUses() == 0)
            bo->eraseFromParent();
        }
      }
    }
  }
}

// A combined derivative frees each bounded loop cache it allocates before it
// returns. Reserve those caches from the derivative's tape arena instead,
// which the arena releases at the return, so a derivative makes a few chunk
// allocations rather than one malloc and one free per cached value and loop
// entry. Only a cache of numbers whose allocation and single free carry the
// matching enzyme_cache_alloc/enzyme_cache_free tag qualifies: the allocation
// is then the cache's only storage (never reallocated) and its free its only
// release, and no pointer shares the arena's chunks with numbers.
static void reserveCombinedCachesFromArena(GradientUtils *gutils) {
  Function *F = gutils->newFunc;
  auto releases = [](Metadata *op) {
    return cast<ConstantInt>(
               cast<ConstantAsMetadata>(cast<MDNode>(op)->getOperand(0))
                   ->getValue())
        ->isOne();
  };
  std::map<Metadata *, SmallVector<CallInst *, 1>> frees;
  SmallVector<std::pair<CallInst *, Metadata *>, 8> mallocs;
  for (auto &BB : *F)
    for (auto &I : BB) {
      auto *CI = dyn_cast<CallInst>(&I);
      if (!CI)
        continue;
      if (auto *MD = hasMetadata(CI, "enzyme_cache_free")) {
        Metadata *op = MD->getOperand(0);
        if (releases(op))
          frees[op].push_back(CI);
      }
      auto *callee = CI->getCalledFunction();
      if (!callee || callee->getName() != "malloc" || CI->arg_size() != 1 ||
          !CI->getArgOperand(0)->getType()->isIntegerTy(64) ||
          CI->getType() != getInt8PtrTy(F->getContext()) ||
          hasMetadata(CI, "enzyme_ompfor") ||
          !hasMetadata(CI, "enzyme_cache_pointer_free"))
        continue;
      if (auto *MD = hasMetadata(CI, "enzyme_cache_alloc")) {
        Metadata *op = MD->getOperand(0);
        if (releases(op))
          mallocs.emplace_back(CI, op);
      }
    }
  for (auto &pair : mallocs) {
    CallInst *alloc = pair.first;
    auto &found = frees[pair.second];
    if (found.size() != 1)
      continue;
    CallInst *release = found.front();
    auto *freeFn = release->getCalledFunction();
    if (!freeFn || freeFn->getName() != "free")
      continue;
    IRBuilder<> B(alloc);
    Value *slice =
        B.CreateCall(getCallerTapeReserve(*F->getParent()),
                     {gutils->getOrCreateCallerTapeArena(),
                      alloc->getArgOperand(0)});
    alloc->replaceAllUsesWith(slice);
    alloc->eraseFromParent();
    release->eraseFromParent();
    found.clear();
  }
}

Function *EnzymeLogic::CreatePrimalAndGradient(
    RequestContext context, const ReverseCacheKey &&prevkey, TypeAnalysis &TA,
    const AugmentedReturn *augmenteddata, bool omp) {

  TimeTraceScope timeScope("CreatePrimalAndGradient",
                           prevkey.todiff->getName());

  assert(prevkey.mode == DerivativeMode::ReverseModeCombined ||
         prevkey.mode == DerivativeMode::ReverseModeGradient);

  FnTypeInfo oldTypeInfo =
      preventTypeAnalysisLoops(prevkey.typeInfo, prevkey.todiff);
  auto key = prevkey.replaceTypeInfo(oldTypeInfo);
  key.constantOriginArgs =
      constantOriginArgsKey(key.todiff, key.constant_args,
                            key.constantOriginArgs, key.runtimeActivity);
  key.constantOriginFields = constantOriginFieldsKey(
      key.todiff, key.constantOriginFields, key.runtimeActivity);
  if (augmenteddata && augmenteddata->usesCallerTapeArena)
    key.callerStorageLayout = augmenteddata;

  if (key.retType != DIFFE_TYPE::CONSTANT)
    assert(!key.todiff->getReturnType()->isVoidTy());

  if (!isMemFreeLibMFunction(getFuncName(key.todiff)))
    assert(key.overwritten_args.size() == key.todiff->arg_size());

  Function *prevFunction = nullptr;
  if (ReverseCachedFunctions.find(key) != ReverseCachedFunctions.end()) {
    prevFunction = ReverseCachedFunctions.find(key)->second;
    if (!hasMetadata(prevFunction, "enzyme_placeholder")) {
      checkBatchedRule(context, key.todiff, prevFunction);
      if (key.mode != DerivativeMode::ReverseModeGradient)
        checkConstantShadows(context, key.todiff, RulePass::Augmented,
                             key.constant_args, key.width);
      checkConstantShadows(context, key.todiff, RulePass::Reverse,
                           key.constant_args, key.width);
      return prevFunction;
    }
    if (augmenteddata && !augmenteddata->isComplete)
      return prevFunction;
  }

  if (key.returnUsed) {
    assert(key.mode == DerivativeMode::ReverseModeCombined &&
           "primal return is only supported in combined reverse mode");
    assert(!key.todiff->getReturnType()->isVoidTy() &&
           "cannot return primal result of void-returning function");
  }

  {
    // The reverse pass of a separately compiled augmented forward pass can
    // only come from where that one came from.
    bool externalAugmented = augmenteddata && augmenteddata->external;
    bool mayAsk =
        !prevFunction && !omp && !key.forceAnonymousTape &&
        hasExternalDerivative(key.todiff) && key.constantOriginArgs.empty() &&
        key.constantOriginFields.empty() &&
        (key.mode == DerivativeMode::ReverseModeCombined || externalAugmented);
    Function *provided = nullptr;
    if (EnzymeExternalGradient && (mayAsk || externalAugmented)) {
      SmallVector<CDIFFE_TYPE, 4> cargs;
      for (auto v : key.constant_args)
        cargs.push_back((CDIFFE_TYPE)v);
      SmallVector<uint8_t, 4> coverwritten(key.overwritten_args.begin(),
                                           key.overwritten_args.end());
      provided = cast_or_null<Function>(unwrap(EnzymeExternalGradient(
          wrap(key.todiff), (CDIFFE_TYPE)key.retType, cargs.data(),
          cargs.size(), key.returnUsed, key.shadowReturnUsed,
          (CDerivativeMode)key.mode, key.subsequent_calls_may_write,
          coverwritten.data(), key.runtimeActivity, key.strongZero, key.width,
          key.freeMemory, key.AtomicAdd, wrap(key.additionalType),
          externalAugmented ? wrap(augmenteddata->fn) : nullptr)));
    } else if (mayAsk || externalAugmented) {
      provided = externalDerivativeNamed(
          key.todiff, externalAugmented ? "enzyme_external_reverse"
                                        : "enzyme_external_combined");
    }
    if (provided)
      return insert_or_assign2<ReverseCacheKey, Function *>(
                 ReverseCachedFunctions, key, provided)
          ->second;
    if (externalAugmented) {
      std::string s;
      llvm::raw_string_ostream ss(s);
      ss << "No reverse pass was provided for the separately compiled "
            "augmented forward pass "
         << augmenteddata->fn->getName() << " of " << key.todiff->getName();
      if (context.req)
        ss << " at context: " << *context.req;
      std::string msg = ss.str();
      EmitFailure("NoExternalReverse", key.todiff->getSubprogram(), key.todiff,
                  msg);
      return nullptr;
    }
  }

  TargetLibraryInfo &TLI =
      PPC.FAM.getResult<TargetLibraryAnalysis>(*key.todiff);

  // TODO change this to go by default function type assumptions
  bool hasconstant = false;
  for (auto v : key.constant_args) {
    if (v == DIFFE_TYPE::CONSTANT) {
      hasconstant = true;
      break;
    }
  }

  const std::string gradientKind =
      ruleKind(*key.todiff, "enzyme_gradient", key.width);
  if (hasMetadata(key.todiff, gradientKind) &&
      !reportRuleForOtherWidths(context, key.todiff, "enzyme_gradient",
                                key.width)) {
    std::set<llvm::Type *> seen;
    DIFFE_TYPE subretType = whatType(key.todiff->getReturnType(),
                                     DerivativeMode::ReverseModeGradient,
                                     /*intAreConstant*/ false, seen);
    if (key.todiff->getReturnType()->isVoidTy() ||
        key.todiff->getReturnType()->isEmptyTy())
      subretType = DIFFE_TYPE::CONSTANT;

    if (subretType == DIFFE_TYPE::OUT_DIFF &&
        key.retType == DIFFE_TYPE::CONSTANT) {
      hasconstant = true;
    } else if (subretType != key.retType) {
      std::string str;
      raw_string_ostream ss(str);
      ss << "The required return activity calling into function: "
         << key.todiff->getName() << " was " << to_string(key.retType)
         << " but the assumed (default) return activity was "
         << to_string(subretType) << "\n";
      if (context.req) {
        ss << " at context: " << *context.req;
      }
      if (EmitNoDerivativeError(ss.str(), key.todiff, context)) {
        return nullptr;
      }
    }

    if (key.mode == DerivativeMode::ReverseModeCombined) {
      auto res = getDefaultFunctionTypeForGradient(
          key.todiff->getFunctionType(),
          /*retType*/ key.retType, key.constant_args, key.width);

      // A caller that uses the original value reads it before the gradients.
      SmallVector<Type *, 4> outs;
      if (key.returnUsed)
        outs.push_back(key.todiff->getReturnType());
      outs.append(res.second.begin(), res.second.end());

      Type *FRetTy = outs.empty()
                         ? Type::getVoidTy(key.todiff->getContext())
                         : StructType::get(key.todiff->getContext(), outs);

      FunctionType *FTy = FunctionType::get(
          FRetTy, res.first, key.todiff->getFunctionType()->isVarArg());

      Function *NewF = Function::Create(
          FTy, Function::LinkageTypes::InternalLinkage,
          "fixgradient_" + key.todiff->getName(), key.todiff->getParent());
      takeArgumentsLike(NewF, key.todiff, key.constant_args);

      size_t argnum = 0;
      for (Argument &Arg : NewF->args()) {
        Arg.setName("arg" + Twine(argnum));
        ++argnum;
      }

      BasicBlock *BB = BasicBlock::Create(NewF->getContext(), "entry", NewF);
      IRBuilder<> bb(BB);

      std::vector<bool> nowrite_shadows(key.todiff->arg_size(), false);
      auto &aug = CreateAugmentedPrimal(
          context, key.todiff, key.retType, key.constant_args, TA,
          key.returnUsed, key.shadowReturnUsed, key.typeInfo,
          key.subsequent_calls_may_write, key.overwritten_args, nowrite_shadows,
          /*forceAnonymousTape*/ false, key.runtimeActivity, key.strongZero,
          key.width, key.AtomicAdd, omp, /*callerProvidesStorage*/ false,
          key.subsequent_write_tags, key.disjointViews, key.constantOriginArgs,
          key.constantOriginFields);

      SmallVector<Value *, 4> fwdargs;
      for (auto &a : NewF->args())
        fwdargs.push_back(&a);
      if (key.retType == DIFFE_TYPE::OUT_DIFF)
        fwdargs.pop_back();
      auto cal = createCustomRuleCall(bb, aug.fn, fwdargs);

      Value *primal = nullptr;
      if (key.returnUsed) {
        auto found = aug.returns.find(AugmentedStruct::Return);
        assert(found != aug.returns.end());
        primal = found->second == -1
                     ? (Value *)cal
                     : bb.CreateExtractValue(cal, (unsigned)found->second);
      }

      llvm::Value *tape = nullptr;

      if (aug.returns.find(AugmentedStruct::Tape) != aug.returns.end()) {
        auto tapeIdx = aug.returns.find(AugmentedStruct::Tape)->second;
        tape = (tapeIdx == -1) ? cal : bb.CreateExtractValue(cal, tapeIdx);
        if (tape->getType()->isEmptyTy())
          tape = UndefValue::get(tape->getType());
      }

      if (aug.tapeType) {
        assert(tape);
        auto tapep = bb.CreatePointerCast(
            tape, getPointerType(
                      aug.tapeType,
                      cast<PointerType>(tape->getType())->getAddressSpace()));
        auto truetape = bb.CreateLoad(aug.tapeType, tapep, "tapeld");
        truetape->setMetadata("enzyme_mustcache",
                              MDNode::get(truetape->getContext(), {}));
        if (aug.tapeTrueType)
          truetape->setMetadata("enzyme_truetype", aug.tapeTrueType);

        if (key.freeMemory) {
          auto size = NewF->getParent()->getDataLayout().getTypeAllocSizeInBits(
              aug.tapeType);
          if (size != 0) {
            CreateDealloc(bb, tape);
          }
        }
        tape = truetape;
      }

      auto revfn = CreatePrimalAndGradient(
          context,
          (ReverseCacheKey){.todiff = key.todiff,
                            .retType = key.retType,
                            .constant_args = key.constant_args,
                            .overwritten_args = key.overwritten_args,
                            .returnUsed = false,
                            .shadowReturnUsed = false,
                            .mode = DerivativeMode::ReverseModeGradient,
                            .width = key.width,
                            .freeMemory = key.freeMemory,
                            .AtomicAdd = key.AtomicAdd,
                            .additionalType = tape ? tape->getType() : nullptr,
                            .forceAnonymousTape = key.forceAnonymousTape,
                            .typeInfo = key.typeInfo,
                            .runtimeActivity = key.runtimeActivity,
                            .strongZero = key.strongZero},
          TA, &aug, omp);

      SmallVector<Value *, 4> revargs;
      for (auto &a : NewF->args()) {
        revargs.push_back(&a);
      }
      if (tape) {
        revargs.push_back(tape);
      }
      if (!revfn->getFunctionType()->isVarArg() &&
          revfn->getFunctionType()->getNumParams() != revargs.size()) {
        llvm::errs() << " todiff: " << *key.todiff << "\n";
        llvm::errs() << " revfn: " << *revfn << "\n";
        llvm::errs() << " NewF: " << *NewF << "\n";
        llvm::errs() << " key rettype: " << to_string(key.retType) << "\n";
        for (auto arg : revargs) {
          llvm::errs() << " + revarg: " << *arg << "\n";
        }
      }
      auto revcal = createCustomRuleCall(bb, revfn, revargs);

      // Both passes were checked for this call. Another one needs what either
      // of them does.
      for (Function *pass : {aug.fn, revfn}) {
        auto batched = BatchedRules.find(pass);
        if (batched != BatchedRules.end())
          BatchedRules[NewF].Conflicts.append(batched->second.Conflicts);
      }

      if (primal) {
        Value *ret = bb.CreateInsertValue(UndefValue::get(FRetTy), primal, {0});
        for (unsigned i = 0; i < res.second.size(); i++)
          ret = bb.CreateInsertValue(ret, bb.CreateExtractValue(revcal, {i}),
                                     {i + 1});
        bb.CreateRet(ret);
      } else if (NewF->getReturnType()->isEmptyTy()) {
        bb.CreateRet(UndefValue::get(NewF->getReturnType()));
      } else if (NewF->getReturnType()->isVoidTy()) {
        bb.CreateRetVoid();
      } else {
        bb.CreateRet(revcal);
      }

      return insert_or_assign2<ReverseCacheKey, Function *>(
                 ReverseCachedFunctions, key, NewF)
          ->second;
    }

    // A rule written for one shadow is called once per shadow, each time with
    // the tape that its augmented forward pass returned for that shadow.
    if (key.width > 1 && !key.returnUsed && key.freeMemory &&
        !ruleTakesShadowArrays(*key.todiff, /*Forward*/ false, key.width)) {
      Type *tapeType = nullptr;
      if (key.additionalType) {
        auto tapes = dyn_cast<ArrayType>(key.additionalType);
        if (!tapes || tapes->getNumElements() != key.width) {
          // The augmented forward pass was not called once per shadow.
          std::string s =
              "Cannot use the custom rule of " +
              llvm::demangle(key.todiff->getName().str()) +
              " for several shadows at once (enzyme_width): its augmented "
              "forward pass has the wrong number of parameters";
          if (!EmitNoDerivativeError(s, key.todiff, context))
            EmitFailure("NoDerivative", key.todiff->getSubprogram(), key.todiff,
                        s);
          auto res = getDefaultFunctionTypeForGradient(
              key.todiff->getFunctionType(), key.retType, key.constant_args,
              key.width);
          res.first.push_back(key.additionalType);
          Type *RetTy =
              res.second.empty()
                  ? Type::getVoidTy(key.todiff->getContext())
                  : StructType::get(key.todiff->getContext(), {res.second});
          Function *NewF = Function::Create(
              FunctionType::get(RetTy, res.first, false),
              Function::LinkageTypes::InternalLinkage,
              "badgradient_" + key.todiff->getName(), key.todiff->getParent());
          IRBuilder<> bb(BasicBlock::Create(NewF->getContext(), "entry", NewF));
          bb.CreateUnreachable();
          return insert_or_assign2<ReverseCacheKey, Function *>(
                     ReverseCachedFunctions, key, NewF)
              ->second;
        }
        tapeType = tapes->getElementType();
      }
      // Which augmented forward pass is given does not matter to the reverse
      // pass of a rule, so the one for all shadows will do.
      Function *one = CreatePrimalAndGradient(
          context,
          (ReverseCacheKey){.todiff = key.todiff,
                            .retType = key.retType,
                            .constant_args = key.constant_args,
                            .subsequent_calls_may_write =
                                key.subsequent_calls_may_write,
                            .overwritten_args = key.overwritten_args,
                            .returnUsed = false,
                            .shadowReturnUsed = false,
                            .mode = DerivativeMode::ReverseModeGradient,
                            .width = 1,
                            .freeMemory = key.freeMemory,
                            .AtomicAdd = key.AtomicAdd,
                            .additionalType = tapeType,
                            .forceAnonymousTape = key.forceAnonymousTape,
                            .typeInfo = key.typeInfo,
                            .runtimeActivity = key.runtimeActivity,
                            .strongZero = key.strongZero},
          TA, augmenteddata, omp);
      auto parameters = batchedRuleParameters(
          key.constant_args, key.retType == DIFFE_TYPE::OUT_DIFF,
          tapeType != nullptr);
      if (!one || one->arg_size() != parameters.size())
        return one;

      SmallVector<BatchedRuleResult, 3> results;
      if (auto ST = dyn_cast<StructType>(one->getReturnType()))
        for (unsigned i = 0; i < ST->getNumElements(); i++)
          results.push_back({(int)i, /*PerShadow*/ true});
      Function *batched =
          createBatchedRule(*key.todiff, *one, parameters, results,
                            /*ReturnStruct*/ !results.empty(), key.width,
                            "batchgradient_" + key.todiff->getName());
      auto augmented = augmenteddata ? BatchedRules.find(augmenteddata->fn)
                                     : BatchedRules.end();
      BatchedRules[batched] = analyzeBatchedRule(
          *this, *key.todiff, *one, parameters, tapeType != nullptr,
          /*TapeIndex*/ -2, /*ResultIndex*/ -2, /*ShadowIndex*/ -2,
          augmented == BatchedRules.end() ? nullptr : &augmented->second,
          "reverse pass");
      checkBatchedRule(context, key.todiff, batched);
      return insert_or_assign2<ReverseCacheKey, Function *>(
                 ReverseCachedFunctions, key, batched)
          ->second;
    }

    auto md = key.todiff->getMetadata(gradientKind);
    if (!isa<MDTuple>(md)) {
      llvm::errs() << *key.todiff << "\n";
      llvm::errs() << *md << "\n";
      report_fatal_error(
          "unknown gradient for noninvertible function -- metadata incorrect");
    }
    auto md2 = cast<MDTuple>(md);
    assert(md2->getNumOperands() == 1);
    auto gvemd = cast<ConstantAsMetadata>(md2->getOperand(0));
    auto foundcalled = cast<Function>(gvemd->getValue());

    // A C or C++ reverse pass whose gradients do not fit in registers returns
    // them through an sret pointer (three doubles on x86-64, any struct above
    // eight bytes on Windows). Give it the by-value form the rest of this
    // function expects, as the enzyme_augment path does for an augmented
    // forward pass, and record the wrapper so later lookups reuse it.
    if (!key.todiff->hasStructRetAttr()) {
      int sretIdx = -1;
      for (unsigned i = 0; i < foundcalled->arg_size(); i++)
        if (foundcalled->hasParamAttribute(i, Attribute::StructRet)) {
          sretIdx = (int)i;
          break;
        }
      if (sretIdx != -1 && foundcalled->getReturnType()->isVoidTy()) {
        Type *sretTy =
            foundcalled->getParamAttribute(sretIdx, Attribute::StructRet)
                .getValueAsType();
        SmallVector<Type *, 4> args;
        for (unsigned i = 0; i < foundcalled->arg_size(); i++)
          if ((int)i != sretIdx)
            args.push_back(foundcalled->getFunctionType()->getParamType(i));
        FunctionType *FTy = FunctionType::get(
            sretTy, args, foundcalled->getFunctionType()->isVarArg());
        Function *NewF = Function::Create(
            FTy, Function::LinkageTypes::InternalLinkage,
            "fixgradient_" + foundcalled->getName(), foundcalled->getParent());
        takeArgumentsLike(NewF, foundcalled);

        BasicBlock *BB = BasicBlock::Create(NewF->getContext(), "entry", NewF);
        IRBuilder<> bb(BB);
        auto AI = bb.CreateAlloca(sretTy);
        SmallVector<Value *, 4> argVs;
        auto arg = NewF->arg_begin();
        size_t realidx = 0;
        for (unsigned i = 0; i < foundcalled->arg_size(); i++) {
          if ((int)i == sretIdx) {
            argVs.push_back(bb.CreatePointerBitCastOrAddrSpaceCast(
                AI, foundcalled->getFunctionType()->getParamType(i)));
          } else {
            arg->setName("arg" + Twine(realidx));
            realidx++;
            argVs.push_back(arg);
            ++arg;
          }
        }
        createCustomRuleCall(bb, foundcalled, argVs);
        bb.CreateRet(bb.CreateLoad(sretTy, AI));

        key.todiff->setMetadata(
            gradientKind,
            llvm::MDTuple::get(key.todiff->getContext(),
                               {llvm::ValueAsMetadata::get(NewF)}));
        foundcalled = NewF;
      }
    }

    if (hasconstant) {
      checkConstantShadows(context, key.todiff, RulePass::Reverse,
                           key.constant_args, key.width);
      EmitWarning("NoCustom", *key.todiff,
                  "Massaging provided custom reverse pass");
      SmallVector<Type *, 3> dupargs;
      std::vector<DIFFE_TYPE> next_constant_args(key.constant_args);
      {
        auto OFT = key.todiff->getFunctionType();
        for (size_t act_idx = 0; act_idx < key.constant_args.size();
             act_idx++) {
          dupargs.push_back(OFT->getParamType(act_idx));
          switch (key.constant_args[act_idx]) {
          case DIFFE_TYPE::OUT_DIFF:
            break;
          case DIFFE_TYPE::DUP_ARG:
          case DIFFE_TYPE::DUP_NONEED:
            dupargs.push_back(GradientUtils::getShadowType(
                OFT->getParamType(act_idx), key.width));
            break;
          case DIFFE_TYPE::CONSTANT:
            if (!OFT->getParamType(act_idx)->isFPOrFPVectorTy()) {
              next_constant_args[act_idx] = DIFFE_TYPE::DUP_ARG;
            } else {
              next_constant_args[act_idx] = DIFFE_TYPE::OUT_DIFF;
            }
            break;
          }
        }
      }

      auto nextRetType = key.retType;
      if (nextRetType == DIFFE_TYPE::CONSTANT &&
          subretType == DIFFE_TYPE::OUT_DIFF) {
        nextRetType = DIFFE_TYPE::OUT_DIFF;
      }

      auto revfn = CreatePrimalAndGradient(
          context,
          (ReverseCacheKey){.todiff = key.todiff,
                            .retType = nextRetType,
                            .constant_args = next_constant_args,
                            .overwritten_args = key.overwritten_args,
                            .returnUsed = key.returnUsed,
                            .shadowReturnUsed = false,
                            .mode = DerivativeMode::ReverseModeGradient,
                            .width = key.width,
                            .freeMemory = key.freeMemory,
                            .AtomicAdd = key.AtomicAdd,
                            .additionalType = key.additionalType,
                            .forceAnonymousTape = key.forceAnonymousTape,
                            .typeInfo = key.typeInfo,
                            .runtimeActivity = key.runtimeActivity,
                            .strongZero = key.strongZero},
          TA, augmenteddata, omp);

      {
        auto arg = revfn->arg_begin();
        for (auto cidx : next_constant_args) {
          arg++;
          if (cidx == DIFFE_TYPE::DUP_ARG || cidx == DIFFE_TYPE::DUP_NONEED)
            arg++;
        }
        if (nextRetType != key.retType) {
          arg++;
        }
        while (arg != revfn->arg_end()) {
          dupargs.push_back(arg->getType());
          arg++;
        }
      }

      // revfn returns, after any leading entries, the gradient of every
      // argument next_constant_args makes active. The caller reads one entry
      // per argument it made active, in order, so keep the leading entries and
      // the gradients of key's OUT_DIFF arguments, and drop those of the
      // constant arguments made active above.
      Type *RetTy = revfn->getReturnType();
      SmallVector<unsigned, 4> keep;
      bool selectGradients = false;
      if (auto ST = dyn_cast<StructType>(RetTy)) {
        size_t nactive = 0;
        for (auto cidx : next_constant_args)
          if (cidx == DIFFE_TYPE::OUT_DIFF)
            nactive++;
        if (ST->getNumElements() >= nactive) {
          unsigned lead = ST->getNumElements() - nactive;
          for (unsigned i = 0; i < lead; i++)
            keep.push_back(i);
          unsigned gidx = lead;
          for (size_t i = 0; i < next_constant_args.size(); i++) {
            if (next_constant_args[i] != DIFFE_TYPE::OUT_DIFF)
              continue;
            if (key.constant_args[i] == DIFFE_TYPE::OUT_DIFF)
              keep.push_back(gidx);
            gidx++;
          }
          if (keep.size() != ST->getNumElements()) {
            selectGradients = true;
            SmallVector<Type *, 4> kept;
            for (auto i : keep)
              kept.push_back(ST->getElementType(i));
            RetTy = kept.empty() ? Type::getVoidTy(ST->getContext())
                                 : StructType::get(ST->getContext(), kept);
          }
        }
      }

      FunctionType *FTy = FunctionType::get(
          RetTy, dupargs, revfn->getFunctionType()->isVarArg());
      Function *NewF = Function::Create(
          FTy, Function::LinkageTypes::InternalLinkage,
          "fixgradient_" + key.todiff->getName(), key.todiff->getParent());
      takeArgumentsLike(NewF, key.todiff, key.constant_args);

      BasicBlock *BB = BasicBlock::Create(NewF->getContext(), "entry", NewF);
      IRBuilder<> bb(BB);
      auto arg = NewF->arg_begin();
      SmallVector<Value *, 3> revargs;
      size_t act_idx = 0;
      while (act_idx != key.constant_args.size()) {
        arg->setName("arg" + Twine(act_idx));
        revargs.push_back(arg);
        switch (key.constant_args[act_idx]) {
        case DIFFE_TYPE::OUT_DIFF:
          break;
        case DIFFE_TYPE::DUP_ARG:
        case DIFFE_TYPE::DUP_NONEED:
          arg++;
          arg->setName("arg" + Twine(act_idx) + "'");
          revargs.push_back(arg);
          break;
        case DIFFE_TYPE::CONSTANT:
          if (next_constant_args[act_idx] != DIFFE_TYPE::OUT_DIFF) {
            revargs.push_back(shadowsOfConstant(bb, arg, key.width));
          }
          break;
        }
        arg++;
        act_idx++;
      }
      size_t pa = 0;
      if (nextRetType != key.retType) {
        revargs.push_back(getUndefinedValueForType(
            *revfn->getParent(),
            GradientUtils::getShadowType(key.todiff->getReturnType(),
                                         key.width),
            /*forceZero*/ true));
      }
      while (arg != NewF->arg_end()) {
        revargs.push_back(arg);
        arg->setName("postarg" + Twine(pa));
        pa++;
        arg++;
      }
      auto cal = createCustomRuleCall(bb, revfn, revargs);

      if (NewF->getReturnType()->isEmptyTy())
        bb.CreateRet(UndefValue::get(NewF->getReturnType()));
      else if (NewF->getReturnType()->isVoidTy())
        bb.CreateRetVoid();
      else if (selectGradients) {
        Value *out = UndefValue::get(NewF->getReturnType());
        for (unsigned j = 0; j < keep.size(); j++)
          out = bb.CreateInsertValue(out, bb.CreateExtractValue(cal, {keep[j]}),
                                     {j});
        bb.CreateRet(out);
      } else
        bb.CreateRet(cal);

      return insert_or_assign2<ReverseCacheKey, Function *>(
                 ReverseCachedFunctions, key, NewF)
          ->second;
    }

    if (!key.returnUsed && key.freeMemory) {
      auto res =
          getDefaultFunctionTypeForGradient(key.todiff->getFunctionType(),
                                            /*retType*/ key.retType, key.width);
      Type *diffeRetTy =
          GradientUtils::getShadowType(key.todiff->getReturnType(), key.width);
      assert(augmenteddata);
      bool badDiffRet = false;
      bool hasTape = true;
      // The tape is the reverse pass's last parameter, or its last several
      // when the C ABI passes the tape's struct in several registers.
      unsigned tapeArg = res.first.size();
      auto &RDL = key.todiff->getParent()->getDataLayout();
      CustomTapeABI tapeABI = CustomTapeABI::Invalid;
      if (key.additionalType != nullptr && foundcalled->arg_size() > tapeArg)
        tapeABI = customTapeABI(RDL, foundcalled, tapeArg, key.additionalType);
      if (tapeABI != CustomTapeABI::Invalid) {
        res.first.push_back(key.additionalType);
        if (key.retType == DIFFE_TYPE::OUT_DIFF) {
          if ((foundcalled->arg_begin() + (tapeArg - 1))->getType() !=
              diffeRetTy)
            badDiffRet = true;
        }
      } else if (foundcalled->arg_size() == res.first.size() &&
                 key.additionalType == nullptr) {
        if (key.retType == DIFFE_TYPE::OUT_DIFF) {
          auto lastarg = foundcalled->arg_end();
          lastarg--;
          if (lastarg->getType() != diffeRetTy)
            badDiffRet = true;
        }
        hasTape = false;
        // res.first.push_back(StructType::get(todiff->getContext(), {}));
      } else {
        std::string s;
        llvm::raw_string_ostream ss(s);
        ss << "Bad function type of custom reverse pass for function "
           << key.todiff->getName() << " of type "
           << *key.todiff->getFunctionType() << "\n";
        ss << "  expected gradient function to have argument types [";
        bool seen = false;
        for (auto a : res.first) {
          if (seen)
            ss << ", ";
          seen = true;
          ss << *a;
        }
        if (key.additionalType) {
          if (seen)
            ss << ", /*tapeType=*/";
          ss << *key.additionalType;
        }
        ss << "]\n";
        ss << "  Instead found " << foundcalled->getName() << " of type "
           << *foundcalled->getFunctionType() << "\n";
        if (context.req) {
          ss << " at context: " << *context.req;
        } else {
          ss << *key.todiff << "\n";
        }

        SmallVector<Type *, 1> ftys(res.first.begin(), res.first.end());
        if (key.additionalType) {
          ftys.push_back(key.additionalType);
        }

        Type *FRetTy =
            res.second.empty()
                ? Type::getVoidTy(key.todiff->getContext())
                : StructType::get(key.todiff->getContext(), {res.second});
        FunctionType *FTy = FunctionType::get(
            FRetTy, ftys, key.todiff->getFunctionType()->isVarArg());
        Function *NewF = Function::Create(
            FTy, Function::LinkageTypes::InternalLinkage,
            "badgradient_" + key.todiff->getName(), key.todiff->getParent());

        BasicBlock *BB = BasicBlock::Create(NewF->getContext(), "entry", NewF);
        IRBuilder<> bb(BB);
        auto context2 = context;
        if (!context2.ip)
          context2.ip = &bb;
        if (!EmitNoDerivativeError(ss.str(), key.todiff, context2))
          EmitFailure("NoDerivative", key.todiff->getSubprogram(), key.todiff,
                      ss.str());
        if (!NewF->getReturnType()->isVoidTy())
          bb.CreateRet(UndefValue::get(NewF->getReturnType()));
        else
          bb.CreateRetVoid();

        return insert_or_assign2<ReverseCacheKey, Function *>(
                   ReverseCachedFunctions, key, NewF)
            ->second;
      }

      bool wrongTape = hasTape && key.additionalType != nullptr &&
                       tapeABI != CustomTapeABI::Same;

      // The caller reads one gradient per active argument, in order, from the
      // struct FRetTy. A custom reverse pass written in C or C++ returns that
      // struct as its target's C ABI returns a struct by value (see
      // customReverseReturnFits), so convert what it returns to FRetTy.
      Type *FRetTy =
          res.second.empty()
              ? Type::getVoidTy(key.todiff->getContext())
              : StructType::get(key.todiff->getContext(), {res.second});
      Type *FoundRetTy = foundcalled->getReturnType();
      enum class RetFix { None, Drop, Wrap, Fields, Reinterpret };
      RetFix retFix = RetFix::None;
      if (FoundRetTy == FRetTy ||
          (res.second.empty() &&
           (FoundRetTy->isVoidTy() || FoundRetTy->isEmptyTy()))) {
        retFix = RetFix::None;
      } else if (res.second.empty()) {
        // Nothing active to return a gradient for: ignore the value.
        retFix = RetFix::Drop;
      } else if (res.second.size() == 1 && FoundRetTy == res.second[0]) {
        retFix = RetFix::Wrap;
      } else if (isa<StructType>(FoundRetTy) &&
                 ArrayRef<Type *>(cast<StructType>(FoundRetTy)->elements())
                     .equals(res.second)) {
        retFix = RetFix::Fields;
      } else if (customReverseReturnFits(RDL, FoundRetTy, res.second)) {
        retFix = RetFix::Reinterpret;
      } else {
        std::string s;
        llvm::raw_string_ostream ss(s);
        ss << "Bad return type of custom reverse pass for function "
           << key.todiff->getName() << " of type "
           << *key.todiff->getFunctionType() << "\n";
        ss << "  expected the gradients " << *FRetTy
           << " (one per active argument, in order), or a value holding them "
              "as the C ABI returns such a struct by value\n";
        ss << "  Instead found " << foundcalled->getName() << " returning "
           << *FoundRetTy << "\n";
        if (context.req) {
          ss << " at context: " << *context.req;
        } else {
          ss << *key.todiff << "\n";
        }

        // res.first already holds the tape type when there is one.
        FunctionType *FTy = FunctionType::get(
            FRetTy, res.first, key.todiff->getFunctionType()->isVarArg());
        Function *NewF = Function::Create(
            FTy, Function::LinkageTypes::InternalLinkage,
            "badgradient_" + key.todiff->getName(), key.todiff->getParent());

        BasicBlock *BB = BasicBlock::Create(NewF->getContext(), "entry", NewF);
        IRBuilder<> bb(BB);
        auto context2 = context;
        if (!context2.ip)
          context2.ip = &bb;
        if (!EmitNoDerivativeError(ss.str(), key.todiff, context2)) {
          assert(0 && "bad return type for custom gradient");
          llvm_unreachable("bad return type for custom gradient");
        }
        if (!NewF->getReturnType()->isVoidTy())
          bb.CreateRet(UndefValue::get(NewF->getReturnType()));
        else
          bb.CreateRetVoid();

        return insert_or_assign2<ReverseCacheKey, Function *>(
                   ReverseCachedFunctions, key, NewF)
            ->second;
      }

      if (retFix != RetFix::None || badDiffRet || wrongTape) {
        FunctionType *FTy = FunctionType::get(
            FRetTy, res.first, key.todiff->getFunctionType()->isVarArg());
        Function *NewF = Function::Create(
            FTy, Function::LinkageTypes::InternalLinkage,
            "fixgradient_" + key.todiff->getName(), key.todiff->getParent());
        {
          // Keep the reverse pass's attributes on what this wrapper passes on
          // unchanged. One it converts (a differential return or tape of
          // another type) has a type they may not apply to, as byval and
          // readonly on a tape the wrapper takes by value, and the tape's
          // parameters past the wrapper's last one have no counterpart.
          AttributeList FA = foundcalled->getAttributes();
          SmallVector<AttributeSet, 4> paramAttrs;
          for (unsigned i = 0; i < FTy->getNumParams(); i++) {
            bool same = i < foundcalled->arg_size() &&
                        FTy->getParamType(i) ==
                            foundcalled->getFunctionType()->getParamType(i);
            paramAttrs.push_back(same ? FA.getParamAttrs(i) : AttributeSet());
          }
          // Return attributes of another type (nofpclass on a <2 x float>) do
          // not apply to the struct this wrapper returns.
          NewF->setAttributes(AttributeList::get(
              NewF->getContext(), FA.getFnAttrs(),
              FRetTy == FoundRetTy ? FA.getRetAttrs() : AttributeSet(),
              paramAttrs));
        }
        if (NewF->hasFnAttribute(Attribute::NoInline)) {
          NewF->removeFnAttr(Attribute::NoInline);
        }
        if (NewF->hasFnAttribute(Attribute::OptimizeNone)) {
          NewF->removeFnAttr(Attribute::OptimizeNone);
        }
        size_t argnum = 0;
        for (Argument &Arg : NewF->args()) {
          if (Arg.hasAttribute(Attribute::Returned))
            Arg.removeAttr(Attribute::Returned);
          if (Arg.hasAttribute(Attribute::StructRet))
            Arg.removeAttr(Attribute::StructRet);
          Arg.setName("arg" + Twine(argnum));
          ++argnum;
        }

        BasicBlock *BB = BasicBlock::Create(NewF->getContext(), "entry", NewF);
        IRBuilder<> bb(BB);
        SmallVector<Value *, 4> args;
        for (auto &a : NewF->args())
          args.push_back(&a);
        if (badDiffRet) {
          auto idx = hasTape ? (args.size() - 2) : (args.size() - 1);
          Type *T = (foundcalled->arg_begin() + idx)->getType();

          auto AI = bb.CreateAlloca(T);
          bb.CreateStore(args[idx], bb.CreatePointerCast(
                                        AI, getUnqual(args[idx]->getType())));
          Value *vres = bb.CreateLoad(T, AI);
          args[idx] = vres;
        }

        if (wrongTape) {
          Value *tape = args.pop_back_val();
          passCustomTape(bb, RDL, tapeABI, tape, foundcalled, tapeArg, args);
        }

        // if (!hasTape) {
        //  args.pop_back();
        //}
        auto cal = createCustomRuleCall(bb, foundcalled, args);
        if (wrongTape && tapeABI == CustomTapeABI::Indirect) {
          if (auto ByVal = foundcalled->getParamByValType(tapeArg))
            cal->addParamAttr(
                tapeArg, Attribute::getWithByValType(cal->getContext(), ByVal));
          if (auto PA = foundcalled->getParamAlign(tapeArg))
            cal->addParamAttr(
                tapeArg, Attribute::getWithAlignment(cal->getContext(), *PA));
        }
        Value *val = cal;
        switch (retFix) {
        case RetFix::None:
        case RetFix::Drop:
          break;
        case RetFix::Wrap:
          val = bb.CreateInsertValue(UndefValue::get(FRetTy), cal, {0u});
          break;
        case RetFix::Fields: {
          Value *out = UndefValue::get(FRetTy);
          for (unsigned i = 0; i < res.second.size(); i++)
            out = bb.CreateInsertValue(out, bb.CreateExtractValue(cal, {i}),
                                       {i});
          val = out;
          break;
        }
        case RetFix::Reinterpret: {
          val = reinterpretReturn(bb, RDL, cal, FRetTy);
          break;
        }
        }
        if (NewF->getReturnType()->isVoidTy())
          bb.CreateRetVoid();
        else
          bb.CreateRet(val);
        foundcalled = NewF;
      }
      return insert_or_assign2<ReverseCacheKey, Function *>(
                 ReverseCachedFunctions, key, foundcalled)
          ->second;
    }

    EmitWarning("NoCustom", *key.todiff,
                "Not using provided custom reverse pass as require either "
                "return or non-constant");
  }

  if (augmenteddata && augmenteddata->constant_args != key.constant_args) {
    llvm::errs() << " sz: " << augmenteddata->constant_args.size() << "  "
                 << key.constant_args.size() << "\n";
    for (size_t i = 0; i < key.constant_args.size(); ++i) {
      llvm::errs() << " i: " << i << " "
                   << to_string(augmenteddata->constant_args[i]) << "  "
                   << to_string(key.constant_args[i]) << "\n";
    }
    assert(augmenteddata->constant_args.size() == key.constant_args.size());
    assert(augmenteddata->constant_args == key.constant_args);
  }

  bool diffeReturnArg = key.retType == DIFFE_TYPE::OUT_DIFF;

  DiffeGradientUtils *gutils = DiffeGradientUtils::CreateFromClone(
      *this, key.mode, key.runtimeActivity, key.strongZero, key.width,
      key.todiff, TLI, TA, oldTypeInfo, key.retType,
      augmenteddata ? augmenteddata->shadowReturnUsed : key.shadowReturnUsed,
      diffeReturnArg, key.constant_args, /*returnTape*/ false, key.returnUsed,
      key.additionalType, omp);

  gutils->AtomicAdd = key.AtomicAdd;
  gutils->FreeMemory = key.freeMemory;
  if (key.callerStorageLayout)
    gutils->callerOwnedSlots = &key.callerStorageLayout->callerOwnedSlots;
  if (augmenteddata)
    gutils->packedTapeFields = &augmenteddata->packedTapeFields;
  insert_or_assign2<ReverseCacheKey, Function *>(ReverseCachedFunctions, key,
                                                 gutils->newFunc);

  if (key.todiff->empty()) {
    std::string s;
    llvm::raw_string_ostream ss(s);
    ss << "No reverse pass found for " + key.todiff->getName() << "\n";
    if (context.req) {
      ss << " at context: " << *context.req;
    } else {
      ss << *key.todiff << "\n";
    }
    BasicBlock *entry = &gutils->newFunc->getEntryBlock();
    cleanupInversionAllocs(gutils, entry);
    clearFunctionAttributes(gutils->newFunc);
    if (EmitNoDerivativeError(ss.str(), key.todiff, context)) {
      auto newFunc = gutils->newFunc;
      delete gutils;
      IRBuilder<> b(&*newFunc->getEntryBlock().begin());
      RequestContext context2{nullptr, &b};
      EmitNoDerivativeError(ss.str(), key.todiff, context2);
      return newFunc;
    }
    llvm::errs() << "mod: " << *key.todiff->getParent() << "\n";
    llvm::errs() << *key.todiff << "\n";
    llvm_unreachable("attempting to differentiate function without definition");
  }

  if (augmenteddata && !augmenteddata->isComplete) {
    auto nf = gutils->newFunc;
    delete gutils;
    assert(!prevFunction);
    nf->setMetadata("enzyme_placeholder", MDTuple::get(nf->getContext(), {}));
    return nf;
  }

  const SmallPtrSet<BasicBlock *, 4> guaranteedUnreachable =
      getGuaranteedUnreachable(gutils->oldFunc);

  // Convert uncacheable args from the input function to the preprocessed
  // function
  const std::vector<bool> &_overwritten_argsPP = key.overwritten_args;

  gutils->forceActiveDetection();
  // The augmented pass reports what it shares with the reverse pass.
  if (key.mode != DerivativeMode::ReverseModeGradient)
    checkNumberParts(gutils);
  gutils->planAdjointPrecision();

  // requires is_value_needed_in_reverse, that needs unnecessaryValues
  // sets backwardsOnlyShadows, rematerializableAllocations, and
  // allocationsWithGuaranteedFrees
  gutils->computeGuaranteedFrees();
  CacheAnalysis CA(gutils->allocationsWithGuaranteedFree,
                   gutils->rematerializableAllocations, gutils->TR,
                   *gutils->OrigAA, gutils->oldFunc,
                   PPC.FAM.getResult<ScalarEvolutionAnalysis>(*gutils->oldFunc),
                   *gutils->OrigLI, *gutils->OrigDT, TLI, guaranteedUnreachable,
                   key.subsequent_calls_may_write, key.subsequent_write_tags,
                   _overwritten_argsPP, key.mode, omp, gutils);
  CA.disjointViews = key.disjointViews;
  CA.constantOriginArgs = key.constantOriginArgs;
  CA.constantOriginFields = key.constantOriginFields;
  const CallOverwriteMap overwritten_args_map =
      augmenteddata ? augmenteddata->overwritten_args_map
                    : CA.compute_overwritten_args_for_callsites();
  gutils->overwritten_args_map_ptr = &overwritten_args_map;

  const std::map<Instruction *, bool> can_modref_map =
      augmenteddata ? augmenteddata->can_modref_map
                    : CA.compute_uncacheable_load_map();
  gutils->can_modref_map = &can_modref_map;

  std::map<std::pair<Instruction *, CacheType>, int> mapping;
  if (augmenteddata)
    mapping = augmenteddata->tapeIndices;

  auto getIndex = [&](Instruction *I, CacheType u, IRBuilder<> &B) -> unsigned {
    return gutils->getIndex(std::make_pair(I, u), mapping, B);
  };

  // requires is_value_needed_in_reverse, that needs unnecessaryValues
  // sets knownRecomputeHeuristic
  gutils->computeMinCache();

  // Requires knownRecomputeCache to be set as call to getContext
  // itself calls createCacheForScope
  gutils->forceAugmentedReturns();

  SmallPtrSet<const Value *, 4> unnecessaryValues;
  SmallPtrSet<const Instruction *, 4> unnecessaryInstructions;
  calculateUnusedValuesInFunction(*gutils->oldFunc, unnecessaryValues,
                                  unnecessaryInstructions, key.returnUsed,
                                  key.mode, gutils, TLI, key.constant_args,
                                  guaranteedUnreachable);
  gutils->unnecessaryValuesP = &unnecessaryValues;
  if (augmenteddata && key.mode == DerivativeMode::ReverseModeGradient) {
    gutils->primalUnnecessaryValuesP = &augmenteddata->primalUnnecessaryValues;
    gutils->primalKnownRecomputeHeuristicP =
        &augmenteddata->primalKnownRecomputeHeuristic;
  }

  SmallPtrSet<const Instruction *, 4> unnecessaryStores;
  calculateUnusedStoresInFunction(*gutils->oldFunc, unnecessaryStores,
                                  unnecessaryInstructions, gutils, TLI);

  Value *additionalValue = nullptr;
  if (key.additionalType) {
    auto v = gutils->newFunc->arg_end();
    v--;
    additionalValue = v;
    assert(key.mode != DerivativeMode::ReverseModeCombined);
    assert(augmenteddata);

    // TODO VERIFY THIS
    if (augmenteddata->tapeType && (omp || key.forceAnonymousTape)) {
      if (!omp && key.forceAnonymousTape) {
        auto *tapeArg = cast<Argument>(additionalValue);
        unsigned tapeArgNo = tapeArg->getArgNo();
        const DataLayout &DL = gutils->newFunc->getParent()->getDataLayout();
        uint64_t tapeSize =
            DL.getTypeAllocSize(augmenteddata->tapeType).getKnownMinValue();
        gutils->newFunc->addParamAttr(tapeArgNo, Attribute::NoAlias);
        if (!gutils->FreeMemory || !CustomDeallocator)
          addFunctionNoCapture(gutils->newFunc, tapeArgNo);
        if (!gutils->FreeMemory) {
          gutils->newFunc->addParamAttr(tapeArgNo, Attribute::NoFree);
          if (!augmenteddata->tapeType->isEmptyTy())
            gutils->newFunc->addParamAttr(tapeArgNo, Attribute::ReadOnly);
          else
            gutils->newFunc->addParamAttr(tapeArgNo, Attribute::ReadNone);
        }
        if (tapeSize != 0) {
#if LLVM_VERSION_MAJOR >= 14
          gutils->newFunc->addDereferenceableParamAttr(tapeArgNo, tapeSize);
#else
          gutils->newFunc->addDereferenceableAttr(
              tapeArgNo + AttributeList::FirstArgIndex, tapeSize);
#endif
        }
      }
      IRBuilder<> BuilderZ(gutils->inversionAllocs);
      if (!augmenteddata->tapeType->isEmptyTy()) {
        auto tapep = BuilderZ.CreatePointerCast(
            additionalValue,
            getPointerType(augmenteddata->tapeType,
                           cast<PointerType>(additionalValue->getType())
                               ->getAddressSpace()));
        LoadInst *truetape =
            BuilderZ.CreateLoad(augmenteddata->tapeType, tapep, "truetape");
        truetape->setMetadata("enzyme_mustcache",
                              MDNode::get(truetape->getContext(), {}));
        if (augmenteddata->tapeTrueType)
          truetape->setMetadata("enzyme_truetype", augmenteddata->tapeTrueType);

        if (!omp && gutils->FreeMemory) {
          auto freed = CreateDealloc(BuilderZ, additionalValue);
          if (augmenteddata->programTape &&
              poolAllocationsNeedPairing(*gutils->newFunc->getParent()))
            clearPoolMark(freed);
        }
        additionalValue = truetape;
      } else {
        if (gutils->FreeMemory) {
          auto freed = CreateDealloc(BuilderZ, additionalValue);
          if (augmenteddata->programTape &&
              poolAllocationsNeedPairing(*gutils->newFunc->getParent()))
            clearPoolMark(freed);
        }
        additionalValue = UndefValue::get(augmenteddata->tapeType);
      }
    }

    // TODO here finish up making recursive structs simply pass in i8*
    gutils->setTape(additionalValue);
  }

  Argument *differetval = nullptr;
  if (key.retType == DIFFE_TYPE::OUT_DIFF) {
    auto endarg = gutils->newFunc->arg_end();
    endarg--;
    if (key.additionalType)
      endarg--;
    differetval = endarg;

    if (!key.todiff->getReturnType()->isVoidTy()) {
      if (!(differetval->getType() ==
            gutils->getShadowType(key.todiff->getReturnType()))) {
        llvm::errs() << *gutils->oldFunc << "\n";
        llvm::errs() << *gutils->newFunc << "\n";
      }
      assert(differetval->getType() ==
             gutils->getShadowType(key.todiff->getReturnType()));
    }
  }

  // Explicitly handle all returns first to ensure that return instructions know
  // if they are used or not before
  //   processessing instructions
  std::map<ReturnInst *, StoreInst *> replacedReturns;
  llvm::AllocaInst *retAlloca = nullptr;
  llvm::AllocaInst *dretAlloca = nullptr;
  if (key.returnUsed) {
    retAlloca =
        IRBuilder<>(&gutils->newFunc->getEntryBlock().front())
            .CreateAlloca(key.todiff->getReturnType(), nullptr, "toreturn");
  }
  if (key.shadowReturnUsed) {
    assert(key.retType == DIFFE_TYPE::DUP_ARG ||
           key.retType == DIFFE_TYPE::DUP_NONEED);
    assert(key.mode == DerivativeMode::ReverseModeCombined);
    dretAlloca =
        IRBuilder<>(&gutils->newFunc->getEntryBlock().front())
            .CreateAlloca(key.todiff->getReturnType(), nullptr, "dtoreturn");
  }
  if (key.mode == DerivativeMode::ReverseModeCombined ||
      key.mode == DerivativeMode::ReverseModeGradient) {
    for (BasicBlock &oBB : *gutils->oldFunc) {
      if (ReturnInst *orig = dyn_cast<ReturnInst>(oBB.getTerminator())) {
        ReturnInst *op = cast<ReturnInst>(gutils->getNewFromOriginal(orig));
        BasicBlock *BB = op->getParent();
        IRBuilder<> rb(op);
        rb.setFastMathFlags(getFast());

        if (retAlloca) {
          StoreInst *si = rb.CreateStore(
              gutils->getNewFromOriginal(orig->getReturnValue()), retAlloca);
          replacedReturns[orig] = si;
        }

        if (key.retType == DIFFE_TYPE::DUP_ARG ||
            key.retType == DIFFE_TYPE::DUP_NONEED) {
          if (dretAlloca) {
            rb.CreateStore(
                gutils->invertPointerM(orig->getReturnValue(), rb,
                                       gutils->TR.getReturnAnalysis()),
                dretAlloca);
          }
        } else if (key.retType == DIFFE_TYPE::OUT_DIFF) {
          assert(orig->getReturnValue());
          assert(differetval);
          if (!gutils->isConstantValue(orig->getReturnValue())) {
            IRBuilder<> reverseB(gutils->reverseBlocks[BB].back());
            gutils->setDiffe(orig->getReturnValue(), differetval, reverseB);
          }
        } else {
          assert(dretAlloca == nullptr);
        }

        rb.CreateBr(gutils->reverseBlocks[BB].front());
        gutils->erase(op);
      }
    }
  }

  AdjointGenerator maker(
      key.mode, gutils, key.constant_args, key.retType, getIndex,
      overwritten_args_map, augmenteddata, &replacedReturns, unnecessaryValues,
      unnecessaryInstructions, unnecessaryStores, guaranteedUnreachable);

  for (BasicBlock &oBB : *gutils->oldFunc) {
    // Don't create derivatives for code that results in termination
    if (guaranteedUnreachable.find(&oBB) != guaranteedUnreachable.end()) {
      auto newBB = cast<BasicBlock>(gutils->getNewFromOriginal(&oBB));
      SmallVector<BasicBlock *, 4> toRemove;
      if (key.mode != DerivativeMode::ReverseModeCombined) {
        if (auto II = dyn_cast<InvokeInst>(oBB.getTerminator())) {
          toRemove.push_back(cast<BasicBlock>(
              gutils->getNewFromOriginal(II->getNormalDest())));
        } else {
          for (auto next : successors(&oBB)) {
            auto sucBB = cast<BasicBlock>(gutils->getNewFromOriginal(next));
            toRemove.push_back(sucBB);
          }
        }
      }

      for (auto sucBB : toRemove) {
        if (sucBB->empty() || !isa<PHINode>(sucBB->begin()))
          continue;

        SmallVector<PHINode *, 2> phis;
        for (PHINode &Phi : sucBB->phis()) {
          phis.push_back(&Phi);
        }
        for (PHINode *Phi : phis) {
          unsigned NumPreds = Phi->getNumIncomingValues();
          if (NumPreds == 0)
            continue;
          Phi->removeIncomingValue(newBB);
        }
      }

      SmallVector<Instruction *, 2> toerase;
      for (auto &I : oBB) {
        toerase.push_back(&I);
      }
      for (auto I : llvm::reverse(toerase)) {
        maker.eraseIfUnused(*I, /*erase*/ true,
                            /*check*/ key.mode ==
                                DerivativeMode::ReverseModeCombined);
      }

      if (key.mode != DerivativeMode::ReverseModeCombined) {
        if (hasTerminator(newBB))
          gutils->erase(newBB->getTerminator());
        IRBuilder<> builder(newBB);
        builder.CreateUnreachable();
      }
      continue;
    }

    auto term = oBB.getTerminator();
    assert(term);
    if (!isa<ReturnInst>(term) && !isAnyBranch(term) &&
        !isa<SwitchInst>(term)) {
      llvm::errs() << *oBB.getParent() << "\n";
      llvm::errs() << "unknown terminator instance " << *term << "\n";
      assert(0 && "unknown terminator inst");
    }

    BasicBlock::reverse_iterator I = oBB.rbegin(), E = oBB.rend();
    ++I;
    for (; I != E; ++I) {
      maker.visit(&*I);
      assert(oBB.rend() == E);
    }

    createInvertedTerminator(gutils, key.constant_args, &oBB, retAlloca,
                             dretAlloca,
                             0 + (key.additionalType ? 1 : 0) +
                                 ((key.retType == DIFFE_TYPE::DUP_ARG ||
                                   key.retType == DIFFE_TYPE::DUP_NONEED)
                                      ? 1
                                      : 0),
                             key.retType);
  }

  if (key.mode == DerivativeMode::ReverseModeGradient) {
    restoreCache(gutils, mapping, guaranteedUnreachable);
    gutils->replayLatchesOnce();
  }

  gutils->eraseFictiousPHIs();
  gutils->separateProgramFromCaches();
  gutils->markParallelReverseLoops();

  BasicBlock *entry = &gutils->newFunc->getEntryBlock();

  auto TT = llvm::Triple(gutils->newFunc->getParent()->getTargetTriple());
  auto Arch = TT.getArch();
  unsigned int SharedAddrSpace = getGPUSharedAddrSpace(TT);

  if (key.mode == DerivativeMode::ReverseModeCombined) {
    // Only the shared-memory shadows this derivative can reach are zeroed:
    // each one it stores to counts towards its kernel's static shared memory.
    SmallPtrSet<const Value *, 16> reachable;
    bool indirectCall = false;
    SmallVector<const Value *, 16> todo;
    if (isGPUArch(TT))
      todo.push_back(gutils->newFunc);
    while (!todo.empty()) {
      const Value *cur = todo.pop_back_val();
      if (!reachable.insert(cur).second)
        continue;
      if (auto *F = dyn_cast<Function>(cur))
        for (const Instruction &I : instructions(F))
          todo.push_back(&I);
      if (auto *CB = dyn_cast<CallBase>(cur))
        indirectCall |= !CB->isInlineAsm() && !getFunctionFromCall(CB);
      if (auto *U = dyn_cast<User>(cur))
        for (const Value *op : U->operand_values())
          todo.push_back(op);
    }
    BasicBlock *sharedBlock = nullptr;
    for (auto &g : gutils->newFunc->getParent()->globals()) {
      if (hasMetadata(&g, "enzyme_internalshadowglobal")) {
        if (isGPUArch(TT) &&
            g.getType()->getAddressSpace() == SharedAddrSpace &&
            !indirectCall && !reachable.count(&g))
          continue;
        IRBuilder<> entryBuilder(gutils->inversionAllocs,
                                 gutils->inversionAllocs->begin());

        if (isGPUArch(TT) &&
            g.getType()->getAddressSpace() == SharedAddrSpace) {
          if (sharedBlock == nullptr)
            sharedBlock = BasicBlock::Create(entry->getContext(), "shblock",
                                             gutils->newFunc);
          entryBuilder.SetInsertPoint(sharedBlock);
        }
        auto store = entryBuilder.CreateStore(
            Constant::getNullValue(g.getValueType()), &g);
        if (g.getAlign())
          store->setAlignment(*g.getAlign());
      }
    }
    if (sharedBlock) {
      BasicBlock *OldEntryInsts = entry->splitBasicBlock(entry->begin());
      entry->getTerminator()->eraseFromParent();
      IRBuilder<> ebuilder(entry);

      Value *tx, *ty, *tz;
      if (Arch == Triple::nvptx || Arch == Triple::nvptx64) {
        tx = ebuilder.CreateCall(getIntrinsicDeclaration(
            gutils->newFunc->getParent(), Intrinsic::nvvm_read_ptx_sreg_tid_x));
        ty = ebuilder.CreateCall(getIntrinsicDeclaration(
            gutils->newFunc->getParent(), Intrinsic::nvvm_read_ptx_sreg_tid_y));
        tz = ebuilder.CreateCall(getIntrinsicDeclaration(
            gutils->newFunc->getParent(), Intrinsic::nvvm_read_ptx_sreg_tid_z));
      } else if (Arch == Triple::amd_target) {
        tx = ebuilder.CreateCall(getIntrinsicDeclaration(
            gutils->newFunc->getParent(), Intrinsic::amdgcn_workitem_id_x));
        ty = ebuilder.CreateCall(getIntrinsicDeclaration(
            gutils->newFunc->getParent(), Intrinsic::amdgcn_workitem_id_y));
        tz = ebuilder.CreateCall(getIntrinsicDeclaration(
            gutils->newFunc->getParent(), Intrinsic::amdgcn_workitem_id_z));
      } else {
        llvm_unreachable("unknown gpu architecture");
      }
      Value *OrVal = ebuilder.CreateOr(ebuilder.CreateOr(tx, ty), tz);

      ebuilder.CreateCondBr(
          ebuilder.CreateICmpEQ(OrVal, ConstantInt::get(OrVal->getType(), 0)),
          sharedBlock, OldEntryInsts);

      IRBuilder<> instbuilder(OldEntryInsts, OldEntryInsts->begin());

#if LLVM_VERSION_MAJOR > 20
      auto BarrierInst = Arch == Triple::amd_target
                             ? (llvm::Intrinsic::ID)Intrinsic::amdgcn_s_barrier
                             : (llvm::Intrinsic::ID)
                                   Intrinsic::nvvm_barrier_cta_sync_aligned_all;
#else
      auto BarrierInst = Arch == Triple::amd_target
                             ? (llvm::Intrinsic::ID)Intrinsic::amdgcn_s_barrier
                             : (llvm::Intrinsic::ID)Intrinsic::nvvm_barrier0;
#endif
      SmallVector<Value *, 1> BarrierArgs = {};
#if LLVM_VERSION_MAJOR > 20
      if (Arch == Triple::nvptx || Arch == Triple::nvptx64)
        BarrierArgs.push_back(ConstantInt::get(
            Type::getInt32Ty(gutils->newFunc->getContext()), 0));
#endif
      instbuilder.CreateCall(
          getIntrinsicDeclaration(gutils->newFunc->getParent(), BarrierInst),
          BarrierArgs);
      OldEntryInsts->moveAfter(entry);
      sharedBlock->moveAfter(entry);
      IRBuilder<> sbuilder(sharedBlock);
      sbuilder.CreateBr(OldEntryInsts);
      SmallVector<AllocaInst *, 3> AIs;
      for (auto &I : *OldEntryInsts) {
        if (auto AI = dyn_cast<AllocaInst>(&I))
          AIs.push_back(AI);
      }
      for (auto AI : AIs)
        moveBeforeInst(AI, getFirstNonPHIOrDbgOrLifetime(entry));
      entry = OldEntryInsts;
    }
  }

  if (key.mode == DerivativeMode::ReverseModeCombined && !omp &&
      EnzymeArenaCombinedCaches &&
      canUseCallerTapeArena(*gutils->newFunc->getParent()))
    reserveCombinedCachesFromArena(gutils);

  if (gutils->callerTapeArena) {
    for (auto &BB : *gutils->newFunc) {
      if (auto *ret = dyn_cast_or_null<ReturnInst>(BB.getTerminator())) {
        IRBuilder<> B(ret);
        B.CreateCall(getCallerTapeRelease(*gutils->newFunc->getParent()),
                     {gutils->callerTapeArena});
      }
    }
  }
  cleanupInversionAllocs(gutils, entry);
  clearFunctionAttributes(gutils->newFunc);
  restoreArgumentPromises(gutils, key.constant_args, prevFunction);

  if (llvm::verifyFunction(*gutils->newFunc, &llvm::errs())) {
    llvm::errs() << *gutils->oldFunc << "\n";
    llvm::errs() << *gutils->newFunc << "\n";
    report_fatal_error("function failed verification (4)");
  }

  auto nf = gutils->newFunc;
  delete gutils;

  PPC.LowerAllocAddr(nf);

  {
    PreservedAnalyses PA;
    PPC.FAM.invalidate(*nf, PA);
  }
  PPC.AlwaysInline(nf);
  if (Arch == Triple::nvptx || Arch == Triple::nvptx64)
    PPC.ReplaceReallocs(nf, /*mem2reg*/ true);

  if (prevFunction) {
    prevFunction->replaceAllUsesWith(nf);
    prevFunction->eraseFromParent();
  }

  // Do not run post processing optimizations if the body of an openmp
  // parallel so the adjointgenerator can successfully extract the allocation
  // and frees and hoist them into the parent. Optimizing before then may
  // make the IR different to traverse, and thus impossible to find the allocs.
  if (PostOpt && !omp)
    PPC.optimizeIntermediate(nf);
  if (EnzymePrint) {
    llvm::errs() << *nf << "\n";
  }
  return nf;
}

Function *EnzymeLogic::CreateForwardDiff(
    RequestContext context, Function *todiff, DIFFE_TYPE retType,
    ArrayRef<DIFFE_TYPE> constant_args, TypeAnalysis &TA, bool returnUsed,
    DerivativeMode mode, bool freeMemory, bool runtimeActivity, bool strongZero,
    unsigned width, llvm::Type *additionalArg, const FnTypeInfo &oldTypeInfo_,
    uint8_t subsequent_calls_may_write,
    const std::vector<bool> _overwritten_args,
    const AugmentedReturn *augmenteddata, bool omp,
    const MDNode *subsequent_write_tags) {

  TimeTraceScope timeScope("CreateForwardDiff", todiff->getName());

  assert(retType != DIFFE_TYPE::OUT_DIFF);

  assert(mode == DerivativeMode::ForwardMode ||
         mode == DerivativeMode::ForwardModeSplit ||
         mode == DerivativeMode::ForwardModeError);

  FnTypeInfo oldTypeInfo = preventTypeAnalysisLoops(oldTypeInfo_, todiff);

  if (retType != DIFFE_TYPE::CONSTANT)
    assert(!todiff->getReturnType()->isVoidTy());

  if (returnUsed)
    assert(!todiff->getReturnType()->isVoidTy());

  if (mode != DerivativeMode::ForwardMode &&
      mode != DerivativeMode::ForwardModeError)
    assert(_overwritten_args.size() == todiff->arg_size());

  const StringRef baseKind = (mode == DerivativeMode::ForwardMode ||
                              mode == DerivativeMode::ForwardModeError)
                                 ? "enzyme_derivative"
                                 : "enzyme_splitderivative";
  const std::string forwardKind = ruleKind(*todiff, baseKind, width);
  auto md = hasMetadata(todiff, forwardKind);
  ForwardCacheKey tup = {todiff,
                         retType,
                         constant_args,
                         subsequent_calls_may_write,
                         _overwritten_args,
                         returnUsed,
                         mode,
                         width,
                         additionalArg,
                         oldTypeInfo,
                         runtimeActivity,
                         strongZero,
                         subsequent_write_tags,
                         {}};

  if (md) {
    auto *call = dyn_cast_or_null<CallBase>(context.req);
    if (call && getFunctionFromCall(call) == todiff &&
        call->arg_size() == todiff->arg_size())
      for (unsigned i = 0; i < call->arg_size(); ++i)
        if (constant_args[i] == DIFFE_TYPE::CONSTANT &&
            isa<ConstantPointerNull>(call->getArgOperand(i)))
          tup.nullRuleArgs.push_back(i);
  }

  if (ForwardCachedFunctions.find(tup) != ForwardCachedFunctions.end()) {
    auto prevFunction = ForwardCachedFunctions.find(tup)->second;
    checkBatchedRule(context, todiff, prevFunction);
    return prevFunction;
  }

  TargetLibraryInfo &TLI = PPC.FAM.getResult<TargetLibraryAnalysis>(*todiff);

  // TODO change this to go by default function type assumptions
  bool hasconstant = false;
  for (auto v : constant_args) {
    assert(v != DIFFE_TYPE::OUT_DIFF);
    if (v == DIFFE_TYPE::CONSTANT) {
      hasconstant = true;
      break;
    }
  }

  if (md && !reportRuleForOtherWidths(context, todiff, baseKind, width)) {
    if (!isa<MDTuple>(md)) {
      llvm::errs() << *todiff << "\n";
      llvm::errs() << *md << "\n";
      report_fatal_error(
          "unknown derivative for function -- metadata incorrect");
    }
    auto md2 = cast<MDTuple>(md);
    assert(md2);
    assert(md2->getNumOperands() == 1);
    if (!md2->getOperand(0)) {
      std::string s;
      llvm::raw_string_ostream ss(s);
      ss << "Failed to use custom forward mode derivative for "
         << todiff->getName() << "\n";
      ss << " found metadata (but null op0) " << *md2 << "\n";
      EmitFailure("NoDerivative", context.req->getDebugLoc(), context.req,
                  ss.str());
      return ForwardCachedFunctions[tup] = nullptr;
    }
    if (!isa<ConstantAsMetadata>(md2->getOperand(0))) {
      std::string s;
      llvm::raw_string_ostream ss(s);
      ss << "Failed to use custom forward mode derivative for "
         << todiff->getName() << "\n";
      ss << " found metadata (but not constantasmetadata) "
         << *md2->getOperand(0) << "\n";
      EmitFailure("NoDerivative", context.req->getDebugLoc(), context.req,
                  ss.str());
      return ForwardCachedFunctions[tup] = nullptr;
    }
    auto gvemd = cast<ConstantAsMetadata>(md2->getOperand(0));
    auto foundcalled = cast<Function>(gvemd->getValue());

    // A Forward rule returns the value and its derivatives as a struct. The C
    // ABI may return a small one in registers in another form, such as one
    // <2 x float> for two floats. Take such a rule through a function that
    // returns the struct.
    if (!todiff->getReturnType()->isVoidTy() &&
        !foundcalled->getReturnType()->isVoidTy() &&
        !foundcalled->getReturnType()->isStructTy()) {
      Type *fields[] = {
          todiff->getReturnType(),
          GradientUtils::getShadowType(todiff->getReturnType(), width)};
      auto &DL = todiff->getParent()->getDataLayout();
      if (customReverseReturnFits(DL, foundcalled->getReturnType(), fields)) {
        auto RT =
            StructType::get(todiff->getContext(), ArrayRef<Type *>(fields));
        Function *NewF = Function::Create(
            FunctionType::get(RT, foundcalled->getFunctionType()->params(),
                              foundcalled->getFunctionType()->isVarArg()),
            Function::LinkageTypes::InternalLinkage,
            "fixderivative_" + foundcalled->getName(), todiff->getParent());
        takeArgumentsLike(NewF, foundcalled);
        IRBuilder<> bb(BasicBlock::Create(NewF->getContext(), "entry", NewF));
        SmallVector<Value *, 4> args;
        for (auto &a : NewF->args())
          args.push_back(&a);
        bb.CreateRet(reinterpretReturn(
            bb, DL, createCustomRuleCall(bb, foundcalled, args), RT));
        foundcalled = NewF;
        // Every later request for a derivative takes the same function.
        todiff->setMetadata(
            forwardKind,
            llvm::MDTuple::get(todiff->getContext(),
                               {llvm::ValueAsMetadata::get(NewF)}));
      }
    }

    // Constant memory has no shadow to give the rule, which is then not used
    // (below).
    auto constantShadow = [&](Argument &arg) {
      if (llvm::is_contained(tup.nullRuleArgs, arg.getArgNo()))
        return ConstantShadow::Itself;
      return forwardShadowOfConstant(
          arg.getType(), oldTypeInfo.Arguments.find(&arg)->second[{-1}]);
    };
    const Argument *constantMemory = nullptr;
    for (auto &&[arg, act] : llvm::zip(todiff->args(), constant_args))
      if (act == DIFFE_TYPE::CONSTANT && !constantMemory &&
          constantShadow(arg) == ConstantShadow::None)
        constantMemory = &arg;
    bool takesTape =
        augmenteddata && augmenteddata->returns.find(AugmentedStruct::Tape) !=
                             augmenteddata->returns.end();

    // The same is done for an argument that turns out to be constant when the
    // program runs.
    if (runtimeActivity && !constantMemory &&
        mode != DerivativeMode::ForwardModeSplit &&
        !maybeConstantPointers(*todiff, constant_args).empty()) {
      auto derivative = [&](Function *F, const FnTypeInfo &info, bool runtime) {
        return CreateForwardDiff(context, F, retType, constant_args, TA,
                                 returnUsed, mode, freeMemory, runtime,
                                 strongZero, width, additionalArg, info,
                                 subsequent_calls_may_write, _overwritten_args,
                                 augmenteddata, omp, subsequent_write_tags);
      };
      Function *rule = derivative(todiff, oldTypeInfo_, false);
      if (rule && todiff->empty())
        return ForwardCachedFunctions[tup] = checkRuleAtRunTime(
                   todiff, rule, /*forward*/ true, constant_args, width);
      ValueToValueMapTy VMap;
      Function *itself = CloneFunction(todiff, VMap);
      itself->setName("itself_" + todiff->getName());
      itself->setLinkage(Function::LinkageTypes::InternalLinkage);
      itself->setMetadata(baseKind, nullptr);
      itself->setMetadata(forwardKind, nullptr);
      FnTypeInfo info(itself);
      info.Return = oldTypeInfo_.Return;
      for (auto &arg : todiff->args()) {
        auto to = itself->getArg(arg.getArgNo());
        info.Arguments[to] = oldTypeInfo_.Arguments.find(&arg)->second;
        info.KnownValues[to] = oldTypeInfo_.KnownValues.find(&arg)->second;
      }
      Function *checked = derivative(itself, info, true);
      if (!rule || !checked ||
          rule->getFunctionType() != checked->getFunctionType())
        return rule;
      return ForwardCachedFunctions[tup] =
                 selectByActivity(todiff, rule, checked, constant_args, width);
    }

    // A rule written for one shadow is called once per shadow.
    if (width > 1 && !constantMemory &&
        !ruleTakesShadowArrays(*todiff, /*Forward*/ mode !=
                                            DerivativeMode::ForwardModeSplit,
                               width)) {
      Type *tapeType = nullptr;
      if (takesTape)
        if (auto tapes = dyn_cast_or_null<ArrayType>(additionalArg))
          tapeType = tapes->getElementType();
      Function *one = CreateForwardDiff(
          context, todiff, retType, constant_args, TA, returnUsed, mode,
          freeMemory, runtimeActivity, strongZero, /*width*/ 1, tapeType,
          oldTypeInfo_, subsequent_calls_may_write, _overwritten_args,
          augmenteddata, omp, subsequent_write_tags);
      auto parameters =
          batchedRuleParameters(constant_args, /*DiffeRet*/ false, takesTape);
      if (!one || one->arg_size() != parameters.size())
        return one;

      SmallVector<BatchedRuleResult, 2> results;
      bool active = retType != DIFFE_TYPE::CONSTANT;
      int resultIndex = -2, shadowIndex = -2;
      if (returnUsed && active) {
        auto ST = dyn_cast<StructType>(one->getReturnType());
        if (!ST || ST->getNumElements() != 2)
          return one;
        results.push_back({0, /*PerShadow*/ false});
        results.push_back({1, /*PerShadow*/ true});
        resultIndex = 0;
        shadowIndex = 1;
      } else if (returnUsed || active) {
        results.push_back({-1, /*PerShadow*/ active});
        (active ? shadowIndex : resultIndex) = -1;
      }
      Function *batched = createBatchedRule(
          *todiff, *one, parameters, results, /*ReturnStruct*/ false, width,
          "batchderivative_" + todiff->getName());
      auto augmented = augmenteddata ? BatchedRules.find(augmenteddata->fn)
                                     : BatchedRules.end();
      BatchedRules[batched] = analyzeBatchedRule(
          *this, *todiff, *one, parameters, takesTape, /*TapeIndex*/ -2,
          resultIndex, shadowIndex,
          augmented == BatchedRules.end() ? nullptr : &augmented->second,
          "forward derivative");
      checkBatchedRule(context, todiff, batched);
      return ForwardCachedFunctions[tup] = batched;
    }

    if ((foundcalled->getReturnType()->isVoidTy() ||
         retType != DIFFE_TYPE::CONSTANT) &&
        !hasconstant && returnUsed)
      return foundcalled;

    if (!foundcalled->getReturnType()->isVoidTy() && !hasconstant) {
      if (returnUsed && retType == DIFFE_TYPE::CONSTANT) {
      }
      if (!returnUsed && retType != DIFFE_TYPE::CONSTANT && !hasconstant) {
        FunctionType *FTy = FunctionType::get(
            GradientUtils::getShadowType(todiff->getReturnType(), width),
            foundcalled->getFunctionType()->params(),
            foundcalled->getFunctionType()->isVarArg());
        Function *NewF = Function::Create(
            FTy, Function::LinkageTypes::InternalLinkage,
            "fixderivative_" + todiff->getName(), todiff->getParent());
        takeArgumentsLike(NewF, foundcalled);
        for (auto pair : llvm::zip(NewF->args(), foundcalled->args())) {
          std::get<0>(pair).setName(std::get<1>(pair).getName());
        }

        BasicBlock *BB = BasicBlock::Create(NewF->getContext(), "entry", NewF);
        IRBuilder<> bb(BB);
        SmallVector<Value *, 2> args;
        for (auto &a : NewF->args())
          args.push_back(&a);
        auto cal = createCustomRuleCall(bb, foundcalled, args);

        bb.CreateRet(bb.CreateExtractValue(cal, 1));
        return ForwardCachedFunctions[tup] = NewF;
      }
      // Below, a value without a derivative is taken from what the rule
      // returns, or dropped if it is not used.
    }

    SmallVector<Type *, 2> curTypes;
    SmallVector<DIFFE_TYPE, 4> nextConstantArgs;
    for (auto tup : llvm::zip(todiff->args(), constant_args)) {
      auto &arg = std::get<0>(tup);
      curTypes.push_back(arg.getType());
      if (std::get<1>(tup) != DIFFE_TYPE::CONSTANT) {
        curTypes.push_back(GradientUtils::getShadowType(arg.getType(), width));
        nextConstantArgs.push_back(std::get<1>(tup));
        continue;
      }
      nextConstantArgs.push_back(DIFFE_TYPE::DUP_ARG);
    }
    if (augmenteddata && augmenteddata->returns.find(AugmentedStruct::Tape) !=
                             augmenteddata->returns.end()) {
      assert(additionalArg);
      curTypes.push_back(additionalArg);
    }
    if (!constantMemory) {
      Type *RT = todiff->getReturnType();
      Type *shadowRT =
          RT->isVoidTy() ? RT : GradientUtils::getShadowType(RT, width);
      if (returnUsed && retType != DIFFE_TYPE::CONSTANT) {
        RT = StructType::get(RT->getContext(), {RT, shadowRT});
      } else if (retType != DIFFE_TYPE::CONSTANT) {
        RT = shadowRT;
      }
      if (!returnUsed && retType == DIFFE_TYPE::CONSTANT) {
        RT = Type::getVoidTy(RT->getContext());
      }

      FunctionType *FTy = FunctionType::get(
          RT, curTypes, todiff->getFunctionType()->isVarArg());

      Function *NewF = Function::Create(
          FTy, Function::LinkageTypes::InternalLinkage,
          "fixderivative_" + todiff->getName(), todiff->getParent());
      takeArgumentsLike(NewF, todiff, constant_args);
      BasicBlock *BB = BasicBlock::Create(NewF->getContext(), "entry", NewF);
      IRBuilder<> bb(BB);

      auto foundArg = NewF->arg_begin();
      SmallVector<Value *, 2> nextArgs;
      for (auto tup : llvm::zip(todiff->args(), constant_args)) {
        nextArgs.push_back(foundArg);
        auto &arg = std::get<0>(tup);
        foundArg->setName(arg.getName());
        foundArg++;
        if (std::get<1>(tup) != DIFFE_TYPE::CONSTANT) {
          foundArg->setName(arg.getName() + "'");
          nextConstantArgs.push_back(std::get<1>(tup));
          nextArgs.push_back(foundArg);
          foundArg++;
          continue;
        }
        nextArgs.push_back(
            constantShadow(arg) == ConstantShadow::Zero
                ? Constant::getNullValue(
                      GradientUtils::getShadowType(arg.getType(), width))
                : shadowsOfConstant(bb, nextArgs.back(), width));
        nextConstantArgs.push_back(DIFFE_TYPE::DUP_ARG);
      }
      if (augmenteddata && augmenteddata->returns.find(AugmentedStruct::Tape) !=
                               augmenteddata->returns.end()) {
        foundArg->setName("tapeArg");
        nextArgs.push_back(foundArg);
        foundArg++;
      }

      auto cal = createCustomRuleCall(bb, foundcalled, nextArgs);

      if (returnUsed && retType != DIFFE_TYPE::CONSTANT) {
        bb.CreateRet(cal);
      } else if (returnUsed) {
        bb.CreateRet(bb.CreateExtractValue(cal, 0));
      } else if (retType != DIFFE_TYPE::CONSTANT) {
        bb.CreateRet(bb.CreateExtractValue(cal, 1));
      } else {
        bb.CreateRetVoid();
      }

      return ForwardCachedFunctions[tup] = NewF;
    }

    EmitWarningAlways(
        "NoCustom", *todiff, "The custom rule of ",
        demangle(todiff->getName().str()),
        " for forward mode is not used where ",
        parameterName(*todiff, constantMemory->getArgNo()),
        " points to constant memory, because that has no shadow to give the "
        "rule. Enzyme differentiates the function itself instead.");
  }

  bool retActive = retType != DIFFE_TYPE::CONSTANT;

  bool diffeReturnArg = false;

  DiffeGradientUtils *gutils = DiffeGradientUtils::CreateFromClone(
      *this, mode, runtimeActivity, strongZero, width, todiff, TLI, TA,
      oldTypeInfo, retType,
      /*shadowReturn*/ retActive, diffeReturnArg, constant_args,
      /*returnTape*/ false, returnUsed, additionalArg, omp);

  insert_or_assign2<ForwardCacheKey, Function *>(ForwardCachedFunctions, tup,
                                                 gutils->newFunc);

  if (todiff->empty()) {

    std::string demangledCall = todiff->getName().str();

    demangledCall = llvm::demangle(demangledCall);
    // replace all '> >' with '>>'
    size_t start = 0;
    while ((start = demangledCall.find("> >", start)) != std::string::npos) {
      demangledCall.replace(start, 3, ">>");
    }

    std::string s;
    llvm::raw_string_ostream ss(s);
    if (mode == DerivativeMode::ForwardModeError) {
      ss << "No forward mode error function found for ";
    } else {
      ss << "No forward mode derivative found for ";
    }
    ss << demangledCall;
    if (demangledCall != todiff->getName()) {
      ss << "(mangled from " << todiff->getName() << ")";
    }

    ss << "\n";
    if (context.req) {
      ss << " at context: " << *context.req;
    } else {
      ss << *todiff << "\n";
    }
    BasicBlock *entry = &gutils->newFunc->getEntryBlock();
    cleanupInversionAllocs(gutils, entry);
    clearFunctionAttributes(gutils->newFunc);
    if (EmitNoDerivativeError(ss.str(), todiff, context)) {
      auto newFunc = gutils->newFunc;
      delete gutils;
      // Later calls get this function from ForwardCachedFunctions without a
      // request of their own, so raise the error in its body too, as
      // CreateAugmentedPrimal does. Otherwise they reach its bare unreachable.
      IRBuilder<> b(&*newFunc->getEntryBlock().begin());
      RequestContext context2{nullptr, &b};
      EmitNoDerivativeError(ss.str(), todiff, context2);
      return newFunc;
    }
    llvm::errs() << "mod: " << *todiff->getParent() << "\n";
    llvm::errs() << *todiff << "\n";
    llvm_unreachable("attempting to differentiate function without definition");
  }
  gutils->FreeMemory = freeMemory;
  if (mode == DerivativeMode::ForwardModeSplit && augmenteddata)
    gutils->packedTapeFields = &augmenteddata->packedTapeFields;

  const SmallPtrSet<BasicBlock *, 4> guaranteedUnreachable =
      getGuaranteedUnreachable(gutils->oldFunc);

  gutils->forceActiveDetection();
  checkNumberParts(gutils);

  // TODO populate with actual unnecessaryInstructions once the dependency
  // cycle with activity analysis is removed
  SmallPtrSet<const Instruction *, 4> unnecessaryInstructionsTmp;
  for (auto BB : guaranteedUnreachable) {
    for (auto &I : *BB)
      unnecessaryInstructionsTmp.insert(&I);
  }
  if (mode == DerivativeMode::ForwardModeSplit)
    gutils->computeGuaranteedFrees();

  SmallPtrSet<const Value *, 4> unnecessaryValues;
  SmallPtrSet<const Instruction *, 4> unnecessaryInstructions;
  SmallPtrSet<const Instruction *, 4> unnecessaryStores;

  AdjointGenerator *maker;

  std::unique_ptr<const std::map<Instruction *, bool>> can_modref_map;
  if (mode == DerivativeMode::ForwardModeSplit) {
    std::vector<bool> _overwritten_argsPP = _overwritten_args;

    gutils->computeGuaranteedFrees();
    CacheAnalysis CA(
        gutils->allocationsWithGuaranteedFree,
        gutils->rematerializableAllocations, gutils->TR, *gutils->OrigAA,
        gutils->oldFunc,
        PPC.FAM.getResult<ScalarEvolutionAnalysis>(*gutils->oldFunc),
        *gutils->OrigLI, *gutils->OrigDT, TLI, guaranteedUnreachable,
        subsequent_calls_may_write, subsequent_write_tags, _overwritten_argsPP,
        mode, omp, gutils);
    const CallOverwriteMap overwritten_args_map =
        CA.compute_overwritten_args_for_callsites();
    gutils->overwritten_args_map_ptr = &overwritten_args_map;
    can_modref_map = std::make_unique<const std::map<Instruction *, bool>>(
        CA.compute_uncacheable_load_map());
    gutils->can_modref_map = can_modref_map.get();

    // requires is_value_needed_in_reverse, that needs unnecessaryValues
    // sets knownRecomputeHeuristic
    gutils->computeMinCache();

    // Requires knownRecomputeCache to be set as call to getContext
    // itself calls createCacheForScope
    gutils->forceAugmentedReturns();

    auto getIndex = [&](Instruction *I, CacheType u,
                        IRBuilder<> &B) -> unsigned {
      assert(augmenteddata);
      return gutils->getIndex(std::make_pair(I, u), augmenteddata->tapeIndices,
                              B);
    };

    calculateUnusedValuesInFunction(
        *gutils->oldFunc, unnecessaryValues, unnecessaryInstructions,
        returnUsed, mode, gutils, TLI, constant_args, guaranteedUnreachable);
    gutils->unnecessaryValuesP = &unnecessaryValues;

    calculateUnusedStoresInFunction(*gutils->oldFunc, unnecessaryStores,
                                    unnecessaryInstructions, gutils, TLI);

    maker = new AdjointGenerator(mode, gutils, constant_args, retType, getIndex,
                                 overwritten_args_map, augmenteddata, nullptr,
                                 unnecessaryValues, unnecessaryInstructions,
                                 unnecessaryStores, guaranteedUnreachable);

    if (additionalArg) {
      auto v = gutils->newFunc->arg_end();
      v--;
      Value *additionalValue = v;
      assert(augmenteddata);

      // `tapeType` is only recorded for a tape kept in memory, which the
      // argument then points to. Comparing types misses a single-pointer tape
      // (with opaque pointers, or with `i8*` under typed pointers).
      if (augmenteddata->tapeType) {
        IRBuilder<> BuilderZ(gutils->inversionAllocs);
        if (!augmenteddata->tapeType->isEmptyTy()) {
          auto tapep = BuilderZ.CreatePointerCast(
              additionalValue, getUnqual(augmenteddata->tapeType));
          LoadInst *truetape =
              BuilderZ.CreateLoad(augmenteddata->tapeType, tapep, "truetape");
          truetape->setMetadata("enzyme_mustcache",
                                MDNode::get(truetape->getContext(), {}));
          if (augmenteddata->tapeTrueType)
            truetape->setMetadata("enzyme_truetype",
                                  augmenteddata->tapeTrueType);

          if (!omp && gutils->FreeMemory) {
            auto freed = CreateDealloc(BuilderZ, additionalValue);
            if (augmenteddata->programTape &&
                poolAllocationsNeedPairing(*gutils->newFunc->getParent()))
              clearPoolMark(freed);
          }
          additionalValue = truetape;
        } else {
          if (gutils->FreeMemory) {
            auto size = gutils->newFunc->getParent()
                            ->getDataLayout()
                            .getTypeAllocSizeInBits(augmenteddata->tapeType);
            if (size != 0) {
              auto freed = CreateDealloc(BuilderZ, additionalValue);
              if (augmenteddata->programTape &&
                  poolAllocationsNeedPairing(*gutils->newFunc->getParent()))
                clearPoolMark(freed);
            }
          }
          additionalValue = UndefValue::get(augmenteddata->tapeType);
        }
      }

      // TODO here finish up making recursive structs simply pass in i8*
      gutils->setTape(additionalValue);
    }
  } else {
    gutils->forceAugmentedReturns();
    calculateUnusedValuesInFunction(
        *gutils->oldFunc, unnecessaryValues, unnecessaryInstructions,
        returnUsed, mode, gutils, TLI, constant_args, guaranteedUnreachable);
    gutils->unnecessaryValuesP = &unnecessaryValues;

    calculateUnusedStoresInFunction(*gutils->oldFunc, unnecessaryStores,
                                    unnecessaryInstructions, gutils, TLI);
    maker = new AdjointGenerator(mode, gutils, constant_args, retType, nullptr,
                                 {}, nullptr, nullptr, unnecessaryValues,
                                 unnecessaryInstructions, unnecessaryStores,
                                 guaranteedUnreachable);
  }

  for (BasicBlock &oBB : *gutils->oldFunc) {
    // Don't create derivatives for code that results in termination
    if (guaranteedUnreachable.find(&oBB) != guaranteedUnreachable.end()) {
      for (auto &I : oBB) {
        maker->eraseIfUnused(I, /*erase*/ true, /*check*/ true);
      }
      continue;
    }

    auto term = oBB.getTerminator();
    assert(term);
    if (!isa<ReturnInst>(term) && !isAnyBranch(term) &&
        !isa<SwitchInst>(term)) {
      llvm::errs() << *oBB.getParent() << "\n";
      llvm::errs() << "unknown terminator instance " << *term << "\n";
      assert(0 && "unknown terminator inst");
    }

    auto first = oBB.begin();
    auto last = oBB.empty() ? oBB.end() : std::prev(oBB.end());
    for (auto it = first; it != last; ++it) {
      maker->visit(&*it);
    }

    createTerminator(gutils, &oBB, retType, returnUsed, retActive);
  }

  if (mode == DerivativeMode::ForwardModeSplit && augmenteddata)
    restoreCache(gutils, augmenteddata->tapeIndices, guaranteedUnreachable);

  gutils->eraseFictiousPHIs();
  gutils->separateProgramFromCaches();

  BasicBlock *entry = &gutils->newFunc->getEntryBlock();

  auto Arch =
      llvm::Triple(gutils->newFunc->getParent()->getTargetTriple()).getArch();

  cleanupInversionAllocs(gutils, entry);
  clearFunctionAttributes(gutils->newFunc);
  restoreArgumentPromises(gutils, constant_args);

  if (llvm::verifyFunction(*gutils->newFunc, &llvm::errs())) {
    llvm::errs() << *gutils->oldFunc << "\n";
    llvm::errs() << *gutils->newFunc << "\n";
    report_fatal_error("function failed verification (4)");
  }

  auto nf = gutils->newFunc;
  delete gutils;
  delete maker;

  PPC.LowerAllocAddr(nf);

  {
    PreservedAnalyses PA;
    PPC.FAM.invalidate(*nf, PA);
  }
  PPC.AlwaysInline(nf);
  if (Arch == Triple::nvptx || Arch == Triple::nvptx64)
    PPC.ReplaceReallocs(nf, /*mem2reg*/ true);

  if (PostOpt)
    PPC.optimizeIntermediate(nf);
  if (EnzymePrint) {
    llvm::errs() << *nf << "\n";
  }
  return nf;
}

static Value *floatValTruncate(IRBuilderBase &B, Value *v,
                               FloatTruncation truncation) {
  if (truncation.isToFPRT())
    return v;

  Type *toTy = truncation.getToType(B.getContext());
  if (auto vty = dyn_cast<VectorType>(v->getType()))
    toTy = VectorType::get(toTy, vty->getElementCount());
  return B.CreateFPTrunc(v, toTy, "enzyme_trunc");
}

static Value *floatValExpand(IRBuilderBase &B, Value *v,
                             FloatTruncation truncation) {
  if (truncation.isToFPRT())
    return v;

  Type *fromTy = truncation.getFromType(B.getContext());
  if (auto vty = dyn_cast<VectorType>(v->getType()))
    fromTy = VectorType::get(fromTy, vty->getElementCount());
  return B.CreateFPExt(v, fromTy, "enzyme_exp");
}

static Value *floatMemTruncate(IRBuilderBase &B, Value *v,
                               FloatTruncation truncation) {
  if (isa<VectorType>(v->getType()))
    report_fatal_error("vector operations not allowed in mem trunc mode");

  Type *toTy = truncation.getToType(B.getContext());
  return B.CreateBitCast(v, toTy);
}

static Value *floatMemExpand(IRBuilderBase &B, Value *v,
                             FloatTruncation truncation) {
  if (isa<VectorType>(v->getType()))
    report_fatal_error("vector operations not allowed in mem trunc mode");

  Type *fromTy = truncation.getFromType(B.getContext());
  return B.CreateBitCast(v, fromTy);
}

class TruncateUtils {
protected:
  FloatTruncation truncation;
  llvm::Module *M;
  Type *fromType;
  Type *toType;
  LLVMContext &ctx;

private:
  std::string getOriginalFPRTName(std::string Name) {
    return std::string(EnzymeFPRTOriginalPrefix) + truncation.mangleFrom() +
           "_" + Name;
  }
  std::string getFPRTName(std::string Name) {
    return std::string(EnzymeFPRTPrefix) + truncation.mangleFrom() + "_" + Name;
  }

  // Creates a function which contains the original floating point operation.
  // The user can use this to compare results against.
  void createOriginalFPRTFunc(Instruction &I, std::string Name,
                              SmallVectorImpl<Value *> &Args,
                              llvm::Type *RetTy) {
    auto MangledName = getOriginalFPRTName(Name);
    auto F = M->getFunction(MangledName);
    if (!F) {
      SmallVector<Type *, 4> ArgTypes;
      for (auto Arg : Args)
        ArgTypes.push_back(Arg->getType());
      FunctionType *FnTy =
          FunctionType::get(RetTy, ArgTypes, /*is_vararg*/ false);
      F = Function::Create(FnTy, Function::ExternalLinkage, MangledName, M);
    }
    if (F->isDeclaration()) {
      BasicBlock *Entry = BasicBlock::Create(F->getContext(), "entry", F);
      auto ClonedI = I.clone();
      for (unsigned It = 0; It < Args.size(); It++)
        ClonedI->setOperand(It, F->getArg(It));
      auto Return = ReturnInst::Create(F->getContext(), ClonedI, Entry);
      insertBeforeInst(ClonedI, Return);
    }
  }

  Function *getFPRTFunc(std::string Name, SmallVectorImpl<Value *> &Args,
                        llvm::Type *RetTy) {
    auto MangledName = getFPRTName(Name);
    auto F = M->getFunction(MangledName);
    if (!F) {
      SmallVector<Type *, 4> ArgTypes;
      for (auto Arg : Args)
        ArgTypes.push_back(Arg->getType());
      FunctionType *FnTy =
          FunctionType::get(RetTy, ArgTypes, /*is_vararg*/ false);
      F = Function::Create(FnTy, Function::ExternalLinkage, MangledName, M);
    }
    return F;
  }

  CallInst *createFPRTGeneric(llvm::IRBuilderBase &B, std::string Name,
                              const SmallVectorImpl<Value *> &ArgsIn,
                              llvm::Type *RetTy) {
    SmallVector<Value *, 5> Args(ArgsIn.begin(), ArgsIn.end());
    Args.push_back(B.getInt64(truncation.getTo().exponentWidth));
    Args.push_back(B.getInt64(truncation.getTo().significandWidth));
    Args.push_back(B.getInt64(truncation.getMode()));
    auto FprtFunc = getFPRTFunc(Name, Args, RetTy);
    return cast<CallInst>(B.CreateCall(FprtFunc, Args));
  }

public:
  TruncateUtils(FloatTruncation truncation, Module *M)
      : truncation(truncation), M(M), ctx(M->getContext()) {
    fromType = truncation.getFromType(ctx);
    toType = truncation.getToType(ctx);
    if (fromType == toType)
      assert(truncation.isToFPRT());
  }

  Type *getFromType() { return fromType; }

  Type *getToType() { return toType; }

  CallInst *createFPRTConstCall(llvm::IRBuilderBase &B, Value *V) {
    assert(V->getType() == getFromType());
    SmallVector<Value *, 1> Args;
    Args.push_back(V);
    return createFPRTGeneric(B, "const", Args, getToType());
  }
  CallInst *createFPRTNewCall(llvm::IRBuilderBase &B, Value *V) {
    assert(V->getType() == getFromType());
    SmallVector<Value *, 1> Args;
    Args.push_back(V);
    return createFPRTGeneric(B, "new", Args, getToType());
  }
  CallInst *createFPRTGetCall(llvm::IRBuilderBase &B, Value *V) {
    SmallVector<Value *, 1> Args;
    Args.push_back(V);
    return createFPRTGeneric(B, "get", Args, getToType());
  }
  CallInst *createFPRTDeleteCall(llvm::IRBuilderBase &B, Value *V) {
    SmallVector<Value *, 1> Args;
    Args.push_back(V);
    return createFPRTGeneric(B, "delete", Args, B.getVoidTy());
  }
  CallInst *createFPRTOpCall(llvm::IRBuilderBase &B, llvm::Instruction &I,
                             llvm::Type *RetTy,
                             SmallVectorImpl<Value *> &ArgsIn) {
    std::string Name;
    if (auto BO = dyn_cast<BinaryOperator>(&I)) {
      Name = "binop_" + std::string(BO->getOpcodeName());
    } else if (auto II = dyn_cast<IntrinsicInst>(&I)) {
      auto FOp = II->getCalledFunction();
      assert(FOp);
      Name = "intr_" + std::string(FOp->getName());
      for (auto &C : Name)
        if (C == '.')
          C = '_';
    } else if (auto CI = dyn_cast<CallInst>(&I)) {
      if (auto F = CI->getCalledFunction())
        Name = "func_" + std::string(F->getName());
      else
        llvm_unreachable(
            "Unexpected indirect call inst for conversion to FPRT");
    } else if (auto CI = dyn_cast<FCmpInst>(&I)) {
      Name = "fcmp_" + std::string(CI->getPredicateName(CI->getPredicate()));
    } else {
      llvm_unreachable("Unexpected instruction for conversion to FPRT");
    }
    createOriginalFPRTFunc(I, Name, ArgsIn, RetTy);
    return createFPRTGeneric(B, Name, ArgsIn, RetTy);
  }
};

class TruncateGenerator : public llvm::InstVisitor<TruncateGenerator>,
                          public TruncateUtils {
private:
  ValueToValueMapTy &originalToNewFn;
  FloatTruncation truncation;
  Function *oldFunc;
  Function *newFunc;
  TruncateMode mode;
  EnzymeLogic &Logic;
  LLVMContext &ctx;

public:
  TruncateGenerator(ValueToValueMapTy &originalToNewFn,
                    FloatTruncation truncation, Function *oldFunc,
                    Function *newFunc, EnzymeLogic &Logic)
      : TruncateUtils(truncation, newFunc->getParent()),
        originalToNewFn(originalToNewFn), truncation(truncation),
        oldFunc(oldFunc), newFunc(newFunc), mode(truncation.getMode()),
        Logic(Logic), ctx(newFunc->getContext()) {}

  void checkHandled(llvm::Instruction &inst) {
    // TODO
    // if (all_of(inst.getOperandList(),
    //            [&](Use *use) { return use->get()->getType() == fromType; }))
    //   todo(inst);
  }

  // TODO
  void handleTrunc();
  void hendleIntToFloat();
  void handleFloatToInt();

  void visitInstruction(llvm::Instruction &inst) {
    using namespace llvm;

    // TODO explicitly handle all instructions rather than using the catch all
    // below

    switch (inst.getOpcode()) {
      // #include "InstructionDerivatives.inc"
    default:
      break;
    }

    checkHandled(inst);
  }

  Value *truncate(IRBuilder<> &B, Value *v) {
    switch (mode) {
    case TruncMemMode:
      if (isa<ConstantFP>(v))
        return createFPRTConstCall(B, v);
      return floatMemTruncate(B, v, truncation);
    case TruncOpMode:
    case TruncOpFullModuleMode:
      return floatValTruncate(B, v, truncation);
    }
    llvm_unreachable("Unknown trunc mode");
  }

  Value *expand(IRBuilder<> &B, Value *v) {
    switch (mode) {
    case TruncMemMode:
      return floatMemExpand(B, v, truncation);
    case TruncOpMode:
    case TruncOpFullModuleMode:
      return floatValExpand(B, v, truncation);
    }
    llvm_unreachable("Unknown trunc mode");
  }

  void todo(llvm::Instruction &I) {
    std::string s;
    llvm::raw_string_ostream ss(s);
    ss << "cannot handle unknown instruction\n" << I;
    if (CustomErrorHandler) {
      IRBuilder<> Builder2(getNewFromOriginal(&I));
      LLVMBuilderRef BR = startCallbackBuilder(Builder2);
      CustomErrorHandler(ss.str().c_str(), wrap(&I), ErrorType::NoTruncate,
                         this, nullptr, BR);
      finishCallbackBuilder(BR, Builder2);
      return;
    } else {
      EmitFailure("NoTruncate", I.getDebugLoc(), &I, ss.str());
      return;
    }
  }

  void visitAllocaInst(llvm::AllocaInst &I) { return; }
  void visitICmpInst(llvm::ICmpInst &I) { return; }
  void visitFCmpInst(llvm::FCmpInst &CI) {
    switch (mode) {
    case TruncMemMode: {
      auto LHS = getNewFromOriginal(CI.getOperand(0));
      auto RHS = getNewFromOriginal(CI.getOperand(1));
      if (LHS->getType() != getFromType())
        return;

      auto newI = getNewFromOriginal(&CI);
      IRBuilder<> B(newI);
      auto truncLHS = truncate(B, LHS);
      auto truncRHS = truncate(B, RHS);

      SmallVector<Value *, 2> Args;
      Args.push_back(LHS);
      Args.push_back(RHS);
      Instruction *nres;
      if (truncation.isToFPRT())
        nres = createFPRTOpCall(B, CI, B.getInt1Ty(), Args);
      else
        nres =
            cast<FCmpInst>(B.CreateFCmp(CI.getPredicate(), truncLHS, truncRHS));
      nres->takeName(newI);
      nres->copyIRFlags(newI);
      newI->replaceAllUsesWith(nres);
      newI->eraseFromParent();
      return;
    }
    case TruncOpMode:
    case TruncOpFullModuleMode:
      return;
    }
  }
  void visitLoadInst(llvm::LoadInst &LI) {
    auto alignment = LI.getAlign();
    visitLoadLike(LI, alignment);
  }
  void visitStoreInst(llvm::StoreInst &SI) {
    auto align = SI.getAlign();
    visitCommonStore(SI, SI.getPointerOperand(), SI.getValueOperand(), align,
                     SI.isVolatile(), SI.getOrdering(), SI.getSyncScopeID(),
                     /*mask=*/nullptr);
  }
  void visitGetElementPtrInst(llvm::GetElementPtrInst &gep) { return; }
  void visitPHINode(llvm::PHINode &phi) { return; }
  void visitCastInst(llvm::CastInst &CI) {
    switch (mode) {
    case TruncMemMode: {
      if (CI.getSrcTy() == getFromType() || CI.getDestTy() == getFromType())
        todo(CI);
      return;
    }
    case TruncOpMode:
    case TruncOpFullModuleMode:
      return;
    }
  }
  void visitSelectInst(llvm::SelectInst &SI) {
    switch (mode) {
    case TruncMemMode: {
      auto newI = getNewFromOriginal(&SI);
      IRBuilder<> B(newI);
      auto newT = truncate(B, getNewFromOriginal(SI.getTrueValue()));
      auto newF = truncate(B, getNewFromOriginal(SI.getFalseValue()));
      auto nres = cast<SelectInst>(
          B.CreateSelect(getNewFromOriginal(SI.getCondition()), newT, newF));
      nres->takeName(newI);
      nres->copyIRFlags(newI);
      newI->replaceAllUsesWith(expand(B, nres));
      newI->eraseFromParent();
      return;
    }
    case TruncOpMode:
    case TruncOpFullModuleMode:
      return;
    }
    llvm_unreachable("");
  }
  void visitExtractElementInst(llvm::ExtractElementInst &EEI) { return; }
  void visitInsertElementInst(llvm::InsertElementInst &EEI) { return; }
  void visitShuffleVectorInst(llvm::ShuffleVectorInst &EEI) { return; }
  void visitExtractValueInst(llvm::ExtractValueInst &EEI) { return; }
  void visitInsertValueInst(llvm::InsertValueInst &EEI) { return; }
  void visitBinaryOperator(llvm::BinaryOperator &BO) {
    auto oldLHS = BO.getOperand(0);
    auto oldRHS = BO.getOperand(1);

    if (oldLHS->getType() != getFromType() &&
        oldRHS->getType() != getFromType())
      return;

    switch (BO.getOpcode()) {
    default:
      break;
    case BinaryOperator::Add:
    case BinaryOperator::Sub:
    case BinaryOperator::Mul:
    case BinaryOperator::UDiv:
    case BinaryOperator::SDiv:
    case BinaryOperator::URem:
    case BinaryOperator::SRem:
    case BinaryOperator::AShr:
    case BinaryOperator::LShr:
    case BinaryOperator::Shl:
    case BinaryOperator::And:
    case BinaryOperator::Or:
    case BinaryOperator::Xor:
      assert(0 && "Invalid binop opcode for float arg");
      return;
    }

    auto newI = getNewFromOriginal(&BO);
    IRBuilder<> B(newI);
    auto newLHS = truncate(B, getNewFromOriginal(oldLHS));
    auto newRHS = truncate(B, getNewFromOriginal(oldRHS));
    Instruction *nres = nullptr;
    if (truncation.isToFPRT()) {
      SmallVector<Value *, 2> Args({newLHS, newRHS});
      nres = createFPRTOpCall(B, BO, truncation.getToType(ctx), Args);
    } else {
      nres = cast<Instruction>(B.CreateBinOp(BO.getOpcode(), newLHS, newRHS));
    }
    nres->takeName(newI);
    nres->copyIRFlags(newI);
    newI->replaceAllUsesWith(expand(B, nres));
    newI->eraseFromParent();
    return;
  }
  void visitMemSetInst(llvm::MemSetInst &MS) { visitMemSetCommon(MS); }
  void visitMemSetCommon(llvm::CallInst &MS) { return; }
  void visitMemTransferInst(llvm::MemTransferInst &MTI) {
    using namespace llvm;
    Value *isVolatile = getNewFromOriginal(MTI.getOperand(3));
    auto srcAlign = MTI.getSourceAlign();
    auto dstAlign = MTI.getDestAlign();
    visitMemTransferCommon(MTI.getIntrinsicID(), srcAlign, dstAlign, MTI,
                           MTI.getOperand(0), MTI.getOperand(1),
                           getNewFromOriginal(MTI.getOperand(2)), isVolatile);
  }
  void visitMemTransferCommon(llvm::Intrinsic::ID ID, llvm::MaybeAlign srcAlign,
                              llvm::MaybeAlign dstAlign, llvm::CallInst &MTI,
                              llvm::Value *orig_dst, llvm::Value *orig_src,
                              llvm::Value *new_size, llvm::Value *isVolatile) {
    return;
  }
  void visitFenceInst(llvm::FenceInst &FI) { return; }

  bool handleIntrinsic(llvm::CallInst &CI, Intrinsic::ID ID) {
    if (isDbgInfoIntrinsic(ID))
      return true;

    auto newI = cast<llvm::CallInst>(getNewFromOriginal(&CI));
    IRBuilder<> B(newI);

    SmallVector<Value *, 2> orig_ops(CI.arg_size());
    for (unsigned i = 0; i < CI.arg_size(); ++i)
      orig_ops[i] = CI.getOperand(i);

    bool hasFromType = false;
    SmallVector<Value *, 2> new_ops(CI.arg_size());
    for (unsigned i = 0; i < CI.arg_size(); ++i) {
      if (orig_ops[i]->getType() == getFromType()) {
        new_ops[i] = truncate(B, getNewFromOriginal(orig_ops[i]));
        hasFromType = true;
      } else {
        new_ops[i] = getNewFromOriginal(orig_ops[i]);
      }
    }
    Type *retTy = CI.getType();
    if (CI.getType() == getFromType()) {
      hasFromType = true;
      retTy = getToType();
    }

    if (!hasFromType)
      return false;

    Instruction *intr = nullptr;
    Value *nres = nullptr;
    if (truncation.isToFPRT()) {
      nres = intr = createFPRTOpCall(B, CI, retTy, new_ops);
    } else {
      // TODO check that the intrinsic is overloaded
      nres = intr =
          createIntrinsicCall(B, ID, retTy, new_ops, &CI, CI.getName());
    }
    if (newI->getType() == getFromType())
      nres = expand(B, nres);
    intr->copyIRFlags(newI);
    newI->replaceAllUsesWith(nres);
    newI->eraseFromParent();
    return true;
  }
  void visitIntrinsicInst(llvm::IntrinsicInst &II) {
    handleIntrinsic(II, II.getIntrinsicID());
  }

  void visitReturnInst(llvm::ReturnInst &I) { return; }

#if LLVM_VERSION_MAJOR >= 24
  void visitCondBrInst(llvm::CondBrInst &I) { return; }
  void visitUncondBrInst(llvm::UncondBrInst &I) { return; }
#else
  void visitBranchInst(llvm::BranchInst &I) { return; }
#endif
  void visitSwitchInst(llvm::SwitchInst &I) { return; }
  void visitUnreachableInst(llvm::UnreachableInst &I) { return; }
  void visitLoadLike(llvm::Instruction &I, llvm::MaybeAlign alignment,
                     llvm::Value *mask = nullptr,
                     llvm::Value *orig_maskInit = nullptr) {
    return;
  }

  void visitCommonStore(llvm::Instruction &I, llvm::Value *orig_ptr,
                        llvm::Value *orig_val, llvm::MaybeAlign prevalign,
                        bool isVolatile, llvm::AtomicOrdering ordering,
                        llvm::SyncScope::ID syncScope, llvm::Value *mask) {
    return;
  }

  bool
  handleAdjointForIntrinsic(llvm::Intrinsic::ID ID, llvm::Instruction &I,
                            llvm::SmallVectorImpl<llvm::Value *> &orig_ops) {
    using namespace llvm;

    if (isNVLoad(&I)) {
      auto CI = cast<ConstantInt>(I.getOperand(1));
      visitLoadLike(I, /*Align*/ MaybeAlign(CI->getZExtValue()));
      return true;
    }

    if (ID == Intrinsic::masked_store) {
      auto align0 = cast<ConstantInt>(I.getOperand(2))->getZExtValue();
      auto align = MaybeAlign(align0);
      visitCommonStore(I, /*orig_ptr*/ I.getOperand(1),
                       /*orig_val*/ I.getOperand(0), align,
                       /*isVolatile*/ false, llvm::AtomicOrdering::NotAtomic,
                       SyncScope::SingleThread,
                       /*mask*/ getNewFromOriginal(I.getOperand(3)));
      return true;
    }
    if (ID == Intrinsic::masked_load) {
      auto align0 = cast<ConstantInt>(I.getOperand(1))->getZExtValue();
      auto align = MaybeAlign(align0);
      visitLoadLike(I, align,
                    /*mask*/ getNewFromOriginal(I.getOperand(2)),
                    /*orig_maskInit*/ I.getOperand(3));
      return true;
    }

    return false;
  }

  llvm::Value *getNewFromOriginal(llvm::Value *v) {
    auto found = originalToNewFn.find(v);
    assert(found != originalToNewFn.end());
    return found->second;
  }

  llvm::Instruction *getNewFromOriginal(llvm::Instruction *v) {
    return cast<Instruction>(getNewFromOriginal((llvm::Value *)v));
  }

  bool handleKnownCalls(llvm::CallInst &call, llvm::Function *called,
                        llvm::StringRef funcName,
                        llvm::CallInst *const newCall) {
    return false;
  }

  Value *GetShadow(RequestContext &ctx, Value *v) {
    if (auto F = dyn_cast<Function>(v))
      return Logic.CreateTruncateFunc(ctx, F, truncation, mode);
    llvm::errs() << " unknown get truncated func: " << *v << "\n";
    llvm_unreachable("unknown get truncated func");
    return v;
  }
  // Return
  void visitCallInst(llvm::CallInst &CI) {
    Intrinsic::ID ID;
    StringRef funcName = getFuncNameFromCall(const_cast<CallInst *>(&CI));
    if (isMemFreeLibMFunction(funcName, &ID))
      if (handleIntrinsic(CI, ID))
        return;

    using namespace llvm;

    CallInst *const newCall = cast<CallInst>(getNewFromOriginal(&CI));
    IRBuilder<> BuilderZ(newCall);

    if (auto called = CI.getCalledFunction())
      if (handleKnownCalls(CI, called, getFuncNameFromCall(&CI), newCall))
        return;

    if (mode != TruncOpFullModuleMode) {
      RequestContext ctx(&CI, &BuilderZ);
      auto val = GetShadow(ctx, getNewFromOriginal(CI.getCalledOperand()));
      newCall->setCalledOperand(val);
    }
    return;
  }
  void visitFPTruncInst(FPTruncInst &I) { return; }
  void visitFPExtInst(FPExtInst &I) { return; }
  void visitFPToUIInst(FPToUIInst &I) { return; }
  void visitFPToSIInst(FPToSIInst &I) { return; }
  void visitUIToFPInst(UIToFPInst &I) { return; }
  void visitSIToFPInst(SIToFPInst &I) { return; }
};

bool EnzymeLogic::CreateTruncateValue(RequestContext context, Value *v,
                                      FloatRepresentation from,
                                      FloatRepresentation to, bool isTruncate) {
  assert(context.req && context.ip);

  IRBuilderBase &B = *context.ip;

  Value *converted = nullptr;
  auto truncation = FloatTruncation(from, to, TruncMemMode);
  TruncateUtils TU(truncation, B.GetInsertBlock()->getParent()->getParent());
  if (isTruncate)
    converted = TU.createFPRTNewCall(B, v);
  else
    converted = TU.createFPRTGetCall(B, v);
  assert(converted);

  context.req->replaceAllUsesWith(converted);
  context.req->eraseFromParent();

  return true;
}

llvm::Function *EnzymeLogic::CreateTruncateFunc(RequestContext context,
                                                llvm::Function *totrunc,
                                                FloatTruncation truncation,
                                                TruncateMode mode) {
  TruncateCacheKey tup(totrunc, truncation, mode);
  if (TruncateCachedFunctions.find(tup) != TruncateCachedFunctions.end()) {
    return TruncateCachedFunctions.find(tup)->second;
  }

  FunctionType *orig_FTy = totrunc->getFunctionType();
  SmallVector<Type *, 4> params;

  for (unsigned i = 0; i < orig_FTy->getNumParams(); ++i) {
    params.push_back(orig_FTy->getParamType(i));
  }

  Type *NewTy = totrunc->getReturnType();

  FunctionType *FTy = FunctionType::get(NewTy, params, totrunc->isVarArg());
  std::string truncName =
      std::string("__enzyme_done_truncate_") + truncateModeStr(mode) +
      "_func_" + truncation.mangleTruncation() + "_" + totrunc->getName().str();
  Function *NewF = Function::Create(FTy, totrunc->getLinkage(), truncName,
                                    totrunc->getParent());

  if (mode != TruncOpFullModuleMode)
    NewF->setLinkage(Function::LinkageTypes::InternalLinkage);

  TruncateCachedFunctions[tup] = NewF;

  if (totrunc->empty()) {
    std::string s;
    llvm::raw_string_ostream ss(s);
    ss << "No truncate mode found for " + totrunc->getName() << "\n";
    llvm::Value *toshow = totrunc;
    if (context.req) {
      toshow = context.req;
      ss << " at context: " << *context.req;
    } else {
      ss << *totrunc << "\n";
    }
    if (CustomErrorHandler) {
      LLVMBuilderRef BR =
          context.ip ? startCallbackBuilder(*context.ip) : nullptr;
      CustomErrorHandler(ss.str().c_str(), wrap(toshow),
                         ErrorType::NoDerivative, nullptr, wrap(totrunc), BR);
      if (BR)
        finishCallbackBuilder(BR, *context.ip);
      return NewF;
    }
    if (context.req) {
      EmitFailure("NoTruncate", context.req->getDebugLoc(), context.req,
                  ss.str());
      return NewF;
    }
    llvm::errs() << "mod: " << *totrunc->getParent() << "\n";
    llvm::errs() << *totrunc << "\n";
    llvm_unreachable("attempting to truncate function without definition");
  }

  ValueToValueMapTy originalToNewFn;

  for (auto i = totrunc->arg_begin(), j = NewF->arg_begin();
       i != totrunc->arg_end();) {
    originalToNewFn[i] = j;
    j->setName(i->getName());
    ++j;
    ++i;
  }

  SmallVector<ReturnInst *, 4> Returns;
  CloneFunctionInto(NewF, totrunc, originalToNewFn,
                    CloneFunctionChangeType::LocalChangesOnly, Returns, "",
                    nullptr);
  resetClonedGUID(NewF);
  dropPreservedLinkage(NewF);

  NewF->setLinkage(Function::LinkageTypes::InternalLinkage);

  TruncateGenerator handle(originalToNewFn, truncation, totrunc, NewF, *this);
  for (auto &BB : *totrunc)
    for (auto &I : BB)
      handle.visit(&I);

  if (llvm::verifyFunction(*NewF, &llvm::errs())) {
    llvm::errs() << *totrunc << "\n";
    llvm::errs() << *NewF << "\n";
    report_fatal_error("function failed verification (5)");
  }

  return NewF;
}

llvm::Function *EnzymeLogic::CreateBatch(RequestContext context,
                                         Function *tobatch, unsigned width,
                                         ArrayRef<BATCH_TYPE> arg_types,
                                         BATCH_TYPE ret_type) {

  BatchCacheKey tup = std::make_tuple(tobatch, width, arg_types, ret_type);
  if (BatchCachedFunctions.find(tup) != BatchCachedFunctions.end()) {
    return BatchCachedFunctions.find(tup)->second;
  }

  FunctionType *orig_FTy = tobatch->getFunctionType();
  SmallVector<Type *, 4> params;
  unsigned long numVecParams =
      std::count(arg_types.begin(), arg_types.end(), BATCH_TYPE::VECTOR);

  for (unsigned i = 0; i < orig_FTy->getNumParams(); ++i) {
    if (arg_types[i] == BATCH_TYPE::VECTOR) {
      Type *ty = GradientUtils::getShadowType(orig_FTy->getParamType(i), width);
      params.push_back(ty);
    } else {
      params.push_back(orig_FTy->getParamType(i));
    }
  }

  Type *NewTy = GradientUtils::getShadowType(tobatch->getReturnType(), width);

  FunctionType *FTy = FunctionType::get(NewTy, params, tobatch->isVarArg());
  Function *NewF =
      Function::Create(FTy, tobatch->getLinkage(),
                       "batch_" + tobatch->getName(), tobatch->getParent());

  if (tobatch->empty()) {
    std::string s;
    llvm::raw_string_ostream ss(s);
    ss << "No batch mode found for " + tobatch->getName() << "\n";
    llvm::Value *toshow = tobatch;
    if (context.req) {
      toshow = context.req;
      ss << " at context: " << *context.req;
    } else {
      ss << *tobatch << "\n";
    }
    if (CustomErrorHandler) {
      LLVMBuilderRef BR =
          context.ip ? startCallbackBuilder(*context.ip) : nullptr;
      CustomErrorHandler(ss.str().c_str(), wrap(toshow),
                         ErrorType::NoDerivative, nullptr, wrap(tobatch), BR);
      if (BR)
        finishCallbackBuilder(BR, *context.ip);
      return NewF;
    }
    if (context.req) {
      EmitFailure("NoDerivative", context.req->getDebugLoc(), context.req,
                  ss.str());
      return NewF;
    }
    llvm::errs() << "mod: " << *tobatch->getParent() << "\n";
    llvm::errs() << *tobatch << "\n";
    llvm_unreachable("attempting to batch function without definition");
  }

  NewF->setLinkage(Function::LinkageTypes::InternalLinkage);

  ValueToValueMapTy originalToNewFn;

  // Create placeholder for the old arguments
  BasicBlock *placeholderBB =
      BasicBlock::Create(NewF->getContext(), "placeholders", NewF);

  IRBuilder<> PlaceholderBuilder(placeholderBB);
  PlaceholderBuilder.SetCurrentDebugLocation(DebugLoc());
  ValueToValueMapTy vmap;
  auto DestArg = NewF->arg_begin();
  auto SrcArg = tobatch->arg_begin();

  for (unsigned i = 0; i < orig_FTy->getNumParams(); ++i) {
    Argument *arg = SrcArg;
    if (arg_types[i] == BATCH_TYPE::VECTOR) {
      auto placeholder = PlaceholderBuilder.CreatePHI(
          arg->getType(), 0, "placeholder." + arg->getName());
      vmap[arg] = placeholder;
    } else {
      vmap[arg] = DestArg;
    }
    DestArg->setName(arg->getName());
    DestArg++;
    SrcArg++;
  }

  SmallVector<ReturnInst *, 4> Returns;
  CloneFunctionInto(NewF, tobatch, vmap,
                    CloneFunctionChangeType::LocalChangesOnly, Returns, "",
                    nullptr);
  resetClonedGUID(NewF);
  dropPreservedLinkage(NewF);

  NewF->setLinkage(Function::LinkageTypes::InternalLinkage);

  // find instructions to vectorize (going up / overestimation)
  SmallPtrSet<Value *, 32> toVectorize;
  SetVector<llvm::Value *, std::deque<llvm::Value *>> refinelist;

  for (unsigned i = 0; i < tobatch->getFunctionType()->getNumParams(); i++) {
    if (arg_types[i] == BATCH_TYPE::VECTOR) {
      Argument *arg = tobatch->arg_begin() + i;
      toVectorize.insert(arg);
    }
  }

  for (auto &BB : *tobatch)
    for (auto &Inst : BB) {
      toVectorize.insert(&Inst);
      refinelist.insert(&Inst);
    }

  // find scalar instructions
  while (!refinelist.empty()) {
    Value *todo = *refinelist.begin();
    refinelist.erase(refinelist.begin());

    if (isa<ReturnInst>(todo) && ret_type == BATCH_TYPE::VECTOR)
      continue;

    if (isUnconditionalBranch(todo)) {
      toVectorize.erase(todo);
      continue;
    }

    if (auto call_inst = dyn_cast<CallInst>(todo)) {
      if (call_inst->getFunctionType()->isVoidTy() &&
          call_inst->getFunctionType()->getNumParams() == 0)
        toVectorize.erase(todo);
      continue;
    }

    if (auto todo_inst = dyn_cast<Instruction>(todo)) {

      if (todo_inst->mayReadOrWriteMemory())
        continue;

      if (isa<AllocaInst>(todo_inst))
        continue;

      SetVector<llvm::Value *, std::deque<llvm::Value *>> toCheck;
      toCheck.insert(todo_inst->op_begin(), todo_inst->op_end());
      SmallPtrSet<Value *, 8> safe;
      bool legal = true;
      while (!toCheck.empty()) {
        Value *cur = *toCheck.begin();
        toCheck.erase(toCheck.begin());

        if (!std::get<1>(safe.insert(cur)))
          continue;

        if (toVectorize.count(cur) == 0)
          continue;

        if (Instruction *cur_inst = dyn_cast<Instruction>(cur)) {
          if (!isa<CallInst>(cur_inst) && !cur_inst->mayReadOrWriteMemory()) {
            for (auto &op : cur_inst->operands())
              toCheck.insert(op);
            continue;
          }
        }

        legal = false;
        break;
      }

      if (legal)
        if (toVectorize.erase(todo))
          for (auto user : todo_inst->users())
            refinelist.insert(user);
    }
  }

  // unwrap arguments
  ValueMap<const Value *, std::vector<Value *>> vectorizedValues;
  auto entry = std::next(NewF->begin());
  IRBuilder<> Builder2(getFirstNonPHI(&*entry));
  Builder2.SetCurrentDebugLocation(DebugLoc());
  for (unsigned i = 0; i < FTy->getNumParams(); ++i) {
    Argument *orig_arg = tobatch->arg_begin() + i;
    Argument *arg = NewF->arg_begin() + i;

    if (arg_types[i] == BATCH_TYPE::SCALAR) {
      originalToNewFn[tobatch->arg_begin() + i] = arg;
      continue;
    }

    Instruction *placeholder = cast<Instruction>(vmap[orig_arg]);

    for (unsigned j = 0; j < width; ++j) {
      ExtractValueInst *argVecElem =
          cast<ExtractValueInst>(Builder2.CreateExtractValue(
              arg, {j},
              "unwrap" + (orig_arg->hasName()
                              ? "." + orig_arg->getName() + Twine(j)
                              : "")));
      if (j == 0) {
        placeholder->replaceAllUsesWith(argVecElem);
        placeholder->eraseFromParent();
      }
      vectorizedValues[orig_arg].push_back(argVecElem);
    }
  }

  placeholderBB->eraseFromParent();

  // update mapping with cloned basic blocks
  for (auto i = tobatch->begin(), j = NewF->begin();
       i != tobatch->end() && j != NewF->end(); ++i, ++j) {
    originalToNewFn[&*i] = &*j;
  }

  // update mapping with cloned scalar values and the first vectorized values
  auto J = inst_begin(NewF);
  // skip the unwrapped vector params
  std::advance(J, width * numVecParams);
  for (auto I = inst_begin(tobatch);
       I != inst_end(tobatch) && J != inst_end(NewF); ++I) {
    if (toVectorize.count(&*I) != 0) {
      vectorizedValues[&*I].push_back(&*J);
      ++J;
    } else {
      originalToNewFn[&*I] = &*J;
      ++J;
    }
  }

  // create placeholders for vector instructions 1..<n
  for (BasicBlock &BB : *tobatch) {
    for (Instruction &I : BB) {
      if (I.getType()->isVoidTy())
        continue;

      auto found = vectorizedValues.find(&I);
      if (found != vectorizedValues.end()) {
        Instruction *new_val_1 = cast<Instruction>(found->second.front());
        if (I.hasName())
          new_val_1->setName(I.getName() + "0");
        Instruction *insertPoint =
            new_val_1->getNextNode() ? new_val_1->getNextNode() : new_val_1;
        IRBuilder<> Builder2(insertPoint);
        Builder2.SetCurrentDebugLocation(DebugLoc());
#if LLVM_VERSION_MAJOR >= 18
        auto It = Builder2.GetInsertPoint();
        It.setHeadBit(true);
        Builder2.SetInsertPoint(It);
#endif
        for (unsigned i = 1; i < width; ++i) {
          PHINode *placeholder = Builder2.CreatePHI(I.getType(), 0);
          vectorizedValues[&I].push_back(placeholder);
          if (I.hasName())
            placeholder->setName("placeholder." + I.getName() + Twine(i));
        }
      }
    }
  }

  InstructionBatcher *batcher =
      new InstructionBatcher(tobatch, NewF, width, vectorizedValues,
                             originalToNewFn, toVectorize, *this);

  for (auto val : toVectorize) {
    if (auto inst = dyn_cast<Instruction>(val)) {
      batcher->visit(inst);
      if (batcher->hasError)
        break;
    }
  }

  if (batcher->hasError) {
    delete batcher;
    NewF->eraseFromParent();
    return BatchCachedFunctions[tup] = nullptr;
  }

  if (llvm::verifyFunction(*NewF, &llvm::errs())) {
    llvm::errs() << *tobatch << "\n";
    llvm::errs() << *NewF << "\n";
    report_fatal_error("function failed verification (4)");
  }

  delete batcher;

  return BatchCachedFunctions[tup] = NewF;
};

llvm::Function *
EnzymeLogic::CreateTrace(RequestContext context, llvm::Function *totrace,
                         const SmallPtrSetImpl<Function *> &sampleFunctions,
                         const SmallPtrSetImpl<Function *> &observeFunctions,
                         const StringSet<> &ActiveRandomVariables,
                         ProbProgMode mode, bool autodiff,
                         TraceInterface *interface) {
  TraceCacheKey tup(totrace, mode, autodiff, interface);
  if (TraceCachedFunctions.find(tup) != TraceCachedFunctions.end()) {
    return TraceCachedFunctions.find(tup)->second;
  }

  // Determine generative functions
  SmallPtrSet<Function *, 4> GenerativeFunctions;
  SetVector<Function *, std::deque<Function *>> workList;
  workList.insert(sampleFunctions.begin(), sampleFunctions.end());
  workList.insert(observeFunctions.begin(), observeFunctions.end());
  GenerativeFunctions.insert(sampleFunctions.begin(), sampleFunctions.end());
  GenerativeFunctions.insert(observeFunctions.begin(), observeFunctions.end());

  while (!workList.empty()) {
    auto todo = *workList.begin();
    workList.erase(workList.begin());

    for (auto &&U : todo->uses()) {
      if (auto &&call = dyn_cast<CallBase>(U.getUser())) {
        auto &&fun = call->getParent()->getParent();
        auto &&[it, inserted] = GenerativeFunctions.insert(fun);
        if (inserted)
          workList.insert(fun);
      }
    }
  }

  ValueToValueMapTy originalToNewFn;
  TraceUtils *tutils =
      TraceUtils::FromClone(mode, sampleFunctions, observeFunctions, interface,
                            totrace, originalToNewFn);
  TraceGenerator *tracer =
      new TraceGenerator(*this, tutils, autodiff, originalToNewFn,
                         GenerativeFunctions, ActiveRandomVariables);

  if (totrace->empty()) {
    std::string s;
    llvm::raw_string_ostream ss(s);
    ss << "No tracer found for " + totrace->getName() << "\n";
    llvm::Value *toshow = totrace;
    if (context.req) {
      toshow = context.req;
      ss << " at context: " << *context.req;
    } else {
      ss << *totrace << "\n";
    }
    if (CustomErrorHandler) {
      LLVMBuilderRef BR =
          context.ip ? startCallbackBuilder(*context.ip) : nullptr;
      CustomErrorHandler(ss.str().c_str(), wrap(toshow),
                         ErrorType::NoDerivative, nullptr, wrap(totrace), BR);
      if (BR)
        finishCallbackBuilder(BR, *context.ip);
      auto newFunc = tutils->newFunc;
      delete tracer;
      delete tutils;
      return newFunc;
    }
    if (context.req) {
      EmitFailure("NoDerivative", context.req->getDebugLoc(), context.req,
                  ss.str());
      auto newFunc = tutils->newFunc;
      delete tracer;
      delete tutils;
      return newFunc;
    }
    llvm::errs() << "mod: " << *totrace->getParent() << "\n";
    llvm::errs() << *totrace << "\n";
    llvm_unreachable("attempting to trace function without definition");
  }

  tracer->visit(totrace);

  if (verifyFunction(*tutils->newFunc, &errs())) {
    errs() << *totrace << "\n";
    errs() << *tutils->newFunc << "\n";
    report_fatal_error("function failed verification (4)");
  }

  Function *NewF = tutils->newFunc;

  delete tracer;
  delete tutils;

  if (!autodiff) {
    PPC.AlwaysInline(NewF);

    if (PostOpt)
      PPC.optimizeIntermediate(NewF);
    if (EnzymePrint) {
      errs() << *NewF << "\n";
    }
  }

  return TraceCachedFunctions[tup] = NewF;
}

llvm::Value *EnzymeLogic::CreateNoFree(RequestContext context,
                                       llvm::Value *todiff) {
  if (isa<InlineAsm>(todiff))
    return todiff;
  else if (auto F = dyn_cast<Function>(todiff))
    return CreateNoFree(context, F);
  // At -O0 clang emits a constructor as an alias of another one.
  if (auto GA = dyn_cast<GlobalAlias>(todiff))
    if (!GA->isInterposable())
      return CreateNoFree(context, GA->getAliasee());
  if (auto castinst = dyn_cast<ConstantExpr>(todiff))
    if (castinst->isCast()) {
      llvm::Constant *reps[] = {
          cast<llvm::Constant>(CreateNoFree(context, castinst->getOperand(0)))};
      return castinst->getWithOperands(reps);
    }

  // Alloca/allocations are unsafe here since one could store freeing functions
  // into them. For now we will be unsafe regarding indirect function call
  // frees.
  if (isa<AllocaInst>(todiff))
    return todiff;

  std::string demangledCall;

  {
    Value *mdiff = todiff;
    while (auto LI = dyn_cast<LoadInst>(mdiff)) {
      mdiff = LI->getPointerOperand();
    }

    if (auto CI = dyn_cast<CallInst>(todiff)) {
      if (auto F = CI->getCalledFunction()) {

        // clang-format off
      const char* NoFreeDemanglesStartsWith[] = {
          "std::__u::locale::use_facet(std::__u::locale::id&) const",
      };
        // clang-format on

        demangledCall = llvm::demangle(F->getName().str());
        // replace all '> >' with '>>'
        size_t start = 0;
        while ((start = demangledCall.find("> >", start)) !=
               std::string::npos) {
          demangledCall.replace(start, 3, ">>");
        }

        for (auto Name : NoFreeDemanglesStartsWith)
          if (startsWith(demangledCall, Name))
            return CI;
      }
    }
  }

  // clang-format off
  const char* NoFreeDemanglesStartsWith[] = {
    "std::basic_ostream<char, std::char_traits<char>>& std::__ostream_insert<char, std::char_traits<char>>",
    "std::basic_ostream<char, std::char_traits<char>>::operator<<",
    "std::ostream::operator<<",
    "std::ostream& std::ostream::_M_insert",
    "std::basic_ostream<char, std::char_traits<char>>& std::__ostream_insert",
  };
  // clang-format on

  if (auto CI = dyn_cast<CallInst>(todiff)) {
    TargetLibraryInfo &TLI =
        PPC.FAM.getResult<TargetLibraryAnalysis>(*CI->getParent()->getParent());
    if (isAllocationFunction(getFuncNameFromCall(CI), TLI))
      return CI;
    if (auto F = CI->getCalledFunction()) {

      demangledCall = llvm::demangle(F->getName().str());
      // replace all '> >' with '>>'
      size_t start = 0;
      while ((start = demangledCall.find("> >", start)) != std::string::npos) {
        demangledCall.replace(start, 3, ">>");
      }

      for (auto Name : NoFreeDemanglesStartsWith)
        if (startsWith(demangledCall, Name))
          return CI;
    }
  }
  if (auto PN = dyn_cast<PHINode>(todiff)) {
    Value *illegal = nullptr;
    for (auto &op : PN->incoming_values()) {

      if (auto CI = dyn_cast<CallInst>(op)) {
        TargetLibraryInfo &TLI = PPC.FAM.getResult<TargetLibraryAnalysis>(
            *CI->getParent()->getParent());
        if (isAllocationFunction(getFuncNameFromCall(CI), TLI))
          continue;
        if (auto F = CI->getCalledFunction()) {

          demangledCall = llvm::demangle(F->getName().str());
          // replace all '> >' with '>>'
          size_t start = 0;
          while ((start = demangledCall.find("> >", start)) !=
                 std::string::npos) {
            demangledCall.replace(start, 3, ">>");
          }

          bool legal = false;
          for (auto Name : NoFreeDemanglesStartsWith)
            if (startsWith(demangledCall, Name)) {
              legal = true;
              break;
            }
          if (!legal) {
            illegal = op;
            break;
          }
        }
        continue;
      }
      demangledCall = "";
      illegal = op;
      break;
    }
    if (!illegal)
      return PN;
  }

  if (auto GV = dyn_cast<GlobalVariable>(todiff)) {
    if (GV->getName() == "_ZSt4cerr")
      return GV;
    if (GV->getName() == "_ZSt4cout")
      return GV;
    if (GV->getName() == "_ZNSt3__u5wcoutE")
      return GV;
  }

  if (context.ip) {
    if (auto LI = dyn_cast<LoadInst>(todiff)) {
      if (auto smpl = simplifyLoad(LI))
        return CreateNoFree(context, smpl);
      auto prev = CreateNoFree(context, LI->getPointerOperand());
      if (prev == LI->getPointerOperand())
        return todiff;
      auto res = cast<LoadInst>(context.ip->CreateLoad(LI->getType(), prev));
      res->copyMetadata(*LI);
      return res;
    }
    if (auto CI = dyn_cast<CastInst>(todiff)) {
      auto prev = CreateNoFree(context, CI->getOperand(0));
      if (prev == CI->getOperand(0))
        return todiff;
      auto res = cast<CastInst>(
          context.ip->CreateCast(CI->getOpcode(), prev, CI->getType()));
      res->copyMetadata(*CI);
      return res;
    }
    if (auto gep = dyn_cast<GetElementPtrInst>(todiff)) {
      if (gep->hasAllConstantIndices() || gep->isInBounds()) {
        auto prev = CreateNoFree(context, gep->getPointerOperand());
        if (prev == gep->getPointerOperand())
          return todiff;
        SmallVector<Value *, 1> idxs;
        for (auto &ind : gep->indices())
          idxs.push_back(ind);
        auto res = cast<GetElementPtrInst>(
            context.ip->CreateGEP(gep->getSourceElementType(), prev, idxs));
        res->setIsInBounds(gep->isInBounds());
        res->copyMetadata(*gep);
        return res;
      }
    }
  }

  if (EnzymeAssumeUnknownNoFree) {
    return todiff;
  }

  std::string s;
  llvm::raw_string_ostream ss(s);
  ss << "No create nofree of unknown value\n";
  ss << *todiff << "\n";
  if (auto PN = dyn_cast<PHINode>(todiff)) {
    for (auto &op : PN->incoming_values()) {
      ss << " - " << *op << "\n";
    }
  }
  if (demangledCall.size()) {
    ss << " demangled (" << demangledCall << ")\n";
  }
  if (context.req) {
    ss << " at context: " << *context.req;
  }
  if (auto I = dyn_cast<Instruction>(todiff)) {
    auto fname = I->getParent()->getParent()->getName();
    if (startsWith(fname, "nofree_"))
      fname = fname.substr(7);
    std::string demangledName = llvm::demangle(fname.str());
    // replace all '> >' with '>>'
    size_t start = 0;
    while ((start = demangledName.find("> >", start)) != std::string::npos) {
      demangledName.replace(start, 3, ">>");
    }
    ss << " within func " << fname << " (" << demangledName << ")\n";
  }
  if (EmitNoDerivativeError(ss.str(), todiff, context)) {
    return todiff;
  }

  llvm::errs() << s;
  llvm_unreachable("unhandled, create no free");
}

llvm::Function *EnzymeLogic::CreateNoFree(RequestContext context, Function *F) {
  if (NoFreeCachedFunctions.find(F) != NoFreeCachedFunctions.end()) {
    return NoFreeCachedFunctions.find(F)->second;
  }
  bool hasNoFree = false;
  hasNoFree |= F->hasFnAttribute(Attribute::NoFree);
  if (hasNoFree)
    return F;

  TargetLibraryInfo &TLI = PPC.FAM.getResult<TargetLibraryAnalysis>(*F);

  StringRef funcName = getFuncName(F);
  if (isAllocationFunction(funcName, TLI))
    return F;

  // Julia may declare write barriers after the frontend marked the existing
  // declarations nofree, so do not rely on the attribute.
  if (isJuliaWriteBarrier(funcName))
    return F;

  // clang-format off
  static const StringSet<> NoFreeDemangles = {
      "std::__u::basic_istream<char, std::__u::char_traits<char>>::~basic_istream()",
      "std::__u::basic_filebuf<char, std::__u::char_traits<char>>::~basic_filebuf()",
      "std::__u::basic_ostream<char, std::__u::char_traits<char>>::~basic_ostream()",
      "std::__u::basic_streambuf<char, std::__u::char_traits<char>>::pubsync()",
      "std::__u::basic_ostream<char, std::__u::char_traits<char>>::write(char const*, long)",
      "std::__u::basic_filebuf<char, std::__u::char_traits<char>>::close()",
      "std::__u::basic_ios<wchar_t, std::__u::char_traits<wchar_t>>::imbue(std::__u::locale const&)",
      "std::__u::basic_filebuf<char, std::__u::char_traits<char>>::basic_filebuf()",
      "std::__u::basic_filebuf<char, std::__u::char_traits<char>>::open(char const*, unsigned int)",
      "std::__u::basic_streambuf<char, std::__u::char_traits<char>>::basic_streambuf()",
      "std::__u::basic_string<char, std::__u::char_traits<char>, std::__u::allocator<char>>::~basic_string()",
      "std::__u::basic_stringstream<char, std::__u::char_traits<char>, std::__u::allocator<char>>::~basic_stringstream()",
      "std::__u::basic_streambuf<char, std::__u::char_traits<char>>::~basic_streambuf()",
      "std::__u::basic_iostream<char, std::__u::char_traits<char>>::~basic_iostream()",
      "std::__u::basic_ios<char, std::__u::char_traits<char>>::~basic_ios()",
      "std::__u::ios_base::init(void*)",
      "std::__u::basic_ostream<wchar_t, std::__u::char_traits<wchar_t>>::put(wchar_t)",
      "std::__u::basic_ostream<char, std::__u::char_traits<char>>::put(char)",
      "std::__u::basic_ostream<char, std::__u::char_traits<char>>& std::__u::__put_character_sequence<char, std::__u::char_traits<char>>(std::__u::basic_ostream<char, std::__u::char_traits<char>>&, char const*, unsigned long)",
      "std::__u::basic_ostream<char, std::__u::char_traits<char>>& std::__u::operator<<<std::__u::char_traits<char>>(std::__u::basic_ostream<char, std::__u::char_traits<char>>&, char const*)",
      "std::__u::basic_ostream<char, std::__u::char_traits<char>>& std::__u::operator<<<std::__u::char_traits<char>>(std::__u::basic_ostream<char, std::__u::char_traits<char>>&, char)",
      "std::__u::basic_ostream<char, std::__u::char_traits<char>>::sentry::sentry(std::__u::basic_ostream<char, std::__u::char_traits<char>>&)",
      "std::__u::basic_ostream<char, std::__u::char_traits<char>>::flush()",
      "std::__u::basic_ostream<wchar_t, std::__u::char_traits<wchar_t>>::sentry::sentry(std::__u::basic_ostream<wchar_t, std::__u::char_traits<wchar_t>>&)",

      "std::__u::locale::~locale()",
      "std::__u::locale::operator=(std::__u::locale const&)",
      "std::__u::locale::locale(std::__u::locale const&)",
      "std::__u::locale::locale()",
      "std::__u::locale::global(std::__u::locale const&)",
      "std::__u::locale::locale(char const*)",
      "std::__u::ios_base::imbue(std::__u::locale const&)",
      "std::__u::locale::use_facet(std::__u::locale::id&) const",
      "std::__u::ios_base::getloc() const",
      "std::__u::ios_base::clear(unsigned int)",

      "std::basic_ostream<char, std::char_traits<char>>::basic_ostream(std::basic_streambuf<char, std::char_traits<char>>*)",
      "std::basic_ostream<char, std::char_traits<char>>::flush()",
      "std::basic_ostream<char, std::char_traits<char>>& std::__ostream_insert<char, std::char_traits<char> >(std::basic_ostream<char, std::char_traits<char> >&)",
      "std::basic_ostream<char, std::char_traits<char>>::put(char)",
      "std::basic_ostream<char, std::char_traits<char>>::~basic_ostream()",

      "std::basic_filebuf<char, std::char_traits<char>>::basic_filebuf()",
      "std::basic_filebuf<char, std::char_traits<char>>::open(char const*, std::_Ios_Openmode)",
      "std::basic_filebuf<char, std::char_traits<char>>::close()",
      "std::basic_filebuf<char, std::char_traits<char>>::~basic_filebuf()",

      "std::__detail::_Prime_rehash_policy::_M_need_rehash(unsigned long, unsigned long, unsigned long) const",

      "std::basic_streambuf<char, std::char_traits<char> >::xsputn(char const*, long)",

      "std::__cxx11::basic_ostringstream<char, std::char_traits<char>, std::allocator<char>>::basic_ostringstream()",
      "std::__cxx11::basic_ostringstream<char, std::char_traits<char>, std::allocator<char>>::str() const",
      "std::__cxx11::basic_ostringstream<char, std::char_traits<char>, std::allocator<char>>::~basic_ostringstream()",

      "std::basic_ios<char, std::char_traits<char> >::init(std::basic_streambuf<char, std::char_traits<char> >*)",
      "std::basic_ios<char, std::char_traits<char>>::clear(std::_Ios_Iostate)",
      "std::basic_ios<char, std::char_traits<char>>::operator bool() const",
      "std::basic_ios<char, std::char_traits<char>>::operator!() const",
      "std::basic_ios<wchar_t, std::char_traits<wchar_t>>::imbue(std::locale const&)",

      "std::_Hash_bytes(void const*, unsigned long, unsigned long)",
      "unsigned long std::__1::__do_string_hash<char const*>(char const*, char const*)",
      "std::__1::hash<char const*>::operator()(char const*) const",

      "std::allocator<char>::allocator()",
      "std::allocator<char>::~allocator()",

      "std::basic_ifstream<char, std::char_traits<char>>::is_open()",
      
      "std::basic_ofstream<char, std::char_traits<char>>::basic_ofstream(char const*, std::_Ios_Openmode)",
      "std::basic_ofstream<char, std::char_traits<char>>::is_open()",
      "std::basic_ofstream<char, std::char_traits<char>>::close()",
      "std::basic_ofstream<char, std::char_traits<char>>::~basic_ofstream()",

      "std::__cxx11::basic_stringstream<char, std::char_traits<char>, std::allocator<char>>::basic_stringstream(std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>> const&, std::_Ios_Openmode)",
      "std::__cxx11::basic_stringstream<char, std::char_traits<char>, std::allocator<char>>::basic_stringstream()",
      "std::__cxx11::basic_stringstream<char, std::char_traits<char>, std::allocator<char>>::basic_stringstream(std::_Ios_Openmode)",
      "std::__cxx11::basic_stringstream<char, std::char_traits<char>, std::allocator<char>>::str() const",
      "std::__cxx11::basic_stringstream<char, std::char_traits<char>, std::allocator<char>>::~basic_stringstream()",
      "std::basic_ostream<wchar_t, std::char_traits<wchar_t>>::put(wchar_t)",

      "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>>::basic_string(char const*, std::allocator<char> const&)",
      "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>>::basic_string(std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>>&&)",
      "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>>::_M_construct(unsigned long, char)",
      "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>>::_M_append(char const*, unsigned long)",
      "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>>::_M_assign(std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>> const&)",
      "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>>::_M_replace(unsigned long, unsigned long, char const*, unsigned long)",
      "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>>::_M_replace_aux(unsigned long, unsigned long, unsigned long, char)",
      "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>>::length() const",
      "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>>::data() const",
      "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>>::size() const",
      "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>>::c_str() const",
      "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>>::~basic_string()",
      "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>>::compare(char const*) const",
      "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>>::compare(std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>> const&) const",
      "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>>::reserve(unsigned long)",

      "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>>::~basic_string()",
      "std::__cxx11::basic_stringbuf<char, std::char_traits<char>, std::allocator<char>>::overflow(int)",
      "std::__cxx11::basic_stringbuf<char, std::char_traits<char>, std::allocator<char>>::pbackfail(int)",
      "std::__cxx11::basic_stringbuf<char, std::char_traits<char>, std::allocator<char>>::underflow()",
      "std::__cxx11::basic_stringbuf<char, std::char_traits<char>, std::allocator<char>>::_M_sync(char*, unsigned long, unsigned long)",
      "std::__cxx11::basic_stringbuf<char, std::char_traits<char>, std::allocator<char>>::basic_stringbuf(std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char>> const&, std::_Ios_Openmode)",

      "std::basic_streambuf<char, std::char_traits<char>>::pubsync()",
      "std::basic_ifstream<char, std::char_traits<char>>::close()",
      "std::istream::ignore()",
      "std::basic_ifstream<char, std::char_traits<char>>::basic_ifstream()",
      "std::basic_ifstream<char, std::char_traits<char>>::basic_ifstream(char const*, std::_Ios_Openmode)",
      "std::basic_ifstream<char, std::char_traits<char>>::~basic_ifstream()",
      "std::basic_ifstream<char, std::char_traits<char>>::rdbuf() const",
      "std::__basic_file<char>::is_open() const",
      "std::__basic_file<char>::~__basic_file()",

      "std::ostream::flush()",
      "std::basic_streambuf<char, std::char_traits<char>>::xsgetn(char*, long)",

      "std::locale::locale(char const*)",
      "std::locale::global(std::locale const&)",
      "std::locale::~locale()",
      "std::ios_base::ios_base()",
      "std::ios_base::~ios_base()",

      // libc++
      "std::__1::basic_string<char, std::__1::char_traits<char>, std::__1::allocator<char>>::basic_string(std::__1::basic_string<char, std::__1::char_traits<char>, std::__1::allocator<char>> const&)",
      "std::__1::basic_string<char, std::__1::char_traits<char>, std::__1::allocator<char>>::~basic_string()",
      "std::__1::basic_string<char, std::__1::char_traits<char>, std::__1::allocator<char>>::__init(char const*, unsigned long)",
      "std::__1::basic_string<char, std::__1::char_traits<char>, std::__1::allocator<char>>::append(char const*, unsigned long)",
      "std::__1::basic_string<char, std::__1::char_traits<char>, std::__1::allocator<char>>::data() const",
      "std::__1::basic_ostream<char, std::__1::char_traits<char>>::sentry::sentry(std::__1::basic_ostream<char, std::__1::char_traits<char>>&)",
      "std::__1::basic_ostream<char, std::__1::char_traits<char>>::sentry::~sentry()",
      "std::__1::basic_ostream<char, std::__1::char_traits<char>>::flush()",
      "std::__1::ios_base::__set_badbit_and_consider_rethrow()",
      "char* std::__1::addressof<char>(char&)",
      "char const* std::__1::addressof<char const>(char const&)",
      "std::__1::random_device::operator()()",

      "std::__1::locale::~locale()",
      "std::__1::locale::use_facet(std::__1::locale::id&) const",
      "std::__1::ios_base::ios_base()",
      "std::__1::ios_base::getloc() const",
      "std::__1::ios_base::clear(unsigned int)",
      "std::__1::basic_iostream<char, std::__1::char_traits<char>>::~basic_iostream()",
      "std::__1::basic_ios<char, std::__1::char_traits<char>>::~basic_ios()",
      "std::__1::basic_streambuf<char, std::__1::char_traits<char>>::basic_streambuf()",
      "std::__1::basic_streambuf<char, std::__1::char_traits<char>>::~basic_streambuf()",
      "std::__1::basic_streambuf<char, std::__1::char_traits<char>>::imbue(std::__1::locale const&)",
      "std::__1::basic_streambuf<char, std::__1::char_traits<char>>::setbuf(char*, long)",
      "std::__1::basic_streambuf<char, std::__1::char_traits<char>>::sync()",
      "std::__1::basic_streambuf<char, std::__1::char_traits<char>>::showmanyc()",
      "std::__1::basic_streambuf<char, std::__1::char_traits<char>>::xsgetn(char*, long)",
      "std::__1::basic_streambuf<char, std::__1::char_traits<char>>::uflow()",
      "std::__1::basic_filebuf<char, std::__1::char_traits<char>>::basic_filebuf()",
      "std::__1::basic_filebuf<char, std::__1::char_traits<char>>::~basic_filebuf()",
      "std::__1::basic_filebuf<char, std::__1::char_traits<char>>::open(char const*, unsigned int)",
      "std::__1::basic_filebuf<char, std::__1::char_traits<char>>::close()",
      "std::__1::basic_filebuf<char, std::__1::char_traits<char>>::sync()",
      "std::__1::basic_istream<char, std::__1::char_traits<char>>::~basic_istream()",
      "virtual thunk to std::__1::basic_istream<char, std::__1::char_traits<char>>::~basic_istream()",
      "virtual thunk to std::__1::basic_ostream<char, std::__1::char_traits<char>>::~basic_ostream()",
      "std::__1::basic_ifstream<char, std::__1::char_traits<char>>::~basic_ifstream()",
      "std::__1::ios_base::init(void*)",
      "std::__1::basic_istream<char, std::__1::char_traits<char>>::read(char*, long)",
      "std::__1::basic_ostream<char, std::__1::char_traits<char>>::~basic_ostream()",
      "std::__1::basic_string<char, std::__1::char_traits<char>, std::__1::allocator<char>>::__init(unsigned long, char)",
      "std::__1::basic_ostream<char, std::__1::char_traits<char>>::write(char const*, long)",
  };
  const char* NoFreeDemanglesStartsWith[] = {
      "std::__u::basic_streambuf<char, std::__u::char_traits<char>>::sputn",
      "std::__u::basic_streambuf<char, std::__u::char_traits<char>>::pubsetbuf",
      "std::__u::basic_istream<char, std::__u::char_traits<char>>::read",
      "std::__u::basic_string<char, std::__u::char_traits<char>, std::__u::allocator<char>>::resize",
      "std::__u::basic_string<char, std::__u::char_traits<char>, std::__u::allocator<char>>& std::__u::basic_string<char, std::__u::char_traits<char>, std::__u::allocator<char>>::__assign_no_alias",
      "void std::__u::basic_string<char, std::__u::char_traits<char>, std::__u::allocator<char>>::__assign_no_alias",
      "std::__u::basic_string<char, std::__u::char_traits<char>, std::__u::allocator<char>>& std::__u::basic_string<char, std::__u::char_traits<char>, std::__u::allocator<char>>::__assign_c_str",
      "void std::__u::basic_string<char, std::__u::char_traits<char>, std::__u::allocator<char>>::__assign_c_str",
      "std::__u::basic_string<char, std::__u::char_traits<char>, std::__u::allocator<char>>::__init",
      "std::__u::basic_stringbuf<char, std::__u::char_traits<char>, std::__u::allocator<char>>::str",
      "std::__u::basic_istream<char, std::__u::char_traits<char>>::operator>>",
      "std::__u::basic_istream<char, std::__u::char_traits<char>>::ignore",
      "std::__u::basic_istream<char, std::__u::char_traits<char>>::get",
      "std::__u::basic_ostream<char, std::__u::char_traits<char>>::operator<<",
      "std::__u::basic_ostream<char, std::__u::char_traits<char>>& std::__u::__put_character_sequence",
      "std::__u::basic_ostream<wchar_t, std::__u::char_traits<wchar_t>>::operator<<",
      "std::__u::basic_ostream<wchar_t, std::__u::char_traits<wchar_t>>& std::__u::operator<<",
      "std::__1::basic_ostream<char, std::__1::char_traits<char>>::operator<<",
      "std::__1::ios_base::imbue",
      "std::__1::basic_streambuf<wchar_t, std::__1::char_traits<wchar_t>>::pubimbue",
      "std::__1::basic_stringbuf<char, std::__1::char_traits<char>, std::__1::allocator<char>>::__init_buf_ptrs",
      "std::__1::basic_stringbuf<char, std::__1::char_traits<char>, std::__1::allocator<char>>::basic_stringbuf",
      "std::__1::basic_string<char, std::__1::char_traits<char>, std::__1::allocator<char>>::operator=",
      "std::__1::ctype<char>::widen",
      "std::__1::basic_streambuf<char, std::__1::char_traits<char>>::sputn",
      "std::basic_ostream<char, std::char_traits<char>>& std::flush",
      "std::basic_ostream<char, std::char_traits<char>>& std::operator<<",
      "std::basic_ostream<char, std::char_traits<char>>& std::basic_ostream<char, std::char_traits<char>>::_M_insert",
      "std::basic_ostream<char, std::char_traits<char>>& std::__ostream_insert<char, std::char_traits<char>>",
      "std::basic_ostream<wchar_t, std::char_traits<wchar_t>>& std::operator<<",
      "std::basic_ostream<wchar_t, std::char_traits<wchar_t>>::operator<<",
      "std::basic_ostream<wchar_t, std::char_traits<wchar_t>>& std::basic_ostream<wchar_t, std::char_traits<wchar_t>>::_M_insert",
      "std::istream::get",
      "std::ostream::put",
      "std::ostream::write",
      "std::ostream& std::ostream::_M_insert",
      "std::istream::read",
      "std::istream::operator>>",
      "std::basic_streambuf<char, std::char_traits<char>>::pubsetbuf",
      "std::basic_streambuf<char, std::char_traits<char>>::sputn",
      "std::istream& std::istream::_M_extract",
      "std::ctype<char>::widen",
      //Rust
      "std::io::stdio::_eprint",
  };

  static const StringSet<> NoFrees = {"mpfr_greater_p",
                        "vprintf",
                        "fprintf",
                        "fputc",
                         "memchr",
                         "memrchr",
                         "memcmp",
                         "bcmp",
                         "strcmp",
                         "strncmp",
                         "strcoll",
                         "strcasecmp",
                         "strncasecmp",
                         "strspn",
                         "strcspn",
                         "strchr",
                         "strrchr",
                         "strstr",
                         "strpbrk",
                         "time",
                         "strlen",
                         "strcmp",
                         "__cxa_atexit",
                         "strnlen",
                         "wcslen",
                         "__cxa_begin_catch",
                         "__cxa_guard_acquire",
                         "__cxa_guard_release",
                         "__cxa_end_catch",
                         "compress2",
                         "malloc_usable_size",
                         "MPI_Allreduce",
                         "lgamma",
                         "lgamma_r",
                         "__assertfail",
                         "__kmpc_global_thread_num",
                         "nlopt_force_stop",
                         "cudaRuntimeGetVersion",                         
                        "llvm.enzyme.lifetime_start",
                        "llvm.enzyme.lifetime_end",
			"__cudaPushCallConfiguration",
			"__cudaPopCallConfiguration",
                        "strtol",
                        "strtoul",
                        "strtoll",
                        "strtoull",
                        "__isoc23_strtol",
                        "__isoc23_strtoul",
                        "__isoc23_strtoll",
                        "__isoc23_strtoull",
                        "open",
                        "open64",
                        "read",
                        "close",
                        "sched_getaffinity",
  };
  // clang-format on

  if (startsWith(F->getName(), "_ZNSolsE") || NoFrees.count(F->getName()) ||
      NoFrees.count(funcName))
    return F;

  std::string demangledName = llvm::demangle(F->getName().str());
  // replace all '> >' with '>>'
  size_t start = 0;
  while ((start = demangledName.find("> >", start)) != std::string::npos) {
    demangledName.replace(start, 3, ">>");
  }
  if (NoFreeDemangles.count(demangledName))
    return F;

  for (auto Name : NoFreeDemanglesStartsWith)
    if (startsWith(demangledName, Name))
      return F;

  // These LLVM flang runtime functions do not free memory of the program.
  // They are not marked nofree, since the I/O runtime frees its own I/O
  // statement state.
  if (isFlangRuntimeNoFree(funcName) ||
      isRustInactiveRuntimeFunction(funcName) ||
      isRustPrintFunction(funcName) || isStdExceptionMember(funcName) ||
      isStdErrorCategoryFunction(funcName))
    return F;

  switch (F->getIntrinsicID()) {
  case Intrinsic::lifetime_start:
  case Intrinsic::lifetime_end:
#if LLVM_VERSION_MAJOR >= 20
  case Intrinsic::fake_use:
#endif
  case Intrinsic::memcpy:
  case Intrinsic::memmove:
  case Intrinsic::memset:
  case Intrinsic::cttz:
  case Intrinsic::ctlz:
    return F;
  default:;
  }

  {
    Intrinsic::ID ID = Intrinsic::not_intrinsic;
    if (isMemFreeLibMFunction(getFuncName(F), &ID))
      return F;
  }

  if (F->empty()) {
    if (EnzymeAssumeUnknownNoFree) {
      return F;
    }
    if (EnzymeEmptyFnInactive) {
      return F;
    }
    std::string s;
    llvm::raw_string_ostream ss(s);
    ss << "No create nofree of empty function (" << demangledName << ") "
       << F->getName() << ")\n";
    if (context.req) {
      ss << " at context: " << *context.req;
      if (auto CB = dyn_cast<CallBase>(context.req)) {
        if (auto F = CB->getCalledFunction()) {
          std::string demangleF = llvm::demangle(F->getName().str());
          // replace all '> >' with '>>'
          size_t start = 0;
          while ((start = demangleF.find("> >", start)) != std::string::npos) {
            demangleF.replace(start, 3, ">>");
          }
          ss << " (" << demangleF << ")";
        }
      }
    } else {
      ss << *F << "\n";
    }
    if (EmitNoDerivativeError(ss.str(), F, context)) {
      return F;
    }
    llvm::errs() << " unhandled, create no free of empty function: " << *F
                 << "\n";
    llvm_unreachable("unhandled, create no free");
  }

  Function *NewF = Function::Create(F->getFunctionType(), F->getLinkage(),
                                    "nofree_" + F->getName(), F->getParent());
  NewF->setAttributes(F->getAttributes());
  NewF->addAttribute(AttributeList::FunctionIndex,
                     Attribute::get(NewF->getContext(), Attribute::NoFree));

  NoFreeCachedFunctions[F] = NewF;

  ValueToValueMapTy VMap;

  for (auto i = F->arg_begin(), j = NewF->arg_begin(); i != F->arg_end();) {
    VMap[i] = j;
    j->setName(i->getName());
    ++j;
    ++i;
  }

  SmallVector<ReturnInst *, 4> Returns;
  CloneFunctionInto(NewF, F, VMap, CloneFunctionChangeType::LocalChangesOnly,
                    Returns, "", nullptr);
  resetClonedGUID(NewF);
  dropPreservedLinkage(NewF);

  NewF->setVisibility(llvm::GlobalValue::DefaultVisibility);
  NewF->setLinkage(llvm::GlobalValue::InternalLinkage);

  const SmallPtrSet<BasicBlock *, 4> guaranteedUnreachable =
      getGuaranteedUnreachable(NewF);

  SmallVector<Instruction *, 2> toErase;
  for (BasicBlock &BB : *NewF) {
    if (guaranteedUnreachable.count(&BB))
      continue;
    for (Instruction &I : BB) {
      StringRef funcName = "";
      if (auto CI = dyn_cast<CallInst>(&I)) {
        if (CI->hasFnAttr(Attribute::NoFree))
          continue;
        funcName = getFuncNameFromCall(CI);
      }
      if (auto CI = dyn_cast<InvokeInst>(&I)) {
        if (CI->hasFnAttr(Attribute::NoFree))
          continue;
        funcName = getFuncNameFromCall(CI);
      }
      if (isDeallocationFunction(funcName, TLI))
        toErase.push_back(&I);
      else if (startsWith(funcName, "julia.atomicmodify.")) {
        if (auto CI = dyn_cast<CallBase>(&I)) {
          if (CI->arg_size() >= 2)
            CI->setArgOperand(1, CreateNoFree(context, CI->getArgOperand(1)));
        }
      } else {
        if (auto CI = dyn_cast<CallInst>(&I)) {
          auto callval = CI->getCalledOperand();
          CI->setCalledOperand(CreateNoFree(context, callval));
        }
        if (auto CI = dyn_cast<InvokeInst>(&I)) {
          auto callval = CI->getCalledOperand();
          CI->setCalledOperand(CreateNoFree(context, callval));
        }
      }
    }
  }
  NewF->setLinkage(Function::LinkageTypes::InternalLinkage);

  if (llvm::verifyFunction(*NewF, &llvm::errs())) {
    llvm::errs() << *F << "\n";
    llvm::errs() << *NewF << "\n";
    report_fatal_error("function failed verification (4)");
  }

  for (auto E : toErase) {
    E->eraseFromParent();
  }

  return NewF;
}

void EnzymeLogic::replaceLocalGlobalShadows(GlobalVariable *Global,
                                            ArrayRef<Constant *> Shadows,
                                            DerivativeMode Mode, bool PerMode) {
  auto Found = LocalGlobalShadows.find(Global);
  if (Found == LocalGlobalShadows.end())
    return;
  const unsigned Width = Shadows.size();
  auto isServed = [&](const LocalGlobalShadow &Local) {
    return Local.Width == Width &&
           (!PerMode || getShadowPurpose(Local.Mode, Width) ==
                            getShadowPurpose(Mode, Width));
  };
  for (LocalGlobalShadow &Local : Found->second) {
    // Other derivatives have shadows of their own.
    if (!isServed(Local))
      continue;
    // The shadow global accumulates derivatives across functions and calls,
    // so it must not be zeroed where the local shadow was.
    if (auto *Init =
            dyn_cast_or_null<CallInst>(static_cast<Value *>(Local.Init))) {
      Value *Dest = Init->getArgOperand(0);
      Init->eraseFromParent();
      if (auto *Cast = dyn_cast<BitCastInst>(Dest))
        if (Cast->use_empty())
          Cast->eraseFromParent();
    }
    // The alloca itself is left for later cleanup, since its function may
    // still be being differentiated.
    if (auto *Alloca =
            dyn_cast_or_null<AllocaInst>(static_cast<Value *>(Local.Shadow)))
      Alloca->replaceAllUsesWith(Shadows[Local.Lane]);
  }
  erase_if(Found->second, isServed);
  if (Found->second.empty())
    LocalGlobalShadows.erase(Found);
}

void EnzymeLogic::clear() {
  PPC.clear();
  Addresses.clear();
  LocalGlobalShadows.clear();
  IgnoredPrimalArguments.clear();
  AugmentedCachedFunctions.clear();
  ReverseCachedFunctions.clear();
  NoFreeCachedFunctions.clear();
  ForwardCachedFunctions.clear();
  BatchCachedFunctions.clear();
  BatchedRules.clear();
  ConstantShadowUses.clear();
  ReportedConstantShadows.clear();
  ReportedShadowWrites.clear();
}
