//===- GradientUtils.h - Helper class and utilities for AD       ---------===//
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
// This file declares two helper classes GradientUtils and subclass
// DiffeGradientUtils. These classes contain utilities for managing the cache,
// recomputing statements, and in the case of DiffeGradientUtils, managing
// adjoint values and shadow pointers.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_GUTILS_H_
#define ENZYME_GUTILS_H_

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>

#include <llvm/Config/llvm-config.h>

#if LLVM_VERSION_MAJOR >= 16
#define private public
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Transforms/Utils/ScalarEvolutionExpander.h"
#undef private
#else
#include "SCEV/ScalarEvolution.h"
#include "SCEV/ScalarEvolutionExpander.h"
#endif

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"

#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/ModuleSlotTracker.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Value.h"
#include "llvm/IR/ValueHandle.h"

#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/Analysis/ValueTracking.h"

#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"

#include "ActivityAnalysis.h"
#include "CacheUtility.h"
#include "EnzymeLogic.h"
#include "Utils.h"

#include "llvm-c/Core.h"

class GradientUtils;
struct ArgumentOwnedWritesCache;
extern llvm::StringMap<std::function<llvm::Value *(
    llvm::IRBuilder<> &, llvm::CallInst *, llvm::ArrayRef<llvm::Value *>,
    GradientUtils *)>>
    shadowHandlers;

class DiffeGradientUtils;
extern llvm::StringMap<std::pair<
    std::function<bool(llvm::IRBuilder<> &, llvm::CallInst *, GradientUtils &,
                       llvm::Value *&, llvm::Value *&, llvm::Value *&)>,
    std::function<void(llvm::IRBuilder<> &, llvm::CallInst *,
                       DiffeGradientUtils &, llvm::Value *)>>>
    customCallHandlers;

extern llvm::StringMap<
    std::function<bool(llvm::IRBuilder<> &, llvm::CallInst *, GradientUtils &,
                       llvm::Value *&, llvm::Value *&)>>
    customFwdCallHandlers;

constexpr int IndexMappingError = 0x0000fffd;

/// Classification of what type of use is requested
enum class QueryType {
  // The original value is needed for the derivative
  Primal = 0,
  // The shadow value is needed for the derivative
  Shadow = 1,
  // The primal value is needed to stand in for the shadow
  // value and compute the derivative of an instruction
  ShadowByConstPrimal = 2
};
typedef std::pair<const llvm::Value *, QueryType> UsageKey;

extern "C" {
extern llvm::cl::opt<bool> EnzymeInactiveDynamic;
extern llvm::cl::opt<bool> EnzymeFreeInternalAllocations;
extern llvm::cl::opt<bool> EnzymeRematerialize;
extern llvm::cl::opt<unsigned> EnzymeMaxTapeFieldsByValue;
}
extern llvm::SmallVector<unsigned int, 9> MD_ToCopy;

struct InvertedPointerConfig : llvm::ValueMapConfig<const llvm::Value *> {
  typedef GradientUtils *ExtraData;
  static void onDelete(ExtraData gutils, const llvm::Value *old);
};

class InvertedPointerVH final : private llvm::CallbackVH {
  // Up to LLVM 20, linking a module (IRMover::move) calls
  // LLVMContextImpl::dropTriviallyDeadConstantArrays, which destroys every
  // ConstantArray without uses, also one that a value handle refers to. A
  // ConstantArray is therefore not tracked by this handle, but held as its
  // type and elements, and rebuilt on demand.
  llvm::ArrayType *arrayTy = nullptr;
  std::vector<InvertedPointerVH> arrayElems;

  void setVal(llvm::Value *V);
  llvm::Value *getValPtr() const;

public:
  GradientUtils *gutils;
  InvertedPointerVH(GradientUtils *gutils) : gutils(gutils) {}
  InvertedPointerVH(GradientUtils *gutils, llvm::Value *V)
      : InvertedPointerVH(gutils) {
    setVal(V);
  }
  void deleted() override final;

  void allUsesReplacedWith(llvm::Value *new_value) override final {
    setVal(new_value);
  }

  operator llvm::Value *() const { return getValPtr(); }
  llvm::Value *operator->() const { return getValPtr(); }
  llvm::Value &operator*() const { return *getValPtr(); }

  virtual ~InvertedPointerVH() {}
};

enum class AugmentedStruct;
class GradientUtils : public CacheUtility {
public:
  EnzymeLogic &Logic;
  bool AtomicAdd;
  DerivativeMode mode;
  llvm::Function *oldFunc;
  llvm::ValueMap<const llvm::Value *, InvertedPointerVH> invertedPointers;

  /// A combined forward and reverse function keeps its caches to itself, so
  /// their layout needs no agreement with a separate reverse function. The
  /// augmented pass of a split derivative tells the passes that read its tape
  /// which of its slots are fields of which group (packedTapeLayout).
  bool readsPackedTapeGroups() const override {
    return packedTapeFields && !packedTapeFields->empty();
  }
  bool groupPackedCaches() const override {
    return mode == DerivativeMode::ReverseModeCombined ||
           (mode == DerivativeMode::ReverseModePrimal &&
            EnzymeGroupSplitCaches);
  }
  /// The reverse function of a split derivative reads its caches from the
  /// tape, and keeps a branch condition only where its reverse pass needs it
  /// (DifferentialUseAnalysis): not that of a bounds check, whose failing
  /// edge ends in unreachable.
  bool guardsHoistedLimits() const override {
    return mode == DerivativeMode::ReverseModeCombined ||
           mode == DerivativeMode::ReverseModePrimal;
  }

  /// The reverse of the outermost loop of a packed cache's innermost chunk is
  /// entered only through the merge blocks of getReverseOrLatchMerge. Each of
  /// them reads the cache's start and buffer from the table once, into a stack
  /// slot that lookups in that reverse load from.
  std::pair<llvm::Value *, llvm::Value *>
  packedReverseStart(llvm::IRBuilder<> &BuilderM, llvm::Type *T,
                     LimitContext ctx, llvm::Value *cache,
                     llvm::Value *extraSize, llvm::Value *key,
                     const SubLimitType &sublimits, llvm::Type *slotType,
                     const llvm::ValueToValueMapTy &available) override;
  llvm::DominatorTree *OrigDT;
  llvm::PostDominatorTree *OrigPDT;
  llvm::LoopInfo *OrigLI;
  llvm::ScalarEvolution *OrigSE;

  /// Original, loop-invariant values whose independent adjoint contributions
  /// belong exclusively to reassociable additive reductions. Compute once per
  /// leaf loop; never infer permission from unrelated fast arithmetic.
  llvm::DenseMap<const llvm::Loop *, llvm::SmallPtrSet<llvm::Value *, 8>>
      reassociableAdjoints;
  void findReassociableAdjoints(llvm::Loop *L,
                                llvm::SmallPtrSetImpl<llvm::Value *> &result);
  bool canReassociateAdjoint(llvm::Value *V, llvm::BasicBlock *reverseBlock);

  /// Whether no two iterations of the reverse of original loop L touch the
  /// same memory, given that its source declares the same of L.
  bool reverseOfLoopIsParallel(llvm::Loop *L);
  /// Declare the reverse of each such loop parallel, so that LLVM vectorizes
  /// it without checking at run time whether its arrays overlap, which fails
  /// when the loop writes the array it reads.
  void markParallelReverseLoops();

  /// (Original) Blocks which dominate all returns
  llvm::SmallPtrSet<llvm::BasicBlock *, 4> BlocksDominatingAllReturns;

  llvm::SmallPtrSet<llvm::BasicBlock *, 4> notForAnalysis;
  std::shared_ptr<ActivityAnalyzer> ATA;
  llvm::SmallVector<llvm::BasicBlock *, 12> originalBlocks;

  /// Allocations which are known to always be freed before the
  /// reverse, to the list of frees that must apply to this allocation.
  llvm::ValueMap<const llvm::CallInst *,
                 llvm::SmallPtrSet<const llvm::CallInst *, 1>>
      allocationsWithGuaranteedFree;

  /// Frees which can always be eliminated as the post dominate
  /// an allocation (which will itself be freed).
  llvm::SmallPtrSet<const llvm::CallInst *, 1> postDominatingFrees;

  /// Deallocations that should be kept in the forward pass because
  /// they deallocation memory which isn't necessary for the reverse
  /// pass
  llvm::SmallPtrSet<const llvm::CallInst *, 1> forwardDeallocations;

  /// Map of primal block to corresponding block(s) in reverse
  std::map<llvm::BasicBlock *, llvm::SmallVector<llvm::BasicBlock *, 4>>
      reverseBlocks;
  /// Map of block in reverse to corresponding primal block
  std::map<llvm::BasicBlock *, llvm::BasicBlock *> reverseBlockToPrimal;

  /// A set of tape extractions to enforce a cache of
  /// rather than attempting to recompute.
  llvm::SmallPtrSet<llvm::Instruction *, 4> TapesToPreventRecomputation;

  llvm::ValueMap<llvm::PHINode *, llvm::WeakTrackingVH> fictiousPHIs;
  llvm::ValueMap<const llvm::Value *, AssertingReplacingVH> originalToNewFn;
  llvm::ValueMap<const llvm::Value *, AssertingReplacingVH> newToOriginalFn;
  llvm::SmallVector<llvm::CallInst *, 4> originalCalls;

  llvm::SmallPtrSet<llvm::Instruction *, 4> unnecessaryIntermediates;

  const std::map<llvm::Instruction *, bool> *can_modref_map;
  const CallOverwriteMap *overwritten_args_map_ptr;
  const llvm::SmallPtrSetImpl<const llvm::Value *> *unnecessaryValuesP;
  //! In the reverse pass of split mode, the augmented pass's unnecessary values
  //! and recompute decisions, to answer whether the primal pass used a value.
  const std::set<const llvm::Value *> *primalUnnecessaryValuesP = nullptr;
  const std::map<const llvm::Value *, bool> *primalKnownRecomputeHeuristicP =
      nullptr;

  llvm::SmallVector<llvm::OperandBundleDef, 2> getInvertedBundles(
      llvm::CallInst *orig, llvm::ArrayRef<ValueType> types,
      llvm::IRBuilder<> &Builder2, bool lookup,
      const llvm::ValueToValueMapTy &available = llvm::ValueToValueMapTy());

  /// The Julia allocation zeroing bundles (julia.gc_alloc_ptr_offsets,
  /// julia.gc_alloc_zeroinit[_indirect]) of orig, for use on a shadow
  /// allocation of the same size. If zeroAllSize is given, instead return a
  /// julia.gc_alloc_zeroinit bundle that zeroes all zeroAllSize bytes.
  llvm::SmallVector<llvm::OperandBundleDef, 1>
  getAllocationZeroingBundles(llvm::CallInst *orig, llvm::IRBuilder<> &Builder2,
                              bool lookup, llvm::Value *zeroAllSize = nullptr);

  /// Whether Julia can zero a shadow of orig in late-gc-lowering, in place of
  /// a memset: orig is a julia.gc_alloc_obj that carries the zeroing bundles
  /// of julia#60924, so this Julia version supports them.
  static bool canZeroAllocationWithBundle(const llvm::CallInst *orig);

  /// Mark a shadow allocation that a julia.gc_alloc_zeroinit bundle zeroes as
  /// allockind("alloc,zeroed"), so that LLVM and Julia's AllocOpt know.
  static void markAllocationZeroed(llvm::CallInst *alloc);

  bool usedInRooting(const llvm::CallBase *orig,
                     llvm::ArrayRef<ValueType> types, const llvm::Value *val,
                     bool shadow) const;

  llvm::Value *getNewIfOriginal(llvm::Value *originst) const;

  llvm::Value *tid;
  llvm::Value *ompThreadId();

  llvm::Value *numThreads;
  llvm::Value *ompNumThreads();

  llvm::Value *getOrInsertTotalMultiplicativeProduct(llvm::Value *val,
                                                     LoopContext &lc);

  llvm::Value *getOrInsertConditionalIndex(llvm::Value *val, LoopContext &lc,
                                           bool pickTrue);

  /// Whether the loop-carried value \p val of the header phi \p phi (both in
  /// the original function) has no active use inside the phi's loop other than
  /// the phi itself, i.e. only its value after the loop is differentiated.
  bool onlyActiveUseInLoopIsPHI(const llvm::Instruction *val,
                                const llvm::PHINode *phi) const;

  bool assumeDynamicLoopOfSizeOne(llvm::Loop *L) const override;

  bool readsTape() const override {
    return mode == DerivativeMode::ReverseModeGradient ||
           mode == DerivativeMode::ForwardModeSplit;
  }

  /// Whether, in a split derivative (\p mode ReverseModePrimal or
  /// ReverseModeGradient), the reverse function replays the loop exited by the
  /// conditional branch \p term of the original function only once, so that
  /// the replay needs no condition for \p term. That holds when \p term is the
  /// loop's latch and only exiting branch, the loop's limit cannot be computed
  /// and assumeDynamicLoopOfSizeOne holds (its reverse already runs one
  /// iteration), its exit is dedicated, it writes no memory, and its values
  /// leave it only through phis, which are cached rather than recomputed.
  bool isReplayedOnceLatch(const llvm::Instruction *term,
                           DerivativeMode mode) const;
  /// isReplayedOnceLatch per latch block of the original function, computed
  /// at the first query so that later changes to newFunc cannot change it.
  mutable std::map<const llvm::BasicBlock *, bool> replayedOnceLatches;

  /// In the reverse function of a split derivative, make each latch for which
  /// isReplayedOnceLatch holds branch to its exit.
  void replayLatchesOnce();

  llvm::DebugLoc getNewFromOriginal(const llvm::DebugLoc L) const;

  llvm::Value *getNewFromOriginal(const llvm::Value *originst) const;

  llvm::Instruction *getNewFromOriginal(const llvm::Instruction *newinst) const;

  llvm::BasicBlock *getNewFromOriginal(const llvm::BasicBlock *newinst) const;

  /// The value of the original function whose shadow, or one of whose shadows,
  /// is inverted.
  llvm::Value *hasUninverted(const llvm::Value *inverted) const;

private:
  /// With several shadows, invertedPointers holds an array of them. This maps
  /// each load and phi that is one element of such an array to the original.
  llvm::ValueMap<const llvm::Value *, llvm::Instruction *> shadowElements;

public:
  bool isPlaceholderForNonPHI(const llvm::PHINode *PN) const override;

  llvm::BasicBlock *getOriginalFromNew(const llvm::BasicBlock *newinst) const;

  llvm::Value *isOriginal(const llvm::Value *newinst) const;

  llvm::Instruction *isOriginal(const llvm::Instruction *newinst) const;

  llvm::BasicBlock *isOriginal(const llvm::BasicBlock *newinst) const;

  struct LoadLikeCall {
    llvm::CallInst *loadCall;
    llvm::Value *operand;
    LoadLikeCall() = default;
    LoadLikeCall(llvm::CallInst *a, llvm::Value *b) : loadCall(a), operand(b) {}
  };

  struct Rematerializer {
    // Loads which may need to be rematerialized.
    llvm::SmallVector<llvm::LoadInst *, 1> loads;

    // Loads-like calls which need the memory initialized for the reverse.
    llvm::SmallVector<LoadLikeCall, 1> loadLikeCalls;

    // Operations which must be rerun to rematerialize
    // the value.
    llvm::SmallPtrSet<llvm::Instruction *, 1> stores;

    // Operations which deallocate the value.
    llvm::SmallPtrSet<llvm::Instruction *, 1> frees;

    // Loop scope (null if not loop scoped).
    llvm::Loop *LI;

    // If non-null, a call which writes to the value which cannot be reproduced
    // in the reverse pass. If any values of this allocation are needed in the
    // reverse pass and this is non-null, this allocation cannot be
    // rematerialized.
    llvm::CallInst *nonRepeatableWritingCall;

    Rematerializer() : loads(), stores(), frees(), LI(nullptr) {}
    Rematerializer(llvm::ArrayRef<llvm::LoadInst *> loads,
                   llvm::ArrayRef<LoadLikeCall> loadLikeCalls,
                   const llvm::SmallPtrSetImpl<llvm::Instruction *> &stores,
                   const llvm::SmallPtrSetImpl<llvm::Instruction *> &frees,
                   llvm::Loop *LI, llvm::CallInst *nonRepeatableWritingCall)
        : loads(loads.begin(), loads.end()),
          loadLikeCalls(loadLikeCalls.begin(), loadLikeCalls.end()),
          stores(stores.begin(), stores.end()),
          frees(frees.begin(), frees.end()), LI(LI),
          nonRepeatableWritingCall(nonRepeatableWritingCall) {}
  };

  struct ShadowRematerializer {
    /// Operations which must be rerun to rematerialize
    /// the original value.
    llvm::SmallPtrSet<llvm::Instruction *, 1> stores;

    /// Operations which deallocate the value.
    llvm::SmallPtrSet<llvm::Instruction *, 1> frees;

    /// Whether the shadow must be initialized in the primal.
    bool primalInitialize;

    /// Loop scope (null if not loop scoped).
    llvm::Loop *LI;

    ShadowRematerializer()
        : stores(), frees(), primalInitialize(), LI(nullptr) {}
    ShadowRematerializer(
        const llvm::SmallPtrSetImpl<llvm::Instruction *> &stores,
        const llvm::SmallPtrSetImpl<llvm::Instruction *> &frees,
        bool primalInitialize, llvm::Loop *LI)
        : stores(stores.begin(), stores.end()),
          frees(frees.begin(), frees.end()), primalInitialize(primalInitialize),
          LI(LI) {}
  };

  llvm::ValueMap<llvm::Value *, Rematerializer> rematerializableAllocations;
  llvm::SmallPtrSet<llvm::Value *, 4> allocationsToBeRematerialized;

  /// Allocations which are cached in their entirety, but whose contents are
  /// only valid for a single iteration of a loop which does not contain the
  /// allocation itself (see getWholeAllocationCacheLoop). Maps the original
  /// allocation to the (new function) value containing the pointer to the
  /// snapshot of the allocation's contents at the end of a given iteration of
  /// that loop. This is a vector to ensure a deterministic iteration order.
  llvm::SmallVector<std::pair<llvm::Instruction *, llvm::Value *>, 1>
      loopCachedAllocations;

  /// Only loaded from and stored to (not captured), mapped to the stores (and
  /// memset). Boolean denotes whether the primal initializes the shadow as well
  /// (for use) as a structure which carries data.
  llvm::ValueMap<llvm::Value *, ShadowRematerializer> backwardsOnlyShadows;

  /// Loads of memory that the reverse pass rebuilds, and holds, for one
  /// iteration of a loop at a time, mapped to that loop (the innermost one, if
  /// the load may read several allocations). The first map is about the memory
  /// of the original function (rematerializableAllocations), the second about
  /// its shadow (backwardsOnlyShadows).
  llvm::DenseMap<const llvm::LoadInst *, llvm::Loop *> rematerializedLoads,
      rematerializedShadowLoads;

  /// Whether computing phi, a phi in the header of a loop of the original
  /// function, or its shadow, from the values of the previous iteration would
  /// load from memory that the reverse pass holds for the current iteration.
  bool previousIterationIsOverwritten(const llvm::PHINode *phi,
                                      bool shadow) const;

private:
  /// The answers of previousIterationIsOverwritten.
  mutable llvm::DenseMap<llvm::PointerIntPair<const llvm::PHINode *, 1, bool>,
                         bool>
      overwrittenIterations;

public:
  /// Whether the reverse function of split mode allocates the shadow of every
  /// object that ptr, a pointer of the original function, may point into
  /// (backwardsOnlyShadows), rather than taking it from the tape.
  bool isShadowRecreatedInReverse(const llvm::Value *ptr) const;

  /// Take the shadow from the tape, not a new one, for each allocation that
  /// shares a load of a derived Julia pointer with an object whose shadow the
  /// reverse function does not allocate.
  void keepShadowsOfMergedDerivedLoads();

  std::vector<bool> nowrite_shadows;

  void computeForwardingProperties(llvm::Instruction *V,
                                   ArgumentOwnedWritesCache &ownedWrites);
  void computeGuaranteedFrees();

private:
  llvm::SmallVector<llvm::WeakTrackingVH, 4> addedTapeVals;
  unsigned tapeidx;
  /// Most recently inserted `tapeIndices` slot during the augmented primal
  /// pass, allowing `cacheForReverse` to rewrite the slot in place when no
  /// physical tape storage is needed.
  int *lastTapeIndex = nullptr;
  llvm::Value *tape;

  std::map<llvm::BasicBlock *,
           llvm::ValueMap<llvm::Value *,
                          std::map<llvm::BasicBlock *, llvm::WeakTrackingVH>>>
      unwrap_cache;
  std::map<llvm::BasicBlock *,
           llvm::ValueMap<llvm::Value *, llvm::WeakTrackingVH>>
      lookup_cache;

  /// Values that one call of unwrapM could not recompute from the values
  /// available to it, with the scopes they were requested for.
  using UnwrapFailures =
      llvm::ValueMap<llvm::Value *, llvm::SmallPtrSet<llvm::BasicBlock *, 1>>;

  llvm::Value *unwrapM(llvm::Value *const val, llvm::IRBuilder<> &BuilderM,
                       const llvm::ValueToValueMapTy &available,
                       UnwrapMode unwrapMode, llvm::BasicBlock *scope,
                       bool permitCache, UnwrapFailures &failed);

  /// The scope to unwrap the value that phi has from predecessor pred for, when
  /// phi itself is unwrapped for scope: the last block on the way to scope that
  /// is in the loop of pred, or pred if phi need not be passed on that way.
  llvm::BasicBlock *incomingUnwrapScope(llvm::PHINode *phi,
                                        llvm::BasicBlock *pred,
                                        llvm::BasicBlock *scope);

  /// Reuse in block to, which block from dominates, what is available in from.
  void inheritCaches(llvm::BasicBlock *from, llvm::BasicBlock *to);

public:
  void replaceAndRemoveUnwrapCacheFor(llvm::Value *A, llvm::Value *B);

  llvm::BasicBlock *addReverseBlock(llvm::BasicBlock *currentBlock,
                                    llvm::Twine const &name,
                                    bool forkCache = true, bool push = true);

  /// Whether the choice of the values to cache settled the use of the primal V
  /// in the reverse pass: V is cached, or the values cached instead of it leave
  /// no use of it.
  bool isPrimalUseSettled(const llvm::Value *V) const {
    auto found = knownRecomputeHeuristic.find(V);
    return found != knownRecomputeHeuristic.end() &&
           (!found->second ||
            unnecessaryIntermediates.count(llvm::cast<llvm::Instruction>(V)));
  }

  /// A new map for DifferentialUseAnalysis::is_value_needed_in_reverse which
  /// holds every settled use (isPrimalUseSettled) as not needed, for many
  /// queries of one function. A single query takes a SettledUses.
  std::map<UsageKey, bool> populateSeenFromKnownRecompute() const {
    std::map<UsageKey, bool> Seen;
    for (auto &pair : knownRecomputeHeuristic)
      if (isPrimalUseSettled(pair.first))
        Seen[UsageKey(pair.first, QueryType::Primal)] = false;
    return Seen;
  }

  bool legalRecompute(const llvm::Value *val,
                      const llvm::ValueToValueMapTy &available,
                      llvm::IRBuilder<> *BuilderM, bool reverse = false,
                      bool legalRecomputeCache = true) const;

  /// The numbers of the unnamed values of oldFunc, for printing several of them
  std::unique_ptr<llvm::ModuleSlotTracker> oldFuncSlots;

  std::map<const llvm::Value *, bool> knownRecomputeHeuristic;
  /// Allocations which needsCacheWholeAllocation has already checked against
  /// the current contents of knownRecomputeHeuristic.
  mutable llvm::SmallPtrSet<const llvm::Value *, 1>
      verifiedNoCacheWholeAllocation;
  /// The inactive calls for which DifferentialUseAnalysis is finding out, or
  /// has found out for its current question, whether their reverse has to free
  /// memory.
  mutable llvm::DenseMap<const llvm::CallBase *, bool> allocationNeededAnswers;
  bool shouldRecompute(const llvm::Value *val,
                       const llvm::ValueToValueMapTy &available,
                       llvm::IRBuilder<> *BuilderM);

  llvm::ValueMap<const llvm::Instruction *, AssertingReplacingVH>
      unwrappedLoads;

  /// Caches of loads that were hoisted out of the loop their address is a
  /// recurrence of, and are indexed by its induction variable. Maps the cache
  /// to the number of iterations of that loop and that induction variable.
  llvm::ValueMap<llvm::AllocaInst *,
                 std::pair<llvm::WeakTrackingVH, llvm::WeakTrackingVH>>
      hoistedLoadCaches;

  void replaceAWithB(llvm::Value *A, llvm::Value *B,
                     bool storeInCache = false) override;

  void erase(llvm::Instruction *I) override;

  void eraseWithPlaceholder(llvm::Instruction *I, llvm::Instruction *orig,
                            const llvm::Twine &suffix = "_replacementA",
                            bool erase = true);

  // TODO consider invariant group and/or valueInvariant group

  void setTape(llvm::Value *newtape);

  void dumpPointers();

  int getIndex(
      std::pair<llvm::Instruction *, CacheType> idx,
      const std::map<std::pair<llvm::Instruction *, CacheType>, int> &mapping,
      llvm::IRBuilder<> &);

  int getIndex(
      std::pair<llvm::Instruction *, CacheType> idx,
      std::map<std::pair<llvm::Instruction *, CacheType>, int> &mapping,
      llvm::IRBuilder<> &);

  /// `orig`, when given, is the instruction of the original function whose
  /// value (or shadow) `malloc` is; it chooses the loops that index the cache
  /// (iterationInvariantCacheScope). Without it, `malloc` itself is used when
  /// it is an original instruction.
  llvm::Value *cacheForReverse(llvm::IRBuilder<> &BuilderQ, llvm::Value *malloc,
                               int idx, bool replace = true,
                               const llvm::Instruction *orig = nullptr);

  /// The block whose loops index the cache of `orig`, an instruction of the
  /// original function, or null to keep one entry per iteration of every loop
  /// around it. A value that is the same in every iteration of some loops
  /// around it (a load through an address those loops do not change, of
  /// memory no instruction in them may write) is cached once per entry of the
  /// outermost such loop: the result is that loop's preheader in newFunc.
  /// The answer depends on the original function only, so the augmented
  /// forward pass and the reverse pass that reads its tape agree on it.
  llvm::BasicBlock *iterationInvariantCacheScope(const llvm::Instruction *orig);

  /// The reverse block in which `inst` can be recomputed once per entry of the
  /// reverse of the innermost loop that BuilderM's block belongs to, or null if
  /// it must be recomputed where it is used. `inst` must be defined in a loop
  /// around that loop or in no loop, and that loop must have one exit, which
  /// `inst` dominates. Sets `branches` if recomputing it branches, which needs
  /// the end of a block without a terminator.
  llvm::BasicBlock *
  reverseLoopEntryForRecompute(llvm::Instruction *inst,
                               llvm::IRBuilder<> &BuilderM,
                               const llvm::ValueToValueMapTy &available,
                               bool &branches);

  /// Whether lookupM can directly use a forward SSA value defined in origDef
  /// at the reverse of origUse. Both blocks belong to the original function.
  bool primalValueAvailableInReverse(const llvm::BasicBlock *origDef,
                                     const llvm::BasicBlock *origUse) const;

  /// Whether a value can be recomputed the same way from any position after a
  /// loop exit's reverse block, and if so whether that takes a branch.
  enum class LoopEntryRecompute { No, Plain, Merge };

  /// Whether `inst` and everything it is computed from are recomputed the same
  /// way from any position after `origExit`'s reverse block: plain operations
  /// of the original function, merges of branches, induction variables of loops
  /// around `origExit`, memory the reverse pass does not rematerialize, and
  /// forward values that lookupM can use directly.
  /// `inMerge` says the value is only read on one path of a merge, where it may
  /// also come from a cache.
  LoopEntryRecompute recomputesAnywhereInReverse(
      llvm::Instruction *inst, const llvm::BasicBlock *origExit,
      llvm::IRBuilder<> &BuilderM, unsigned depth = 0, bool inMerge = false);

  /// The same for a phi that is not an induction variable: its incoming values
  /// and the conditions that choose between them.
  LoopEntryRecompute
  mergeRecomputesAtLoopEntry(llvm::PHINode *phi,
                             const llvm::BasicBlock *origExit,
                             llvm::IRBuilder<> &BuilderM, unsigned depth);

  /// The answers of recomputesAnywhereInReverse.
  std::map<std::tuple<const llvm::Instruction *, const llvm::BasicBlock *, bool>,
           LoopEntryRecompute>
      recomputableAtLoopEntry;

private:
  /// Whether `V` has one value in all iterations of `L` (a loop of the
  /// original function) within one execution of `L`.
  bool isIterationInvariant(const llvm::Value *V, const llvm::Loop *L,
                            unsigned depth = 0);
  /// Instructions of a loop of the original function that may write memory.
  std::map<const llvm::Loop *, llvm::SmallVector<llvm::Instruction *, 4>>
      loopWriters;
  std::map<const llvm::Instruction *, llvm::BasicBlock *>
      iterationInvariantScopes;

public:
  bool collectCallerBuffers = false;
  std::map<unsigned, llvm::WeakTrackingVH> callerBufferAllocations;
  const std::set<unsigned> *callerOwnedSlots = nullptr;

  /// The augmented pass: the tape slots that hold the table of a packed cache
  /// group, with the group and the cache's field in it.
  std::map<unsigned, std::pair<const PackedCacheGroup *, unsigned>>
      packedTapeCandidates;
  /// The layout of those slots, for the passes that read the tape: groups are
  /// numbered in the order of their first slot, and a group's width is its
  /// final number of fields.
  std::map<unsigned, PackedTapeField> packedTapeLayout() const;
  /// A pass that reads a tape: that layout, from the augmented pass.
  const std::map<unsigned, PackedTapeField> *packedTapeFields = nullptr;
  llvm::AllocaInst *callerTapeArena = nullptr;
  llvm::AllocaInst *getOrCreateCallerTapeArena();

  llvm::ArrayRef<llvm::WeakTrackingVH> getTapeValues() const {
    return addedTapeVals;
  }

public:
  llvm::AAResults *OrigAA;
  TypeAnalysis &TA;
  TypeResults TR;
  bool omp;
  bool runtimeActivity;
  // Whether to use additional checks to ensure correct behavior when handling
  // functions with inf
  bool strongZero;

  // How the reverse rules of `orig` handle a zero adjoint. A speculated
  // operand may be nonfinite where a select discards it or control flow
  // skips all its consumers. A comparison alone carries no adjoint.
  ZeroMode strongZeroFor(const llvm::Value *orig);

private:
  bool selectMaskedComputed = false;
  llvm::SmallPtrSet<const llvm::Value *, 4> selectMasked;
  void computeSelectMasked();

  unsigned width;

public:
  unsigned getWidth() { return width; }

  bool shadowReturnUsed;

  llvm::ArrayRef<DIFFE_TYPE> ArgDiffeTypes;

  /// The constant arguments of the function being differentiated that the
  /// constant \p V comes from: those it is derived from or was loaded through,
  /// by their numbers. None if \p V cannot carry a pointer, or is known to
  /// point to integers only, which have no derivative. Returns whether \p V
  /// comes from a load or call marked as giving back a pointer to constant
  /// data that was kept in memory (ConstantPlaces.h).
  bool constantArgumentsOf(llvm::Value *V,
                           llvm::SmallVectorImpl<unsigned> &Formals);

  /// "Mismatched activity for: <user> const val: <constant>", the start of the
  /// message about an inactive value used where an active one may be required.
  std::string mismatchedActivityMessage(const llvm::Instruction &user,
                                        const llvm::Value &constant);

  /// The constant \p V is used by \p I where static activity analysis needs
  /// a derivative pointer for it, and no frontend handles the case itself.
  /// Report \p Message: an error if \p V comes from an argument, load or call
  /// marked ConstantArgumentDataAttr, or \p I is marked
  /// ConstantArgumentAddressMD, where using the pointer itself would write
  /// derivatives into enzyme_const data, else a warning. Collect it instead
  /// while Logic.MixedActivitySink is set.
  void mixedActivity(llvm::Instruction &I, llvm::Value *V,
                     const std::string &Message);

public:
  GradientUtils(EnzymeLogic &Logic, llvm::Function *newFunc_,
                llvm::Function *oldFunc_, llvm::TargetLibraryInfo &TLI_,
                TypeAnalysis &TA_, TypeResults TR_,
                llvm::ValueToValueMapTy &invertedPointers_,
                const llvm::SmallPtrSetImpl<llvm::Value *> &constantvalues_,
                const llvm::SmallPtrSetImpl<llvm::Value *> &activevals_,
                DIFFE_TYPE ReturnActivity, bool shadowReturnUsed,
                llvm::ArrayRef<DIFFE_TYPE> ArgDiffeTypes_,
                llvm::ValueMap<const llvm::Value *, AssertingReplacingVH>
                    &originalToNewFn_,
                DerivativeMode mode, bool runtimeActivity, bool strongZero,
                unsigned width, bool omp);

public:
  /// How a call passes the derivative of its argument \p v. A \p
  /// foreignFunction is one that is called through a pointer.
  DIFFE_TYPE getDiffeType(llvm::Value *v, bool foreignFunction) const;

  DIFFE_TYPE getReturnDiffeType(llvm::Value *orig, bool *primalReturnUsedP,
                                bool *shadowReturnUsedP,
                                DerivativeMode cmode) const;

  //! Whether the augmented pass used the primal of \p orig. In the reverse pass
  //! of split mode this is the augmented pass's answer rather than one from
  //! this pass's own analysis, so it can rebuild how a call was augmented.
  bool augmentedPrimalReturnUsed(llvm::Value *orig) const;

  DIFFE_TYPE getReturnDiffeType(llvm::Value *orig, bool *primalReturnUsedP,
                                bool *shadowReturnUsedP) const;

  static GradientUtils *
  CreateFromClone(EnzymeLogic &Logic, bool runtimeActivity, bool strongZero,
                  unsigned width, llvm::Function *todiff,
                  llvm::TargetLibraryInfo &TLI, TypeAnalysis &TA,
                  FnTypeInfo &oldTypeInfo, DIFFE_TYPE retType,
                  llvm::ArrayRef<DIFFE_TYPE> constant_args, bool returnUsed,
                  bool shadowReturnUsed,
                  std::map<AugmentedStruct, int> &returnMapping, bool omp);

  llvm::ValueMap<const llvm::Value *, llvm::MDNode *>
      differentialAliasScopeDomains;
  llvm::ValueMap<const llvm::Value *, llvm::DenseMap<ssize_t, llvm::MDNode *>>
      differentialAliasScope;
  llvm::MDNode *getDerivativeAliasScope(const llvm::Value *origptr,
                                        ssize_t newptr);
  /// Declare the accesses of this function to primal and shadow memory disjoint
  /// from its accesses to the tape (see CacheUtility::cacheAliasScope).
  void separateProgramFromCaches();

  /// Values that are known where \p BuilderM inserts, such as the counters of a
  /// loop that is run again, can be given in \p available.
  void setPtrDiffe(
      llvm::Instruction *orig, llvm::Value *ptr, llvm::Value *newval,
      llvm::IRBuilder<> &BuilderM, llvm::MaybeAlign align, unsigned start,
      unsigned size, bool isVolatile, llvm::AtomicOrdering ordering,
      llvm::SyncScope::ID syncScope, llvm::Value *mask,
      llvm::ArrayRef<llvm::Metadata *> noAlias,
      llvm::ArrayRef<llvm::Metadata *> scopes, bool needs_post_cache = false,
      const llvm::ValueToValueMapTy &available = llvm::ValueToValueMapTy());

private:
  llvm::BasicBlock *originalForReverseBlock(llvm::BasicBlock &BB2) const;

public:
  //! This cache stores blocks we may insert as part of getReverseOrLatchMerge
  //! to handle inverse iv iteration
  //  As we don't want to create redundant blocks, we use this convenient cache
  std::map<std::tuple<llvm::BasicBlock *, llvm::BasicBlock *>,
           llvm::BasicBlock *>
      newBlocksForLoop_cache;

  //! This cache stores a rematerialized forward pass in the loop
  //! specified. The key is the loop header.
  std::map<const llvm::BasicBlock *, llvm::BasicBlock *>
      rematerializedLoops_cache;
  llvm::BasicBlock *getReverseOrLatchMerge(llvm::BasicBlock *BB,
                                           llvm::BasicBlock *branchingBlock);

private:
  //! Given a loop `lc`, create the rematerialization blocks for the reverse
  //! pass, if required, caching if already created. This function will return
  //! the new block for the rematerialized loop entry to branch to, if created.
  //! Otherwise it will return nullptr.
  llvm::BasicBlock *prepRematerializedLoopEntry(LoopContext &lc);

  //! Given a loop `lc` whose reverse is about to (re)enter an iteration by
  //! branching to `resume`, restore the contents of any allocations cached
  //! per iteration of that loop (see cacheWholeAllocationInLoop). This
  //! function will return the block to branch to instead of `resume`, which
  //! is `resume` itself if there is nothing to restore.
  llvm::BasicBlock *restoreLoopCachedAllocations(LoopContext &lc,
                                                 llvm::BasicBlock *resume);

  /// The merge blocks that enter the reverse of a loop, each with the primal
  /// block whose reverse it resumes, keyed by the loop's header.
  std::map<llvm::BasicBlock *,
           llvm::SmallVector<std::pair<llvm::BasicBlock *, llvm::BasicBlock *>,
                             2>>
      reverseLoopEntries;
  /// The last block on the way from such a merge into the loop's reverse.
  std::map<llvm::BasicBlock *, llvm::BasicBlock *> reverseLoopEntryTails;

  /// A packed cache's start and buffer, stored once per entry of the reverse
  /// of a loop (see packedReverseStart).
  struct PackedReverseStart {
    llvm::Value *key;
    llvm::Type *T;
    LimitContext ctx;
    llvm::Value *cache;
    llvm::Value *extraSize;
    llvm::AllocaInst *start;
    llvm::AllocaInst *buffer;
  };
  /// Keyed by the header of the loop whose reverse the values belong to.
  std::map<llvm::BasicBlock *, llvm::SmallVector<PackedReverseStart, 2>>
      packedReverseStarts;
  /// Set while a merge block's successor reads them from the table, which
  /// must not use any such value itself.
  bool readingPackedReverseStart = false;

  /// Read `start` from its table after `merge`, before the reverse of
  /// `resumed` that the merge enters.
  void storePackedReverseStart(PackedReverseStart start,
                               llvm::BasicBlock *merge,
                               llvm::BasicBlock *resumed);

public:
  void forceContexts();

  void computeMinCache();

  bool isOriginalBlock(const llvm::BasicBlock &BB) const;

  llvm::SmallVector<llvm::Instruction *, 1>
      rematerializedPrimalOrShadowAllocations;

  void eraseFictiousPHIs();

  void forceActiveDetection();

  bool isConstantValue(llvm::Value *val) const;

  bool isConstantInstruction(const llvm::Instruction *inst) const;

  bool getContext(llvm::BasicBlock *BB, LoopContext &lc);
  void forceAugmentedReturns();

private:
  // For a given value, a list of basic blocks where an unwrap to has already
  // produced a warning.
  std::map<llvm::Instruction *, std::set<llvm::BasicBlock *>> UnwrappedWarnings;

public:
  /// if full unwrap, don't just unwrap this instruction, but also its operands,
  /// etc
  llvm::Value *unwrapM(llvm::Value *const val, llvm::IRBuilder<> &BuilderM,
                       const llvm::ValueToValueMapTy &available,
                       UnwrapMode unwrapMode, llvm::BasicBlock *scope = nullptr,
                       bool permitCache = true) override final;

  void ensureLookupCached(llvm::Instruction *inst, bool shouldFree = true,
                          llvm::BasicBlock *scope = nullptr,
                          llvm::MDNode *TBAA = nullptr);

  std::map<llvm::Instruction *,
           llvm::ValueMap<llvm::BasicBlock *, llvm::WeakTrackingVH>>
      lcssaFixes;
  std::map<llvm::PHINode *, llvm::WeakTrackingVH> lcssaPHIToOrig;
  llvm::Value *fixLCSSA(llvm::Instruction *inst, llvm::BasicBlock *forwardBlock,
                        bool legalInBlock = false);

  llvm::Value *lookupM(llvm::Value *val, llvm::IRBuilder<> &BuilderM,
                       const llvm::ValueToValueMapTy &incoming_availalble =
                           llvm::ValueToValueMapTy(),
                       bool tryLegalRecomputeCheck = true,
                       llvm::BasicBlock *scope = nullptr) override;

  /// Add the last index of each loop around that of \p lc that \p position, a
  /// block of the forward pass, lies outside of too, unless \p available has
  /// it already. Returns false if one cannot be computed.
  bool lookupExitedLoopIndices(const LoopContext &lc,
                               llvm::IRBuilder<> &BuilderM,
                               llvm::BasicBlock *position,
                               llvm::ValueToValueMapTy &available);

  /// The limit (last value of the induction variable) of the dynamic loop of
  /// \p lc, read in the reverse pass at \p position, a block of the forward
  /// pass outside that loop. A loop around it that \p position also lies
  /// outside of had ended too, at its own last iteration, so that loop's
  /// index is its limit, not its reverse counter: the counter is only set
  /// while the reverse of that loop runs.
  llvm::Value *lookupExitedLoopLimit(const LoopContext &lc,
                                     llvm::IRBuilder<> &BuilderM,
                                     llvm::BasicBlock *position,
                                     const llvm::ValueToValueMapTy &available);

  llvm::Value *invertPointerM(llvm::Value *val, llvm::IRBuilder<> &BuilderM);
  llvm::Value *invertPointerM(llvm::Value *val, llvm::IRBuilder<> &BuilderM,
                              TypeTree look);

  bool isAtomic(llvm::Value *origptr) const;

  static llvm::Constant *GetOrCreateShadowConstant(
      RequestContext context, EnzymeLogic &Logic, llvm::TargetLibraryInfo &TLI,
      TypeAnalysis &TA, llvm::Constant *F, DerivativeMode mode,
      bool runtimeActivity, bool strongZero, unsigned width, bool AtomicAdd);

  /// How a function that returns \p RT passes back the derivative of its result
  /// in forward mode when it is called through a pointer. It also returns the
  /// result itself, unless \p RT is void or empty. The code that calls the
  /// pointer does not know which function it holds, and that function does not
  /// know who calls it, so both go by the type alone.
  static DIFFE_TYPE getForwardPointerReturnType(const llvm::Type *RT);

  /// The same for reverse mode.
  static DIFFE_TYPE getReversePointerReturnType(llvm::Type *RT);

  /// The name of the global that holds the derivative of fn, where fn is used
  /// as a pointer.
  static std::string getShadowFunctionName(const llvm::Function &fn,
                                           DerivativeMode mode, unsigned width,
                                           bool runtimeActivity);

  /// The shadow to pass for argument idx of a call, given its primal and its
  /// shadow in the block of B. If the argument is a struct passed by value, the
  /// called function gets a copy, whose address differs from the shadow even if
  /// the struct is constant. The shadow is then the constant struct itself,
  /// which must not change. Pass another copy, in which the numbers are zero
  /// and the pointers are their own shadows.
  llvm::Value *getShadowOfByVal(llvm::CallBase &orig, unsigned idx,
                                llvm::Value *primal, llvm::Value *shadow,
                                llvm::IRBuilder<> &B);

  static llvm::Constant *GetOrCreateShadowFunction(
      RequestContext context, EnzymeLogic &Logic, llvm::TargetLibraryInfo &TLI,
      TypeAnalysis &TA, llvm::Function *F, DerivativeMode mode,
      bool runtimeActivity, bool strongZero, unsigned width, bool AtomicAdd);

  // Target and PHI maps use MapVector so code emission follows insertion order.
  void branchToCorrespondingTarget(
      llvm::BasicBlock *ctx, llvm::IRBuilder<> &BuilderM,
      const llvm::MapVector<
          llvm::BasicBlock *,
          std::vector<std::pair</*pred*/ llvm::BasicBlock *,
                                /*successor*/ llvm::BasicBlock *>>>
          &targetToPreds,
      const llvm::MapVector<llvm::BasicBlock *, llvm::PHINode *> *replacePHIs =
          nullptr);

private:
  /// branchToCorrespondingTarget for any number of targets, without a cache:
  /// replays the forward pass's branch decisions between the nearest block
  /// dominating `ctx` and the edges into the targets from their recomputed
  /// conditions. `done` maps each edge of that region to the targets reachable
  /// through it. Returns false, emitting nothing, when some condition would
  /// have to be cached or is unsafe to evaluate on paths the forward pass did
  /// not take, or when the region is not an acyclic part of one iteration.
  bool branchByRecomputedPredicates(
      llvm::BasicBlock *ctx, llvm::IRBuilder<> &BuilderM,
      const llvm::MapVector<
          llvm::BasicBlock *,
          std::vector<std::pair</*pred*/ llvm::BasicBlock *,
                                /*successor*/ llvm::BasicBlock *>>>
          &targetToPreds,
      const std::map<std::pair<llvm::BasicBlock *, llvm::BasicBlock *>,
                     std::set<llvm::BasicBlock *>> &done,
      const llvm::MapVector<llvm::BasicBlock *, llvm::PHINode *> *replacePHIs);

public:
  void getReverseBuilder(llvm::IRBuilder<> &Builder2, bool original = true);

  void getForwardBuilder(llvm::IRBuilder<> &Builder2);

  static llvm::Type *getShadowType(llvm::Type *ty, unsigned width);

  llvm::Type *getShadowType(llvm::Type *ty);

  //! Helper routine to extract a nested element from a struct/array. This is
  //  a one dimensional special case of the multi-dim extractMeta below.
  static llvm::Value *extractMeta(llvm::IRBuilder<> &Builder, llvm::Value *Agg,
                                  unsigned off, const llvm::Twine &name = "");

  //! Helper routine to extract a nested element from a struct/array. Unlike the
  //  LLVM instruction, this will attempt to re-use the inserted value, if it
  //  exists, rather than always creating a new instruction. If fallback is
  //  true (the default), it will create an instruction if it fails to find an
  //  appropriate existing value, otherwise it returns nullptr.
  static llvm::Value *extractMeta(llvm::IRBuilder<> &Builder, llvm::Value *Agg,
                                  llvm::ArrayRef<unsigned> off,
                                  const llvm::Twine &name = "",
                                  bool fallback = true);

  //! Helper routine to get the type of an extraction
  static llvm::Type *extractMeta(llvm::Type *T, llvm::ArrayRef<unsigned> off);

  static llvm::Value *recursiveFAdd(llvm::IRBuilder<> &B, llvm::Value *lhs,
                                    llvm::Value *rhs,
                                    llvm::ArrayRef<unsigned> lhs_off = {},
                                    llvm::ArrayRef<unsigned> rhs_off = {},
                                    llvm::Value *prev = nullptr,
                                    bool vectorLayer = false);

  /// Applies rule to one element of each value in args. handles are the values
  /// in args at present: the rule of an earlier element may have looked up a
  /// placeholder of a shadow, which replaces and erases it (see unwrapM).
  template <typename Func, typename... Args, size_t... Is>
  static auto applyToElement(llvm::IRBuilder<> &Builder, Func &rule,
                             unsigned element,
                             llvm::ArrayRef<llvm::WeakTrackingVH> handles,
                             std::index_sequence<Is...>, Args... args) {
    if (((args && !handles[Is]) || ...))
      llvm::report_fatal_error("a vector derivative was erased while in use");
    auto tup = std::tuple<Args...>{
        (args ? extractMeta(Builder, handles[Is], element) : nullptr)...};
    return std::apply(rule, std::move(tup));
  }

  /// Unwraps a vector derivative from its internal representation and applies a
  /// function f to each element. Return values of f are collected and wrapped.
  template <typename Func, typename... Args>
  llvm::Value *applyChainRule(llvm::Type *diffType, llvm::IRBuilder<> &Builder,
                              Func rule, Args... args) {
    if (width > 1) {
      llvm::SmallVector<llvm::WeakTrackingVH, 4> vals = {
          llvm::WeakTrackingVH(args)...};

      for (llvm::Value *val : vals)
        if (val)
          assert(
              llvm::cast<llvm::ArrayType>(val->getType())->getNumElements() ==
              width);

      llvm::Type *wrappedType = diffType->isVoidTy()
                                    ? nullptr
                                    : llvm::ArrayType::get(diffType, width);
      llvm::Value *res =
          diffType->isVoidTy() ? nullptr : llvm::UndefValue::get(wrappedType);
      for (unsigned int i = 0; i < getWidth(); ++i) {
        auto diff = applyToElement(Builder, rule, i, vals,
                                   std::index_sequence_for<Args...>{}, args...);
        if (!diffType->isVoidTy())
          res = Builder.CreateInsertValue(res, diff, {i});
      }
      return res;
    } else {
      return rule(args...);
    }
  }

  /// Unwraps a vector derivative from its internal representation and applies a
  /// function f to each element. Return values of f are collected and wrapped.
  template <typename Func, typename... Args>
  void applyChainRule(llvm::IRBuilder<> &Builder, Func rule, Args... args) {
    if (width > 1) {
      llvm::SmallVector<llvm::WeakTrackingVH, 4> vals = {
          llvm::WeakTrackingVH(args)...};

      for (llvm::Value *val : vals)
        if (val)
          assert(
              llvm::cast<llvm::ArrayType>(val->getType())->getNumElements() ==
              width);

      for (unsigned int i = 0; i < getWidth(); ++i) {
        applyToElement(Builder, rule, i, vals,
                       std::index_sequence_for<Args...>{}, args...);
      }
    } else {
      rule(args...);
    }
  }

  /// Unwraps an collection of constant vector derivatives from their internal
  /// representations and applies a function f to each element.
  template <typename Func>
  llvm::Value *applyChainRule(llvm::Type *diffType,
                              llvm::ArrayRef<llvm::Constant *> diffs,
                              llvm::IRBuilder<> &Builder, Func rule) {
    if (width > 1) {
#ifndef NDEBUG
      for (auto diff : diffs) {
        assert(diff);
        assert(llvm::cast<llvm::ArrayType>(diff->getType())->getNumElements() ==
               width);
      }
#endif
      llvm::Type *wrappedType = llvm::ArrayType::get(diffType, width);
      llvm::Value *res = llvm::UndefValue::get(wrappedType);
      for (unsigned int i = 0; i < getWidth(); ++i) {
        llvm::SmallVector<llvm::Constant *, 3> extracted_diffs;
        for (auto diff : diffs) {
          extracted_diffs.push_back(
              llvm::cast<llvm::Constant>(extractMeta(Builder, diff, i)));
        }
        auto diff = rule(extracted_diffs);
        res = Builder.CreateInsertValue(res, diff, {i});
      }
      return res;
    } else {
      return rule(diffs);
    }
  }

  bool needsCacheWholeAllocation(const llvm::Value *V) const;

  /// If V is an allocation which is cached in its entirety (as determined by
  /// needsCacheWholeAllocation), but whose contents are only known to be valid
  /// for the duration of one iteration of a loop L that does not contain the
  /// allocation (e.g. a stack allocation in the entry block whose
  /// lifetime.start is within L), return L. As the same memory is overwritten
  /// by each iteration of L, preserving the pointer alone is insufficient and
  /// the contents of the allocation must be cached for every iteration of L.
  /// Returns nullptr otherwise.
  llvm::Loop *getWholeAllocationCacheLoop(const llvm::Value *V) const;

  /// Whether `load` reads an allocation that is rematerialized in each
  /// iteration of a loop which does not contain the block `BB`. Such a load is
  /// reloadable only within that loop, where the allocation holds the
  /// contents of the current iteration. Recomputed at `BB` it would read the
  /// contents of another iteration, or memory not yet written (e.g. a loop
  /// limit hoisted to the preheader of an enclosing loop). `BB` may be an
  /// original or reverse block of the new function.
  bool isRematerializedLoadOutsideLoop(const llvm::LoadInst *load,
                                       llvm::BasicBlock *BB) const;

  /// Given an original allocation, set Counts to the original values whose
  /// product, multiplied by EltSize, is the number of bytes allocated, and set
  /// Alignment to the known alignment of the allocation. Returns false if the
  /// size of the allocation is not known.
  bool getOrigAllocationSize(llvm::Instruction *orig,
                             llvm::SmallVectorImpl<llvm::Value *> &Counts,
                             uint64_t &EltSize,
                             llvm::MaybeAlign &Alignment) const;

  /// Given an original allocation `orig` for which
  /// getWholeAllocationCacheLoop returns the loop `L`, cache the contents of
  /// the allocation for each iteration of L. In the forward pass, this
  /// snapshots the contents of the allocation whenever an iteration of L
  /// completes. The snapshot is then restored prior to running the reverse of
  /// the corresponding iteration (see restoreLoopCachedAllocations). `idx` is
  /// the tape index to use for the snapshot (unused in combined mode).
  void cacheWholeAllocationInLoop(llvm::Instruction *orig, llvm::Loop *L,
                                  int idx);
};

void SubTransferHelper(GradientUtils *gutils, DerivativeMode Mode,
                       llvm::Type *secretty, llvm::Intrinsic::ID intrinsic,
                       unsigned dstalign, unsigned srcalign, unsigned offset,
                       bool dstConstant, llvm::Value *shadow_dst,
                       llvm::Value *primal_dst, bool srcConstant,
                       llvm::Value *shadow_src, llvm::Value *primal_src,
                       llvm::Value *length, llvm::Value *isVolatile,
                       llvm::CallInst *MTI, bool allowForward = true,
                       bool shadowsLookedUp = false,
                       bool backwardsShadow = false);
#endif
