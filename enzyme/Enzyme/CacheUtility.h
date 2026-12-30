//===- CacheUtility.h - Caching values in the forward pass for later use
//---===//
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
// This file declares a base helper class CacheUtility that manages the cache
// of values from the forward pass for later use.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_CACHE_UTILITY_H
#define ENZYME_CACHE_UTILITY_H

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

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Instructions.h"

#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/ValueMap.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Transforms/Utils/ValueMapper.h"

#include "FunctionUtils.h"
#include "MustExitScalarEvolution.h"

extern "C" {
/// Pack 8 bools together in a single byte
extern llvm::cl::opt<bool> EfficientBoolCache;

extern llvm::cl::opt<bool> EnzymeZeroCache;

/// Let packed ragged caches of one element type and loop nest share storage
extern llvm::cl::opt<bool> EnzymeGroupPackedCaches;
/// Let the augmented pass of a split derivative group its packed caches too,
/// telling the passes that read its tape how
extern llvm::cl::opt<bool> EnzymeGroupSplitCaches;
/// Let a loop whose trip count is only known at its exit append its caches to
/// the packed buffers of its loop nest
extern llvm::cl::opt<bool> EnzymePackDynamicCaches;
/// Let the reverse pass read where a packed cache's entry starts once per
/// entry of the reverse of its innermost chunk
extern llvm::cl::opt<bool> EnzymePackedReverseEntry;
extern llvm::cl::opt<bool> EnzymeArenaCombinedCaches;
}

/// A ValueMap configuration whose entries stay with their key when the key is
/// replaced, and go when it is deleted: a set of values that never holds the
/// address of a deleted one.
struct ForgetDeletedValuesConfig : llvm::ValueMapConfig<const llvm::Value *> {
  enum { FollowRAUW = false };
};

bool isCallerOwnedCacheElement(llvm::Type *T);
bool canUseCallerTapeArena(const llvm::Module &M);
llvm::StructType *getCallerTapeArenaType(llvm::LLVMContext &C);
llvm::Function *getCallerTapeReserve(llvm::Module &M);
llvm::Function *getCallerTapeRelease(llvm::Module &M);

/// Container for all loop information to synthesize gradients
struct LoopContext {
  /// Canonical induction variable of the loop
  llvm::AssertingVH<llvm::PHINode> var;

  /// Increment of the induction
  llvm::AssertingVH<llvm::Instruction> incvar;

  /// Allocation of induction variable of reverse pass
  llvm::AssertingVH<llvm::AllocaInst> antivaralloc;

  /// Header of this loop
  llvm::BasicBlock *header;

  /// Preheader of this loop
  llvm::BasicBlock *preheader;

  /// Whether this loop has a statically analyzable number of iterations
  bool dynamic;

  /// limit is last value of a canonical induction variable
  /// iters is number of times loop is run (thus iters = limit + 1)
  AssertingReplacingVH maxLimit;

  AssertingReplacingVH trueLimit;

  /// For a dynamic loop, the last value of the canonical induction variable
  /// that its exits with a computable bound allow (the sequential minimum of
  /// those bounds), computed in the preheader, or null. Its caches reserve room
  /// for that many iterations where the loop is entered.
  AssertingReplacingVH entryBound;

  /// An offset to add to the index when getting the cache pointer.
  AssertingReplacingVH offset;

  /// An overriding allocation limit size.
  AssertingReplacingVH allocLimit;

  /// All blocks this loop exits too
  llvm::SmallPtrSet<llvm::BasicBlock *, 8> exitBlocks;

  /// Parent loop of this loop
  llvm::Loop *parent;
};
static inline bool operator==(const LoopContext &lhs, const LoopContext &rhs) {
  return lhs.parent == rhs.parent;
}

/// Modes of potential unwraps
enum class UnwrapMode {
  // It is already known that it is legal to fully unwrap
  // this instruction. This means unwrap this instruction,
  // its operands, etc. However, this will stop at known
  // cached available from a tape.
  LegalFullUnwrap,
  // Unlike LegalFullUnwrap, this will unwrap through a tape
  LegalFullUnwrapNoTapeReplace,
  // Attempt to fully unwrap this, looking up whenever it
  // is not legal to unwrap
  AttemptFullUnwrapWithLookup,
  // Attempt to fully unwrap this
  AttemptFullUnwrap,
  // Unwrap the current instruction but not its operand
  AttemptSingleUnwrap,
};

static inline llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                                            UnwrapMode mode) {
  switch (mode) {
  case UnwrapMode::LegalFullUnwrap:
    os << "LegalFullUnwrap";
    break;
  case UnwrapMode::LegalFullUnwrapNoTapeReplace:
    os << "LegalFullUnwrapNoTapeReplace";
    break;
  case UnwrapMode::AttemptFullUnwrapWithLookup:
    os << "AttemptFullUnwrapWithLookup";
    break;
  case UnwrapMode::AttemptFullUnwrap:
    os << "AttemptFullUnwrap";
    break;
  case UnwrapMode::AttemptSingleUnwrap:
    os << "AttemptSingleUnwrap";
    break;
  }
  return os;
}

class CacheUtility {
public:
  /// The function whose instructions we are caching
  llvm::Function *const newFunc;

  /// Various analysis results of newFunc
  llvm::TargetLibraryInfo &TLI;
  llvm::DominatorTree DT;

protected:
  llvm::LoopInfo LI;
  llvm::AssumptionCache AC;
  MustExitScalarEvolution SE;

public:
  // Helper basicblock where all new allocations will be added to
  // This includes allocations for cache variables
  llvm::BasicBlock *inversionAllocs;

protected:
  CacheUtility(llvm::TargetLibraryInfo &TLI, llvm::Function *newFunc)
      : newFunc(newFunc), TLI(TLI), DT(*newFunc), LI(DT), AC(*newFunc),
        SE(*newFunc, TLI, AC, DT, LI) {
    inversionAllocs = llvm::BasicBlock::Create(newFunc->getContext(),
                                               "allocsForInversion", newFunc);
  }

public:
  virtual ~CacheUtility();

protected:
  /// Map of Loop to requisite loop information needed for AD (forward/reverse
  /// induction/etc)
  std::map<llvm::Loop *, LoopContext> loopContexts;

public:
  /// Given a BasicBlock BB in newFunc, set loopContext to the relevant
  /// contained loop and return true. If BB is not in a loop, return false
  bool getContext(llvm::BasicBlock *BB, LoopContext &loopContext,
                  bool ReverseLimit);
  /// Compute the exact backedge-taken count of L (CouldNotCompute if it is
  /// not statically known) and the maximum number of iterations.
  std::pair<const llvm::SCEV *, const llvm::SCEV *>
  computeLoopLimit(llvm::Loop *L);

  /// Return whether the given instruction is used as necessary as part of a
  /// loop context This includes as the canonical induction variable or
  /// increment
  bool isInstructionUsedInLoopInduction(llvm::Instruction &I) {
    for (auto &context : loopContexts) {
      if (context.second.var == &I || context.second.incvar == &I ||
          context.second.maxLimit == &I || context.second.trueLimit == &I ||
          context.second.entryBound == &I) {
        return true;
      }
    }
    return false;
  }

  llvm::AllocaInst *getDynamicLoopLimit(llvm::Loop *L,
                                        bool ReverseLimit = true);

  /// Print out all currently cached values
  void dumpScope() {
    llvm::errs() << "scope:\n";
    for (auto a : scopeMap) {
      llvm::errs() << "   scopeMap[" << *a.first << "] = " << *a.second.first
                   << " ctx:" << a.second.second.Block->getName() << "\n";
    }
    llvm::errs() << "end scope\n";
  }

  unsigned getCacheAlignment(unsigned bsize) const {
    if ((bsize & (bsize - 1)) == 0) {
      if (bsize > 8)
        return 8;
      else
        return bsize;
    } else if (bsize > 0 && bsize % 8 == 0) {
      return 8;
    } else if (bsize > 0 && bsize % 4 == 0) {
      return 4;
    } else if (bsize > 0 && bsize % 2 == 0) {
      return 2;
    } else
      return 1;
  }

  /// Erase this instruction both from LLVM modules and any local
  /// data-structures
  virtual void erase(llvm::Instruction *I);
  /// Replace this instruction both in LLVM modules and any local
  /// data-structures
  virtual void replaceAWithB(llvm::Value *A, llvm::Value *B,
                             bool storeInCache = false);

  /// Whether PN is a placeholder standing in for a non-PHI instruction, and so
  /// belongs to the body of its block rather than to its group of PHIs.
  virtual bool isPlaceholderForNonPHI(const llvm::PHINode *PN) const {
    return false;
  }

  /// The first instruction of BB that code may be inserted before without
  /// splitting the block's PHIs: the first instruction that is neither a PHI,
  /// an EH pad, nor a shadow PHI whose incoming values are still being filled
  /// in. A placeholder for a non-PHI instruction ends the group, so that code
  /// inserted here precedes whatever later replaces the placeholder.
  llvm::Instruction *getFirstNonPHIOrPlaceholder(llvm::BasicBlock *BB) {
    return getFirstNonPHIOrPlaceholder(&BB->front());
  }

  /// Like the BasicBlock overload, scanning forward from From itself. Returns
  /// From unchanged when it is already outside the PHIs, and null for a null
  /// From.
  llvm::Instruction *getFirstNonPHIOrPlaceholder(llvm::Instruction *From) {
    for (; From; From = From->getNextNode()) {
      if (auto *PN = llvm::dyn_cast<llvm::PHINode>(From)) {
        if (isPlaceholderForNonPHI(PN))
          return From;
        continue;
      }
      if (!From->isEHPad())
        return From;
    }
    return nullptr;
  }

  // Context information to request calculation of loop limit information
  struct LimitContext {
    // Whether the limit needs to be accessible for a reverse pass
    bool ReverseLimit;

    // A block inside of the loop, defining the location
    llvm::BasicBlock *Block;
    // Instead of getting the actual limits, return a limit of one
    bool ForceSingleIteration;

    LimitContext(bool ReverseLimit, llvm::BasicBlock *Block,
                 bool ForceSingleIteration = false)
        : ReverseLimit(ReverseLimit), Block(Block),
          ForceSingleIteration(ForceSingleIteration) {}
  };

  /// Given a LimitContext ctx, representing a location inside a loop nest,
  /// break each of the loops up into chunks of loops where each chunk's number
  /// of iterations can be computed at the chunk preheader. Every dynamic loop
  /// defines the start of a chunk. SubLimitType is a vector of chunk objects.
  /// More specifically it is a vector of { # iters in a Chunk (sublimit), Chunk
  /// } Each chunk object is a vector of loops contained within the chunk. For
  /// every loop, this returns pair of the LoopContext and the limit of that
  /// loop Both the vector of Chunks and vector of Loops within a Chunk go from
  /// innermost loop to outermost loop.
  typedef llvm::SmallVector<std::pair<
                                /*sublimit*/ llvm::Value *,
                                /*loop limits*/ llvm::SmallVector<
                                    std::pair<LoopContext, llvm::Value *>, 4>>,
                            0>
      SubLimitType;
  ///
  /// In the reverse pass a limit that is only known inside the loop nest is
  /// computed again at `RB`, from the induction variables of the loops around
  /// it. `available` names the iteration the caller looks up: where it maps a
  /// loop's induction variable, the limit is computed for that value and not
  /// for the reverse pass's own counter of that loop.
  SubLimitType getSubLimits(bool inForwardPass, llvm::IRBuilder<> *RB,
                            LimitContext ctx, llvm::Value *extraSize = nullptr,
                            const llvm::ValueToValueMapTy *available = nullptr);

private:
  /// Internal data structure used by getSubLimit to avoid computing the same
  /// loop limit multiple times if possible. Map's a desired limitMinus1 (see
  /// getSubLimits) and the block the true limit requested to the value of the
  /// limit accessible at that block
  llvm::ValueMap<llvm::Value *,
                 std::map<llvm::BasicBlock *, llvm::WeakTrackingVH>>
      LimitCache;
  /// Internal data structure used by getSubLimits: the limitMinus1 of a loop
  /// whose limit is computed outside the conditions guarding it, made -1
  /// where one of those conditions fails, keyed by the original limitMinus1,
  /// the block it is computed in and the loop's header. Only the forward pass
  /// uses it, to size allocations.
  std::map<std::tuple<llvm::Value *, llvm::BasicBlock *, llvm::BasicBlock *>,
           llvm::WeakTrackingVH>
      GuardedLimitCache;
  /// Internal data structure used by getSubLimit to avoid computing the
  /// cumulative loop limit multiple times if possible. Map's a desired pair of
  /// operands to be multiplied (see getSubLimits) and the block the cumulative
  /// limit requested to the value of the limit accessible at that block This
  /// cache is also shared with computeIndexOfChunk
  std::map<std::tuple<llvm::Value *, llvm::Value *, llvm::BasicBlock *>,
           llvm::Value *>
      SizeCache;

  /// The index of the current entry of a packed cache's innermost chunk in
  /// the tables of each outer chunk, outermost first.
  llvm::SmallVector<llvm::Value *, 4>
  packedTableIndices(bool inForwardPass, llvm::IRBuilder<> &B,
                     const SubLimitType &sublimits,
                     const llvm::ValueToValueMapTy &available);

  /// Given a loop context, compute the corresponding index into said loop at
  /// the IRBuilder<>
  llvm::Value *computeIndexOfChunk(
      bool inForwardPass, llvm::IRBuilder<> &v,
      llvm::ArrayRef<std::pair<LoopContext, llvm::Value *>> containedloops,
      const llvm::ValueToValueMapTy &available);

private:
  /// Given a cache allocation and an index denoting how many Chunks deep the
  /// allocation is being indexed into, return the invariant metadata describing
  /// used to describe loads/stores to the indexed pointer
  /// Note that the cache allocation should either be an allocainst (if in
  /// fwd/both) or an extraction from the tape
  llvm::ValueMap<const llvm::Value *, llvm::DenseMap<int, llvm::MDNode *>>
      CachePointerInvariantGroups;
  /// Given a value being cached, return the invariant metadata of any
  /// loads/stores to memory storing that value
  llvm::ValueMap<const llvm::Value *, llvm::MDNode *> ValueInvariantGroups;

protected:
  /// Whether the caches of this function are a tape: written here for another
  /// function, or read here from one. Alias analysis can tell an allocation
  /// from the program's memory only while its address does not leave the
  /// function, so the accesses to a tape say it themselves (markCacheAccess).
  bool cachesAreTape = false;
  /// The alias scope of every access to this function's caches, once there is
  /// one. The program's own accesses, primal and shadow, are declared disjoint
  /// from it (GradientUtils::separateProgramFromCaches).
  llvm::MDNode *cacheAliasScope = nullptr;
  /// Put an access to a cache in cacheAliasScope, and in no other: a scope of
  /// the program's memory on it would contradict the program's accesses.
  void markCacheAccess(llvm::Instruction *I);
  /// Whether an instruction accesses a cache (it is in cacheAliasScope).
  bool isCacheAccess(const llvm::Instruction *I) const;

  /// Caches of which one slot may be stored more than once, with different
  /// values, before it is read. A store into such a cache and a load from it
  /// get no invariant group: the group tells LLVM that every load and store
  /// through one pointer carries the same value.
  llvm::SmallPtrSet<llvm::Value *, 4> OverwrittenCaches;

  /// A map of values being cached to their underlying allocation/limit context
  std::map<llvm::Value *,
           std::pair<llvm::AssertingVH<llvm::AllocaInst>, LimitContext>>
      scopeMap;

  /// A map of allocations to a vector of instruction used to create by the
  /// allocation Keeping track of these values is useful for deallocation. This
  /// is stored as a vector explicitly to order theses instructions in such a
  /// way that they can be erased by iterating in reverse order.
  std::map<llvm::AllocaInst *,
           llvm::SmallVector<llvm::AssertingVH<llvm::Instruction>, 4>>
      scopeInstructions;

  /// A map of allocations to a set of instructions which free memory as part of
  /// the cache.
  std::map<llvm::AllocaInst *, std::set<llvm::AssertingVH<llvm::CallInst>>>
      scopeFrees;

  /// A map of allocations to a set of instructions which allocate memory as
  /// part of the cache
  std::map<llvm::AllocaInst *,
           llvm::SmallVector<llvm::AssertingVH<llvm::CallInst>, 4>>
      scopeAllocs;

  /// Packed ragged caches of one element type and loop nest can share one
  /// offset table and one growing buffer of records, one slot per cache. The
  /// group owns the table, its bookkeeping and its frees; no single cache
  /// owns them, so erasing one cache leaves the others intact.
  struct PackedCacheGroup {
    llvm::AllocaInst *table = nullptr;
    llvm::AllocaInst *width = nullptr;
    llvm::StoreInst *widthStore = nullptr;
    llvm::SmallVector<llvm::CallInst *, 3> allocations;
    unsigned fields = 0;
    /// Where the current entry of the innermost chunk starts in the value
    /// buffer, and that buffer's address, as the forward pass computes them.
    llvm::Value *start = nullptr;
    llvm::Value *values = nullptr;
    /// The last instruction with which the forward pass reserves the elements
    /// of that entry (of its current iteration, for a dynamic chunk).
    llvm::Instruction *reserved = nullptr;
  };
  using PackedNest = std::vector<std::pair<llvm::Value *, llvm::BasicBlock *>>;
  std::map<std::tuple<llvm::Type *, PackedNest, bool>, PackedCacheGroup>
      packedCacheGroups;

  /// The dynamic loops whose entry bound was looked for, found or not.
  llvm::SmallPtrSet<llvm::Loop *, 4> entryBoundsSought;

  /// The maximum iteration count computeLoopLimit gave each loop when
  /// getContext first described it, before any placeholder phi existed.
  std::map<llvm::Loop *, const llvm::SCEV *> loopMaxIterations;

  /// The entry bound of the dynamic loop with this header (LoopContext's
  /// entryBound), expanded in its preheader the first time it is asked for.
  /// Null in a pass that reads the tape (readsTape): the bound is computed from
  /// primal values which that pass may not have.
  llvm::Value *getEntryBound(llvm::BasicBlock *header);

  void createPackedCache(llvm::AllocaInst *alloc, const SubLimitType &sublimits,
                         llvm::ArrayRef<llvm::Type *> types, llvm::Type *rawPtr,
                         llvm::StringRef name, bool shouldFree,
                         bool allocateInternal, llvm::Value *extraSize,
                         const PackedTapeField *tapeField);
  void recordCacheInstructions(llvm::AllocaInst *owner, llvm::IRBuilder<> &B,
                               llvm::Instruction *before);
  /// A cache that is slot `index` of the records of a packed cache group.
  /// `width` is the group's entry alloca, or a constant in a pass that reads
  /// the group from a tape. `key` names the group's table for
  /// packedReverseStart. `table`, where set, is the group's own copy of the
  /// table, through which every field is read, so that erasing a field leaves
  /// the others intact. `group` is the group that filled the cache, in the
  /// pass that fills it.
  struct PackedCacheField {
    llvm::Value *width;
    unsigned index;
    llvm::Value *key;
    llvm::AllocaInst *table = nullptr;
    const PackedCacheGroup *group = nullptr;
  };
  std::map<llvm::AllocaInst *, PackedCacheField> packedCacheFields;

  /// A packed cache that a pass reading a grouped tape fills itself. The tape
  /// may supply the value later instead (cacheForReverse replaces the cache),
  /// as a field of a packed cache group, and then the reads this pass emitted
  /// before must index the group's records. So they index the cache's records
  /// as `index * width + field`, through these stack slots, whose initial
  /// stores hold 1 and 0 until the cache takes a tape field's place.
  struct PackedLateField {
    llvm::AllocaInst *width;
    llvm::AllocaInst *field;
    llvm::StoreInst *widthStore;
    llvm::StoreInst *fieldStore;
  };
  std::map<llvm::AllocaInst *, PackedLateField> packedLateFields;

  /// The groups of a pass that reads a tape, by PackedTapeField::group. Each
  /// has its own copy of the table, which its first field read from the tape
  /// stores (packedTapeTablesStored), and frees the table and its buffers once.
  std::map<unsigned, PackedCacheGroup> packedTapeGroups;
  llvm::SmallPtrSet<llvm::AllocaInst *, 4> packedTapeTablesStored;

  /// The start and buffer of a packed cache this function fills (see
  /// PackedCacheGroup): a store of the forward pass uses them in place of
  /// reading the table, and follows the instruction that reserved its element.
  struct PackedForwardValues {
    llvm::WeakTrackingVH start;
    llvm::WeakTrackingVH values;
    llvm::WeakTrackingVH reserved;
  };
  std::map<llvm::AllocaInst *, PackedForwardValues> packedForwardValues;

  /// Whether this function's packed ragged caches may be grouped: when they
  /// never reach a tape, or when the passes that read the tape learn the
  /// groups from this one (PackedTapeField).
  virtual bool groupPackedCaches() const { return false; }
  /// Whether this pass reads a tape some of whose slots are fields of packed
  /// cache groups (PackedLateField).
  virtual bool readsPackedTapeGroups() const { return false; }
  /// Whether this function fills its caches in a forward pass that evaluates
  /// the branch conditions guarding its loops, so that the allocation of a
  /// hoisted loop's cache may be sized with them (see GuardedLimitCache). A
  /// pass that reads its caches from a tape allocates none of them and need
  /// not keep those conditions.
  virtual bool guardsHoistedLimits() const { return true; }

  /// Read from a packed cache's table where the current entry of its innermost
  /// chunk starts in the value buffer, and that buffer's address (as the
  /// table's slot type), for the iteration of the outer chunks that
  /// `available` or, in the reverse pass, the loop counters name.
  std::pair<llvm::Value *, llvm::Value *>
  readPackedStart(llvm::IRBuilder<> &B, llvm::Type *T, LimitContext ctx,
                  llvm::Value *cache, llvm::Value *extraSize,
                  bool inForwardPass,
                  const llvm::ValueToValueMapTy &available);

  /// The same values, read in the reverse pass once per entry of the reverse
  /// of the outermost loop of the cache's innermost chunk, for a lookup at
  /// `BuilderM` (see GradientUtils); null where that does not apply. `key`
  /// names the table: the cache, or the group whose table it shares.
  virtual std::pair<llvm::Value *, llvm::Value *>
  packedReverseStart(llvm::IRBuilder<> &BuilderM, llvm::Type *T,
                     LimitContext ctx, llvm::Value *cache,
                     llvm::Value *extraSize, llvm::Value *key,
                     const SubLimitType &sublimits, llvm::Type *slotType,
                     const llvm::ValueToValueMapTy &available) {
    return {nullptr, nullptr};
  }

  /// Perform the final load from the cache, applying requisite invariant
  /// group and alignment
  llvm::Value *loadFromCachePointer(llvm::Type *T, llvm::IRBuilder<> &BuilderM,
                                    llvm::Value *cptr, llvm::Value *cache);

public:
  /// Create a cache of Type T at the given LimitContext. If allocateInternal is
  /// set this will allocate the requesite memory. If extraSize is set,
  /// allocations will be a factor of extraSize larger. A pass that fills the
  /// cache from a tape passes tapeField if the augmented pass stored it as a
  /// field of a packed cache group (see PackedTapeField).
  llvm::AllocaInst *
  createCacheForScope(LimitContext ctx, llvm::Type *T, llvm::StringRef name,
                      bool shouldFree, bool allocateInternal = true,
                      llvm::Value *extraSize = nullptr,
                      const PackedTapeField *tapeField = nullptr);

  /// High-level utility to "unwrap" an instruction at a new location specified
  /// by BuilderM. Depending on the mode, it will either just unwrap this
  /// instruction, all of its instructions operands, and optionally lookup
  /// values when it is not legal to unwrap. If a value cannot be unwrap'd at a
  /// given location, this will null. This high-level utility should be
  /// implemented based off the low-level caching infrastructure provided in
  /// this class.
  virtual llvm::Value *
  unwrapM(llvm::Value *const val, llvm::IRBuilder<> &BuilderM,
          const llvm::ValueToValueMapTy &available, UnwrapMode mode,
          llvm::BasicBlock *scope = nullptr, bool permitCache = true) = 0;

  /// High-level utility to get the value an instruction at a new location
  /// specified by BuilderM. Unlike unwrap, this function can never fail --
  /// falling back to creating a cache if necessary. This function is
  /// prepopulated with a set of values that are already known to be available
  /// and may contain optimizations for getting the value in more efficient ways
  /// (e.g. unwrap'ing when legal, looking up equivalent values, etc). This
  /// high-level utility should be implemented based off the low-level caching
  /// infrastructure provided in this class.
  virtual llvm::Value *
  lookupM(llvm::Value *val, llvm::IRBuilder<> &BuilderM,
          const llvm::ValueToValueMapTy &incoming_availalble =
              llvm::ValueToValueMapTy(),
          bool tryLegalityCheck = true, llvm::BasicBlock *scope = nullptr) = 0;

  virtual bool assumeDynamicLoopOfSizeOne(llvm::Loop *L) const = 0;

  /// Whether this pass reads the values an augmented primal cached (the reverse
  /// or forward pass of a split derivative) instead of computing them. It keeps
  /// only the primal values it needs and the tape does not hold, so it must not
  /// ask for others later: they may be gone, and reading them again may read
  /// memory that the program has changed or released since.
  virtual bool readsTape() const = 0;

  /// If an allocation is requested to be freed, this subclass will be called to
  /// chose how and where to free it. It is by default not implemented, falling
  /// back to an error. Subclasses who want to free memory should implement this
  /// function.
  virtual llvm::CallInst *
  freeCache(llvm::BasicBlock *forwardPreheader, const SubLimitType &antimap,
            int i, llvm::AllocaInst *alloc, llvm::Type *myType,
            llvm::ConstantInt *byteSizeOfType, llvm::Value *storeInto,
            llvm::MDNode *InvariantMD, llvm::Type *packedType = nullptr,
            llvm::ArrayRef<llvm::AllocaInst *> localBuffers = {}) {
    assert(0 && "freeing cache not handled in this scenario");
    llvm_unreachable("freeing cache not handled in this scenario");
  }

  /// Given an allocation defined at a particular ctx, store the value val
  /// in the cache at the location defined in the given builder
  void storeInstructionInCache(LimitContext ctx, llvm::IRBuilder<> &BuilderM,
                               llvm::Value *val, llvm::AllocaInst *cache,
                               llvm::MDNode *TBAA = nullptr);

  /// Given an allocation defined at a particular ctx, store the instruction
  /// in the cache right after the instruction is executed
  void storeInstructionInCache(LimitContext ctx, llvm::Instruction *inst,
                               llvm::AllocaInst *cache,
                               llvm::MDNode *TBAA = nullptr);

  /// Given an allocation specified by the LimitContext ctx and cache, compute a
  /// pointer that can hold the underlying type being cached. This value should
  /// be computed at BuilderM. Optionally, instructions needed to generate this
  /// pointer can be stored in scopeInstructions
  llvm::Value *getCachePointer(llvm::Type *T, bool inForwardPass,
                               llvm::IRBuilder<> &BuilderM, LimitContext ctx,
                               llvm::Value *cache, bool storeInInstructionsMap,
                               const llvm::ValueToValueMapTy &available,
                               llvm::Value *extraSize,
                               llvm::Type **storageType = nullptr,
                               llvm::Value **bitIndex = nullptr);

  /// Given an allocation specified by the LimitContext ctx and cache, lookup
  /// the underlying cached value.
  llvm::Value *lookupValueFromCache(llvm::Type *T, bool inForwardPass,
                                    llvm::IRBuilder<> &BuilderM,
                                    LimitContext ctx, llvm::Value *cache,
                                    bool isi1,
                                    const llvm::ValueToValueMapTy &available,
                                    llvm::Value *extraSize = nullptr,
                                    llvm::Value *extraOffset = nullptr);

protected:
  /// The loads from a cache, each mapped to true. An entry goes when its load
  /// is deleted, so a load created later at the same address is not taken for
  /// one (with a set of plain pointers that depended on the heap layout), and
  /// it stays with its load when the load is replaced, as a pointer would.
  llvm::ValueMap<const llvm::Value *, bool, ForgetDeletedValuesConfig>
      CacheLookups;
};

// Create a new canonical induction variable of Type Ty for Loop L
// Return the variable and the increment instruction
std::pair<llvm::PHINode *, llvm::Instruction *>
InsertNewCanonicalIV(llvm::Loop *L, llvm::Type *Ty,
                     const llvm::Twine &Name = "iv");

// Attempt to rewrite all phinode's in the loop in terms of the
// induction variable
void RemoveRedundantIVs(
    llvm::Loop *L, llvm::PHINode *CanonicalIV, llvm::Instruction *Increment,
    MustExitScalarEvolution &SE,
    llvm::function_ref<void(llvm::Instruction *, llvm::Value *)> replacer,
    llvm::function_ref<void(llvm::Instruction *)> eraser);
#endif
