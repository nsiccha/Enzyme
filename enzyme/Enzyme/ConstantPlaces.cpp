//===- ConstantPlaces.cpp - Memory that only holds constant-argument data -===//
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
// Static activity is decided per argument at a call. A function that keeps an
// enzyme_const pointer in a slot and passes the slot on by reference, beside
// slots that hold active pointers, hands its callee one pointer through which
// both are reached: the closure of a C++ lambda that captures by reference, or
// a context struct. The callee must treat everything loaded through it as
// active, and the only derivative storage Enzyme has for the constant pointer
// is the constant data itself, so the reverse pass would add derivatives into
// that data.
//
// This file proves, before differentiation, which slots only ever receive
// pointers derived from constant arguments. It runs a field-sensitive
// points-to and escape analysis over the memory that the functions reachable
// from the differentiated function allocate themselves. A slot qualifies when
// every store into it is visible and stores constant data, and every read of
// it is visible. Loads from such slots are marked inactive, which is exactly
// what static activity analysis could not see across the call, and pointer
// stores into them are marked so that no derivative pointer is asked for.
//
// The marks describe one differentiation request, so they are placed on
// copies of the functions concerned, never on the functions themselves.
//
// The same holds within one function for a pointer chosen at run time between
// constant and other data (c ? x : past, or c ? x : table with a constant
// global). Its derivative pointer would have to be the constant data itself
// where that side is chosen. In the copies, a read through such a pointer
// becomes a branch that reads the constant data or the other data, each through
// a pointer that is never the other (MergeSplitter).
//
//===----------------------------------------------------------------------===//

#include "ConstantPlaces.h"

#include "BatchedRules.h"
#include "LibraryFuncs.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/TypeBasedAliasAnalysis.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Transforms/Utils/Cloning.h"

#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <unordered_map>
#include <vector>

using namespace llvm;

namespace {

/// The most slots one pointer is followed to before the slots in each
/// allocation are merged into one strided location (widen).
constexpr unsigned MaxPlaces = 8;

/// The most allocations one pointer is followed to. A pointer that may refer
/// to more is treated as unknown, and what it referred to as escaped. The head
/// of a list that links blocks allocated in many places, such as the owner
/// list of a context, refers to each of them.
constexpr unsigned MaxObjects = 1024;

/// The most passes over the reachable functions, and over the slots when
/// proving them, before giving up.
constexpr unsigned MaxRounds = 64;

/// The most pointer slots, other accesses and copies recorded for one
/// allocation before it is treated as escaped. With MaxPlaces, MaxObjects
/// and MaxRounds this keeps the analysis linear in the size of the reachable
/// functions.
constexpr size_t MaxAccesses = 128;

/// The most times the functions are followed again after reads through merged
/// pointers were split. A pointer read through a merged one is merged in turn,
/// so each round reaches one load further.
constexpr unsigned MaxSplits = 8;

/// The most merged pointers one call may read through for it to be split.
/// Each one doubles the number of its copies.
constexpr size_t MaxMergedArguments = 3;

/// Length of a memory transfer whose length is not a constant.
constexpr uint64_t UnknownLength = std::numeric_limits<uint64_t>::max();

/// A fixed byte offset, or all offsets First + k * Stride for k >= 0.
/// A strided location summarizes a dynamically indexed field without merging
/// it with adjacent fields or a header before the array.
struct Location {
  int64_t First;
  uint64_t Stride = 0;
  bool Unbounded = false;

  Location(int64_t First = 0, uint64_t Stride = 0, bool Unbounded = false)
      : First(First), Stride(Stride), Unbounded(Unbounded) {}
  static Location any(int64_t Residue = 0, uint64_t Step = 1) {
    // Wrapping pointer arithmetic preserves only the power-of-two factor of
    // a stride, since the modulus is a power of two as well.
    Step = Step ? Step & -Step : 1;
    return {(int64_t)(uint64_t(Residue) % Step), Step, true};
  }
  bool operator==(const Location &O) const {
    return First == O.First && Stride == O.Stride && Unbounded == O.Unbounded;
  }
  bool operator!=(const Location &O) const { return !(*this == O); }
  bool operator<(const Location &O) const {
    return std::tie(First, Stride, Unbounded) <
           std::tie(O.First, O.Stride, O.Unbounded);
  }
  bool operator<=(const Location &O) const { return !(O < *this); }
  bool operator>(const Location &O) const { return O < *this; }
  Location operator+(int64_t N) const {
    if (Unbounded)
      return any(uint64_t(First) + uint64_t(N), Stride);
    __int128 Sum = (__int128)First + N;
    if (Sum < INT64_MIN || Sum > INT64_MAX)
      return any();
    return {(int64_t)Sum, Stride};
  }
  int64_t operator-(const Location &O) const {
    assert(!Stride && !O.Stride);
    return First - O.First;
  }

  bool contains(Location O) const {
    if (!Stride)
      return *this == O;
    return (Unbounded || (!O.Unbounded && O.First >= First)) &&
           O.Stride % Stride == 0 &&
           ((__int128)O.First - First) % Stride == 0;
  }
};

/// A location in an allocation the analysis follows.
struct Place {
  unsigned Object;
  Location Offset;

  bool operator==(const Place &O) const {
    return Object == O.Object && Offset == O.Offset;
  }
  bool operator<(const Place &O) const {
    return Object != O.Object ? Object < O.Object : Offset < O.Offset;
  }
};

/// What a pointer may refer to.
struct PointsTo {
  /// Data of an enzyme_const argument, or a pointer read out of such data.
  bool Const = false;
  /// Anything the analysis does not follow.
  bool Unknown = false;
  /// Something Unknown that is not the data of a constant global.
  bool Elsewhere = false;
  /// More than MaxObjects allocations were merged; Places is no longer
  /// extended.
  bool Overflowed = false;
  /// Slots of followed allocations, sorted.
  SmallVector<Place, 2> Places;

  bool onlyPlaces() const { return !Const && !Unknown && !Places.empty(); }
  void setUnknown() { Unknown = Elsewhere = true; }
};

/// A range of bytes of an allocation.
struct Range {
  Location Offset;
  uint64_t Size;
  const MDNode *Tag = nullptr;

  bool operator<(const Range &O) const {
    if (Offset != O.Offset)
      return Offset < O.Offset;
    if (Size != O.Size)
      return Size < O.Size;
    return std::less<const MDNode *>()(Tag, O.Tag);
  }
  bool overlaps(Location Start, uint64_t Length) const {
    // Use wide arithmetic for interval ends and differences, including ranges
    // whose length is unknown. A strided range has no finite upper bound.
    if (!Offset.Stride && Size != UnknownLength && !Start.Unbounded &&
        (__int128)Offset.First + Size <= Start.First)
      return false;
    if (!Start.Stride && Length != UnknownLength && !Offset.Unbounded &&
        (__int128)Start.First + Length <= Offset.First)
      return false;
    if (!Size || !Length)
      return false;
    uint64_t Step = std::gcd(Offset.Stride, Start.Stride);
    if (!Step || Size == UnknownLength || Length == UnknownLength)
      return true;
    __int128 Delta = ((__int128)Start.First - Offset.First) % Step;
    if (Delta < 0)
      Delta += Step;
    return Delta < Size || Step - Delta < Length;
  }
  /// Whether all accesses start at the same pointer-sized field when they
  /// overlap, rather than at partially overlapping bytes.
  bool aligned(Location Start) const {
    uint64_t Step = std::gcd(Offset.Stride, Start.Stride);
    if (!Step)
      return Offset == Start;
    return Step >= Size &&
           ((__int128)Start.First - Offset.First) % Step == 0;
  }
  bool covers(Location Start, uint64_t Length) const {
    if (Offset.Stride)
      return Size >= Length && Offset.contains(Start);
    return Offset.First <= Start.First &&
           (Size == UnknownLength ||
            (!Start.Stride && Length != UnknownLength &&
             (__int128)Start.First + Length <= (__int128)Offset.First + Size));
  }
};

/// Bytes of one followed allocation copied into another.
struct Copy {
  unsigned Target;
  Location TargetOffset;
  Location SourceOffset;
  uint64_t Length;

  bool operator<(const Copy &O) const {
    if (Target != O.Target)
      return Target < O.Target;
    if (TargetOffset != O.TargetOffset)
      return TargetOffset < O.TargetOffset;
    if (SourceOffset != O.SourceOffset)
      return SourceOffset < O.SourceOffset;
    return Length < O.Length;
  }
};

/// An allocation made by a reachable function: an alloca or a call to an
/// allocation function.
struct Object {
  Instruction *Allocation;
  /// Its address reached memory or code the analysis does not follow, so
  /// its contents may be read and written unseen.
  bool Escaped = false;
  /// Something other than plain integers and followed pointers was written:
  /// floating point data, an integer that may carry the bits of a pointer,
  /// or data whose kind is not known.
  bool HoldsOther = false;
  /// What pointer stores put at each offset.
  std::map<Location, PointsTo> Pointers;
  /// Offsets pointers are loaded from.
  std::set<Location> PointerReads;
  /// Every access tag at a pointer location. A missing tag, including a
  /// pointer copied as bytes, permits aliasing with every other access.
  std::map<Location, std::set<const MDNode *>> PointerTags;
  /// Writes of anything but a followed pointer: stores of other types, and
  /// bytes set or copied in from memory that is not followed. A pointer read
  /// back from such bytes may be any pointer.
  std::set<Range> OtherWrites;
  /// Bytes copied in from data of a constant argument. A pointer read back
  /// from them refers to constant data.
  std::set<Range> ConstCopies;
  /// Loads of anything but a pointer.
  std::set<Range> OtherReads;
  /// Copies of this allocation's bytes into other followed allocations.
  std::set<Copy> CopiesOut;
  /// Followed allocations whose bytes were copied into this one, and the
  /// bytes they were copied over.
  std::set<unsigned> CopiedFrom;
  std::set<Range> CopiedOver;
  /// Set by prove(): this allocation only ever holds integers and pointers
  /// to constant data.
  bool Constant = false;
  /// Pointers a custom rule stores into the shadow of this allocation,
  /// through the shadow argument Enzyme passes it (followRule).
  PointsTo ShadowHeld;
  /// Its shadow may be read as anything but floating point data: by the
  /// derivative of a load or copy from it in differentiated code.
  bool ShadowRead = false;
};

static bool fixedStoreSize(const DataLayout &DL, Type *T, uint64_t &Size) {
  if (!T->isSized())
    return false;
  auto TS = DL.getTypeStoreSize(T);
  if (TS.isScalable())
    return false;
#if LLVM_VERSION_MAJOR >= 16
  Size = TS.getFixedValue();
#else
  Size = TS.getFixedSize();
#endif
  return true;
}

/// A differentiation request takes the primal's address, but does not add an
/// unseen caller to a copy specialized for a different request. Requests inside
/// the analyzed body are rejected by visitCall; requests elsewhere keep calling
/// the original function. A constant that nothing uses takes no address at run
/// time: the initializer of a registration global that preserve-nvvm erased,
/// such as __enzyme_register_gradient, stays in the context and among the
/// function's uses. All other address escapes remain conservative.
static bool hasNonDerivativeAddressUse(const Function &F) {
  SmallVector<const Value *, 8> Todo{&F};
  SmallPtrSet<const Value *, 8> Seen;
  while (!Todo.empty()) {
    const Value *V = Todo.pop_back_val();
    if (!Seen.insert(V).second)
      continue;
    for (const Use &U : V->uses()) {
      const User *User = U.getUser();
      if (auto *C = dyn_cast<Constant>(User))
        if (!isa<GlobalValue>(C) && !C->isConstantUsed())
          continue;
      if (auto *CE = dyn_cast<ConstantExpr>(User)) {
        if (CE->getOpcode() == Instruction::BitCast ||
            CE->getOpcode() == Instruction::AddrSpaceCast) {
          Todo.push_back(CE);
          continue;
        }
      }
      if (isa<BlockAddress>(User))
        continue;
      if (auto *CB = dyn_cast<CallBase>(User)) {
        if (CB->isCallee(&U))
          continue;
        if (isa<CallInst>(CB) && CB->isArgOperand(&U) &&
            CB->getArgOperandNo(&U) == 0) {
          if (auto *Called = dyn_cast<Function>(
                  CB->getCalledOperand()->stripPointerCasts())) {
            StringRef Name = Called->getName();
            if (Name.contains("__enzyme_autodiff") ||
                Name.contains("__enzyme_fwddiff") ||
                Name.contains("__enzyme_error_estimate") ||
                Name.contains("__enzyme_fwdsplit") ||
                Name.contains("__enzyme_augmentfwd") ||
                Name.contains("__enzyme_augmentsize") ||
                Name.contains("__enzyme_reverse"))
              continue;
          }
        }
      }
      return true;
    }
  }
  return false;
}

/// The pointers of one function that may refer to constant data or to other
/// data, depending on a choice made in that function, and the reads through
/// them.
struct MergedPointers {
  /// The merges of constant and other pointers, and what is computed from them.
  SmallPtrSet<const Value *, 16> Merged;
  /// The operands of Merged that only refer to constant data, or to nothing.
  SmallPtrSet<const Value *, 16> Constant;
  /// The operands that only read through a pointer in Merged.
  MapVector<Instruction *, SmallVector<unsigned, 1>> Reads;
};

class ConstantPlaceAnalysis {
  Function &Root;
  const DataLayout &DL;
  function_ref<const TargetLibraryInfo &(Function &)> GetTLI;

  /// The functions reachable from Root through direct calls, in the order
  /// they were found.
  SmallVector<Function *, 16> Functions;
  SmallPtrSet<Function *, 16> Reachable;

  std::vector<Object> Objects;
  DenseMap<const Instruction *, unsigned> ObjectOf;

  /// Node based, so that references stay valid while values are added.
  std::unordered_map<const Value *, PointsTo> Values;
  std::unordered_map<const Function *, PointsTo> Returns;
  /// Pointer-valued leaves carried by SSA structs and arrays, by byte offset.
  /// Values holds the unknown part of an aggregate; leaves never make an
  /// unknown aggregate precise again.
  std::unordered_map<const Value *, std::map<uint64_t, PointsTo>> Aggregates;

  /// Integer arguments, and functions returning integers, that may carry the
  /// bits of a pointer (mayCarryPointer).
  SmallPtrSet<const Argument *, 8> CarryingFormals;
  SmallPtrSet<const Function *, 8> CarryingReturns;

  /// The bodies run for a call that Enzyme serves by a custom rule: the
  /// called function, its augmented forward pass and its reverse pass
  /// (followRule). What they return reaches code that is not seen.
  SmallPtrSet<const Function *, 8> RuleBodies;
  /// Augmented forward passes whose result is only the tape that Enzyme
  /// passes to the reverse pass (followRule).
  SmallPtrSet<const Function *, 8> TapeAugments;
  /// Stores through a shadow argument of a custom rule, with the allocations
  /// whose shadow they write; Unknown when the address may be derived from
  /// anything else (followRule).
  DenseMap<const StoreInst *, PointsTo> ShadowStores;
  /// The functions Enzyme differentiates (differentiated()), as of the start
  /// of the current pass over the reachable functions.
  SmallPtrSet<Function *, 16> Differentiated;

  struct Ranges {
    DominatorTree DT;
    LoopInfo LI;
    AssumptionCache AC;
    ScalarEvolution SE;
    Ranges(Function &F, const TargetLibraryInfo &TLI)
        : DT(F), LI(DT), AC(F),
          SE(F, const_cast<TargetLibraryInfo &>(TLI), AC, DT, LI) {}
  };
  DenseMap<Function *, std::unique_ptr<Ranges>> IndexRanges;

  bool Changed = false;
  /// Functions that request a derivative. In differentiated code
  /// (differentiated()) such a request is rewritten by the pass that called
  /// us, in an order this analysis does not know, so nothing is followed.
  SmallPtrSet<const Function *, 4> Requesting;
  /// Functions that write data other than integers through a pointer that may
  /// refer to constant data. Such a write in differentiated code is not
  /// differentiated under enzyme_const, so nothing is marked rather than hide
  /// it.
  SmallPtrSet<const Function *, 4> ConstantWriters;

  // A fixed-size transfer at a variable index reads and writes corresponding
  // pointer-sized slots. Both ends must agree on whether a shadow is needed.
  std::set<std::pair<Place, Place>> IndexedCopies;
  std::map<Place, bool> Proven;
  /// Set by run(): nothing is written through a pointer to constant data that
  /// marking it, or splitting a merge with it, could hide (ConstantWriters).
  bool MayMark = false;
  /// Allocations that lead to memory which a pointer to constant data is read
  /// back from by a load that is not proven (findReadBack).
  std::set<unsigned> ReadBack;

public:
  ConstantPlaceAnalysis(
      Function &Root,
      function_ref<const TargetLibraryInfo &(Function &)> GetTLI)
      : Root(Root), DL(Root.getParent()->getDataLayout()), GetTLI(GetTLI) {}

  /// Whether the functions were followed; \p Prove also finds the slots.
  bool run(ArrayRef<DIFFE_TYPE> ArgActivity, bool Prove) {
    reach(Root);
    for (Argument &Arg : Root.args()) {
      if (!Arg.getType()->isPointerTy()) {
        if (Arg.getType()->isAggregateType())
          unknownFormal(Arg);
        continue;
      }
      PointsTo &P = Values[&Arg];
      if (Arg.getArgNo() < ArgActivity.size() &&
          ArgActivity[Arg.getArgNo()] == DIFFE_TYPE::CONSTANT)
        P.Const = true;
      else
        P.setUnknown();
    }

    for (unsigned Round = 0;; ++Round) {
      if (Round == MaxRounds)
        return false;
      Changed = false;
      // A function reached in this pass makes another one.
      Differentiated = differentiated();
      // Functions grows while it is walked.
      for (size_t i = 0; i < Functions.size(); ++i)
        for (Instruction &I : instructions(*Functions[i]))
          visit(I);
      escapeCrowded();
      copyContents();
      escapeContents();
      if (!Changed)
        break;
    }
    bool ConstantWritten = false;
    for (Function *F : differentiated()) {
      if (Requesting.count(F))
        return false;
      ConstantWritten |= ConstantWriters.count(F) != 0;
    }
    MayMark = Prove && !ConstantWritten;
    if (MayMark)
      prove();
    return true;
  }

  ArrayRef<Function *> functions() const { return Functions; }

  /// The followed functions whose bodies Enzyme differentiates: those reached
  /// from Root through calls followed into the callee. The bodies of a custom
  /// rule, and what only they call, run as written, so nothing in them is
  /// marked or copied.
  SmallPtrSet<Function *, 16> differentiated() {
    SmallPtrSet<Function *, 16> Seen{&Root};
    SmallVector<Function *, 16> Todo{&Root};
    while (!Todo.empty())
      for (Instruction &I : instructions(*Todo.pop_back_val())) {
        auto *CB = dyn_cast<CallBase>(&I);
        if (!CB || isa<IntrinsicInst>(CB) || CB->hasOperandBundles())
          continue;
        auto *Callee =
            dyn_cast<Function>(CB->getCalledOperand()->stripPointerCasts());
        if (Callee && Reachable.count(Callee) && followed(*CB, Callee) &&
            Seen.insert(Callee).second)
          Todo.push_back(Callee);
      }
    return Seen;
  }

  /// Whether \p Arg may refer to data of a constant argument of Root.
  bool constantData(const Argument &Arg) {
    return Arg.getType()->isPointerTy() && get(&Arg).Const;
  }

  /// Whether \p I, a load or call, may read a pointer to data of a constant
  /// argument back out of followed memory, or return one. Nothing in the code
  /// around \p I shows that such a pointer comes from the argument.
  bool recoversConstantData(const Instruction &I) {
    if (auto *LI = dyn_cast<LoadInst>(&I))
      return LI->getType()->isPointerTy() && get(LI).Const &&
             !get(LI->getPointerOperand()).Places.empty();
    if (!isa<CallBase>(I) || isa<IntrinsicInst>(I))
      return false;
    if (get(&I).Const)
      return true;
    auto Found = Aggregates.find(&I);
    return Found != Aggregates.end() &&
           llvm::any_of(Found->second,
                        [](const auto &Field) { return Field.second.Const; });
  }

  /// Find the allocations that hold a pointer to constant data which code in
  /// \p Differentiated reads back, though not only such pointers, and those
  /// such an allocation can be reached from. Where the address of one stands
  /// in for a derivative pointer, the constant data does as well.
  void findReadBack(ArrayRef<Function *> Differentiated) {
    for (Function *F : Differentiated)
      for (Instruction &I : instructions(*F))
        if (auto *LI = dyn_cast<LoadInst>(&I))
          if (recoversConstantData(I) && !provenPlaces(LI->getPointerOperand()))
            for (Place Pl : get(LI->getPointerOperand()).Places)
              ReadBack.insert(Pl.Object);
    for (bool Grown = !ReadBack.empty(); Grown;) {
      Grown = false;
      for (unsigned i = 0; i < Objects.size(); ++i) {
        const Object &O = Objects[i];
        if (ReadBack.count(i))
          for (unsigned From : O.CopiedFrom)
            Grown |= ReadBack.insert(From).second;
        else if (llvm::any_of(O.Pointers, [&](const auto &Field) {
                   return inReadBack(Field.second);
                 }))
          Grown |= ReadBack.insert(i).second;
      }
    }
  }

  /// Whether \p I keeps, or chooses between, addresses of which one leads to a
  /// pointer to constant data that is read back (findReadBack).
  bool movesReadBack(const Instruction &I) {
    auto Leads = [&](const Value *V) {
      return V->getType()->isPointerTy() && inReadBack(get(V));
    };
    if (ReadBack.empty())
      return false;
    if (auto *SI = dyn_cast<StoreInst>(&I))
      return Leads(SI->getValueOperand());
    if (auto *MT = dyn_cast<MemTransferInst>(&I))
      return Leads(MT->getRawSource());
    return (isa<PHINode>(I) || isa<SelectInst>(I) || isa<InsertValueInst>(I) ||
            isa<ReturnInst>(I)) &&
           llvm::any_of(I.operands(), [&](const Use &U) { return Leads(U); });
  }

  /// Find the pointers in \p F that are chosen at run time between constant
  /// and other data, and the reads through them. With \p Slots, find those
  /// chosen between slots that lead to constant data only and slots that lead
  /// to other data instead, and the pointers read through them.
  void findMerges(Function &F, bool Slots, MergedPointers &M) {
    if (!MayMark)
      return;
    auto ConstantSide = [&](const Value *V) {
      return Slots ? constantSlots(V) : constantSide(V);
    };
    SmallVector<Instruction *, 8> Todo;
    for (Instruction &I : instructions(F)) {
      if (!I.getType()->isPointerTy() ||
          (!isa<PHINode>(I) && !isa<SelectInst>(I)))
        continue;
      bool AnyConstant = false, AnyOther = false;
      for (const Use &Arm : mergedOperands(I)) {
        // Null, or a pointer of which nothing is known to be data.
        const PointsTo &P = get(Arm);
        if (!P.Const && !P.Unknown && P.Places.empty())
          continue;
        (ConstantSide(Arm) ? AnyConstant : AnyOther) = true;
      }
      if (AnyConstant && AnyOther && M.Merged.insert(&I).second)
        Todo.push_back(&I);
    }
    while (!Todo.empty()) {
      Instruction *V = Todo.pop_back_val();
      for (Use &U : V->uses()) {
        auto *I = dyn_cast<Instruction>(U.getUser());
        if (!I)
          continue;
        bool Derived =
            I->getType()->isPointerTy() &&
            ((isa<GetElementPtrInst>(I) && U.getOperandNo() == 0) ||
             isa<BitCastInst>(I) || isa<AddrSpaceCastInst>(I) ||
             isa<FreezeInst>(I) || isa<PHINode>(I) || isa<SelectInst>(I));
        if (Derived) {
          if (M.Merged.insert(I).second)
            Todo.push_back(I);
        } else if (onlyReads(*I, U) &&
                   (!Slots || !isa<LoadInst>(I) || loadsMerged(*I))) {
          M.Reads[I].push_back(U.getOperandNo());
        }
      }
    }
    M.Reads.remove_if([](const auto &Read) {
      return Read.second.size() > MaxMergedArguments;
    });
    for (const Value *V : M.Merged)
      for (const Use &Op : mergedOperands(*cast<Instruction>(V)))
        if (!M.Merged.count(Op) && ConstantSide(Op))
          M.Constant.insert(Op);
  }

  /// Whether \p MT copies data of a constant argument into followed memory
  /// whose every pointer read back, there or from a copy of those bytes,
  /// reads a proven slot. Its shadow then needs none of those pointers.
  bool provenCopy(const MemTransferInst &MT) {
    auto *Length = dyn_cast<ConstantInt>(MT.getLength());
    if (MT.isVolatile() || !Length)
      return false;
    const PointsTo &Source = get(MT.getRawSource());
    const PointsTo &Target = get(MT.getRawDest());
    if (!Source.Const || Source.Unknown || !Source.Places.empty() ||
        Target.Const || Target.Unknown || Target.Overflowed ||
        Target.Places.empty())
      return false;
    std::set<std::tuple<unsigned, Location, uint64_t>> Seen;
    for (Place To : Target.Places)
      if (!readsProven(To.Object, To.Offset, Length->getZExtValue(), Seen))
        return false;
    return true;
  }

  /// Whether every slot \p Ptr may refer to is proven to hold constant data.
  bool provenPlaces(const Value *Ptr) {
    const PointsTo &P = get(Ptr);
    if (!P.onlyPlaces() || P.Overflowed)
      return false;
    for (Place Pl : P.Places)
      if (!proven(Pl))
        return false;
    return true;
  }

private:
  /// The operands of \p I, a merge or an address computation, that its pointer
  /// is derived from.
  static iterator_range<User::const_op_iterator>
  mergedOperands(const Instruction &I) {
    if (isa<PHINode>(I))
      return I.operands();
    if (isa<SelectInst>(I))
      return make_range(I.op_begin() + 1, I.op_end());
    return make_range(I.op_begin(), I.op_begin() + 1);
  }

  /// Whether \p V only refers to data of a constant argument, to a constant
  /// global, or to nothing.
  bool constantSide(const Value *V) {
    const PointsTo &P = get(V);
    return !P.Elsewhere && P.Places.empty();
  }

  bool inReadBack(const PointsTo &P) const {
    return llvm::any_of(P.Places,
                        [&](Place Pl) { return ReadBack.count(Pl.Object); });
  }

  /// Whether \p V only refers to slots of followed allocations from which no
  /// pointers but those to constant data or constant globals are reached, and
  /// one is.
  bool constantSlots(const Value *V) {
    const PointsTo &P = get(V);
    if (!P.onlyPlaces())
      return false;
    bool AnyConstant = false;
    std::set<unsigned> Seen;
    SmallVector<unsigned, 4> Todo;
    auto Follow = [&](const PointsTo &To) {
      AnyConstant |= To.Const || To.Unknown;
      for (Place Pl : To.Places)
        if (Seen.insert(Pl.Object).second)
          Todo.push_back(Pl.Object);
      return !To.Elsewhere;
    };
    Follow(P);
    while (!Todo.empty()) {
      const Object &O = Objects[Todo.pop_back_val()];
      if (O.Escaped)
        return false;
      AnyConstant |= !O.ConstCopies.empty();
      for (const auto &Field : O.Pointers)
        if (!Follow(Field.second))
          return false;
    }
    return AnyConstant;
  }

  /// Whether \p I loads a pointer that may refer to anything but followed
  /// allocations.
  bool loadsMerged(const Instruction &I) {
    auto *LI = dyn_cast<LoadInst>(&I);
    if (!LI || !LI->isSimple() || !LI->getType()->isPointerTy())
      return false;
    return get(LI).Const || get(LI).Unknown;
  }

  /// Whether \p I does nothing with its pointer operand \p U but read
  /// through it, so that \p I may be repeated for each pointer that \p U
  /// merges.
  bool onlyReads(const Instruction &I, const Use &U) {
    Type *T = I.getType();
    bool NoPointer =
        T->isVoidTy() || T->isFPOrFPVectorTy() || T->isIntOrIntVectorTy();
    if (auto *LI = dyn_cast<LoadInst>(&I))
      return LI->isSimple() && (NoPointer || T->isPointerTy());
    if (!NoPointer)
      return false;
    if (auto *MT = dyn_cast<MemTransferInst>(&I))
      return &U == &MT->getRawSourceUse() && !MT->isVolatile();
    auto *CI = dyn_cast<CallInst>(&I);
    if (!CI || isa<IntrinsicInst>(CI) || !CI->isArgOperand(&U))
      return false;
    auto *Callee =
        dyn_cast<Function>(CI->getCalledOperand()->stripPointerCasts());
    unsigned Arg = CI->getArgOperandNo(&U);
    return Callee && !Callee->getName().contains("__enzyme_") &&
           !CI->hasOperandBundles() && !CI->isMustTailCall() &&
           !CI->isConvergent() && !CI->cannotDuplicate() &&
           !CI->isByValArgument(Arg) && CI->onlyReadsMemory(Arg) &&
           CI->doesNotCapture(Arg);
  }

  void reach(Function &F) {
    if (!Reachable.insert(&F).second)
      return;
    Functions.push_back(&F);
    Changed = true;
    // A function whose address is taken can be called with arguments that are
    // not seen here. Root's address is taken by the differentiation request
    // itself, and its arguments are given by that request.
    if (&F != &Root && hasNonDerivativeAddressUse(F))
      for (Argument &Arg : F.args()) {
        unknownFormal(Arg);
      }
  }

  /// Whether a call to \p F is followed into its body.
  bool followed(const CallBase &CB, Function *F) {
    // A function with a custom derivative is not differentiated through its
    // body (followRule), and one marked inactive is not differentiated at all.
    if (!F || hasCustomRuleMetadata(F) || F->hasFnAttribute("enzyme_inactive"))
      return false;
    return knownBody(CB, *F);
  }

  /// Whether the call runs the body of \p F with the call's own arguments.
  bool knownBody(const CallBase &CB, Function &F) {
    if (F.isDeclaration() || F.isVarArg() || F.arg_size() != CB.arg_size())
      return false;
    if (F.getFunctionType() != CB.getFunctionType())
      return false;
    // A library function Enzyme knows by name is handled by that name, which a
    // copy under another name would no longer have.
    StringRef Name = F.getName();
#if LLVM_VERSION_MAJOR >= 24
    bool IsLibFunc = GetTLI(F).getLibFunc(F) != NotLibFunc;
#else
    LibFunc Known;
    bool IsLibFunc = GetTLI(F).getLibFunc(F, Known);
#endif
    if (IsLibFunc || extractBLAS(Name) || startsWith(Name, "MPI_") ||
        startsWith(Name, "PMPI_") || startsWith(Name, "__kmpc"))
      return false;
    for (Argument &Arg : F.args())
      if (Arg.hasInAllocaAttr() || Arg.hasPreallocatedAttr())
        return false;
    return true;
  }

  /// The function a custom rule of \p F names in \p Kind metadata.
  static Function *ruleFunction(const Function &F, StringRef Kind) {
    auto *MD = dyn_cast_or_null<MDTuple>(F.getMetadata(Kind));
    if (!MD || MD->getNumOperands() != 1)
      return nullptr;
    auto *CMD = dyn_cast_or_null<ConstantAsMetadata>(MD->getOperand(0));
    return CMD ? dyn_cast<Function>(CMD->getValue()->stripPointerCasts())
               : nullptr;
  }

  /// A call to \p F, whose reverse-mode custom rule replaces it, runs the
  /// rule's augmented forward pass and later its reverse pass as written, or
  /// \p F itself if the call is inactive. All three are followed in place of
  /// the call. The rule takes each argument of \p F followed by its shadow,
  /// except an argument of floating-point type, which has none; Enzyme passes
  /// the primal again for the shadow of a constant argument. A shadow that a
  /// rule only reads data through, compares, or stores through is followed as
  /// that argument, which it may be (shadowFollowed); so a slot whose shadow
  /// the rule reads is not proven, since its shadow is never written once it
  /// is. What the call passes for any other shadow escapes. Returns false,
  /// leaving the call unknown, for a rule of another shape.
  bool followRule(CallBase &CB, Function &F) {
    if (F.hasFnAttribute("enzyme_inactive") || !knownBody(CB, F))
      return false;
    // The derivative of a forward-mode rule takes a shadow for floating-point
    // arguments too.
    if (F.getMetadata("enzyme_derivative") ||
        F.getMetadata("enzyme_splitderivative"))
      return false;
    // Nor is a version for several shadows followed.
    if (!ruleWidths(F, "enzyme_augment").empty())
      return false;
    Function *Augment = ruleFunction(F, "enzyme_augment");
    Function *Gradient = ruleFunction(F, "enzyme_gradient");
    if (!Augment || !Gradient)
      return false;

    // Where the rule takes the primal and the shadow of each argument of F,
    // -1 for no shadow.
    SmallVector<std::pair<unsigned, int>, 8> Layout;
    unsigned Params = 0;
    for (Argument &Arg : F.args()) {
      Type *T = Arg.getType();
      if (T->isFPOrFPVectorTy()) {
        Layout.push_back({Params++, -1});
        continue;
      }
      if (!T->isPointerTy() && !T->isIntegerTy())
        return false;
      Layout.push_back({Params, (int)Params + 1});
      Params += 2;
    }
    // The reverse pass takes the differential return and the tape after them.
    for (Function *G : {Augment, Gradient}) {
      if (G->isDeclaration() || G->isVarArg() || G->arg_size() < Params ||
          (G == Augment && G->arg_size() != Params))
        return false;
      for (Argument &Arg : F.args()) {
        auto [Primal, Shadow] = Layout[Arg.getArgNo()];
        if (G->getArg(Primal)->getType() != Arg.getType() ||
            (Shadow >= 0 && G->getArg(Shadow)->getType() != Arg.getType()))
          return false;
      }
    }

    for (Function *G : {&F, Augment, Gradient}) {
      reach(*G);
      if (RuleBodies.insert(G).second)
        Changed = true;
    }
    for (Argument &Arg : F.args())
      pass(CB.getArgOperand(Arg.getArgNo()), Arg);
    SmallVector<bool, 16> IsPrimal(Params, false);
    for (auto &Taken : Layout)
      IsPrimal[Taken.first] = true;
    // A function returning void has no primal or shadow return, so what its
    // augmented forward pass returns is the tape (EnzymeLogic), which Enzyme
    // keeps for the reverse pass and passes it after the arguments. A pointer
    // is passed as it is.
    Argument *Tape = nullptr;
    if (F.getReturnType()->isVoidTy() &&
        Augment->getReturnType()->isPointerTy() &&
        Gradient->arg_size() == Params + 1 &&
        Gradient->getArg(Params)->getType() == Augment->getReturnType()) {
      Tape = Gradient->getArg(Params);
      if (TapeAugments.insert(Augment).second)
        Changed = true;
      PointsTo Kept = Returns[Augment];
      update(Values[Tape], Kept);
    } else {
      PointsTo Kept = Returns[Augment];
      escape(Kept);
    }
    for (Function *G : {Augment, Gradient}) {
      // Which shadows are followed, and the stores through them.
      SmallPtrSet<Argument *, 8> Followed;
      SmallVector<std::pair<SmallVector<StoreInst *, 4>, bool>, 8> Through(
          F.arg_size());
      for (Argument &Arg : F.args()) {
        int Shadow = Layout[Arg.getArgNo()].second;
        if (Shadow >= 0 && Arg.getType()->isPointerTy() &&
            shadowFollowed(*G->getArg(Shadow), Through[Arg.getArgNo()].first,
                           Through[Arg.getArgNo()].second))
          Followed.insert(G->getArg(Shadow));
      }
      // Any other shadow and the differential return are not followed.
      for (Argument &Formal : G->args())
        if (&Formal != Tape && !Followed.count(&Formal) &&
            (Formal.getArgNo() >= Params || !IsPrimal[Formal.getArgNo()]))
          unknownFormal(Formal);
      for (Argument &Arg : F.args()) {
        Value *Actual = CB.getArgOperand(Arg.getArgNo());
        auto [Primal, Shadow] = Layout[Arg.getArgNo()];
        pass(Actual, *G->getArg(Primal));
        if (Shadow < 0 || !Actual->getType()->isPointerTy())
          continue;
        PointsTo Of = get(Actual);
        if (!Followed.count(G->getArg(Shadow))) {
          escape(Of);
          continue;
        }
        // Constant data is not followed: what is written through its shadow,
        // which may be itself, escapes, as through an unknown pointer.
        PointsTo As;
        if (Of.Unknown || Of.Const)
          As.setUnknown();
        As.Places = Of.Places;
        update(Values[G->getArg(Shadow)], As);
        auto &[Stores, Only] = Through[Arg.getArgNo()];
        for (StoreInst *SI : Stores) {
          PointsTo Written = As;
          // An address that may be derived from something else keeps what it
          // stores nowhere known.
          if (!Only)
            Written.setUnknown();
          update(ShadowStores[SI], Written);
        }
      }
    }
    // The primal result comes out of the augmented forward pass.
    if (CB.getType()->isPointerTy() || CB.getType()->isAggregateType())
      setUnknown(CB);
    return true;
  }

  /// Whether the body behind \p Formal, a shadow argument of a custom rule,
  /// only loads values that carry no pointer through the shadow it is passed,
  /// compares it, and stores through it, following it into the functions it
  /// is passed to (a wrapper Enzyme puts in front of a rule passes every
  /// argument on, EnzymeLogic "fixaugment_"). \p Stores receives the stores
  /// through it; \p Only is whether their addresses are only ever derived from
  /// the shadow, as when every call of a function on the way passes it one.
  bool shadowFollowed(Argument &Formal, SmallVectorImpl<StoreInst *> &Stores,
                      bool &Only) {
    const unsigned MaxValues = 64;
    SmallVector<Value *, 8> Todo{&Formal};
    SmallPtrSet<Value *, 16> Derived{&Formal};
    SmallVector<Argument *, 4> Formals{&Formal};
    SmallVector<Value *, 4> Merges;
    auto Derive = [&](Value *V) {
      if (Derived.insert(V).second)
        Todo.push_back(V);
    };
    while (!Todo.empty()) {
      if (Derived.size() > MaxValues)
        return false;
      Value *V = Todo.pop_back_val();
      for (Use &U : V->uses()) {
        auto *I = dyn_cast<Instruction>(U.getUser());
        if (!I)
          return false;
        if (isa<GetElementPtrInst>(I) && U.getOperandNo() == 0) {
          Derive(I);
          continue;
        }
        if (isa<BitCastInst>(I) || isa<AddrSpaceCastInst>(I)) {
          Derive(I);
          continue;
        }
        if (isa<PHINode>(I) || (isa<SelectInst>(I) && U.getOperandNo() != 0)) {
          Merges.push_back(I);
          Derive(I);
          continue;
        }
        if (isa<ICmpInst>(I))
          continue;
        if (auto *PI = dyn_cast<PtrToIntInst>(I))
          if (onlyAddressComparisons(*PI))
            continue;
        if (auto *LI = dyn_cast<LoadInst>(I)) {
          Type *T = LI->getType();
          bool Data = T->isFPOrFPVectorTy() ||
                      (T->isIntegerTy() &&
                       T->getIntegerBitWidth() < DL.getPointerSizeInBits());
          if (!Data || LI->isVolatile() || LI->isAtomic())
            return false;
          continue;
        }
        if (auto *SI = dyn_cast<StoreInst>(I)) {
          if (U.getOperandNo() != SI->getPointerOperandIndex() ||
              SI->isVolatile() || SI->isAtomic())
            return false;
          Stores.push_back(SI);
          continue;
        }
        if (auto *II = dyn_cast<IntrinsicInst>(I)) {
          switch (II->getIntrinsicID()) {
          case Intrinsic::lifetime_start:
          case Intrinsic::lifetime_end:
            continue;
          default:
            return false;
          }
        }
        if (auto *CB = dyn_cast<CallBase>(I)) {
          auto *Callee =
              dyn_cast<Function>(CB->getCalledOperand()->stripPointerCasts());
          if (!CB->isArgOperand(&U) || CB->hasOperandBundles() ||
              !followed(*CB, Callee))
            return false;
          Argument *Next = Callee->getArg(CB->getArgOperandNo(&U));
          Formals.push_back(Next);
          Derive(Next);
          continue;
        }
        return false;
      }
    }
    // An address is only derived from the shadow if what is merged into it
    // is, and if every call that runs passes the shadow to the functions on
    // the way. Code that is not reached does not run, and the derivatives
    // Enzyme made are the callers that pass shadows: the rule's own pass is
    // called by them alone.
    Only = !hasNonDerivativeAddressUse(*Formal.getParent());
    for (const Use &U : Formal.getParent()->uses())
      if (auto *Call = dyn_cast<CallBase>(U.getUser()))
        if (Reachable.count(Call->getFunction()))
          Only = false;
    for (Value *M : Merges) {
      if (auto *Phi = dyn_cast<PHINode>(M)) {
        for (Value *In : Phi->incoming_values())
          Only &= Derived.count(In) != 0;
      } else {
        auto *Sel = cast<SelectInst>(M);
        Only &= Derived.count(Sel->getTrueValue()) &&
                Derived.count(Sel->getFalseValue());
      }
    }
    for (Argument *A : Formals) {
      if (A == &Formal)
        continue;
      Function *Callee = A->getParent();
      if (hasNonDerivativeAddressUse(*Callee))
        Only = false;
      for (const Use &U : Callee->uses()) {
        auto *Call = dyn_cast<CallBase>(U.getUser());
        if (Call && Call->isCallee(&U) &&
            Reachable.count(Call->getFunction()) &&
            !Derived.count(Call->getArgOperand(A->getArgNo())))
          Only = false;
      }
    }
    return true;
  }

  /// \p Actual is passed for \p Formal.
  void pass(Value *Actual, Argument &Formal) {
    if (Formal.getType()->isAggregateType()) {
      copyAggregate(Actual, &Formal);
      return;
    }
    if (!Formal.getType()->isPointerTy()) {
      // Vectors are not followed.
      if (mayCarryPointer(Actual) && CarryingFormals.insert(&Formal).second)
        Changed = true;
      return;
    }
    PointsTo From = get(Actual);
    update(Values[&Formal], From);
  }

  /// \p Formal receives what the analysis does not see.
  void unknownFormal(Argument &Formal) {
    if (Formal.getType()->isAggregateType()) {
      if (!Values[&Formal].Elsewhere) {
        Values[&Formal].setUnknown();
        Changed = true;
      }
    } else if (!Formal.getType()->isPointerTy()) {
      if (CarryingFormals.insert(&Formal).second)
        Changed = true;
    } else if (!Values[&Formal].Elsewhere) {
      Values[&Formal].setUnknown();
      Changed = true;
    }
  }

  const PointsTo &get(const Value *V) {
    static const PointsTo Nothing;
    static const PointsTo Anything = [] {
      PointsTo P;
      P.setUnknown();
      return P;
    }();
    static const PointsTo ConstantGlobal = [] {
      PointsTo P;
      P.Unknown = true;
      return P;
    }();
    if (isa<ConstantPointerNull>(V) || isa<UndefValue>(V) ||
        isa<ConstantAggregateZero>(V))
      return Nothing;
    if (isa<Constant>(V)) {
      auto *G = dyn_cast<GlobalVariable>(getUnderlyingObject(V));
      return G && G->isConstant() ? ConstantGlobal : Anything;
    }
    auto Found = Values.find(V);
    return Found == Values.end() ? Nothing : Found->second;
  }

  /// Copy pointer leaves, optionally extracting a subaggregate or inserting
  /// one at a byte offset. Keeping overwritten leaves is conservative.
  void copyAggregate(const Value *From, const Value *To, uint64_t At = 0,
                     uint64_t Start = 0, uint64_t Size = UnknownLength) {
    PointsTo Unknown = isa<Function>(From) ? Values[From] : get(From);
    update(Values[To], Unknown);
    auto Found = Aggregates.find(From);
    if (Found == Aggregates.end())
      return;
    for (const auto &Field : Found->second)
      if (Field.first >= Start &&
          (Size == UnknownLength || Field.first - Start < Size)) {
        PointsTo P = Field.second;
        update(Aggregates[To][At + Field.first - Start], P);
      }
  }

  void escapeValue(const Value *V) {
    escape(get(V));
    auto Found = Aggregates.find(V);
    if (Found != Aggregates.end())
      for (const auto &Field : Found->second)
        escape(Field.second);
  }

  bool escape(unsigned O) {
    if (Objects[O].Escaped)
      return false;
    Objects[O].Escaped = true;
    Changed = true;
    return true;
  }

  void escape(const PointsTo &P) {
    for (Place Pl : P.Places)
      escape(Pl.Object);
  }

  /// Add \p From to \p Into; whether \p Into grew.
  bool join(PointsTo &Into, const PointsTo &From) {
    bool Grew = false;
    if (From.Const && !Into.Const)
      Into.Const = Grew = true;
    if (From.Unknown && !Into.Unknown)
      Into.Unknown = Grew = true;
    if (From.Elsewhere && !Into.Elsewhere)
      Into.Elsewhere = Grew = true;
    if (From.Overflowed && !Into.Overflowed) {
      Into.Overflowed = Grew = true;
      Into.setUnknown();
    }
    for (Place Pl : From.Places) {
      if (Into.Overflowed) {
        // What the pointer may refer to is no longer listed, so writes
        // through it would go unseen.
        escape(Pl.Object);
        continue;
      }
      // Places are sorted, so those of one allocation are adjacent.
      auto Begin = std::lower_bound(
          Into.Places.begin(), Into.Places.end(), Pl.Object,
          [](const Place &Old, unsigned Object) { return Old.Object < Object; });
      auto End = Begin;
      while (End != Into.Places.end() && End->Object == Pl.Object)
        ++End;
      if (std::any_of(Begin, End, [&](const Place &Old) {
            return Old.Offset.contains(Pl.Offset);
          }))
        continue;
      End = Into.Places.erase(std::remove_if(Begin, End,
                                             [&](const Place &Old) {
                                               return Pl.Offset.contains(
                                                   Old.Offset);
                                             }),
                              End);
      Into.Places.insert(std::lower_bound(Begin, End, Pl), Pl);
      Grew = true;
    }
    if (!Into.Overflowed && Into.Places.size() > MaxPlaces)
      widen(Into.Places);
    if (!Into.Overflowed && Into.Places.size() > MaxObjects) {
      Into.Overflowed = Grew = true;
      Into.setUnknown();
      escape(Into);
    }
    return Grew;
  }

  /// Replace the places in each allocation by one strided location that
  /// contains them all: the lowest offset, stepping by the greatest common
  /// divisor of the strides and of the distances between the offsets. A
  /// pointer advanced through an array in a loop, unrolled or not, otherwise
  /// gains one fixed offset per pass until it is no longer followed.
  static void widen(SmallVectorImpl<Place> &Places) {
    SmallVector<Place, 8> Widened;
    for (size_t Begin = 0; Begin < Places.size();) {
      size_t End = Begin + 1;
      while (End < Places.size() && Places[End].Object == Places[Begin].Object)
        ++End;
      Location Low = Places[Begin].Offset;
      bool Unbounded = false;
      for (size_t i = Begin; i < End; ++i) {
        Unbounded |= Places[i].Offset.Unbounded;
        if (Places[i].Offset.First < Low.First)
          Low = Places[i].Offset;
      }
      uint64_t Step = 0;
      for (size_t i = Begin; i < End; ++i) {
        const Location &L = Places[i].Offset;
        Step = std::gcd(Step, L.Stride);
        Step = std::gcd(Step, (uint64_t)((__int128)L.First - Low.First));
      }
      Location Merged = Unbounded ? Location::any(Low.First, Step)
                                  : Location(Low.First, Step);
      Widened.push_back({Places[Begin].Object, Merged});
      Begin = End;
    }
    Places.assign(Widened.begin(), Widened.end());
  }

  /// Add \p From to a part of the analysis state.
  void update(PointsTo &Into, const PointsTo &From) {
    if (join(Into, From))
      Changed = true;
  }

  unsigned object(Instruction &I) {
    auto Found = ObjectOf.find(&I);
    if (Found != ObjectOf.end())
      return Found->second;
    unsigned Index = Objects.size();
    Objects.emplace_back();
    Objects.back().Allocation = &I;
    ObjectOf[&I] = Index;
    PointsTo Self;
    Self.Places.push_back({Index, 0});
    update(Values[&I], Self);
    return Index;
  }

  void holdsOther(Object &O) {
    if (!O.HoldsOther) {
      O.HoldsOther = true;
      Changed = true;
    }
  }

  /// Whether the value \p V, which is not of pointer type, may carry the bits
  /// of a pointer that is neither null nor a pointer into constant data.
  /// LLVM copies a struct of one pointer as one integer, so an integer can.
  /// Memory behind an inactive pointer must hold no such value: Enzyme takes
  /// everything read through an inactive pointer to be inactive.
  bool mayCarryPointer(const Value *V) {
    SmallPtrSet<const Value *, 8> Seen;
    return mayCarryPointer(V, Seen);
  }

  bool mayCarryPointer(const Value *V, SmallPtrSetImpl<const Value *> &Seen) {
    Type *T = V->getType();
    if (T->isFloatingPointTy())
      return false;
    if (!T->isIntegerTy())
      return true;
    if (T->getIntegerBitWidth() < DL.getPointerSizeInBits())
      return false;
    if (isa<ConstantData>(V))
      return false;
    if (auto *Arg = dyn_cast<Argument>(V))
      return CarryingFormals.count(Arg);
    // A value that depends on itself (a loop counter) adds nothing, and one
    // with a long history is not followed to its end.
    const unsigned MaxValues = 32;
    if (!Seen.insert(V).second)
      return false;
    if (Seen.size() > MaxValues)
      return true;
    if (auto *LI = dyn_cast<LoadInst>(V)) {
      const PointsTo &Ptr = get(LI->getPointerOperand());
      if (Ptr.Unknown)
        return true;
      uint64_t Size;
      if (!fixedStoreSize(DL, T, Size))
        return true;
      unsigned PointerSize = DL.getPointerSize();
      for (Place Pl : Ptr.Places) {
        const Object &O = Objects[Pl.Object];
        if (O.Escaped || O.HoldsOther)
          return true;
        for (auto &Field : O.Pointers)
          if (Range{Field.first, PointerSize}.overlaps(Pl.Offset, Size))
            return true;
      }
      // Constant data, or plain integers of a followed allocation.
      return false;
    }
    if (auto *PI = dyn_cast<PtrToIntInst>(V)) {
      const PointsTo &Ptr = get(PI->getPointerOperand());
      return Ptr.Unknown || !Ptr.Places.empty();
    }
    if (auto *CB = dyn_cast<CallBase>(V)) {
      if (!isa<IntrinsicInst>(CB)) {
        Function *Callee =
            dyn_cast<Function>(CB->getCalledOperand()->stripPointerCasts());
        return CB->hasOperandBundles() || !followed(*CB, Callee) ||
               CarryingReturns.count(Callee);
      }
      for (const Use &Arg : CB->args())
        if (mayCarryPointer(Arg, Seen))
          return true;
      return false;
    }
    if (isa<BinaryOperator>(V) || isa<CastInst>(V) || isa<PHINode>(V) ||
        isa<FreezeInst>(V)) {
      for (const Use &Op : cast<Instruction>(V)->operands())
        if (mayCarryPointer(Op, Seen))
          return true;
      return false;
    }
    if (auto *Sel = dyn_cast<SelectInst>(V))
      return mayCarryPointer(Sel->getTrueValue(), Seen) ||
             mayCarryPointer(Sel->getFalseValue(), Seen);
    return true;
  }

  /// Record bytes of \p O written as anything but a followed pointer.
  void otherWrite(Object &O, Range R) {
    if (O.OtherWrites.insert(R).second)
      Changed = true;
  }

  /// Record bytes of \p O copied in from data of a constant argument.
  void constCopy(Object &O, Range R) {
    if (O.ConstCopies.insert(R).second)
      Changed = true;
  }

  bool tagsMayAlias(const MDNode *A, const MDNode *B) {
    if (!A || !B)
      return true;
#if LLVM_VERSION_MAJOR >= 20
    bool Sanitized = false;
    for (Function *F : Functions)
      Sanitized |= F->hasFnAttribute(Attribute::SanitizeType);
#if LLVM_VERSION_MAJOR >= 24
    TypeBasedAAResult TBAA(Root.getContext(), Sanitized);
#else
    TypeBasedAAResult TBAA(Sanitized);
#endif
#else
    TypeBasedAAResult TBAA;
#endif
    AAResults AA(GetTLI(Root));
#if LLVM_VERSION_MAJOR >= 16
    SimpleAAQueryInfo AAQI(AA);
#else
    SimpleAAQueryInfo AAQI;
#endif
    AAMDNodes AInfo, BInfo;
    AInfo.TBAA = const_cast<MDNode *>(A);
    BInfo.TBAA = const_cast<MDNode *>(B);
    // Type-based alias analysis reads only the tags; the pointer is a
    // placeholder of the context's pointer kind.
#if LLVM_VERSION_MAJOR >= 17
    auto *Ptr =
        ConstantPointerNull::get(PointerType::get(Root.getContext(), 0));
#else
    auto *Ptr = ConstantPointerNull::get(Type::getInt8PtrTy(Root.getContext()));
#endif
    MemoryLocation LA(Ptr, LocationSize::beforeOrAfterPointer(), AInfo);
    MemoryLocation LB(Ptr, LocationSize::beforeOrAfterPointer(), BInfo);
#if LLVM_VERSION_MAJOR >= 16
    return TBAA.alias(LA, LB, AAQI, nullptr) != AliasResult::NoAlias;
#else
    return TBAA.alias(LA, LB, AAQI) != AliasResult::NoAlias;
#endif
  }

  bool mayAlias(const Object &O, Location A, const MDNode *B) {
    auto Tags = O.PointerTags.find(A);
    if (!B || Tags == O.PointerTags.end() || Tags->second.empty())
      return true;
    for (const MDNode *Tag : Tags->second)
      if (tagsMayAlias(Tag, B))
        return true;
    return false;
  }

  bool mayAlias(const Object &O, Location A, Location B) {
    auto Tags = O.PointerTags.find(B);
    if (Tags == O.PointerTags.end() || Tags->second.empty())
      return true;
    for (const MDNode *Tag : Tags->second)
      if (mayAlias(O, A, Tag))
        return true;
    return false;
  }

  /// What a pointer loaded from \p Pl may refer to. Return whether a
  /// pointer store reaches it, including a store of null (no pointees).
  bool contents(Place Pl, PointsTo &Result) {
    Object &O = Objects[Pl.Object];
    unsigned PointerSize = DL.getPointerSize();
    if (O.Escaped) {
      Result.setUnknown();
    } else {
      // Only bytes stored as this pointer are known to hold it.
      for (const Range &R : O.OtherWrites)
        if (R.overlaps(Pl.Offset, PointerSize) &&
            mayAlias(O, Pl.Offset, R.Tag)) {
          Result.setUnknown();
          break;
        }
      for (auto &Field : O.Pointers)
        if (Range{Field.first, PointerSize}.overlaps(Pl.Offset, PointerSize) &&
            mayAlias(O, Pl.Offset, Field.first) &&
            !Range{Field.first, PointerSize}.aligned(Pl.Offset)) {
          Result.setUnknown();
          break;
        }
      for (const Range &R : O.ConstCopies)
        if (R.overlaps(Pl.Offset, PointerSize)) {
          Result.Const = true;
          break;
        }
    }
    bool Written = false;
    for (const auto &Field : O.Pointers)
      if (Range{Field.first, PointerSize}.overlaps(Pl.Offset, PointerSize) &&
          mayAlias(O, Pl.Offset, Field.first)) {
        PointsTo Held = Field.second;
        join(Result, Held);
        Written = true;
      }
    return Written;
  }

  /// The pointers in \p Length bytes at \p Pl leave what the analysis
  /// follows, so whatever they refer to may be reached unseen.
  void leak(Place Pl, uint64_t Length, const MDNode *Tag = nullptr) {
    SmallVector<unsigned, 2> Leaked;
    leaked(Pl, Length, Tag, Leaked);
    for (unsigned L : Leaked)
      escape(L);
  }

  /// Add to \p Leaked the allocations, not yet escaped, that the pointers in
  /// \p Length bytes at \p Pl refer to.
  void leaked(Place Pl, uint64_t Length, const MDNode *Tag,
              SmallVectorImpl<unsigned> &Leaked) {
    Object &O = Objects[Pl.Object];
    // escapeContents does this for all of an escaped allocation.
    if (O.Escaped)
      return;
    unsigned PointerSize = DL.getPointerSize();
    for (auto &Field : O.Pointers)
      if (Range{Field.first, PointerSize}.overlaps(Pl.Offset, Length) &&
          mayAlias(O, Field.first, Tag))
        for (Place Held : Field.second.Places)
          if (!Objects[Held.Object].Escaped)
            Leaked.push_back(Held.Object);
  }

  /// Integer address arithmetic used only to compare addresses (for example
  /// a vectorizer's alias check) neither accesses nor publishes the pointee.
  bool onlyAddressComparisons(PtrToIntInst &PI) {
    SmallVector<Value *, 8> Todo{&PI};
    SmallPtrSet<Value *, 16> Seen;
    while (!Todo.empty()) {
      Value *V = Todo.pop_back_val();
      if (!Seen.insert(V).second)
        continue;
      if (Seen.size() > 32)
        return false;
      for (User *U : V->users()) {
        if (isa<ICmpInst>(U))
          continue;
        if ((isa<BinaryOperator>(U) || isa<CastInst>(U) || isa<PHINode>(U) ||
             isa<SelectInst>(U) || isa<FreezeInst>(U)) &&
            U->getType()->isIntegerTy())
          Todo.push_back(U);
        else
          return false;
      }
    }
    return true;
  }

  /// A use of pointers the analysis does not model.
  void unknownUse(Instruction &I) {
    for (Value *Op : I.operands())
      if (Op->getType()->isPointerTy() || Op->getType()->isAggregateType())
        escapeValue(Op);
    if (I.getType()->isPointerTy() || I.getType()->isAggregateType())
      setUnknown(I);
  }

  void setUnknown(Instruction &I) {
    PointsTo &P = Values[&I];
    if (!P.Elsewhere) {
      P.setUnknown();
      Changed = true;
    }
  }

  void visit(Instruction &I) {
    if (isa<AllocaInst>(I)) {
      object(I);
      return;
    }
    if (auto *LI = dyn_cast<LoadInst>(&I))
      return visitLoad(*LI);
    if (auto *SI = dyn_cast<StoreInst>(&I))
      return visitStore(*SI);
    if (auto *GEP = dyn_cast<GetElementPtrInst>(&I))
      return visitGEP(*GEP);
    if (auto *CB = dyn_cast<CallBase>(&I))
      return visitCall(*CB);
    if (auto *Insert = dyn_cast<InsertValueInst>(&I)) {
      copyAggregate(Insert->getAggregateOperand(), Insert);
      Value *V = Insert->getInsertedValueOperand();
      uint64_t Offset = getAggregateElementOffset(
          DL, Insert->getType(), Insert->getIndices());
      if (V->getType()->isPointerTy()) {
        PointsTo P = get(V);
        update(Aggregates[Insert][Offset], P);
      } else if (V->getType()->isAggregateType()) {
        copyAggregate(V, Insert, Offset);
      }
      return;
    }
    if (auto *Extract = dyn_cast<ExtractValueInst>(&I)) {
      Value *V = Extract->getAggregateOperand();
      uint64_t Offset = getAggregateElementOffset(
          DL, V->getType(), Extract->getIndices());
      if (Extract->getType()->isPointerTy()) {
        PointsTo P = get(V);
        auto Found = Aggregates.find(V);
        if (Found != Aggregates.end()) {
          auto Field = Found->second.find(Offset);
          if (Field != Found->second.end())
            join(P, Field->second);
        }
        update(Values[Extract], P);
      } else if (Extract->getType()->isAggregateType()) {
        uint64_t Size;
        if (!fixedStoreSize(DL, Extract->getType(), Size))
          return unknownUse(I);
        copyAggregate(V, Extract, 0, Offset, Size);
      }
      return;
    }
    if (isa<FreezeInst>(I) && I.getType()->isAggregateType()) {
      copyAggregate(I.getOperand(0), &I);
      return;
    }
    if (isa<BitCastInst>(I) || isa<AddrSpaceCastInst>(I) ||
        isa<FreezeInst>(I)) {
      if (I.getType()->isPointerTy() &&
          I.getOperand(0)->getType()->isPointerTy()) {
        PointsTo From = get(I.getOperand(0));
        update(Values[&I], From);
        return;
      }
      return unknownUse(I);
    }
    if (auto *Phi = dyn_cast<PHINode>(&I)) {
      if (Phi->getType()->isAggregateType()) {
        for (Value *Incoming : Phi->incoming_values())
          copyAggregate(Incoming, Phi);
        return;
      }
      if (!Phi->getType()->isPointerTy())
        return unknownUse(I);
      for (Value *Incoming : Phi->incoming_values()) {
        PointsTo From = get(Incoming);
        update(Values[&I], From);
      }
      return;
    }
    if (auto *Sel = dyn_cast<SelectInst>(&I)) {
      if (Sel->getType()->isAggregateType()) {
        copyAggregate(Sel->getTrueValue(), Sel);
        copyAggregate(Sel->getFalseValue(), Sel);
        return;
      }
      if (!Sel->getType()->isPointerTy())
        return unknownUse(I);
      PointsTo True = get(Sel->getTrueValue());
      PointsTo False = get(Sel->getFalseValue());
      update(Values[&I], True);
      update(Values[&I], False);
      return;
    }
    if (auto *Ret = dyn_cast<ReturnInst>(&I)) {
      Value *V = Ret->getReturnValue();
      if (V && !V->getType()->isPointerTy() && mayCarryPointer(V) &&
          CarryingReturns.insert(I.getFunction()).second)
        Changed = true;
      if (V && V->getType()->isAggregateType()) {
        Function *F = I.getFunction();
        copyAggregate(V, F);
        if (F == &Root || hasNonDerivativeAddressUse(*F) || RuleBodies.count(F))
          escapeValue(V);
      }
      if (V && V->getType()->isPointerTy()) {
        PointsTo From = get(V);
        Function *F = I.getFunction();
        update(Returns[F], From);
        // The caller of the differentiated function, or a caller that is not
        // seen, receives the pointer; so does Enzyme, from a custom rule,
        // except a tape it passes to the reverse pass (followRule).
        if (F == &Root || hasNonDerivativeAddressUse(*F) ||
            (RuleBodies.count(F) && !TapeAugments.count(F)))
          escape(From);
      }
      return;
    }
    if (auto *PI = dyn_cast<PtrToIntInst>(&I))
      if (onlyAddressComparisons(*PI))
        return;
    // Comparing addresses neither reads nor publishes what they refer to.
    if (isa<ICmpInst>(I))
      return;
    unknownUse(I);
  }

  void visitLoad(LoadInst &LI) {
    uint64_t Size;
    if (LI.isVolatile() || LI.isAtomic() ||
        !fixedStoreSize(DL, LI.getType(), Size))
      return unknownUse(LI);
    PointsTo Ptr = get(LI.getPointerOperand());
    Type *T = LI.getType();
    if (T->isPointerTy()) {
      PointsTo Result;
      // A pointer kept in constant data refers to constant data.
      Result.Const = Ptr.Const;
      if (Ptr.Unknown)
        Result.setUnknown();
      shadowRead(LI, Ptr);
      for (Place Pl : Ptr.Places) {
        Objects[Pl.Object].PointerReads.insert(Pl.Offset);
        if (Objects[Pl.Object].PointerTags[Pl.Offset]
                .insert(LI.getMetadata(LLVMContext::MD_tbaa)).second)
          Changed = true;
        contents(Pl, Result);
      }
      update(Values[&LI], Result);
      return;
    }
    if (T->isAggregateType())
      setUnknown(LI);
    if (!T->isFPOrFPVectorTy())
      shadowRead(LI, Ptr);
    // Any value but a floating point number may carry a pointer onwards,
    // unless it never becomes one again.
    SmallVector<unsigned, 4> Leaked;
    for (Place Pl : Ptr.Places) {
      Objects[Pl.Object].OtherReads.insert(
          {Pl.Offset, Size, LI.getMetadata(LLVMContext::MD_tbaa)});
      if (!T->isFloatingPointTy())
        leaked(Pl, Size, LI.getMetadata(LLVMContext::MD_tbaa), Leaked);
    }
    if (Leaked.empty() || (T->isIntegerTy() && staysInteger(LI)))
      return;
    for (unsigned L : Leaked)
      escape(L);
  }

  /// The derivative of \p I, in differentiated code, reads the shadow of
  /// what it reads through \p Ptr.
  void shadowRead(Instruction &I, const PointsTo &Ptr) {
    if (!Differentiated.count(I.getFunction()))
      return;
    for (Place Pl : Ptr.Places) {
      Object &O = Objects[Pl.Object];
      if (!O.ShadowRead) {
        O.ShadowRead = true;
        Changed = true;
      }
    }
  }

  /// Whether the integer loaded by \p LI never becomes a pointer again: here
  /// and in the followed functions it is passed to or returned from, alone or
  /// in a struct or array, it only reaches arithmetic, conversions,
  /// comparisons, branches, offsets of other addresses and sizes, or followed
  /// memory from which it is only loaded back as an integer that does the
  /// same.
  bool staysInteger(LoadInst &LI) {
    const unsigned MaxValues = 64;
    unsigned PointerBits = DL.getPointerSizeInBits();
    // A value that holds the bits, and the indices at which an aggregate
    // holds them.
    SmallVector<std::pair<Value *, std::vector<unsigned>>, 8> Todo;
    std::set<std::pair<Value *, std::vector<unsigned>>> Seen;
    auto Next = [&](Value *V, ArrayRef<unsigned> At) {
      std::pair<Value *, std::vector<unsigned>> Item{
          V, std::vector<unsigned>(At.begin(), At.end())};
      if (Seen.insert(Item).second)
        Todo.push_back(Item);
    };
    Next(&LI, {});
    // Bytes of followed allocations the integer was stored into, and how
    // many of them were looked up.
    SmallVector<std::pair<Place, uint64_t>, 4> Kept;
    size_t Looked = 0;
    while (!Todo.empty() || Looked < Kept.size()) {
      if (Seen.size() > MaxValues)
        return false;
      if (Todo.empty()) {
        // Every access of a followed allocation that has not escaped is seen.
        auto Reads = [&](const PointsTo &P, uint64_t Size) {
          for (Place Q : P.Places)
            for (size_t K = Looked; K < Kept.size(); ++K)
              if (Kept[K].first.Object == Q.Object &&
                  Range{Kept[K].first.Offset, Kept[K].second}.overlaps(
                      Q.Offset, Size))
                return true;
          return false;
        };
        for (Function *F : Functions)
          for (Instruction &I : instructions(*F)) {
            if (auto *L = dyn_cast<LoadInst>(&I)) {
              uint64_t Size;
              if (!fixedStoreSize(DL, L->getType(), Size))
                Size = UnknownLength;
              if (!Reads(get(L->getPointerOperand()), Size))
                continue;
              if (L->getType()->isFPOrFPVectorTy())
                continue;
              if (!L->getType()->isIntegerTy())
                return false;
              Next(L, {});
            } else if (auto *MT = dyn_cast<MemTransferInst>(&I)) {
              if (Reads(get(MT->getRawSource()), UnknownLength))
                return false;
            }
          }
        Looked = Kept.size();
        continue;
      }
      auto [V, At] = Todo.pop_back_val();
      for (Use &U : V->uses()) {
        auto *I = dyn_cast<Instruction>(U.getUser());
        if (!I)
          return false;
        if (auto *IV = dyn_cast<InsertValueInst>(I)) {
          ArrayRef<unsigned> Into = IV->getIndices();
          if (U.getOperandNo() == InsertValueInst::getInsertedValueOperandIndex()) {
            std::vector<unsigned> Deeper(Into.begin(), Into.end());
            Deeper.insert(Deeper.end(), At.begin(), At.end());
            Next(IV, Deeper);
          } else if (Into.size() > At.size() ||
                     !std::equal(Into.begin(), Into.end(), At.begin()))
            // Unless the bits are replaced.
            Next(IV, At);
          continue;
        }
        if (auto *EV = dyn_cast<ExtractValueInst>(I)) {
          ArrayRef<unsigned> From = EV->getIndices();
          // Only what holds the bits.
          if (From.size() <= At.size() &&
              std::equal(From.begin(), From.end(), At.begin()))
            Next(EV, ArrayRef<unsigned>(At).drop_front(From.size()));
          continue;
        }
        if (isa<ICmpInst>(I) || isa<SwitchInst>(I) || isAnyBranch(I))
          continue;
        // An address keeps the provenance of its base, not of its offsets.
        if (isa<GetElementPtrInst>(I) && U.getOperandNo() != 0)
          continue;
        if (auto *Sel = dyn_cast<SelectInst>(I)) {
          if (U.getOperandNo() != 0)
            Next(Sel, At);
          continue;
        }
        if (isa<BinaryOperator>(I) || isa<PHINode>(I) || isa<FreezeInst>(I)) {
          Next(I, At);
          continue;
        }
        if (auto *C = dyn_cast<CastInst>(I)) {
          Type *T = C->getType();
          if (T->isFPOrFPVectorTy() ||
              (T->isIntegerTy() && T->getIntegerBitWidth() < PointerBits))
            continue;
          if (!T->isIntegerTy())
            return false;
          Next(C, At);
          continue;
        }
        // The length of a memory transfer or set is not stored anywhere.
        if (isa<MemIntrinsic>(I) && U.getOperandNo() == 2)
          continue;
        if (auto *II = dyn_cast<IntrinsicInst>(I)) {
          switch (II->getIntrinsicID()) {
          case Intrinsic::smax:
          case Intrinsic::smin:
          case Intrinsic::umax:
          case Intrinsic::umin:
          case Intrinsic::abs:
            Next(II, At);
            continue;
          case Intrinsic::assume:
            continue;
          default:
            return false;
          }
        }
        if (auto *CB = dyn_cast<CallBase>(I)) {
          if (!CB->isArgOperand(&U) || CB->hasOperandBundles())
            return false;
          // An allocation or a release is taken not to publish its arguments
          // (visitCall).
          TargetLibraryInfo &TLI =
              const_cast<TargetLibraryInfo &>(GetTLI(*CB->getFunction()));
          if ((CB->getType()->isPointerTy() && isAllocationCall(CB, TLI)) ||
              isDeallocationFunction(getFuncNameFromCall(CB), TLI))
            continue;
          auto *Callee =
              dyn_cast<Function>(CB->getCalledOperand()->stripPointerCasts());
          if (!followed(*CB, Callee))
            return false;
          Next(Callee->getArg(CB->getArgOperandNo(&U)), At);
          continue;
        }
        if (auto *SI = dyn_cast<StoreInst>(I)) {
          if (U.getOperandNo() != 0 || SI->isVolatile() || SI->isAtomic())
            return false;
          // The bytes of the part that holds the bits.
          Type *T = V->getType();
          uint64_t Offset = 0;
          for (unsigned Index : At) {
            if (auto *ST = dyn_cast<StructType>(T)) {
              Offset += DL.getStructLayout(ST)->getElementOffset(Index);
              T = ST->getElementType(Index);
            } else if (auto *AT = dyn_cast<ArrayType>(T)) {
              T = AT->getElementType();
              Offset += Index * (uint64_t)DL.getTypeAllocSize(T);
            } else
              return false;
          }
          uint64_t Size;
          if (!fixedStoreSize(DL, T, Size))
            return false;
          const PointsTo &To = get(SI->getPointerOperand());
          if (!To.onlyPlaces() || To.Overflowed)
            return false;
          for (Place Pl : To.Places) {
            if (Objects[Pl.Object].Escaped)
              return false;
            Kept.push_back({{Pl.Object, Pl.Offset + (int64_t)Offset}, Size});
          }
          continue;
        }
        if (auto *Ret = dyn_cast<ReturnInst>(I)) {
          Function *F = Ret->getFunction();
          if (F == &Root || hasNonDerivativeAddressUse(*F) ||
              RuleBodies.count(F))
            return false;
          // The callers that run; F's address is not taken.
          for (const Use &FU : F->uses())
            if (auto *Call = dyn_cast<CallBase>(FU.getUser()))
              if (Call->isCallee(&FU) && Reachable.count(Call->getFunction()))
                Next(Call, At);
          continue;
        }
        return false;
      }
    }
    return true;
  }

  void visitStore(StoreInst &SI) {
    Value *V = SI.getValueOperand();
    Type *T = V->getType();
    uint64_t Size;
    if (SI.isVolatile() || SI.isAtomic() || !fixedStoreSize(DL, T, Size))
      return unknownUse(SI);
    PointsTo Ptr = get(SI.getPointerOperand());
    if (T->isPointerTy()) {
      PointsTo Held = get(V);
      // A pointer kept where it is not followed may be used unseen. One that
      // a custom rule stores through a shadow is kept in the shadow of the
      // allocation, where derivatives of loads from it read it back
      // (escapeContents), or, when Enzyme passed the argument itself for its
      // shadow, in the allocation, which Ptr holds (followRule).
      auto Shadow = ShadowStores.find(&SI);
      if (Shadow != ShadowStores.end()) {
        if (Shadow->second.Unknown)
          escape(Held);
        else
          for (Place Pl : Shadow->second.Places)
            update(Objects[Pl.Object].ShadowHeld, Held);
      }
      if (Ptr.Unknown || Ptr.Const)
        escape(Held);
      if (Ptr.Const)
        ConstantWriters.insert(SI.getFunction());
      for (Place Pl : Ptr.Places) {
        if (Objects[Pl.Object].PointerTags[Pl.Offset]
                .insert(SI.getMetadata(LLVMContext::MD_tbaa)).second)
          Changed = true;
        update(Objects[Pl.Object].Pointers[Pl.Offset], Held);
      }
      return;
    }
    if (T->isAggregateType())
      escapeValue(V);
    bool Integer = T->isIntegerTy();
    if (Ptr.Const && !Integer)
      ConstantWriters.insert(SI.getFunction());
    bool Plain = Integer && !mayCarryPointer(V);
    for (Place Pl : Ptr.Places) {
      Object &O = Objects[Pl.Object];
      otherWrite(O, {Pl.Offset, Size, SI.getMetadata(LLVMContext::MD_tbaa)});
      if (!Plain)
        holdsOther(O);
    }
  }

  /// ScalarEvolution handles loop counters. A merge outside a loop may be
  /// unknown to it even when each incoming value has a nonnegative range.
  bool indexMinimum(Value *V, Ranges &R, int64_t &Min,
                    SmallPtrSetImpl<Value *> &Seen) {
    if (!V->getType()->isIntegerTy() ||
        V->getType()->getIntegerBitWidth() > 64 || !Seen.insert(V).second ||
        Seen.size() > 32)
      return false;
    APInt Bound = R.SE.getSignedRangeMin(R.SE.getSCEV(V));
    if (!Bound.isNegative()) {
      Min = Bound.getSExtValue();
      return true;
    }
    if (auto *Add = dyn_cast<BinaryOperator>(V)) {
      if (Add->getOpcode() == Instruction::Add && Add->hasNoSignedWrap()) {
        int64_t Left, Right;
        SmallPtrSet<Value *, 8> Other(Seen.begin(), Seen.end());
        if (indexMinimum(Add->getOperand(0), R, Left, Seen) &&
            indexMinimum(Add->getOperand(1), R, Right, Other) &&
            (__int128)Left + Right <= INT64_MAX) {
          Min = Left + Right;
          return true;
        }
      }
    }
    auto *Phi = dyn_cast<PHINode>(V);
    if (!Phi)
      return false;
    Min = INT64_MAX;
    for (Value *Incoming : Phi->incoming_values()) {
      int64_t M;
      SmallPtrSet<Value *, 8> Path(Seen.begin(), Seen.end());
      if (!indexMinimum(Incoming, R, M, Path))
        return false;
      Min = std::min(Min, M);
    }
    return true;
  }

  void visitGEP(GetElementPtrInst &GEP) {
    if (!GEP.getType()->isPointerTy() ||
        !GEP.getPointerOperandType()->isPointerTy())
      return unknownUse(GEP);
    PointsTo Base = get(GEP.getPointerOperand());
    PointsTo Result;
    Result.Const = Base.Const;
    Result.Unknown = Base.Unknown;
    Result.Elsewhere = Base.Elsewhere;
    unsigned Width = DL.getIndexTypeSizeInBits(GEP.getType());
    APInt Offset(Width, 0);
    bool Known = Width <= 64 && GEP.accumulateConstantOffset(DL, Offset);
    uint64_t Stride = 0;
    int64_t Residue = Known ? Offset.getSExtValue() : 0;
    __int128 Minimum = Residue;
    if (!Known && Width <= 64 && !Base.Places.empty()) {
#if LLVM_VERSION_MAJOR >= 20
      SmallMapVector<Value *, APInt, 4> Variables;
#else
      MapVector<Value *, APInt> Variables;
#endif
      bool Collected = collectOffset(cast<GEPOperator>(&GEP), DL, Width,
                                     Variables, Offset);
      if (Collected) {
        Residue = Offset.getSExtValue();
        Minimum = Residue;
        Known = GEP.isInBounds();
        auto &R = IndexRanges[GEP.getFunction()];
        if (!R)
          R = std::make_unique<Ranges>(*GEP.getFunction(),
                                      GetTLI(*GEP.getFunction()));
        for (auto &Variable : Variables) {
          int64_t Min;
          int64_t Scale = Variable.second.getSExtValue();
          uint64_t Magnitude = Scale < 0 ? -uint64_t(Scale) : uint64_t(Scale);
          Stride = std::gcd(Stride, Magnitude);
          SmallPtrSet<Value *, 8> Seen;
          if (Scale <= 0 || !indexMinimum(Variable.first, *R, Min, Seen)) {
            Known = false;
          } else {
            Minimum += (__int128)Scale * Min;
          }
        }
      } else {
        Stride = 1;
      }
    }
    for (Place Pl : Base.Places) {
      uint64_t Step = std::gcd(Pl.Offset.Stride, Stride);
      if (Known && Minimum >= INT64_MIN && Minimum <= INT64_MAX &&
          !Pl.Offset.Unbounded) {
        __int128 First = (__int128)Pl.Offset.First + Minimum;
        if (First >= INT64_MIN && First <= INT64_MAX) {
          Result.Places.push_back({Pl.Object, {(int64_t)First, Step}});
          continue;
        }
      }
      // A GEP stays based on its allocation even without inbounds. Its
      // accesses remain visible; possible wrap only broadens their offsets.
      if (Width <= 64)
        Result.Places.push_back(
            {Pl.Object,
             Location::any(uint64_t(Pl.Offset.First) +
                               uint64_t(Known ? (int64_t)Minimum : Residue),
                           Step)});
      else {
        escape(Pl.Object);
        Result.setUnknown();
      }
    }
    std::sort(Result.Places.begin(), Result.Places.end());
    update(Values[&GEP], Result);
  }

  /// Copy a record at a run-time index, e.g. a view passed by value.
  /// Unlike a copy at two fixed offsets, subtracting the base of either
  /// range from a possibly overlapping field would lose its stride. Instead
  /// follow a bounded number of pointer-sized pieces from both bases. This
  /// does not assume the pieces hold pointers: contents and wholeField still
  /// check all overlapping writes and reads, including partial ones.
  /// Returns false, having changed nothing, for a copy it does not follow.
  bool visitIndexedTransfer(MemTransferInst &MT, const PointsTo &Source,
                            const PointsTo &Target, uint64_t Length) {
    unsigned Size = DL.getPointerSize();
    if (Length % Size || Length / Size > MaxAccesses || Source.Const ||
        Source.Unknown || Target.Const || Target.Unknown)
      return false;
    if (!Source.onlyPlaces() || !Target.onlyPlaces())
      return true;

    // As with explicit loads and stores, a tag may disambiguate the field
    // from a header before the array even when the index has no lower bound.
    // Never use a tag for just part of the bytes, or for padding.
    SmallVector<const MDNode *, 8> Tags(Length / Size, nullptr);
    if (MDNode *Fields = MT.getMetadata(LLVMContext::MD_tbaa_struct)) {
      for (unsigned I = 0; I + 2 < Fields->getNumOperands(); I += 3) {
        auto *At =
            mdconst::dyn_extract_or_null<ConstantInt>(Fields->getOperand(I));
        auto *Len =
            mdconst::dyn_extract_or_null<ConstantInt>(Fields->getOperand(I + 1));
        if (At && At->getLimitedValue() < Length &&
            At->getZExtValue() % Size == 0 && Len && Len->equalsInt(Size))
          Tags[At->getZExtValue() / Size] =
              dyn_cast_or_null<MDNode>(Fields->getOperand(I + 2));
      }
    }
    for (uint64_t At = 0; At < Length; At += Size) {
      const MDNode *Tag = Tags[At / Size];
      for (Place From : Source.Places) {
        From.Offset = From.Offset + At;
        Object &O = Objects[From.Object];
        O.PointerReads.insert(From.Offset);
        if (O.PointerTags[From.Offset].insert(Tag).second)
          Changed = true;
        PointsTo Held;
        bool Written = contents(From, Held);
        for (Place To : Target.Places) {
          To.Offset = To.Offset + At;
          Object &Dest = Objects[To.Object];
          Dest.CopiedFrom.insert(From.Object);
          if (Dest.PointerTags[To.Offset].insert(Tag).second)
            Changed = true;
          // A cycle of copies is not evidence that a pointer was stored.
          // Still propagate unknown bytes and copies of constant data.
          if (Written || Held.Unknown || Held.Const) {
            auto Slot = Dest.Pointers.try_emplace(To.Offset);
            Changed |= Slot.second;
            update(Slot.first->second, Held);
          }
          IndexedCopies.insert({From, To});
        }
      }
    }
    return true;
  }

  void visitTransfer(MemTransferInst &MT) {
    if (MT.isVolatile())
      return unknownUse(MT);
    PointsTo Target = get(MT.getRawDest());
    PointsTo Source = get(MT.getRawSource());
    uint64_t Length = UnknownLength;
    if (auto *C = dyn_cast<ConstantInt>(MT.getLength()))
      Length = C->getZExtValue();
    // The derivative of a copy in differentiated code reads the shadow of
    // its source, also at a run-time index.
    shadowRead(MT, Source);
    bool Strided = false;
    for (Place Pl : Source.Places)
      Strided |= Pl.Offset.Stride != 0;
    for (Place Pl : Target.Places)
      Strided |= Pl.Offset.Stride != 0;
    if (Strided && visitIndexedTransfer(MT, Source, Target, Length))
      return;
    // A copy of unknown length, or a strided copy visitIndexedTransfer does
    // not follow, is not followed byte for byte: its source bytes are read,
    // and its target bytes written, as by code that is not seen.
    bool Tracked = !Strided && Length != UnknownLength;
    if (Target.Const)
      ConstantWriters.insert(MT.getFunction());
    bool SeenTarget = Tracked && !Target.Unknown && !Target.Const;
    bool SeenSource = Tracked && !Source.Unknown && !Source.Const;
    bool ConstSource =
        Tracked && Source.Const && !Source.Unknown && Source.Places.empty();
    for (Place From : Source.Places) {
      Object &O = Objects[From.Object];
      if (!SeenTarget) {
        if (O.OtherReads.insert({From.Offset, Length}).second)
          Changed = true;
        leak(From, Length);
      }
      if (Tracked)
        for (Place To : Target.Places)
          O.CopiesOut.insert({To.Object, To.Offset, From.Offset, Length});
    }
    for (Place To : Target.Places) {
      Object &O = Objects[To.Object];
      if (ConstSource) {
        // A copy of constant data is constant data.
        constCopy(O, {To.Offset, Length});
      } else if (!SeenSource) {
        otherWrite(O, {To.Offset, Length});
        holdsOther(O);
      }
      if (!Tracked)
        continue;
      for (Place From : Source.Places)
        O.CopiedFrom.insert(From.Object);
      if (SeenSource && !Source.Places.empty())
        O.CopiedOver.insert({To.Offset, Length});
    }
  }

  void visitSet(MemSetInst &MS) {
    if (MS.isVolatile())
      return unknownUse(MS);
    PointsTo Target = get(MS.getRawDest());
    if (Target.Const)
      ConstantWriters.insert(MS.getFunction());
    // Zero bytes are null pointers and zero integers.
    if (auto *C = dyn_cast<ConstantInt>(MS.getValue()))
      if (C->isZero())
        return;
    uint64_t Length = UnknownLength;
    if (auto *C = dyn_cast<ConstantInt>(MS.getLength()))
      Length = C->getZExtValue();
    for (Place To : Target.Places) {
      Object &O = Objects[To.Object];
      otherWrite(O, {To.Offset, Length});
      holdsOther(O);
    }
  }

  void visitCall(CallBase &CB) {
    if (auto *MT = dyn_cast<MemTransferInst>(&CB))
      return visitTransfer(*MT);
    if (auto *MS = dyn_cast<MemSetInst>(&CB))
      return visitSet(*MS);
    if (auto *II = dyn_cast<IntrinsicInst>(&CB)) {
      switch (II->getIntrinsicID()) {
      case Intrinsic::lifetime_start:
      case Intrinsic::lifetime_end:
      case Intrinsic::dbg_declare:
      case Intrinsic::dbg_value:
      case Intrinsic::dbg_label:
      case Intrinsic::assume:
      case Intrinsic::donothing:
      case Intrinsic::prefetch:
      case Intrinsic::experimental_noalias_scope_decl:
        return;
      case Intrinsic::launder_invariant_group:
#if LLVM_VERSION_MAJOR < 24
      // LLVM 24 has only the launder intrinsic and upgrades this one to it.
      case Intrinsic::strip_invariant_group:
#endif
      {
        PointsTo From = get(II->getArgOperand(0));
        update(Values[&CB], From);
        return;
      }
      default:
        return unknownUse(CB);
      }
    }

    Function *Callee =
        dyn_cast<Function>(CB.getCalledOperand()->stripPointerCasts());
    if (Callee) {
      StringRef Name = Callee->getName();
      // A derivative requested inside the differentiated code is rewritten by
      // the pass that called us, in an order this analysis does not know (run).
      // Code that runs as written only hands the derivative its arguments.
      if (Name.contains("__enzyme_")) {
        Requesting.insert(CB.getFunction());
        return unknownUse(CB);
      }
      TargetLibraryInfo &TLI =
          const_cast<TargetLibraryInfo &>(GetTLI(*CB.getFunction()));
      if (CB.getType()->isPointerTy() && isAllocationCall(&CB, TLI)) {
        object(CB);
        return;
      }
      // Releasing an allocation neither reads nor publishes its contents.
      // That includes a function registered as a free (enzyme_math, or the
      // deallocator of an __enzyme_allocation_like registration), whatever
      // its own body does with the block or the allocator's state.
      if (isDeallocationFunction(getFuncNameFromCall(&CB), TLI))
        return;
    }

    if (Callee && !CB.hasOperandBundles() && hasCustomRuleMetadata(Callee) &&
        followRule(CB, *Callee))
      return;

    if (CB.hasOperandBundles() || !followed(CB, Callee)) {
      // Another call may still be followed into this function, and this one
      // hands it arguments that are not recorded.
      if (Callee && !Callee->isDeclaration())
        for (Argument &Arg : Callee->args())
          unknownFormal(Arg);
      return unknownUse(CB);
    }

    reach(*Callee);
    for (Argument &Arg : Callee->args())
      pass(CB.getArgOperand(Arg.getArgNo()), Arg);
    if (CB.getType()->isAggregateType())
      copyAggregate(Callee, &CB);
    if (CB.getType()->isPointerTy()) {
      PointsTo From = Returns[Callee];
      update(Values[&CB], From);
    }
  }

  /// An allocation with more recorded accesses than MaxAccesses is no longer
  /// followed slot by slot.
  void escapeCrowded() {
    for (unsigned Index = 0; Index < Objects.size(); ++Index) {
      Object &O = Objects[Index];
      size_t Records = O.Pointers.size() + O.PointerReads.size() +
                       O.OtherWrites.size() + O.ConstCopies.size() +
                       O.OtherReads.size() + O.CopiesOut.size() +
                       O.CopiedFrom.size() + O.CopiedOver.size();
      bool Strided = false;
      for (const auto &Field : O.Pointers)
        Strided |= Field.first.Stride != 0;
      for (const auto &Read : O.PointerReads)
        Strided |= Read.Stride != 0;
      for (const auto &R : O.OtherWrites)
        Strided |= R.Offset.Stride != 0;
      for (const auto &R : O.OtherReads)
        Strided |= R.Offset.Stride != 0;
      if (!O.Escaped &&
          (Records > MaxAccesses ||
           (Strided && (!O.CopiesOut.empty() || !O.CopiedOver.empty()))))
        escape(Index);
    }
  }

  /// A copy carries the pointers of its source to the same offsets of its
  /// target, and with them the bytes whose contents are not followed.
  void copyContents() {
    unsigned PointerSize = DL.getPointerSize();
    struct Carried {
      unsigned Target;
      Range Bytes;
      bool Const;
    };
    for (unsigned Source = 0; Source < Objects.size(); ++Source) {
      // The sets of another allocation, or of this one, are changed only
      // after this one's have been walked.
      std::vector<std::pair<Place, PointsTo>> Moves;
      std::vector<Carried> Ranges;
      Object &O = Objects[Source];
      if (O.Escaped) {
        // What an escaped allocation holds is not known, so neither is what
        // its copies hold.
        SmallVector<unsigned, 4> Targets;
        for (const Copy &C : O.CopiesOut)
          Targets.push_back(C.Target);
        for (unsigned Target : Targets)
          escape(Target);
        continue;
      }
      for (const Copy &C : O.CopiesOut) {
        for (auto &Field : O.Pointers) {
          if (Field.first < C.SourceOffset ||
              Field.first + PointerSize > C.SourceOffset + (int64_t)C.Length)
            continue;
          PointsTo Held = Field.second;
          Moves.push_back(
              {{C.Target, C.TargetOffset + (Field.first - C.SourceOffset)},
               Held});
        }
        int64_t End = C.SourceOffset.First + (int64_t)C.Length;
        auto Carry = [&](const std::set<Range> &From, bool Const) {
          for (const Range &R : From) {
            if (!R.overlaps(C.SourceOffset, C.Length))
              continue;
            int64_t Low = std::max(R.Offset.First, C.SourceOffset.First);
            int64_t High =
                R.Size == UnknownLength
                    ? End
                    : std::min(R.Offset.First + (int64_t)R.Size, End);
            Ranges.push_back({C.Target,
                              {C.TargetOffset + (Low - C.SourceOffset.First),
                               (uint64_t)(High - Low)},
                              Const});
          }
        };
        Carry(O.OtherWrites, false);
        Carry(O.ConstCopies, true);
      }
      for (auto &Move : Moves) {
        Object &Target = Objects[Move.first.Object];
        if (Target.PointerTags[Move.first.Offset].insert(nullptr).second)
          Changed = true;
        update(Target.Pointers[Move.first.Offset], Move.second);
      }
      for (const Carried &R : Ranges) {
        if (R.Const)
          constCopy(Objects[R.Target], R.Bytes);
        else
          otherWrite(Objects[R.Target], R.Bytes);
      }
    }
  }

  /// Whatever an escaped allocation holds may be reached through it. So may
  /// what a custom rule keeps in its shadow, if that is read: unseen, or as
  /// a shadow pointer by the derivative of differentiated code.
  void escapeContents() {
    for (unsigned O = 0; O < Objects.size(); ++O) {
      SmallVector<unsigned, 4> Held;
      if (Objects[O].Escaped || Objects[O].ShadowRead)
        for (Place Pl : Objects[O].ShadowHeld.Places)
          Held.push_back(Pl.Object);
      if (Objects[O].Escaped)
        for (auto &Field : Objects[O].Pointers)
          for (Place Pl : Field.second.Places)
            Held.push_back(Pl.Object);
      for (unsigned H : Held)
        escape(H);
    }
  }

  /// Whether the bytes of the pointer at \p Offset of \p O were copied in
  /// whole from data of a constant argument.
  bool constCopied(const Object &O, Location Offset) {
    for (const Range &R : O.ConstCopies)
      if (R.covers(Offset, DL.getPointerSize()))
        return true;
    return false;
  }

  /// Whether every pointer read back from the \p Length bytes at \p Offset
  /// of object \p Index, there or from a copy of them, reads a proven slot.
  bool readsProven(unsigned Index, Location Offset, uint64_t Length,
                   std::set<std::tuple<unsigned, Location, uint64_t>> &Seen) {
    const Object &O = Objects[Index];
    if (O.Escaped)
      return false;
    // A cycle of copies holds what entered it, which is checked where it
    // entered.
    if (!Seen.insert({Index, Offset, Length}).second)
      return true;
    unsigned PointerSize = DL.getPointerSize();
    for (Location Read : O.PointerReads)
      if (Range{Read, PointerSize}.overlaps(Offset, Length)) {
        auto Found = Proven.find({Index, Read});
        if (Found == Proven.end() || !Found->second)
          return false;
      }
    for (const Copy &C : O.CopiesOut) {
      if (!Range{C.SourceOffset, C.Length}.overlaps(Offset, Length))
        continue;
      int64_t Low = std::max(C.SourceOffset.First, Offset.First);
      int64_t High = C.SourceOffset.First + (int64_t)C.Length;
      if (Length != UnknownLength)
        High = std::min(High, Offset.First + (int64_t)Length);
      if (!readsProven(C.Target, C.TargetOffset + (Low - C.SourceOffset.First),
                       (uint64_t)(High - Low), Seen))
        return false;
    }
    return true;
  }

  /// Whether the pointer at \p Offset of \p O is only ever read and written
  /// as that pointer. With \p ConstCopied, bytes copied in from data of a
  /// constant argument may hold it, if they hold it whole.
  bool wholeField(const Object &O, Location Offset, bool ConstCopied = false) {
    unsigned PointerSize = DL.getPointerSize();
    if (Offset.Stride &&
        (Offset.Stride < PointerSize || !O.CopiesOut.empty() ||
         !O.CopiedOver.empty()))
      return false;
    for (const Range &R : O.OtherWrites)
      if (R.overlaps(Offset, PointerSize) && mayAlias(O, Offset, R.Tag))
        return false;
    for (const Range &R : O.ConstCopies)
      if (R.overlaps(Offset, PointerSize) &&
          !(ConstCopied && R.covers(Offset, PointerSize)))
        return false;
    for (const Range &R : O.OtherReads)
      if (R.overlaps(Offset, PointerSize) && mayAlias(O, Offset, R.Tag))
        return false;
    for (auto &Field : O.Pointers)
      if (Range{Field.first, PointerSize}.overlaps(Offset, PointerSize) &&
          mayAlias(O, Offset, Field.first) &&
          !Range{Field.first, PointerSize}.aligned(Offset))
        return false;
    for (Location Read : O.PointerReads)
      if (Range{Read, PointerSize}.overlaps(Offset, PointerSize) &&
          mayAlias(O, Offset, Read) &&
          !Range{Read, PointerSize}.aligned(Offset))
        return false;
    // A copy must take or replace the pointer as a whole.
    auto Splits = [&](Location Start, uint64_t Length) {
      bool Covers =
          Start <= Offset && Offset + PointerSize <= Start + (int64_t)Length;
      return !Covers && Range{Start, Length}.overlaps(Offset, PointerSize);
    };
    for (const Copy &C : O.CopiesOut)
      if (Splits(C.SourceOffset, C.Length))
        return false;
    for (const Range &R : O.CopiedOver)
      if (Splits(R.Offset, R.Size))
        return false;
    return true;
  }

  bool proven(Place Pl) const {
    auto Found = Proven.find(Pl);
    return Found != Proven.end() && Found->second;
  }

  /// Invalidate only the overlapping slots in this allocation.
  bool discardAliases(Place Pl) {
    unsigned Size = DL.getPointerSize();
    bool Shrunk = false;
    auto It = Proven.lower_bound({Pl.Object, Location(INT64_MIN)});
    for (; It != Proven.end() && It->first.Object == Pl.Object; ++It)
      if (It->second &&
          Range{Pl.Offset, Size}.overlaps(It->first.Offset, Size) &&
          mayAlias(Objects[Pl.Object], Pl.Offset, It->first.Offset)) {
        It->second = false;
        Shrunk = true;
      }
    return Shrunk;
  }

  /// The largest set of slots and allocations that hold constant data given
  /// that the others in the set do.
  void prove() {
    unsigned PointerSize = DL.getPointerSize();
    for (unsigned Index = 0; Index < Objects.size(); ++Index) {
      Object &O = Objects[Index];
      O.Constant = !O.Escaped && !O.HoldsOther;
      for (const auto &Field : O.Pointers)
        Proven[{Index, Field.first}] = false;
      for (Location Read : O.PointerReads)
        Proven[{Index, Read}] = false;
    }
    std::vector<Place> ConstFields;
    for (auto &Slot : Proven) {
      Place Pl = Slot.first;
      Object &O = Objects[Pl.Object];
      PointsTo Held;
      bool Written = contents(Pl, Held);
      bool Copied = constCopied(O, Pl.Offset);
      // A slot that no seen pointer store or copy of constant bytes reaches
      // holds whatever the allocation started with, which is not known.
      Slot.second = (Written || Copied) && !O.Escaped && !Held.Unknown &&
                    !Held.Overflowed && wholeField(O, Pl.Offset, Copied);
      if (Copied)
        ConstFields.push_back(Pl);
    }
    // A load is marked only if every slot it may read is proven, and a slot
    // whose store asks for no derivative pointer must not be read by a load
    // that is left unmarked. So the slots one load may read stand or fall
    // together.
    std::vector<const PointsTo *> Reads;
    for (Function *F : Functions)
      for (Instruction &I : instructions(*F))
        if (auto *LI = dyn_cast<LoadInst>(&I))
          if (LI->getType()->isPointerTy()) {
            const PointsTo &Ptr = get(LI->getPointerOperand());
            if (!Ptr.Places.empty())
              Reads.push_back(&Ptr);
          }
    for (unsigned Round = 0;; ++Round) {
      if (Round == MaxRounds) {
        // The slots depend on one another in a longer chain than is followed.
        for (auto &Slot : Proven)
          Slot.second = false;
        for (Object &O : Objects)
          O.Constant = false;
        return;
      }
      bool Shrunk = false;
      for (const PointsTo *Read : Reads) {
        bool All = !Read->Const && !Read->Unknown && !Read->Overflowed;
        for (Place Pl : Read->Places)
          All &= proven(Pl);
        if (!All)
          for (Place Pl : Read->Places)
            Shrunk |= discardAliases(Pl);
      }
      // A transfer can copy an unproven slot to a proven one or vice
      // versa. As for a load with several possible sources, drop every
      // overlapping slot that the same transfer may access.
      for (const auto &Edge : IndexedCopies)
        if (!proven(Edge.first) || !proven(Edge.second)) {
          Shrunk |= discardAliases(Edge.first);
          Shrunk |= discardAliases(Edge.second);
        }
      // A copy of such a pointer is read through the copy.
      for (Place Field : ConstFields) {
        bool &Holds = Proven[Field];
        if (!Holds)
          continue;
        std::set<std::tuple<unsigned, Location, uint64_t>> Seen;
        for (const Copy &C : Objects[Field.Object].CopiesOut)
          if (Holds && Range{C.SourceOffset, C.Length}.covers(Field.Offset,
                                                              PointerSize) &&
              !readsProven(C.Target,
                           C.TargetOffset + (Field.Offset - C.SourceOffset),
                           PointerSize, Seen)) {
            Holds = false;
            Shrunk = true;
          }
      }
      for (unsigned Index = 0; Index < Objects.size(); ++Index) {
        Object &O = Objects[Index];
        for (auto &Slot : Proven) {
          if (Slot.first.Object != Index || !Slot.second)
            continue;
          bool &Holds = Slot.second;
          Location Offset = Slot.first.Offset;
          PointsTo Contents;
          contents(Slot.first, Contents);
          bool Still = true;
          for (Place Held : Contents.Places)
            Still &= Objects[Held.Object].Constant;
          for (const Copy &C : O.CopiesOut) {
            if (!Range{C.SourceOffset, C.Length}.covers(Offset, PointerSize))
              continue;
            auto Copied = Proven.find(
                {C.Target, C.TargetOffset + (Offset - C.SourceOffset)});
            Still &= Copied != Proven.end() && Copied->second;
          }
          if (!Still) {
            Holds = false;
            Shrunk = true;
          }
        }
        if (!O.Constant)
          continue;
        bool Still = true;
        for (const auto &Slot : Proven)
          if (Slot.first.Object == Index)
            Still &= Slot.second;
        for (unsigned Source : O.CopiedFrom)
          Still &= Objects[Source].Constant;
        if (!Still) {
          O.Constant = false;
          Shrunk = true;
        }
      }
      if (!Shrunk)
        break;
    }
  }
};

/// Splits the reads through merged pointers in a copy of a function: each
/// becomes a branch on whether the pointer refers to constant data, with the
/// read through a pointer that is only ever constant on one side and one that
/// never is on the other. What the function computes does not change, whatever
/// the analysis found: it only decides which operand belongs to which side.
class MergeSplitter {
  /// A pointer as a constant and an other pointer, and which of them it is.
  /// The one that it is not is poison, and no read goes through it.
  struct Sides {
    WeakTrackingVH Constant, Other, IsConstant;
  };
  SmallPtrSet<Value *, 16> Merged, Constant;
  MapVector<Instruction *, SmallVector<unsigned, 1>> Reads;
  DenseMap<Value *, Sides> Split;

  Sides split(Value *V) {
    auto Found = Split.find(V);
    if (Found != Split.end())
      return Found->second;
    LLVMContext &Ctx = V->getContext();
    Value *Neither = PoisonValue::get(V->getType());
    if (!Merged.count(V)) {
      bool IsConstant = Constant.count(V);
      return {IsConstant ? V : Neither, IsConstant ? Neither : V,
              ConstantInt::getBool(Ctx, IsConstant)};
    }
    auto *I = cast<Instruction>(V);
    IRBuilder<> B(I);
    if (auto *Phi = dyn_cast<PHINode>(I)) {
      unsigned N = Phi->getNumIncomingValues();
      PHINode *C = B.CreatePHI(I->getType(), N, I->getName() + ".const");
      PHINode *O = B.CreatePHI(I->getType(), N, I->getName() + ".other");
      PHINode *Is = B.CreatePHI(B.getInt1Ty(), N, I->getName() + ".isconst");
      // A loop may lead back here.
      Split[V] = {C, O, Is};
      for (unsigned i = 0; i < N; ++i) {
        Sides In = split(Phi->getIncomingValue(i));
        BasicBlock *From = Phi->getIncomingBlock(i);
        C->addIncoming(In.Constant, From);
        O->addIncoming(In.Other, From);
        Is->addIncoming(In.IsConstant, From);
      }
      // A pointer that is advanced in a loop stays on the side it started on.
      if (Value *Same = Is->hasConstantValue()) {
        Is->replaceAllUsesWith(Same);
        Is->eraseFromParent();
      }
      return Split[V];
    }
    Sides Result;
    if (auto *Sel = dyn_cast<SelectInst>(I)) {
      Sides T = split(Sel->getTrueValue()), F = split(Sel->getFalseValue());
      Value *If = Sel->getCondition();
      auto Pick = [&](Value *True, Value *False, const char *Name) -> Value * {
        if (True == False || isa<PoisonValue>(False))
          return True;
        if (isa<PoisonValue>(True))
          return False;
        return B.CreateSelect(If, True, False, I->getName() + Name);
      };
      Result.Constant = Pick(T.Constant, F.Constant, ".const");
      Result.Other = Pick(T.Other, F.Other, ".other");
      auto *IsT = dyn_cast<ConstantInt>(T.IsConstant);
      auto *IsF = dyn_cast<ConstantInt>(F.IsConstant);
      if (IsT && IsF && IsT != IsF)
        Result.IsConstant =
            IsT->isOne() ? If : B.CreateNot(If, I->getName() + ".isconst");
      else
        Result.IsConstant = Pick(T.IsConstant, F.IsConstant, ".isconst");
    } else {
      Sides Of = split(I->getOperand(0));
      auto Derive = [&](Value *From, const char *Name) -> Value * {
        if (isa<PoisonValue>(From))
          return Neither;
        Instruction *Copy = I->clone();
        Copy->setOperand(0, From);
        return B.Insert(Copy, I->getName() + Name);
      };
      Result.Constant = Derive(Of.Constant, ".const");
      Result.Other = Derive(Of.Other, ".other");
      Result.IsConstant = Of.IsConstant;
    }
    Split[V] = Result;
    return Result;
  }

  /// Repeat \p I for either side of its operand \p Op. The copies are added
  /// to \p Copies.
  static void branch(Instruction *I, unsigned Op, const Sides &Of,
                     SmallVectorImpl<Instruction *> &Copies) {
    if (auto *Known = dyn_cast<ConstantInt>(Of.IsConstant)) {
      I->setOperand(Op, Known->isOne() ? Of.Constant : Of.Other);
      Copies.push_back(I);
      return;
    }
    LLVMContext &Ctx = I->getContext();
    BasicBlock *Head = I->getParent();
    Function *F = Head->getParent();
    BasicBlock *Tail =
        Head->splitBasicBlock(I->getIterator(), Head->getName() + ".read");
    Head->getTerminator()->eraseFromParent();
    BasicBlock *SideOf[2];
    for (bool IsConstant : {true, false}) {
      BasicBlock *Side = BasicBlock::Create(
          Ctx, Head->getName() + (IsConstant ? ".const" : ".other"), F, Tail);
      SideOf[IsConstant] = Side;
      IRBuilder<> B(Side);
      B.SetCurrentDebugLocation(I->getDebugLoc());
      Instruction *Copy = I->clone();
      Copy->setOperand(Op, IsConstant ? Of.Constant : Of.Other);
      B.Insert(Copy, I->getName());
      B.CreateBr(Tail);
      Copies.push_back(Copy);
    }
    IRBuilder<> B(Head);
    B.SetCurrentDebugLocation(I->getDebugLoc());
    B.CreateCondBr(Of.IsConstant, SideOf[true], SideOf[false]);
    if (!I->getType()->isVoidTy()) {
      IRBuilder<> Join(I);
      PHINode *Result = Join.CreatePHI(I->getType(), 2);
      Result->takeName(I);
      Result->addIncoming(Copies[Copies.size() - 2], SideOf[true]);
      Result->addIncoming(Copies[Copies.size() - 1], SideOf[false]);
      I->replaceAllUsesWith(Result);
    }
    I->eraseFromParent();
  }

public:
  /// \p Map takes the function \p M describes to its copy.
  MergeSplitter(const MergedPointers &M, ValueToValueMapTy &Map) {
    auto Copied = [&](const Value *V) -> Value * {
      auto Found = Map.find(V);
      return Found == Map.end() ? const_cast<Value *>(V) : &*Found->second;
    };
    for (const Value *V : M.Merged)
      Merged.insert(Copied(V));
    for (const Value *V : M.Constant)
      Constant.insert(Copied(V));
    for (auto &Read : M.Reads)
      Reads.insert({cast<Instruction>(Copied(Read.first)), Read.second});
  }

  void run() {
    // All pointers are split before any block is.
    for (auto &Read : Reads)
      for (unsigned Op : Read.second)
        split(Read.first->getOperand(Op));
    for (auto &Read : Reads) {
      SmallVector<Instruction *, 2> Versions{Read.first};
      for (unsigned Op : Read.second) {
        SmallVector<Instruction *, 4> Next;
        for (Instruction *I : Versions) {
          Sides Of = Split.find(I->getOperand(Op))->second;
          branch(I, Op, Of, Next);
        }
        Versions.assign(Next.begin(), Next.end());
      }
    }
    // A merged pointer that nothing else uses would still be asked for its
    // derivative.
    SmallPtrSet<Value *, 16> Live;
    SmallVector<Value *, 16> Todo;
    for (Value *V : Merged)
      if (llvm::any_of(V->users(), [&](User *U) { return !Merged.count(U); }))
        Todo.push_back(V);
    while (!Todo.empty()) {
      Value *V = Todo.pop_back_val();
      if (!Live.insert(V).second)
        continue;
      for (Value *Op : cast<Instruction>(V)->operands())
        if (Merged.count(Op))
          Todo.push_back(Op);
    }
    SmallVector<Instruction *, 16> Dead;
    for (Value *V : Merged)
      if (!Live.count(V))
        Dead.push_back(cast<Instruction>(V));
    for (Instruction *I : Dead)
      I->replaceAllUsesWith(PoisonValue::get(I->getType()));
    for (Instruction *I : Dead)
      I->eraseFromParent();
  }
};

} // namespace

Function *specializeConstantPlaces(
    Function &Root, ArrayRef<DIFFE_TYPE> ArgActivity,
    function_ref<const TargetLibraryInfo &(Function &)> GetTLI, bool Prove,
    SmallVectorImpl<Function *> &Clones,
    SmallPtrSetImpl<Argument *> &ConstantData) {
  if (Root.isDeclaration())
    return nullptr;
  // Without one, only choices between constant globals and other data matter.
  bool ConstantArgument = false;
  for (Argument &Arg : Root.args())
    ConstantArgument |= Arg.getType()->isPointerTy() &&
                        Arg.getArgNo() < ArgActivity.size() &&
                        ArgActivity[Arg.getArgNo()] == DIFFE_TYPE::CONSTANT;

  // The copies made so far. Their functions call one another.
  DenseMap<Function *, Function *> CopyOf;
  DenseMap<Function *, std::unique_ptr<ValueToValueMapTy>> Maps;
  auto Callee = [](Instruction &I) -> Function * {
    auto *CB = dyn_cast<CallBase>(&I);
    return CB ? dyn_cast<Function>(CB->getCalledOperand()->stripPointerCasts())
              : nullptr;
  };
  auto CopyAll = [&](ArrayRef<Function *> Originals) {
    for (Function *F : Originals) {
      auto Map = std::make_unique<ValueToValueMapTy>();
      Function *Copied = CloneFunction(F, *Map);
      Copied->setName(F->getName() + ".constplaces");
      Copied->setLinkage(GlobalValue::InternalLinkage);
      Copied->setVisibility(GlobalValue::DefaultVisibility);
      Copied->setDSOLocal(true);
      Copied->setComdat(nullptr);
      CopyOf[F] = Copied;
      Maps[F] = std::move(Map);
      Clones.push_back(Copied);
    }
    for (auto &Pair : CopyOf)
      for (Instruction &I : instructions(*Pair.second))
        if (Function *Called = Callee(I)) {
          auto Found = CopyOf.find(Called);
          if (Found != CopyOf.end() &&
              cast<CallBase>(I).getCalledOperand() == Called)
            cast<CallBase>(I).setCalledFunction(Found->second);
        }
  };

  // Split the reads through merged pointers in the copies, and follow what
  // that leaves, until nothing more is split.
  Function *Split = nullptr;
  for (unsigned Round = 0;; ++Round) {
    Function &Start = Split ? *Split : Root;
    ConstantPlaceAnalysis Analysis(Start, GetTLI);
    if (!Analysis.run(ArgActivity, Prove)) {
      if (!Split)
        return nullptr;
      // Splitting made too much to follow. Start over without it.
      Split = nullptr;
      CopyOf.clear();
      Maps.clear();
      Round = MaxSplits;
      continue;
    }
    // Only these are marked and copied (differentiated()).
    SmallVector<Function *, 16> Differentiated;
    {
      auto Set = Analysis.differentiated();
      for (Function *F : Analysis.functions())
        if (Set.count(F))
          Differentiated.push_back(F);
    }

    SmallVector<Argument *, 8> ConstantArgs;
    for (Function *F : Differentiated)
      for (Argument &Arg : F->args())
        if (Analysis.constantData(Arg))
          ConstantArgs.push_back(&Arg);
    if (!Split)
      ConstantData.insert(ConstantArgs.begin(), ConstantArgs.end());

    // A pointer loaded through merged slots is merged once it is split.
    std::vector<std::pair<Function *, MergedPointers>> Merges;
    for (bool Slots : {true, false})
      if (Round < MaxSplits && Merges.empty())
        for (Function *F : Differentiated) {
          MergedPointers M;
          Analysis.findMerges(*F, Slots, M);
          if (!M.Reads.empty())
            Merges.emplace_back(F, std::move(M));
        }
    if (!Merges.empty()) {
      bool First = !Split;
      if (First) {
        CopyAll(Differentiated);
        Split = CopyOf[&Root];
      }
      ValueToValueMapTy InPlace;
      for (auto &Pair : Merges)
        MergeSplitter(Pair.second, First ? *Maps[Pair.first] : InPlace).run();
      continue;
    }
    if (!ConstantArgument)
      return Split;

    SmallVector<Instruction *, 16> Loads, Stores, Recovered, Addresses;
    SmallPtrSet<Function *, 8> Needed;
    Analysis.findReadBack(Differentiated);
    for (Function *F : Differentiated)
      for (Instruction &I : instructions(*F)) {
        if (Analysis.recoversConstantData(I)) {
          Recovered.push_back(&I);
          Needed.insert(F);
        }
        if (Analysis.movesReadBack(I)) {
          Addresses.push_back(&I);
          Needed.insert(F);
        }
        if (auto *LI = dyn_cast<LoadInst>(&I)) {
          if (LI->getType()->isPointerTy() &&
              Analysis.provenPlaces(LI->getPointerOperand())) {
            Loads.push_back(LI);
            Needed.insert(F);
          }
        } else if (auto *SI = dyn_cast<StoreInst>(&I)) {
          if (SI->getValueOperand()->getType()->isPointerTy() &&
              Analysis.provenPlaces(SI->getPointerOperand())) {
            Stores.push_back(SI);
            Needed.insert(F);
          }
        } else if (auto *MT = dyn_cast<MemTransferInst>(&I)) {
          if (Analysis.provenCopy(*MT)) {
            Stores.push_back(MT);
            Needed.insert(F);
          }
        }
      }

    if (!Split) {
      if (Needed.empty())
        return nullptr;
      // A function that receives constant data is copied as well, so that a
      // pointer to it for which there is still no derivative storage is
      // reported as one.
      for (Argument *Arg : ConstantArgs)
        Needed.insert(Arg->getParent());

      // A caller of a copied function is copied as well, so that the marks are
      // only reached from this request.
      DenseMap<Function *, SmallVector<Function *, 2>> CallersOf;
      for (Function *F : Differentiated)
        for (Instruction &I : instructions(*F))
          if (Function *Called = Callee(I))
            CallersOf[Called].push_back(F);
      SmallVector<Function *, 8> Todo(Needed.begin(), Needed.end());
      while (!Todo.empty()) {
        auto Callers = CallersOf.find(Todo.pop_back_val());
        if (Callers == CallersOf.end())
          continue;
        for (Function *Caller : Callers->second)
          if (Needed.insert(Caller).second)
            Todo.push_back(Caller);
      }
      if (!Needed.count(&Root))
        return nullptr;
      SmallVector<Function *, 16> Originals;
      for (Function *F : Differentiated)
        if (Needed.count(F))
          Originals.push_back(F);
      CopyAll(Originals);
    }

    // The marks go on the copies, which a split has already made.
    LLVMContext &Ctx = Root.getContext();
    MDNode *Mark = MDNode::get(Ctx, {});
    auto MarkAll = [&](ArrayRef<Instruction *> Marked, StringRef Kind) {
      for (Instruction *I : Marked) {
        if (!Split)
          I = dyn_cast_or_null<Instruction>(Maps[I->getFunction()]->lookup(I));
        if (I)
          I->setMetadata(Kind, Mark);
      }
    };
    MarkAll(Loads, "enzyme_inactive");
    MarkAll(Stores, ConstantPlaceStoreMD);
    MarkAll(Recovered, ConstantArgumentDataAttr);
    MarkAll(Addresses, ConstantArgumentAddressMD);
    for (Argument *Arg : ConstantArgs) {
      Function *Copied =
          Split ? Arg->getParent() : CopyOf.lookup(Arg->getParent());
      if (Copied)
        Copied->getArg(Arg->getArgNo())
            ->addAttr(Attribute::get(Ctx, ConstantArgumentDataAttr));
    }
    return CopyOf[&Root];
  }
}
