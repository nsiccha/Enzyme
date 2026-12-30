//===- EnzymeLogic.h - Implementation of forward and reverse pass generation==//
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
// This file declares two functions CreatePrimalAndGradient and
// CreateAugmentedPrimal. CreatePrimalAndGradient takes a function, known
// TypeResults of the calling context, known activity analysis of the
// arguments and a bool `topLevel`. It creates a corresponding gradient
// function, computing the forward pass as well if at `topLevel`.
// CreateAugmentedPrimal takes similar arguments and creates an augmented
// forward pass.
//
//===----------------------------------------------------------------------===//
#ifndef ENZYME_LOGIC_H
#define ENZYME_LOGIC_H

#include <algorithm>
#include <map>
#include <set>
#include <utility>

#include "llvm/IR/Function.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Support/CommandLine.h"

#include "llvm/Analysis/AliasAnalysis.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"

#include "ActivityAnalysis.h"
#include "BatchedRules.h"
#include "ConstantShadows.h"
#include "FunctionUtils.h"
#include "ReturnedAddresses.h"
#include "RuleArguments.h"
#include "TraceUtils.h"
#include "TypeAnalysis/TypeAnalysis.h"
#include "Utils.h"

extern "C" {
extern llvm::cl::opt<bool> EnzymePrint;
}

constexpr char EnzymeFPRTPrefix[] = "__enzyme_fprt_";
constexpr char EnzymeFPRTOriginalPrefix[] = "__enzyme_fprt_original_";

enum class AugmentedStruct { Tape, Return, DifferentialReturn };

static inline std::string str(AugmentedStruct c) {
  switch (c) {
  case AugmentedStruct::Tape:
    return "tape";
  case AugmentedStruct::Return:
    return "return";
  case AugmentedStruct::DifferentialReturn:
    return "DifferentialReturn";
  default:
    llvm_unreachable("unknown cache type");
  }
}

static inline llvm::raw_ostream &operator<<(llvm::raw_ostream &o,
                                            AugmentedStruct c) {
  return o << str(c);
}

enum class CacheType { Self, Shadow, Tape };

static inline std::string str(CacheType c) {
  switch (c) {
  case CacheType::Self:
    return "self";
  case CacheType::Shadow:
    return "shadow";
  case CacheType::Tape:
    return "tape";
  default:
    llvm_unreachable("unknown cache type");
  }
}

static inline llvm::raw_ostream &operator<<(llvm::raw_ostream &o, CacheType c) {
  return o << str(c);
}

// A call may pass a borrowed pointer in a view beside a fresh output.
// Each (read argument, write argument, indirect write) records disjoint
// storage at entry: the pointer at the start of the read argument versus
// the write argument itself, or the pointer at its start for an indirect
// write. These are facts about that call, not attributes of the function.
using DisjointViews = std::vector<std::tuple<unsigned, unsigned, bool>>;

// Operand flags describe direct writes. The write kinds also cover memory
// reached through references held by those operands.
struct CallOverwriteInfo {
  DisjointViews disjointViews;
  // The kinds of the writes after the call that its callee cannot see, as its
  // derivative receives them (subsequent_calls_may_write), with
  // SubsequentWritesDifferentiablePointers where each of them writes only
  // through differentiable pointers and the callee may call a custom rule.
  uint8_t subsequentWrites = 0;
  // The TBAA access tags of the writes subsequentWrites counts as
  // SubsequentWriteTBAA, as one uniqued tuple, or null.
  const llvm::MDNode *subsequentWriteTags = nullptr;
  std::vector<bool> overwrittenArgs;
  // Stores available to a custom rule for more precise alias analysis. All
  // other writes, including those inherited from callers, remain unclassified.
  uint8_t unclassifiedWrites = 0;
  std::vector<llvm::WeakVH> stores;
  // The kind of each of stores (subsequentWriteKind, or
  // SubsequentWriteDifferentiable or SubsequentWriteTBAA where it is one), with
  // SubsequentWriteDifferentiable for every store only through a
  // differentiable pointer (writesOnlyDifferentiableData), whatever the callee
  // reads.
  std::vector<uint8_t> storeKinds;
  // unclassifiedWrites with the same kinds as storeKinds, and the writes
  // inherited with SubsequentWritesDifferentiablePointers as
  // SubsequentWriteDifferentiable: what a custom rule's front end receives
  // (EnzymeGradientUtilsGetSubsequentStoreKinds).
  uint8_t customUnclassifiedWrites = 0;
  // Whether each operand points to memory reached from a constant argument of
  // the calling function (CacheAnalysis::isConstantOrigin), or to a slot of
  // that function that holds only pointers of constant origin and that nothing
  // writes after the call (CacheAnalysis::slotHoldsOnlyConstantOrigin). A
  // write of differentiable data alone (SubsequentWriteDifferentiable) cannot
  // reach that memory, nor what pointers in it lead to.
  std::vector<bool> constantOriginArgs;
  // For each operand that constantOriginArgs does not mark, the pointer-sized
  // fields, as bits from its start, of a slot of the calling function it
  // points to that hold only null and pointers of constant origin for the
  // whole call (CacheAnalysis::slotFieldsOfConstantOrigin): the call only
  // reads the slot, and its address goes nowhere else. Julia 1.12 passes the
  // inline roots of a tuple that holds a constant struct beside an active
  // array this way. Empty when no operand has such a field.
  std::vector<uint64_t> constantOriginFields;

  // Whether the callee has to expect that any memory that is not its own is
  // overwritten later, also memory that it reaches through a loaded pointer.
  bool mayOverwriteAnyMemory() const;
};

using CallOverwriteMap = std::map<llvm::CallInst *, CallOverwriteInfo>;

//! return structtype if recursive function
class AugmentedReturn {
public:
  llvm::Function *fn;
  //! return structtype if recursive function
  llvm::Type *tapeType;

  std::map<std::pair<llvm::Instruction *, CacheType>, int> tapeIndices;

  //! Map from original call to sub augmentation data
  std::map<const llvm::CallInst *, const AugmentedReturn *> subaugmentations;

  //! Map from information desired from a augmented return to its index in the
  //! returned struct
  std::map<AugmentedStruct, int> returns;

  CallOverwriteMap overwritten_args_map;

  std::map<llvm::Instruction *, bool> can_modref_map;

  std::set<ssize_t> tapeIndiciesToFree;

  // Physical tape fields whose loop-cache storage lives in the caller.
  std::set<unsigned> callerOwnedSlots;
  // Physical tape fields that hold the table of a packed cache group, and the
  // field of the group their cache is (GradientUtils::packedTapeLayout).
  std::map<unsigned, PackedTapeField> packedTapeFields;
  // The augmented function can also pass the arena on without owning a slot.
  bool usesCallerTapeArena = false;

  // The tape is kept in heap memory for its size (isLargeTapeType, or the
  // target's parameter limit, exceedsTargetParamLimit), so a caller passes it
  // to the reverse pass by pointer.
  bool largeTape = false;

  // The tape is the anonymous one a derivative call of the program returns
  // (forceAnonymousTape): its reverse pass frees it unless asked to keep its
  // memory (enzyme_nofree), and then the program does, with free.
  bool programTape = false;

  // The function was compiled outside of this module and is only declared in
  // it (see EnzymeExternalAugmented in CApi.h). Its reverse pass has to come
  // from the same provider: nothing here describes its tape.
  bool external = false;

  const std::vector<DIFFE_TYPE> constant_args;

  bool shadowReturnUsed;

  //! The augmented pass's unnecessary values and recompute decisions, which
  //! determine whether it used the primal of a value. The reverse pass of
  //! split mode answers that question from these, as its own analysis can
  //! differ, e.g. when only the augmented function returns the primal.
  std::set<const llvm::Value *> primalUnnecessaryValues;
  std::map<const llvm::Value *, bool> primalKnownRecomputeHeuristic;

  bool isComplete;

  //! The `enzyme_truetype` of the tape, if every byte of it is known.
  llvm::MDNode *tapeTrueType = nullptr;

  AugmentedReturn(
      llvm::Function *fn, llvm::Type *tapeType,
      std::map<std::pair<llvm::Instruction *, CacheType>, int> tapeIndices,
      std::map<AugmentedStruct, int> returns,
      CallOverwriteMap overwritten_args_map,
      std::map<llvm::Instruction *, bool> can_modref_map,
      const std::vector<DIFFE_TYPE> &constant_args, bool shadowReturnUsed)
      : fn(fn), tapeType(tapeType), tapeIndices(tapeIndices), returns(returns),
        overwritten_args_map(overwritten_args_map),
        can_modref_map(can_modref_map), constant_args(constant_args),
        shadowReturnUsed(shadowReturnUsed), isComplete(false) {}
};

///  \p todiff is the function to differentiate
///  \p retType is the activity info of the return.
///  Only allowed to be DUP_ARG or CONSTANT. DUP_NONEED is not allowed,
///  set returnValue to false instead.
///  \p constant_args is the activity info of the arguments
///  \p subsequent_calls_may_write denotes whether some followup call may
///     write to accessible memory (and thus can potentially overwrite a load
///     made in this function).
///  \p subsequent_write_tags are the TBAA access tags of such writes that are
///     stores of tagged numbers (CallOverwriteInfo::subsequentWriteTags).
///  \p overwritten_args marks whether an argument may be overwritten
///  before loads in the generated function (and thus cannot be cached).
///  \p returnValue is whether the primal's return should also be returned.
///  \p dretUsed is whether the shadow return value should also be returned.
///  Only allowed to be true if retType is CDIFFE_TYPE::DUP_ARG.
///  \p additionalArg is the type (or null) of an additional type in the
///  signature to hold the tape.
///  \p typeInfo is the type info information about the calling context
///  \p AtomicAdd is whether to perform all adjoint
///  updates to memory in an atomic way
struct ReverseCacheKey {
  llvm::Function *todiff;
  DIFFE_TYPE retType;
  const std::vector<DIFFE_TYPE> constant_args;
  uint8_t subsequent_calls_may_write;
  std::vector<bool> overwritten_args;
  bool returnUsed;
  bool shadowReturnUsed;
  DerivativeMode mode;
  unsigned width;
  bool freeMemory;
  bool AtomicAdd;
  llvm::Type *additionalType;
  bool forceAnonymousTape;
  const FnTypeInfo typeInfo;
  bool runtimeActivity;
  bool strongZero;

  const AugmentedReturn *callerStorageLayout = nullptr;
  const llvm::MDNode *subsequent_write_tags = nullptr;
  DisjointViews disjointViews = {};
  std::vector<bool> constantOriginArgs = {};
  std::vector<uint64_t> constantOriginFields = {};

  ReverseCacheKey replaceTypeInfo(const FnTypeInfo &newTypeInfo) const {
    return {todiff,
            retType,
            constant_args,
            subsequent_calls_may_write,
            overwritten_args,
            returnUsed,
            shadowReturnUsed,
            mode,
            width,
            freeMemory,
            AtomicAdd,
            additionalType,
            forceAnonymousTape,
            newTypeInfo,
            runtimeActivity,
            strongZero,
            callerStorageLayout,
            subsequent_write_tags,
            disjointViews,
            constantOriginArgs,
            constantOriginFields};
  }
  /*
  inline bool operator==(const ReverseCacheKey& rhs) const {
      return todiff == rhs.todiff &&
             retType == rhs.retType &&
             constant_args == rhs.constant_args &&
             overwritten_args == rhs.overwritten_args &&
             returnUsed == rhs.returnUsed &&
             shadowReturnUsed == rhs.shadowReturnUsed &&
             mode == rhs.mode &&
             freeMemory == rhs.freeMemory &&
             AtomicAdd == rhs.AtomicAdd &&
             additionalType == rhs.additionalType &&
             typeInfo == rhs.typeInfo;
  }
  */

  inline bool operator<(const ReverseCacheKey &rhs) const {
    if (callerStorageLayout != rhs.callerStorageLayout)
      return std::less<const AugmentedReturn *>()(callerStorageLayout,
                                                  rhs.callerStorageLayout);
    if (todiff < rhs.todiff)
      return true;
    if (rhs.todiff < todiff)
      return false;

    if (retType < rhs.retType)
      return true;
    if (rhs.retType < retType)
      return false;

    if (std::lexicographical_compare(constant_args.begin(), constant_args.end(),
                                     rhs.constant_args.begin(),
                                     rhs.constant_args.end()))
      return true;
    if (std::lexicographical_compare(
            rhs.constant_args.begin(), rhs.constant_args.end(),
            constant_args.begin(), constant_args.end()))
      return false;

    if (subsequent_calls_may_write < rhs.subsequent_calls_may_write)
      return true;
    if (rhs.subsequent_calls_may_write < subsequent_calls_may_write)
      return false;

    if (constantOriginArgs != rhs.constantOriginArgs)
      return constantOriginArgs < rhs.constantOriginArgs;

    if (constantOriginFields != rhs.constantOriginFields)
      return constantOriginFields < rhs.constantOriginFields;

    if (disjointViews != rhs.disjointViews)
      return disjointViews < rhs.disjointViews;

    if (subsequent_write_tags != rhs.subsequent_write_tags)
      return std::less<const llvm::MDNode *>()(subsequent_write_tags,
                                                rhs.subsequent_write_tags);

    if (std::lexicographical_compare(
            overwritten_args.begin(), overwritten_args.end(),
            rhs.overwritten_args.begin(), rhs.overwritten_args.end()))
      return true;
    if (std::lexicographical_compare(
            rhs.overwritten_args.begin(), rhs.overwritten_args.end(),
            overwritten_args.begin(), overwritten_args.end()))
      return false;

    if (returnUsed < rhs.returnUsed)
      return true;
    if (rhs.returnUsed < returnUsed)
      return false;

    if (shadowReturnUsed < rhs.shadowReturnUsed)
      return true;
    if (rhs.shadowReturnUsed < shadowReturnUsed)
      return false;

    if (mode < rhs.mode)
      return true;
    if (rhs.mode < mode)
      return false;

    if (width < rhs.width)
      return true;
    if (rhs.width < width)
      return false;

    if (freeMemory < rhs.freeMemory)
      return true;
    if (rhs.freeMemory < freeMemory)
      return false;

    if (AtomicAdd < rhs.AtomicAdd)
      return true;
    if (rhs.AtomicAdd < AtomicAdd)
      return false;

    if (additionalType < rhs.additionalType)
      return true;
    if (rhs.additionalType < additionalType)
      return false;

    if (forceAnonymousTape < rhs.forceAnonymousTape)
      return true;
    if (rhs.forceAnonymousTape < forceAnonymousTape)
      return false;

    if (typeInfo < rhs.typeInfo)
      return true;
    if (rhs.typeInfo < typeInfo)
      return false;

    if (runtimeActivity < rhs.runtimeActivity)
      return true;
    if (rhs.runtimeActivity < runtimeActivity)
      return false;

    if (strongZero < rhs.strongZero)
      return true;
    if (rhs.strongZero < strongZero)
      return false;

    // equal
    return false;
  }
};

// Holder class to represent a context in which a derivative
// or batch is being requested. This contains the instruction
// (or null) that led to the request, and a builder (or null)
// of the insertion point for code.
struct RequestContext {
  llvm::Instruction *req;
  llvm::IRBuilder<> *ip;
  RequestContext(llvm::Instruction *req = nullptr,
                 llvm::IRBuilder<> *ip = nullptr)
      : req(req), ip(ip) {}
};

[[maybe_unused]] static llvm::Type *
getTypeForWidth(llvm::LLVMContext &ctx, unsigned width, bool builtinFloat) {
  switch (width) {
  default:
    if (builtinFloat)
      llvm::report_fatal_error("Invalid float width requested");
    else
      llvm::report_fatal_error(
          "Truncation to non builtin float width unsupported");
  case 64:
    return llvm::Type::getDoubleTy(ctx);
  case 32:
    return llvm::Type::getFloatTy(ctx);
  case 16:
    return llvm::Type::getHalfTy(ctx);
  }
}

enum TruncateMode {
  TruncMemMode = 0b0001,
  TruncOpMode = 0b0010,
  TruncOpFullModuleMode = 0b0110,
};
[[maybe_unused]] static const char *truncateModeStr(TruncateMode mode) {
  switch (mode) {
  case TruncMemMode:
    return "mem";
  case TruncOpMode:
    return "op";
  case TruncOpFullModuleMode:
    return "op_full_module";
  }
  llvm_unreachable("Invalid truncation mode");
}

struct FloatRepresentation {
  // |_|__________|_________________|
  //  ^         ^         ^
  //  sign bit  exponent  significand
  //
  //  value = (sign) * significand * 2 ^ exponent
  unsigned exponentWidth;
  unsigned significandWidth;

  FloatRepresentation(unsigned e, unsigned s)
      : exponentWidth(e), significandWidth(s) {}

  unsigned getTypeWidth() const { return 1 + exponentWidth + significandWidth; }

  bool canBeBuiltin() const {
    unsigned w = getTypeWidth();
    return (w == 16 && significandWidth == 10) ||
           (w == 32 && significandWidth == 23) ||
           (w == 64 && significandWidth == 52);
  }

  llvm::Type *getBuiltinType(llvm::LLVMContext &ctx) const {
    if (!canBeBuiltin())
      return nullptr;
    return getTypeForWidth(ctx, getTypeWidth(), /*builtinFloat=*/true);
  }

  llvm::Type *getType(llvm::LLVMContext &ctx) const {
    llvm::Type *builtinType = getBuiltinType(ctx);
    if (builtinType)
      return builtinType;
    llvm_unreachable("TODO MPFR");
  }

  bool operator==(const FloatRepresentation &other) const {
    return other.exponentWidth == exponentWidth &&
           other.significandWidth == significandWidth;
  }
  bool operator<(const FloatRepresentation &other) const {
    return std::tuple(exponentWidth, significandWidth) <
           std::tuple(other.exponentWidth, other.significandWidth);
  }
  std::string to_string() const {
    return std::to_string(getTypeWidth()) + "_" +
           std::to_string(significandWidth);
  }
};

struct FloatTruncation {
private:
  FloatRepresentation from, to;
  TruncateMode mode;

public:
  FloatTruncation(FloatRepresentation From, FloatRepresentation To,
                  TruncateMode mode)
      : from(From), to(To), mode(mode) {
    if (!From.canBeBuiltin())
      llvm::report_fatal_error("Float truncation `from` type is not builtin.");
    if (From.exponentWidth < To.exponentWidth &&
        (mode == TruncOpMode || mode == TruncOpFullModuleMode))
      llvm::report_fatal_error("Float truncation `from` type must have "
                               "a wider exponent than `to`.");
    if (From.significandWidth < To.significandWidth &&
        (mode == TruncOpMode || mode == TruncOpFullModuleMode))
      llvm::report_fatal_error("Float truncation `from` type must have "
                               "a wider significand than `to`.");
    if (From == To)
      llvm::report_fatal_error(
          "Float truncation `from` and `to` type must not be the same.");
  }
  TruncateMode getMode() { return mode; }
  FloatRepresentation getTo() { return to; }
  unsigned getFromTypeWidth() { return from.getTypeWidth(); }
  unsigned getToTypeWidth() { return to.getTypeWidth(); }
  llvm::Type *getFromType(llvm::LLVMContext &ctx) {
    return from.getBuiltinType(ctx);
  }
  bool isToFPRT() {
    // TODO maybe add new mode in which we directly truncate to native fp ops,
    // for now everything goes through the runtime
    return true;
  }
  llvm::Type *getToType(llvm::LLVMContext &ctx) { return getFromType(ctx); }
  auto getTuple() const { return std::tuple(from, to, mode); }
  bool operator==(const FloatTruncation &other) const {
    return getTuple() == other.getTuple();
  }
  bool operator<(const FloatTruncation &other) const {
    return getTuple() < other.getTuple();
  }
  std::string mangleTruncation() const {
    return from.to_string() + "to" + to.to_string();
  }
  std::string mangleFrom() const { return from.to_string(); }
};

/// A mismatched-activity diagnostic that was collected instead of reported.
struct MixedActivityRecord {
  /// The instruction it is about, null once that instruction is deleted.
  llvm::WeakVH Where;
  /// The function that was being differentiated, as GradientUtils::oldFunc.
  llvm::Function *Differentiated;
  std::string Message;
  /// The constant arguments of that function its pointer comes from
  /// (GradientUtils::constantArgumentsOf).
  llvm::SmallVector<unsigned, 2> ConstantFormals;
};

/// Which floating-point arguments of functions have a primal that no reverse
/// pass of a split derivative reads, by function and argument number (see
/// DifferentialUseAnalysis::reverseIgnoresPrimalArgument).
using IgnoredPrimalMap =
    std::map<std::pair<const llvm::Function *, unsigned>, bool>;

class EnzymeLogic {
public:
  PreProcessCache PPC;

  /// While this is set, GradientUtils::mixedActivity appends to it and reports
  /// nothing. The plugin sets it for a first attempt at a derivative, to learn
  /// whether the request needs the proof in ConstantPlaces.h.
  std::vector<MixedActivityRecord> *MixedActivitySink = nullptr;

  /// Which functions can give back the address of constant memory.
  ReturnedAddresses Addresses;

  /// \p PostOpt is whether to perform basic
  ///  optimization of the function after synthesis
  bool PostOpt;
  /// Provided through the frontend and only used from it.
  void *ExternalContext;

  EnzymeLogic(bool PostOpt) : PostOpt(PostOpt), ExternalContext(nullptr) {}

  /// A zeroed alloca that stands in for the shadow of a global without a
  /// shadow global, and the memset that zeroes it.
  struct LocalGlobalShadow {
    unsigned Lane;
    /// The number of lanes, which is that of the derivative it is in.
    unsigned Width;
    DerivativeMode Mode;
    llvm::WeakVH Shadow;
    llvm::WeakVH Init;
  };
  /// The answers of DifferentialUseAnalysis::reverseIgnoresPrimalArgument.
  IgnoredPrimalMap IgnoredPrimalArguments;

  /// The local shadows created for each global. Once the global gets a shadow
  /// global, they are replaced by it, so all derivatives of the global agree.
  llvm::DenseMap<llvm::GlobalVariable *,
                 llvm::SmallVector<LocalGlobalShadow, 1>>
      LocalGlobalShadows;

  /// Replace the local shadows of \p Global with \p Shadows, its shadow
  /// globals (one per vector lane), and drop their zero initialization. If
  /// \p PerMode is set, they serve \p Mode only.
  void replaceLocalGlobalShadows(llvm::GlobalVariable *Global,
                                 llvm::ArrayRef<llvm::Constant *> Shadows,
                                 DerivativeMode Mode, bool PerMode);

  struct AugmentedCacheKey {
    llvm::Function *fn;
    DIFFE_TYPE retType;
    const std::vector<DIFFE_TYPE> constant_args;
    uint8_t subsequent_calls_may_write;
    std::vector<bool> overwritten_args;
    std::vector<bool> nowrite_shadows;
    bool returnUsed;
    bool shadowReturnUsed;
    const FnTypeInfo typeInfo;
    bool freeMemory;
    bool AtomicAdd;
    bool omp;
    unsigned width;
    bool runtimeActivity;
    bool strongZero;

    bool callerProvidesStorage;
    const llvm::MDNode *subsequent_write_tags = nullptr;
    DisjointViews disjointViews = {};
    std::vector<bool> constantOriginArgs = {};
    std::vector<uint64_t> constantOriginFields = {};

    inline bool operator<(const AugmentedCacheKey &rhs) const {
      if (callerProvidesStorage != rhs.callerProvidesStorage)
        return callerProvidesStorage < rhs.callerProvidesStorage;
      if (fn < rhs.fn)
        return true;
      if (rhs.fn < fn)
        return false;

      if (retType < rhs.retType)
        return true;
      if (rhs.retType < retType)
        return false;

      if (std::lexicographical_compare(
              constant_args.begin(), constant_args.end(),
              rhs.constant_args.begin(), rhs.constant_args.end()))
        return true;
      if (std::lexicographical_compare(
              rhs.constant_args.begin(), rhs.constant_args.end(),
              constant_args.begin(), constant_args.end()))
        return false;

      if (subsequent_calls_may_write < rhs.subsequent_calls_may_write)
        return true;
      if (rhs.subsequent_calls_may_write < subsequent_calls_may_write)
        return false;

      if (constantOriginArgs != rhs.constantOriginArgs)
        return constantOriginArgs < rhs.constantOriginArgs;

      if (constantOriginFields != rhs.constantOriginFields)
        return constantOriginFields < rhs.constantOriginFields;

      if (disjointViews != rhs.disjointViews)
        return disjointViews < rhs.disjointViews;

      if (subsequent_write_tags != rhs.subsequent_write_tags)
        return std::less<const llvm::MDNode *>()(subsequent_write_tags,
                                                  rhs.subsequent_write_tags);

      if (std::lexicographical_compare(
              overwritten_args.begin(), overwritten_args.end(),
              rhs.overwritten_args.begin(), rhs.overwritten_args.end()))
        return true;
      if (std::lexicographical_compare(
              rhs.overwritten_args.begin(), rhs.overwritten_args.end(),
              overwritten_args.begin(), overwritten_args.end()))
        return false;

      if (std::lexicographical_compare(
              nowrite_shadows.begin(), nowrite_shadows.end(),
              rhs.nowrite_shadows.begin(), rhs.nowrite_shadows.end()))
        return true;
      if (std::lexicographical_compare(
              rhs.nowrite_shadows.begin(), rhs.nowrite_shadows.end(),
              nowrite_shadows.begin(), nowrite_shadows.end()))
        return false;

      if (returnUsed < rhs.returnUsed)
        return true;
      if (rhs.returnUsed < returnUsed)
        return false;

      if (shadowReturnUsed < rhs.shadowReturnUsed)
        return true;
      if (rhs.shadowReturnUsed < shadowReturnUsed)
        return false;

      if (freeMemory < rhs.freeMemory)
        return true;
      if (rhs.freeMemory < freeMemory)
        return false;

      if (AtomicAdd < rhs.AtomicAdd)
        return true;
      if (rhs.AtomicAdd < AtomicAdd)
        return false;

      if (omp < rhs.omp)
        return true;
      if (rhs.omp < omp)
        return false;

      if (typeInfo < rhs.typeInfo)
        return true;
      if (rhs.typeInfo < typeInfo)
        return false;

      if (width < rhs.width)
        return true;
      if (rhs.width < width)
        return false;

      if (runtimeActivity < rhs.runtimeActivity)
        return true;
      if (rhs.runtimeActivity < runtimeActivity)
        return false;

      if (strongZero < rhs.strongZero)
        return true;
      if (rhs.strongZero < strongZero)
        return false;

      // equal
      return false;
    }
  };

  std::map<llvm::Function *, llvm::Function *> NoFreeCachedFunctions;
  llvm::Function *CreateNoFree(RequestContext context, llvm::Function *todiff);
  llvm::Value *CreateNoFree(RequestContext context, llvm::Value *todiff);

  /// The passes of the custom rule of \p todiff in the form that a call through
  /// a pointer expects of any function (getDefaultFunctionTypeForAugmentation
  /// and getDefaultFunctionTypeForGradient): the augmented pass \p aug returns
  /// a pointer for the tape, then the value and its shadow if they are used,
  /// and the reverse pass \p rev takes that pointer last. A tape of another
  /// type, and a copy of each argument passed by value, are kept in memory that
  /// the reverse pass frees. Null if the rule does not return a value that is
  /// used.
  std::pair<llvm::Function *, llvm::Function *> CreateAnonymousRulePasses(
      llvm::Function *todiff, const AugmentedReturn &aug, llvm::Function *rev,
      llvm::Type *tapeType, llvm::ArrayRef<DIFFE_TYPE> constant_args,
      DIFFE_TYPE retType, bool returnUsed, bool shadowReturnUsed,
      unsigned width);

  std::map<AugmentedCacheKey, AugmentedReturn> AugmentedCachedFunctions;

  /// The functions made here that call a custom rule once per shadow.
  std::map<const llvm::Function *, BatchedRule> BatchedRules;

  /// The results of getConstantShadowUses, by the function of the rule, what it
  /// is for, and which arguments are constant.
  std::map<std::tuple<const llvm::Function *, RulePass, std::vector<bool>>,
           llvm::SmallVector<ConstantShadowUse, 4>>
      ConstantShadowUses;
  /// What checkConstantShadows has reported: the call, the pass and the
  /// argument. The passes for several shadows and for one check the same.
  std::set<std::tuple<const llvm::Value *, const llvm::Function *, unsigned>>
      ReportedConstantShadows;
  /// Warn once per augmented rule and argument, even across widths.
  std::set<std::pair<const llvm::Function *, unsigned>> ReportedShadowWrites;

  /// Report an error if \p batched, a derivative of \p todiff, calls a custom
  /// rule once per shadow and a call of the rule could read what an earlier
  /// one wrote, given the arguments of the call in \p context. Every request
  /// for a derivative needs this, also one that finds it already made.
  void checkBatchedRule(RequestContext context, llvm::Function *todiff,
                        const llvm::Function *batched);

  /// What the function for \p pass of the custom rule of \p todiff for \p width
  /// shadows does with the shadow of each argument if all in \p constant are
  /// constant.
  const llvm::SmallVector<ConstantShadowUse, 4> &
  getConstantShadowUses(llvm::Function *todiff, RulePass pass,
                        llvm::ArrayRef<bool> constant, unsigned width);

  /// Report an error if that pass takes a constant argument of the call in \p
  /// context for one that has a shadow, and a warning if Enzyme cannot see
  /// whether it does. As above, every request for a derivative needs this.
  void checkConstantShadows(RequestContext context, llvm::Function *todiff,
                            RulePass pass,
                            llvm::ArrayRef<DIFFE_TYPE> constant_args,
                            unsigned width);

  /// The derivative \p active of \p todiff, made for shadows that differ from
  /// their arguments, or \p checked, made with runtime activity, if an argument
  /// turns out to be constant when it is called.
  llvm::Function *selectByActivity(llvm::Function *todiff,
                                   llvm::Function *active,
                                   llvm::Function *checked,
                                   llvm::ArrayRef<DIFFE_TYPE> constant_args,
                                   unsigned width);

  /// The function \p first of the custom rule of \p todiff, the augmented
  /// forward pass or that for forward mode (\p forward), which may be called
  /// with an argument that turns out to be constant: with an error at run time
  /// for each that checkConstantShadows would report.
  llvm::Function *checkRuleAtRunTime(llvm::Function *todiff,
                                     llvm::Function *first, bool forward,
                                     llvm::ArrayRef<DIFFE_TYPE> constant_args,
                                     unsigned width);

  /// Create an augmented forward pass.
  ///  \p context the instruction which requested this derivative (or null).
  ///  \p todiff is the function to differentiate
  ///  \p retType is the activity info of the return
  ///  \p constant_args is the activity info of the arguments
  ///  \p returnUsed is whether the primal's return should also be returned
  ///  \p typeInfo is the type info information about the calling context
  ///  \p subsequent_calls_may_write denotes whether an instruction between
  ///  forward and reverse
  ///     may write to memory potentially read by this function.
  ///  \p _overwritten_args marks whether an argument may be rewritten before
  ///  loads in the generated function (and thus cannot be cached).
  ///  \p forceAnonymousTape forces the tape to be an i8* rather than the true
  ///  tape structure
  ///  \p AtomicAdd is whether to perform all adjoint updates to
  ///  memory in an atomic way
  const AugmentedReturn &CreateAugmentedPrimal(
      RequestContext context, llvm::Function *todiff, DIFFE_TYPE retType,
      llvm::ArrayRef<DIFFE_TYPE> constant_args, TypeAnalysis &TA,
      bool returnUsed, bool shadowReturnUsed, const FnTypeInfo &typeInfo,
      uint8_t subsequent_calls_may_write,
      const std::vector<bool> _overwritten_args,
      const std::vector<bool> &nowrite_shadows, bool forceAnonymousTape,
      bool runtimeActivity, bool strongZero, unsigned width, bool AtomicAdd,
      bool omp = false, bool callerProvidesStorage = false,
      const llvm::MDNode *subsequent_write_tags = nullptr,
      const DisjointViews &disjointViews = {},
      const std::vector<bool> &constantOriginArgs = {},
      const std::vector<uint64_t> &constantOriginFields = {});

  std::map<ReverseCacheKey, llvm::Function *> ReverseCachedFunctions;

  struct ForwardCacheKey {
    llvm::Function *todiff;
    DIFFE_TYPE retType;
    const std::vector<DIFFE_TYPE> constant_args;
    uint8_t subsequent_calls_may_write;
    std::vector<bool> overwritten_args;
    bool returnUsed;
    DerivativeMode mode;
    unsigned width;
    llvm::Type *additionalType;
    const FnTypeInfo typeInfo;
    bool runtimeActivity;
    bool strongZero;
    const llvm::MDNode *subsequent_write_tags = nullptr;

    // A literal null can serve as its own shadow in a custom rule. A
    // non-null pointer with the same type information may require the body.
    std::vector<unsigned> nullRuleArgs;

    inline bool operator<(const ForwardCacheKey &rhs) const {
      if (todiff < rhs.todiff)
        return true;
      if (rhs.todiff < todiff)
        return false;

      if (nullRuleArgs != rhs.nullRuleArgs)
        return nullRuleArgs < rhs.nullRuleArgs;

      if (retType < rhs.retType)
        return true;
      if (rhs.retType < retType)
        return false;

      if (std::lexicographical_compare(
              constant_args.begin(), constant_args.end(),
              rhs.constant_args.begin(), rhs.constant_args.end()))
        return true;
      if (std::lexicographical_compare(
              rhs.constant_args.begin(), rhs.constant_args.end(),
              constant_args.begin(), constant_args.end()))
        return false;

      if (subsequent_calls_may_write < rhs.subsequent_calls_may_write)
        return true;
      if (rhs.subsequent_calls_may_write < subsequent_calls_may_write)
        return false;

      if (subsequent_write_tags != rhs.subsequent_write_tags)
        return std::less<const llvm::MDNode *>()(subsequent_write_tags,
                                                  rhs.subsequent_write_tags);

      if (std::lexicographical_compare(
              overwritten_args.begin(), overwritten_args.end(),
              rhs.overwritten_args.begin(), rhs.overwritten_args.end()))
        return true;
      if (std::lexicographical_compare(
              rhs.overwritten_args.begin(), rhs.overwritten_args.end(),
              overwritten_args.begin(), overwritten_args.end()))
        return false;

      if (returnUsed < rhs.returnUsed)
        return true;
      if (rhs.returnUsed < returnUsed)
        return false;

      if (mode < rhs.mode)
        return true;
      if (rhs.mode < mode)
        return false;

      if (width < rhs.width)
        return true;
      if (rhs.width < width)
        return false;

      if (additionalType < rhs.additionalType)
        return true;
      if (rhs.additionalType < additionalType)
        return false;

      if (typeInfo < rhs.typeInfo)
        return true;
      if (rhs.typeInfo < typeInfo)
        return false;

      if (runtimeActivity < rhs.runtimeActivity)
        return true;
      if (rhs.runtimeActivity < runtimeActivity)
        return false;

      if (strongZero < rhs.strongZero)
        return true;
      if (rhs.strongZero < strongZero)
        return false;

      // equal
      return false;
    }
  };

  std::map<ForwardCacheKey, llvm::Function *> ForwardCachedFunctions;

  using BatchCacheKey = std::tuple<llvm::Function *, unsigned,
                                   std::vector<BATCH_TYPE>, BATCH_TYPE>;
  std::map<BatchCacheKey, llvm::Function *> BatchCachedFunctions;

  using TraceCacheKey =
      std::tuple<llvm::Function *, ProbProgMode, bool, TraceInterface *>;
  std::map<TraceCacheKey, llvm::Function *> TraceCachedFunctions;

  /// Create the reverse pass, or combined forward+reverse derivative function.
  ///  \p context the instruction which requested this derivative (or null).
  ///  \p augmented is the data structure created by prior call to an
  ///   augmented forward pass
  llvm::Function *CreatePrimalAndGradient(RequestContext context,
                                          const ReverseCacheKey &&key,
                                          TypeAnalysis &TA,
                                          const AugmentedReturn *augmented,
                                          bool omp = false);

  /// Create the forward (or forward split) mode derivative function.
  ///  \p context the instruction which requested this derivative (or null).
  ///  \p todiff is the function to differentiate
  ///  \p retType is the activity info of the return
  ///  \p constant_args is the activity info of the arguments
  ///  \p TA is the type analysis results
  ///  \p returnValue is whether the primal's return should also be returned
  ///  \p mode is the requested derivative mode
  ///  \p is whether we should free memory allocated here (and could be
  ///  accessed externally).
  ///  \p width is the vector width requested.
  ///  \p additionalArg is the type (or null) of an additional type in the
  ///  signature to hold the tape.
  ///  \p FnTypeInfo is the known types of the argument and returns
  ///  \p subsequent_calls_may_write denotes whether an instruction between
  ///  forward and reverse
  ///     may write to memory potentially read by this function.
  ///  \p _overwritten_args marks whether an argument may be rewritten
  ///  before loads in the generated function (and thus cannot be cached).
  ///  \p augmented is the data structure created by prior call to an
  ///   augmented forward pass
  ///  \p omp is whether this function is an OpenMP closure body.
  llvm::Function *
  CreateForwardDiff(RequestContext context, llvm::Function *todiff,
                    DIFFE_TYPE retType,
                    llvm::ArrayRef<DIFFE_TYPE> constant_args, TypeAnalysis &TA,
                    bool returnValue, DerivativeMode mode, bool freeMemory,
                    bool runtimeActivity, bool strongZero, unsigned width,
                    llvm::Type *additionalArg, const FnTypeInfo &typeInfo,
                    uint8_t subsequent_calls_may_write,
                    const std::vector<bool> _overwritten_args,
                    const AugmentedReturn *augmented, bool omp = false,
                    const llvm::MDNode *subsequent_write_tags = nullptr);

  /// Create a function batched in its inputs.
  ///  \p context the instruction which requested this batch (or null).
  ///  \p tobatch is the function to batch
  ///  \p width is the vector width requested.
  ///  \p arg_types denotes which arguments are batched.
  ///  \p ret_type denotes whether to batch the return.
  llvm::Function *CreateBatch(RequestContext context, llvm::Function *tobatch,
                              unsigned width,
                              llvm::ArrayRef<BATCH_TYPE> arg_types,
                              BATCH_TYPE ret_type);

  using TruncateCacheKey =
      std::tuple<llvm::Function *, FloatTruncation, unsigned>;
  std::map<TruncateCacheKey, llvm::Function *> TruncateCachedFunctions;
  llvm::Function *CreateTruncateFunc(RequestContext context,
                                     llvm::Function *tobatch,
                                     FloatTruncation truncation,
                                     TruncateMode mode);
  bool CreateTruncateValue(RequestContext context, llvm::Value *addr,
                           FloatRepresentation from, FloatRepresentation to,
                           bool isTruncate);

  /// Create a traced version of a function
  ///  \p context the instruction which requested this trace (or null).
  ///  \p totrace is the function to trace
  ///  \p sampleFunctions is a set of the functions to sample
  ///  \p observeFunctions is a set of the functions to observe
  ///  \p ActiveRandomVariables is a set of which variables are active
  ///  \p mode is the mode to use
  ///  \p autodiff is whether to also differentiate
  ///  \p interface specifies the ABI to use.
  llvm::Function *
  CreateTrace(RequestContext context, llvm::Function *totrace,
              const llvm::SmallPtrSetImpl<llvm::Function *> &sampleFunctions,
              const llvm::SmallPtrSetImpl<llvm::Function *> &observeFunctions,
              const llvm::StringSet<> &ActiveRandomVariables, ProbProgMode mode,
              bool autodiff, TraceInterface *interface);

  void clear();
};

extern "C" {
extern llvm::cl::opt<bool> looseTypeAnalysis;
extern llvm::cl::opt<bool> nonmarkedglobals_inactiveloads;
};

class GradientUtils;
bool shouldAugmentCall(llvm::CallInst *op, const GradientUtils *gutils);

bool legalCombinedForwardReverse(
    llvm::CallInst *origop,
    const std::map<llvm::ReturnInst *, llvm::StoreInst *> &replacedReturns,
    llvm::SmallVectorImpl<llvm::Instruction *> &postCreate,
    llvm::SmallVectorImpl<llvm::Instruction *> &userReplace,
    const GradientUtils *gutils,
    const llvm::SmallPtrSetImpl<const llvm::Instruction *>
        &unnecessaryInstructions,
    const llvm::SmallPtrSetImpl<llvm::BasicBlock *> &oldUnreachable,
    const bool subretused);

std::pair<llvm::SmallVector<llvm::Type *, 4>,
          llvm::SmallVector<llvm::Type *, 4>>
getDefaultFunctionTypeForAugmentation(llvm::FunctionType *called,
                                      bool returnUsed, DIFFE_TYPE retType,
                                      llvm::ArrayRef<DIFFE_TYPE> tys,
                                      unsigned width = 1);

std::pair<llvm::SmallVector<llvm::Type *, 4>,
          llvm::SmallVector<llvm::Type *, 4>>
getDefaultFunctionTypeForGradient(llvm::FunctionType *called,
                                  DIFFE_TYPE retType,
                                  llvm::ArrayRef<DIFFE_TYPE> tys,
                                  unsigned width = 1);

std::pair<llvm::SmallVector<llvm::Type *, 4>,
          llvm::SmallVector<llvm::Type *, 4>>
getDefaultFunctionTypeForGradient(llvm::FunctionType *called,
                                  DIFFE_TYPE retType, unsigned width = 1);

/// Whether \p Found, a type with which C or C++ returns a struct, holds in
/// memory the struct {Expected...} and nothing after it.
bool customReturnIs(const llvm::DataLayout &DL, llvm::Type *Found,
                    llvm::ArrayRef<llvm::Type *> Expected);

/// Store \p V and read the same bytes as a \p To, for a struct that the C ABI
/// returns as another type than the one in the source.
llvm::Value *reinterpretReturn(llvm::IRBuilder<> &B, const llvm::DataLayout &DL,
                               llvm::Value *V, llvm::Type *To);
#endif
