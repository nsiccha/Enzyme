//===- TypeAnalysis.h - Declaration of Type Analysis   ------------===//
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
// This file contains the declaration of Type Analysis, a utility for
// computing the underlying data type of LLVM values.
//
//===----------------------------------------------------------------------===//
#ifndef ENZYME_TYPE_ANALYSIS_H
#define ENZYME_TYPE_ANALYSIS_H 1

#include <cstdint>
#include <deque>

#include <llvm/Config/llvm-config.h>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"

#include "llvm/Analysis/TargetLibraryInfo.h"

#if LLVM_VERSION_MAJOR >= 16
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Transforms/Utils/ScalarEvolutionExpander.h"
#else
#include "SCEV/ScalarEvolution.h"
#include "SCEV/ScalarEvolutionExpander.h"
#endif

#include "llvm/IR/Constants.h"
#include "llvm/IR/InstVisitor.h"
#include "llvm/IR/ModuleSlotTracker.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Value.h"

#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/IR/Dominators.h"

#include "../Utils.h"
#include "TypeTree.h"

extern const llvm::StringMap<llvm::Intrinsic::ID> LIBM_FUNCTIONS;

/// The name f of a libm function that glibc also exports as __f_finite, and any
/// other name unchanged. A lookup of f's address can give either name.
static inline llvm::StringRef withoutFiniteAlias(llvm::StringRef str) {
  if (startsWith(str, "__") && endsWith(str, "_finite"))
    return str.substr(2, str.size() - 2 - 7);
  return str;
}

static inline bool isMemFreeLibMFunction(llvm::StringRef str,
                                         llvm::Intrinsic::ID *ID = nullptr) {
  llvm::StringRef ogstr = str;
  if (ID) {
    if (str == "llvm.enzyme.lifetime_start") {
      *ID = llvm::Intrinsic::lifetime_start;
      return false;
    }
    if (str == "llvm.enzyme.lifetime_end") {
      *ID = llvm::Intrinsic::lifetime_end;
      return false;
    }
  }
  str = withoutFiniteAlias(str);
  if (startsWith(str, "__fd_") && endsWith(str, "_1")) {
    str = str.substr(5, str.size() - 5 - 2);
  } else if (startsWith(str, "__nv_")) {
    str = str.substr(5, str.size() - 5);
  } else if (startsWith(str, "__ocml_")) {
    str = str.substr(7, str.size() - 7);
  } else if (startsWith(str, "air.")) {
    // Metal AIR math intrinsics, e.g. air.cos.f32, air.fast_tanh.f32.
    // Defense-in-depth alongside PreserveNVVM.cpp's Implements map: this
    // raw-name check works even in pipelines that don't run preserve-nvvm,
    // exactly as __nv_/__ocml_ above already do for CUDA/ROCm.
    str = str.substr(4, str.size() - 4);
    if (endsWith(str, ".f16") || endsWith(str, ".f32") || endsWith(str, ".f64"))
      str = str.substr(0, str.size() - 4);
    if (startsWith(str, "fast_"))
      str = str.substr(5, str.size() - 5);
  }
  if (LIBM_FUNCTIONS.find(str.str()) != LIBM_FUNCTIONS.end()) {
    if (ID)
      *ID = LIBM_FUNCTIONS.find(str.str())->second;
    return true;
  }
  if (endsWith(str, "f") || endsWith(str, "l") ||
      (startsWith(ogstr, "__nv_") && endsWith(str, "d"))) {
    if (LIBM_FUNCTIONS.find(str.substr(0, str.size() - 1).str()) !=
        LIBM_FUNCTIONS.end()) {
      if (ID)
        *ID = LIBM_FUNCTIONS.find(str.substr(0, str.size() - 1).str())->second;
      return true;
    }
  }
  if ((startsWith(ogstr, "__ocml_") &&
       (endsWith(str, "_f64") || endsWith(str, "_f32")))) {
    if (LIBM_FUNCTIONS.find(str.substr(0, str.size() - 4).str()) !=
        LIBM_FUNCTIONS.end()) {
      if (ID)
        *ID = LIBM_FUNCTIONS.find(str.substr(0, str.size() - 4).str())->second;
      return true;
    }
  }
  return false;
}

/// Struct containing all contextual type information for a
/// particular function call
struct FnTypeInfo {
  /// Function being analyzed
  llvm::Function *Function;

  FnTypeInfo(llvm::Function *fn) : Function(fn) {}
  FnTypeInfo(const FnTypeInfo &) = default;
  FnTypeInfo &operator=(FnTypeInfo &) = default;
  FnTypeInfo &operator=(FnTypeInfo &&) = default;

  /// Types of arguments
  std::map<llvm::Argument *, TypeTree> Arguments;

  /// Type of return
  TypeTree Return;

  /// The specific constant(s) known to represented by an argument, if constant
  std::map<llvm::Argument *, std::set<int64_t>> KnownValues;

  /// The set of known values val will take
  std::set<int64_t>
  knownIntegralValues(llvm::Value *val, const llvm::DominatorTree &DT,
                      std::map<llvm::Value *, std::set<int64_t>> &intseen,
                      llvm::ScalarEvolution &SE) const;
};

static inline bool operator<(const FnTypeInfo &lhs, const FnTypeInfo &rhs) {

  if (lhs.Function < rhs.Function)
    return true;
  if (rhs.Function < lhs.Function)
    return false;

  if (lhs.Return < rhs.Return)
    return true;
  if (rhs.Return < lhs.Return)
    return false;

  for (auto &arg : lhs.Function->args()) {
    {
      auto foundLHS = lhs.Arguments.find(&arg);
      assert(foundLHS != lhs.Arguments.end());
      auto foundRHS = rhs.Arguments.find(&arg);
      assert(foundRHS != rhs.Arguments.end());
      if (foundLHS->second < foundRHS->second)
        return true;
      if (foundRHS->second < foundLHS->second)
        return false;
    }

    {
      auto foundLHS = lhs.KnownValues.find(&arg);
      assert(foundLHS != lhs.KnownValues.end());
      auto foundRHS = rhs.KnownValues.find(&arg);
      assert(foundRHS != rhs.KnownValues.end());
      if (foundLHS->second < foundRHS->second)
        return true;
      if (foundRHS->second < foundLHS->second)
        return false;
    }
  }
  // equal;
  return false;
}

class TypeAnalyzer;
class TypeAnalysis;
class EnzymeLogic;

/// A holder class representing the results of running TypeAnalysis
/// on a given function
class TypeResults {
public:
  TypeAnalyzer *analyzer;

public:
  TypeResults(std::nullptr_t);
  TypeResults(TypeAnalyzer &analyzer);
  ConcreteType intType(size_t num, llvm::Value *val, llvm::Instruction *I,
                       GradientUtils *gutils = nullptr,
                       llvm::IRBuilder<> *BuilderIfShouldErr = nullptr,
                       bool pointerIntSame = false) const;
  /// The type of the first number in the first \p num bytes of \p val.
  llvm::Type *addingType(size_t num, llvm::Value *val, size_t start = 0) const;

  /// The first byte and the type of each number in \p val of which a part lies
  /// in the bytes from \p start to before \p end.
  llvm::SmallVector<std::pair<size_t, llvm::Type *>, 2>
  numbersIn(llvm::Value *val, size_t start, size_t end) const;

  /// Returns whether in the first num bytes there is pointer, int, float, or
  /// none If pointerIntSame is set to true, then consider either as the same
  /// (and thus mergable)
  ConcreteType firstPointer(size_t num, llvm::Value *val, llvm::Instruction *I,
                            GradientUtils *gutils = nullptr,
                            llvm::IRBuilder<> *BuilderIfShouldErr = nullptr,
                            bool pointerIntSame = false) const;

  /// The TypeTree of a particular Value
  const TypeTree &query(llvm::Value *val) const;

  /// Return the TypeTree from `!enzyme_truetype` metadata on `val` if present,
  /// otherwise fall back to `query(val)`.
  TypeTree queryOrTrueType(llvm::Value *val) const;

  /// Whether any part of the top level register can contain a float
  ///   e.g. { i64, float } can contain a  float, but { i64, i8* } would not.
  //    Of course, here we compute with type analysis rather than llvm type
  // The flag `anythingIsFloat` specifies whether an anything should
  // be considered a float.
  bool anyFloat(llvm::Value *val, bool anythingIsFloat = true) const;

  /// Whether any part of the data written by a store can contain a float.
  bool anyFloat(llvm::StoreInst *SI, bool anythingIsFloat = true) const;

  /// Whether all of the top level register is known to contain float data
  bool allFloat(llvm::Value *val) const;

  /// Whether any part of the top level register can contain a pointer
  ///   e.g. { i64, i8* } can contain a pointer, but { i64, float } would not.
  //    Of course, here we compute with type analysis rather than llvm type
  bool anyPointer(llvm::Value *val) const;

  /// The TypeInfo calling convention
  FnTypeInfo getAnalyzedTypeInfo() const;

  /// The Type of the return
  TypeTree getReturnAnalysis() const;

  /// Prints all known information
  void dump(llvm::raw_ostream &ss = llvm::errs()) const;

  /// The set of values val will take on during this program
  std::set<int64_t> knownIntegralValues(llvm::Value *val) const;

  FnTypeInfo getCallInfo(llvm::CallBase &CI, llvm::Function &fn) const;

  llvm::Function *getFunction() const;
};

/// What type analysis knows about each value so far.
///
/// A trial analysis (TypeAnalyzer::runPHIHypotheses) starts from everything the
/// analysis that makes it knows, but looks at little of it. An entry it has not
/// looked at yet is therefore answered from that analysis, and only copied once
/// the trial asks for it: a trial costs what it looks at, not the size of the
/// function.
class ValueTypes {
  /// The type of a value, and whether something accessed it since it was
  /// settled
  struct Entry : TypeTree {
    bool touched = false;

    Entry() = default;
    Entry(const TypeTree &types) : TypeTree(types) {}
  };
  using Map = std::map<llvm::Value *, Entry>;

  Map entries;
  const ValueTypes *base = nullptr;
  /// Every value whose entry is touched, and others. Not kept with a base.
  llvm::SmallVector<llvm::Value *, 0> maybeTouched;

public:
  using const_iterator = Map::const_iterator;

  /// Answer from Base, which must outlive this, what this has no entry for
  void startFrom(const ValueTypes &Base) { base = &Base; }

  /// The entry of V, for reading or changing it
  TypeTree &operator[](llvm::Value *V) {
    auto found = findOrInherit(V);
    if (found == entries.end())
      found = entries.emplace(V, Entry()).first;
    Entry &entry = found->second;
    if (!entry.touched && !base) {
      entry.touched = true;
      maybeTouched.push_back(V);
    }
    return entry;
  }

  const_iterator find(llvm::Value *V) { return findOrInherit(V); }

  /// Only for a V that the base has no entry for
  void erase(llvm::Value *V) {
    assert(!base || !base->entries.count(V));
    entries.erase(V);
  }

  /// The entries this holds itself, without those only its base has
  const_iterator begin() const { return entries.begin(); }
  const_iterator end() const { return entries.end(); }

  /// The values whose entry was accessed since it was last settled
  llvm::ArrayRef<llvm::Value *> getTouched() {
    llvm::sort(maybeTouched, std::less<llvm::Value *>());
    maybeTouched.erase(std::unique(maybeTouched.begin(), maybeTouched.end()),
                       maybeTouched.end());
    llvm::erase_if(maybeTouched, [&](llvm::Value *V) {
      auto found = entries.find(V);
      return found == entries.end() || !found->second.touched;
    });
    return maybeTouched;
  }

  void settle(llvm::Value *V) {
    auto found = entries.find(V);
    if (found != entries.end())
      found->second.touched = false;
  }

private:
  Map::iterator findOrInherit(llvm::Value *V) {
    auto found = entries.find(V);
    if (found != entries.end() || !base)
      return found;
    auto inherited = base->entries.find(V);
    if (inherited == base->entries.end())
      return found;
    const TypeTree &types = inherited->second;
    return entries.emplace(V, Entry(types)).first;
  }
};

/// Helper class that computes the fixed-point type results of a given function
class TypeAnalyzer : public llvm::InstVisitor<TypeAnalyzer> {
public:
  /// Cache of metadata indices, for faster printing.
  /// Only initialized if EnzymePrintType is true
  std::shared_ptr<llvm::ModuleSlotTracker> MST;

  /// List of value's which should be re-analyzed now with new information
  llvm::SetVector<llvm::Value *, std::deque<llvm::Value *>> workList;

  const llvm::SmallPtrSet<llvm::BasicBlock *, 4> notForAnalysis;

private:
  /// Tell TypeAnalyzer to reanalyze this value
  void addToWorkList(llvm::Value *val);

  /// Map of Value to known integer constants that it will take on
  std::map<llvm::Value *, std::set<int64_t>> intseen;

  std::map<llvm::Value *, std::pair<bool, bool>> mriseen;
  std::map<llvm::Value *, std::pair<bool, bool>> mriseenOffsets;
  bool mustRemainInteger(llvm::Value *val, bool *returned = nullptr,
                         bool offsetsIntoObjects = false);

  /// For each callee whose arguments mustRemainInteger followed, the blocks
  /// that the callee's own type analysis skips (its notForAnalysis)
  std::map<llvm::Function *, llvm::SmallPtrSet<llvm::BasicBlock *, 4>>
      calleeNotForAnalysis;
  bool cannotReturn(llvm::BasicBlock *BB);
  void refineAggregateIntegerFields(llvm::Value *Agg, TypeTree &dt);

  /// Whether \p gep yields a pointer if its pointer operand is one
  bool gepKeepsPointer(llvm::GEPOperator &gep);

  /// The type of the address that \p phi carries around a loop, or an unknown
  /// type if this does not prove that it carries one
  TypeTree carriedAddress(llvm::PHINode &phi);

public:
  /// Calling context
  const FnTypeInfo fntypeinfo;

  /// Calling TypeAnalysis to be used in the case of calls to other
  /// functions
  TypeAnalysis &interprocedural;

  /// Directionality of checks
  uint8_t direction;

  /// Whether an inconsistent update has been found
  /// This will only be set when direction != Both, erring otherwise
  bool Invalid;

  llvm::PHINode *PHIRecur;

  // propagate from instruction to operand
  static constexpr uint8_t UP = 1;
  // propagate from operand to instruction
  static constexpr uint8_t DOWN = 2;
  static constexpr uint8_t BOTH = UP | DOWN;

  /// Intermediate conservative, but correct Type analysis results
  ValueTypes analysis;

  llvm::TargetLibraryInfo &TLI;
  llvm::DominatorTree &DT;
  llvm::PostDominatorTree &PDT;

  llvm::LoopInfo &LI;
  llvm::ScalarEvolution &SE;

  FnTypeInfo getCallInfo(llvm::CallBase &CI, llvm::Function &fn);

  TypeAnalyzer(TypeAnalysis &TA);

  TypeAnalyzer(const FnTypeInfo &fn, TypeAnalysis &TA,
               uint8_t direction = BOTH);

  TypeAnalyzer(const FnTypeInfo &fn, TypeAnalysis &TA,
               const llvm::SmallPtrSetImpl<llvm::BasicBlock *> &notForAnalysis,
               const TypeAnalyzer &Prev, uint8_t direction = BOTH,
               llvm::PHINode *PHIRecur = nullptr);

  /// Get the current results for a given value
  const TypeTree &getAnalysis(llvm::Value *Val);

  /// Add additional information to the Type info of val, readding it to the
  /// work queue as necessary
  void updateAnalysis(llvm::Value *val, TypeTree data, llvm::Value *origin);

  /// Analyze type info given by the arguments, possibly adding to work queue
  void prepareArgs();

  /// Analyze type info given by the TBAA, possibly adding to work queue
  void considerTBAA();

  /// Run the interprocedural type analysis starting from this function
  void run();

  /// Follow each number that an integer holds through the operators that leave
  /// it whole. If it is stored, passed or returned as part of an integer, its
  /// derivative would be lost without a message: that is a conflict.
  void checkPackedNumbers();

  /// Hypothesize that undefined phi's are integers and try to prove
  /// that they are really integral
  void runPHIHypotheses();

  /// Take over what trial, a trial analysis which assumed a type of phi and
  /// proved it, found: that phi has the type Result, and what follows from it
  void acceptHypothesis(llvm::PHINode *phi, const TypeTree &Result,
                        TypeAnalyzer &trial);

  /// Type the memory copies (memcpy, memmove) whose first element no access
  /// in reach types, from the type their pointers were declared to point to.
  /// Inside a function that only moves a buffer, such as a copy constructor
  /// that is not inlined, nothing reads or writes the elements, and the
  /// declaration is all there is. Returns whether a type was added.
  bool considerDeclaredPointees();

  /// The type at the start of what \p Ptr was declared to point to, or
  /// Unknown. The declaration is the TBAA of a load that produced the pointer
  /// or of a store that put it in memory (clang 20 and later, "p1 double").
  /// It is looked for through casts, on the phis and selects the pointer
  /// flows into and, if those give none, on every value a phi or select
  /// chooses from, which must then agree.
  ConcreteType declaredPointee(llvm::Value *Ptr);

  /// Type as Anything each integer load that nothing else types and that
  /// reads only bytes the declared type of a stack object leaves as padding
  /// (an alloca, a byval argument, or a stack slot that preprocessing moved
  /// to the heap, marked enzyme_fromstack). Splitting a copy of a record, SROA
  /// gives such bytes a load of their own, for instance the four bytes
  /// between the pointer and the int64_t of {double *, int64_t} on wasm32.
  /// No access types them, and the value moves no derivative. Returns
  /// whether a type was added.
  bool considerPaddingLoads();

private:
  bool paddingLoadsConsidered = false;
  /// What the loads and stores of one pointer declare it to point to, and
  /// the phis, selects and casts that pointer is an operand of.
  struct PointerDeclaration {
    ConcreteType Type = BaseType::Unknown;
    bool Conflict = false;
    llvm::SmallVector<llvm::Value *, 2> Merges;
  };
  std::map<llvm::Value *, PointerDeclaration> pointerDeclarations;
  std::map<llvm::Value *, ConcreteType> declaredPointees;
  bool declaredPointeesConsidered = false;
  const PointerDeclaration &pointerDeclaration(llvm::Value *Ptr);

public:
  /// During a PHI hypothesis run (\c PHIRecur), check whether \p Ptr,
  /// dereferenced (or freed) by \p I, has \c PHIRecur as its base pointer and a
  /// concrete non-pointer type. If so, set \c Invalid and return false to skip
  /// the operation; otherwise return true.
  bool checkHypothesisPointerOperand(llvm::Value *Ptr, llvm::Instruction *I);

  /// Whether the store \p I of the pointer \p V goes through a field the
  /// frontend declared as a type-erased pointer (a `void *`), so that objects
  /// of different layouts can be held through it.
  bool typeErasedPointerSlot(llvm::Instruction &I, llvm::Value *V);

  /// Whether a conflict just found, which would otherwise stop the analysis,
  /// is left to a later memoryRetry step of the query under way instead (see
  /// TypeAnalysis::analyzeFunction). The caller then returns at once.
  bool deferConflict();

  /// Whether the type of the first byte of V, an integer of type T, stands for
  /// all of it. That of a byte without a type may turn out to be another one.
  /// Then there is a conflict, and the query starts again byte by byte.
  bool takesFirst(const llvm::DataLayout &dl, llvm::Type *T, const TypeTree &V);

  void visitValue(llvm::Value &val);

  void visitConstantExpr(llvm::ConstantExpr &CE);

  void visitCmpInst(llvm::CmpInst &I);

  void visitAllocaInst(llvm::AllocaInst &I);

  void visitLoadInst(llvm::LoadInst &I);

  void visitStoreInst(llvm::StoreInst &I);

  void visitGetElementPtrInst(llvm::GetElementPtrInst &gep);

  void visitGEPOperator(llvm::GEPOperator &gep);

  void visitPHINode(llvm::PHINode &phi);

  void visitTruncInst(llvm::TruncInst &I);

  void visitZExtInst(llvm::ZExtInst &I);

  void visitSExtInst(llvm::SExtInst &I);

  void visitAddrSpaceCastInst(llvm::AddrSpaceCastInst &I);

  void visitFPExtInst(llvm::FPExtInst &I);

  void visitFPTruncInst(llvm::FPTruncInst &I);

  void visitFPToUIInst(llvm::FPToUIInst &I);

  void visitFPToSIInst(llvm::FPToSIInst &I);

  void visitUIToFPInst(llvm::UIToFPInst &I);

  void visitSIToFPInst(llvm::SIToFPInst &I);

  void visitPtrToIntInst(llvm::PtrToIntInst &I);

  void visitIntToPtrInst(llvm::IntToPtrInst &I);

  void visitBitCastInst(llvm::BitCastInst &I);

#if LLVM_VERSION_MAJOR >= 10
  void visitFreezeInst(llvm::FreezeInst &I);
#endif

  void visitSelectInst(llvm::SelectInst &I);

  void visitExtractElementInst(llvm::ExtractElementInst &I);

  void visitInsertElementInst(llvm::InsertElementInst &I);

  void visitShuffleVectorInst(llvm::ShuffleVectorInst &I);

  void visitExtractValueInst(llvm::ExtractValueInst &I);

  void visitInsertValueInst(llvm::InsertValueInst &I);

  void visitAtomicRMWInst(llvm::AtomicRMWInst &I);
  void visitAtomicCmpXchgInst(llvm::AtomicCmpXchgInst &I);

  void visitBinaryOperator(llvm::BinaryOperator &I);
  void visitBinaryOperation(const llvm::DataLayout &DL, llvm::Type *T,
                            llvm::Instruction::BinaryOps, llvm::Value *Args[2],
                            TypeTree &Ret, TypeTree &LHS, TypeTree &RHS,
                            llvm::Instruction *I);

  void visitIPOCall(llvm::CallBase &call, llvm::Function &fn);

  void visitCallBase(llvm::CallBase &call);

  void visitMemTransferInst(llvm::MemTransferInst &MTI);
  void visitMemTransferCommon(llvm::CallBase &MTI);

  void visitIntrinsicInst(llvm::IntrinsicInst &II);

  TypeTree getReturnAnalysis();

  void dump(llvm::raw_ostream &ss = llvm::errs());

  std::set<int64_t> knownIntegralValues(llvm::Value *val);

  // TODO handle fneg on LLVM 10+
};

/// Full interprocedural TypeAnalysis
class TypeAnalysis {
public:
  EnzymeLogic &Logic;
  TypeAnalysis(EnzymeLogic &Logic) : Logic(Logic) {}
  /// Map of custom function call handlers
  llvm::StringMap<
      std::function<bool(int /*direction*/, TypeTree & /*returnTree*/,
                         llvm::ArrayRef<TypeTree> /*argTrees*/,
                         llvm::ArrayRef<std::set<int64_t>> /*knownValues*/,
                         llvm::CallBase * /*call*/, TypeAnalyzer *)>>
      CustomRules;

  /// Map of possible query states to TypeAnalyzer intermediate results
  std::map<FnTypeInfo, std::shared_ptr<TypeAnalyzer>> analyzedFunctions;

  /// Whether a module's TBAA names pointer types after their pointee
  /// (see namesPointeesInTBAA)
  std::map<const llvm::Module *, bool> pointeeNamingTBAA;

  /// Whether the TBAA of \p M names pointer types after their pointee, as
  /// Clang 20 and later do unless built with -fno-pointer-tbaa. In such a
  /// module an access the frontend tags `any pointer` reads or writes a
  /// pointer whose pointee it does not name: a `void *`, a function pointer
  /// or a pointer to a record without a name.
  bool namesPointeesInTBAA(const llvm::Module &M);

  /// Analyze a particular function, returning the results.
  ///
  /// Type analysis keeps one summary of the memory a pointer reaches, so a
  /// place that holds pointers to objects of different layouts over time
  /// (a `void *` field of a list's nodes) merges their layouts and raises a
  /// conflict. When a query that no other analysis started raises one, it is
  /// answered again from the start at the next memoryRetry step, up to step
  /// 2, and the conflict is reported only if the last step raises one too. A
  /// query the analysis accepts never retries, so its result is the ordinary
  /// one.
  ///
  /// An integer that holds a number beside another integer raises one as well
  /// where the other integer's type was known first and taken for that of the
  /// whole. Such a query is answered byte by byte (byByte) before it goes on.
  TypeResults analyzeFunction(const FnTypeInfo &fn);

  /// How far memory is summarised for the query under way: 0 is the ordinary
  /// analysis; from step 1, storing a value records in memory only what kind
  /// each stored byte holds (a float, an integer, a pointer) and not what a
  /// pointer stored there points to; at step 2, loading a value exchanges
  /// only that with memory too.
  unsigned memoryRetry = 0;

  /// Whether the type of the first bytes of an integer says nothing about its
  /// other bytes while their type is not known, in the query under way
  bool byByte = false;

  /// Whether an analysis took the type of the first bytes of an integer for
  /// that of bytes without a type
  bool tookPart = false;

  /// Whether an analysis under way raised a conflict that a later step may
  /// answer: every analyzer then stops, and the query that started them is
  /// answered again (see analyzeFunction).
  bool retryPending = false;

  /// The attempts at a query: how each summarises memory, and whether it goes
  /// byte by byte. Those that do are made only after tookPart.
  struct Attempt {
    unsigned memoryRetry;
    bool byByte;
  };
  static constexpr unsigned numAttempts = 5;
  static const Attempt attempts[numAttempts];

  /// The attempt under way
  unsigned attempt = 0;

  /// The attempt after the one under way, 0 if there is none
  unsigned nextAttempt() const;

  /// The analyses of the attempts after the first, kept apart from the
  /// ordinary ones
  std::map<FnTypeInfo, std::shared_ptr<TypeAnalyzer>>
      retriedFunctions[numAttempts - 1];

  /// The attempt that answered each query that needed a retry
  std::map<FnTypeInfo, unsigned> retriedQueries;

  /// The analyses that retryPending stopped before they finished
  std::vector<FnTypeInfo> abandonedQueries;

  /// How many analyzeFunction calls are under way
  unsigned queryDepth = 0;

  /// The analyses that answered \p fn, a query analyzeFunction answered
  const std::map<FnTypeInfo, std::shared_ptr<TypeAnalyzer>> &
  analysesOf(const FnTypeInfo &fn) const;

  /// The attempt that answered \p fn, a query analyzeFunction answered
  unsigned retryStepOf(const FnTypeInfo &fn) const;
  const Attempt &attemptOf(const FnTypeInfo &fn) const {
    return attempts[retryStepOf(fn)];
  }

  /// Clear existing analyses
  void clear();

private:
  /// Analyze a particular function in the attempt under way
  TypeResults analyzeFunctionAtStep(const FnTypeInfo &fn);
};

TypeTree defaultTypeTreeForLLVM(llvm::Type *ET, llvm::Instruction *I,
                                bool intIsPointer = true);
FnTypeInfo preventTypeAnalysisLoops(const FnTypeInfo &oldTypeInfo_,
                                    llvm::Function *todiff);
#endif
