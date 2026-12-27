//===- BatchedRules.h - Custom rules called once per shadow ---------------===//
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
//
// A custom derivative rule registered from C or C++
// (__enzyme_register_gradient_<f>, __enzyme_register_derivative_<f>) takes one
// shadow per argument. Where several shadows are differentiated at once
// (enzyme_width), Enzyme passes those of an argument as one array. The
// functions here build the function between the two: it takes the arrays, calls
// the rule once per shadow, and returns what the calls returned as arrays.
//
// Each call also computes the original result again. That gives the same as one
// call for each shadow with the rest of the program in between only under some
// conditions (see BatchedRule), which are checked here. A rule that overwrites
// its input, whose output may overlap an input, or that keeps a derivative
// where all shadows find it, is an error rather than a wrong derivative.
//
// For such a rule a program can register a version that takes all shadows and
// is called once, with the text "width_<n>" behind the functions:
//
//   void* square_augment2(double* x, double* dx1, double* dx2);
//   void  square_reverse2(double* x, double* dx1, double* dx2, void* tape);
//   void* __enzyme_register_gradient_square2[] = {
//       (void*)square, (void*)square_augment2, (void*)square_reverse2,
//       (void*)"width_2"};
//
// The shadows of a parameter come directly after it, and what the rule returns
// for each shadow has the same order: struct { double x[2], y[2]; } for the
// gradients of two numbers. takeShadowArrays makes the function that Enzyme
// calls, which takes the shadows of a parameter as one array.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_BATCHED_RULES_H
#define ENZYME_BATCHED_RULES_H

#include <limits>
#include <string>
#include <tuple>
#include <vector>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Twine.h"
#include "llvm/IR/Function.h"

#include "Utils.h"

class EnzymeLogic;

/// A distance in bytes: Start, or if Step is not 0 any that differs from it by
/// a multiple of Step.
struct ByteOffset {
  int64_t Start = 0;
  int64_t Step = 0;

  static ByteOffset any() { return {0, 1}; }
  bool operator==(const ByteOffset &RHS) const {
    return Start == RHS.Start && Step == RHS.Step;
  }
};

/// Memory that a custom rule accesses.
struct RuleMemory {
  enum KindTy {
    // Memory that every call of the rule shares.
    /// What an argument of the original function points to.
    Argument,
    /// What a pointer that the program stored there, or in a global variable,
    /// or further on, points to.
    Loaded,
    /// A global variable that is not constant.
    Global,
    /// Memory at an address that is not followed. It can be any. If Arg is not
    /// 0, the program gave the address as the integer parameter Arg - 1.
    Unknown,
    // Memory that no other call of the rule accesses, or that none writes.
    /// What the shadow of argument Arg - 1 points to, or if Arg is 0, what the
    /// shadows point to further on.
    Shadow,
    Tape,
    /// The original result, and what the program stored in its memory after the
    /// augmented forward pass returned it.
    Original,
    Local,
    Constant,
    /// No memory: a number that is held where a pointer could be.
    Number,
  } Kind;
  /// The number of the argument (Argument, Loaded), or of the piece of memory
  /// in BatchedRule::Tape (Tape).
  unsigned Arg = 0;
  /// The variable (Global, and Loaded if it is not from an argument), the
  /// instruction that allocates it or the byval parameter (Local), the variable
  /// or function (Constant), for which null is a null pointer, or the function
  /// that accesses the memory, if it is not visible (Unknown).
  const llvm::Value *Object = nullptr;
  /// Where in the argument or variable the pointer is that leads there
  /// (Loaded).
  ByteOffset From = {};

  bool isShared() const { return Kind <= Unknown; }
  bool operator==(const RuleMemory &RHS) const { return key() == RHS.key(); }
  bool operator<(const RuleMemory &RHS) const { return key() < RHS.key(); }

private:
  std::tuple<int, unsigned, const llvm::Value *, int64_t, int64_t> key() const {
    return {Kind, Arg, Object, From.Start, From.Step};
  }
};

/// Some bytes of a piece of memory.
struct ByteRange {
  static constexpr int64_t AnySize = std::numeric_limits<int64_t>::max();
  ByteOffset From = {};
  int64_t Size = AnySize;
};

/// A pointer that a value or a piece of memory holds.
struct HeldPointer {
  /// Where it is held.
  ByteOffset At;
  /// What it points to, and where in it.
  RuleMemory To;
  ByteOffset Offset;
  /// An integer that the program has in memory or passes. It is a pointer only
  /// if the rule uses it as one.
  bool Guess = false;
  /// The integer that the rule stored, or the instruction that copied it there
  /// with others, and where in memory that has stored the first.
  const llvm::Value *Int = nullptr;
  ByteOffset First = {};

  bool operator==(const HeldPointer &RHS) const {
    return At == RHS.At && To == RHS.To && Offset == RHS.Offset &&
           Guess == RHS.Guess && Int == RHS.Int && First == RHS.First;
  }
};

/// What is known of a function that calls a custom rule once per shadow.
///
/// For one shadow after the other, the program runs the rule once for each, and
/// everything else in between. That the calls for all shadows directly after
/// each other do the same follows from this:
/// - No call reads shared memory that the previous call has written.
/// - What a call leaves in shared memory does not depend on its shadow. So the
///   memory is the same after all calls as after one, whatever reads it then.
/// - What a call hands out as a shadow is its own, or constant data, or what
///   the original gets at the same place.
/// - Memory that a call allocates for the original result, or leaves in shared
///   memory, is not used by its shadow or its reverse pass, except to free it
///   at an address in the tape. The program gets only that of one call.
///
/// Anything that is not known to be right counts as wrong. So a pass may call
/// only functions that are visible or known by name, or that get and return
/// only numbers and access no memory.
///
/// Assumed is that these are no addresses: a floating-point number and what is
/// where the original has one, and in the tape, in a list or in memory of the
/// shadow that has no counterpart in the original also an integer that the
/// program declares with fewer bits than an address, one that the rule has
/// multiplied, and the distance of two addresses that are members of the same
/// argument or object of the program.
///
/// A number that depends on what the program has can also say where in one of
/// its arrays the memory for a shadow is. So each integer that a shadow has
/// when the rule returns has to be the one in the original at the same place, a
/// copy of what the program has there behind the original, or a constant that
/// every call leaves there. That is not checked
/// - in memory that the shadow has where the original has none,
/// - if the rule changes the number only in the original,
/// - if a pass reads the number from the shadow, where it has stored none
///   itself, as the reverse pass can,
/// - if the reverse pass only clears it, in some calls,
/// - if some calls clear it by a memset, which can be for floating-point
///   numbers beside it,
/// - in an element of an array which the program chooses, unless that is an
///   object of which the shadow gets only the address, and there not for a
///   constant,
/// - where the shadow gets an address further on in a list than the original,
/// - if two arguments lead to the same object of the program, and the rule sets
///   the number through both,
/// - in memory of a size that the program chooses, if some calls do not set it,
/// - in an object further on in a shadow argument, if some calls set it to a
///   constant, as the program can have a list of any length there.
/// The same holds for an integer that is stored as a pointer, and for a pointer
/// of the program that a shadow gets.
///
/// An integer that can be an address is such a number as well, unless it is
/// always zero or one address that something moves or aligns. So these are
/// checked, too: how far two addresses in the rule's own memory are apart, like
/// the size of a vector that grows, the lowest bits of an address, and what is
/// added, as an integer, to an address that can be null. Two sizes are known to
/// be the same if the same numbers are added to the addresses after the same
/// tests, beginning in objects that are beside each other in the original and
/// the shadow. What is in a list is not compared where only its size is stored,
/// which is how far two addresses in the same object are apart.
///
/// Undefined behaviour is not checked. That includes any number other than zero
/// that is added to a null pointer, also where Clang's -fwrapv-pointer or a
/// getelementptr without inbounds defines the result.
///
/// Assumed is also that a shadow with the address of the original means a
/// constant, in all calls or in none, which the rule does not use as a
/// derivative.
struct BatchedRule {
  /// A case where that does not hold.
  struct Conflict {
    enum KindTy {
      /// A pass may read what its own call for the previous shadow wrote.
      Calls,
      /// A pass leaves something in Written that depends on the shadow.
      Leaves,
      /// A pass gives a shadow the address of Written, which is shared.
      SharedShadow,
      /// A pass copies to a shadow what may be such an address.
      Copied,
      /// A pass stores in a shadow a number that the original does not get.
      OtherNumber,
      /// A shadow refers to memory allocated for the original result.
      OriginalInShadow,
      /// The reverse pass uses memory allocated for the original result.
      OriginalInReverse,
      /// The pass is too large to find out.
      Size,
    } Kind;
    /// The pass and its function, for the error.
    std::string Pass;
    RuleMemory Written;
    RuleMemory Read;
  };
  llvm::SmallVector<Conflict, 1> Conflicts;

  // What an augmented forward pass leaves for the reverse pass.

  /// Where the reverse pass can find pointers.
  enum RootTy {
    /// In the tape itself.
    Returned,
    /// In the shadows.
    Shadows,
    /// In any memory, stored through an address that is not followed.
    AnyMemory,
    NumRoots
  };
  /// The pointers in each of these, and after them those in each piece of
  /// memory that can be reached from there, which RuleMemory::Tape numbers.
  /// Empty if unknown.
  std::vector<llvm::SmallVector<HeldPointer, 2>> Tape;
  /// Whether the program can reach a piece of memory in Tape from the original
  /// result or from its own memory, or from a shadow.
  std::vector<bool> Given, InShadow;
  /// Whether it is one piece, and not several from the same instruction.
  std::vector<bool> One;
  /// Where a piece of memory in Tape holds something that depends on the
  /// shadow, and whether the tape itself does.
  std::vector<llvm::SmallVector<ByteRange, 1>> Varying;
  bool ReturnsVarying = true;
  /// For each argument of the original function, whether the pass does more
  /// with the address than to access memory.
  llvm::SmallVector<bool, 4> Escapes;
};

/// One value that the function for one shadow returns.
struct BatchedRuleResult {
  /// Its index in the returned struct, or -1 for the whole returned value.
  int Index;
  /// Whether each shadow has its own, or all calls return the same.
  bool PerShadow;
};

/// Whether the custom rule of \p F for forward mode, or else for reverse and
/// split mode, already takes the shadows of an argument as an array of
/// \p Width, as a rule written in LLVM IR can.
bool ruleTakesShadowArrays(const llvm::Function &F, bool Forward,
                           unsigned Width);

/// The function registered for \p F as \p Kind, if any.
llvm::Function *registeredRule(const llvm::Function &F, llvm::StringRef Kind);

/// The metadata of \p F that names its custom rule for \p Width shadows: \p
/// Kind itself, or "<Kind>_<Width>" if one is registered for that number of
/// shadows.
std::string ruleKind(const llvm::Function &F, llvm::StringRef Kind,
                     unsigned Width);

/// The attributes of parameter `i` that decide where its argument is passed,
/// such as `byval` for a struct that the caller copies to the stack. If a call
/// and the function it calls disagree on them, the function reads its argument
/// from a place where the call did not put it.
llvm::SmallVector<llvm::Attribute, 2>
getPassingAttributes(const llvm::AttributeList &AL, unsigned i);

/// The type that \p F has for parameter \p Idx of \p Rule, the augmented
/// forward pass or the reverse pass (\p Mode) of its custom rule for \p Width
/// shadows. It is not a parameter through which the rule returns a struct. \p
/// ByVal is that of F if F gets the address of a copy of a struct. Null, and
/// why in \p Error, if this parameter is not one of F, a shadow or the
/// derivative of the result.
llvm::Type *ruleParameterType(const llvm::Function &F,
                              const llvm::Function &Rule, DerivativeMode Mode,
                              unsigned Width, unsigned Idx,
                              const llvm::Argument *&ByVal, std::string &Error);

/// Inline the functions that \p Rule, a copy of a custom rule, calls.
void inlineRuleCalls(llvm::Function &Rule, llvm::TargetLibraryInfo &TLI);

/// The name of the function that was registered as \p Rule, for an error.
std::string ruleName(const llvm::Function &Rule);

/// The name that the program gives parameter \p Idx of \p F, empty if it is not
/// known.
std::string declaredName(const llvm::Function &F, unsigned Idx);

/// How an error calls parameter \p Idx of \p F.
std::string parameterName(const llvm::Function &F, unsigned Idx);

/// The numbers of shadows for which \p F has a rule of its own of \p Kind.
llvm::SmallVector<unsigned, 2> ruleWidths(const llvm::Function &F,
                                          llvm::StringRef Kind);

/// The numbers of shadows, as "2" or "2 and 3", for which alone \p F has a rule
/// of \p Kind, if it has none for \p Width. Else empty.
std::string ruleOnlyForWidths(const llvm::Function &F, llvm::StringRef Kind,
                              unsigned Width);

/// Create a function that calls \p Rule, a custom rule of \p F written in C or
/// C++ for \p Width shadows, and takes the shadows of each argument as an
/// array.
/// \p Mode says which one it is: the augmented forward pass
/// (ReverseModePrimal), the reverse pass (ReverseModeGradient), or the forward
/// derivative (ForwardMode, ForwardModeSplit). \p NumberShadows says whether an
/// augmented forward pass also returns the shadows of a number, as it does
/// before a forward derivative. Null, and why in \p Error, if the rule does not
/// have the parameters or the result for that.
llvm::Function *takeShadowArrays(llvm::Function &F, llvm::Function &Rule,
                                 DerivativeMode Mode, bool NumberShadows,
                                 unsigned Width, std::string &Error);

/// The parameters of the derivative of a function for one shadow: for each the
/// argument of the original function it is, or -1 if it belongs to the shadow.
/// The derivative return and the tape, if any, follow them.
llvm::SmallVector<int, 8>
batchedRuleParameters(llvm::ArrayRef<DIFFE_TYPE> ConstantArgs, bool DiffeRet,
                      bool Tape);

/// Create a function that calls \p Rule, the custom rule of \p F for one
/// shadow, for \p Width shadows. \p Parameters is as batchedRuleParameters
/// returns it. It returns \p Results in order: a struct of them if
/// \p ReturnStruct or if there are several, else the only one or void.
llvm::Function *createBatchedRule(llvm::Function &F, llvm::Function &Rule,
                                  llvm::ArrayRef<int> Parameters,
                                  llvm::ArrayRef<BatchedRuleResult> Results,
                                  bool ReturnStruct, unsigned Width,
                                  const llvm::Twine &Name);

/// Find out what calling \p Rule once per shadow needs. \p Pass names it in an
/// error. \p TapeIndex, \p ResultIndex and \p ShadowIndex are where the value
/// it returns holds the tape, the original result and its shadow: -1 if it is
/// that, -2 if there is none. \p Augmented describes the augmented forward pass
/// that comes before it, if any.
BatchedRule analyzeBatchedRule(EnzymeLogic &Logic, llvm::Function &F,
                               llvm::Function &Rule,
                               llvm::ArrayRef<int> Parameters, bool TakesTape,
                               int TapeIndex, int ResultIndex, int ShadowIndex,
                               const BatchedRule *Augmented,
                               llvm::StringRef Pass);

#endif
