// RUN: %typeTreeInsertionTest
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "TypeAnalysis/TypeTree.h"
#include <cstdio>
#include <cstdlib>

#define CHECK(Condition)                                                       \
  do {                                                                         \
    if (!(Condition)) {                                                        \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #Condition);     \
      std::exit(1);                                                            \
    }                                                                          \
  } while (false)

// Exercise the shared LLVM/MLIR tree without a compiler or global options.
struct TestErrorHandler {
  static void reportInternalError(llvm::StringRef Message) {
    llvm::report_fatal_error(Message, /*gen_crash_diag=*/false);
  }
};

template <> struct TypeTreeTraits<int> : TestErrorHandler {
  using Origin = llvm::Instruction *;
  static unsigned maxDepth() { return 16; }
  static int maxOffset() { return std::numeric_limits<int>::max(); }
  template <typename TreeT>
  static void depthLimitExceeded(const TreeT &, Origin, const llvm::Twine &) {
    std::abort();
  }
};
template <> struct ConcreteTypeTraits<int> : TestErrorHandler {
  static bool isFloatingPoint(int T) { return T != 0; }
  static void print(llvm::raw_ostream &OS, int T) { OS << T; }
  static std::string floatName(int T) { return std::to_string(T); }
};
using Tree = GenericTypeTree<int>;

static void largeRecord() {
  Tree A;
  for (int I = 0; I < 8192; ++I)
    CHECK(A.insert({-1, I * 8}, BaseType::Integer));
  CHECK(A.getMapping().size() == 8192);
  Tree B;
  bool Legal = true;
  CHECK(B.checkedOrIn(A, false, Legal));
  CHECK(Legal && A == B);
  CHECK(!B.checkedOrIn(A, false, Legal));
  CHECK(Legal && A == B);
  for (int I = 0; I < 8192; ++I)
    CHECK((B[{-1, I * 8}] == BaseType::Integer));
}

static void wildcardsAndOverrides() {
  Tree A;
  A.insert({}, BaseType::Pointer);
  A.insert({-1}, BaseType::Pointer);
  A.insert({-1, 8}, BaseType::Integer);
  A.insert({-1, 24}, BaseType::Anything);
  CHECK(A.insert({-1, -1}, BaseType::Integer));
  CHECK(A.getMapping().size() == 4);
  CHECK((A[{-1, 8}] == BaseType::Integer));
  CHECK((A[{-1, 24}] == BaseType::Anything));
  CHECK(!A.insert({-1, 8}, BaseType::Integer));

  // Neither crossed wildcard is more general than the other.
  Tree B;
  B.insert({0, -1}, BaseType::Integer);
  B.insert({-1, 8}, BaseType::Integer);
  CHECK(B.getMapping().size() == 2);
  CHECK(B.insert({-1, -1}, BaseType::Integer));
  CHECK(B.getMapping().size() == 1);
}

static void depthsAndOffsetBoundaries() {
  Tree A;
  A.insert({0}, BaseType::Pointer);
  A.insert({0, 8}, BaseType::Integer);
  A.insert({8}, BaseType::Pointer);
  A.insert({8, 8}, BaseType::Integer);
  A.insert({0, -1}, BaseType::Integer);
  CHECK(A.getMapping().size() == 4);
  CHECK((A[{0}] == BaseType::Pointer));
  CHECK((A[{8, 8}] == BaseType::Integer));

  int Max = std::numeric_limits<int>::max();
  Tree B;
  B.insert({Max}, BaseType::Pointer);
  B.insert({Max, Max}, BaseType::Integer);
  B.insert({Max - 1, Max}, BaseType::Integer);
  B.insert({-8, Max}, BaseType::Integer);
  B.insert({-2, Max}, BaseType::Integer);
  CHECK(B.insert({-1, Max}, BaseType::Integer));
  CHECK(B.getMapping().size() == 2);
  CHECK((B[{Max}] == BaseType::Pointer));
}

static void pointerIntegerAndConflicts() {
  Tree A;
  A.insert({-1}, BaseType::Pointer);
  CHECK(!A.insert({8}, BaseType::Integer, true));
  bool Legal = true;
  CHECK(!A.checkedOrIn({8}, BaseType::Integer, true, Legal));
  CHECK(Legal);
  A.checkedOrIn({8}, BaseType::Integer, false, Legal);
  CHECK(!Legal);
}

// The entries of Data0 that ShiftIndices(offset, maxSize) uses.
static void checkRange(const Tree &A, int Offset, int MaxSize) {
  Tree All = A.Data0();
  auto Expected = All.getMapping();
  // An empty range uses the whole tree.
  if (MaxSize != 0)
    for (auto It = Expected.begin(); It != Expected.end();) {
      int I = It->first.empty() ? -1 : It->first[0];
      bool Used =
          I == -1 || (I >= Offset && (MaxSize == -1 || I - Offset < MaxSize));
      It = Used ? std::next(It) : Expected.erase(It);
    }
  CHECK(A.Data0InRange(Offset, MaxSize).getMapping() == Expected);
}

static void ranges() {
  Tree A;
  A.insert({-1}, BaseType::Pointer);
  A.insert({-1, -1}, BaseType::Integer);
  for (int I = 0; I < 512; ++I)
    A.insert({-1, I * 8, 0}, BaseType::Integer);
  A.insert({-1, 64}, BaseType::Anything);
  for (int Offset : {0, 7, 8, 64, 100, 4088, 4096})
    for (int MaxSize : {-1, 0, 1, 8, 16, 512})
      checkRange(A, Offset, MaxSize);

  // Entries at offset 0 can merge with those at -1.
  Tree B;
  for (int I = 0; I < 4; ++I)
    B.insert({0, I * 8}, BaseType::Integer);
  CHECK(B.getMapping().size() == 4);
  CHECK(B.Data0InRange(8, 8).getMapping() == B.Data0().getMapping());
}

static void containment() {
  Tree A;
  A.insert({-1}, BaseType::Pointer);
  A.insert({-1, 8}, BaseType::Integer);
  Tree B;
  B.insert({-1}, BaseType::Pointer);
  CHECK(A.contains(A));
  CHECK(A.contains(B));
  CHECK(!B.contains(A));
  bool Legal = true;
  Tree C = A;
  CHECK(!C.checkedOrIn(B, false, Legal));
  CHECK(Legal && C == A);

  // A conflict is not contained, so that it is still reported.
  Tree D;
  D.insert({-1, 8}, BaseType::Pointer);
  CHECK(!A.contains(D));

  Tree E = B;
  CHECK(E.contains(B));
}

static void moves() {
  Tree A;
  A.insert({-1}, BaseType::Pointer);
  Tree Same = A;
  CHECK(!(Same = Tree(A)));
  Tree Moved;
  CHECK(Moved = std::move(A));
  CHECK(Moved == Same);
}

// Copy assignment rebuilds the const-keyed map (libc++ cannot copy-assign it).
static void copies() {
  Tree A;
  for (int I = 0; I < 64; ++I)
    A.insert({-1, I * 8}, BaseType::Integer);
  A.insert({}, BaseType::Pointer);
  Tree B;
  B.insert({-1, 4}, BaseType::Pointer);
  CHECK(B = A);
  CHECK(B == A && B.getMapping().size() == A.getMapping().size());
  CHECK(!(B = A));
  CHECK((B[{-1, 4}] == BaseType::Unknown));
  const Tree Empty{};
  CHECK(B = Empty);
  CHECK(B == Empty && B.getMapping().empty());
}

int main() {
  ranges();
  containment();
  moves();
  copies();
  largeRecord();
  wildcardsAndOverrides();
  depthsAndOffsetBoundaries();
  pointerIntegerAndConflicts();
}
