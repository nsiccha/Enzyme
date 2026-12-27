//===- NumberParts.cpp - Floating-point numbers that are copied in parts --===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines what handles programs that copy a floating-point number in
// parts. Both functions follow single bytes through the operations that move
// whole bytes: shifts, extensions, truncations and the like. Any other
// arithmetic makes a new value, so a program that computes a hash of the bytes
// of a number, or tests one of its bits, is not affected.
//
//===----------------------------------------------------------------------===//

#include "NumberParts.h"

#include "GradientUtils.h"
#include "TypeAnalysis/TBAA.h"
#include "Utils.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Transforms/Utils/Local.h"

using namespace llvm;

namespace {

/// Byte Index of the value From, counted from the least significant one, or a
/// byte that is zero if From is null.
struct Byte {
  Value *From;
  unsigned Index;
};

/// Where the bytes of values come from.
class ByteSources {
  DenseMap<std::pair<Value *, unsigned>, Byte> known;

  Byte find(Value *V, unsigned i, unsigned depth);

public:
  Byte get(Value *V, unsigned i, unsigned depth = 0) {
    auto key = std::make_pair(V, i);
    auto found = known.find(key);
    if (found != known.end())
      return found->second;
    Byte result = depth > 64 ? Byte{V, i} : find(V, i, depth + 1);
    known[key] = result;
    return result;
  }
};

} // namespace

/// The number of bytes of an integer or a floating-point number, or 0 for any
/// other type and for integers that do not fill their bytes.
static unsigned byteCount(Type *T) {
  if (!T->isIntegerTy() && !T->isFloatingPointTy())
    return 0;
  unsigned bits = T->getPrimitiveSizeInBits();
  return bits % 8 == 0 ? bits / 8 : 0;
}

/// The bytes by which V shifts, or -1 if it shifts by anything else.
static int shiftedBytes(Value *V, unsigned size) {
  auto C = dyn_cast<ConstantInt>(V);
  if (!C || C->getValue().uge(8 * size) || C->getZExtValue() % 8 != 0)
    return -1;
  return C->getZExtValue() / 8;
}

Byte ByteSources::find(Value *V, unsigned i, unsigned depth) {
  const Byte self = {V, i}, zero = {nullptr, 0};
  const unsigned size = byteCount(V->getType());
  if (!size)
    return self;
  if (auto C = dyn_cast<ConstantInt>(V))
    return C->getValue().extractBits(8, 8 * i).isZero() ? zero : self;
  auto I = dyn_cast<Instruction>(V);
  if (!I)
    return self;
  auto operand = [&](unsigned op, unsigned byte) {
    return get(I->getOperand(op), byte, depth);
  };

  switch (I->getOpcode()) {
  case Instruction::Or:
  case Instruction::Xor:
  case Instruction::Add: {
    // An addition moves a carry out of a byte only if both numbers have one.
    if (I->getOpcode() == Instruction::Add)
      for (unsigned j = 0; j < i; j++)
        if (operand(0, j).From && operand(1, j).From)
          return self;
    auto left = operand(0, i), right = operand(1, i);
    if (!left.From)
      return right;
    return right.From ? self : left;
  }
  case Instruction::And: {
    auto C = dyn_cast<ConstantInt>(I->getOperand(1));
    if (!C)
      return self;
    auto mask = C->getValue().extractBits(8, 8 * i);
    if (mask.isZero())
      return zero;
    return mask.isAllOnes() ? operand(0, i) : self;
  }
  case Instruction::Shl: {
    int by = shiftedBytes(I->getOperand(1), size);
    if (by < 0)
      return self;
    return i < (unsigned)by ? zero : operand(0, i - by);
  }
  case Instruction::LShr:
  case Instruction::AShr: {
    int by = shiftedBytes(I->getOperand(1), size);
    if (by < 0)
      return self;
    if (i + by < size)
      return operand(0, i + by);
    return I->getOpcode() == Instruction::LShr ? zero : self;
  }
  case Instruction::ZExt:
  case Instruction::SExt: {
    unsigned from = byteCount(I->getOperand(0)->getType());
    if (!from)
      return self;
    if (i < from)
      return operand(0, i);
    return I->getOpcode() == Instruction::ZExt ? zero : self;
  }
  case Instruction::Trunc:
  case Instruction::BitCast:
  case Instruction::Freeze:
    return byteCount(I->getOperand(0)->getType()) ? operand(0, i) : self;
  case Instruction::Call: {
    auto II = dyn_cast<IntrinsicInst>(I);
    if (!II)
      return self;
    if (II->getIntrinsicID() == Intrinsic::bswap)
      return operand(0, size - 1 - i);
    if (II->getIntrinsicID() == Intrinsic::fshl ||
        II->getIntrinsicID() == Intrinsic::fshr) {
      int by = shiftedBytes(II->getArgOperand(2), size);
      if (by < 0)
        return self;
      // Both give a part of the first number followed by the second one.
      unsigned skip = II->getIntrinsicID() == Intrinsic::fshl ? size - by : by;
      return i + skip < size ? operand(1, i + skip)
                             : operand(0, i + skip - size);
    }
    return self;
  }
  default:
    return self;
  }
}

/// The aliasing metadata for an access to a whole number in place of Parts. It
/// has no type: the one of the parts says that the memory holds integers.
template <typename T>
static AAMDNodes commonTags(const SmallVectorImpl<T *> &Parts) {
  auto tags = Parts[0]->getAAMetadata();
  for (auto part : drop_begin(Parts))
    tags = tags.concat(part->getAAMetadata());
  tags.TBAA = tags.TBAAStruct = nullptr;
  return tags;
}

/// Whether an instruction between First and Last, other than those in Group,
/// may write to Loc, or, if Stored, use it in any way or end the function.
static bool usedBetween(Instruction *First, Instruction *Last,
                        const SmallPtrSetImpl<Instruction *> &Group,
                        const MemoryLocation &Loc, AAResults &AA, bool Stored) {
  for (auto I = First->getNextNode(); I != Last; I = I->getNextNode()) {
    if (Group.count(I))
      continue;
    if (Stored && !isGuaranteedToTransferExecutionToSuccessor(I))
      return true;
    if (!I->mayReadOrWriteMemory())
      continue;
    auto MR = AA.getModRefInfo(I, Loc);
    if (isModSet(MR) || (Stored && isRefSet(MR)))
      return true;
  }
  return false;
}

/// The value of BC, a cast of an integer to a floating-point number, if the
/// integer is put together from parts of one number, or null.
static Value *wholeNumber(BitCastInst *BC, ByteSources &sources,
                          FunctionAnalysisManager &FAM, const DataLayout &DL) {
  auto T = BC->getType();
  auto bits = BC->getOperand(0);
  while (auto FI = dyn_cast<FreezeInst>(bits))
    bits = FI->getOperand(0);
  if (auto cast = dyn_cast<BitCastInst>(bits))
    if (cast->getSrcTy() == T)
      return nullptr; // The number was never in parts.

  const unsigned size = byteCount(T);
  SmallVector<Byte, 8> bytes;
  for (unsigned i = 0; i < size; i++) {
    bytes.push_back(sources.get(BC->getOperand(0), i));
    if (!bytes.back().From)
      return nullptr;
  }

  // The number was taken apart in this function.
  auto whole = bytes[0].From;
  if (whole->getType() == T && all_of(enumerate(bytes), [&](const auto &byte) {
        return byte.value().From == whole && byte.value().Index == byte.index();
      }))
    return whole;

  // The parts are loaded.
  SmallPtrSet<Instruction *, 8> parts;
  Instruction *first = nullptr, *last = nullptr;
  Value *base = nullptr;
  int64_t start = 0;
  SmallVector<LoadInst *, 8> loads;
  for (unsigned i = 0; i < size; i++) {
    auto LI = dyn_cast<LoadInst>(bytes[i].From);
    if (!LI || !LI->isSimple() || !LI->getType()->isIntegerTy())
      return nullptr;
    int64_t offset = 0;
    auto from =
        GetPointerBaseWithConstantOffset(LI->getPointerOperand(), offset, DL);
    offset += bytes[i].Index;
    if (i == 0) {
      // Only a load that starts with the first byte has the address to use.
      if (bytes[i].Index != 0)
        return nullptr;
      base = from;
      start = offset;
      first = last = LI;
    }
    if (from != base || offset != start + (int64_t)i ||
        LI->getParent() != first->getParent())
      return nullptr;
    if (!parts.insert(LI).second)
      continue;
    loads.push_back(LI);
    if (LI->comesBefore(first))
      first = LI;
    if (last->comesBefore(LI))
      last = LI;
  }
  if (parts.size() < 2)
    return nullptr;
  auto lowest = cast<LoadInst>(bytes[0].From);
  auto ptr = lowest->getPointerOperand();
  if (usedBetween(first, last, parts,
                  MemoryLocation(ptr, LocationSize::precise(size)),
                  FAM.getResult<AAManager>(*BC->getFunction()),
                  /*Stored*/ false))
    return nullptr;

  IRBuilder<> B(last->getNextNode());
  B.SetCurrentDebugLocation(BC->getDebugLoc());
  auto AS = cast<PointerType>(ptr->getType())->getAddressSpace();
  auto load = B.CreateAlignedLoad(
      T, B.CreatePointerCast(ptr, PointerType::get(T, AS)), lowest->getAlign());
  load->setAAMetadata(commonTags(loads));
  return load;
}

namespace {

/// The stores of parts of one number to the places where they would be if the
/// number was stored at once.
struct StoredParts {
  SmallVector<std::pair<StoreInst *, unsigned>, 8> stores;
  APInt seen;
};

} // namespace

static bool mergeStoredParts(BasicBlock &BB, ByteSources &sources,
                             FunctionAnalysisManager &FAM,
                             const DataLayout &DL) {
  // By number, base of the address and offset of the first byte.
  MapVector<std::pair<std::pair<Value *, Value *>, int64_t>, StoredParts> found;
  SmallVector<std::pair<Value *, StoredParts>, 1> complete;
  for (auto &I : BB) {
    auto SI = dyn_cast<StoreInst>(&I);
    if (!SI || !SI->isSimple() ||
        !SI->getValueOperand()->getType()->isIntegerTy())
      continue;
    const unsigned size = byteCount(SI->getValueOperand()->getType());
    if (!size)
      continue;
    auto byte = sources.get(SI->getValueOperand(), 0);
    if (!byte.From || !byte.From->getType()->isFloatingPointTy())
      continue;
    const unsigned whole = byteCount(byte.From->getType());
    if (size >= whole || byte.Index + size > whole)
      continue;
    bool inOrder = true;
    for (unsigned i = 1; i < size; i++) {
      auto next = sources.get(SI->getValueOperand(), i);
      inOrder &= next.From == byte.From && next.Index == byte.Index + i;
    }
    if (!inOrder)
      continue;
    int64_t offset = 0;
    auto base =
        GetPointerBaseWithConstantOffset(SI->getPointerOperand(), offset, DL);
    auto &parts = found[{{byte.From, base}, offset - (int64_t)byte.Index}];
    auto bits = APInt::getBitsSet(whole, byte.Index, byte.Index + size);
    if (parts.stores.empty() || parts.seen.intersects(bits)) {
      parts.stores.clear();
      parts.seen = APInt(whole, 0);
    }
    parts.stores.push_back({SI, byte.Index});
    parts.seen |= bits;
    if (parts.seen.isAllOnes()) {
      complete.push_back({byte.From, parts});
      parts.stores.clear();
    }
  }

  bool changed = false;
  for (auto &pair : complete) {
    auto number = pair.first;
    auto &stores = pair.second.stores;
    SmallPtrSet<Instruction *, 8> group;
    StoreInst *lowest = nullptr;
    SmallVector<StoreInst *, 8> parts;
    for (auto &store : stores) {
      group.insert(store.first);
      if (store.second == 0)
        lowest = store.first;
      parts.push_back(store.first);
    }
    auto ptr = lowest->getPointerOperand();
    auto last = stores.back().first;
    if (usedBetween(stores[0].first, last, group,
                    MemoryLocation(ptr, LocationSize::precise(
                                            byteCount(number->getType()))),
                    FAM.getResult<AAManager>(*BB.getParent()),
                    /*Stored*/ true))
      continue;
    IRBuilder<> B(last);
    auto AS = cast<PointerType>(ptr->getType())->getAddressSpace();
    auto store = B.CreateAlignedStore(
        number,
        B.CreatePointerCast(ptr, PointerType::get(number->getType(), AS)),
        lowest->getAlign());
    store->setAAMetadata(commonTags(parts));
    SmallVector<WeakTrackingVH, 8> values;
    for (auto part : parts) {
      values.push_back(part->getValueOperand());
      part->eraseFromParent();
    }
    RecursivelyDeleteTriviallyDeadInstructionsPermissive(values);
    changed = true;
  }
  return changed;
}

/// Where a program copies a floating-point number as integers, LLVM can load
/// and store the number at once and keep a tag that says integer.
static bool dropIntegerTags(Function &F, const DataLayout &DL) {
  bool changed = false;
  for (auto &BB : F)
    for (auto &I : BB) {
      Type *T = nullptr;
      if (auto LI = dyn_cast<LoadInst>(&I))
        T = LI->getType();
      else if (auto SI = dyn_cast<StoreInst>(&I))
        T = SI->getValueOperand()->getType();
      if (!T || !T->isFPOrFPVectorTy() ||
          !I.getMetadata(LLVMContext::MD_tbaa) ||
          !parseTBAA(I, DL, nullptr)[{-1}].isIntegral())
        continue;
      I.setMetadata(LLVMContext::MD_tbaa, nullptr);
      changed = true;
    }
  return changed;
}

bool mergeNumberParts(Function &F, FunctionAnalysisManager &FAM) {
  auto &DL = F.getParent()->getDataLayout();
  bool changed = dropIntegerTags(F, DL);
  if (!DL.isLittleEndian())
    return changed;

  {
    SmallVector<BitCastInst *, 4> casts;
    for (auto &BB : F)
      for (auto &I : BB)
        if (auto BC = dyn_cast<BitCastInst>(&I))
          if (byteCount(BC->getType()) && BC->getType()->isFloatingPointTy() &&
              BC->getOperand(0)->getType()->isIntegerTy() &&
              isa<Instruction>(BC->getOperand(0)) &&
              !isa<LoadInst>(BC->getOperand(0)))
            casts.push_back(BC);
    ByteSources sources;
    SmallVector<std::pair<BitCastInst *, Value *>, 4> numbers;
    for (auto BC : casts)
      if (auto number = wholeNumber(BC, sources, FAM, DL))
        numbers.push_back({BC, number});
    for (auto &pair : numbers) {
      // Another cast may have become part of this number.
      pair.first->replaceAllUsesWith(pair.second);
      changed = true;
    }
    SmallVector<WeakTrackingVH, 4> dead;
    for (auto &pair : numbers)
      dead.push_back(pair.first);
    RecursivelyDeleteTriviallyDeadInstructionsPermissive(dead);
  }
  for (auto &BB : F) {
    ByteSources sources;
    changed |= mergeStoredParts(BB, sources, FAM, DL);
  }
  if (changed) {
    PreservedAnalyses PA;
    PA.preserveSet<CFGAnalyses>();
    FAM.invalidate(F, PA);
  }
  return changed;
}

/// Where byte i of V may come from, through any branch and any shift. If
/// Combined, also where two numbers are combined bit by bit or added.
static SmallVector<Byte, 2>
possibleSources(Value *V, unsigned i, ByteSources &sources, bool Combined) {
  SmallVector<Byte, 2> result;
  SmallVector<Byte, 4> todo = {{V, i}};
  DenseSet<std::pair<Value *, unsigned>> seen;
  while (!todo.empty()) {
    auto next = todo.pop_back_val();
    auto byte = sources.get(next.From, next.Index);
    if (!byte.From || !seen.insert({byte.From, byte.Index}).second)
      continue;
    auto I = dyn_cast<Instruction>(byte.From);
    if (auto PN = dyn_cast<PHINode>(byte.From)) {
      for (auto &from : PN->incoming_values())
        todo.push_back({from, byte.Index});
    } else if (auto SI = dyn_cast<SelectInst>(byte.From)) {
      todo.push_back({SI->getTrueValue(), byte.Index});
      todo.push_back({SI->getFalseValue(), byte.Index});
    } else if (I && I->isShift() && !isa<ConstantInt>(I->getOperand(1))) {
      // A loop over the parts of a number shifts by another amount each time.
      for (unsigned j = 0, e = byteCount(I->getType()); j < e; j++)
        todo.push_back({I->getOperand(0), j});
    } else if (I && (I->getOpcode() == Instruction::Or ||
                     (Combined && (I->getOpcode() == Instruction::Xor ||
                                   I->getOpcode() == Instruction::Add)))) {
      todo.push_back({I->getOperand(0), byte.Index});
      todo.push_back({I->getOperand(1), byte.Index});
    } else
      result.push_back(byte);
  }
  return result;
}

/// The size of the floating-point numbers that V holds, or 0.
static unsigned numberSize(Value *V, GradientUtils *gutils) {
  if (V->getType()->isFloatingPointTy())
    return byteCount(V->getType());
  if (!V->getType()->isIntegerTy() ||
      (!isa<Instruction>(V) && !isa<Argument>(V)))
    return 0;
  auto T = gutils->TR.query(V)[{-1}].isFloat();
  return T ? byteCount(T) : 0;
}

/// Whether the memory at Ptr has derivatives. An address that is only used to
/// access integers counts as constant itself, so this looks at what it is an
/// address in.
static bool hasDerivatives(Value *Ptr, GradientUtils *gutils) {
  return !gutils->isConstantValue(getBaseObject(Ptr));
}

/// A load from differentiated memory of a part of the number V, or null.
static Value *loadedPart(Value *V, ByteSources &sources,
                         GradientUtils *gutils) {
  const unsigned size = byteCount(V->getType());
  for (unsigned i = 0; i < size; i++)
    for (auto byte : possibleSources(V, i, sources, /*Combined*/ true))
      if (auto LI = dyn_cast<LoadInst>(byte.From))
        if (byteCount(LI->getType()) < size &&
            hasDerivatives(LI->getPointerOperand(), gutils))
          return LI;
  return nullptr;
}

/// A number of which V is only a part, or null. Whether the number has a
/// derivative does not matter: Forward gives the memory of an integer's shadow
/// the integer itself, which is not the derivative of a constant either. And
/// activity analysis calls a number constant if only integers depend on it.
static Value *numberTakenApart(Value *V, ByteSources &sources,
                               GradientUtils *gutils) {
  const unsigned size = byteCount(V->getType());
  for (unsigned i = 0; i < size; i++)
    for (auto byte : possibleSources(V, i, sources, /*Combined*/ false))
      if (numberSize(byte.From, gutils) > size)
        return byte.From;
  return nullptr;
}

void checkNumberParts(GradientUtils *gutils) {
  ByteSources sources;
  auto unreachable = getGuaranteedUnreachable(gutils->oldFunc);
  auto report = [&](Instruction &I, const char *what, Value *part) {
    std::string str;
    raw_string_ostream ss(str);
    ss << "Enzyme cannot follow a floating-point number that is copied in "
          "parts: "
       << what << "\n at:" << I << "\n from:" << *part;
    IRBuilder<> B(gutils->getNewFromOriginal(&I));
    EmitNoDerivativeError(ss.str(), I, gutils, B);
  };
  for (auto &BB : *gutils->oldFunc) {
    if (unreachable.count(&BB))
      continue;
    for (auto &I : BB) {
      Value *number = nullptr;
      if (auto SI = dyn_cast<StoreInst>(&I)) {
        auto V = SI->getValueOperand();
        if (!V->getType()->isIntegerTy() ||
            !hasDerivatives(SI->getPointerOperand(), gutils))
          continue;
        if (auto whole = numberTakenApart(V, sources, gutils)) {
          report(I, "it is stored in parts", whole);
          continue;
        }
        if (numberSize(V, gutils) == byteCount(V->getType()))
          number = V;
      } else if (auto BC = dyn_cast<BitCastInst>(&I)) {
        if (byteCount(BC->getType()) && BC->getType()->isFloatingPointTy() &&
            BC->getOperand(0)->getType()->isIntegerTy())
          number = BC->getOperand(0);
      }
      if (number)
        if (auto part = loadedPart(number, sources, gutils))
          report(I, "it is loaded in parts", part);
    }
  }
}
